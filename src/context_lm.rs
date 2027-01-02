//! Pure-Rust inference engine for compact int8-quantized BPE Subword Contextual GRU LMs.
//! Loads `models/ctx_lm_{en,he}.npz` directly.
//!
//! Optimized with:
//! - Reusable scratch buffers (zero per-step heap allocations)
//! - 8-wide auto-vectorizable SIMD dot products (`dot_f32`)
//! - Prefix GRU hidden-state + first-token log-prob cache across repeated calls with identical `prev_words`

use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::npy::load_npz;

const BOS_IDX: usize = 1;
const UNK_IDX: usize = 3;
const PREFIX_CACHE_CAP: usize = 32;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

/// 8-wide unrolled dot product that LLVM auto-vectorizes cleanly to AVX2/FMA or NEON.
#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (xa, xb) in ca.by_ref().zip(cb.by_ref()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
        s4 += xa[4] * xb[4];
        s5 += xa[5] * xb[5];
        s6 += xa[6] * xb[6];
        s7 += xa[7] * xb[7];
    }
    let mut rem = 0.0f32;
    for (&xa, &xb) in ca.remainder().iter().zip(cb.remainder().iter()) {
        rem += xa * xb;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

fn dequantize_rows(q: &[i8], scale: &[f32], cols: usize) -> Vec<f32> {
    let rows = scale.len();
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let s = scale[r];
        let qrow = &q[r * cols..(r + 1) * cols];
        let orow = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            orow[c] = (qrow[c] as f32) * s;
        }
    }
    out
}

pub fn normalize_text_for_lm(text: &str, lang: &str) -> String {
    let cleaned: String = if lang == "he" {
        text.chars()
            .filter(|&c| {
                !matches!(c, '\u{0591}'..='\u{05c7}' | '\u{200b}'..='\u{200f}' | '\u{feff}')
            })
            .collect()
    } else {
        text.to_lowercase()
    };
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Detailed BPE contextual score for a single candidate (+ optional `next_words`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextCandidateScore {
    /// Total log-probability across all subword tokens of the candidate (+ `next_words`).
    pub ctx_lp: f32,
    /// Mean log-probability per subword token (`ctx_lp / n_tokens`).
    pub ctx_lp_per_tok: f32,
    /// Number of BPE subword tokens scored.
    pub n_tokens: usize,
}

/// Tokenization-deconfounded contextual score for a candidate vs competing rivals
/// (never uses raw OOV-fragmented `lp(cand) - lp(typed)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeconfoundedContextScore {
    /// Total contextual log-prob of the candidate given `prev_words` (+ `next_words`).
    pub ctx_lp: f32,
    /// Mean per-subword-token contextual log-prob of the candidate.
    pub ctx_lp_per_tok: f32,
    /// `ctx_lp - best_rival_lp` (`0.0` when `rivals` is empty).
    pub ctx_margin: f32,
    /// Highest contextual log-prob among `rivals` (`f32::NEG_INFINITY` when `rivals` is empty).
    pub best_rival_lp: f32,
}

pub struct BpeTokenizer {
    token_to_id: FxHashMap<String, usize>,
    merge_ranks: FxHashMap<(String, String), usize>,
    cache: RefCell<FxHashMap<String, Vec<usize>>>,
}

impl BpeTokenizer {
    pub fn new(vocab: &[String], merges: &[String]) -> Self {
        let mut token_to_id = FxHashMap::with_capacity_and_hasher(vocab.len(), Default::default());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i);
        }
        let mut merge_ranks = FxHashMap::with_capacity_and_hasher(merges.len(), Default::default());
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }
        Self {
            token_to_id,
            merge_ranks,
            cache: RefCell::new(FxHashMap::default()),
        }
    }

    fn encode_piece(&self, piece: &str) -> Vec<usize> {
        if piece.is_empty() {
            return Vec::new();
        }
        if let Some(cached) = self.cache.borrow().get(piece) {
            return cached.clone();
        }
        let ids = if let Some(&tok) = self.token_to_id.get(piece) {
            vec![tok]
        } else {
            let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
            while symbols.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..symbols.len() - 1 {
                    let pair = (symbols[i].clone(), symbols[i + 1].clone());
                    if let Some(&r) = self.merge_ranks.get(&pair) {
                        if r < best_rank {
                            best_rank = r;
                            best_pair = Some(pair);
                        }
                    }
                }
                let Some((a, b)) = best_pair else { break };
                let merged = format!("{a}{b}");
                let mut out = Vec::with_capacity(symbols.len());
                let mut i = 0;
                while i < symbols.len() {
                    if i + 1 < symbols.len() && symbols[i] == a && symbols[i + 1] == b {
                        out.push(merged.clone());
                        i += 2;
                    } else {
                        out.push(symbols[i].clone());
                        i += 1;
                    }
                }
                symbols = out;
            }
            symbols
                .iter()
                .map(|s| *self.token_to_id.get(s).unwrap_or(&UNK_IDX))
                .collect()
        };

        let mut cache = self.cache.borrow_mut();
        if cache.len() >= 16_384 {
            cache.clear();
        }
        cache.insert(piece.to_string(), ids.clone());
        ids
    }

    pub fn encode_word(&self, word: &str) -> Vec<usize> {
        if word.is_empty() {
            return Vec::new();
        }
        let piece = format!("\u{2581}{word}");
        self.encode_piece(&piece)
    }

    pub fn encode_words(&self, words: &[String]) -> Vec<usize> {
        let mut out = Vec::new();
        for w in words {
            if !w.is_empty() {
                out.extend(self.encode_word(w));
            }
        }
        out
    }
}

struct CachedPrefix {
    h1: Vec<f32>,
    h2: Vec<f32>,
    first_lp: Vec<f32>,
}

struct GruScratch {
    gi1: Vec<f32>,
    gh1: Vec<f32>,
    gi2: Vec<f32>,
    gh2: Vec<f32>,
    normed: Vec<f32>,
    logits: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
}

impl GruScratch {
    fn new(h1_dim: usize, h2_dim: usize, vocab_size: usize) -> Self {
        Self {
            gi1: vec![0.0f32; 3 * h1_dim],
            gh1: vec![0.0f32; 3 * h1_dim],
            gi2: vec![0.0f32; 3 * h2_dim],
            gh2: vec![0.0f32; 3 * h2_dim],
            normed: vec![0.0f32; h2_dim],
            logits: vec![0.0f32; vocab_size],
            h1: vec![0.0f32; h1_dim],
            h2: vec![0.0f32; h2_dim],
        }
    }
}

pub struct ContextGRULM {
    pub lang: &'static str,
    bpe: BpeTokenizer,
    vocab_size: usize,
    emb_dim: usize,
    h1_dim: usize,
    h2_dim: usize,
    /// (V, D)
    emb: Vec<f32>,
    /// (3H1, D)
    w1_ih: Vec<f32>,
    /// (3H1, H1)
    w1_hh: Vec<f32>,
    b1_ih: Vec<f32>,
    b1_hh: Vec<f32>,
    /// (3H2, H1)
    w2_ih: Vec<f32>,
    /// (3H2, H2)
    w2_hh: Vec<f32>,
    b2_ih: Vec<f32>,
    b2_hh: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    head_b: Vec<f32>,
    scratch: RefCell<GruScratch>,
    prefix_cache: RefCell<FxHashMap<Vec<usize>, Arc<CachedPrefix>>>,
}

impl ContextGRULM {
    pub fn load(npz_path: &Path, lang: &'static str) -> io::Result<Self> {
        let d = load_npz(npz_path)?;
        let bpe = BpeTokenizer::new(d["vocab"].as_str()?, d["merges"].as_str()?);
        let emb_shape = &d["emb_q"].shape;
        let vocab_size = emb_shape[0];
        let emb_dim = emb_shape[1];
        let h1_dim = d["g1_hh_q"].shape[1];
        let h2_dim = d["g2_hh_q"].shape[1];

        Ok(Self {
            lang,
            bpe,
            vocab_size,
            emb_dim,
            h1_dim,
            h2_dim,
            emb: dequantize_rows(d["emb_q"].as_i8()?, d["emb_s"].as_f32()?, emb_dim),
            w1_ih: dequantize_rows(d["g1_ih_q"].as_i8()?, d["g1_ih_s"].as_f32()?, emb_dim),
            w1_hh: dequantize_rows(d["g1_hh_q"].as_i8()?, d["g1_hh_s"].as_f32()?, h1_dim),
            b1_ih: d["g1_bih"].as_f32()?.to_vec(),
            b1_hh: d["g1_bhh"].as_f32()?.to_vec(),
            w2_ih: dequantize_rows(d["g2_ih_q"].as_i8()?, d["g2_ih_s"].as_f32()?, h1_dim),
            w2_hh: dequantize_rows(d["g2_hh_q"].as_i8()?, d["g2_hh_s"].as_f32()?, h2_dim),
            b2_ih: d["g2_bih"].as_f32()?.to_vec(),
            b2_hh: d["g2_bhh"].as_f32()?.to_vec(),
            ln_w: d["ln_w"].as_f32()?.to_vec(),
            ln_b: d["ln_b"].as_f32()?.to_vec(),
            head_b: d["head_b"].as_f32()?.to_vec(),
            scratch: RefCell::new(GruScratch::new(h1_dim, h2_dim, vocab_size)),
            prefix_cache: RefCell::new(FxHashMap::default()),
        })
    }

    fn step_one_with_scratch(&self, tok_id: usize, sc: &mut GruScratch) {
        let d = self.emb_dim;
        let h1d = self.h1_dim;
        let h2d = self.h2_dim;
        let x = &self.emb[tok_id * d..(tok_id + 1) * d];

        // Layer 1 GRU
        let g1 = 3 * h1d;
        for r in 0..g1 {
            let wi = &self.w1_ih[r * d..(r + 1) * d];
            sc.gi1[r] = self.b1_ih[r] + dot_f32(wi, x);
            let wh = &self.w1_hh[r * h1d..(r + 1) * h1d];
            sc.gh1[r] = self.b1_hh[r] + dot_f32(wh, &sc.h1);
        }
        for j in 0..h1d {
            let r = sigmoid(sc.gi1[j] + sc.gh1[j]);
            let z = sigmoid(sc.gi1[h1d + j] + sc.gh1[h1d + j]);
            let n = (sc.gi1[2 * h1d + j] + r * sc.gh1[2 * h1d + j]).tanh();
            sc.h1[j] = (1.0 - z) * n + z * sc.h1[j];
        }

        // Layer 2 GRU
        let g2 = 3 * h2d;
        for r in 0..g2 {
            let wi = &self.w2_ih[r * h1d..(r + 1) * h1d];
            sc.gi2[r] = self.b2_ih[r] + dot_f32(wi, &sc.h1);
            let wh = &self.w2_hh[r * h2d..(r + 1) * h2d];
            sc.gh2[r] = self.b2_hh[r] + dot_f32(wh, &sc.h2);
        }
        for j in 0..h2d {
            let r = sigmoid(sc.gi2[j] + sc.gh2[j]);
            let z = sigmoid(sc.gi2[h2d + j] + sc.gh2[h2d + j]);
            let n = (sc.gi2[2 * h2d + j] + r * sc.gh2[2 * h2d + j]).tanh();
            sc.h2[j] = (1.0 - z) * n + z * sc.h2[j];
        }
    }

    /// Compute full log-softmax vector into `sc.logits` from `sc.h2`, returning `log_z`
    /// (caller can read `sc.logits[id] - log_z` or normalize the full slice once).
    fn compute_logits_and_log_z(&self, sc: &mut GruScratch) -> f32 {
        let d = self.h2_dim;
        let mean: f32 = sc.h2.iter().sum::<f32>() / (d as f32);
        let var: f32 = sc.h2.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            sc.normed[i] = (sc.h2[i] - mean) * inv_std * self.ln_w[i] + self.ln_b[i];
        }
        let mut max_l = f32::NEG_INFINITY;
        for v in 0..self.vocab_size {
            let erow = &self.emb[v * d..(v + 1) * d];
            let s = self.head_b[v] + dot_f32(erow, &sc.normed);
            sc.logits[v] = s;
            if s > max_l {
                max_l = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for &l in &sc.logits {
            sum_exp += (l - max_l).exp();
        }
        max_l + sum_exp.ln()
    }

    fn get_or_compute_prefix(&self, prev_words: &[String]) -> Arc<CachedPrefix> {
        let norm_prev: Vec<String> = prev_words
            .iter()
            .map(|w| normalize_text_for_lm(w, self.lang))
            .filter(|w| !w.is_empty())
            .collect();
        let start = norm_prev.len().saturating_sub(6);
        let mut prefix_ids = vec![BOS_IDX];
        prefix_ids.extend(self.bpe.encode_words(&norm_prev[start..]));

        if let Some(hit) = self.prefix_cache.borrow().get(&prefix_ids) {
            return Arc::clone(hit);
        }

        let mut sc = self.scratch.borrow_mut();
        sc.h1.fill(0.0);
        sc.h2.fill(0.0);
        for &tid in &prefix_ids {
            self.step_one_with_scratch(tid, &mut sc);
        }
        let log_z = self.compute_logits_and_log_z(&mut sc);
        let mut first_lp = vec![0.0f32; self.vocab_size];
        for v in 0..self.vocab_size {
            first_lp[v] = sc.logits[v] - log_z;
        }
        let entry = Arc::new(CachedPrefix {
            h1: sc.h1.clone(),
            h2: sc.h2.clone(),
            first_lp,
        });
        drop(sc);

        let mut cache = self.prefix_cache.borrow_mut();
        if cache.len() >= PREFIX_CACHE_CAP {
            cache.clear();
        }
        cache.insert(prefix_ids, Arc::clone(&entry));
        entry
    }

    /// Score each candidate (+ optional `next_words`) returning detailed `(ctx_lp, ctx_lp_per_tok, n_tokens)`.
    pub fn score_candidates_detailed(
        &self,
        prev_words: &[String],
        candidates: &[String],
        next_words: &[String],
    ) -> Vec<ContextCandidateScore> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let prefix = self.get_or_compute_prefix(prev_words);
        let norm_next: Vec<String> = next_words
            .iter()
            .map(|w| normalize_text_for_lm(w, self.lang))
            .filter(|w| !w.is_empty())
            .collect();
        let next_ids = self.bpe.encode_words(&norm_next);

        let mut sc = self.scratch.borrow_mut();
        let mut scores = Vec::with_capacity(candidates.len());
        let mut seq = Vec::with_capacity(16);

        for cand in candidates {
            seq.clear();
            let nc = normalize_text_for_lm(cand, self.lang);
            if nc.is_empty() {
                seq.push(UNK_IDX);
            } else {
                for part in nc.split_whitespace() {
                    let s = self.bpe.encode_word(part);
                    seq.extend_from_slice(&s);
                }
                if seq.is_empty() {
                    seq.push(UNK_IDX);
                }
            }
            seq.extend_from_slice(&next_ids);

            let mut total = prefix.first_lp[seq[0]];
            if seq.len() > 1 {
                sc.h1.copy_from_slice(&prefix.h1);
                sc.h2.copy_from_slice(&prefix.h2);
                for t in 0..seq.len() - 1 {
                    self.step_one_with_scratch(seq[t], &mut sc);
                    let log_z = self.compute_logits_and_log_z(&mut sc);
                    total += sc.logits[seq[t + 1]] - log_z;
                }
            }
            let n_tokens = seq.len();
            scores.push(ContextCandidateScore {
                ctx_lp: total,
                ctx_lp_per_tok: total / (n_tokens as f32),
                n_tokens,
            });
        }
        scores
    }

    pub fn score_candidates(
        &self,
        prev_words: &[String],
        candidates: &[String],
        next_words: &[String],
    ) -> Vec<f32> {
        self.score_candidates_detailed(prev_words, candidates, next_words)
            .into_iter()
            .map(|s| s.ctx_lp)
            .collect()
    }

    /// Prefix-cached batch scoring of `candidates` given `prev_words` (and optional `next_words`).
    #[inline]
    pub fn score_candidates_batch(
        &self,
        prev_words: &[String],
        candidates: &[String],
        next_words: &[String],
    ) -> Vec<f32> {
        self.score_candidates(prev_words, candidates, next_words)
    }

    /// Tokenization-deconfounded contextual score for `candidate` against competing `rivals`
    /// (never compares against OOV-fragmented `typed`).
    pub fn score_candidate_deconfounded(
        &self,
        prev_words: &[String],
        candidate: &str,
        rivals: &[String],
        next_words: &[String],
    ) -> DeconfoundedContextScore {
        let mut all = Vec::with_capacity(1 + rivals.len());
        all.push(candidate.to_string());
        all.extend(rivals.iter().cloned());
        let detailed = self.score_candidates_detailed(prev_words, &all, next_words);
        let c0 = detailed[0];
        let best_rival_lp = detailed
            .iter()
            .skip(1)
            .map(|s| s.ctx_lp)
            .fold(f32::NEG_INFINITY, f32::max);
        let ctx_margin = if best_rival_lp.is_finite() {
            c0.ctx_lp - best_rival_lp
        } else {
            0.0
        };
        DeconfoundedContextScore {
            ctx_lp: c0.ctx_lp,
            ctx_lp_per_tok: c0.ctx_lp_per_tok,
            ctx_margin,
            best_rival_lp,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn context_lm_prefix_cache_multiword_and_deconfounded_work() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/ctx_lm_en.npz");
        let ctx = ContextGRULM::load(&model_path, "en").expect("load ctx_lm_en");
        let prev: Vec<String> = ["i", "still", "feel", "we"].map(String::from).to_vec();

        // Multi-word candidate tokenization ("are missing") must match split ["are"] + next ["missing"].
        let combined = ctx.score_candidates(&prev, &["are missing".to_string()], &[])[0];
        let split = ctx.score_candidates(&prev, &["are".to_string()], &["missing".to_string()])[0];
        assert!(
            (combined - split).abs() < 1e-4,
            "multi-word candidate mismatch: combined={combined} vs split={split}"
        );

        // Second call hits prefix cache and yields identical score.
        let cached = ctx.score_candidates_batch(&prev, &["are missing".to_string()], &[])[0];
        assert!((combined - cached).abs() < 1e-6);

        // Deconfounded scoring ranks "are" above "care" and "cream".
        let dec = ctx.score_candidate_deconfounded(
            &prev,
            "are",
            &["care".to_string(), "cream".to_string()],
            &["missing".to_string()],
        );
        assert!(dec.ctx_margin > 2.0, "expected positive margin, got {:?}", dec);
    }
}
