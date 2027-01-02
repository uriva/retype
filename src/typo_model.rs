//! Learned Neural Noisy-Channel Typo Scorer & Zero-FP Abstention Gate (pure Rust).

use rustc_hash::FxHashMap;
use std::io;
use std::path::Path;

use crate::context_lm::ContextGRULM;
use crate::keyboard_align::{
    keyboard_align, keyboard_align_with_edits, AlignResult, EditKind, EditSite, SkipBigramIndex,
};
use crate::keycodes::Layout;
use crate::neural_lm::NeuralCharLM;
use crate::npy::load_npz;
use crate::timing::WordTiming;
use crate::wordfreq::WordFreqTable;

const EN_MORPH_PREFIXES: &[&str] = &[
    "un", "re", "pre", "non", "sub", "anti", "auto", "semi", "over", "under", "out", "mis", "dis",
    "inter", "super", "trans", "hyper", "micro", "macro", "multi", "meta", "cyber", "tele",
    "pseudo", "proto", "counter",
];

const EN_MORPH_SUFFIXES: &[&str] = &[
    "ness", "less", "able", "ible", "ment", "tion", "sion", "ship", "hood", "like", "wise", "ward",
    "fold", "full", "ish", "ify", "ize", "ise", "ing", "ers", "est", "ist", "ism", "ity", "ous",
    "ive", "ful", "ly", "ed", "er", "es",
];

const HE_PROCLITICS: &[&str] = &[
    "וה", "וב", "ול", "וכ", "ומ", "וש", "שב", "של", "שמ", "שכ", "שה", "כש", "לכ", "ו", "ה", "ב",
    "ל", "כ", "מ", "ש",
];

const EN_TECH_SUFFIXES: &[&str] = &[
    "db", "js", "ts", "py", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm", "mcp", "ui", "os",
    "io",
];

const EN_US_UK_SUFFIX_TWINS: &[(&str, &str)] = &[
    ("ization", "isation"),
    ("izations", "isations"),
    ("ize", "ise"),
    ("ized", "ised"),
    ("izes", "ises"),
    ("izing", "ising"),
    ("izer", "iser"),
    ("izers", "isers"),
    ("izable", "isable"),
    ("yze", "yse"),
    ("yzed", "ysed"),
    ("yzes", "yses"),
    ("yzing", "ysing"),
];

pub fn is_us_uk_spelling_twin(a: &str, b: &str) -> bool {
    if !a.is_ascii() || !b.is_ascii() || a.len() != b.len() {
        return false;
    }
    for &(us_suf, uk_suf) in EN_US_UK_SUFFIX_TWINS {
        let ls = us_suf.len();
        if a.len() >= ls + 4 && a[..a.len() - ls] == b[..b.len() - ls] {
            if (a.ends_with(us_suf) && b.ends_with(uk_suf))
                || (a.ends_with(uk_suf) && b.ends_with(us_suf))
            {
                return true;
            }
        }
    }
    false
}

pub fn best_missing_space_split(
    word: &str,
    word_to_zipf: &FxHashMap<String, f32>,
) -> (f32, String, String) {
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    if n < 4 {
        return (0.0, String::new(), String::new());
    }
    let mut best_z = 0.0f32;
    let mut best_a = String::new();
    let mut best_b = String::new();
    for k in 2..n - 1 {
        let a: String = chars[..k].iter().collect();
        let za = word_to_zipf.get(&a).copied().unwrap_or(0.0);
        if za <= best_z || (k == 2 && za < 4.6) {
            continue;
        }
        let b: String = chars[k..].iter().collect();
        let zb = word_to_zipf.get(&b).copied().unwrap_or(0.0);
        if (n - k) == 2 && zb < 4.6 {
            continue;
        }
        let m = za.min(zb);
        if m > best_z {
            best_z = m;
            best_a = a;
            best_b = b;
        }
    }
    (best_z, best_a, best_b)
}

pub fn is_valid_morph_form(
    word: &str,
    layout: Layout,
    word_to_zipf: &FxHashMap<String, f32>,
    skip_code_lead_prefix: bool,
) -> bool {
    let n = word.chars().count();
    match layout {
        Layout::Us => {
            if !skip_code_lead_prefix && (5..=8).contains(&n) {
                if let Some(first) = word.chars().next() {
                    if "acdfgkmpqrsvxeijuz".contains(first) {
                        let rest = &word[first.len_utf8()..];
                        if word_to_zipf.get(rest).copied().unwrap_or(0.0) >= 3.8 {
                            return true;
                        }
                    }
                }
            }
            for &pre in EN_MORPH_PREFIXES {
                if n >= pre.len() + 4 && word.starts_with(pre) {
                    if word_to_zipf.get(&word[pre.len()..]).copied().unwrap_or(0.0) >= 2.6 {
                        return true;
                    }
                }
            }
            for &suf in EN_MORPH_SUFFIXES {
                if n >= suf.len() + 4 && word.ends_with(suf) {
                    let stem = &word[..word.len() - suf.len()];
                    if suf == "ing"
                        && n >= 7
                        && stem.ends_with('e')
                        && stem.len() >= 4
                        && !matches!(stem.as_bytes()[stem.len() - 2], b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
                        && word_to_zipf.get(word).copied().unwrap_or(0.0) == 0.0
                        && word_to_zipf.get(stem).copied().unwrap_or(0.0) >= 3.5
                    {
                        let cand = format!("{}ing", &stem[..stem.len() - 1]);
                        if word_to_zipf.get(&cand).copied().unwrap_or(0.0) >= 3.8 {
                            continue;
                        }
                    }
                    // `-t` + `-sion` (`interruptsion`) is not valid English morphology
                    // when `stem + ion` (`interruption`) is already an attested word.
                    if suf == "sion"
                        && n >= 8
                        && stem.ends_with('t')
                        && stem.len() >= 4
                        && word_to_zipf.get(word).copied().unwrap_or(0.0) == 0.0
                    {
                        let cand = format!("{stem}ion");
                        if word_to_zipf.get(&cand).copied().unwrap_or(0.0) >= 3.0 {
                            continue;
                        }
                    }
                    let stem_e = format!("{stem}e");
                    if word_to_zipf.get(stem).copied().unwrap_or(0.0) >= 2.6
                        || word_to_zipf.get(&stem_e).copied().unwrap_or(0.0) >= 2.8
                    {
                        return true;
                    }
                }
            }
            for &ts in EN_TECH_SUFFIXES {
                if n >= ts.len() + 3 && word.ends_with(ts) {
                    let min_stem_z = if n == ts.len() + 3 { 2.6 } else { 2.4 };
                    if word_to_zipf
                        .get(&word[..word.len() - ts.len()])
                        .copied()
                        .unwrap_or(0.0)
                        >= min_stem_z
                    {
                        return true;
                    }
                }
            }
        }
        Layout::Il => {
            for &pre in HE_PROCLITICS {
                let lp = pre.chars().count();
                if n >= lp + 3 && word.starts_with(pre) {
                    let rest = &word[pre.len()..];
                    if pre == "מ" && n >= 5 && rest.starts_with('ב') {
                        let rest2 = &rest['ב'.len_utf8()..];
                        if word_to_zipf.get(rest).copied().unwrap_or(0.0) >= 5.0
                            && word_to_zipf.get(rest2).copied().unwrap_or(0.0) >= 4.5
                        {
                            continue;
                        }
                    }
                    if word_to_zipf.get(rest).copied().unwrap_or(0.0) >= 2.6 {
                        return true;
                    }
                }
            }
        }
        Layout::Ru => {}
    }
    false
}

#[inline]
pub fn rank_score(cand_zipf: f32, al: AlignResult) -> f32 {
    cand_zipf * 0.60 - al.cost * 1.55
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x.min(40.0)).exp())
    } else {
        let z = x.max(-40.0).exp();
        z / (1.0 + z)
    }
}

pub struct NeuralTypoScorer {
    mean: Vec<f32>,
    std: Vec<f32>,
    /// w1: (64, 32)
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// w2: (32, 64)
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// w3: (1, 32)
    w3: Vec<f32>,
    b3: f32,
    pub threshold: f32,
    /// Optional v2 monotone non-negative evidence weights `(8,)` (defaults to zeros for v1 `.npz`).
    pub ev_w: [f32; 8],
    /// Optional v2 upper bound on total evidence bonus (defaults to 0.0 for v1 `.npz`).
    pub ev_cap: f32,
}

impl NeuralTypoScorer {
    pub fn load(npz_path: &Path) -> io::Result<Self> {
        let d = load_npz(npz_path)?;
        let mean = d["feat_mean"].as_f32()?.to_vec();
        let std = d["feat_std"].as_f32()?.iter().map(|&v| v.max(1e-6)).collect();
        let mut ev_w = [0.0f32; 8];
        if let Some(arr) = d.get("ev_w").and_then(|a| a.as_f32().ok()) {
            for (dst, &src) in ev_w.iter_mut().zip(arr.iter()) {
                *dst = src.max(0.0);
            }
        }
        let ev_cap = d
            .get("ev_cap")
            .and_then(|a| a.as_f32().ok())
            .and_then(|s| s.first().copied())
            .unwrap_or(0.0)
            .max(0.0);
        Ok(Self {
            mean,
            std,
            w1: d["w1"].as_f32()?.to_vec(),
            b1: d["b1"].as_f32()?.to_vec(),
            w2: d["w2"].as_f32()?.to_vec(),
            b2: d["b2"].as_f32()?.to_vec(),
            w3: d["w3"].as_f32()?.to_vec(),
            b3: d["b3"].as_f32()?[0],
            threshold: d["threshold"].as_f32()?[0],
            ev_w,
            ev_cap,
        })
    }

    pub fn predict_logit(&self, feats: &[f32; 32]) -> f32 {
        let mut x = [0.0f32; 32];
        for i in 0..32 {
            x[i] = (feats[i] - self.mean[i]) / self.std[i];
        }
        let mut h1 = [0.0f32; 64];
        for r in 0..64 {
            let mut s = self.b1[r];
            let row = &self.w1[r * 32..(r + 1) * 32];
            for c in 0..32 {
                s += row[c] * x[c];
            }
            h1[r] = gelu(s);
        }
        let mut h2 = [0.0f32; 32];
        for r in 0..32 {
            let mut s = self.b2[r];
            let row = &self.w2[r * 64..(r + 1) * 64];
            for c in 0..64 {
                s += row[c] * h1[c];
            }
            h2[r] = gelu(s);
        }
        let mut logit = self.b3;
        for c in 0..32 {
            logit += self.w3[c] * h2[c];
        }
        logit
    }

    pub fn predict_prob_with_evidence(&self, feats: &[f32; 32], ev: &[f32; 8]) -> f32 {
        let base_logit = self.predict_logit(feats);
        let ev_bonus: f32 = (0..8)
            .map(|k| self.ev_w[k] * ev[k].clamp(0.0, 1.0))
            .sum::<f32>()
            .min(self.ev_cap);
        sigmoid(base_logit + ev_bonus)
    }

    pub fn predict_prob(&self, feats: &[f32; 32]) -> f32 {
        self.predict_prob_with_evidence(feats, &[0.0; 8])
    }
}

/// Compute strictly causal, speed-invariant edit-site timing cost discount (analytical O(ops)
/// matching `exp_C` multipliers) and 6-dim timing evidence vector `ev[0..6]` (all in `[0.0, 1.0]`,
/// all `0.0` when timing is absent or `< 3` keys).
pub fn compute_timing_evidence(
    typed_len: usize,
    edits: &[EditSite],
    timing: Option<&WordTiming>,
) -> ([f32; 6], f32) {
    let Some(wt) = timing.filter(|t| t.has_timing() && t.len() == typed_len) else {
        return ([0.0; 6], 0.0);
    };

    let mut min_rollover_rat: Option<f32> = None;
    let mut min_ins_hold_rat: Option<f32> = None;
    let mut max_del_rep_rat: Option<f32> = None;
    let mut cost_delta = 0.0f32; // timed_cost - static_cost

    for site in edits {
        match site.kind {
            EditKind::Swap => {
                if let Some(r) = wt.iki_ratio_at(site.typed_idx) {
                    min_rollover_rat = Some(min_rollover_rat.map_or(r, |m| m.min(r)));
                    let mult = if r <= 0.25 {
                        0.50
                    } else if r <= 0.45 {
                        0.75
                    } else if r >= 0.80 {
                        1.25
                    } else {
                        1.0
                    };
                    cost_delta += (mult - 1.0) * site.op_cost;
                }
            }
            EditKind::Insert { leading, repeat } => {
                if repeat {
                    if site.typed_idx >= 1 {
                        if let Some(r) = wt.iki_ratio_at(site.typed_idx - 1) {
                            max_del_rep_rat = Some(max_del_rep_rat.map_or(r, |m| m.max(r)));
                        }
                    }
                } else {
                    let flank = wt.min_flank_iki_ratio(site.typed_idx);
                    if let Some(r) = flank {
                        min_rollover_rat = Some(min_rollover_rat.map_or(r, |m| m.min(r)));
                    }
                    let hold = wt.causal_hold_ratio_at(site.typed_idx);
                    if let Some(h) = hold {
                        min_ins_hold_rat = Some(min_ins_hold_rat.map_or(h, |m| m.min(h)));
                    }
                    let mut mult = if let Some(r) = flank {
                        if leading {
                            if r <= 0.30 {
                                0.65
                            } else if r >= 0.75 {
                                1.12
                            } else {
                                1.0
                            }
                        } else if r <= 0.25 {
                            0.60
                        } else if r <= 0.40 {
                            0.80
                        } else if r >= 0.75 {
                            1.15
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    if !leading && hold.is_some_and(|h| h <= 0.65) {
                        mult *= 0.85;
                    }
                    cost_delta += (mult - 1.0) * site.op_cost;
                }
            }
            EditKind::Delete => {
                if site.typed_idx >= 1 && site.typed_idx < typed_len {
                    if let Some(r) = wt.iki_ratio_at(site.typed_idx - 1) {
                        max_del_rep_rat = Some(max_del_rep_rat.map_or(r, |m| m.max(r)));
                    }
                }
            }
            EditKind::Rot3 => {
                let r0 = wt.iki_ratio_at(site.typed_idx);
                let r1 = wt.iki_ratio_at(site.typed_idx + 1);
                let min_r = match (r0, r1) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                if let Some(r) = min_r {
                    min_rollover_rat = Some(min_rollover_rat.map_or(r, |m| m.min(r)));
                    if r <= 0.35 {
                        cost_delta += (0.65 - 1.0) * site.op_cost;
                    }
                }
            }
            EditKind::Sub { .. } | EditKind::Sofit => {}
        }
    }

    let cost_discount = (-cost_delta).max(0.0);
    let ev0 = min_rollover_rat
        .map_or(0.0, |r| ((0.50 - r) / 0.50).clamp(0.0, 1.0));
    let ev1 = min_ins_hold_rat
        .map_or(0.0, |h| ((0.78 - h) / 0.78).clamp(0.0, 1.0));
    let ev2 = max_del_rep_rat
        .map_or(0.0, |r| ((r - 1.25) / 1.25).clamp(0.0, 1.0));
    let ev3 = wt
        .word_min_iki_ratio()
        .map_or(0.0, |r| ((0.45 - r) / 0.45).clamp(0.0, 1.0));
    let ev4 = wt
        .word_iki_cv()
        .map_or(0.0, |cv| ((cv - 0.50) / 1.0).clamp(0.0, 1.0));
    let ev5 = (cost_discount / 1.5).clamp(0.0, 1.0);

    ([ev0, ev1, ev2, ev3, ev4, ev5], cost_discount)
}

#[derive(Debug, Clone)]
pub struct TypoPrediction {
    pub target: String,
    pub target_zipf: f32,
    pub prob: f32,
    pub align: AlignResult,
    pub runner_up: Option<String>,
    pub runner_up_zipf: f32,
    pub runner_up_align: Option<AlignResult>,
    pub candidates: Vec<(String, f32, AlignResult)>,
    pub evidence: [f32; 8],
    pub ctx_lp: Option<f32>,
    pub ctx_margin: Option<f32>,
    pub raw_ctx_lp_margin: Option<f32>,
}

pub struct NoisyChannelTypoEngine {
    pub layout: Layout,
    pub index: SkipBigramIndex,
    pub scorer: Option<NeuralTypoScorer>,
}

impl NoisyChannelTypoEngine {
    pub fn build(layout: Layout, wf: &WordFreqTable, mlp_path: Option<&Path>) -> Self {
        let index = SkipBigramIndex::build(layout, wf);
        let scorer = mlp_path
            .filter(|p| p.exists())
            .and_then(|p| NeuralTypoScorer::load(p).ok());
        Self {
            layout,
            index,
            scorer,
        }
    }

    pub fn retrieve_and_align(&self, typed: &str, top_k: usize) -> Vec<(String, f32, AlignResult)> {
        let cands = self.index.retrieve(typed, top_k);
        if cands.is_empty() {
            return Vec::new();
        }
        let mut aligned: Vec<(f32, String, f32, AlignResult)> = cands
            .into_iter()
            .map(|(w, z)| {
                let al = keyboard_align(typed, &w, self.layout);
                (rank_score(z, al), w, z, al)
            })
            .collect();
        aligned.sort_by(|a, b| b.0.total_cmp(&a.0));
        aligned
            .into_iter()
            .map(|(_, w, z, al)| (w, z, al))
            .collect()
    }

    pub fn predict(
        &self,
        typed: &str,
        cur_zipf: f32,
        char_lm: &NeuralCharLM,
        top_k: usize,
    ) -> Option<TypoPrediction> {
        self.predict_with_context(typed, cur_zipf, char_lm, None, &[], None, top_k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn predict_with_context(
        &self,
        typed: &str,
        cur_zipf: f32,
        char_lm: &NeuralCharLM,
        ctx_lm: Option<&ContextGRULM>,
        prev_words: &[String],
        timing: Option<&WordTiming>,
        top_k: usize,
    ) -> Option<TypoPrediction> {
        let scorer = self.scorer.as_ref()?;
        let typed_len = typed.chars().count();
        if typed_len < 4 {
            return None;
        }
        let raw_cands = self.index.retrieve(typed, top_k);
        if raw_cands.is_empty() {
            return None;
        }

        // Align all retrieved candidates with edit-site localization and optional timing discount.
        let mut items: Vec<(f32, String, f32, AlignResult, [f32; 6])> = raw_cands
            .into_iter()
            .map(|(w, z)| {
                let (al, edits) = keyboard_align_with_edits(typed, &w, self.layout);
                let (t_ev, discount) = compute_timing_evidence(typed_len, &edits, timing);
                let eff_cost = (al.cost - discount).max(0.05);
                let rs = z * 0.60 - eff_cost * 1.55;
                (rs, w, z, al, t_ev)
            })
            .collect();
        items.sort_by(|a, b| b.0.total_cmp(&a.0));

        // Optional deconfounded contextual reranking across top-K candidates when prev_words exist.
        let mut ctx_lp_c1: Option<f32> = None;
        let mut ctx_margin_val: Option<f32> = None;
        let mut raw_ctx_lp_margin: Option<f32> = None;
        if let Some(ctx) = ctx_lm.filter(|_| !prev_words.is_empty()) {
            let rerank_k = if cur_zipf == 0.0 { 6 } else { 4 }.min(items.len());
            let top_words: Vec<String> = items[..rerank_k].iter().map(|x| x.1.clone()).collect();
            let lps = ctx.score_candidates(prev_words, &top_words, &[]);
            if lps.len() == rerank_k {
                let mut joint: Vec<(f32, f32, usize)> = (0..rerank_k)
                    .map(|k| (lps[k] - 7.0 * items[k].3.cost, lps[k], k))
                    .collect();
                joint.sort_by(|a, b| b.0.total_cmp(&a.0));
                // Never let small BPE contextual LM replace a lexically dominant top-1 match
                // with a strictly-more-distant or much higher-cost candidate (protects e.g.
                // `theroughput -> throughput` and `the various proviodedrs -> providers` from
                // single-token BPE rivals like `throughout`/`provided`), while still allowing
                // contextual disambiguation among lexically competitive candidates.
                let top_align = items[0].3;
                let reorder_blocked = |k: usize| -> bool {
                    let cand = items[k].3;
                    (top_align.dl_ops == 1 && top_align.cost <= 0.65 && cand.dl_ops >= 2)
                        || (cand.dl_ops > top_align.dl_ops && cand.cost >= top_align.cost + 0.45)
                        || (cand.dl_ops == top_align.dl_ops && cand.cost >= top_align.cost + 0.60)
                };
                let (final_top_j, final_top_lp, chosen_orig_idx) = if cur_zipf == 0.0 {
                    joint
                        .iter()
                        .copied()
                        .find(|&(_, _, idx)| idx == 0 || !reorder_blocked(idx))
                        .unwrap_or((lps[0] - 7.0 * top_align.cost, lps[0], 0))
                } else {
                    (lps[0] - 7.0 * top_align.cost, lps[0], 0)
                };
                let best_rival_j = joint
                    .iter()
                    .find(|&&(_, _, idx)| idx != chosen_orig_idx)
                    .map(|&(j, _, _)| j);
                let chosen_cost = items[chosen_orig_idx].3.cost;
                let best_rival_raw_lp = (0..rerank_k)
                    .filter(|&k| {
                        k != chosen_orig_idx
                            && items[k].2 >= 3.0
                            && items[k].3.cost <= chosen_cost + 0.85
                    })
                    .map(|k| lps[k])
                    .reduce(f32::max);
                if chosen_orig_idx != 0 {
                    let chosen = items.remove(chosen_orig_idx);
                    items.insert(0, chosen);
                }
                ctx_lp_c1 = Some(final_top_lp);
                ctx_margin_val = best_rival_j.map(|rj| final_top_j - rj);
                raw_ctx_lp_margin = best_rival_raw_lp.map(|rlp| final_top_lp - rlp);
            }
        }

        let (_, c1, z1, al1, t_ev1) = &items[0];
        let (max_cost, max_dl) = if typed_len >= 9 { (4.6, 6) } else { (3.6, 4) };
        if al1.cost > max_cost || al1.dl_ops > max_dl {
            return None;
        }
        let (c2, z2, al2) = if items.len() > 1 {
            (Some(items[1].1.as_str()), items[1].2, Some(items[1].3))
        } else {
            (None, 0.0, None)
        };
        let close_cands = items
            .iter()
            .skip(1)
            .filter(|x| x.3.cost <= al1.cost + 0.85)
            .count();

        let feats = extract_features(
            typed,
            self.layout,
            c1,
            *z1,
            *al1,
            c2,
            z2,
            al2,
            close_cands,
            cur_zipf,
            char_lm,
            &self.index.word_to_zipf,
        );
        let ev6 = ctx_lp_c1.map_or(0.0, |lp| ((lp + 9.5) / 6.0).clamp(0.0, 1.0));
        let ev7 = ctx_margin_val.map_or(0.0, |m| (m / 6.0).clamp(0.0, 1.0));
        let evidence = [
            t_ev1[0], t_ev1[1], t_ev1[2], t_ev1[3], t_ev1[4], t_ev1[5], ev6, ev7,
        ];
        let prob = scorer.predict_prob_with_evidence(&feats, &evidence);
        let candidates: Vec<(String, f32, AlignResult)> = items
            .iter()
            .map(|(_, w, z, al, _)| (w.clone(), *z, *al))
            .collect();
        Some(TypoPrediction {
            target: c1.clone(),
            target_zipf: *z1,
            prob,
            align: *al1,
            runner_up: c2.map(|s| s.to_string()),
            runner_up_zipf: z2,
            runner_up_align: al2,
            candidates,
            evidence,
            ctx_lp: ctx_lp_c1,
            ctx_margin: ctx_margin_val,
            raw_ctx_lp_margin,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn extract_features(
    typed: &str,
    layout: Layout,
    c1: &str,
    z1: f32,
    al1: AlignResult,
    c2: Option<&str>,
    z2: f32,
    al2: Option<AlignResult>,
    close_cands: usize,
    cur_zipf: f32,
    char_lm: &NeuralCharLM,
    word_to_zipf: &FxHashMap<String, f32>,
) -> [f32; 32] {
    let cur_lm = char_lm.mean_log_prob(typed);
    let cand_lm = char_lm.mean_log_prob(c1);
    let delta_lm = cand_lm - cur_lm;

    let len_t = typed.chars().count() as f32;
    let len_c = c1.chars().count() as f32;
    let cost_per_char = al1.cost / len_c.max(1.0);
    let dl_per_char = al1.dl_ops as f32 / len_c.max(1.0);

    let rs1 = rank_score(z1, al1);
    let (cost_margin, joint_margin, second_z) = match (c2, al2) {
        (Some(_), Some(a2)) => {
            let rs2 = rank_score(z2, a2);
            ((a2.cost - al1.cost).min(6.0), (rs1 - rs2).min(8.0), z2)
        }
        _ => (6.0, 8.0, 0.0),
    };

    let (split_z, _, _) = best_missing_space_split(typed, word_to_zipf);
    let morph = if is_valid_morph_form(typed, layout, word_to_zipf, false) {
        1.0
    } else {
        0.0
    };
    let first_match = if typed.chars().next() == c1.chars().next() && !typed.is_empty() {
        1.0
    } else {
        0.0
    };
    let last_match = if typed.chars().last() == c1.chars().last() && !typed.is_empty() {
        1.0
    } else {
        0.0
    };

    [
        len_t,
        len_c,
        len_t - len_c,
        cur_zipf,
        z1,
        cur_lm,
        cand_lm,
        delta_lm,
        al1.cost,
        cost_per_char,
        al1.dl_ops as f32,
        dl_per_char,
        al1.sub_adj as f32,
        al1.sub_far as f32,
        al1.ins_dbl_adj as f32,
        al1.ins_adj as f32,
        al1.ins_echo as f32,
        al1.ins_far as f32,
        al1.del_cnt as f32,
        al1.del_dbl as f32,
        al1.swap_xhand as f32,
        al1.swap_shand as f32,
        al1.rot3_cnt as f32,
        al1.sofit_cnt as f32,
        first_match,
        last_match,
        cost_margin,
        joint_margin,
        second_z,
        (close_cands.min(10)) as f32,
        split_z,
        morph,
    ]
}
