//! Extended minor-typo detection heuristics ported from Python `retype/detector.py`.
//!
//! Combines exact noisy-channel edit generation (repetitions, adjacent swaps, omissions,
//! physical keyboard-adjacent insertions, 3-char rollovers/reversals, shifted doubles,
//! anchored swap+omit), CharGRU-LM log-probability scoring, TypoMLP neural abstention,
//! and ContextGRU-LM disambiguation with strict zero-false-positive gates.

use rustc_hash::FxHashSet;

use crate::detector::{LanguageDetector, TypoDecision};
use crate::detector_space_ctx::lookup_en_common_misspelling;
use crate::keyboard_align::{alphabet_chars, key_distance};
use crate::keycodes::{render_keystrokes, KeyStroke, Layout};
use crate::neural_lm::NeuralCharLM;
use crate::timing::WordTiming;
use crate::typo_model::{
    best_missing_space_split, is_us_uk_spelling_twin, is_valid_morph_form,
};
use crate::wordfreq::WordFreqTable;

const HEBREW_PROCLITIC_CHARS: &[char] = &['ו', 'ה', 'ב', 'ל', 'כ', 'מ', 'ש'];
const HEBREW_PROCLITIC_DOUBLES: &[char] = &['ב', 'ה', 'ל', 'מ', 'ו', 'ש'];
const US_LEAD_INS_PROTECTED: &str = "acdfgkmpqrsvx";
const TECH_COMPOUND_SUFFIXES: &[&str] = &[
    "db", "js", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm", "mcp",
];

const EN_CONTRACTIONS: &[&str] = &[
    "don't", "can't", "won't", "isn't", "aren't", "wasn't", "weren't", "didn't", "doesn't",
    "haven't", "hasn't", "hadn't", "shouldn't", "couldn't", "wouldn't", "you're", "we're",
    "they're", "it's", "that's", "what's", "there's", "here's", "who's", "let's", "i'm", "i've",
    "i'll", "i'd", "you've", "you'll", "you'd", "we've", "we'll", "we'd", "they've", "they'll",
    "they'd", "he's", "she's",
];

/// Lowercase-only unambiguous dev/chat acronym adjacent-swap typos whose targets are absent
/// from wordfreq (e.g. `ptla` -> `ptal`, `lgmt` -> `lgtm`, `tdlr` -> `tldr`).
pub fn en_lower_acronym_typo(word: &str) -> Option<&'static str> {
    match word {
        "ptla" => Some("ptal"),
        "lgmt" => Some("lgtm"),
        "tdlr" => Some("tldr"),
        _ => None,
    }
}

/// Guard Latin-script European cognates that collide with English suffixes:
/// - French/UK plural `-[bcdfgptv]res` vs US `-ers` (`membres` != `members`, `filtres` != `filters`, `monstres` != `monsters`)
/// - Portuguese `-ivel`/`-avel` vs English `-ible`/`-able` (`possivel` != `possible`, `visivel` != `visible`, `compativel` != `compatible`)
fn is_foreign_cognate_twin(typed: &str, cand: &str) -> bool {
    if !typed.is_ascii() || !cand.is_ascii() {
        return false;
    }
    let n = typed.len();
    if n >= 6
        && n == cand.len()
        && typed.ends_with("res")
        && cand.ends_with("ers")
        && typed[..n - 3] == cand[..n - 3]
        && matches!(
            typed.as_bytes()[n - 4],
            b'b' | b'c' | b'd' | b'f' | b'g' | b'p' | b't' | b'v'
        )
    {
        return true;
    }
    if n >= 7
        && ((typed.ends_with("ivel") && cand.ends_with("ible"))
            || (typed.ends_with("avel") && cand.ends_with("able")))
    {
        return true;
    }
    false
}

/// Physical keyboard adjacency matching Python `_keys_adjacent` (Euclidean distance <= 1.25).
#[inline]
pub fn keys_adjacent(a: char, b: char, layout: Layout) -> bool {
    a != b && key_distance(a, b, layout) <= 1.25
}

/// Collapse consecutive duplicate letters (e.g. `dillema` -> `dilema`, `dilemma` -> `dilema`).
pub fn dedup_skeleton(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    let mut prev: Option<char> = None;
    for ch in word.chars() {
        if prev != Some(ch) {
            out.push(ch);
            prev = Some(ch);
        }
    }
    out
}

/// Contiguous ASCII vowel runs in order (used by shifted-double consonant matching).
pub fn vowel_runs(word: &str) -> Vec<String> {
    let mut runs = Vec::new();
    let mut cur = String::new();
    for ch in word.chars() {
        if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u') {
            cur.push(ch);
        } else if !cur.is_empty() {
            runs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        runs.push(cur);
    }
    runs
}

/// True when `word` is pure multi-repeat key-chatter of `cand` (e.g. `suggggeestions` ->
/// `suggestions`), while protecting expressive elongations (`gooood`, `pleeease`, `yessss`).
pub fn is_key_chatter_of(word: &str, cand: &str) -> bool {
    let w_chars: Vec<char> = word.chars().collect();
    let c_chars: Vec<char> = cand.chars().collect();
    if w_chars.len() <= c_chars.len() || c_chars.len() < 6 {
        return false;
    }
    let rle = |cs: &[char]| -> Vec<(char, usize)> {
        let mut out: Vec<(char, usize)> = Vec::new();
        for &ch in cs {
            if let Some(last) = out.last_mut() {
                if last.0 == ch {
                    last.1 += 1;
                    continue;
                }
            }
            out.push((ch, 1));
        }
        out
    };
    let rl = rle(&w_chars);
    let rc = rle(&c_chars);
    if rl.len() != rc.len() || rl.last().map_or(false, |&(_, n)| n >= 3) {
        return false;
    }
    let mut stretched: Vec<(char, usize, usize)> = Vec::new();
    for (&(ch1, n1), &(ch2, n2)) in rl.iter().zip(rc.iter()) {
        if ch1 != ch2 || n1 < n2 {
            return false;
        }
        if n1 > n2 {
            stretched.push((ch1, n1, n2));
        }
    }
    if stretched.is_empty() {
        return false;
    }
    if stretched.len() == 1 {
        let (ch, n1, _) = stretched[0];
        if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y') {
            return false;
        }
        if let Some(&(last_ch, last_n)) = rl.last() {
            if last_ch == ch && last_n == n1 {
                return false;
            }
        }
        return n1 >= 3;
    }
    true
}

/// Fast banded Damerau-Levenshtein distance capped at `max_d + 1`.
pub fn dl_le(a: &str, b: &str, max_d: usize) -> usize {
    let cap = max_d + 1;
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let mut la = ac.len();
    let mut lb = bc.len();
    if la.abs_diff(lb) > max_d {
        return cap;
    }
    let mut start = 0;
    let m = la.min(lb);
    while start < m && ac[start] == bc[start] {
        start += 1;
    }
    if start == la && start == lb {
        return 0;
    }
    while la > start && lb > start && ac[la - 1] == bc[lb - 1] {
        la -= 1;
        lb -= 1;
    }
    let a_sl = &ac[start..la];
    let b_sl = &bc[start..lb];
    let na = a_sl.len();
    let nb = b_sl.len();
    if na == 0 {
        return if nb <= max_d { nb } else { cap };
    }
    if nb == 0 {
        return if na <= max_d { na } else { cap };
    }
    let mut prev2: Option<Vec<usize>> = None;
    let mut prev1: Vec<usize> = (0..=nb).collect();
    for i in 1..=na {
        let mut cur = vec![cap; nb + 1];
        cur[0] = i;
        let ai = a_sl[i - 1];
        let mut row_min = i;
        let j_lo = i.saturating_sub(max_d).max(1);
        let j_hi = nb.min(i + max_d);
        for j in j_lo..=j_hi {
            let sub_cost = if ai == b_sl[j - 1] { 0 } else { 1 };
            let mut v = prev1[j - 1] + sub_cost;
            if prev1[j] + 1 < v {
                v = prev1[j] + 1;
            }
            if cur[j - 1] + 1 < v {
                v = cur[j - 1] + 1;
            }
            if let Some(ref p2) = prev2 {
                if i > 1
                    && j > 1
                    && ai == b_sl[j - 2]
                    && a_sl[i - 2] == b_sl[j - 1]
                    && p2[j - 2] + 1 < v
                {
                    v = p2[j - 2] + 1;
                }
            }
            cur[j] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if row_min > max_d {
            return cap;
        }
        prev2 = Some(prev1);
        prev1 = cur;
    }
    if prev1[nb] <= max_d {
        prev1[nb]
    } else {
        cap
    }
}

/// True iff every character of `small` appears in `big` in order.
pub fn is_subseq(small: &str, big: &str) -> bool {
    let mut it = big.chars();
    for ch in small.chars() {
        if !it.any(|b| b == ch) {
            return false;
        }
    }
    true
}

/// Return `(proclitic_prefix, stem)` splits for `0..=max_strip` leading Hebrew proclitics.
pub fn hebrew_proclitic_strips(word: &str, max_strip: usize, min_stem: usize) -> Vec<(String, String)> {
    let chars: Vec<char> = word.chars().collect();
    let mut out = vec![(String::new(), word.to_string())];
    if chars.len() <= min_stem {
        return out;
    }
    let limit = max_strip.min(chars.len() - min_stem);
    for k in 1..=limit {
        if !HEBREW_PROCLITIC_CHARS.contains(&chars[k - 1]) {
            break;
        }
        let pre: String = chars[..k].iter().collect();
        let stem: String = chars[k..].iter().collect();
        out.push((pre, stem));
    }
    out
}

/// Estimate Zipf strength for an OOV two-word English compound (e.g. `tailscale`, `autoswitch`,
/// `wireguard`, `fastapi`). Matches Python `_compound_zipf`: requires `len >= 6` with both halves
/// `len >= 3` and `z >= 3.8`, or a `>= 4`-char stem (`z >= 3.8`) plus an unambiguous tech suffix.
pub fn compound_zipf(word: &str, layout: Layout, wf: &WordFreqTable) -> f32 {
    if layout != Layout::Us || !word.is_ascii() || word.len() < 6 {
        return 0.0;
    }
    let mut best = 0.0f32;
    let n = word.len();
    for i in 3..=n - 3 {
        let z1 = wf.zipf(&word[..i]);
        if z1 < 3.8 {
            continue;
        }
        let z2 = wf.zipf(&word[i..]);
        if z2 < 3.8 {
            continue;
        }
        let score = z1.min(z2) - 0.3;
        if score > best {
            best = score;
        }
    }
    for &suf in TECH_COMPOUND_SUFFIXES {
        if word.ends_with(suf) && n >= suf.len() + 4 {
            let z1 = wf.zipf(&word[..n - suf.len()]);
            if z1 >= 3.8 {
                let score = z1 - 0.3;
                if score > best {
                    best = score;
                }
            }
        }
    }
    best
}

fn is_url_or_code_token(s: &str) -> bool {
    if s.contains("://")
        || s.contains('@')
        || s.contains('_')
        || s.contains("::")
        || s.contains("->")
        || s.contains("=>")
        || s.starts_with("--")
        || s.starts_with("./")
        || s.starts_with("~/")
    {
        return true;
    }
    let has_digit = s.chars().any(|c| c.is_ascii_digit());
    let has_alpha = s.chars().any(|c| c.is_alphabetic());
    if has_digit && has_alpha {
        return true;
    }
    let chars: Vec<char> = s.chars().collect();
    for i in 1..chars.len() {
        if chars[i - 1].is_ascii_lowercase() && chars[i].is_ascii_uppercase() {
            return true;
        }
    }
    false
}

fn strip_outer_punct(s: &str, layout: Layout) -> &str {
    // Asymmetric lead/trail stripping: never strip trailing opening brackets `(`, `[`, `{`
    // so code calls/indexing (`juxt(`, `foo[`, `bar{`) stay untouched.
    let lead_chars: &[char] = match layout {
        Layout::Us => &['.', ',', '!', '?', ';', ':', '"', '\'', '(', '[', '{', '<', '-'],
        Layout::Il | Layout::Ru => &['.', '!', '?', ':', '"', '(', ')', '[', '{', '<', '-'],
    };
    let trail_chars: &[char] = match layout {
        Layout::Us => &['.', ',', '!', '?', ';', ':', '"', '\'', ')', ']', '}', '>', '-'],
        Layout::Il | Layout::Ru => &['.', '!', '?', ':', '"', ')', ']', '}', '>', '-'],
    };
    s.trim_start_matches(lead_chars).trim_end_matches(trail_chars)
}

fn is_valid_script(word: &str, layout: Layout) -> bool {
    if word.is_empty() {
        return false;
    }
    match layout {
        Layout::Us => word.chars().all(|c| c.is_ascii_alphabetic() || c == '\''),
        Layout::Il => word
            .chars()
            .all(|c| ('\u{05d0}'..='\u{05ea}').contains(&c) || c == '\'' || c == '"'),
        Layout::Ru => word
            .chars()
            .all(|c| ('\u{0410}'..='\u{044f}').contains(&c) || matches!(c, 'Ё' | 'ё' | '-')),
    }
}

#[inline]
fn is_he_sofit(c: char) -> bool {
    matches!(c, 'ך' | 'ם' | 'ן' | 'ף' | 'ץ')
}

fn has_illegal_hebrew_sofit(word: &str) -> bool {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 2 {
        return false;
    }
    chars[..chars.len() - 1].iter().any(|&c| is_he_sofit(c))
}

fn has_trailing_non_sofit(word: &str) -> bool {
    word.chars()
        .last()
        .map_or(false, |c| matches!(c, 'כ' | 'מ' | 'נ' | 'פ' | 'צ'))
}

fn preserve_case(src: &str, dst: &str) -> String {
    if src.is_empty() || dst.is_empty() {
        return dst.to_string();
    }
    let src_chars: Vec<char> = src.chars().collect();
    if src_chars.len() >= 2 && src_chars.iter().all(|c| !c.is_alphabetic() || c.is_uppercase()) {
        return dst.to_uppercase();
    }
    if src_chars[0].is_uppercase() {
        let mut out = String::with_capacity(dst.len());
        let mut it = dst.chars();
        if let Some(first) = it.next() {
            for uc in first.to_uppercase() {
                out.push(uc);
            }
        }
        out.extend(it);
        return out;
    }
    dst.to_string()
}

fn splice_delete(chars: &[char], idx: usize) -> String {
    let mut s = String::with_capacity(chars.len() * 2);
    for (k, &c) in chars.iter().enumerate() {
        if k != idx {
            s.push(c);
        }
    }
    s
}

fn splice_swap(chars: &[char], idx: usize) -> String {
    let mut s = String::with_capacity(chars.len() * 2);
    for &c in &chars[..idx] {
        s.push(c);
    }
    s.push(chars[idx + 1]);
    s.push(chars[idx]);
    for &c in &chars[idx + 2..] {
        s.push(c);
    }
    s
}

fn splice_insert(chars: &[char], idx: usize, ch: char) -> String {
    let mut s = String::with_capacity((chars.len() + 1) * 2);
    for &c in &chars[..idx] {
        s.push(c);
    }
    s.push(ch);
    for &c in &chars[idx..] {
        s.push(c);
    }
    s
}

fn splice_sub(chars: &[char], idx: usize, ch: char) -> String {
    let mut s = String::with_capacity(chars.len() * 2);
    for (k, &c) in chars.iter().enumerate() {
        s.push(if k == idx { ch } else { c });
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn pick_best(
    cands: &FxHashSet<String>,
    low: &str,
    cur_z: f32,
    cur_lm_cache: &mut Option<f32>,
    wf: &WordFreqTable,
    lm: &NeuralCharLM,
    min_z: f32,
    min_gap: f32,
    min_z_over_cur: f32,
    min_dlm: f32,
    min_best_lm: Option<f32>,
) -> Option<(String, f32, f32)> {
    if cands.is_empty() {
        return None;
    }
    let comp_floor = min_z.min((min_z - min_gap).max(2.5));
    let mut scored: Vec<(f32, &str)> = Vec::new();
    for c in cands {
        let z = wf.zipf(c);
        if z >= comp_floor {
            scored.push((z, c.as_str()));
        }
    }
    if scored.is_empty() {
        return None;
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (best_z, best) = scored[0];
    if best_z < min_z {
        return None;
    }
    if scored.len() >= 2 && (best_z - scored[1].0) < min_gap {
        return None;
    }
    if cur_z > 0.0 && (best_z - cur_z) < min_z_over_cur {
        return None;
    }
    let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(low));
    let best_lm = lm.mean_log_prob(best);
    if let Some(mbl) = min_best_lm {
        if best_lm < mbl {
            return None;
        }
    }
    let dlm = best_lm - cur_lm;
    if dlm < min_dlm {
        return None;
    }
    Some((best.to_string(), best_z, dlm))
}

fn has_dl1_rival(
    chars: &[char],
    low: &str,
    target: &str,
    rival_floor: f32,
    cands_rep: &FxHashSet<String>,
    cands_swap: &FxHashSet<String>,
    cands_omit: &FxHashSet<String>,
    layout: Layout,
    wf: &WordFreqTable,
) -> bool {
    for c in cands_rep.iter().chain(cands_swap.iter()).chain(cands_omit.iter()) {
        if c != target && c != low && wf.zipf(c) >= rival_floor {
            return true;
        }
    }
    let n = chars.len();
    for i in 0..n {
        let del = splice_delete(chars, i);
        if del != target && del != low && wf.zipf(&del) >= rival_floor {
            return true;
        }
    }
    let alpha = alphabet_chars(layout);
    for i in 0..n {
        for ch in alpha.chars() {
            if ch != chars[i] {
                let sub = splice_sub(chars, i, ch);
                if sub != target && sub != low && wf.zipf(&sub) >= rival_floor {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `Some(k)` (with `k` in `1..=2`) when `a` and `b` have equal length and differ
/// solely by `k` disjoint adjacent character swaps, else `None`.
fn disjoint_adj_swap_count(a: &[char], b: &[char]) -> Option<usize> {
    if a.len() != b.len() {
        return None;
    }
    let mut i = 0;
    let mut swaps = 0;
    while i < a.len() {
        if a[i] == b[i] {
            i += 1;
        } else if i + 1 < a.len() && a[i] == b[i + 1] && a[i + 1] == b[i] {
            swaps += 1;
            if swaps > 2 {
                return None;
            }
            i += 2;
        } else {
            return None;
        }
    }
    (swaps >= 1).then_some(swaps)
}

/// Fix common OOV English contraction typos like `sdon't` -> `don't`, `don'tr` -> `don't`,
/// `dno't` -> `don't`, `it''s` -> `it's`, `hav'ent` -> `haven't`, `ket's` -> `let's`,
/// `woudl'tn` -> `wouldn't`, `shoudl'nt` -> `shouldn't`, `does'tn` -> `doesn't`.
fn fix_en_contraction(lower: &str, is_title: bool, wf: &WordFreqTable) -> Option<String> {
    if EN_CONTRACTIONS.contains(&lower) {
        return None;
    }
    // Accidental double apostrophe: `it''s` -> `it's`, `don''t` -> `don't`
    if lower.contains("''") && lower.matches('\'').count() == 2 {
        let single = lower.replacen("''", "'", 1);
        if EN_CONTRACTIONS.contains(&single.as_str()) || wf.zipf(&single) >= 4.0 {
            return Some(single);
        }
    }
    let chars: Vec<char> = lower.chars().collect();
    let n = chars.len();
    if !(4..=12).contains(&n) {
        return None;
    }
    // 1) Leading adjacent graze or cross-hand echo: e.g. `sdon't` -> `don't`, `ahaven't` -> `haven't`
    let tail: String = chars[1..].iter().collect();
    if EN_CONTRACTIONS.contains(&tail.as_str()) {
        let lead_adj = key_distance(chars[0], chars[1], Layout::Us) <= 1.45;
        let lead_echo = !tail.ends_with("'s")
            && tail.chars().count() >= 5
            && wf.zipf(lower) == 0.0
            && tail.contains(chars[0]);
        if lead_adj || lead_echo {
            return Some(tail);
        }
    }
    // 2) Trailing adjacent graze: e.g. `don'tr` -> `don't`
    if key_distance(chars[n - 1], chars[n - 2], Layout::Us) <= 1.45 {
        let head: String = chars[..n - 1].iter().collect();
        if EN_CONTRACTIONS.contains(&head.as_str()) {
            return Some(head);
        }
    }
    // 3) Adjacent swap: e.g. `dno't` -> `don't`, `cna't` -> `can't`
    for i in 0..n - 1 {
        if chars[i] != chars[i + 1] {
            let cand = splice_swap(&chars, i);
            if EN_CONTRACTIONS.contains(&cand.as_str()) {
                return Some(cand);
            }
        }
    }
    // 4) Apostrophe shift within ±2: e.g. `hav'ent` -> `haven't`, plus 1-swap + apostrophe shift
    //    or 2 disjoint swaps on the closed `EN_CONTRACTIONS` list (`shoudl'nt` -> `shouldn't`,
    //    `does'tn` -> `doesn't`, `has'tn` -> `hasn't`, `woudl'tn` -> `wouldn't`, `coudl'tn` -> `couldn't`).
    if let Some(ap) = chars.iter().position(|&c| c == '\'') {
        if chars.iter().filter(|&&c| c == '\'').count() == 1 {
            let letters: Vec<char> = chars.iter().copied().filter(|&c| c != '\'').collect();
            for pos in 1..letters.len() {
                if pos != ap && pos.abs_diff(ap) <= 2 {
                    let cand = splice_insert(&letters, pos, '\'');
                    if EN_CONTRACTIONS.contains(&cand.as_str()) {
                        return Some(cand);
                    }
                }
            }
            if n >= 5 && ap >= 1 && ap < n - 1 && wf.zipf(lower) < 2.0 {
                let letters_str: String = letters.iter().collect();
                if wf.zipf(&letters_str) < 2.0 {
                    let mut unique: Option<&'static str> = None;
                    let mut count = 0usize;
                    for &cand in EN_CONTRACTIONS {
                        let c_chars: Vec<char> = cand.chars().collect();
                        if c_chars.len() != n {
                            continue;
                        }
                        let Some(c_ap) = c_chars.iter().position(|&c| c == '\'') else {
                            continue;
                        };
                        let ap_diff = ap.abs_diff(c_ap);
                        if ap_diff > 2 {
                            continue;
                        }
                        let c_letters: Vec<char> =
                            c_chars.iter().copied().filter(|&c| c != '\'').collect();
                        if let Some(swaps) = disjoint_adj_swap_count(&letters, &c_letters) {
                            if swaps == 2 && (n < 6 || ap_diff > 1) {
                                continue;
                            }
                            unique = Some(cand);
                            count += 1;
                            if count > 1 {
                                break;
                            }
                        }
                    }
                    if count == 1 {
                        let target = unique.unwrap();
                        if let Some(stem) = lower.strip_suffix("'s") {
                            if is_title || stem.chars().count() < 3 || wf.zipf(stem) >= 2.8 {
                                return None;
                            }
                        }
                        return Some(target.to_string());
                    }
                }
            }
        }
    }
    // 5) Unique single adjacent-key substitution: e.g. `ket's` -> `let's`, `don'r` -> `don't`
    if wf.zipf(lower) < 2.0 && chars.iter().filter(|&&c| c == '\'').count() == 1 {
        let mut unique: Option<&'static str> = None;
        let mut count = 0usize;
        for &cand in EN_CONTRACTIONS {
            let c_chars: Vec<char> = cand.chars().collect();
            if c_chars.len() != n {
                continue;
            }
            let mut diff_idx = None;
            let mut diffs = 0usize;
            for i in 0..n {
                if c_chars[i] != chars[i] {
                    diffs += 1;
                    diff_idx = Some(i);
                    if diffs > 1 {
                        break;
                    }
                }
            }
            if diffs == 1 {
                let i = diff_idx.unwrap();
                if chars[i] != '\''
                    && c_chars[i] != '\''
                    && keys_adjacent(chars[i], c_chars[i], Layout::Us)
                {
                    unique = Some(cand);
                    count += 1;
                    if count > 1 {
                        break;
                    }
                }
            }
        }
        if count == 1 {
            let target = unique.unwrap();
            // Protect possessive `'s` forms (e.g. `pet's`, `Sue's`, `Ket's`, `hr's`)
            if let Some(stem) = lower.strip_suffix("'s") {
                if is_title || stem.chars().count() < 3 || wf.zipf(stem) >= 2.8 {
                    return None;
                }
            }
            return Some(target.to_string());
        }
    }
    // 6) Unique internal single adjacent-key insertion: e.g. `dopesn't` -> `doesn't`, `coulfdn't` -> `couldn't`
    if wf.zipf(lower) < 2.0 && chars.iter().filter(|&&c| c == '\'').count() == 1 {
        let mut unique: Option<String> = None;
        let mut count = 0usize;
        for i in 1..n - 1 {
            if chars[i] == '\'' {
                continue;
            }
            let adj_left = chars[i - 1] != '\'' && keys_adjacent(chars[i], chars[i - 1], Layout::Us);
            let adj_right = chars[i + 1] != '\'' && keys_adjacent(chars[i], chars[i + 1], Layout::Us);
            if !(adj_left || adj_right) {
                continue;
            }
            let cand = splice_delete(&chars, i);
            if EN_CONTRACTIONS.contains(&cand.as_str()) && unique.as_deref() != Some(cand.as_str()) {
                unique = Some(cand);
                count += 1;
                if count > 1 {
                    break;
                }
            }
        }
        if count == 1 {
            let target = unique.unwrap();
            if let Some(stem) = lower.strip_suffix("'s") {
                if is_title || stem.chars().count() < 3 || wf.zipf(stem) >= 2.8 {
                    return None;
                }
            }
            return Some(target);
        }
    }
    None
}

/// Candidate contractions in `EN_CONTRACTIONS` reachable by deleting a single internal
/// non-apostrophe character that is either physically adjacent to a neighbor or echoes a
/// character already present in the contraction (e.g. `ist's` -> `it's`, `thast's` -> `that's`).
/// Returns `(contraction, is_echo)` pairs so callers can require an internal echo when the
/// `'s` stem is an attested English word (protecting possessives like `hue's`).
pub(crate) fn en_contraction_echo_candidates(lower: &str) -> Vec<(&'static str, bool)> {
    if EN_CONTRACTIONS.contains(&lower) || lower.matches('\'').count() != 1 {
        return Vec::new();
    }
    let chars: Vec<char> = lower.chars().collect();
    let n = chars.len();
    if !(4..=12).contains(&n) {
        return Vec::new();
    }
    let mut out: Vec<(&'static str, bool)> = Vec::new();
    for i in 1..n - 1 {
        if chars[i] == '\'' {
            continue;
        }
        let cand = splice_delete(&chars, i);
        let Some(&matched) = EN_CONTRACTIONS.iter().find(|&&c| c == cand.as_str()) else {
            continue;
        };
        let adj_left = chars[i - 1] != '\'' && keys_adjacent(chars[i], chars[i - 1], Layout::Us);
        let adj_right = chars[i + 1] != '\'' && keys_adjacent(chars[i], chars[i + 1], Layout::Us);
        let is_echo = matched.contains(chars[i]);
        if adj_left || adj_right || is_echo {
            if let Some(existing) = out.iter_mut().find(|(c, _)| *c == matched) {
                existing.1 |= is_echo;
            } else {
                out.push((matched, is_echo));
            }
        }
    }
    out
}

/// Fix a high-confidence 1-edit typo on one half of a lowercase 2-part hyphenated prose compound
/// where the other half is an attested English word (e.g. `eruslt-based` -> `result-based`),
/// while strictly excluding CLI flags (`--no-verify`), code/digits, and valid compounds.
#[allow(clippy::too_many_arguments)]
fn try_hyphenated_compound_typo(
    det: &LanguageDetector,
    raw: &str,
    lead: &str,
    core: &str,
    trail: &str,
    lower: &str,
    layout: Layout,
) -> Option<TypoDecision> {
    if layout != Layout::Us
        || raw.starts_with('-')
        || raw.ends_with('-')
        || lower.matches('-').count() != 1
        || !core.chars().all(|c| c.is_ascii_lowercase() || c == '-')
        || det.ignore_words.contains(lower)
        || det.ignore_words.contains(&raw.to_lowercase())
    {
        return None;
    }
    let wf = det.wf(Layout::Us);
    if wf.zipf(lower) > 0.0 {
        return None;
    }
    let (left, right) = lower.split_once('-')?;
    if left.len() < 4 || right.len() < 3 {
        return None;
    }
    let zl = wf.zipf(left);
    let zr = wf.zipf(right);
    let (fix_left, oov_part, valid_z) = if zl == 0.0 && zr >= 4.2 {
        (true, left, zr)
    } else if zr == 0.0 && zl >= 4.2 {
        (false, right, zl)
    } else {
        return None;
    };
    if valid_z < 4.2
        || oov_part.len() < 5
        || det.ignore_words.contains(oov_part)
        || compound_zipf(oov_part, Layout::Us, wf) >= 3.5
        || is_valid_morph_form(
            oov_part,
            Layout::Us,
            &det.typo_engine(Layout::Us).index.word_to_zipf,
            false,
        )
    {
        return None;
    }
    let oov_ks = crate::keycodes::string_to_keystrokes(oov_part, Layout::Us)?;
    let fix = det.suggest_minor_typo(&oov_ks, Layout::Us, &[])?;
    if !matches!(fix.kind.as_str(), "swap" | "insert" | "omit" | "repeat") {
        return None;
    }
    let fz = wf.zipf(&fix.to_text);
    let lm = det.lm(Layout::Us);
    let dlm = lm.mean_log_prob(&fix.to_text) - lm.mean_log_prob(oov_part);
    if fz < 4.5 || dlm < 0.70 {
        return None;
    }
    let combined = if fix_left {
        format!("{}-{right}", fix.to_text)
    } else {
        format!("{left}-{}", fix.to_text)
    };
    make_decision(
        layout,
        raw,
        lead,
        core,
        trail,
        &combined,
        &fix.kind,
        format!("typo:hyphen({}, z:0.0->{fz:.1}, Δlm:{dlm:+.2})", fix.kind),
    )
}

#[allow(clippy::too_many_arguments)]
fn try_context_real_word_fix(
    det: &LanguageDetector,
    raw: &str,
    lead: &str,
    core: &str,
    trail: &str,
    lower: &str,
    cur_z: f32,
    layout: Layout,
    prev_words: &[String],
) -> Option<TypoDecision> {
    let ctx = det.ctx(layout)?;
    if cur_z >= 5.2 {
        return None;
    }
    let is_webnoise = cur_z <= 2.0;
    let is_short3_real = !is_webnoise && lower.chars().count() == 3;
    let min_z_gap = if cur_z >= 3.5 || is_webnoise || is_short3_real { 2.5 } else { 1.8 };
    let (min_gain, min_best_lp) = if is_short3_real {
        (10.0, -3.0)
    } else if cur_z >= 3.5 {
        (11.0, -5.0)
    } else if is_webnoise {
        (7.5, -8.0)
    } else {
        // A common neighbour can outscore an uncommon real word ("rook"
        // vs "room") even in a valid sentence.
        (10.0, -7.5)
    };
    let engine = det.typo_engine(layout);
    let aligned = engine.retrieve_and_align(lower, 8);
    let mut cands = vec![lower.to_string()];
    let mut cand_meta: Vec<(String, f32, f32, bool)> = Vec::new();
    for (w, z, al) in aligned {
        if al.dl_ops == 1
            && al.cost <= 0.90
            && z >= cur_z + min_z_gap
            && (!is_webnoise || (al.sub_adj == 0 && al.sub_far == 0 && z >= 5.0))
            && !is_us_uk_spelling_twin(lower, &w)
        {
            let is_dbl_adj_ins = al.ins_dbl_adj == 1 && al.cost <= 0.45 && z >= cur_z + 3.2;
            cands.push(w.clone());
            cand_meta.push((w, z, al.cost, is_dbl_adj_ins));
        }
    }
    if cand_meta.is_empty() {
        return None;
    }
    let scores = ctx.score_candidates(prev_words, &cands, &[]);
    let cur_lp = scores[0];
    let mut best: Option<(f32, usize)> = None;
    let mut second_lp = -30.0f32;
    for (idx, &lp) in scores.iter().enumerate().skip(1) {
        if best.map_or(true, |(blp, _)| lp > blp) {
            if let Some((prev_blp, _)) = best {
                second_lp = second_lp.max(prev_blp);
            }
            best = Some((lp, idx - 1));
        } else {
            second_lp = second_lp.max(lp);
        }
    }
    let (best_lp, meta_idx) = best?;
    let gain = best_lp - cur_lp;
    let margin = best_lp - second_lp;
    let (ref target, tz, _, is_dbl_adj_ins) = cand_meta[meta_idx];
    let eff_min_gain = if !is_webnoise && cur_z < 3.05 && is_dbl_adj_ins {
        8.5
    } else {
        min_gain
    };
    if gain >= eff_min_gain && best_lp >= min_best_lp && (!is_webnoise || margin >= 3.0) {
        if is_webnoise {
            let lm = det.lm(layout);
            if lm.mean_log_prob(target) - lm.mean_log_prob(lower) < 0.15 {
                return None;
            }
        }
        let fixed = format!("{lead}{}{trail}", preserve_case(core, target));
        return Some(TypoDecision {
            layout,
            from_text: raw.to_string(),
            to_text: fixed,
            kind: "ctx".to_string(),
            reason: format!("typo:ctx-real(gain={gain:+.1}, z:{cur_z:.1}->{tz:.1})"),
        });
    }
    None
}

fn make_decision(
    layout: Layout,
    raw: &str,
    lead: &str,
    core: &str,
    trail: &str,
    target: &str,
    kind: &str,
    reason: String,
) -> Option<TypoDecision> {
    let fixed = format!("{lead}{}{trail}", preserve_case(core, target));
    if fixed == raw {
        return None;
    }
    Some(TypoDecision {
        layout,
        from_text: raw.to_string(),
        to_text: fixed,
        kind: kind.to_string(),
        reason,
    })
}

/// Common file extensions / TLDs protected from mid-word `.` rollover cleanup.
const DOT_CODE_EXTS: &[&str] = &[
    "rs", "py", "js", "ts", "jsx", "tsx", "md", "go", "io", "com", "org", "net", "dev", "app",
    "ai", "me", "co", "uk", "il", "de", "fr", "json", "toml", "yaml", "yml", "txt", "sh", "css",
    "html", "xml", "sql", "pdf", "zip", "gz", "tar", "log", "env", "cfg", "ini", "lock", "db",
    "csv", "svg", "png", "jpg", "jpeg", "exe", "dmg", "deb", "so", "dll", "c", "h", "cpp", "cc",
    "java", "kt", "rb", "php", "swift",
];

/// General fat-finger mid-word punctuation rollover cleanup (e.g. `candidat,e -> candidate`,
/// `update?d -> updated`, `probl.em -> problem`). Strictly excludes URLs, emails, paths, code,
/// decimals, contractions, comma-separated real words, and dotted extensions/member accesses.
#[allow(clippy::too_many_arguments)]
fn try_mid_word_punct_rollover(
    det: &LanguageDetector,
    raw: &str,
    lead: &str,
    core: &str,
    trail: &str,
    layout: Layout,
    core_timing: Option<&WordTiming>,
) -> Option<TypoDecision> {
    if layout != Layout::Us
        || core.len() < 6
        || !core.is_ascii()
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains(':')
        || raw.chars().any(|c| c.is_ascii_digit())
    {
        return None;
    }
    let bytes = core.as_bytes();
    let mut punct_pos: Option<(usize, u8)> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_lowercase() {
            continue;
        }
        if matches!(b, b',' | b'?' | b';' | b'.')
            && i >= 1
            && i + 1 < bytes.len()
            && punct_pos.is_none()
        {
            punct_pos = Some((i, b));
        } else {
            return None;
        }
    }
    let (pos, pbyte) = punct_pos?;
    let left = &core[..pos];
    let right = &core[pos + 1..];
    if matches!(core, "e,g" | "i,e" | "w.g") {
        return None;
    }
    let cand = format!("{left}{right}");
    if det.ignore_words.contains(&cand) || det.ignore_words.contains(&raw.to_lowercase()) {
        return None;
    }
    let wf = det.wf(Layout::Us);
    let cand_z = wf.zipf(&cand);
    let left_z = wf.zipf(left);
    let right_z = wf.zipf(right);

    if pbyte == b'.' {
        if cand_z < 4.8
            || DOT_CODE_EXTS.contains(&right)
            || left_z >= 2.5
            || (right.len() >= 2 && right_z >= 2.5)
        {
            return None;
        }
        let timed_fast = core_timing
            .filter(|t| t.has_timing() && t.len() == bytes.len())
            .and_then(|t| t.min_flank_iki_ratio(pos))
            .is_some_and(|r| r <= 0.55);
        if right.len() > 2 && !timed_fast {
            return None;
        }
    } else {
        if cand_z < 4.2 {
            return None;
        }
        // Protect comma/semicolon-separated real words (e.g. `in,to`, `with,out`, `some,thing`)
        if left_z >= 3.5 && right_z >= 3.5 && right.len() >= 2 {
            return None;
        }
        if let Some(wt) = core_timing.filter(|t| t.has_timing() && t.len() == bytes.len()) {
            if wt.min_flank_iki_ratio(pos).is_some_and(|r| r > 1.35) {
                return None;
            }
        }
    }
    let cand_lm = det.lm(Layout::Us).mean_log_prob(&cand);
    if cand_lm < -2.40 {
        return None;
    }
    make_decision(
        layout,
        raw,
        lead,
        core,
        trail,
        &cand,
        "insert",
        format!(
            "typo:punct-rollover({}->, z:0.0->{cand_z:.1}, lm:{cand_lm:.2})",
            pbyte as char
        ),
    )
}

/// Extended minor-typo suggestion combining Python `detector.py` heuristics with
/// SkipBigramIndex + keyboard-alignment + CharGRU-LM + TypoMLP + ContextGRU-LM.
pub fn suggest_minor_typo_extended(
    det: &LanguageDetector,
    keys: &[KeyStroke],
    layout: Layout,
    prev_words: &[String],
) -> Option<TypoDecision> {
    suggest_minor_typo_inner(det, keys, layout, prev_words, None, false)
}

/// Timing-aware extended minor-typo suggestion (falls back identically when `timing` is `None`).
pub fn suggest_minor_typo_extended_timed(
    det: &LanguageDetector,
    keys: &[KeyStroke],
    layout: Layout,
    prev_words: &[String],
    timing: Option<&WordTiming>,
) -> Option<TypoDecision> {
    suggest_minor_typo_inner(det, keys, layout, prev_words, timing, false)
}

fn suggest_minor_typo_inner(
    det: &LanguageDetector,
    keys: &[KeyStroke],
    layout: Layout,
    prev_words: &[String],
    timing: Option<&WordTiming>,
    from_trailing_hyphen: bool,
) -> Option<TypoDecision> {
    let raw = render_keystrokes(keys, layout);
    if raw.is_empty() || is_url_or_code_token(&raw) || raw.starts_with('-') {
        return None;
    }
    if layout == Layout::Us && raw.starts_with(':') {
        return None;
    }

    // Trailing single '-' glued onto a strictly-OOV 5+ char alphabetic word
    // (e.g. `proceeses-` -> `processes-`). Protects CLI flags and real words.
    if !from_trailing_hyphen
        && keys.len() >= 6
        && raw.ends_with('-')
        && !raw.ends_with("--")
        && !det.ignore_words.contains(&raw.to_lowercase())
    {
        let stem_raw = &raw[..raw.len() - 1];
        let stem_core = strip_outer_punct(stem_raw, layout);
        let stem_low = if layout == Layout::Us {
            stem_core.to_lowercase()
        } else {
            stem_core.to_string()
        };
        if stem_core.chars().count() >= 5
            && stem_core.chars().all(|c| c.is_alphabetic())
            && is_valid_script(&stem_low, layout)
            && !det.ignore_words.contains(&stem_low)
            && det.wf(layout).zipf(&stem_low) == 0.0
        {
            if let Some(sub) = suggest_minor_typo_inner(
                det,
                &keys[..keys.len() - 1],
                layout,
                prev_words,
                None,
                true,
            ) {
                let sub_core = strip_outer_punct(&sub.to_text, layout);
                let sub_low = if layout == Layout::Us {
                    sub_core.to_lowercase()
                } else {
                    sub_core.to_string()
                };
                if (det.wf(layout).zipf(&sub_low) >= 4.0 || sub.reason.contains("(morph,"))
                    && sub.to_text != stem_raw
                {
                    return Some(TypoDecision {
                        layout,
                        from_text: raw,
                        to_text: format!("{}-", sub.to_text),
                        kind: sub.kind,
                        reason: sub.reason,
                    });
                }
            }
        }
        return None;
    }

    let core = strip_outer_punct(&raw, layout);
    if core.is_empty() {
        return None;
    }
    let lead_len = raw.find(core).unwrap_or(0);
    let lead = &raw[..lead_len];
    let trail = &raw[lead_len + core.len()..];

    let core_chars: Vec<char> = core.chars().collect();
    let is_title = if layout == Layout::Us {
        let is_lower = core_chars.iter().all(|c| !c.is_alphabetic() || c.is_lowercase());
        let title = core_chars.len() >= 2
            && core_chars[0].is_uppercase()
            && core_chars[1..]
                .iter()
                .all(|c| !c.is_alphabetic() || c.is_lowercase());
        if !is_lower && !title {
            return None;
        }
        title
    } else {
        false
    };

    let lower = if layout == Layout::Us {
        core.to_lowercase()
    } else {
        core.to_string()
    };
    let lead_char_count = lead.chars().count();
    let core_char_count = core_chars.len();
    let core_timing = timing
        .filter(|t| t.len() == raw.chars().count())
        .map(|t| t.slice(lead_char_count, lead_char_count + core_char_count));

    // Fat-finger mid-word punctuation rollover (`candidat,e` -> `candidate`, `update?d` -> `updated`)
    if layout == Layout::Us && !is_title {
        if let Some(punct_dec) = try_mid_word_punct_rollover(
            det,
            &raw,
            lead,
            core,
            trail,
            layout,
            core_timing.as_ref(),
        ) {
            return Some(punct_dec);
        }
    }

    // Adjacent `;` graze right next to `'` in English contractions (`don';t` -> `don't`, `it';s` -> `it's`)
    if layout == Layout::Us
        && !det.ignore_words.contains(&lower)
        && !det.ignore_words.contains(&raw.to_lowercase())
        && (lower.contains("';") || lower.contains(";'"))
    {
        let cleaned = lower.replace("';", "'").replace(";'", "'");
        if cleaned.matches('\'').count() == 1 && EN_CONTRACTIONS.contains(&cleaned.as_str()) {
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &cleaned,
                "contraction",
                format!("typo:contraction({lower}->{cleaned})"),
            );
        }
    }

    // 2-part lowercase hyphenated prose compound with a clean 1-edit typo on one OOV half
    if layout == Layout::Us && !is_title && lower.contains('-') {
        if let Some(hyph_dec) =
            try_hyphenated_compound_typo(det, &raw, lead, core, trail, &lower, layout)
        {
            return Some(hyph_dec);
        }
    }
    if det.ignore_words.contains(&lower)
        || det.ignore_words.contains(&raw.to_lowercase())
        || !is_valid_script(&lower, layout)
    {
        return None;
    }
    if layout == Layout::Us && matches!(lower.as_str(), "tbh" | "sdk" | "otp") {
        return None;
    }
    if lower.contains('"') {
        return None;
    }

    let wf = det.wf(layout);
    let lm = det.lm(layout);
    let engine = det.typo_engine(layout);

    // Internal apostrophe contractions (US only)
    if lower.contains('\'') {
        if layout == Layout::Us {
            if let Some(fixed_contr) = fix_en_contraction(&lower, is_title, wf) {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &fixed_contr,
                    "contraction",
                    format!("typo:contraction({lower}->{fixed_contr})"),
                );
            }
        }
        return None;
    }

    let chars: Vec<char> = lower.chars().collect();
    let clen = chars.len();

    // 2-char Hebrew word starting with an illegal non-final sofit (e.g. `םג` -> `גם`).
    // Protect tokens whose US-layout rendering is a common English word (`ןכ`=`if`, `ןמ`=`in`,
    // `ןד`=`is`, `ןג`=`id`, `םי`=`oh`, `םד`=`os`, `ןה`=`iv`) so layout-switch handles them.
    if layout == Layout::Il && clen == 2 && is_he_sofit(chars[0]) && !is_he_sofit(chars[1]) {
        let rev: String = [chars[1], chars[0]].into_iter().collect();
        let rev_z = wf.zipf(&rev);
        if rev_z >= 5.5 {
            let us_core = if keys.len() == raw.chars().count() {
                let lead_n = lead.chars().count();
                render_keystrokes(&keys[lead_n..lead_n + clen], Layout::Us)
            } else {
                let us_raw = render_keystrokes(keys, Layout::Us);
                strip_outer_punct(&us_raw, Layout::Us).to_string()
            };
            let us_lower = us_core.to_lowercase();
            if det.wf(Layout::Us).zipf(&us_lower) < 4.2 {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &rev,
                    "swap",
                    format!("typo:swap(he2-sofit, z:{:.1}->{rev_z:.1})", wf.zipf(&lower)),
                );
            }
        }
        return None;
    }

    if !(3..=22).contains(&clen) {
        return None;
    }

    // Preserve intentional 4+ trailing elongations ('noooo', 'חחחח')
    if clen >= 4
        && chars[clen - 1] == chars[clen - 2]
        && chars[clen - 2] == chars[clen - 3]
        && chars[clen - 3] == chars[clen - 4]
    {
        return None;
    }

    // Protect Hebrew acronyms typed without gershayim (e.g. 'שתפ' for 'שת"פ')
    if layout == Layout::Il && chars.iter().all(|&c| ('\u{05d0}'..='\u{05ea}').contains(&c)) {
        let mut with_ger = String::with_capacity(lower.len() + 1);
        for &c in &chars[..clen - 1] {
            with_ger.push(c);
        }
        with_ger.push('"');
        with_ger.push(chars[clen - 1]);
        if wf.zipf(&with_ger) >= 2.35 {
            return None;
        }
        if clen >= 4 && HEBREW_PROCLITIC_DOUBLES.contains(&chars[0]) {
            let mut stripped_ger = String::with_capacity(lower.len());
            for &c in &chars[1..clen - 1] {
                stripped_ger.push(c);
            }
            stripped_ger.push('"');
            stripped_ger.push(chars[clen - 1]);
            if wf.zipf(&stripped_ger) >= 2.6 {
                return None;
            }
        }
    }

    let cur_z = wf.zipf(&lower);
    let mut cur_lm_cache: Option<f32> = None;

    // Classic English misspellings (`definately` -> `definitely`, `recieve` -> `receive`)
    if layout == Layout::Us && !(is_title && lower == "ture") {
        if let Some(best) = lookup_en_common_misspelling(&lower) {
            let bz = wf.zipf(best);
            let dlm = lm.mean_log_prob(best) - lm.mean_log_prob(&lower);
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                best,
                "spell",
                format!("typo:spell(z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
            );
        }
    }

    // 3-char English typos: swaps (`teh`->`the`, `cna`->`can`), omitted double (`lok`->`look`),
    // trailing adjacent graze (`myt`->`my`), internal adjacent graze (`mty`->`my`).
    if clen == 3 {
        if cur_z <= 3.1 {
            let mut swap_cands: Vec<(f32, String)> = Vec::new();
            for i in 0..2 {
                if chars[i] != chars[i + 1] {
                    let cand = splice_swap(&chars, i);
                    let cz = wf.zipf(&cand);
                    if cz >= 5.5 && cz >= cur_z + 2.8 {
                        if !swap_cands.iter().any(|(_, w)| w == &cand) {
                            swap_cands.push((cz, cand));
                        }
                    }
                }
            }
            if !swap_cands.is_empty() {
                swap_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                let (cz, ref cand) = swap_cands[0];
                // Check for a competing 1-char keyboard-adjacent substitution rival
                // (e.g. `ues`: swap `use` vs adj-sub `yes`, `ahd`: `had` vs `and`).
                let adj_rival = if layout == Layout::Us {
                    let alpha = alphabet_chars(Layout::Us);
                    let mut best_adj: Option<(f32, String)> = None;
                    for pos in 0..3 {
                        for ch in alpha.chars() {
                            if ch != chars[pos] && keys_adjacent(chars[pos], ch, Layout::Us) {
                                let sub = splice_sub(&chars, pos, ch);
                                if sub != *cand {
                                    let sz = wf.zipf(&sub);
                                    if sz >= (cz - 1.0).max(5.0)
                                        && best_adj.as_ref().map_or(true, |(bz, _)| sz > *bz)
                                    {
                                        best_adj = Some((sz, sub));
                                    }
                                }
                            }
                        }
                    }
                    best_adj.map(|(_, w)| w)
                } else {
                    None
                };
                let ambig_rival: Option<String> =
                    if swap_cands.len() > 1 && (swap_cands[0].0 - swap_cands[1].0) < 1.3 {
                        Some(swap_cands[1].1.clone())
                    } else {
                        adj_rival
                    };
                if ambig_rival.is_none() {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        cand,
                        "swap",
                        format!("typo:swap(z:{cur_z:.1}->{cz:.1})"),
                    );
                } else if !prev_words.is_empty() {
                    // Ambiguous 2-way 3-char typo (`hwo` -> `who`/`how`, `ues` -> `use`/`yes`):
                    // disambiguate with ContextGRU-LM rather than guessing blindly by Zipf.
                    if let Some(ctx) = det.ctx(layout) {
                        let rival = ambig_rival.unwrap();
                        let cands = vec![lower.clone(), cand.clone(), rival];
                        let sc = ctx.score_candidates(prev_words, &cands, &[]);
                        if sc.len() == 3 {
                            let (best_idx, best_lp, second_lp) = if sc[1] >= sc[2] {
                                (1usize, sc[1], sc[2])
                            } else {
                                (2usize, sc[2], sc[1])
                            };
                            let gain = best_lp - sc[0];
                            let margin = best_lp - second_lp;
                            if best_lp >= -8.0 && margin >= 1.25 && gain >= 6.0 {
                                return make_decision(
                                    layout,
                                    &raw,
                                    lead,
                                    core,
                                    trail,
                                    &cands[best_idx],
                                    "ctx",
                                    format!(
                                        "typo:swap-ctx(lp:{best_lp:.1}, gain:{gain:+.1}, m:{margin:+.1})"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        if layout == Layout::Us && cur_z <= 3.35 {
            // 3-char missing double letter (`lok`->`look`, `wil`->`will`, `wel`->`well`)
            let mut dbl_cands: Vec<(f32, String)> = Vec::new();
            for i in 0..3 {
                let c = splice_insert(&chars, i, chars[i]);
                let zc = wf.zipf(&c);
                if zc >= 5.3 {
                    dbl_cands.push((zc, c));
                }
            }
            if !dbl_cands.is_empty() {
                dbl_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                let (best_dz, ref best_dc) = dbl_cands[0];
                if (dbl_cands.len() == 1 || (best_dz - dbl_cands[1].0) >= 1.3)
                    && (best_dz - cur_z) >= 2.65
                {
                    let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                    let dlm = lm.mean_log_prob(best_dc) - cur_lm;
                    if dlm >= 0.95 {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            best_dc,
                            "omit",
                            format!("typo:omit(z:{cur_z:.1}->{best_dz:.1}, Δlm:{dlm:+.2})"),
                        );
                    }
                }
            }
        }
        if layout == Layout::Us && !is_title && cur_z <= 2.8 {
            // 3-char internal 1-char omission on ultra-high-freq 4-char words (`tht`->`that`).
            let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
            if cur_lm <= -2.75 {
                let alpha = alphabet_chars(Layout::Us);
                let mut ins_cands: FxHashSet<String> = FxHashSet::default();
                for pos in 1..=2 {
                    for ch in alpha.chars() {
                        let c = splice_insert(&chars, pos, ch);
                        if c != lower {
                            ins_cands.insert(c);
                        }
                    }
                }
                let mut scored: Vec<(f32, String)> = ins_cands
                    .into_iter()
                    .filter_map(|c| {
                        let z = wf.zipf(&c);
                        (z > 0.0).then_some((z, c))
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                if let Some((best_z, best_c)) = scored.first() {
                    let second_z = scored.get(1).map_or(0.0, |(z, _)| *z);
                    if *best_z >= 7.0 && second_z < 3.5 {
                        let dlm = lm.mean_log_prob(best_c) - cur_lm;
                        if dlm >= 1.15 {
                            let mut has_rival = false;
                            for i in 0..2 {
                                if chars[i] != chars[i + 1] {
                                    let sw = splice_swap(&chars, i);
                                    if wf.zipf(&sw) >= 4.5 {
                                        has_rival = true;
                                        break;
                                    }
                                }
                            }
                            if !has_rival {
                                'sub_check: for pos in 0..3 {
                                    for ch in alpha.chars() {
                                        if ch != chars[pos]
                                            && keys_adjacent(chars[pos], ch, Layout::Us)
                                        {
                                            let sub = splice_sub(&chars, pos, ch);
                                            if wf.zipf(&sub) >= 4.5 {
                                                has_rival = true;
                                                break 'sub_check;
                                            }
                                        }
                                    }
                                }
                            }
                            if !has_rival {
                                return make_decision(
                                    layout,
                                    &raw,
                                    lead,
                                    core,
                                    trail,
                                    best_c,
                                    "omit",
                                    format!(
                                        "typo:omit(int3, z:{cur_z:.1}->{best_z:.1}, Δlm:{dlm:+.2})"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        if layout == Layout::Us
            && !is_title
            && cur_z <= 1.8
            && keys_adjacent(chars[2], chars[1], Layout::Us)
        {
            // 3-char trailing adjacent-key fat-finger on ultra-high-freq 2-char words (`myt`->`my`)
            let base2: String = chars[..2].iter().collect();
            let bz2 = wf.zipf(&base2);
            if bz2 >= 6.4 && (bz2 - cur_z) >= 4.5 {
                let d1: String = chars[1..].iter().collect();
                let d2: String = [chars[0], chars[2]].iter().collect();
                let other_max = wf.zipf(&d1).max(wf.zipf(&d2));
                if (bz2 - other_max) >= 1.2 {
                    let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                    if cur_lm <= -3.30 {
                        let dlm2 = lm.mean_log_prob(&base2) - cur_lm;
                        if dlm2 >= 0.70 {
                            return make_decision(
                                layout,
                                &raw,
                                lead,
                                core,
                                trail,
                                &base2,
                                "insert",
                                format!("typo:insert(z:{cur_z:.1}->{bz2:.1}, Δlm:{dlm2:+.2})"),
                            );
                        }
                    }
                }
            }
        }
        if layout == Layout::Us
            && !is_title
            && cur_z <= 1.55
            && (keys_adjacent(chars[1], chars[0], Layout::Us)
                || keys_adjacent(chars[1], chars[2], Layout::Us))
        {
            // 3-char internal adjacent-key fat-finger on ultra-high-freq 2-char words (`mty`->`my`)
            let base2: String = [chars[0], chars[2]].iter().collect();
            let bz2 = wf.zipf(&base2);
            if bz2 >= 6.4 && (bz2 - cur_z) >= 4.5 {
                let d1: String = chars[..2].iter().collect();
                let d2: String = chars[1..].iter().collect();
                let other_max = wf.zipf(&d1).max(wf.zipf(&d2));
                if (bz2 - other_max) >= 1.2 {
                    let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                    if cur_lm <= -4.20 {
                        let dlm2 = lm.mean_log_prob(&base2) - cur_lm;
                        if dlm2 >= 1.40 {
                            return make_decision(
                                layout,
                                &raw,
                                lead,
                                core,
                                trail,
                                &base2,
                                "insert",
                                format!("typo:insert(z:{cur_z:.1}->{bz2:.1}, Δlm:{dlm2:+.2})"),
                            );
                        }
                    }
                }
            }
        }
        if layout == Layout::Us
            && !is_title
            && !prev_words.is_empty()
            && ((cur_z > 0.0
                && cur_z <= 2.0
                && !is_valid_morph_form(&lower, layout, &engine.index.word_to_zipf, false))
                || cur_z >= 3.05)
        {
            if let Some(ctx_dec) = try_context_real_word_fix(
                det, &raw, lead, core, trail, &lower, cur_z, layout, prev_words,
            ) {
                return Some(ctx_dec);
            }
        }
        return None;
    }

    // Hebrew sofit-error flags
    let he_internal_sofit = layout == Layout::Il && has_illegal_hebrew_sofit(&lower);
    let he_trailing_non_sofit =
        layout == Layout::Il && cur_z < 3.05 && has_trailing_non_sofit(&lower);
    let he_sofit_err = he_internal_sofit || he_trailing_non_sofit;

    // Protect established real words (with contextual real-word slip fallback)
    if cur_z >= 3.05 || (layout == Layout::Il && !he_sofit_err && cur_z >= 2.0) {
        if !prev_words.is_empty() {
            if let Some(ctx_dec) = try_context_real_word_fix(
                det, &raw, lead, core, trail, &lower, cur_z, layout, prev_words,
            ) {
                return Some(ctx_dec);
            }
        }
        return None;
    }

    // Lowercase dev/chat acronym swaps (`ptla`->`ptal`, `lgmt`->`lgtm`, `tdlr`->`tldr`)
    if layout == Layout::Us && !is_title {
        if let Some(ac) = en_lower_acronym_typo(&lower) {
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                ac,
                "swap",
                format!("typo:swap(acronym:{lower}->{ac})"),
            );
        }
    }

    // Fast leading-graze check: e.g. `dstill` -> `still`, `fdeels` -> `feels`
    if layout == Layout::Us && cur_z == 0.0 && clen >= 5 {
        if key_distance(chars[0], chars[1], layout) <= 1.45 {
            let tail: String = chars[1..].iter().collect();
            let tail_z = wf.zipf(&tail);
            if tail_z >= 4.5
                && !is_valid_morph_form(&lower, layout, &engine.index.word_to_zipf, true)
            {
                let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                let tail_lm = lm.mean_log_prob(&tail);
                if tail_lm - cur_lm >= 0.45 {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &tail,
                        "insert",
                        format!("typo:lead-graze(z:0.0->{tail_z:.1}, Δlm:{:+.2})", tail_lm - cur_lm),
                    );
                }
            }
        }
    }

    let (split_z, _, _) = best_missing_space_split(&lower, &engine.index.word_to_zipf);
    let comp_z = compound_zipf(&lower, layout, wf);

    // -----------------------------------------------------------------------
    // Build exact 1-edit candidate sets: repetition, adjacent swap, omission,
    // and keyboard-adjacent insertion (matching Python `suggest_minor_typo`).
    // -----------------------------------------------------------------------
    let mut cands_rep: FxHashSet<String> = FxHashSet::default();
    let mut cands_swap: FxHashSet<String> = FxHashSet::default();
    for i in 0..clen - 1 {
        if chars[i] == chars[i + 1] {
            // Protect 2-char Hebrew proclitic doubling at word start ('ממחשב', 'ששלחתי')
            if layout == Layout::Il
                && i == 0
                && HEBREW_PROCLITIC_DOUBLES.contains(&chars[0])
                && (clen < 3 || chars[2] != chars[0])
            {
                continue;
            }
            cands_rep.insert(splice_delete(&chars, i));
        } else {
            cands_swap.insert(splice_swap(&chars, i));
        }
    }
    cands_rep.remove(&lower);
    cands_swap.remove(&lower);

    let mut cands_omit: FxHashSet<String> = FxHashSet::default();
    if clen >= 4 && cur_z <= 2.2 {
        let alpha = alphabet_chars(layout);
        for i in 0..=clen {
            for ch in alpha.chars() {
                cands_omit.insert(splice_insert(&chars, i, ch));
            }
        }
        cands_omit.remove(&lower);
    }

    let mut cands_ins: FxHashSet<String> = FxHashSet::default();
    let mut cands_ins_long: FxHashSet<String> = FxHashSet::default();
    if (clen >= 5 || (layout == Layout::Il && (clen == 4 || he_internal_sofit))) && cur_z == 0.0 {
        for i in 1..clen {
            if layout == Layout::Us && i == clen - 1 && chars[i] == 's' {
                continue;
            }
            let adj_left = keys_adjacent(chars[i], chars[i - 1], layout);
            let adj_right = (i + 1 < clen) && keys_adjacent(chars[i], chars[i + 1], layout);
            let c = splice_delete(&chars, i);
            if c == lower {
                continue;
            }
            if adj_left || adj_right {
                if !cands_rep.contains(&c) && !cands_swap.contains(&c) {
                    cands_ins.insert(c);
                }
            } else if ((layout == Layout::Us || he_internal_sofit) && clen >= 8
                || (layout == Layout::Us && !is_title && clen == 7 && c.contains(chars[i])))
                && i >= 1
                && i < clen - 1
            {
                if !cands_rep.contains(&c) && !cands_swap.contains(&c) && !cands_ins.contains(&c) {
                    cands_ins_long.insert(c);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Stage 1: Repetition & Adjacent Swap (highest precision)
    // -----------------------------------------------------------------------
    let has_triple = (0..clen.saturating_sub(2))
        .any(|i| chars[i] == chars[i + 1] && chars[i + 1] == chars[i + 2]);
    let triple_ok = has_triple && cur_z <= 1.6;

    let mut min_z_rs: f32 = if clen >= 8 && cur_z == 0.0 {
        2.25
    } else if clen == 7 && cur_z == 0.0 {
        2.95
    } else if layout == Layout::Us && cur_z == 0.0 && clen == 4 {
        5.0
    } else if layout == Layout::Us && cur_z == 0.0 && clen == 5 {
        4.7
    } else {
        3.5
    };
    let mut min_z_over_rs: f32 = 2.6;
    let mut min_dlm_rs: f32 = if cur_z == 0.0 || triple_ok {
        if layout == Layout::Us && cur_z == 0.0 && !has_triple && clen == 4 {
            1.00
        } else if layout == Layout::Us && cur_z == 0.0 && !has_triple && clen == 5 {
            0.48
        } else {
            (0.70 / clen as f32).max(0.08)
        }
    } else {
        0.45
    };

    let us_attested_short = layout == Layout::Us && cur_z > 0.0 && !triple_ok && clen <= 6;
    if layout == Layout::Us && cur_z > 0.0 && !triple_ok {
        if clen <= 6 {
            min_z_rs = min_z_rs.max(6.0);
            min_z_over_rs = min_z_over_rs.max(4.0);
            min_dlm_rs = min_dlm_rs.max(1.35);
        } else {
            min_z_rs = min_z_rs.max(4.7);
            min_z_over_rs = min_z_over_rs.max(3.5);
            min_dlm_rs = min_dlm_rs.max(0.50);
        }
    }
    if layout == Layout::Il && !he_sofit_err {
        // Use `triple_ok` (`cur_z <= 1.6`) so web-noise Hebrew triple-letter typos
        // (`הייינו` -> `היינו`, `עדייין` -> `עדיין`) clear `min_dlm_rs`, while keeping
        // 4-char trailing expressive elongations (`זההה`, `פייי`, `כללל`) untouched.
        let he_triple_typo =
            triple_ok && !(clen == 4 && cur_z > 0.0 && chars[1] == chars[2] && chars[2] == chars[3]);
        if he_triple_typo {
            min_z_rs = min_z_rs.max(3.2);
            min_dlm_rs = min_dlm_rs.max(0.25);
        } else {
            min_z_rs = min_z_rs.max(3.7);
            min_dlm_rs = min_dlm_rs.max(if cur_z == 0.0 { 0.38 } else { 0.50 });
        }
    }

    // Filter out US/UK spelling twins and European cognate twins from swap/repeat candidates
    cands_swap.retain(|c| !is_us_uk_spelling_twin(&lower, c) && !is_foreign_cognate_twin(&lower, c));
    let cands_rs: FxHashSet<String> = cands_rep
        .union(&cands_swap)
        .filter(|c| !is_us_uk_spelling_twin(&lower, c) && !is_foreign_cognate_twin(&lower, c))
        .cloned()
        .collect();

    // Guard valid compounds (e.g. 'tailscale') when cur_z == 0.0 and split_z >= 4.4
    let is_strong_compound = cur_z == 0.0 && split_z >= 4.4;
    let is_morph = is_valid_morph_form(&lower, layout, &engine.index.word_to_zipf, false);

    // A plausible split ("pre"+"son") or suffix ("refuse"+"ed") alone
    // doesn't prove the input is a compound or an inflection.
    let protected = is_strong_compound || is_morph;
    if !protected || (cur_z == 0.0 && clen >= 5 && !is_title) {
        if let Some((best, bz, dlm)) = pick_best(
            &cands_rs,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            min_z_rs,
            1.0,
            min_z_over_rs,
            min_dlm_rs,
            None,
        ) {
            let kind = if cands_rep.contains(&best) {
                "repeat"
            } else {
                "swap"
            };
            // Keep the 2.4 frequency floor for 8+ char swaps (protects e.g. `notarise` -> `notaries`),
            // allowing 2.25 only for pure doubled-letter repeats (`taskkbar` -> `taskbar`).
            let swap_low_z = kind == "swap" && cur_z == 0.0 && clen >= 8 && bz < 2.4;
            // Ambiguous 4-char US rollover abstention (`fomr` -> `form` vs `from`)
            let mut ambiguous_4 = false;
            if layout == Layout::Us && clen == 4 && cur_z == 0.0 && kind == "swap" {
                let mut tau2_best_z = 0.0f32;
                for ia in 0..3 {
                    if chars[ia] == chars[ia + 1] {
                        continue;
                    }
                    let mut s1 = chars.clone();
                    s1.swap(ia, ia + 1);
                    for ja in 0..3 {
                        if s1[ja] == s1[ja + 1] {
                            continue;
                        }
                        let c2 = splice_swap(&s1, ja);
                        if c2 != lower && !cands_swap.contains(&c2) {
                            tau2_best_z = tau2_best_z.max(wf.zipf(&c2));
                        }
                    }
                }
                if (tau2_best_z >= 5.0 && tau2_best_z >= bz - 1.0) || tau2_best_z >= bz {
                    ambiguous_4 = true;
                }
            }
            if ambiguous_4 {
                return None;
            }
            if !swap_low_z
                && (!protected
                    || (bz >= 4.2
                        && !det.ignore_words.contains(&best)
                        && det.suggest_missing_space_typo(keys, layout).is_none()
                        // Possible inflections need stronger evidence when a
                        // different common word is also just one edit away.
                        && (!is_morph
                            || dlm >= 0.50
                            || !has_dl1_rival(
                                &chars, &lower, &best, 3.5, &cands_rep, &cands_swap, &cands_omit,
                                layout, wf,
                            ))))
            {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    kind,
                    format!("typo:{kind}(z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }
    }

    if layout == Layout::Us && !is_strong_compound && cur_z == 0.0 && clen >= 5 && !cands_swap.is_empty() {
        // High-frequency adjacent swap (`z >= 5.0`, `dlm >= 0.25`) even when `dlm < 0.48` or an
        // opposite-hand substitution rival exists (e.g. `dialy` -> `daily`, where `l`->`r` `diary`
        // is not a plausible physical slip).
        if let Some((best, bz, dlm)) = pick_best(
            &cands_swap,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            5.0,
            1.0,
            3.0,
            0.25,
            None,
        ) {
            let rival_floor = (bz - 1.0).max(3.5);
            let has_plausible_rival = cands_rep
                .iter()
                .chain(cands_swap.iter())
                .chain(cands_omit.iter())
                .any(|c| c != &best && c != &lower && wf.zipf(c) >= rival_floor);
            if !has_plausible_rival {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "swap",
                    format!("typo:swap(hi-freq, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }
    }

    // Hebrew len >= 8 OOV adjacent-swap tier (e.g. `האיורניה` -> `האירוניה`; protects `רולונטיים` via dlm >= 0.30)
    if layout == Layout::Il && cur_z == 0.0 && clen >= 8 && !is_morph && !cands_swap.is_empty() {
        let picked = pick_best(
            &cands_swap,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            3.0,
            1.0,
            2.6,
            0.45,
            None,
        )
        .or_else(|| {
            pick_best(
                &cands_swap,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                3.5,
                1.0,
                2.6,
                0.30,
                None,
            )
        });
        if let Some((best, bz, dlm)) = picked {
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &best,
                "swap",
                format!("typo:swap(il8, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
            );
        }
    }

    // US len == 5 OOV swap medium-frequency tier (`toekn`->`token`, `cahts`->`chats`; protects `qutoa` via dlm>=0.85)
    if layout == Layout::Us && cur_z == 0.0 && clen == 5 && !is_morph && !cands_swap.is_empty() {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        if cur_lm <= -3.00 {
            if let Some((best, bz, dlm)) = pick_best(
                &cands_swap,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                3.2,
                1.0,
                2.6,
                0.85,
                None,
            ) {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "swap",
                    format!("typo:swap(us5, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }
    }

    // US len >= 6 OOV swap tiers (`bootstrapepd`->`bootstrapped`, `stravation`->`starvation`,
    // `supermacist`->`supremacist`; protects `sceens` via cur_lm <= -2.50 / len >= 9)
    if layout == Layout::Us && cur_z == 0.0 && clen >= 6 && !is_morph && !cands_swap.is_empty() {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        if cur_lm <= -2.50 {
            if let Some((best, bz, dlm)) = pick_best(
                &cands_swap,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                3.6,
                1.2,
                3.0,
                -0.50,
                None,
            ) {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "swap",
                    format!("typo:swap(us6+, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }
        if !is_title && clen >= 9 && cur_lm <= -2.50 && comp_z < 3.0 {
            // 9+ char lowercase OOV swap into lower-frequency word (`bootstrapepd` -> `bootstrapped`)
            if let Some((best, bz, dlm)) = pick_best(
                &cands_swap,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                1.7,
                1.0,
                1.7,
                0.60,
                Some(-2.10),
            ) {
                let other_z = cands_swap
                    .iter()
                    .filter(|c| c.as_str() != best.as_str())
                    .map(|c| wf.zipf(c))
                    .fold(0.0f32, f32::max);
                if bz - other_z >= 1.0 {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "swap",
                        format!("typo:swap(us9, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }
        if !is_title && clen >= 9 && comp_z < 3.0 {
            // 9+ char lowercase OOV swap where swapped onset scores slightly smoother (`stravation` -> `starvation`)
            if let Some((best, bz, dlm)) = pick_best(
                &cands_swap,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                3.4,
                1.5,
                3.0,
                -0.35,
                Some(-1.80),
            ) {
                let other_z = cands_swap
                    .iter()
                    .filter(|c| c.as_str() != best.as_str())
                    .map(|c| wf.zipf(c))
                    .fold(0.0f32, f32::max);
                if bz - other_z >= 1.5 {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "swap",
                        format!("typo:swap(us9b, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }
        if !is_title && clen >= 10 && cur_lm <= -1.95 && split_z < 3.0 {
            // 10+ char lowercase OOV swap with flat Δlm (`supermacist` -> `supremacist`)
            if let Some((best, bz, dlm)) = pick_best(
                &cands_swap,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                3.0,
                1.0,
                2.6,
                -0.05,
                None,
            ) {
                let rival_floor = (bz - 1.3).max(2.0);
                let mut has_rival = false;
                for c in cands_rep.iter().chain(cands_omit.iter()) {
                    if c != &best && wf.zipf(c) >= rival_floor {
                        has_rival = true;
                        break;
                    }
                }
                if !has_rival {
                    for k in 0..clen {
                        let d = splice_delete(&chars, k);
                        if d != best && wf.zipf(&d) >= rival_floor {
                            has_rival = true;
                            break;
                        }
                    }
                }
                if !has_rival {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "swap",
                        format!("typo:swap(us10, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }
    }

    // Productive OOV morphological 1-edit swap/repeat fix (e.g. `uncacehd` -> `uncached`,
    // `unmreged` -> `unmerged`, `retpye` -> `retype`, and long-word length-diluted swaps
    // like `sectinoality` -> `sectionality`) when the target is an attested prefix+stem
    // or stem+suffix form absent from wordfreq and no attested 1-edit rival competes.
    if layout == Layout::Us
        && !is_title
        && cur_z == 0.0
        && clen >= 6
        && !is_morph
        && !is_strong_compound
        && split_z < 3.0
        && !cands_rs.is_empty()
    {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        let (max_cur_lm, min_best_lm, min_dlm) = if clen == 6 {
            (-3.20, -2.65, 1.05)
        } else {
            (-2.75, -2.40, 0.75)
        };
        let long_swap_eligible = clen >= 9 && cur_lm <= -2.05 && !cands_swap.is_empty();
        if cur_lm <= max_cur_lm || long_swap_eligible {
            let has_attested_dl1 = cands_rep
                .iter()
                .chain(cands_swap.iter())
                .chain(cands_omit.iter())
                .chain(cands_ins.iter())
                .any(|c| wf.zipf(c) >= 2.5);
            if !has_attested_dl1 {
                let w2z = &engine.index.word_to_zipf;
                if cur_lm <= max_cur_lm {
                    let mut morph_cands: Vec<&String> = cands_rs
                        .iter()
                        .filter(|c| {
                            wf.zipf(c) < 2.5
                                && c.starts_with(chars[0])
                                && !det.ignore_words.contains(c.as_str())
                                && is_valid_morph_form(c, Layout::Us, w2z, true)
                        })
                        .collect();
                    if morph_cands.len() == 1 {
                        let best = morph_cands.remove(0);
                        let best_lm = lm.mean_log_prob(best);
                        let dlm = best_lm - cur_lm;
                        if best_lm >= min_best_lm && dlm >= min_dlm {
                            let kind = if cands_rep.contains(best) {
                                "repeat"
                            } else {
                                "swap"
                            };
                            return make_decision(
                                layout,
                                &raw,
                                lead,
                                core,
                                trail,
                                best,
                                kind,
                                format!("typo:{kind}(morph, Δlm:{dlm:+.2})"),
                            );
                        }
                    }
                }
                // Long-word length-dilution swap-only tier (excludes `cands_rep` to protect
                // European double-letter names/words).
                if long_swap_eligible {
                    let mut morph_swap_cands: Vec<&String> = cands_swap
                        .iter()
                        .filter(|c| {
                            wf.zipf(c) < 2.5
                                && c.starts_with(chars[0])
                                && c.ends_with(chars[clen - 1])
                                && !det.ignore_words.contains(c.as_str())
                                && is_valid_morph_form(c, Layout::Us, w2z, true)
                        })
                        .collect();
                    if morph_swap_cands.len() == 1 {
                        let best = morph_swap_cands.remove(0);
                        let best_lm = lm.mean_log_prob(best);
                        let dlm = best_lm - cur_lm;
                        if best_lm >= -1.80 && dlm >= 0.60 {
                            return make_decision(
                                layout,
                                &raw,
                                lead,
                                core,
                                trail,
                                best,
                                "swap",
                                format!("typo:swap(morph, Δlm:{dlm:+.2})"),
                            );
                        }
                    }
                }
            }
        }
    }

    // US len == 4 attested lowercase swap tiers (`godo` -> `good`, `liek` -> `like`, `tiem` -> `time`)
    if us_attested_short && !is_title && clen == 4 && !cands_swap.is_empty() {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        let picked = pick_best(
            &cands_swap,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            6.2,
            1.5,
            4.2,
            0.80,
            Some(-1.75),
        )
        .or_else(|| {
            if cur_z <= 1.70 && cur_lm <= -2.75 {
                pick_best(
                    &cands_swap,
                    &lower,
                    cur_z,
                    &mut cur_lm_cache,
                    wf,
                    lm,
                    5.9,
                    1.5,
                    4.4,
                    0.45,
                    Some(-2.35),
                )
            } else {
                None
            }
        })
        .or_else(|| {
            if cur_z <= 1.85 && cur_lm <= -2.60 {
                pick_best(
                    &cands_swap,
                    &lower,
                    cur_z,
                    &mut cur_lm_cache,
                    wf,
                    lm,
                    6.05,
                    1.5,
                    4.2,
                    0.70,
                    Some(-1.95),
                )
            } else {
                None
            }
        });
        if let Some((best, bz, dlm)) = picked {
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &best,
                "swap",
                format!("typo:swap(us4-att, z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
            );
        }
    }

    // -----------------------------------------------------------------------
    // Stage 2: Single-char Omission (`secrtion`->`secretion`, `incoing`->`incoming`,
    // `autnomously`->`autonomously`, `unque`->`unique`, `beter`->`better`)
    // -----------------------------------------------------------------------
    if !cands_omit.is_empty() && !is_strong_compound && !is_morph {
        let min_z_omit: f32 = if layout == Layout::Il {
            if clen >= 7 {
                4.2
            } else {
                4.9
            }
        } else if clen >= 8 && cur_z == 0.0 {
            3.1
        } else if clen == 7 && cur_z == 0.0 {
            3.5
        } else if clen == 6 && cur_z == 0.0 {
            4.3
        } else if clen == 5 && cur_z == 0.0 {
            4.8
        } else {
            5.8
        };
        let min_dlm_omit: f32 = if cur_z == 0.0 {
            if clen >= 7 {
                (0.90 / clen as f32).max(0.10)
            } else if clen == 6 {
                0.35
            } else {
                0.45
            }
        } else {
            0.55
        };
        let min_z_over_omit: f32 = if cur_z > 0.0 { 3.5 } else { 2.8 };

        // Only lower the frequency floor for internal omissions with
        // stronger evidence below. Short words need a clear winner.
        let floor = match clen {
            _ if layout != Layout::Us || is_title || cur_z != 0.0 => min_z_omit,
            4 => 5.0,
            6 => 4.0,
            7 if split_z < 3.3 => 3.1,
            _ => min_z_omit,
        };
        if let Some((best, bz, dlm)) = pick_best(
            &cands_omit,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            floor,
            1.3,
            min_z_over_omit,
            min_dlm_omit,
            None,
        ) {
            let rival_rs_z = cands_rs
                .iter()
                .map(|rc| wf.zipf(rc))
                .fold(0.0f32, f32::max);
            let supported = bz >= min_z_omit
                || (best.starts_with(chars[0])
                    && best.ends_with(chars[clen - 1])
                    && match clen {
                        4 => !cands_omit.iter().any(|w| w != &best && wf.zipf(w) >= 3.0),
                        _ => dlm >= 0.75,
                    }
                    && !det.ignore_words.contains(&best)
                    && det.suggest_missing_space_typo(keys, layout).is_none()
                    // Don't insert a letter when a more common word is one key away.
                    && !engine.retrieve_and_align(&lower, 8).iter().any(|(_, z, al)| {
                        *z >= bz && al.dl_ops == 1 && al.sub_adj == 1
                    }));
            if supported && rival_rs_z < (bz - 0.5).max(3.5) {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "omit",
                    format!("typo:omit(z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }

        // US len >= 10 deep-internal omission (`autnomously` -> `autonomously`)
        if layout == Layout::Us && !is_title && cur_z == 0.0 && clen >= 10 && split_z < 3.0 {
            let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
            if cur_lm <= -1.95 {
                let tail3: String = chars[clen - 3..].iter().collect();
                let deep10: FxHashSet<String> = cands_omit
                    .iter()
                    .filter(|c| c.starts_with(chars[0]) && c.ends_with(&tail3))
                    .cloned()
                    .collect();
                if let Some((best, bz, dlm)) = pick_best(
                    &deep10,
                    &lower,
                    cur_z,
                    &mut cur_lm_cache,
                    wf,
                    lm,
                    2.5,
                    1.3,
                    2.5,
                    0.25,
                    None,
                ) {
                    let rival_floor = (bz - 1.3).max(1.5);
                    if !has_dl1_rival(
                        &chars, &lower, &best, rival_floor, &cands_rep, &cands_swap, &cands_omit,
                        layout, wf,
                    ) {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            &best,
                            "omit",
                            format!("typo:omit(deep10, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                        );
                    }
                }
            }
        }

        // US len == 6 low-Zipf web-noise internal omission (`supprt` -> `support`)
        if layout == Layout::Us
            && !is_title
            && clen == 6
            && cur_z > 0.0
            && cur_z <= 1.2
            && split_z < 3.0
        {
            let int6: FxHashSet<String> = cands_omit
                .iter()
                .filter(|c| c.starts_with(chars[0]) && c.ends_with(chars[5]))
                .cloned()
                .collect();
            if let Some((best, bz, dlm)) = pick_best(
                &int6,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                5.2,
                1.5,
                4.0,
                1.00,
                None,
            ) {
                if !has_dl1_rival(
                    &chars,
                    &lower,
                    &best,
                    (bz - 1.3).max(2.5),
                    &cands_rep,
                    &cands_swap,
                    &cands_omit,
                    layout,
                    wf,
                ) {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "omit",
                        format!("typo:omit(int6-lowz, z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }

        // US len == 5 lowercase internal omission (`unque` -> `unique`)
        if layout == Layout::Us
            && !is_title
            && cur_z == 0.0
            && clen == 5
            && comp_z < 3.0
            && !(chars[4] == 's' && wf.zipf(&lower[..lower.len() - 1]) >= 2.0)
        {
            let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
            if cur_lm <= -2.30 {
                let int5: FxHashSet<String> = cands_omit
                    .iter()
                    .filter(|c| c.starts_with(chars[0]) && c.ends_with(chars[4]))
                    .cloned()
                    .collect();
                if let Some((best, bz, dlm)) = pick_best(
                    &int5,
                    &lower,
                    cur_z,
                    &mut cur_lm_cache,
                    wf,
                    lm,
                    4.70,
                    1.5,
                    2.8,
                    0.45,
                    Some(-2.10),
                ) {
                    let rival_floor = (bz - 1.3).max(2.5);
                    if !has_dl1_rival(
                        &chars, &lower, &best, rival_floor, &cands_rep, &cands_swap, &cands_omit,
                        layout, wf,
                    ) {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            &best,
                            "omit",
                            format!("typo:omit(int5, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                        );
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Stage 3: Single-char Insertion (`תכעסבי`->`תכעסי`, `prioroitized`->`prioritized`,
    // `winrdow`->`window`, `somethinge`->`something`, `whajt`->`what`,
    // `verificable`->`verifiable`)
    // -----------------------------------------------------------------------
    if layout == Layout::Il && cur_z == 0.0 && !cands_ins.is_empty() && !is_morph {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        // Deep-internal (i in 2..clen-1) adjacent-key fat-finger on severely garbled 6+ char Hebrew
        if clen >= 6 && cur_lm <= -3.75 {
            let mut il_deep: FxHashSet<String> = FxHashSet::default();
            for i in 2..clen - 1 {
                if keys_adjacent(chars[i], chars[i - 1], layout)
                    || keys_adjacent(chars[i], chars[i + 1], layout)
                {
                    let c = splice_delete(&chars, i);
                    if cands_ins.contains(&c) {
                        il_deep.insert(c);
                    }
                }
            }
            if let Some((best, bz, dlm)) = pick_best(
                &il_deep,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                3.0,
                1.3,
                3.0,
                0.35,
                None,
            ) {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "insert",
                    format!("typo:insert(il-deep, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }
    }

    if layout == Layout::Us && cur_z == 0.0 && !cands_ins.is_empty() && !is_strong_compound && !is_morph {
        let allow_long_low_z = !is_title && clen >= 9 && split_z < 3.0;
        let min_z_ins: f32 = if allow_long_low_z {
            2.2
        } else if clen >= 8 {
            2.9
        } else if clen == 7 {
            2.95
        } else if clen == 5 {
            5.0
        } else {
            3.8
        };
        let min_dlm_ins: f32 = if clen == 7 {
            0.28
        } else {
            (0.90 / clen as f32).max(0.10)
        };
        if let Some((best, bz, dlm)) = pick_best(
            &cands_ins,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            min_z_ins,
            1.3,
            3.0,
            min_dlm_ins,
            None,
        ) {
            let low_z_ok = bz >= 2.9
                || (best.ends_with(chars[clen - 1])
                    && dlm >= 0.30
                    && !det.ignore_words.contains(&best)
                    && !has_dl1_rival(
                        &chars,
                        &lower,
                        &best,
                        2.5,
                        &cands_rep,
                        &cands_swap,
                        &cands_omit,
                        layout,
                        wf,
                    ));
            if low_z_ok {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "insert",
                    format!("typo:insert(z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }

        // Long (7+ char) lowercase OOV adjacent-key internal insertion where the typo scores
        // phonotactically smoother than the real word (`expland` -> `expand`).
        if !is_title && clen >= 7 && split_z < 4.4 && comp_z < 3.0 {
            let has_attested_deriv_stem = [
                ("ers", true),
                ("er", true),
                ("ed", true),
                ("est", true),
                ("ing", false),
            ]
            .iter()
            .any(|&(suf, allow_iy)| {
                let Some(stem) = lower.strip_suffix(suf) else {
                    return false;
                };
                if stem.len() < 3 {
                    return false;
                }
                if wf.zipf(stem) >= 1.0 {
                    return true;
                }
                if allow_iy && stem.ends_with('i') {
                    let y_stem = format!("{}y", &stem[..stem.len() - 1]);
                    if wf.zipf(&y_stem) >= 1.0 {
                        return true;
                    }
                }
                let e_stem = format!("{stem}e");
                wf.zipf(&e_stem) >= 1.0
            });
            if !has_attested_deriv_stem {
                if let Some((best, bz, dlm)) = pick_best(
                    &cands_ins,
                    &lower,
                    cur_z,
                    &mut cur_lm_cache,
                    wf,
                    lm,
                    4.2,
                    1.3,
                    3.0,
                    -0.60,
                    Some(-2.30),
                ) {
                    if best.starts_with(chars[0])
                        && best.ends_with(chars[clen - 1])
                        && !det.ignore_words.contains(&best)
                        && !has_dl1_rival(
                            &chars,
                            &lower,
                            &best,
                            1.8,
                            &cands_rep,
                            &cands_swap,
                            &cands_omit,
                            layout,
                            wf,
                        )
                    {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            &best,
                            "insert",
                            format!("typo:insert(us7-smooth, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                        );
                    }
                }
            }
        }

        // 10+ char lowercase OOV English adjacent-key insertion (`prioroitized` -> `prioritized`)
        if !is_title && clen >= 10 && split_z < 3.0 {
            let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
            if cur_lm <= -2.15 {
                if let Some((best, bz, dlm)) = pick_best(
                    &cands_ins,
                    &lower,
                    cur_z,
                    &mut cur_lm_cache,
                    wf,
                    lm,
                    2.7,
                    1.5,
                    3.0,
                    0.35,
                    Some(-2.00),
                ) {
                    let other_z = (0..clen)
                        .map(|j| splice_delete(&chars, j))
                        .filter(|c| c != &best)
                        .map(|c| wf.zipf(&c))
                        .fold(0.0f32, f32::max);
                    if bz - other_z >= 1.5 {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            &best,
                            "insert",
                            format!("typo:insert(us10, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                        );
                    }
                }
            }
        }
    }

    // Long 8+ char lowercase strictly-OOV non-adjacent stray trailing letter (`somethinge` -> `something`)
    if layout == Layout::Us
        && !is_title
        && cur_z == 0.0
        && clen >= 8
        && !is_morph
        && split_z < 3.5
        && chars[clen - 1] != chars[clen - 2]
        && !matches!(chars[clen - 1], 's' | 'u' | 'a' | 'i' | 'o' | 'n' | 'y' | 'm' | 'z')
        && !keys_adjacent(chars[clen - 1], chars[clen - 2], Layout::Us)
    {
        let stem_tr: String = chars[..clen - 1].iter().collect();
        let bz_tr = wf.zipf(&stem_tr);
        if bz_tr >= 5.25 && !det.ignore_words.contains(&stem_tr) {
            let other_del_z = (0..clen - 1)
                .map(|j| wf.zipf(&splice_delete(&chars, j)))
                .fold(0.0f32, f32::max);
            let adj_sub_z = alphabet_chars(Layout::Us)
                .chars()
                .filter(|&c| keys_adjacent(c, chars[clen - 1], Layout::Us))
                .map(|c| wf.zipf(&format!("{stem_tr}{c}")))
                .fold(0.0f32, f32::max);
            if (bz_tr - other_del_z) >= 1.3 && (bz_tr - adj_sub_z) >= 1.3 {
                let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                if cur_lm <= -1.80 {
                    let best_lm = lm.mean_log_prob(&stem_tr);
                    let dlm = best_lm - cur_lm;
                    if best_lm >= -1.90 && dlm >= 0.48 {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            &stem_tr,
                            "insert",
                            format!("typo:insert(trail, z:0.0->{bz_tr:.1}, Δlm:{dlm:+.2})"),
                        );
                    }
                }
            }
        }
    }

    // Long 8+ char internal non-adjacent insertion, plus strict 7-char internal echo insertion (`reasoan`->`reason`).
    // Mirror Stage 1's `is_strong_compound` escape hatch for 8+ char US OOV internal echo insertions
    // (e.g. `thingking`->`thinking`, `happenend`->`happened`) when missing-space splitting does not apply.
    let allow_compound_echo_ins =
        is_strong_compound && layout == Layout::Us && !is_title && cur_z == 0.0 && clen >= 8;
    if !cands_ins_long.is_empty() && (!is_strong_compound || allow_compound_echo_ins) && !is_morph {
        let (min_z_long, min_dlm_long, max_cur_lm_long) = if allow_compound_echo_ins {
            (4.2, 0.35, None)
        } else if clen == 7 {
            (4.8, 0.55, Some(-2.40))
        } else if clen >= 9 && !is_title && layout == Layout::Us {
            (2.2, (1.50 / clen as f32).max(0.10), None)
        } else {
            (2.9, (1.50 / clen as f32).max(0.10), None)
        };
        let cur_lm_ok = max_cur_lm_long.map_or(true, |cap| {
            *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower)) <= cap
        });
        if cur_lm_ok {
            if let Some((best, bz, dlm)) = pick_best(
                &cands_ins_long,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                min_z_long,
                1.3,
                3.0,
                min_dlm_long,
                None,
            ) {
                let compound_echo_ok = !allow_compound_echo_ins
                    || ((1..clen - 1).any(|i| {
                        best.contains(chars[i]) && splice_delete(&chars, i) == best
                    }) && !det.ignore_words.contains(&best)
                        && det.suggest_missing_space_typo(keys, layout).is_none());
                let low_z_extra_ok = bz >= 2.9
                    || (dlm >= 0.30
                        && !has_dl1_rival(
                            &chars,
                            &lower,
                            &best,
                            2.5,
                            &cands_rep,
                            &cands_swap,
                            &cands_omit,
                            layout,
                            wf,
                        ));
                let rival_ok = compound_echo_ok
                    && low_z_extra_ok
                    && ((clen >= 8 && !allow_compound_echo_ins)
                        || !has_dl1_rival(
                            &chars,
                            &lower,
                            &best,
                            (bz - 1.3).max(2.5),
                            &cands_rep,
                            &cands_swap,
                            &cands_omit,
                            layout,
                            wf,
                        ));
                if rival_ok {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "insert",
                        format!("typo:insert(long, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }
    }

    // Productive `-ficable` -> `-fiable` orthographic interference (`verificable` -> `verifiable`,
    // `modificable` -> `modifiable`, `justificable` -> `justifiable`, `certificable` -> `certifiable`)
    if layout == Layout::Us
        && !is_title
        && cur_z == 0.0
        && clen >= 9
        && lower.ends_with("ficable")
    {
        let cand = format!("{}fiable", &lower[..lower.len() - 7]);
        let bz = wf.zipf(&cand);
        if bz >= 2.5
            && !has_dl1_rival(
                &chars, &lower, &cand, (bz - 1.0).max(2.0), &cands_rep, &cands_swap, &cands_omit,
                layout, wf,
            )
        {
            let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
            let dlm = lm.mean_log_prob(&cand) - cur_lm;
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &cand,
                "spell",
                format!("typo:spell(ficable, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
            );
        }
    }

    // Silent-e + `-ing` retention (`updateing` -> `updating`, `makeing` -> `making`, `useing` -> `using`).
    // `cur_z < 2.2 && (bz - cur_z) >= 2.8` catches web-noise typos like `makeing` while protecting real
    // `-eing` words (`being`, `seeing`, `agreeing`, `freeing`, `queueing`).
    if layout == Layout::Us
        && !is_title
        && cur_z < 2.2
        && clen >= 6
        && lower.ends_with("eing")
    {
        let stem_e = &lower[..lower.len() - 3];
        let cand = format!("{}ing", &lower[..lower.len() - 4]);
        let bz = wf.zipf(&cand);
        if wf.zipf(stem_e) >= 3.5
            && bz >= 3.5
            && (bz - cur_z) >= 2.8
            && !has_dl1_rival(
                &chars, &lower, &cand, (bz - 1.0).max(2.5), &cands_rep, &cands_swap, &cands_omit,
                layout, wf,
            )
        {
            let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
            let dlm = lm.mean_log_prob(&cand) - cur_lm;
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &cand,
                "spell",
                format!("typo:spell(silent-e-ing, z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
            );
        }
    }

    // Lowercase 4-char US internal adjacent-key fat-finger into ultra-high-freq 3-char word
    // (`fopr` -> `for`, `ytou` -> `you`). Verified 0-FP on all 78k dictionary OOV words and foreign/code terms.
    if layout == Layout::Us && !is_title && clen == 4 && cur_z == 0.0 && !is_morph {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        if cur_lm <= -3.20 {
            let mut cands_ins4: FxHashSet<String> = FxHashSet::default();
            for i in 1..3 {
                if keys_adjacent(chars[i], chars[i - 1], Layout::Us)
                    || keys_adjacent(chars[i], chars[i + 1], Layout::Us)
                {
                    let c = splice_delete(&chars, i);
                    if c != lower {
                        cands_ins4.insert(c);
                    }
                }
            }
            if let Some((best, bz, dlm)) = pick_best(
                &cands_ins4,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                6.4,
                1.5,
                6.4,
                1.20,
                Some(-2.10),
            ) {
                let del_swap_floor = (bz - 2.0).max(3.5);
                let has_struct_rival = cands_rep
                    .iter()
                    .chain(cands_swap.iter())
                    .chain(cands_omit.iter())
                    .any(|c| c != &best && c != &lower && wf.zipf(c) >= del_swap_floor)
                    || (0..clen).any(|j| {
                        let d = splice_delete(&chars, j);
                        d != best && d != lower && wf.zipf(&d) >= del_swap_floor
                    });
                let adj_sub_floor = (bz - 1.5).max(4.5);
                let alpha = alphabet_chars(Layout::Us);
                let has_adj_sub_rival = (0..clen).any(|j| {
                    alpha.chars().any(|ch| {
                        ch != chars[j]
                            && keys_adjacent(chars[j], ch, Layout::Us)
                            && {
                                let sub = splice_sub(&chars, j, ch);
                                sub != best && wf.zipf(&sub) >= adj_sub_floor
                            }
                    })
                });
                if !has_struct_rival && !has_adj_sub_rival {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "insert",
                        format!("typo:insert(ins4, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }
    }

    // Lowercase 5-char internal single-char insertion into ultra-high-freq 4-char word (`whajt` -> `what`)
    if layout == Layout::Us && !is_title && clen == 5 && cur_z < 2.6 && !is_morph {
        let mut cands_ins5: FxHashSet<String> = FxHashSet::default();
        for i in 1..4 {
            cands_ins5.insert(splice_delete(&chars, i));
        }
        cands_ins5.remove(&lower);
        let picked = pick_best(
            &cands_ins5,
            &lower,
            cur_z,
            &mut cur_lm_cache,
            wf,
            lm,
            6.5,
            1.3,
            3.9,
            0.40,
            None,
        )
        .or_else(|| {
            if cur_z == 0.0 {
                let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                if cur_lm <= -3.50 {
                    return pick_best(
                        &cands_ins5,
                        &lower,
                        cur_z,
                        &mut cur_lm_cache,
                        wf,
                        lm,
                        6.0,
                        1.3,
                        6.0,
                        1.50,
                        None,
                    );
                }
            }
            None
        });
        if let Some((best, bz, dlm)) = picked {
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &best,
                "insert",
                format!("typo:insert(ins5, z:{cur_z:.1}->{bz:.1}, Δlm:{dlm:+.2})"),
            );
        }
    }

    // -----------------------------------------------------------------------
    // Stage 4: Multi-edit / Rollover / Shifted-Double / Anchored Swap+Omit
    // -----------------------------------------------------------------------

    // Shifted-double typo on strictly-OOV 6+ char US words (`xxy` <-> `xyy` across adjacent keys,
    // e.g. `proceeses` -> `processes`, `scrool` -> `scroll`, `strret` -> `street`)
    if layout == Layout::Us && cur_z == 0.0 && clen >= 6 && !is_morph {
        let mut sd_cands: Vec<(f32, String)> = Vec::new();
        for i in 0..clen - 2 {
            let (a, b, c) = (chars[i], chars[i + 1], chars[i + 2]);
            let cand_opt = if a == b && b != c && keys_adjacent(a, c, Layout::Us) {
                let mut v = chars.clone();
                v[i + 1] = c;
                Some(v.into_iter().collect::<String>())
            } else if a != b && b == c && keys_adjacent(a, b, Layout::Us) {
                let mut v = chars.clone();
                v[i + 1] = a;
                Some(v.into_iter().collect::<String>())
            } else {
                None
            };
            if let Some(cand) = cand_opt {
                let z = wf.zipf(&cand);
                if z >= 3.5 && !sd_cands.iter().any(|(_, s)| s == &cand) {
                    sd_cands.push((z, cand));
                }
            }
        }
        if !sd_cands.is_empty() {
            sd_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (bz, ref best) = sd_cands[0];
            if sd_cands.len() == 1 || (bz - sd_cands[1].0) >= 1.0 {
                let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
                let best_lm = lm.mean_log_prob(best);
                if best_lm >= -2.30 {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        best,
                        "sub",
                        format!("typo:sub(shifted-dbl, z:0.0->{bz:.1}, Δlm:{:+.2})", best_lm - cur_lm),
                    );
                }
            }
        }
    }

    // 3-char cyclic rotation (`abc` -> `bca`/`cab`, e.g. `btho` -> `both`)
    if layout == Layout::Us && cur_z == 0.0 && clen >= 4 && !is_morph {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        if clen <= 6 && cur_lm <= -3.10 {
            let mut rot3: FxHashSet<String> = FxHashSet::default();
            for i in 1..clen - 2 {
                let (a, b, c) = (chars[i], chars[i + 1], chars[i + 2]);
                for perm in [[b, c, a], [c, a, b]] {
                    let mut s: String = chars[..i].iter().collect();
                    s.extend(perm);
                    s.extend(&chars[i + 3..]);
                    if s != lower {
                        rot3.insert(s);
                    }
                }
            }
            if let Some((best, bz, dlm)) = pick_best(
                &rot3,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                4.8,
                1.2,
                3.0,
                1.35,
                Some(-2.30),
            ) {
                return make_decision(
                    layout,
                    &raw,
                    lead,
                    core,
                    trail,
                    &best,
                    "rollover",
                    format!("typo:rollover(rot3, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                );
            }
        }
    }

    // 3-char reversal (`abc` -> `cba`, e.g. `ohsuld` -> `should`)
    if layout == Layout::Us && !is_title && cur_z == 0.0 && clen >= 5 && !is_morph && split_z < 3.3 {
        let mut rev3: FxHashSet<String> = FxHashSet::default();
        for i in 0..clen - 2 {
            if chars[i] != chars[i + 2] {
                let mut s: String = chars[..i].iter().collect();
                s.push(chars[i + 2]);
                s.push(chars[i + 1]);
                s.push(chars[i]);
                s.extend(&chars[i + 3..]);
                if s != lower {
                    rev3.insert(s);
                }
            }
        }
        let (min_z, min_dlm, min_blm, max_clm) = if clen == 5 {
            (5.2f32, 1.40f32, -2.00f32, -3.50f32)
        } else if clen == 6 {
            (4.5, 1.10, -2.10, -3.15)
        } else {
            (4.5, 0.95, -2.10, -2.95)
        };
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        if cur_lm <= max_clm {
            if let Some((best, bz, dlm)) = pick_best(
                &rev3,
                &lower,
                cur_z,
                &mut cur_lm_cache,
                wf,
                lm,
                min_z,
                1.2,
                min_z,
                min_dlm,
                Some(min_blm),
            ) {
                if !has_dl1_rival(
                    &chars, &lower, &best, 2.5, &cands_rep, &cands_swap, &cands_omit, layout, wf,
                ) {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &best,
                        "rollover",
                        format!("typo:rollover(rev3, z:0.0->{bz:.1}, Δlm:{dlm:+.2})"),
                    );
                }
            }
        }
    }

    // Anchored internal adjacent-swap + 1-char omission for 6+ char strictly-OOV lowercase US words
    // with collapsed word-ending phonotactics (e.g. `referh` -> `refresh`, `agasnt` -> `against`)
    if layout == Layout::Us
        && !is_title
        && cur_z == 0.0
        && clen >= 6
        && !is_morph
        && split_z < 3.0
        && !cands_swap.is_empty()
    {
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        if cur_lm <= -2.75 {
            let prefix_no_last: String = chars[..clen - 1].iter().collect();
            let cur_end2 = (clen + 1) as f32 * cur_lm
                - (clen - 1) as f32 * lm.prefix_mean_log_prob(&prefix_no_last);
            if cur_end2 <= -9.50 {
                let prefix3: String = chars[..3].iter().collect();
                let last_ch = chars[clen - 1];
                let retrieved = engine.retrieve_and_align(&lower, 32);
                let mut scored_so: Vec<(f32, f32, f32, String)> = Vec::new();
                let mut all_scores: Vec<(String, f32)> = Vec::new();
                for (cand, z, _) in retrieved {
                    if cand.chars().count() == clen + 1
                        && cand.starts_with(&prefix3)
                        && cand.ends_with(last_ch)
                        && dl_le(&lower, &cand, 2) == 2
                        && cands_swap.iter().any(|sw| is_subseq(sw, &cand))
                    {
                        let clm = lm.mean_log_prob(&cand);
                        let dlm = clm - cur_lm;
                        let sc = clm + 0.72 * z;
                        all_scores.push((cand.clone(), sc));
                        let c_chars: Vec<char> = cand.chars().collect();
                        let c_pre: String = c_chars[..clen].iter().collect();
                        let tgt_end2 = (clen + 2) as f32 * clm
                            - clen as f32 * lm.prefix_mean_log_prob(&c_pre);
                        if clm >= -2.35
                            && dlm >= 0.50
                            && tgt_end2 >= -6.50
                            && (tgt_end2 - cur_end2) >= 3.0
                        {
                            scored_so.push((sc, z, dlm, cand));
                        }
                    }
                }
                if !scored_so.is_empty() {
                    scored_so.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let (best_sc, best_z, dlm_so, ref best_so) = scored_so[0];
                    let margin_ok = all_scores
                        .iter()
                        .all(|(c2, sc2)| c2 == best_so || (best_sc - sc2) >= 0.50);
                    // Guard against plausible DL=1 rivals (excluding non-adjacent trailing deletions like `refer` for `referh`)
                    let mut has_plausible_dl1 = false;
                    for c in cands_rep.iter().chain(cands_swap.iter()).chain(cands_omit.iter()) {
                        if wf.zipf(c) >= 2.5 {
                            has_plausible_dl1 = true;
                            break;
                        }
                    }
                    if !has_plausible_dl1 {
                        for c in &cands_ins {
                            if wf.zipf(c) >= 2.5 {
                                has_plausible_dl1 = true;
                                break;
                            }
                        }
                    }
                    if margin_ok && !has_plausible_dl1 {
                        return make_decision(
                            layout,
                            &raw,
                            lead,
                            core,
                            trail,
                            best_so,
                            "edit2",
                            format!("typo:edit2(swap+omit, z:0.0->{best_z:.1}, Δlm:{dlm_so:+.2})"),
                        );
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Stage 5: Generalized Learned Neural TypoMLP v2 (Lexical + Edit-Site Timing
    //          + Deconfounded Context) & Long Multi-Edit OOV Recovery
    // -----------------------------------------------------------------------
    if let (Some(pred), Some(scorer)) = (
        engine.predict_with_context(
            &lower,
            cur_z,
            lm,
            det.ctx(layout),
            prev_words,
            core_timing.as_ref(),
            16,
        ),
        engine.scorer.as_ref(),
    ) {
        if is_us_uk_spelling_twin(&lower, &pred.target)
            || is_foreign_cognate_twin(&lower, &pred.target)
        {
            return None;
        }
        if is_morph && pred.prob < 0.985 {
            return None;
        }
        if split_z >= 4.4 && pred.prob < 0.98 {
            return None;
        }

        let threshold = scorer.threshold.max(0.82);
        let cur_lm = *cur_lm_cache.get_or_insert_with(|| lm.mean_log_prob(&lower));
        let tgt_lm = lm.mean_log_prob(&pred.target);
        let delta_lm = tgt_lm - cur_lm;
        let first_match = lower.chars().next() == pred.target.chars().next();
        let last_match = lower.chars().last() == pred.target.chars().last();
        let strong_oov_1edit = cur_z == 0.0
            && first_match
            && pred.align.dl_ops == 1
            && pred.align.cost <= 0.85
            && pred.target_zipf >= 4.0
            && delta_lm >= 0.65
            && pred.prob >= 0.65
            && pred.runner_up_align.map_or(true, |r| {
                r.cost >= pred.align.cost + 0.30 || pred.target_zipf >= pred.runner_up_zipf + 1.5
            });
        let strong_oov_long_1edit = layout == Layout::Us
            && !is_title
            && cur_z == 0.0
            && clen >= 9
            && !is_morph
            && split_z < 3.0
            && first_match
            && pred.align.dl_ops == 1
            && pred.align.cost <= 0.60
            && pred.prob >= 0.90
            && delta_lm >= 0.45
            && pred.target_zipf >= 2.0
            && pred.runner_up_align.map_or(true, |r| r.cost >= pred.align.cost + 0.50);
        let strong_he_oov_adj_ins = layout == Layout::Il
            && cur_z == 0.0
            && clen >= 7
            && !is_morph
            && split_z < 3.0
            && first_match
            && pred.align.dl_ops == 1
            && (pred.align.ins_adj + pred.align.ins_dbl_adj) == 1
            && pred.align.cost <= 0.60
            && ((pred.prob >= 0.92 && delta_lm >= 0.25 && pred.target_zipf >= 4.0)
                || (pred.align.ins_dbl_adj == 1
                    && pred.align.cost <= 0.40
                    && pred.prob >= 0.84
                    && delta_lm >= 0.35
                    && pred.target_zipf >= 4.2))
            && pred.runner_up_align.map_or(true, |r| r.cost >= pred.align.cost + 0.50);
        let strong_he_oov_swap = layout == Layout::Il
            && cur_z == 0.0
            && clen >= 7
            && !is_morph
            && split_z < 3.0
            && first_match
            && pred.align.dl_ops == 1
            && (pred.align.swap_xhand + pred.align.swap_shand) == 1
            && pred.align.cost <= 0.45
            && pred.prob >= 0.88
            && delta_lm >= 0.15
            && pred.target_zipf >= 3.4
            && pred.runner_up_align.map_or(true, |r| r.cost >= pred.align.cost + 0.50);
        let strong_oov_long_edit2 = cur_z == 0.0
            && !is_title
            && clen >= 8
            && !is_morph
            && split_z < 3.0
            && first_match
            && ((pred.align.dl_ops == 2
                && pred.target_zipf >= 4.0
                && ((pred.align.cost <= 1.15
                    && pred.prob >= 0.82
                    && delta_lm >= 1.00
                    && pred
                        .runner_up_align
                        .is_none_or(|r| r.cost >= pred.align.cost + 0.45))
                    || (clen >= 9
                        && pred.align.cost <= 1.35
                        && pred.prob >= 0.95
                        && delta_lm >= 0.75
                        && pred
                            .runner_up_align
                            .is_none_or(|r| r.cost >= pred.align.cost + 0.70))))
                || (clen >= 9
                    && last_match
                    && (pred.align.swap_xhand + pred.align.swap_shand + pred.align.rot3_cnt >= 1
                        || (pred.align.del_dbl >= 1 && pred.align.ins_echo >= 1))
                    && delta_lm >= 0.80
                    && ((pred.align.dl_ops == 2
                        && pred.align.cost <= 1.25
                        && pred.prob >= 0.96
                        && pred.target_zipf >= 3.0
                        && pred
                            .runner_up_align
                            .is_none_or(|r| r.cost >= pred.align.cost + 0.50))
                        || (pred.align.dl_ops == 3
                            && pred.align.cost <= 1.80
                            && pred.prob >= 0.985
                            && pred.target_zipf >= 2.5
                            && pred
                                .runner_up_align
                                .is_none_or(|r| r.cost >= pred.align.cost + 0.70)))));
        // General long multi-edit OOV recovery (e.g. `woporutniieties -> opportunities`,
        // `sentencneic -> sentence`, `ofperfet -> perfect`): relaxes blunt dl_ops<=4 /
        // max_cost<=2.25 caps ONLY when CharLM collapse + high target Zipf + strong
        // deconfounded context (or wide standalone cost uniqueness on 10+ char words) agree.
        let has_closer_anagram_real = cands_swap.iter().any(|c| wf.zipf(c) >= 1.5)
            || (0..clen.saturating_sub(2)).any(|i| {
                let mut s = chars.clone();
                let (a, b, c) = (s[i], s[i + 1], s[i + 2]);
                s[i] = b;
                s[i + 1] = c;
                s[i + 2] = a;
                let c1: String = s.iter().collect();
                if c1 != lower && wf.zipf(&c1) >= 1.5 {
                    return true;
                }
                s[i] = c;
                s[i + 1] = a;
                s[i + 2] = b;
                let c2: String = s.into_iter().collect();
                c2 != lower && wf.zipf(&c2) >= 1.5
            });
        let strong_long_multiedit_oov = layout == Layout::Us
            && !is_title
            && cur_z == 0.0
            && clen >= 8
            && !is_morph
            && split_z < 3.3
            && (3..=6).contains(&pred.align.dl_ops)
            && pred.align.cost <= 3.85
            && pred.target_zipf >= 4.2
            && cur_lm <= -2.75
            && tgt_lm >= -1.80
            && delta_lm >= 1.15
            && !det.ignore_words.contains(&pred.target)
            && !has_closer_anagram_real
            && ((clen >= 10
                && delta_lm >= 1.40
                && pred
                    .runner_up_align
                    .is_none_or(|r| r.cost >= pred.align.cost + 1.50))
                || (pred.ctx_lp.is_some_and(|lp| lp >= -16.0)
                    && pred.ctx_margin.is_some_and(|m| m >= 3.0)));
        // Causal edit-site rollover confirmation on borderline 1-2 edit OOVs (0-FP guarded:
        // requires strong rollover at the exact aligned edit site + clear lexical/CharLM signal).
        let timing_confirmed_oov = layout == Layout::Us
            && !is_title
            && cur_z == 0.0
            && clen >= 6
            && !is_morph
            && split_z < 3.0
            && pred.evidence[0] >= 0.45
            && pred.align.dl_ops <= 2
            && pred.align.cost <= 1.35
            && pred.target_zipf >= 3.8
            && cur_lm <= -2.55
            && delta_lm >= 0.55
            && pred.prob >= 0.75
            && pred
                .runner_up_align
                .is_none_or(|r| r.cost >= pred.align.cost + 0.35 || pred.ctx_margin.is_some_and(|m| m >= 2.5));
        let strong_oov_swap_or_double = cur_z == 0.0
            && first_match
            && pred.align.cost <= 0.90
            && (pred.align.swap_xhand + pred.align.swap_shand > 0
                || pred.align.ins_dbl_adj + pred.align.ins_echo + pred.align.del_dbl > 0)
            && pred.target_zipf >= 4.2
            && delta_lm >= 0.70
            && pred.prob >= 0.60;
        let strong_oov_rot3 = cur_z == 0.0
            && clen >= 6
            && first_match
            && pred.align.rot3_cnt == 1
            && pred.align.dl_ops == 2
            && pred.align.cost <= 0.95
            && pred.target_zipf >= 3.0
            && delta_lm >= 0.75
            && pred.prob >= 0.85
            && pred.runner_up_align.map_or(true, |r| r.cost >= pred.align.cost + 0.50);
        let strong_low_zipf_1edit = cur_z <= 2.8
            && first_match
            && pred.align.dl_ops == 1
            && pred.align.del_dbl == 1
            && pred.target_zipf >= 5.0
            && pred.target_zipf >= cur_z + 2.6
            && delta_lm >= 0.35
            && pred.runner_up_align.map_or(true, |r| {
                r.cost >= pred.align.cost + 0.25 || pred.target_zipf >= pred.runner_up_zipf + 1.5
            });

        // Guard against leading-char protected prefix false positives (e.g. `hjudgement` -> `judgement`)
        let lead_protected = layout == Layout::Us
            && !first_match
            && pred.align.dl_ops == 1
            && pred.target.chars().count() + 1 == clen
            && US_LEAD_INS_PROTECTED.contains(chars[0])
            && pred.prob < threshold;

        // Allow one adjacent-key substitution below the global threshold
        // only with independent character-model and frequency support.
        let nearby = !is_title
            && cur_z == 0.0
            && split_z < 3.3
            && pred.align.dl_ops == 1
            && pred.align.sub_adj == 1
            && pred.prob >= 0.82
            && delta_lm >= 0.6
            && pred.target_zipf >= 4.0
            && !det.ignore_words.contains(&pred.target);
        if !lead_protected
            && (pred.prob >= threshold
                || nearby
                || strong_oov_1edit
                || strong_oov_long_1edit
                || strong_he_oov_adj_ins
                || strong_he_oov_swap
                || strong_oov_long_edit2
                || strong_long_multiedit_oov
                || timing_confirmed_oov
                || strong_oov_swap_or_double
                || strong_oov_rot3
                || strong_low_zipf_1edit)
            && pred.target_zipf >= cur_z + 1.4
        {
            let kind = if pred.align.swap_xhand + pred.align.swap_shand > 0 {
                "swap"
            } else if pred.align.del_cnt > 0 && pred.align.dl_ops == 1 {
                "omit"
            } else if pred.align.ins_dbl_adj + pred.align.ins_adj + pred.align.ins_echo > 0
                && pred.align.dl_ops == 1
            {
                "insert"
            } else if pred.align.dl_ops >= 2 {
                "edit2"
            } else {
                "sub"
            };
            return make_decision(
                layout,
                &raw,
                lead,
                core,
                trail,
                &pred.target,
                kind,
                format!(
                    "typo:{kind}(p={:.2}, z:{cur_z:.1}->{:.1}, cost={:.2})",
                    pred.prob, pred.target_zipf, pred.align.cost
                ),
            );
        }

        // Tokenization-deconfounded contextual OOV rescue when MLP is borderline
        // (uses ctx_lp & raw rival lp margin rather than BPE-fragmented raw ctx_gain!).
        if !prev_words.is_empty()
            && cur_z == 0.0
            && pred.prob >= 0.45
            && pred.align.cost <= 1.2
            && delta_lm >= 0.35
        {
            if let Some(lp) = pred.ctx_lp {
                let min_rival_margin = if pred.align.dl_ops >= 2 { 2.5 } else { 1.5 };
                let raw_margin_ok = pred
                    .raw_ctx_lp_margin
                    .map_or(true, |rm| rm >= min_rival_margin);
                let joint_margin_ok = pred
                    .ctx_margin
                    .map_or(true, |jm| jm >= min_rival_margin);
                if lp >= -10.5 && raw_margin_ok && joint_margin_ok {
                    return make_decision(
                        layout,
                        &raw,
                        lead,
                        core,
                        trail,
                        &pred.target,
                        "ctx",
                        format!(
                            "typo:ctx(p={:.2}, lp={lp:.1}, m={:+.1})",
                            pred.prob,
                            pred.raw_ctx_lp_margin.unwrap_or(0.0)
                        ),
                    );
                }
            }
        }
    }

    // Contextual rescue for rare / web-noise words (0 < cur_z < 3.05) that fell through OOV rules
    // (e.g. `and weer` -> `were`, `i anm` -> `am`, `confirm you relased` -> `released`, `users gert` -> `get`)
    if layout == Layout::Us
        && !prev_words.is_empty()
        && cur_z > 0.0
        && cur_z < 3.05
        && !is_valid_morph_form(&lower, layout, &engine.index.word_to_zipf, false)
    {
        if let Some(ctx_dec) = try_context_real_word_fix(
            det, &raw, lead, core, trail, &lower, cur_z, layout, prev_words,
        ) {
            return Some(ctx_dec);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_match_python_semantics() {
        assert_eq!(dedup_skeleton("dillema"), "dilema");
        assert_eq!(dedup_skeleton("dilemma"), "dilema");
        assert_eq!(vowel_runs("dillema"), vec!["i", "e", "a"]);

        assert!(is_key_chatter_of("suggggeestions", "suggestions"));
        assert!(is_key_chatter_of("commmmments", "comments"));
        assert!(!is_key_chatter_of("gooood", "good"));
        assert!(!is_key_chatter_of("pleeease", "please"));
        assert!(!is_key_chatter_of("yessss", "yes"));

        assert_eq!(dl_le("referh", "refresh", 2), 2);
        assert_eq!(dl_le("movei", "movie", 2), 1);
        assert_eq!(dl_le("abcdef", "xyz", 2), 3);

        assert!(is_subseq("refreh", "refresh"));
        assert!(!is_subseq("referh", "refresh"));

        let strips = hebrew_proclitic_strips("והשלום", 3, 3);
        assert_eq!(
            strips,
            vec![
                ("".to_string(), "והשלום".to_string()),
                ("ו".to_string(), "השלום".to_string()),
                ("וה".to_string(), "שלום".to_string()),
                ("והש".to_string(), "לום".to_string()),
            ]
        );

        assert_eq!(en_lower_acronym_typo("ptla"), Some("ptal"));
        assert_eq!(en_lower_acronym_typo("lgmt"), Some("lgtm"));
        assert_eq!(en_lower_acronym_typo("tdlr"), Some("tldr"));
        assert_eq!(en_lower_acronym_typo("PTLA"), None);

        let chars = |s: &str| s.chars().collect::<Vec<char>>();
        assert_eq!(disjoint_adj_swap_count(&chars("shoudlnt"), &chars("shouldnt")), Some(1));
        assert_eq!(disjoint_adj_swap_count(&chars("woudltn"), &chars("wouldnt")), Some(2));
        assert_eq!(disjoint_adj_swap_count(&chars("wouldnt"), &chars("wouldnt")), None);
        assert_eq!(disjoint_adj_swap_count(&chars("owudltn"), &chars("wouldnt")), None);
    }
}
