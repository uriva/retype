//! Full layout-switching heuristics ported from Python `retype/detector.py` (commit `4fdee7f`).
//!
//! Includes:
//! - Word-boundary layout detection (`detect_switch`) with sigil/slash/dash peeling,
//!   IL->US domain detection, compound/sofit/acronym handling, expressive elongation
//!   recovery (`pgnnhho -> פעמיים`, `hhtkkv -> ייאללה`), known site/tool rules (`טמקא -> ynet`),
//!   and OOV US->IL transliteration recovery (`rhbpuav -> רינפושה`).
//! - Multi-word Bayesian sequence detection (`detect_sequence`).
//! - Live mid-word prefix detection (`detect_prefix`) and O(1)/O(log N) prefix tables.
//! - Retroactive previous-word back-correction (`back_correct_keys`, `should_back_correct`).
//! - Hebrew proclitic prefix helpers (`ב-github`, `ש-worker`).

use rustc_hash::FxHashSet;
use std::sync::OnceLock;

use crate::detector::{LanguageDetector, SwitchDecision};
use crate::keycodes::{render_keystrokes, string_to_keystrokes, KeyStroke, Layout};
use crate::wordfreq::WordFreqTable;

pub const ZIPF_WEIGHT: f32 = 0.75;
pub const SWITCH_MARGIN: f32 = 2.05;
pub const MIN_TARGET_LM: f32 = -3.85;

#[derive(Debug, Clone)]
pub struct CandidateScore {
    pub layout: Layout,
    pub text: String,
    pub lm_score: f32,
    pub zipf: f32,
    pub total: f32,
}

pub(crate) struct PrefixIndex {
    prefs: FxHashSet<String>,
    common_prefs: FxHashSet<String>,
    deep_words: Vec<String>,
}

static PREFIX_INDEX_US: OnceLock<PrefixIndex> = OnceLock::new();
static PREFIX_INDEX_IL: OnceLock<PrefixIndex> = OnceLock::new();
static PREFIX_INDEX_RU: OnceLock<PrefixIndex> = OnceLock::new();

fn build_prefix_index(wf: &WordFreqTable, layout: Layout) -> PrefixIndex {
    let top_n = 50_000usize.min(wf.words.len());
    let common_min_zipf = 3.2f32;
    let min_len = 3usize;
    let max_len = 12usize;

    let mut prefs = FxHashSet::default();
    let mut common_prefs = FxHashSet::default();

    for (w, _) in &wf.words[..top_n] {
        let char_count = w.chars().count();
        let n = char_count.min(max_len);
        if n < min_len {
            continue;
        }
        let is_common = wf.zipf(w) >= common_min_zipf;
        let mut byte_end = 0usize;
        for (idx, ch) in w.chars().enumerate() {
            byte_end += ch.len_utf8();
            let k = idx + 1;
            if k >= min_len && k <= n {
                let p = &w[..byte_end];
                if !prefs.contains(p) {
                    prefs.insert(p.to_string());
                }
                if is_common && !common_prefs.contains(p) {
                    common_prefs.insert(p.to_string());
                }
            }
            if k >= n {
                break;
            }
        }
    }

    let deep_n = match layout {
        Layout::Us => 100_000usize,
        Layout::Il | Layout::Ru => 200_000usize,
    }
    .min(wf.words.len());

    let mut deep_words: Vec<String> = wf.words[..deep_n]
        .iter()
        .filter(|(w, _)| w.chars().count() >= 5)
        .map(|(w, _)| w.clone())
        .collect();
    deep_words.sort();

    PrefixIndex {
        prefs,
        common_prefs,
        deep_words,
    }
}

/// Built on first use; [`LanguageDetector::load`] does that at startup.
pub(crate) fn prefix_index(wf: &WordFreqTable, layout: Layout) -> &'static PrefixIndex {
    match layout {
        Layout::Us => PREFIX_INDEX_US.get_or_init(|| build_prefix_index(wf, Layout::Us)),
        Layout::Il => PREFIX_INDEX_IL.get_or_init(|| build_prefix_index(wf, Layout::Il)),
        Layout::Ru => PREFIX_INDEX_RU.get_or_init(|| build_prefix_index(wf, Layout::Ru)),
    }
}

#[inline]
fn is_non_prose_char(c: char) -> bool {
    matches!(
        c,
        '0'..='9'
            | '_'
            | '@'
            | '='
            | '+'
            | '*'
            | '&'
            | '|'
            | '$'
            | '#'
            | '%'
            | '^'
            | '~'
            | '\\'
            | '<'
            | '>'
    )
}

/// Shifted US keys that map to uppercase Cyrillic letters on Russian ЙЦУКЕН
/// (`<`->`Б`, `>`->`Ю`, `~`->`Ё`, `:`->`Ж`).
#[inline]
fn is_ru_shifted_letter_key(c: char) -> bool {
    matches!(c, '<' | '>' | '~' | ':')
}

/// Shifted US keys that map to Russian outer prose punctuation on ЙЦУКЕН
/// (`@`->`"`, `$`->`;`, `^`->`:`, `&`->`?`).
#[inline]
fn is_ru_shifted_punct_key(c: char) -> bool {
    matches!(c, '@' | '$' | '^' | '&')
}

/// Non-prose characters that are never part of a word even when targeting Russian.
#[inline]
fn is_always_non_prose_char(c: char) -> bool {
    is_non_prose_char(c) && !is_ru_shifted_letter_key(c) && !is_ru_shifted_punct_key(c)
}

/// True when `core` is TitleCase (first alphabetic char uppercase, remaining alphabetic chars lowercase).
fn is_title_case(core: &str) -> bool {
    let mut alpha = core.chars().filter(|c| c.is_alphabetic());
    let Some(first) = alpha.next() else {
        return false;
    };
    first.is_uppercase() && alpha.all(char::is_lowercase)
}

/// True when `core` has natural Russian prose casing: all-lowercase, TitleCase, or ALL-CAPS.
/// Rejects mixed-case artifacts like `<div>` (`БвшмЮ`), `key:value` (`лунЖмфдгу`), `:emoji:` (`ЖуьщошЖ`).
fn has_valid_cyrillic_case(core: &str) -> bool {
    let mut alpha = core.chars().filter(|c| c.is_alphabetic());
    let Some(first) = alpha.next() else {
        return false;
    };
    let rest_has_upper = alpha.clone().any(char::is_uppercase);
    if !rest_has_upper {
        return true;
    }
    first.is_uppercase() && alpha.all(char::is_uppercase)
}

/// Validate a US-typed token containing shifted Cyrillic letter or Russian punctuation keys
/// (`<`, `>`, `~`, `:`, `@`, `$`, `^`, `&`) before allowing a US->RU switch.
/// Keeps HTML tags (`<div>`, `<T>`), `:emoji:`, `key:value`, emails (`a@b.com`),
/// shell vars (`$HOME`), and code operators (`a&b`, `x<y`) untouched.
fn is_valid_us_to_ru_shifted_token(us_text: &str, ru_text: &str) -> bool {
    if (us_text.starts_with('<') && us_text.ends_with('>'))
        || (us_text.starts_with(':') && us_text.ends_with(':'))
    {
        return false;
    }
    let ru_core = strip_outer_punct(ru_text, Layout::Ru);
    is_clean_script_token(ru_core, Layout::Ru) && has_valid_cyrillic_case(ru_core)
}

/// True when a 2-char Russian target core comes from a US token containing punctuation
/// (e.g. `e[`, `f[`, `b[`, `e;`, `'a`, `l'`, `[f`, `;t`, `` t` ``, `e.`, `a,`).
#[inline]
fn is_ru_2char_punct_fragment(us_text: &str, tgt_core_len: usize) -> bool {
    tgt_core_len == 2
        && us_text
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .count()
            < 2
}

#[inline]
fn is_leading_sigil(c: char) -> bool {
    matches!(c, '@' | '#' | ':' | '(' | ')')
}

#[inline]
fn is_hebrew_sofit(c: char) -> bool {
    matches!(c, 'ך' | 'ם' | 'ן' | 'ף' | 'ץ')
}

#[inline]
fn hebrew_sofit_to_medial(c: char) -> char {
    match c {
        'ך' => 'כ',
        'ם' => 'מ',
        'ן' => 'נ',
        'ף' => 'פ',
        'ץ' => 'צ',
        _ => c,
    }
}

#[inline]
fn is_hebrew_proclitic_char(c: char) -> bool {
    matches!(c, 'מ' | 'ש' | 'ה' | 'ו' | 'כ' | 'ל' | 'ב')
}

#[inline]
fn is_hebrew_letter(c: char) -> bool {
    ('\u{05d0}'..='\u{05ea}').contains(&c)
}

#[inline]
fn is_cyrillic_letter(c: char) -> bool {
    ('\u{0410}'..='\u{044f}').contains(&c) || matches!(c, 'Ё' | 'ё')
}

fn has_nonfinal_hebrew_sofit(s: &str) -> bool {
    let mut it = s.chars();
    let mut prev = match it.next() {
        Some(c) => c,
        None => return false,
    };
    for c in it {
        if is_hebrew_sofit(prev) {
            return true;
        }
        prev = c;
    }
    false
}

/// True if `text` is a 1-2 char Hebrew proclitic prefix (`משהוכלב`) that attaches via `-`
/// to foreign/English words (e.g. `ש-worker`, `ב-github`, `ה-backend`, `שה-server`).
pub fn is_hebrew_proclitic_str(text: &str) -> bool {
    let len = text.chars().count();
    (1..=2).contains(&len) && text.chars().all(is_hebrew_proclitic_char)
}

/// True when `keys` typed in `current_layout` form a 1-2 char Hebrew proclitic prefix
/// right before a `-` separator (e.g. `ב-github`, `ש-worker`).
pub fn is_hebrew_proclitic_prefix(keys: &[KeyStroke], current_layout: Layout) -> bool {
    if current_layout != Layout::Il || !(1..=2).contains(&keys.len()) {
        return false;
    }
    let text = render_keystrokes(keys, Layout::Il);
    is_hebrew_proclitic_str(&text)
}

const TECH_COMPOUND_SUFFIXES: &[&str] = &[
    "db", "js", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm", "mcp",
];

const TARGET_COMPOUND_BLOCK_PARTS: &[&str] = &[
    "that", "this", "with", "from", "have", "were", "been", "they", "them", "what", "when", "will",
    "ones", "once", "than", "then", "into", "onto", "very", "just", "some", "more", "most", "also",
    "only", "such", "does", "cant",
];

const IL_TO_US_COMMON_TLDS: &[&str] = &[
    "com", "org", "net", "edu", "gov", "io", "ai", "co", "me", "cc", "dev", "app", "sh", "gg",
    "tv", "uk", "il", "ru", "xyz", "so", "to", "ly", "us", "de", "fr", "ca", "info", "biz", "tech",
    "site", "cloud", "pro", "run", "bot", "page", "link", "news", "live", "fun", "store", "shop",
    "club", "online", "space", "world", "work", "tools", "design", "studio", "agency", "digital",
    "media", "network", "systems", "email", "chat", "social", "video", "audio", "music", "blog",
    "wiki", "docs", "help", "today", "now", "new", "top", "vip", "one", "wtf", "lol", "fm", "am",
    "eu", "be", "vc", "gl", "md", "nl", "se", "no", "ch", "pl", "jp", "kr", "cn", "in", "au", "nz",
    "br", "mx", "es", "it", "is", "at",
];

const IL_TO_US_SLD_SECOND: &[&str] = &["co", "org", "ac", "gov", "net", "com"];
const IL_TO_US_UNAMBIG_SHORT_TLDS: &[&str] = &[
    "com", "org", "net", "io", "dev", "app", "xyz", "gov", "edu",
];

const KNOWN_MODERN_TOOLS: &[&str] = &["chatgpt", "kubectl", "pytest", "pnpm", "tmux"];

/// Strip natural outer punctuation per layout (asymmetric lead/trail matching Python `_strip_outer_punct`).
pub fn strip_outer_punct(text: &str, layout: Layout) -> &str {
    let lead_fn = |c: char| match layout {
        Layout::Us => matches!(c, '(' | '[' | '"' | '{' | '\''),
        Layout::Il | Layout::Ru => matches!(c, '(' | '[' | '"' | '{'),
    };
    let trail_fn = |c: char| match layout {
        Layout::Us => matches!(
            c,
            '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '"' | '\''
        ),
        Layout::Il | Layout::Ru => matches!(
            c,
            '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '"'
        ),
    };
    text.trim_start_matches(lead_fn).trim_end_matches(trail_fn)
}

/// Verify `core` only uses valid script characters for `layout` before querying wordfreq.
pub fn is_clean_script_token(core: &str, layout: Layout) -> bool {
    if core.is_empty() {
        return false;
    }
    match layout {
        Layout::Us => {
            if core.starts_with('\'') || core.starts_with('-') || core.ends_with('-') {
                return false;
            }
            core.chars()
                .all(|c| c.is_ascii_alphabetic() || c == '\'' || c == '-')
        }
        Layout::Il => {
            if core.starts_with('\'')
                || core.starts_with('"')
                || core.starts_with('-')
                || core.ends_with('-')
            {
                return false;
            }
            core.chars()
                .all(|c| is_hebrew_letter(c) || c == '\'' || c == '"' || c == '-')
        }
        Layout::Ru => {
            if core.starts_with('-') || core.ends_with('-') {
                return false;
            }
            core.chars().all(|c| is_cyrillic_letter(c) || c == '-')
        }
    }
}

/// Skip programming identifiers like `camelCase` or `getElementById`.
pub fn is_camel_case(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 3 {
        return false;
    }
    let has_lower = chars.iter().any(|c| c.is_lowercase());
    let has_upper = chars.iter().any(|c| c.is_uppercase());
    if !has_lower || !has_upper {
        return false;
    }
    // TitleCase like "Hello" is not camelCase
    if chars[0].is_uppercase() && chars[1..].iter().all(|c| !c.is_alphabetic() || c.is_lowercase())
    {
        return false;
    }
    chars.iter().any(|c| c.is_ascii_lowercase())
        && chars[1..].iter().any(|c| c.is_ascii_uppercase())
}

/// Generate deduplicated variants of an expressively stretched word (e.g. `סבבבה` -> `["סבבה", "סבה"]`,
/// `טובבב` -> `["טוב", "טובב"]`, `ייאללה` -> `["יאלה", "יאללה", "ייאלה"]`, `פעממיים` -> `["פעמיים", "פעמים", "פעממים"]`).
/// Requires at least one run of 3+ identical chars or at least two doubled runs.
pub fn collapse_elongated_variants(s: &str) -> Vec<String> {
    let mut runs: Vec<(char, usize)> = Vec::new();
    for ch in s.chars() {
        if let Some(last) = runs.last_mut() {
            if last.0 == ch {
                last.1 += 1;
                continue;
            }
        }
        runs.push((ch, 1));
    }

    let has_triple = runs.iter().any(|&(_, cnt)| cnt >= 3);
    if !has_triple {
        let dbl_count = runs.iter().filter(|&&(_, cnt)| cnt >= 2).count();
        if dbl_count < 2 {
            return Vec::new();
        }
    }

    let mut choices: Vec<Vec<String>> = Vec::with_capacity(runs.len());
    let mut var_runs = 0usize;
    for &(ch, cnt) in &runs {
        if cnt >= 3 {
            let one = ch.to_string();
            let mut two = String::with_capacity(ch.len_utf8() * 2);
            two.push(ch);
            two.push(ch);
            choices.push(vec![one, two]);
            var_runs += 1;
        } else if cnt == 2 {
            let one = ch.to_string();
            let mut two = String::with_capacity(ch.len_utf8() * 2);
            two.push(ch);
            two.push(ch);
            choices.push(vec![two, one]);
            var_runs += 1;
        } else {
            choices.push(vec![ch.to_string()]);
        }
    }

    if var_runs == 0 || var_runs > 4 {
        return Vec::new();
    }

    let mut out_set: FxHashSet<String> = FxHashSet::default();
    let mut acc = vec![String::new()];
    for group in &choices {
        let mut next = Vec::with_capacity(acc.len() * group.len());
        for prefix in &acc {
            for part in group {
                let mut combined = String::with_capacity(prefix.len() + part.len());
                combined.push_str(prefix);
                combined.push_str(part);
                next.push(combined);
            }
        }
        acc = next;
    }

    for cand in acc {
        if cand != s && cand.chars().count() >= 3 {
            out_set.insert(cand);
        }
    }

    let mut out: Vec<String> = out_set.into_iter().collect();
    out.sort();
    out
}

fn has_triple_run(s: &str) -> bool {
    let mut prev: Option<char> = None;
    let mut cnt = 0usize;
    for ch in s.chars() {
        if prev == Some(ch) {
            cnt += 1;
            if cnt >= 3 {
                return true;
            }
        } else {
            prev = Some(ch);
            cnt = 1;
        }
    }
    false
}

fn distinct_char_count(s: &str) -> usize {
    let mut seen: FxHashSet<char> = FxHashSet::default();
    for ch in s.chars() {
        seen.insert(ch);
    }
    seen.len()
}

fn has_leading_run_en_word(wf_en: &WordFreqTable, word: &str) -> bool {
    let bytes = word.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    let run_len = bytes.iter().take_while(|&&b| b == first).count();
    if run_len < 3 {
        return false;
    }
    let tail = &word[run_len..];
    tail.len() >= 2 && wf_en.zipf(tail) >= 4.5
}

fn target_compound_zipf(wf_en: &WordFreqTable, word: &str) -> f32 {
    if !word.is_ascii() || word.len() < 7 {
        return 0.0;
    }
    let mut best = 0.0f32;
    if word.len() >= 8 {
        for i in 4..=(word.len() - 4) {
            let p1 = &word[..i];
            let p2 = &word[i..];
            if TARGET_COMPOUND_BLOCK_PARTS.contains(&p1)
                || TARGET_COMPOUND_BLOCK_PARTS.contains(&p2)
            {
                continue;
            }
            let z1 = wf_en.zipf(p1);
            if z1 < 4.2 {
                continue;
            }
            let z2 = wf_en.zipf(p2);
            if z2 < 4.2 {
                continue;
            }
            let score = z1.min(z2) - 0.3;
            if score > best {
                best = score;
            }
        }
    }
    for &suf in TECH_COMPOUND_SUFFIXES {
        if word.ends_with(suf) && word.len() - suf.len() >= 4 {
            let p1 = &word[..word.len() - suf.len()];
            if TARGET_COMPOUND_BLOCK_PARTS.contains(&p1) {
                continue;
            }
            let z1 = wf_en.zipf(p1);
            if z1 >= 4.2 {
                let score = z1 - 0.3;
                if score > best {
                    best = score;
                }
            }
        }
    }
    best
}

fn il_sofit_to_us_compound_zipf(
    wf_en: &WordFreqTable,
    wf_he: &WordFreqTable,
    il_text: &str,
    us_text: &str,
    he_prefs: &FxHashSet<String>,
) -> f32 {
    if us_text.len() < 6
        || !us_text.is_ascii()
        || !us_text.bytes().all(|b| b.is_ascii_lowercase())
    {
        return 0.0;
    }
    if il_text.chars().count() < 2 || !has_nonfinal_hebrew_sofit(il_text) {
        return 0.0;
    }
    let il_indices: Vec<(usize, char)> = il_text.char_indices().collect();
    for idx in 0..il_indices.len().saturating_sub(1) {
        let (byte_pos, ch) = il_indices[idx];
        if is_hebrew_sofit(ch) {
            let split_at = byte_pos + ch.len_utf8();
            let left = &il_text[..split_at];
            let right = &il_text[split_at..];
            if wf_he.zipf(left) >= 3.5 && (wf_he.zipf(right) >= 3.5 || he_prefs.contains(right)) {
                return 0.0;
            }
        }
    }
    let mut best = 0.0f32;
    for i in 2..=(us_text.len() - 4) {
        let a = &us_text[..i];
        let b = &us_text[i..];
        let za = wf_en.zipf(a);
        let zb = wf_en.zipf(b);
        let ok_a = if a.len() == 2 {
            za >= 5.0
        } else if a.len() == 3 {
            za >= 4.0
        } else {
            za >= 2.8
        };
        if ok_a && zb >= 2.8 {
            best = best.max(za.min(zb));
        }
    }
    best
}

fn strip_domain_outer(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '"' | '\'' | ',' | ';' | '!' | '?'))
}

impl LanguageDetector {
    /// Score a candidate text under `layout` matching Python `LanguageDetector.score_candidate`.
    pub fn score_candidate(&self, text: &str, layout: Layout) -> CandidateScore {
        let Some(lm) = self.lm_opt(layout) else {
            return CandidateScore {
                layout,
                text: text.to_string(),
                lm_score: -20.0,
                zipf: 0.0,
                total: -20.0,
            };
        };
        let core = strip_outer_punct(text, layout);
        let lm_score = if layout == Layout::Ru && is_title_case(core) {
            let lower = text.to_lowercase();
            lm.mean_log_prob(text).max(lm.mean_log_prob(&lower))
        } else {
            lm.mean_log_prob(text)
        };
        let core_len = core.chars().count();
        let mut zipf = 0.0f32;
        let allow_wordfreq = core_len >= 2 || (core_len == 1 && core == text);
        if allow_wordfreq && is_clean_script_token(core, layout) {
            if let Some(wf) = self.wf_opt(layout) {
                zipf = wf.zipf(core);
                if zipf == 0.0 && core.contains('-') {
                    let parts: Vec<&str> = core.split('-').filter(|p| !p.is_empty()).collect();
                    if parts.len() >= 2 {
                        let mut min_z = f32::INFINITY;
                        let mut all_pos = true;
                        for p in &parts {
                            let pz = wf.zipf(p);
                            if pz <= 0.0 {
                                all_pos = false;
                                break;
                            }
                            if pz < min_z {
                                min_z = pz;
                            }
                        }
                        if all_pos && min_z.is_finite() {
                            zipf = min_z;
                        }
                    }
                }
            }
        }
        let total = lm_score + ZIPF_WEIGHT * zipf;
        CandidateScore {
            layout,
            text: text.to_string(),
            lm_score,
            zipf,
            total,
        }
    }

    /// Score keystrokes across all `available_layouts`.
    pub fn score_all(&self, keys: &[KeyStroke], available_layouts: &[Layout]) -> Vec<CandidateScore> {
        let mut out = Vec::with_capacity(available_layouts.len());
        for &layout in available_layouts {
            if !self.has_layout(layout) {
                continue;
            }
            let text = render_keystrokes(keys, layout);
            if !text.is_empty() {
                out.push(self.score_candidate(&text, layout));
            }
        }
        out
    }

    fn fair_us_slash_scores(
        &self,
        cur_sc: &CandidateScore,
        tgt_sc: &CandidateScore,
    ) -> (CandidateScore, CandidateScore, bool) {
        if cur_sc.layout == Layout::Us && tgt_sc.layout == Layout::Ru {
            let after_lead = tgt_sc.text.trim_start_matches(['(', '[', '"', '{']);
            let lead_n = tgt_sc.text[..tgt_sc.text.len() - after_lead.len()]
                .chars()
                .count();
            let tgt_stem =
                after_lead.trim_end_matches(['.', ',', '!', '?', ';', ':', ')', ']', '}', '"']);
            let trail_n = after_lead[tgt_stem.len()..].chars().count();
            let us_len = cur_sc.text.chars().count();
            let tgt_len = tgt_sc.text.chars().count();
            if (lead_n > 0 || trail_n > 0)
                && us_len == tgt_len
                && us_len > lead_n + trail_n
                && tgt_stem.chars().count() >= self.min_word_length
            {
                let start_byte = cur_sc
                    .text
                    .char_indices()
                    .nth(lead_n)
                    .map(|(i, _)| i)
                    .unwrap_or(cur_sc.text.len());
                let end_byte = cur_sc
                    .text
                    .char_indices()
                    .nth(us_len - trail_n)
                    .map(|(i, _)| i)
                    .unwrap_or(cur_sc.text.len());
                let lead_us = &cur_sc.text[..start_byte];
                let us_stem = &cur_sc.text[start_byte..end_byte];
                let trail_us = &cur_sc.text[end_byte..];
                let has_asymmetric_ru_punct = lead_us.contains('@')
                    || trail_us
                        .chars()
                        .any(|c| matches!(c, '/' | '@' | '$' | '^' | '&'));
                if has_asymmetric_ru_punct {
                    let s_cur = self.score_candidate(us_stem, Layout::Us);
                    let s_tgt = self.score_candidate(tgt_stem, Layout::Ru);
                    let clean_us = is_clean_script_token(us_stem, Layout::Us);
                    return (
                        CandidateScore {
                            layout: cur_sc.layout,
                            text: cur_sc.text.clone(),
                            lm_score: s_cur.lm_score,
                            zipf: s_cur.zipf,
                            total: s_cur.total,
                        },
                        CandidateScore {
                            layout: tgt_sc.layout,
                            text: tgt_sc.text.clone(),
                            lm_score: s_tgt.lm_score,
                            zipf: s_tgt.zipf,
                            total: s_tgt.total,
                        },
                        clean_us,
                    );
                }
            }
        }
        if cur_sc.layout == Layout::Us
            && matches!(tgt_sc.layout, Layout::Il | Layout::Ru)
            && cur_sc.text.ends_with('/')
            && tgt_sc.text.ends_with('.')
        {
            let us_stem = cur_sc.text.trim_end_matches('/');
            let tgt_stem = tgt_sc.text.trim_end_matches('.');
            let us_len = us_stem.chars().count();
            if us_len >= self.min_word_length
                && us_len == tgt_stem.chars().count()
                && is_clean_script_token(us_stem, Layout::Us)
            {
                let s_cur = self.score_candidate(us_stem, Layout::Us);
                let s_tgt = self.score_candidate(tgt_stem, tgt_sc.layout);
                return (
                    CandidateScore {
                        layout: cur_sc.layout,
                        text: cur_sc.text.clone(),
                        lm_score: s_cur.lm_score,
                        zipf: s_cur.zipf,
                        total: s_cur.total,
                    },
                    CandidateScore {
                        layout: tgt_sc.layout,
                        text: tgt_sc.text.clone(),
                        lm_score: s_tgt.lm_score,
                        zipf: s_tgt.zipf,
                        total: s_tgt.total,
                    },
                    true,
                );
            }
        }
        (cur_sc.clone(), tgt_sc.clone(), false)
    }

    /// Return true if `keys` rendered under `layout` is a prefix of any top-50k word.
    pub fn is_known_prefix(&self, keys: &[KeyStroke], layout: Layout) -> bool {
        let Some(wf) = self.wf_opt(layout) else {
            return false;
        };
        let idx = prefix_index(wf, layout);
        let text = render_keystrokes(keys, layout);
        if text.is_empty() {
            return false;
        }
        let core = strip_outer_punct(&text, layout);
        let low = if matches!(layout, Layout::Us | Layout::Ru) {
            core.to_lowercase()
        } else {
            core.to_string()
        };
        low.chars().count() >= 3 && idx.prefs.contains(&low)
    }

    /// Return true if `keys` rendered under `layout` is a prefix of a common word (Zipf >= 3.2).
    pub fn is_common_prefix(&self, keys: &[KeyStroke], layout: Layout) -> bool {
        let Some(wf) = self.wf_opt(layout) else {
            return false;
        };
        let idx = prefix_index(wf, layout);
        let text = render_keystrokes(keys, layout);
        if text.is_empty() {
            return false;
        }
        let core = strip_outer_punct(&text, layout);
        let low = if matches!(layout, Layout::Us | Layout::Ru) {
            core.to_lowercase()
        } else {
            core.to_string()
        };
        low.chars().count() >= 3 && idx.common_prefs.contains(&low)
    }

    /// Return true if `keys` rendered under `layout` is a strict prefix of any attested word
    /// in top 100k EN / 200k HE / 200k RU (checked in O(log N)).
    pub fn is_deep_prefix(&self, keys: &[KeyStroke], layout: Layout) -> bool {
        let Some(wf) = self.wf_opt(layout) else {
            return false;
        };
        let idx = prefix_index(wf, layout);
        if idx.deep_words.is_empty() {
            return false;
        }
        let text = render_keystrokes(keys, layout);
        if text.is_empty() {
            return false;
        }
        let core = strip_outer_punct(&text, layout);
        let low = if matches!(layout, Layout::Us | Layout::Ru) {
            core.to_lowercase()
        } else {
            core.to_string()
        };
        if low.chars().count() < 3 {
            return false;
        }
        let pos = idx.deep_words.partition_point(|w| w.as_str() < low.as_str());
        for w in &idx.deep_words[pos..] {
            if !w.starts_with(&low) {
                break;
            }
            if w.len() > low.len() {
                return true;
            }
        }
        false
    }

    fn il_sofit_to_us_swap_zipf(
        &self,
        il_text: &str,
        us_text: &str,
        us_keys: &[KeyStroke],
    ) -> f32 {
        if us_text.len() < 6
            || !us_text.is_ascii()
            || !us_text.bytes().all(|b| b.is_ascii_lowercase())
        {
            return 0.0;
        }
        if il_text.chars().count() < 6 || !has_nonfinal_hebrew_sofit(il_text) {
            return 0.0;
        }
        let he_prefs = &prefix_index(&self.wf_he, Layout::Il).prefs;
        let en_prefs = &prefix_index(&self.wf_en, Layout::Us).prefs;
        if he_prefs.contains(il_text) || self.wf_he.zipf(il_text) > 0.0 {
            return 0.0;
        }
        if en_prefs.contains(us_text)
            || self.wf_en.zipf(us_text) > 0.0
            || self.is_deep_prefix(us_keys, Layout::Us)
        {
            return 0.0;
        }
        let il_indices: Vec<(usize, char)> = il_text.char_indices().collect();
        for idx in 0..il_indices.len().saturating_sub(1) {
            let (byte_pos, ch) = il_indices[idx];
            if is_hebrew_sofit(ch) {
                let split_at = byte_pos + ch.len_utf8();
                let left = &il_text[..split_at];
                let right = &il_text[split_at..];
                if self.wf_he.zipf(left) >= 3.0
                    && (self.wf_he.zipf(right) >= 2.5 || he_prefs.contains(right))
                {
                    return 0.0;
                }
            }
        }
        if self.lm_he.prefix_mean_log_prob(il_text) > -4.50 {
            return 0.0;
        }
        if self.suggest_minor_typo(us_keys, Layout::Il, &[]).is_some() {
            return 0.0;
        }
        let us_typo = match self.suggest_minor_typo(us_keys, Layout::Us, &[]) {
            Some(t) if t.kind == "swap" => t,
            _ => return 0.0,
        };
        let tz = self.wf_en.zipf(&us_typo.to_text);
        if tz < 3.8 || self.lm_en.mean_log_prob(&us_typo.to_text) < -2.20 {
            return 0.0;
        }
        tz
    }

    /// Check the Hebrew internal double-consonant fat-finger rule from Python `suggest_minor_typo`
    /// (lines 6498-6524): 6+ char OOV Hebrew words with two doubled-letter runs (no 3+ run) where
    /// one is a strictly internal non-`וי` double consonant (e.g. `פעממיים` -> `פעמיים`),
    /// while preserving slang like `ייאללה`.
    fn hebrew_internal_double_repeat_fix(&self, word: &str) -> Option<String> {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() < 6 || self.wf_he.zipf(word) > 0.0 {
            return None;
        }
        if has_triple_run(word) {
            return None;
        }
        let mut dbl_runs = 0usize;
        let mut i = 0usize;
        while i < chars.len() {
            let mut j = i + 1;
            while j < chars.len() && chars[j] == chars[i] {
                j += 1;
            }
            if j - i == 2 {
                dbl_runs += 1;
            }
            i = j;
        }
        if dbl_runs < 2 {
            return None;
        }

        let cur_lm = self.lm_he.mean_log_prob(word);
        let mut cands: Vec<(f32, f32, String)> = Vec::new();
        for pos in 1..chars.len().saturating_sub(2) {
            if chars[pos] == chars[pos + 1] && !matches!(chars[pos], 'ו' | 'י') {
                let mut cand = String::with_capacity(word.len());
                for (k, &c) in chars.iter().enumerate() {
                    if k != pos {
                        cand.push(c);
                    }
                }
                let cz = self.wf_he.zipf(&cand);
                if cz >= 4.5 {
                    let clm = self.lm_he.mean_log_prob(&cand);
                    if clm >= -2.35 && (clm - cur_lm) >= 0.20 {
                        cands.push((cz, clm, cand));
                    }
                }
            }
        }
        if cands.is_empty() {
            return None;
        }
        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        if cands.len() >= 2 && (cands[0].0 - cands[1].0) < 1.0 {
            return None;
        }
        Some(cands.remove(0).2)
    }

    /// Full word-boundary wrong-layout detection (port of Python `LanguageDetector.detect`).
    pub fn detect_switch(
        &self,
        keys: &[KeyStroke],
        current_layout: Layout,
        available_layouts: &[Layout],
        context_words: usize,
    ) -> Option<SwitchDecision> {
        if available_layouts.len() < 2
            || keys.len() < self.min_word_length
            || keys.len() > 40
        {
            return None;
        }

        let current_text = render_keystrokes(keys, current_layout);
        if current_text.is_empty() {
            return None;
        }

        let first_char = current_text.chars().next()?;
        let mut peeled_prefix = false;
        let mut sigil = false;
        let mut slash_prefix = false;
        let mut eval_keys = keys;
        let mut eval_current_text = current_text.as_str();

        if keys.len() >= 4 && is_leading_sigil(first_char) {
            let first_str = first_char.to_string();
            let invariant = available_layouts
                .iter()
                .all(|&l| render_keystrokes(&keys[..1], l) == first_str);
            if invariant {
                peeled_prefix = true;
                sigil = true;
                eval_keys = &keys[1..];
                eval_current_text = &current_text[first_char.len_utf8()..];
            }
        } else if matches!(current_layout, Layout::Il | Layout::Ru)
            && keys.len() >= 3
            && first_char == '.'
            && keys[1] != keys[0]
            && available_layouts.contains(&Layout::Us)
            && render_keystrokes(&keys[..1], Layout::Us) == "/"
        {
            peeled_prefix = true;
            slash_prefix = true;
            eval_keys = &keys[1..];
            eval_current_text = &current_text[first_char.len_utf8()..];
        } else if matches!(current_layout, Layout::Il | Layout::Ru)
            && keys.len() >= 4
            && first_char == '-'
            && keys[1] != keys[0]
            && available_layouts.contains(&Layout::Us)
            && render_keystrokes(&keys[..1], Layout::Us) == "-"
        {
            peeled_prefix = true;
            sigil = true;
            eval_keys = &keys[1..];
            eval_current_text = &current_text[first_char.len_utf8()..];
        }

        // Domain names typed while stuck in Hebrew or Russian layout
        // (e.g. 'דופקרערקקמץבב' -> 'supergreen.cc', 'עםםעךקץבםצ' -> 'google.com',
        // 'пщщпдуюсщь' -> 'google.com', 'нфтвучюкг' -> 'yandex.ru').
        if matches!(current_layout, Layout::Il | Layout::Ru)
            && !peeled_prefix
            && available_layouts.contains(&Layout::Us)
            && self.has_layout(current_layout)
            && eval_current_text.contains(if current_layout == Layout::Il { 'ץ' } else { 'ю' })
            && !self.ignore_words.contains(&current_text.to_lowercase())
            && !eval_current_text
                .chars()
                .any(|c| is_non_prose_char(c) && !c.is_ascii_digit())
        {
            if let Some(dom_dec) =
                self.detect_foreign_to_us_domain(eval_keys, eval_current_text, current_layout)
            {
                return Some(dom_dec);
            }
        }

        // Structural non-prose filters. When Russian is an active target from US, allow
        // shifted Cyrillic letter keys (<, >, ~, :) and Russian outer punct (@, $, ^, &)
        // exclusively for Layout::Ru candidates validated by `is_valid_us_to_ru_shifted_token`.
        let ru_target_active = current_layout == Layout::Us
            && available_layouts.contains(&Layout::Ru)
            && self.has_ru();
        let ru_only_non_prose = if ru_target_active {
            if eval_current_text.chars().any(is_always_non_prose_char) {
                return None;
            }
            eval_current_text.chars().any(is_non_prose_char)
                || current_text.starts_with(':')
                || eval_current_text.starts_with(':')
        } else {
            if eval_current_text.chars().any(is_non_prose_char) {
                return None;
            }
            if current_layout == Layout::Us && current_text.starts_with(':') {
                return None;
            }
            false
        };
        if eval_current_text.starts_with('-') {
            return None;
        }
        if self.ignore_words.contains(&current_text.to_lowercase())
            || self.ignore_words.contains(&eval_current_text.to_lowercase())
        {
            return None;
        }
        if current_layout == Layout::Us && is_camel_case(eval_current_text) {
            return None;
        }

        let cur_core = strip_outer_punct(eval_current_text, current_layout);
        if self.ignore_words.contains(&cur_core.to_lowercase()) {
            return None;
        }
        // Common short English abbreviations that map to Hebrew words (`tbh` -> `אני`,
        // `sdk` -> `דגל`): skip standalone auto-switch while still allowing
        // `should_back_correct` to rescue them when followed by Hebrew words.
        if current_layout == Layout::Us && matches!(cur_core.to_lowercase().as_str(), "tbh" | "sdk") {
            return None;
        }

        let scores = self.score_all(eval_keys, available_layouts);
        let cur_score = scores.iter().find(|s| s.layout == current_layout)?;

        let min_core_len = if sigil {
            self.min_word_length.max(3)
        } else {
            self.min_word_length
        };

        let mut best_target: Option<CandidateScore> = None;
        let mut best_cur: CandidateScore = cur_score.clone();
        let mut best_margin = 0.0f32;

        for raw_cand in &scores {
            let layout = raw_cand.layout;
            if layout == current_layout {
                continue;
            }
            if ru_only_non_prose && layout != Layout::Ru {
                continue;
            }
            if current_layout == Layout::Us
                && layout == Layout::Ru
                && (ru_only_non_prose || eval_current_text.contains(':'))
                && !is_valid_us_to_ru_shifted_token(eval_current_text, &raw_cand.text)
            {
                continue;
            }
            if slash_prefix && render_keystrokes(&keys[..1], layout) != "/" {
                continue;
            }
            if raw_cand.text == eval_current_text {
                continue;
            }
            let tgt_core = strip_outer_punct(&raw_cand.text, layout);
            let tgt_core_len = tgt_core.chars().count();
            if tgt_core_len < min_core_len {
                continue;
            }

            let (eff_cur, mut cand, used_fair_slash) = self.fair_us_slash_scores(cur_score, raw_cand);
            let eff_cur_clean = used_fair_slash || (cur_core == eval_current_text);

            // Recognize clean 7+ char lowercase English compounds, 6+ char sofit compounds,
            // and 6+ char single-swap English typos with impossible internal Hebrew sofit.
            if current_layout == Layout::Il
                && layout == Layout::Us
                && cand.zipf < 2.5
                && eff_cur.zipf == 0.0
                && tgt_core_len >= 6
                && tgt_core.is_ascii()
                && tgt_core.bytes().all(|b| b.is_ascii_lowercase())
            {
                let comp_z_tgt = if tgt_core_len >= 7 {
                    target_compound_zipf(&self.wf_en, tgt_core)
                } else {
                    0.0
                };
                if comp_z_tgt >= 3.5 && comp_z_tgt > cand.zipf {
                    cand.zipf = comp_z_tgt;
                    cand.total = cand.lm_score + ZIPF_WEIGHT * comp_z_tgt;
                } else if cand.zipf == 0.0
                    && eff_cur.lm_score <= -4.20
                    && cand.lm_score >= -3.10
                    && (cand.lm_score - eff_cur.lm_score) >= 1.50
                {
                    let he_prefs = &prefix_index(&self.wf_he, Layout::Il).prefs;
                    let sofit_comp_z = il_sofit_to_us_compound_zipf(
                        &self.wf_en,
                        &self.wf_he,
                        cur_core,
                        tgt_core,
                        he_prefs,
                    );
                    if sofit_comp_z >= 2.8 {
                        cand.zipf = sofit_comp_z;
                        cand.total = cand.lm_score + ZIPF_WEIGHT * sofit_comp_z;
                    }
                }
                if cand.zipf == 0.0
                    && !slash_prefix
                    && eff_cur.lm_score <= -4.00
                    && cand.lm_score >= -4.10
                    && (cand.lm_score - eff_cur.lm_score) >= 1.20
                {
                    if let Some(tgt_core_ks) = string_to_keystrokes(tgt_core, Layout::Us) {
                        let sofit_swap_z =
                            self.il_sofit_to_us_swap_zipf(cur_core, tgt_core, &tgt_core_ks);
                        if sofit_swap_z >= 3.8 {
                            cand.zipf = sofit_swap_z;
                            cand.total = cand.lm_score + ZIPF_WEIGHT * sofit_swap_z;
                        }
                    }
                }
                // 8+ char English word or compound typed in Hebrew with a single adjacent swap
                // (e.g. `דוקפרערקקמ` -> `sueprgreen`, 1 swap from `supergreen`).
                if cand.zipf == 0.0
                    && !slash_prefix
                    && tgt_core_len >= 8
                    && eff_cur.lm_score <= -4.40
                    && cand.lm_score >= -3.60
                    && (cand.lm_score - eff_cur.lm_score) >= 1.50
                    && !self.is_known_prefix(eval_keys, Layout::Il)
                    && self.suggest_minor_typo(eval_keys, Layout::Il, &[]).is_none()
                {
                    let bytes = tgt_core.as_bytes();
                    let mut best_sw_z = 0.0f32;
                    for i in 0..bytes.len() - 1 {
                        if bytes[i] == bytes[i + 1] {
                            continue;
                        }
                        let mut sw = bytes.to_vec();
                        sw.swap(i, i + 1);
                        if let Ok(sw_s) = std::str::from_utf8(&sw) {
                            let sz = self
                                .wf_en
                                .zipf(sw_s)
                                .max(target_compound_zipf(&self.wf_en, sw_s));
                            if sz >= 4.0
                                && sz > best_sw_z
                                && self.lm_en.mean_log_prob(sw_s) >= -2.35
                            {
                                best_sw_z = sz;
                            }
                        }
                    }
                    if best_sw_z >= 4.0 {
                        cand.zipf = best_sw_z;
                        cand.total = cand.lm_score + ZIPF_WEIGHT * best_sw_z;
                    }
                }
            }

            // Protect 2-char US code/punct fragments ('e,', 'a.', 'j.', 'e[', ';t', "'a", "t`", etc.)
            if current_layout == Layout::Us {
                if layout == Layout::Ru
                    && is_ru_2char_punct_fragment(eval_current_text, tgt_core_len)
                {
                    continue;
                }
                if layout == Layout::Il && cand.zipf < 6.0 {
                    let mut cs = eval_current_text.chars();
                    if let (Some(c0), Some(c1), None) = (cs.next(), cs.next(), cs.next()) {
                        if c0.is_ascii_alphabetic() && matches!(c1, ',' | '.') {
                            continue;
                        }
                    }
                }
            }

            // OOV target plausibility guard
            if cand.zipf == 0.0 && cand.lm_score < MIN_TARGET_LM {
                continue;
            }

            // Exception for attested vowel-less English acronyms typed in Hebrew/Russian ('wdym', 'sql', 'html', 'cli')
            let il_to_us_acronym = matches!(current_layout, Layout::Il | Layout::Ru)
                && layout == Layout::Us
                && tgt_core_len >= 3
                && tgt_core.is_ascii()
                && tgt_core.bytes().all(|b| b.is_ascii_alphabetic())
                && eff_cur.zipf == 0.0
                && cand.zipf >= 1.7
                && cand.lm_score >= -5.25
                && (eff_cur.lm_score <= -5.20
                    || (tgt_core_len >= 4 && cand.zipf >= 3.5 && eff_cur.lm_score <= -3.75));

            // Attested 4+ letter consonant-heavy English acronyms/words with non-final Hebrew sofit
            let il_to_us_sofit_acronym = current_layout == Layout::Il
                && layout == Layout::Us
                && (context_words == 0 || (peeled_prefix && eff_cur.zipf == 0.0))
                && tgt_core_len >= 4
                && tgt_core.is_ascii()
                && tgt_core.bytes().all(|b| b.is_ascii_alphabetic())
                && !eval_current_text.ends_with('\'')
                && eff_cur.zipf == 0.0
                && eff_cur.lm_score <= -4.50
                && cand.zipf >= 1.7
                && cand.lm_score >= -5.25
                && has_nonfinal_hebrew_sofit(cur_core)
                && {
                    let cur_chars: Vec<char> = cur_core.chars().collect();
                    let mut norm = String::with_capacity(cur_core.len());
                    for (idx, &ch) in cur_chars.iter().enumerate() {
                        if idx + 1 < cur_chars.len() {
                            norm.push(hebrew_sofit_to_medial(ch));
                        } else {
                            norm.push(ch);
                        }
                    }
                    self.wf_he.zipf(&norm) == 0.0
                };

            if cand.lm_score < -4.5 && !il_to_us_acronym && !il_to_us_sofit_acronym {
                continue;
            }

            // Reject US->IL/RU false switches into rare, poor-LM loanwords & trailing ' -> ,
            if current_layout == Layout::Us && matches!(layout, Layout::Il | Layout::Ru) {
                let lm_gain = cand.lm_score - eff_cur.lm_score;
                if cand.zipf < 3.0 && cand.lm_score < -3.65 && lm_gain < 1.2 {
                    continue;
                }
                if layout == Layout::Il
                    && eval_current_text.ends_with('\'')
                    && cand.text.ends_with(',')
                    && cand.zipf < 3.2
                    && (cand.lm_score < -3.40 || lm_gain < 1.5)
                {
                    continue;
                }
            }

            // Reject IL->US false switches where Hebrew letter `ף` maps to trailing `;`
            // onto a poor-LM English token (e.g. `אךף` -> `tl;`).
            if current_layout == Layout::Il
                && layout == Layout::Us
                && eval_current_text.ends_with('ף')
                && cand.text.ends_with(';')
            {
                let lm_gain = cand.lm_score - eff_cur.lm_score;
                if cand.lm_score < -3.50 || lm_gain < 1.0 {
                    continue;
                }
            }

            // Guard 3-char rare targets (e.g. Hebrew typo "אםז" -> Latin "toz" z=1.61, "זןה" -> "ziv" z=1.98).
            // Only vowel-less acronyms (`sql`, etc.) may bypass this 3-char Zipf floor.
            let has_en_vowel = tgt_core
                .bytes()
                .any(|b| matches!(b.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u'));
            if tgt_core_len == 3
                && !slash_prefix
                && !(il_to_us_acronym && !has_en_vowel)
                && cand.zipf > 0.0
                && cand.zipf < 2.0
            {
                continue;
            }

            // Never switch layout when `from_text` is a close 1-edit typo of a very common word
            // in `current_layout` (e.g. 'btho' -> 'both', 'hteh' -> 'the', or in English context
            // 'fpr' -> 'for', 'rhe' -> 'the', 'yuo' -> 'you') and target isn't much stronger.
            if current_layout == Layout::Us && matches!(layout, Layout::Il | Layout::Ru) {
                let check_4plus = cand.zipf < 4.8 && tgt_core_len >= 4;
                let check_3ctx = context_words >= 1 && cand.zipf < 5.2 && tgt_core_len == 3;
                if check_4plus || check_3ctx {
                    let cur_low = cur_core.to_lowercase();
                    let aligned = self.typo_engine(current_layout).retrieve_and_align(&cur_low, 4);
                    if let Some((_, best_z, best_al)) = aligned.first() {
                        let is_4plus_typo = check_4plus
                            && best_al.dl_ops == 1
                            && best_al.cost <= 0.85
                            && *best_z >= 4.5
                            && *best_z >= cand.zipf + 0.8;
                        let is_3ctx_typo = check_3ctx
                            && best_al.dl_ops == 1
                            && best_al.cost <= 0.58
                            && *best_z >= 6.0
                            && *best_z >= cand.zipf + 1.2;
                        if is_4plus_typo || is_3ctx_typo {
                            continue;
                        }
                    }
                }
            }

            let effective_ctx = if peeled_prefix && eff_cur.zipf == 0.0 {
                0
            } else {
                context_words
            };
            let mut required_margin = SWITCH_MARGIN;
            if tgt_core_len == 2 {
                required_margin += 0.65;
            }
            if eff_cur.zipf >= 1.2 && cand.zipf < 3.8 && eff_cur_clean {
                required_margin += 0.50;
            }
            if eff_cur.zipf >= 2.4 && eff_cur_clean {
                required_margin += 0.75;
            }
            if eff_cur.zipf >= 3.5 && eff_cur.lm_score >= -3.25 {
                required_margin += 1.4;
            }
            if effective_ctx >= 1 {
                required_margin += 1.45;
                if eff_cur.zipf >= 2.2 {
                    required_margin += 0.5;
                }
            }

            let attested_vs_oov = cand.zipf >= 2.5 && eff_cur.zipf == 0.0 && tgt_core_len >= 4;
            if attested_vs_oov && effective_ctx == 0 {
                required_margin = required_margin.min(1.15);
            }
            if il_to_us_sofit_acronym {
                required_margin = required_margin.min(0.90);
            }
            if current_layout == Layout::Il
                && layout == Layout::Us
                && effective_ctx >= 1
                && eff_cur.zipf == 0.0
                && eff_cur.lm_score <= -4.00
                && tgt_core_len >= 6
                && tgt_core.is_ascii()
                && tgt_core.bytes().all(|b| b.is_ascii_lowercase())
                && cand.zipf >= 1.8
                && cand.lm_score >= -2.55
            {
                required_margin = required_margin.min(2.90);
            }
            if current_layout == Layout::Us
                && layout == Layout::Il
                && effective_ctx >= 1
                && eff_cur.zipf == 0.0
                && eff_cur.lm_score <= -3.70
                && tgt_core_len >= 6
                && cand.zipf >= 2.5
                && cand.lm_score >= -3.10
            {
                required_margin = required_margin.min(2.90);
            }

            // Protect short (<=4 char) US tokens whose target rendering is weakly/moderately attested
            // (e.g. 'xpro' -> 'ספרם' z=3.13, 'hteh', 'btho', 'jq' -> 'ой' z=5.0) and 3-char attested
            // US tokens mid-English sentence (e.g. 'cvo' z=1.9 -> 'בהם' z=5.7).
            if current_layout == Layout::Us && matches!(layout, Layout::Il | Layout::Ru) && !peeled_prefix {
                if tgt_core_len <= 4 && cand.zipf < 4.5 {
                    required_margin = required_margin.max(4.2);
                }
                if layout == Layout::Ru && tgt_core_len == 2 && cand.zipf < 5.8 {
                    required_margin = required_margin.max(4.2);
                }
                if effective_ctx >= 1 && tgt_core_len == 3 && eff_cur.zipf >= 1.5 && cand.zipf < 6.0 {
                    required_margin = required_margin.max(5.2);
                }
            }

            // OOV target guard
            if cand.zipf == 0.0 {
                if eff_cur.zipf > 0.0 {
                    continue;
                }
                if current_layout == Layout::Us {
                    continue;
                }
                if (cand.lm_score - eff_cur.lm_score) < 2.0 {
                    continue;
                }
            }

            let mut margin = cand.total - eff_cur.total;
            if slash_prefix && tgt_core_len >= 3 && cand.zipf >= 3.5 && cand.lm_score >= -3.00 {
                margin = margin.max(required_margin);
            }
            if effective_ctx == 0
                && !peeled_prefix
                && tgt_core_len == 2
                && margin > 0.0
                && margin < required_margin
                && self.has_strong_bos_2char_prior(
                    eval_current_text,
                    cur_core,
                    tgt_core,
                    used_fair_slash,
                    eff_cur_clean,
                    current_layout,
                    layout,
                    cand.zipf,
                    eff_cur.lm_score,
                    margin,
                )
            {
                required_margin = margin;
            }
            if margin >= required_margin && margin > best_margin {
                best_margin = margin;
                best_cur = eff_cur;
                best_target = Some(cand);
            }
        }

        // Expressively elongated / repeated-letter wrong-layout words
        // (e.g. 'pgnnhho' -> 'פעמיים', 'hhtkkv' -> 'ייאללה', 'xcccv' -> 'סבבבה', 'טקדדדד' -> 'yessss')
        if best_target.is_none()
            && cur_score.zipf == 0.0
            && cur_score.lm_score <= -3.50
            && cur_core.chars().count() >= 4
        {
            let cur_low = if matches!(current_layout, Layout::Us | Layout::Ru) {
                cur_core.to_lowercase()
            } else {
                cur_core.to_string()
            };
            let cur_vars = collapse_elongated_variants(&cur_low);
            let cur_wf = self.wf(current_layout);
            let skip_us_to_other =
                current_layout == Layout::Us && has_leading_run_en_word(&self.wf_en, &cur_low);
            if !cur_vars.is_empty() && !cur_vars.iter().any(|v| cur_wf.zipf(v) >= 2.0) {
                let mut best_el: Option<(f32, &CandidateScore, String, f32)> = None;
                for cand in &scores {
                    let layout = cand.layout;
                    if layout == current_layout || cand.text == eval_current_text {
                        continue;
                    }
                    if ru_only_non_prose && layout != Layout::Ru {
                        continue;
                    }
                    if current_layout == Layout::Us
                        && layout == Layout::Ru
                        && (ru_only_non_prose || eval_current_text.contains(':'))
                        && !is_valid_us_to_ru_shifted_token(eval_current_text, &cand.text)
                    {
                        continue;
                    }
                    let is_us_to_other =
                        current_layout == Layout::Us && matches!(layout, Layout::Il | Layout::Ru);
                    if is_us_to_other && skip_us_to_other {
                        continue;
                    }
                    if slash_prefix && render_keystrokes(&keys[..1], layout) != "/" {
                        continue;
                    }
                    let tgt_core = strip_outer_punct(&cand.text, layout);
                    if tgt_core.chars().count() < min_core_len.max(4) {
                        continue;
                    }
                    let tgt_low = if matches!(layout, Layout::Us | Layout::Ru) {
                        tgt_core.to_lowercase()
                    } else {
                        tgt_core.to_string()
                    };
                    if distinct_char_count(&tgt_low) < 3 {
                        continue;
                    }
                    let tgt_vars = collapse_elongated_variants(&tgt_low);
                    if tgt_vars.is_empty() {
                        continue;
                    }
                    let tgt_wf = self.wf(layout);
                    let tgt_lm = self.lm(layout);
                    let mut top_v = String::new();
                    let mut top_z = 0.0f32;
                    let mut top_lm = -99.0f32;
                    for v in &tgt_vars {
                        let v_len = v.chars().count();
                        if is_us_to_other && context_words >= 1 && v_len < 4 {
                            continue;
                        }
                        let min_vz = if v_len == 3 { 5.0 } else { 3.8 };
                        let vz = tgt_wf.zipf(v);
                        if vz >= min_vz && vz > top_z {
                            let vlm = tgt_lm.mean_log_prob(v);
                            if vlm >= -3.10 {
                                top_v = v.clone();
                                top_z = vz;
                                top_lm = vlm;
                            }
                        }
                    }
                    if !top_v.is_empty() {
                        let el_score = top_lm + ZIPF_WEIGHT * top_z - cur_score.lm_score;
                        if best_el.as_ref().map_or(true, |(bs, _, _, _)| el_score > *bs) {
                            best_el = Some((el_score, cand, top_v, top_z));
                        }
                    }
                }

                if let Some((_el_score, el_cand, el_base, el_z)) = best_el {
                    let prefix_out = if peeled_prefix {
                        render_keystrokes(&keys[..1], el_cand.layout)
                    } else {
                        String::new()
                    };
                    let mut out_text = format!("{prefix_out}{}", el_cand.text);
                    // If there is NO 3+ char expressive run (only two doubled runs, e.g. 'pgnnhho' -> 'פעממיים'
                    // where 'יי' is natural and 'ממ' is a fat-finger double-tap), collapse internal double-consonant
                    // fat-finger ('פעממיים' -> 'פעמיים') while preserving slang like 'ייאללה'.
                    if !has_triple_run(&el_cand.text) && el_cand.layout == Layout::Il {
                        if let Some(fixed) = self.hebrew_internal_double_repeat_fix(&el_cand.text) {
                            out_text = format!("{prefix_out}{fixed}");
                        }
                    }
                    return Some(SwitchDecision {
                        from_layout: current_layout,
                        to_layout: el_cand.layout,
                        from_text: current_text,
                        to_text: out_text,
                        reason: format!(
                            "elongated({el_base}, z:{el_z:.1}, cur_lm:{:.2})",
                            cur_score.lm_score
                        ),
                    });
                }
            }
        }

        // US->IL leading 'q' ('/' in Hebrew, right above 'a'='ש' on QWERTY) followed by 4+ letter Hebrew word
        if best_target.is_none()
            && current_layout == Layout::Us
            && !peeled_prefix
            && !ru_only_non_prose
            && eval_keys.len() >= 5
            && cur_score.zipf == 0.0
            && cur_score.lm_score <= -4.20
            && (context_words == 0 || cur_score.lm_score <= -4.50)
            && render_keystrokes(&eval_keys[..1], Layout::Il) == "/"
        {
            if let Some(il_cand) = scores.iter().find(|s| s.layout == Layout::Il) {
                let il_tail = render_keystrokes(&eval_keys[1..], Layout::Il);
                let il_tail_core = strip_outer_punct(&il_tail, Layout::Il);
                if il_tail_core.chars().count() >= 4 {
                    let il_tail_z = self.wf_he.zipf(il_tail_core);
                    if il_tail_z >= 4.0 {
                        let il_tail_lm = self.lm_he.mean_log_prob(il_tail_core);
                        if il_tail_lm >= -2.60 {
                            return Some(SwitchDecision {
                                from_layout: Layout::Us,
                                to_layout: Layout::Il,
                                from_text: current_text,
                                to_text: il_cand.text.clone(),
                                reason: format!(
                                    "lead-slash-he({il_tail_core}, z:{il_tail_z:.1}, cur_lm:{:.2})",
                                    cur_score.lm_score
                                ),
                            });
                        }
                    }
                }
            }
        }

        // Well-known sites / modern developer tools typed in Hebrew/Russian layout ('טמקא' -> 'ynet',
        // 'בישאעפא' -> 'chatgpt', 'לונקבאך' -> 'kubectl', 'פטאקדא' -> 'pytest', 'פמפצ' -> 'pnpm', 'אצוס' -> 'tmux')
        if best_target.is_none() && matches!(current_layout, Layout::Il | Layout::Ru) && !peeled_prefix {
            if let Some(us_cand) = scores.iter().find(|s| s.layout == Layout::Us) {
                let us_low = strip_outer_punct(&us_cand.text, Layout::Us).to_lowercase();
                if (current_layout == Layout::Il && us_low == "ynet" && context_words == 0)
                    || (cur_score.zipf == 0.0 && KNOWN_MODERN_TOOLS.contains(&us_low.as_str()))
                {
                    return Some(SwitchDecision {
                        from_layout: current_layout,
                        to_layout: Layout::Us,
                        from_text: current_text,
                        to_text: us_cand.text.clone(),
                        reason: format!("known-site-tool({us_low}, ctx:{context_words})"),
                    });
                }
            }
        }

        // Clean 7+ char lowercase strictly-OOV English gibberish at sentence start whose Hebrew
        // rendering is natural, orthographically valid pure-Hebrew OOV text (e.g. 'rhbpuav' -> 'רינפושה')
        if best_target.is_none()
            && current_layout == Layout::Us
            && context_words == 0
            && !peeled_prefix
            && !ru_only_non_prose
            && cur_score.zipf == 0.0
            && cur_score.lm_score <= -4.30
            && eval_current_text == cur_core
            && cur_core.len() >= 7
            && distinct_char_count(cur_core) >= 4
            && cur_core.is_ascii()
            && cur_core.bytes().all(|b| b.is_ascii_lowercase())
            && !self.is_known_prefix(eval_keys, Layout::Us)
        {
            if let Some(il_cand) = scores.iter().find(|s| s.layout == Layout::Il) {
                let il_text = &il_cand.text;
                if il_cand.zipf == 0.0
                    && il_text.chars().count() == cur_core.len()
                    && il_text.chars().all(is_hebrew_letter)
                    && !has_nonfinal_hebrew_sofit(il_text)
                    && il_cand.lm_score >= -2.95
                    && (il_cand.lm_score - cur_score.lm_score) >= 1.40
                {
                    let en_cands = self.typo_en.retrieve_and_align(cur_core, 5);
                    let min_en_dl = en_cands.iter().map(|(_, _, al)| al.dl_ops).min().unwrap_or(99);
                    let min_en_cost = en_cands
                        .iter()
                        .map(|(_, _, al)| al.cost)
                        .fold(99.0f32, f32::min);
                    if min_en_dl >= 4 && min_en_cost >= 2.8 {
                        return Some(SwitchDecision {
                            from_layout: Layout::Us,
                            to_layout: Layout::Il,
                            from_text: current_text,
                            to_text: il_text.clone(),
                            reason: format!(
                                "oov-us-to-il(lm:{:.2}->{:.2}, en_dl:{min_en_dl}, en_cost:{min_en_cost:.2})",
                                cur_score.lm_score, il_cand.lm_score
                            ),
                        });
                    }
                }
            }
        }

        let target = best_target?;
        let effective_ctx = if peeled_prefix && best_cur.zipf == 0.0 {
            0
        } else {
            context_words
        };
        if !slash_prefix
            && self.should_defer_to_minor_typo(
                eval_keys,
                current_layout,
                target.zipf,
                effective_ctx,
                false,
            )
        {
            return None;
        }
        let prefix_out = if peeled_prefix {
            render_keystrokes(&keys[..1], target.layout)
        } else {
            String::new()
        };
        Some(SwitchDecision {
            from_layout: current_layout,
            to_layout: target.layout,
            from_text: current_text,
            to_text: format!("{prefix_out}{}", target.text),
            reason: format!(
                "model(Δ={best_margin:+.2}, lm:{:.2}->{:.2}, z:{:.1}->{:.1})",
                best_cur.lm_score, target.lm_score, best_cur.zipf, target.zipf
            ),
        })
    }

    /// True when a standalone 2-char token with no prior context (`effective_ctx == 0`) has an
    /// inflated unigram Zipf in `current_layout` (e.g. `fi` from `wi-fi`/`sci-fi` vs Hebrew `כן`,
    /// or `מם` vs English `no`) while `ContextGRULM` at sentence start (`BOS`) overwhelmingly
    /// prefers the target word (single-token high-BOS target vs fragmented low-BOS source).
    #[allow(clippy::too_many_arguments)]
    fn has_strong_bos_2char_prior(
        &self,
        eval_current_text: &str,
        cur_core: &str,
        tgt_core: &str,
        used_fair_slash: bool,
        eff_cur_clean: bool,
        current_layout: Layout,
        target_layout: Layout,
        cand_zipf: f32,
        eff_cur_lm: f32,
        margin: f32,
    ) -> bool {
        if cand_zipf < 6.0 {
            return false;
        }
        let (Some(ctx_cur), Some(ctx_tgt)) = (self.ctx(current_layout), self.ctx(target_layout))
        else {
            return false;
        };
        let eff_cur_core = if used_fair_slash {
            cur_core.trim_end_matches('/')
        } else {
            cur_core
        };
        // Allow bare 2-char words (and `fair_us_slash` like `fi/` -> `כן.`) or trailing `!`/`?`
        // (matching live daemon trigger behavior for `fi!` / `fi?`), while leaving quoted/code
        // forms like `"fi"`, `(fi)`, or `fi:` untouched.
        let trailing_sentence_punct = !eff_cur_clean
            && !eff_cur_core.is_empty()
            && eval_current_text.trim_end_matches(['!', '?']) == eff_cur_core;
        if !eff_cur_clean && !trailing_sentence_punct {
            return false;
        }
        let (core_cur_lm, core_margin) = if trailing_sentence_punct {
            let s_cur = self.score_candidate(eff_cur_core, current_layout);
            let s_tgt = self.score_candidate(tgt_core, target_layout);
            (s_cur.lm_score, s_tgt.total - s_cur.total)
        } else {
            (eff_cur_lm, margin)
        };
        if core_cur_lm > -3.50 || core_margin < 2.0 {
            return false;
        }
        let cur_word = if current_layout == Layout::Us {
            eff_cur_core.to_lowercase()
        } else {
            eff_cur_core.to_string()
        };
        let tgt_word = if target_layout == Layout::Us {
            tgt_core.to_lowercase()
        } else {
            tgt_core.to_string()
        };
        let cur_bos = ctx_cur.score_candidates_detailed(&[], &[cur_word], &[])[0];
        if cur_bos.n_tokens < 2 || cur_bos.ctx_lp > -11.5 {
            return false;
        }
        let tgt_bos = ctx_tgt.score_candidates_detailed(&[], &[tgt_word], &[])[0];
        tgt_bos.n_tokens == 1
            && tgt_bos.ctx_lp >= -7.0
            && (tgt_bos.ctx_lp - cur_bos.ctx_lp) >= 5.0
    }

    /// True when `eval_keys` is already an unambiguous high-confidence minor typo in
    /// `current_layout` whose target word is strong enough relative to the cross-layout
    /// candidate (`tgt_z`) that we should defer layout switching and let typo correction run.
    fn should_defer_to_minor_typo(
        &self,
        eval_keys: &[KeyStroke],
        current_layout: Layout,
        tgt_z: f32,
        effective_ctx: usize,
        is_prefix: bool,
    ) -> bool {
        let Some(cur_typo) = self.suggest_minor_typo(eval_keys, current_layout, &[]) else {
            return false;
        };
        let typo_core = strip_outer_punct(&cur_typo.to_text, current_layout);
        let typo_z = self.wf(current_layout).zipf(typo_core);
        if typo_z < 3.5 {
            return false;
        }
        if is_prefix && tgt_z == 0.0 {
            return true;
        }
        if effective_ctx >= 1 && typo_z >= tgt_z + 1.5 {
            return true;
        }
        // High-confidence 1-edit/swap same-layout typo (e.g. `caht` -> `chat` z=4.57 vs `בשיא` z=4.34):
        // require a close single-edit alignment so genuine cross-layout words still switch cleanly.
        if typo_z >= 4.0 && eval_keys.len() >= 4 {
            let cur_text = render_keystrokes(eval_keys, current_layout);
            let cur_core = strip_outer_punct(&cur_text, current_layout);
            let cur_low = if current_layout == Layout::Us {
                cur_core.to_lowercase()
            } else {
                cur_core.to_string()
            };
            let tgt_low = if current_layout == Layout::Us {
                typo_core.to_lowercase()
            } else {
                typo_core.to_string()
            };
            let al = crate::keyboard_align::keyboard_align(&cur_low, &tgt_low, current_layout);
            if al.dl_ops == 1 && al.cost <= 0.60 {
                let min_typo_z = if effective_ctx >= 1 {
                    tgt_z - 0.35
                } else {
                    tgt_z
                };
                if typo_z >= min_typo_z {
                    return true;
                }
            }
        }
        false
    }

    /// Detect a domain name typed while stuck in Hebrew layout (e.g. `דופקרערקקמץבב` -> `supergreen.cc`,
    /// `עםםעךקץבםצ` -> `google.com`, `טמקאץבםץןך` -> `ynet.co.il`).
    pub fn detect_il_to_us_domain(
        &self,
        keys: &[KeyStroke],
        il_text: &str,
    ) -> Option<SwitchDecision> {
        self.detect_foreign_to_us_domain(keys, il_text, Layout::Il)
    }

    /// Detect a domain name typed while stuck in Russian layout (e.g. `пщщпдуюсщь` -> `google.com`,
    /// `нфтвучюкг` -> `yandex.ru`).
    pub fn detect_ru_to_us_domain(
        &self,
        keys: &[KeyStroke],
        ru_text: &str,
    ) -> Option<SwitchDecision> {
        self.detect_foreign_to_us_domain(keys, ru_text, Layout::Ru)
    }

    fn detect_foreign_to_us_domain(
        &self,
        keys: &[KeyStroke],
        src_text: &str,
        from_layout: Layout,
    ) -> Option<SwitchDecision> {
        if !matches!(from_layout, Layout::Il | Layout::Ru) || !self.has_layout(from_layout) {
            return None;
        }
        let dot_ch = if from_layout == Layout::Il { 'ץ' } else { 'ю' };
        let src_wf = self.wf(from_layout);
        let src_lm_model = self.lm(from_layout);

        let us_text = render_keystrokes(keys, Layout::Us);
        if us_text.is_empty()
            || !us_text.contains('.')
            || self.ignore_words.contains(&us_text.to_lowercase())
        {
            return None;
        }
        let u = strip_domain_outer(&us_text);
        if !u.contains('.') || u.starts_with('.') || u.ends_with('.') {
            return None;
        }
        if !u
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-')
        {
            return None;
        }
        let labels: Vec<&str> = u.split('.').collect();
        if labels.len() < 2
            || labels
                .iter()
                .any(|lb| lb.is_empty() || lb.starts_with('-') || lb.ends_with('-'))
        {
            return None;
        }
        let tld = *labels.last()?;
        if !IL_TO_US_COMMON_TLDS.contains(&tld)
            || labels
                .iter()
                .all(|lb| lb.bytes().all(|b| b.is_ascii_digit()))
        {
            return None;
        }

        let src_u = strip_domain_outer(src_text);
        if src_u.is_empty() || src_wf.zipf(src_u) > 0.0 {
            return None;
        }
        let src_parts: Vec<&str> = src_u.split(dot_ch).collect();
        if src_parts.len() != labels.len() {
            return None;
        }

        let first_with_dot = format!("{}{dot_ch}", src_parts[0]);
        let z_first_dot = src_wf.zipf(&first_with_dot);
        let z_first_bare = src_wf.zipf(src_parts[0]);
        let main_idx = if labels.len() >= 3 && IL_TO_US_SLD_SECOND.contains(&labels[labels.len() - 2])
        {
            labels.len() - 3
        } else {
            labels.len() - 2
        };
        let main_us = labels[main_idx];
        let main_src = src_parts[main_idx];

        let (us_lm, src_lm);
        if main_us.len() == 1 {
            if !(IL_TO_US_UNAMBIG_SHORT_TLDS.contains(&tld)
                && src_wf.zipf(src_parts[src_parts.len() - 1]) < 2.0
                && z_first_dot < 2.5)
            {
                return None;
            }
            us_lm = self.lm_en.mean_log_prob(tld);
            src_lm = src_lm_model.mean_log_prob(src_u);
        } else {
            if z_first_dot >= 1.5 || z_first_bare >= 2.0 {
                return None;
            }
            if main_idx != 0 {
                let main_dot = format!("{main_src}{dot_ch}");
                if src_wf.zipf(&main_dot) >= 1.5 || src_wf.zipf(main_src) >= 2.0 {
                    return None;
                }
            }
            let main_alpha: String = main_us.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            if main_alpha.len() < 2 {
                return None;
            }
            us_lm = self.lm_en.mean_log_prob(&main_alpha);
            src_lm = src_lm_model.mean_log_prob(main_src);
            let us_z = self
                .wf_en
                .zipf(&main_alpha)
                .max(target_compound_zipf(&self.wf_en, &main_alpha));
            let has_nonfinal_sofit =
                from_layout == Layout::Il && has_nonfinal_hebrew_sofit(main_src);
            if labels.len() >= 3 {
                if us_lm < -3.85 {
                    return None;
                }
            } else if has_nonfinal_sofit && us_lm >= -3.85 && us_lm > src_lm {
                // Non-final Hebrew sofit inside main label (e.g. 'ורןהץצק' -> 'uriv.me')
            } else {
                let ru_unambig_tld = from_layout == Layout::Ru
                    && IL_TO_US_UNAMBIG_SHORT_TLDS.contains(&tld)
                    && us_z >= 3.0
                    && us_lm >= -3.85
                    && src_lm_model.mean_log_prob(src_u) <= -3.70;
                if !ru_unambig_tld {
                    if !(us_z >= 2.0 || us_lm >= -3.50) {
                        return None;
                    }
                    if (us_lm - src_lm) < 1.1 {
                        return None;
                    }
                    if from_layout == Layout::Ru
                        && tld.len() == 2
                        && us_z < 3.0
                        && src_lm_model.mean_log_prob(src_u) > -3.50
                    {
                        return None;
                    }
                }
            }
        }

        let reason = format!("domain(.{tld}, lm:{src_lm:.2}->{us_lm:.2})");
        Some(SwitchDecision {
            from_layout,
            to_layout: Layout::Us,
            from_text: src_text.to_string(),
            to_text: us_text,
            reason,
        })
    }

    /// Joint Bayesian multi-word sequence detection (port of Python `detect_sequence`).
    pub fn detect_sequence(
        &self,
        word_keys: &[Vec<KeyStroke>],
        current_layout: Layout,
        available_layouts: &[Layout],
        context_words: usize,
    ) -> Option<SwitchDecision> {
        let k = word_keys.len();
        if k < 2 || available_layouts.len() < 2 || !self.has_layout(current_layout) {
            return None;
        }

        let mut cur_texts = Vec::with_capacity(k);
        let mut cur_scores = Vec::with_capacity(k);
        let mut distinct_low: FxHashSet<String> = FxHashSet::default();

        let ru_target_active = current_layout == Layout::Us
            && available_layouts.contains(&Layout::Ru)
            && self.has_ru();
        let mut ru_only_non_prose = false;

        for keys in word_keys {
            if keys.len() < self.min_word_length || keys.len() > 40 {
                return None;
            }
            let text = render_keystrokes(keys, current_layout);
            if text.is_empty() {
                return None;
            }
            if text.starts_with('-') {
                return None;
            }
            if ru_target_active {
                if text.chars().any(is_always_non_prose_char) {
                    return None;
                }
                if text.chars().any(is_non_prose_char) || text.starts_with(':') {
                    ru_only_non_prose = true;
                }
            } else {
                if text.chars().any(is_non_prose_char) {
                    return None;
                }
                if current_layout == Layout::Us && text.starts_with(':') {
                    return None;
                }
            }
            let low = text.to_lowercase();
            if self.ignore_words.contains(&low) {
                return None;
            }
            if current_layout == Layout::Us && is_camel_case(&text) {
                return None;
            }
            let core = strip_outer_punct(&text, current_layout);
            if self.ignore_words.contains(&core.to_lowercase()) {
                return None;
            }
            distinct_low.insert(low);
            cur_scores.push(self.score_candidate(&text, current_layout));
            cur_texts.push(text);
        }

        if distinct_low.len() < 2 {
            return None;
        }

        let mut best_layout: Option<Layout> = None;
        let mut best_tgt_texts: Vec<String> = Vec::new();
        let mut best_joint_delta = 0.0f32;

        for &layout in available_layouts {
            if layout == current_layout || !self.has_layout(layout) {
                continue;
            }
            if ru_only_non_prose && layout != Layout::Ru {
                continue;
            }
            let mut tgt_texts = Vec::with_capacity(k);
            let mut deltas = Vec::with_capacity(k);
            let mut word_pens = Vec::with_capacity(k);
            let mut valid = true;

            for (keys, cur_sc) in word_keys.iter().zip(cur_scores.iter()) {
                let tgt_text = render_keystrokes(keys, layout);
                if tgt_text.is_empty() || tgt_text == cur_sc.text {
                    valid = false;
                    break;
                }
                if current_layout == Layout::Us
                    && layout == Layout::Ru
                    && (cur_sc.text.chars().any(is_non_prose_char) || cur_sc.text.contains(':'))
                    && !is_valid_us_to_ru_shifted_token(&cur_sc.text, &tgt_text)
                {
                    valid = false;
                    break;
                }
                let tgt_core = strip_outer_punct(&tgt_text, layout);
                let tgt_core_len = tgt_core.chars().count();
                if tgt_core_len < self.min_word_length {
                    valid = false;
                    break;
                }
                let raw_tgt_sc = self.score_candidate(&tgt_text, layout);
                let (eff_cur_sc, tgt_sc, _) = self.fair_us_slash_scores(cur_sc, &raw_tgt_sc);
                if tgt_sc.zipf == 0.0 || tgt_sc.lm_score < -3.8 {
                    valid = false;
                    break;
                }
                if current_layout == Layout::Us {
                    if layout == Layout::Ru
                        && is_ru_2char_punct_fragment(&cur_sc.text, tgt_core_len)
                    {
                        valid = false;
                        break;
                    }
                    if layout == Layout::Il && tgt_sc.zipf < 6.0 {
                        let mut cs = cur_sc.text.chars();
                        if let (Some(c0), Some(c1), None) = (cs.next(), cs.next(), cs.next()) {
                            if c0.is_ascii_alphabetic() && matches!(c1, ',' | '.') {
                                valid = false;
                                break;
                            }
                        }
                    }
                }
                let delta = tgt_sc.total - eff_cur_sc.total;
                if delta <= 0.0 {
                    valid = false;
                    break;
                }

                let mut wp = 0.0f32;
                if tgt_core_len == 2 {
                    wp += 0.65;
                }
                if eff_cur_sc.zipf > 2.4 {
                    wp += (eff_cur_sc.zipf - 2.4) * 0.40;
                }
                if eff_cur_sc.zipf >= 3.5 && eff_cur_sc.lm_score >= -3.25 {
                    wp += 1.40;
                }

                tgt_texts.push(tgt_text);
                deltas.push(delta);
                word_pens.push(wp);
            }

            if !valid {
                continue;
            }

            let joint_delta: f32 = deltas.iter().sum();
            let max_delta = deltas.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let avg_pen: f32 = word_pens.iter().sum::<f32>() / (k as f32);
            let required =
                SWITCH_MARGIN + avg_pen + if context_words >= 1 { 1.45 } else { 0.0 };
            if joint_delta >= required && max_delta >= 1.2 && joint_delta > best_joint_delta {
                best_joint_delta = joint_delta;
                best_layout = Some(layout);
                best_tgt_texts = tgt_texts;
            }
        }

        let to_layout = best_layout?;
        Some(SwitchDecision {
            from_layout: current_layout,
            to_layout,
            from_text: cur_texts.join(" "),
            to_text: best_tgt_texts.join(" "),
            reason: format!("seq-model(Δ={best_joint_delta:+.2}, n={k})"),
        })
    }

    /// Detect a mistyped word LIVE mid-word (before Space/Enter) using autoregressive CharGRU
    /// prefix log-probabilities + corpus prefix impossibility (port of Python `detect_prefix`).
    pub fn detect_prefix(
        &self,
        keys: &[KeyStroke],
        current_layout: Layout,
        available_layouts: &[Layout],
        context_words: usize,
    ) -> Option<SwitchDecision> {
        if available_layouts.len() < 2
            || keys.len() < 3
            || keys.len() > 20
            || !self.has_layout(current_layout)
        {
            return None;
        }
        if keys.last()?.shift {
            return None;
        }

        let current_text = render_keystrokes(keys, current_layout);
        if current_text.is_empty() {
            return None;
        }

        let first_char = current_text.chars().next()?;
        let mut peeled_prefix = false;
        let mut slash_prefix = false;
        let mut eval_keys = keys;
        let mut eval_cur = current_text.as_str();

        if keys.len() >= 4 && is_leading_sigil(first_char) {
            let first_str = first_char.to_string();
            let invariant = available_layouts
                .iter()
                .all(|&l| render_keystrokes(&keys[..1], l) == first_str);
            if invariant {
                peeled_prefix = true;
                eval_keys = &keys[1..];
                eval_cur = &current_text[first_char.len_utf8()..];
            }
        } else if matches!(current_layout, Layout::Il | Layout::Ru)
            && keys.len() >= 4
            && first_char == '.'
            && keys[1] != keys[0]
            && available_layouts.contains(&Layout::Us)
            && render_keystrokes(&keys[..1], Layout::Us) == "/"
        {
            peeled_prefix = true;
            slash_prefix = true;
            eval_keys = &keys[1..];
            eval_cur = &current_text[first_char.len_utf8()..];
        }

        let min_eval_len = if current_layout == Layout::Il { 3 } else { 4 };
        if eval_keys.len() < min_eval_len {
            return None;
        }

        if eval_cur.starts_with('-') {
            return None;
        }
        let ru_target_active = current_layout == Layout::Us
            && available_layouts.contains(&Layout::Ru)
            && self.has_ru();
        if ru_target_active {
            if eval_cur
                .chars()
                .any(|c| is_always_non_prose_char(c) || is_ru_shifted_punct_key(c))
            {
                return None;
            }
        } else if eval_cur.chars().any(is_non_prose_char) {
            return None;
        }
        if self.ignore_words.contains(&current_text.to_lowercase())
            || self.ignore_words.contains(&eval_cur.to_lowercase())
        {
            return None;
        }

        let cur_prefs = &prefix_index(self.wf(current_layout), current_layout).prefs;
        let mut ru_only_prefix = false;
        if current_layout == Layout::Us {
            if eval_cur
                .chars()
                .any(|c| matches!(c, '/' | '\\' | '(' | ')'))
            {
                return None;
            }
            if ru_target_active {
                // Shifted Russian letter keys (<, >, ~, :) are valid only at index 0 (TitleCase)
                // in mid-word prefixes, protecting `<div>`, `key:value`, `:emoji:`, `x<y`.
                if eval_cur.chars().skip(1).any(is_ru_shifted_letter_key) {
                    return None;
                }
                let has_lead_ru_shifted = eval_cur
                    .chars()
                    .next()
                    .is_some_and(is_ru_shifted_letter_key);
                let has_dot = eval_cur.contains('.');
                let ends_comma = eval_cur.ends_with(',');
                if has_dot {
                    if eval_cur.starts_with("..") {
                        return None;
                    }
                    let first_seg = eval_cur.split('.').next().unwrap_or("");
                    let first_low = first_seg.to_lowercase();
                    if first_seg.len() >= 2
                        && (self.wf_en.zipf(&first_low) >= 2.0
                            || (first_seg.len() >= 3 && cur_prefs.contains(&first_low)))
                    {
                        return None;
                    }
                }
                if ends_comma {
                    let stem = eval_cur.trim_end_matches(',');
                    let stem_low = stem.to_lowercase();
                    if stem.len() >= 2
                        && (self.wf_en.zipf(&stem_low) >= 2.0
                            || (stem.len() >= 3 && cur_prefs.contains(&stem_low)))
                    {
                        return None;
                    }
                }
                ru_only_prefix = has_lead_ru_shifted || has_dot || ends_comma;
            } else if eval_cur.chars().any(|c| matches!(c, '.' | ':')) || eval_cur.ends_with(',') {
                return None;
            }
            if is_camel_case(eval_cur)
                || eval_cur.chars().skip(1).any(|c| c.is_ascii_uppercase())
            {
                return None;
            }
        } else {
            if eval_cur
                .chars()
                .any(|c| matches!(c, '.' | ':' | '\\' | '(' | ')'))
            {
                return None;
            }
            if eval_cur.chars().any(|c| c.is_ascii_uppercase()) {
                return None;
            }
        }

        let eval_cur_low = if matches!(current_layout, Layout::Us | Layout::Ru) {
            eval_cur.to_lowercase()
        } else {
            eval_cur.to_string()
        };
        if !slash_prefix && cur_prefs.contains(&eval_cur_low) {
            return None;
        }

        let is_short_il = current_layout == Layout::Il && eval_keys.len() == 3 && !slash_prefix;
        let mut has_nonfinal_sofit = false;
        if is_short_il {
            if eval_cur.ends_with(',') {
                return None;
            }
            has_nonfinal_sofit = has_nonfinal_hebrew_sofit(eval_cur);
            if eval_cur.ends_with('\'') && !has_nonfinal_sofit {
                return None;
            }
        }

        let cur_lm = self.lm(current_layout);
        let cur_wf = self.wf(current_layout);
        let mut lp_cur: Option<f32> = None;
        let mut cur_z: f32 = 0.0;
        let mut best_target: Option<(Layout, String, f32, f32, f32)> = None;

        for &layout in available_layouts {
            if layout == current_layout || !self.has_layout(layout) {
                continue;
            }
            if ru_only_prefix && layout != Layout::Ru {
                continue;
            }
            if slash_prefix && render_keystrokes(&keys[..1], layout) != "/" {
                continue;
            }
            let eval_tgt = render_keystrokes(eval_keys, layout);
            if eval_tgt.is_empty() || eval_tgt == eval_cur {
                continue;
            }
            if !is_clean_script_token(&eval_tgt, layout) {
                continue;
            }
            if ru_only_prefix && !has_valid_cyrillic_case(&eval_tgt) {
                continue;
            }

            let tgt_prefs = &prefix_index(self.wf(layout), layout).prefs;
            let tgt_wf = self.wf(layout);
            let mut tgt_z = tgt_wf.zipf(&eval_tgt);
            let mut sofit_comp_z_pre = 0.0f32;
            let mut sofit_swap_z_pre = 0.0f32;

            if current_layout == Layout::Il
                && layout == Layout::Us
                && tgt_z == 0.0
                && eval_tgt.len() >= 6
                && eval_tgt.is_ascii()
                && eval_tgt.bytes().all(|b| b.is_ascii_lowercase())
            {
                let comp_z_pre = if eval_tgt.len() >= 7 {
                    target_compound_zipf(&self.wf_en, &eval_tgt)
                } else {
                    0.0
                };
                if comp_z_pre >= 3.5 {
                    tgt_z = comp_z_pre;
                } else {
                    sofit_comp_z_pre = il_sofit_to_us_compound_zipf(
                        &self.wf_en,
                        &self.wf_he,
                        eval_cur,
                        &eval_tgt,
                        cur_prefs,
                    );
                    if sofit_comp_z_pre >= 2.8 {
                        tgt_z = sofit_comp_z_pre;
                    } else if !slash_prefix && !tgt_prefs.contains(&eval_tgt) {
                        sofit_swap_z_pre =
                            self.il_sofit_to_us_swap_zipf(eval_cur, &eval_tgt, eval_keys);
                        if sofit_swap_z_pre >= 3.8 {
                            tgt_z = sofit_swap_z_pre;
                        }
                    }
                }
            }

            let eval_tgt_low = if matches!(layout, Layout::Us | Layout::Ru) {
                eval_tgt.to_lowercase()
            } else {
                eval_tgt.clone()
            };
            if !tgt_prefs.contains(&eval_tgt_low) && tgt_z < 1.8 {
                continue;
            }

            let cur_lp_val = match lp_cur {
                Some(v) => v,
                None => {
                    let v = cur_lm.prefix_mean_log_prob(eval_cur);
                    cur_z = cur_wf.zipf(eval_cur);
                    let max_lp_cur = if is_short_il {
                        if has_nonfinal_sofit {
                            -4.8
                        } else {
                            -5.5
                        }
                    } else {
                        -3.25
                    };
                    if !slash_prefix && v > max_lp_cur {
                        return None;
                    }
                    lp_cur = Some(v);
                    v
                }
            };

            let tgt_lm = self.lm(layout);
            let lp_tgt = if layout == Layout::Ru && eval_tgt.chars().any(char::is_uppercase) {
                tgt_lm
                    .prefix_mean_log_prob(&eval_tgt)
                    .max(tgt_lm.prefix_mean_log_prob(&eval_tgt_low))
            } else {
                tgt_lm.prefix_mean_log_prob(&eval_tgt)
            };
            let min_lp_tgt = if is_short_il {
                if tgt_z >= 3.5 {
                    -3.85
                } else {
                    -3.2
                }
            } else {
                -3.2
            };

            let lm_delta = lp_tgt - cur_lp_val;
            let mut total_delta =
                (lp_tgt + ZIPF_WEIGHT * tgt_z) - (cur_lp_val + ZIPF_WEIGHT * cur_z);
            let effective_ctx = if peeled_prefix { 0 } else { context_words };
            let ctx_bump = if effective_ctx >= 1 { 0.65 } else { 0.0 };

            if sofit_comp_z_pre >= 2.8 {
                if !(cur_z == 0.0
                    && cur_lp_val <= -4.80
                    && lp_tgt >= -3.20
                    && lm_delta >= 1.80
                    && tgt_lm.mean_log_prob(&eval_tgt) >= -3.10)
                {
                    continue;
                }
            } else if sofit_swap_z_pre >= 3.8 {
                if !(cur_z == 0.0
                    && cur_lp_val <= -4.50
                    && lp_tgt >= -4.20
                    && lm_delta >= 1.20)
                {
                    continue;
                }
            } else if is_short_il {
                if lp_tgt < min_lp_tgt || lm_delta < (2.2 + ctx_bump) {
                    continue;
                }
            } else {
                let path_a = (eval_keys.len() >= 5 || tgt_z > 0.0)
                    && lp_tgt >= min_lp_tgt
                    && cur_lp_val <= -3.75
                    && lm_delta >= (1.65 + ctx_bump);
                let min_dlm_b = if tgt_z >= 5.0 && eval_keys.len() >= 5 {
                    0.90
                } else {
                    1.05
                };
                let path_b = lp_tgt >= min_lp_tgt
                    && cur_z == 0.0
                    && tgt_z >= 3.8
                    && cur_lp_val <= -3.25
                    && lm_delta >= (min_dlm_b + 0.4 * ctx_bump)
                    && total_delta >= (4.2 + ctx_bump);

                let mut path_c = false;
                if !(path_a || path_b)
                    && cur_z == 0.0
                    && tgt_z >= 2.0
                    && lp_tgt >= -3.7
                    && ((eval_keys.len() >= 5 && cur_lp_val <= -4.2)
                        || (eval_keys.len() == 4 && cur_lp_val <= -5.5))
                {
                    let flm_tgt = if layout == Layout::Ru && eval_tgt.chars().any(char::is_uppercase)
                    {
                        tgt_lm
                            .mean_log_prob(&eval_tgt)
                            .max(tgt_lm.mean_log_prob(&eval_tgt_low))
                    } else {
                        tgt_lm.mean_log_prob(&eval_tgt)
                    };
                    if flm_tgt >= -3.25 {
                        let flm_cur = cur_lm.mean_log_prob(eval_cur);
                        let full_delta = (flm_tgt + ZIPF_WEIGHT * tgt_z) - flm_cur;
                        if full_delta >= (3.8 + ctx_bump) {
                            path_c = true;
                            total_delta = full_delta;
                        }
                    }
                }

                let mut path_s = false;
                if !(path_a || path_b || path_c)
                    && slash_prefix
                    && eval_keys.len() >= 3
                    && tgt_z >= 3.5
                    && lp_tgt >= -3.00
                    && tgt_lm.mean_log_prob(&eval_tgt) >= -3.00
                {
                    path_s = true;
                    total_delta = total_delta.max(4.0);
                }

                if !(path_a || path_b || path_c || path_s) {
                    continue;
                }
            }

            if best_target
                .as_ref()
                .map_or(true, |b| total_delta > b.4)
            {
                best_target = Some((layout, eval_tgt, lp_tgt, tgt_z, total_delta));
            }
        }

        let (tgt_layout, eval_tgt, lp_tgt, tgt_z, total_delta) = best_target?;
        let lp_cur_val = lp_cur?;

        // Defer mid-word switch if current-layout keystrokes are already a strong same-layout minor typo
        let effective_ctx = if peeled_prefix { 0 } else { context_words };
        if !slash_prefix
            && self.should_defer_to_minor_typo(eval_keys, current_layout, tgt_z, effective_ctx, true)
        {
            return None;
        }

        let prefix_out = if peeled_prefix {
            render_keystrokes(&keys[..1], tgt_layout)
        } else {
            String::new()
        };
        Some(SwitchDecision {
            from_layout: current_layout,
            to_layout: tgt_layout,
            from_text: current_text,
            to_text: format!("{prefix_out}{eval_tgt}"),
            reason: format!(
                "mid-word(Δ={total_delta:+.2}, plm:{lp_cur_val:.2}->{lp_tgt:.2}, z:{tgt_z:.1})"
            ),
        })
    }

    /// Decide whether an immediately preceding word should also be replayed in `to_layout`
    /// when the current word triggered `from_layout -> to_layout` (port of Python `back_correct_keys`).
    pub fn back_correct_keys(
        &self,
        keys: &[KeyStroke],
        from_layout: Layout,
        to_layout: Layout,
        allow_typo: bool,
        context_words: usize,
        next_word: Option<&str>,
    ) -> Option<Vec<KeyStroke>> {
        if keys.is_empty()
            || keys.len() > 30
            || from_layout == to_layout
            || !self.has_layout(from_layout)
            || !self.has_layout(to_layout)
        {
            return None;
        }

        let cur_text = render_keystrokes(keys, from_layout);
        let tgt_text = render_keystrokes(keys, to_layout);
        if cur_text.is_empty() || tgt_text.is_empty() || cur_text == tgt_text {
            return None;
        }
        if cur_text.starts_with('-') {
            return None;
        }
        if from_layout == Layout::Us && to_layout == Layout::Ru {
            if cur_text.chars().any(is_always_non_prose_char) {
                return None;
            }
            if (cur_text.chars().any(is_non_prose_char) || cur_text.contains(':'))
                && !is_valid_us_to_ru_shifted_token(&cur_text, &tgt_text)
            {
                return None;
            }
        } else {
            if cur_text.chars().any(is_non_prose_char) {
                return None;
            }
            if from_layout == Layout::Us && cur_text.starts_with(':') {
                return None;
            }
        }
        if self.ignore_words.contains(&cur_text.to_lowercase()) {
            return None;
        }

        // Hebrew laughter 'חח'+ typed in US layout ('jj'+) right before a Hebrew word
        if from_layout == Layout::Us && to_layout == Layout::Il {
            let cur_laugh = cur_text.trim_end_matches(|c: char| matches!(c, '.' | ',' | '!' | '?'));
            if cur_laugh.len() >= 2 && cur_laugh.bytes().all(|b| b == b'j') {
                return Some(keys.to_vec());
            }
        }

        let raw_cur_sc = self.score_candidate(&cur_text, from_layout);
        let raw_tgt_sc = self.score_candidate(&tgt_text, to_layout);
        let (cur_sc, tgt_sc, _) = self.fair_us_slash_scores(&raw_cur_sc, &raw_tgt_sc);

        // Standalone 1-char prefix words (e.g. 'ן' -> 'i', 'ש' -> 'a', 'z' -> 'я', 'd' -> 'в')
        if keys.len() == 1 {
            let min_lm = if to_layout == Layout::Ru { -4.4 } else { -3.7 };
            if tgt_sc.zipf >= 6.5
                && tgt_sc.lm_score >= min_lm
                && (tgt_sc.total - cur_sc.total) >= 1.5
            {
                return Some(keys.to_vec());
            }
            return None;
        }

        let delta = tgt_sc.total - cur_sc.total;
        let multi_ok = (tgt_sc.lm_score >= -3.4
            && ((tgt_sc.zipf >= 3.5 && delta >= -1.2)
                || (tgt_sc.zipf >= 2.0 && delta > 0.0)
                || (cur_sc.zipf == 0.0
                    && cur_sc.lm_score <= -4.5
                    && tgt_sc.lm_score >= -3.0
                    && tgt_sc.zipf >= 1.5
                    && delta >= 2.5)))
            || (tgt_sc.lm_score >= -3.65
                && keys.len() >= 3
                && cur_sc.zipf < 3.0
                && tgt_sc.zipf >= 3.5
                && delta >= 0.8);

        if multi_ok {
            // Protect bilingual code-switch boundaries mid-sentence (e.g. 'אני עובד עם github')
            if context_words >= 1 && cur_sc.zipf >= 4.0 {
                let next_w = next_word?;
                let ctx_lm = self.ctx(to_layout)?;
                let mut tgt_clean = strip_outer_punct(&tgt_text, to_layout).to_string();
                let mut next_clean = strip_outer_punct(next_w, to_layout).to_string();
                if to_layout == Layout::Us {
                    tgt_clean = tgt_clean.to_lowercase();
                    next_clean = next_clean.to_lowercase();
                }
                if tgt_clean.is_empty() || next_clean.is_empty() {
                    return None;
                }
                let prev_arr = [tgt_clean];
                let cand_arr = [next_clean];
                let lp_pair = ctx_lm.score_candidates(&prev_arr, &cand_arr, &[])[0];
                let lp_base = ctx_lm.score_candidates(&[], &cand_arr, &[])[0];
                if !(lp_pair >= -6.5 || (lp_pair >= -8.5 && (lp_pair - lp_base) >= 0.0)) {
                    return None;
                }
            }
            return Some(keys.to_vec());
        }

        // Hebrew loanwords ending with foreign-consonant geresh ("הקאץ'", "פיץ'", "סנדוויץ'")
        if from_layout == Layout::Us
            && to_layout == Layout::Il
            && keys.len() >= 4
            && cur_sc.zipf == 0.0
            && tgt_text.ends_with('\'')
            && tgt_text.chars().count() >= 4
        {
            let tgt_chars: Vec<char> = tgt_text.chars().collect();
            let penult = tgt_chars[tgt_chars.len() - 2];
            if matches!(penult, 'ץ' | 'ג' | 'ז' | 'צ') {
                let base_il = &tgt_text[..tgt_text.len() - 1];
                if is_clean_script_token(base_il, Layout::Il) {
                    let mut base_z = self.wf_he.zipf(base_il);
                    if base_z < 1.5 && base_il.chars().count() >= 5 {
                        for pref_he in ["שה", "ש", "ה", "ב", "ל", "מ", "ו", "כ"] {
                            if let Some(rest) = base_il.strip_prefix(pref_he) {
                                if rest.chars().count() >= 3 {
                                    let pz_he = self.wf_he.zipf(rest);
                                    if pz_he >= 1.6 {
                                        base_z = base_z.max(pz_he);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if base_z >= 1.5 {
                        let base_lm = self.lm_he.mean_log_prob(base_il);
                        let base_tot = base_lm + ZIPF_WEIGHT * base_z;
                        if base_lm >= -3.85 && (base_tot - cur_sc.total) >= 1.5 {
                            return Some(keys.to_vec());
                        }
                    }
                }
            }
        }

        // Wrong-layout prefix word that also had a 1-edit minor typo (e.g. 'חדוא' -> 'jsut' -> 'just')
        if allow_typo && keys.len() >= 3 && cur_sc.zipf <= 2.2 && cur_sc.total <= -0.80 {
            if let Some(typo) = self.suggest_minor_typo(keys, to_layout, &[]) {
                let typo_sc = self.score_candidate(&typo.to_text, to_layout);
                let delta_typo = typo_sc.total - cur_sc.total;
                let typo_core = strip_outer_punct(&typo.to_text, to_layout);
                let typo_zipf = self.wf(to_layout).zipf(typo_core);
                let min_bc_z = if cur_sc.zipf == 0.0 && keys.len() >= 5 {
                    3.3
                } else {
                    4.5
                };
                let ok = (cur_sc.total <= -1.0 && typo_zipf >= min_bc_z && delta_typo >= 3.0)
                    || (typo.kind == "swap"
                        && !cur_text.chars().any(|c| c.is_uppercase())
                        && typo_zipf >= 6.5
                        && delta_typo >= 3.5);
                if ok {
                    if let Some(fixed_keys) = string_to_keystrokes(&typo.to_text, to_layout) {
                        return Some(fixed_keys);
                    }
                }
            }
        }

        None
    }

    /// Boolean wrapper around `back_correct_keys`.
    pub fn should_back_correct(
        &self,
        keys: &[KeyStroke],
        from_layout: Layout,
        to_layout: Layout,
    ) -> bool {
        self.back_correct_keys(keys, from_layout, to_layout, true, 0, None)
            .is_some()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use rustc_hash::FxHashSet;

    use super::*;

    fn test_detector() -> LanguageDetector {
        let mdir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
        LanguageDetector::load(&mdir, 2, FxHashSet::default()).expect("load detector models")
    }

    #[test]
    fn defers_us_to_il_switch_for_strong_same_layout_minor_typo() {
        let det = test_detector();
        let layouts = [Layout::Us, Layout::Il];
        let ks = string_to_keystrokes("caht", Layout::Us).unwrap();

        for ctx in [0, 1, 3] {
            assert!(
                det.detect_switch(&ks, Layout::Us, &layouts, ctx).is_none(),
                "detect_switch must defer `caht` to same-layout typo `chat` (ctx={ctx})"
            );
            assert!(
                det.detect_prefix(&ks, Layout::Us, &layouts, ctx).is_none(),
                "detect_prefix must defer `caht` to same-layout typo `chat` (ctx={ctx})"
            );
        }

        let td = det
            .suggest_minor_typo(&ks, Layout::Us, &[])
            .expect("`caht` should fix to `chat`");
        assert_eq!(td.to_text, "chat");

        // Genuine Hebrew words typed in US layout still switch cleanly at ctx=0.
        for (us_keys, expected_he) in [
            ("akuo", "שלום"),
            ("euk", "קול"),
            ("vrn,", "הרמת"),
            ("knru,", "למרות"),
        ] {
            let k = string_to_keystrokes(us_keys, Layout::Us).unwrap();
            let sw = det
                .detect_switch(&k, Layout::Us, &layouts, 0)
                .unwrap_or_else(|| panic!("expected US->IL switch for {us_keys:?}"));
            assert_eq!(sw.to_layout, Layout::Il);
            assert_eq!(sw.to_text, expected_he);
        }
    }
}
