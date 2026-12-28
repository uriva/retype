//! In-memory rolling flight recorder, local JSONL issue report storage,
//! and explicit PII-verified HTTPS issue-report client.
//!
//! Normal typing NEVER makes network requests. Upload happens ONLY when the
//! user explicitly triggers the report hotkey, reporting is enabled, and the
//! strict local PII verifier (`crate::pii`) confirms zero findings.

use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::config::{config_dir, VERSION};
use crate::keycodes::{
    is_printable_key, render_keystrokes, KeyStroke, Layout, KEY_BACKSPACE, KEY_ENTER, KEY_KPENTER,
    KEY_SPACE,
};
use crate::pii::{check_decision_summary_pii, check_pii};

pub const MAX_RAW_EVENTS: usize = 480;
pub const MAX_DECISIONS: usize = 80;
pub const CAPTURE_WINDOW_S: f64 = 60.0;
pub const DEFAULT_SENTENCE_MAX_WORDS: usize = 20;
pub const DEFAULT_SENTENCE_MAX_CHARS: usize = 240;
pub const DEFAULT_DECISION_SUMMARY_ITEMS: usize = 5;
pub const DEFAULT_DECISION_SUMMARY_CHARS: usize = 320;

pub const DEFAULT_REPORT_ENDPOINT: &str = "https://reports.retype.uriv.me/v1/report";
pub const DEFAULT_DOWNLOAD_URL: &str = "https://retype.uriv.me";
pub const REPORT_TIMEOUT_S: f64 = 5.0;
pub const REPORT_ENV_VAR: &str = "RETYPE_REPORT_URL";
pub const MAX_WIRE_SENTENCE_CHARS: usize = 500;
pub const MAX_WIRE_SUMMARY_CHARS: usize = 600;

const COMMON_ABBREVS: &[&str] = &["e.g.", "i.e.", "etc.", "mr.", "mrs.", "ms.", "dr.", "vs."];

pub fn reports_path() -> PathBuf {
    config_dir().join("reports.jsonl")
}

// ---------------------------------------------------------------------------
// Time & keycode helpers
// ---------------------------------------------------------------------------

fn monotonic_seconds() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_secs_f64()
}

fn format_local_hms() -> String {
    let (_, _, _, h, m, s) = current_local_ymd_hms();
    format!("{h:02}:{m:02}:{s:02}")
}

fn format_local_iso() -> String {
    let (y, mo, d, h, m, s) = current_local_ymd_hms();
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}")
}

#[cfg(unix)]
fn current_local_ymd_hms() -> (i32, u32, u32, u32, u32, u32) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::localtime_r(&secs, &mut tm);
    }
    (
        tm.tm_year + 1900,
        (tm.tm_mon + 1) as u32,
        tm.tm_mday as u32,
        tm.tm_hour as u32,
        tm.tm_min as u32,
        tm.tm_sec as u32,
    )
}

#[cfg(not(unix))]
fn current_local_ymd_hms() -> (i32, u32, u32, u32, u32, u32) {
    // Civil date from Unix epoch seconds (Howard Hinnant's algorithm, UTC)
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m, d, rem / 3600, (rem % 3600) / 60, rem % 60)
}

pub fn keycode_name(code: u16) -> String {
    use crate::keycodes::*;
    match code {
        KEY_ESC => "KEY_ESC".into(),
        KEY_1 => "KEY_1".into(),
        KEY_2 => "KEY_2".into(),
        KEY_3 => "KEY_3".into(),
        KEY_4 => "KEY_4".into(),
        KEY_5 => "KEY_5".into(),
        KEY_6 => "KEY_6".into(),
        KEY_7 => "KEY_7".into(),
        KEY_8 => "KEY_8".into(),
        KEY_9 => "KEY_9".into(),
        KEY_0 => "KEY_0".into(),
        KEY_MINUS => "KEY_MINUS".into(),
        KEY_EQUAL => "KEY_EQUAL".into(),
        KEY_BACKSPACE => "KEY_BACKSPACE".into(),
        KEY_TAB => "KEY_TAB".into(),
        KEY_Q => "KEY_Q".into(),
        KEY_W => "KEY_W".into(),
        KEY_E => "KEY_E".into(),
        KEY_R => "KEY_R".into(),
        KEY_T => "KEY_T".into(),
        KEY_Y => "KEY_Y".into(),
        KEY_U => "KEY_U".into(),
        KEY_I => "KEY_I".into(),
        KEY_O => "KEY_O".into(),
        KEY_P => "KEY_P".into(),
        KEY_LEFTBRACE => "KEY_LEFTBRACE".into(),
        KEY_RIGHTBRACE => "KEY_RIGHTBRACE".into(),
        KEY_ENTER => "KEY_ENTER".into(),
        KEY_LEFTCTRL => "KEY_LEFTCTRL".into(),
        KEY_A => "KEY_A".into(),
        KEY_S => "KEY_S".into(),
        KEY_D => "KEY_D".into(),
        KEY_F => "KEY_F".into(),
        KEY_G => "KEY_G".into(),
        KEY_H => "KEY_H".into(),
        KEY_J => "KEY_J".into(),
        KEY_K => "KEY_K".into(),
        KEY_L => "KEY_L".into(),
        KEY_SEMICOLON => "KEY_SEMICOLON".into(),
        KEY_APOSTROPHE => "KEY_APOSTROPHE".into(),
        KEY_GRAVE => "KEY_GRAVE".into(),
        KEY_LEFTSHIFT => "KEY_LEFTSHIFT".into(),
        KEY_BACKSLASH => "KEY_BACKSLASH".into(),
        KEY_Z => "KEY_Z".into(),
        KEY_X => "KEY_X".into(),
        KEY_C => "KEY_C".into(),
        KEY_V => "KEY_V".into(),
        KEY_B => "KEY_B".into(),
        KEY_N => "KEY_N".into(),
        KEY_M => "KEY_M".into(),
        KEY_COMMA => "KEY_COMMA".into(),
        KEY_DOT => "KEY_DOT".into(),
        KEY_SLASH => "KEY_SLASH".into(),
        KEY_RIGHTSHIFT => "KEY_RIGHTSHIFT".into(),
        KEY_LEFTALT => "KEY_LEFTALT".into(),
        KEY_SPACE => "KEY_SPACE".into(),
        KEY_CAPSLOCK => "KEY_CAPSLOCK".into(),
        KEY_SCROLLLOCK => "KEY_SCROLLLOCK".into(),
        KEY_KPENTER => "KEY_KPENTER".into(),
        KEY_RIGHTCTRL => "KEY_RIGHTCTRL".into(),
        KEY_RIGHTALT => "KEY_RIGHTALT".into(),
        KEY_HOME => "KEY_HOME".into(),
        KEY_UP => "KEY_UP".into(),
        KEY_PAGEUP => "KEY_PAGEUP".into(),
        KEY_LEFT => "KEY_LEFT".into(),
        KEY_RIGHT => "KEY_RIGHT".into(),
        KEY_END => "KEY_END".into(),
        KEY_DOWN => "KEY_DOWN".into(),
        KEY_PAGEDOWN => "KEY_PAGEDOWN".into(),
        KEY_INSERT => "KEY_INSERT".into(),
        KEY_DELETE => "KEY_DELETE".into(),
        KEY_PAUSE => "KEY_PAUSE".into(),
        KEY_LEFTMETA => "KEY_LEFTMETA".into(),
        KEY_RIGHTMETA => "KEY_RIGHTMETA".into(),
        KEY_KEYBOARD => "KEY_KEYBOARD".into(),
        BTN_LEFT => "BTN_LEFT".into(),
        BTN_RIGHT => "BTN_RIGHT".into(),
        BTN_MIDDLE => "BTN_MIDDLE".into(),
        other => format!("KEY_{other}"),
    }
}

fn is_sentence_end_punct(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?')
}

fn is_attached_punct(ch: char) -> bool {
    matches!(ch, ',' | ';' | ':')
}

fn is_common_abbrev(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    COMMON_ABBREVS.iter().any(|&a| a == lower)
}

fn take_first_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn take_last_chars(s: &str, max_chars: usize) -> &str {
    let count = s.chars().count();
    if count <= max_chars {
        return s;
    }
    match s.char_indices().nth(count - max_chars) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

// ---------------------------------------------------------------------------
// FlightRecorder & timing stats
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RecordedEvent {
    pub timestamp: f64,
    pub code: u16,
    pub value: i32,
    pub layout: Option<String>,
    pub shift: bool,
    pub mods: Vec<u16>,
    pub is_pointer: bool,
    pub device: String,
}

#[derive(Debug, Clone)]
pub struct RecordedDecision {
    pub timestamp: f64,
    pub wall_time: String,
    pub kind: String,
    pub from_layout: String,
    pub to_layout: String,
    pub from_text: String,
    pub to_text: String,
    pub reason: String,
    pub context_words: usize,
    pub word_keys: Option<Vec<KeyStroke>>,
    pub trigger: Option<KeyStroke>,
    pub extra: Option<Map<String, Value>>,
    pub timing: Option<Value>,
}

/// Compute compact physical keystroke timing & typing-speed stats for a word buffer.
pub fn summarize_word_timing(
    down_ts: &[f64],
    up_ts: &[Option<f64>],
    mash_pairs: &[(usize, usize)],
) -> Option<Value> {
    let n = down_ts.len();
    if n == 0 {
        return None;
    }
    let iki_ms: Vec<i64> = (1..n)
        .map(|i| ((down_ts[i] - down_ts[i - 1]) * 1000.0).round() as i64)
        .collect();
    let hold_ms: Vec<Value> = (0..n)
        .map(|i| {
            let u = up_ts.get(i).copied().flatten();
            match u {
                Some(ut) if ut >= down_ts[i] => json!(((ut - down_ts[i]) * 1000.0).round() as i64),
                _ => Value::Null,
            }
        })
        .collect();
    let mut overlaps: Vec<Value> = Vec::new();
    let has_any_up = up_ts.iter().any(|u| u.is_some());
    if has_any_up {
        for i in 1..n {
            let prev_up = up_ts.get(i - 1).copied().flatten();
            if prev_up.map_or(true, |pu| down_ts[i] < pu) {
                let dt = ((down_ts[i] - down_ts[i - 1]) * 1000.0).round() as i64;
                overlaps.push(json!([i - 1, i, dt]));
            }
        }
    }
    let dur_s = if n >= 2 {
        down_ts[n - 1] - down_ts[0]
    } else {
        0.0
    };
    let mut out = Map::new();
    out.insert("n_keys".into(), json!(n));
    out.insert(
        "duration_ms".into(),
        json!((dur_s.max(0.0) * 1000.0).round() as i64),
    );
    out.insert("iki_ms".into(), json!(iki_ms));
    out.insert("hold_ms".into(), Value::Array(hold_ms));
    if n >= 2 && dur_s > 0.001 {
        let cps = (((n - 1) as f64 / dur_s) * 100.0).round() / 100.0;
        out.insert("cps".into(), json!(cps));
    }
    if !overlaps.is_empty() {
        out.insert("overlaps".into(), Value::Array(overlaps));
    }
    if !mash_pairs.is_empty() {
        let mp: Vec<Value> = mash_pairs.iter().map(|&(a, b)| json!([a, b])).collect();
        out.insert("mash_pairs".into(), Value::Array(mp));
    }
    Some(Value::Object(out))
}

/// Purely in-memory ring buffer of recent keystrokes and retype decisions.
///
/// Nothing is written to disk until the user explicitly triggers an issue capture.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    pub max_events: usize,
    pub max_decisions: usize,
    pub window_s: f64,
    events: VecDeque<RecordedEvent>,
    decisions: VecDeque<RecordedDecision>,
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::new(MAX_RAW_EVENTS, MAX_DECISIONS, CAPTURE_WINDOW_S)
    }
}

impl FlightRecorder {
    pub fn new(max_events: usize, max_decisions: usize, window_s: f64) -> Self {
        Self {
            max_events,
            max_decisions,
            window_s,
            events: VecDeque::with_capacity(max_events.min(512)),
            decisions: VecDeque::with_capacity(max_decisions.min(128)),
        }
    }

    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    pub fn decision_count(&self) -> usize {
        self.decisions.len()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_event(
        &mut self,
        code: u16,
        value: i32,
        layout: Option<&str>,
        shift: bool,
        mods: &[u16],
        timestamp: Option<f64>,
        is_pointer: bool,
        device: &str,
    ) {
        if self.max_events == 0 {
            return;
        }
        let mut sorted_mods = mods.to_vec();
        sorted_mods.sort_unstable();
        if self.events.len() >= self.max_events {
            self.events.pop_front();
        }
        self.events.push_back(RecordedEvent {
            timestamp: timestamp.unwrap_or_else(monotonic_seconds),
            code,
            value,
            layout: layout.map(str::to_string),
            shift,
            mods: sorted_mods,
            is_pointer,
            device: device.to_string(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_decision(
        &mut self,
        kind: &str,
        from_layout: &str,
        to_layout: &str,
        from_text: &str,
        to_text: &str,
        reason: &str,
        context_words: usize,
        word_keys: Option<Vec<KeyStroke>>,
        trigger: Option<KeyStroke>,
        extra: Option<Map<String, Value>>,
        timing: Option<Value>,
        timestamp: Option<f64>,
    ) {
        if self.max_decisions == 0 {
            return;
        }
        if self.decisions.len() >= self.max_decisions {
            self.decisions.pop_front();
        }
        self.decisions.push_back(RecordedDecision {
            timestamp: timestamp.unwrap_or_else(monotonic_seconds),
            wall_time: format_local_hms(),
            kind: kind.to_string(),
            from_layout: from_layout.to_string(),
            to_layout: to_layout.to_string(),
            from_text: from_text.to_string(),
            to_text: to_text.to_string(),
            reason: reason.to_string(),
            context_words,
            word_keys,
            trigger,
            extra,
            timing,
        });
    }

    /// Build a JSON snapshot of the rolling window (compatible with Python `reports.jsonl`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_snapshot(
        &self,
        source: &str,
        note: &str,
        current_layout: Option<&str>,
        state: Value,
        strip_trailing_key: Option<u16>,
        strip_max_events: usize,
        now: Option<f64>,
    ) -> Value {
        let now_ts = now.unwrap_or_else(monotonic_seconds);
        let cutoff = now_ts - self.window_s;

        let mut recent_events: Vec<&RecordedEvent> = self
            .events
            .iter()
            .filter(|e| e.timestamp >= cutoff)
            .collect();

        if let Some(strip_code) = strip_trailing_key {
            let mut stripped = 0usize;
            while stripped < strip_max_events {
                if let Some(last) = recent_events.last() {
                    if last.code == strip_code {
                        recent_events.pop();
                        stripped += 1;
                        continue;
                    }
                }
                break;
            }
        }

        let recent_decisions: Vec<&RecordedDecision> = self
            .decisions
            .iter()
            .filter(|d| d.timestamp >= cutoff)
            .collect();

        let t0 = match (recent_events.first(), recent_decisions.first()) {
            (Some(e), Some(d)) => e.timestamp.min(d.timestamp),
            (Some(e), None) => e.timestamp,
            (None, Some(d)) => d.timestamp,
            (None, None) => now_ts,
        };

        let initial_layout = recent_events
            .iter()
            .find_map(|e| e.layout.as_deref())
            .or(current_layout);

        let events_out: Vec<Value> = recent_events
            .iter()
            .map(|ev| {
                let mut item = Map::new();
                item.insert(
                    "dt_ms".into(),
                    json!(((ev.timestamp - t0) * 1000.0).round() as i64),
                );
                item.insert("code".into(), json!(ev.code));
                item.insert("name".into(), json!(keycode_name(ev.code)));
                item.insert("val".into(), json!(ev.value));
                item.insert("layout".into(), json!(ev.layout));
                item.insert("shift".into(), json!(ev.shift));
                let mods_names: Vec<String> = ev.mods.iter().map(|&m| keycode_name(m)).collect();
                item.insert("mods".into(), json!(mods_names));
                if ev.is_pointer {
                    item.insert("is_pointer".into(), json!(true));
                }
                if !ev.device.is_empty() {
                    item.insert("device".into(), json!(ev.device));
                }
                Value::Object(item)
            })
            .collect();

        let decisions_out: Vec<Value> = recent_decisions
            .iter()
            .map(|dec| {
                let mut d_item = Map::new();
                d_item.insert(
                    "dt_ms".into(),
                    json!(((dec.timestamp - t0) * 1000.0).round() as i64),
                );
                d_item.insert("time".into(), json!(dec.wall_time));
                d_item.insert("kind".into(), json!(dec.kind));
                d_item.insert("from_layout".into(), json!(dec.from_layout));
                d_item.insert("to_layout".into(), json!(dec.to_layout));
                d_item.insert("from_text".into(), json!(dec.from_text));
                d_item.insert("to_text".into(), json!(dec.to_text));
                d_item.insert("reason".into(), json!(dec.reason));
                d_item.insert("context_words".into(), json!(dec.context_words));
                if let Some(trig) = dec.trigger {
                    d_item.insert(
                        "trigger".into(),
                        json!({
                            "code": trig.code,
                            "name": keycode_name(trig.code),
                            "shift": trig.shift,
                        }),
                    );
                }
                if let Some(ref wk) = dec.word_keys {
                    let arr: Vec<Value> = wk.iter().map(|ks| json!([ks.code, ks.shift])).collect();
                    d_item.insert("word_keys".into(), Value::Array(arr));
                }
                if let Some(ref timing) = dec.timing {
                    d_item.insert("timing".into(), timing.clone());
                }
                if let Some(ref extra) = dec.extra {
                    if !extra.is_empty() {
                        d_item.insert("extra".into(), Value::Object(extra.clone()));
                    }
                }
                Value::Object(d_item)
            })
            .collect();

        let capture_dt_ms = ((now_ts - t0) * 1000.0).round() as i64;
        let idle_since_last_event_ms = recent_events
            .last()
            .map(|e| ((now_ts - e.timestamp) * 1000.0).round() as i64);

        let summary = build_summary(&decisions_out, &state, current_layout);

        json!({
            "captured_at": format_local_iso(),
            "source": source,
            "note": note.trim(),
            "summary": summary,
            "initial_layout": initial_layout,
            "current_layout": current_layout,
            "window_s": self.window_s,
            "capture_dt_ms": capture_dt_ms,
            "idle_since_last_event_ms": idle_since_last_event_ms,
            "state": state,
            "decisions": decisions_out,
            "events": events_out,
        })
    }
}

// ---------------------------------------------------------------------------
// Sentence extraction & summaries
// ---------------------------------------------------------------------------

fn bound_sentence_words(words: &[String], max_words: usize, max_chars: usize) -> String {
    if words.is_empty() || max_words == 0 || max_chars == 0 {
        return String::new();
    }
    let start = words.len().saturating_sub(max_words);
    let mut tail: Vec<&str> = words[start..].iter().map(String::as_str).collect();
    let mut joined = tail.join(" ").trim().to_string();
    while joined.chars().count() > max_chars && tail.len() > 1 {
        tail.remove(0);
        joined = tail.join(" ").trim().to_string();
    }
    if joined.chars().count() > max_chars {
        joined = take_last_chars(&joined, max_chars).trim().to_string();
    }
    joined
}

fn recent_phrase_preview(
    decisions: &[Value],
    state: &Value,
    current_layout: Option<&str>,
    max_words: usize,
    max_chars: usize,
) -> String {
    let mut words: Vec<String> = Vec::new();
    let mut prev_kind = String::new();

    for dec in decisions {
        let kind = dec.get("kind").and_then(Value::as_str).unwrap_or("");
        if matches!(
            kind,
            "shortcut_switch" | "double_space_fix" | "hebrew_comma" | "typo_undo"
        ) {
            continue;
        }
        let ft = dec
            .get("from_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let tt = dec
            .get("to_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let tok = if !tt.is_empty() { tt } else { ft };
        if tok.is_empty() {
            continue;
        }
        if kind == "keep"
            && matches!(
                prev_kind.as_str(),
                "mid_word_switch" | "idle_typo_fix" | "idle_switch"
            )
            && !words.is_empty()
        {
            if let Some(last) = words.last_mut() {
                if tok == last.as_str() || tok.starts_with(last.as_str()) {
                    *last = tok.to_string();
                    prev_kind = kind.to_string();
                    continue;
                }
            }
        }
        let replaced_prev = dec
            .get("extra")
            .and_then(|e| e.get("replaced_prev_word"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if replaced_prev && !words.is_empty() {
            words.pop();
        } else if matches!(kind, "switch" | "mid_word_switch" | "seq_switch")
            && ft.contains(' ')
            && !words.is_empty()
        {
            let ft_parts: Vec<&str> = ft.split_whitespace().collect();
            let n_back = ft_parts.len().saturating_sub(1);
            if n_back > 0 && words.len() >= n_back {
                let tail_matches = words[words.len() - n_back..]
                    .iter()
                    .zip(ft_parts[..n_back].iter())
                    .all(|(a, b)| a == b);
                if tail_matches {
                    words.truncate(words.len() - n_back);
                }
            }
        }
        words.extend(tok.split_whitespace().map(str::to_string));
        prev_kind = kind.to_string();
    }

    let buf_txt = extract_active_buffer_text(state, current_layout);
    if !buf_txt.is_empty() {
        if matches!(
            prev_kind.as_str(),
            "mid_word_switch" | "idle_typo_fix" | "idle_switch"
        ) && words.last().map_or(false, |l| buf_txt.starts_with(l.as_str()))
        {
            if let Some(last) = words.last_mut() {
                *last = buf_txt;
            }
        } else {
            words.push(buf_txt);
        }
    }

    if words.is_empty() {
        return String::new();
    }
    let mut clipped = words.len() > max_words;
    let start = words.len().saturating_sub(max_words);
    let mut tail: Vec<&str> = words[start..].iter().map(String::as_str).collect();
    let mut joined = tail.join(" ");
    while joined.chars().count() > max_chars && tail.len() > 1 {
        tail.remove(0);
        clipped = true;
        joined = tail.join(" ");
    }
    if joined.chars().count() > max_chars {
        joined = take_last_chars(&joined, max_chars.saturating_sub(1)).to_string();
        clipped = true;
    }
    if clipped {
        format!("…{joined}")
    } else {
        joined
    }
}

fn extract_active_buffer_text(state: &Value, current_layout: Option<&str>) -> String {
    let Some(buf_map) = state.get("word_buf_rendered").and_then(Value::as_object) else {
        return String::new();
    };
    if let Some(cur) = current_layout {
        if let Some(s) = buf_map.get(cur).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    for v in buf_map.values() {
        if let Some(s) = v.as_str() {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    String::new()
}

fn fallback_sentence_from_events(
    events: &[Value],
    fallback_layout: Option<&str>,
    max_words: usize,
    max_chars: usize,
) -> String {
    let mut chars: Vec<char> = Vec::new();
    for ev in events {
        if ev.get("val").and_then(Value::as_i64) != Some(1) {
            continue;
        }
        if ev.get("is_pointer").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        if ev
            .get("mods")
            .and_then(Value::as_array)
            .map_or(false, |a| !a.is_empty())
        {
            continue;
        }
        let Some(code_u64) = ev.get("code").and_then(Value::as_u64) else {
            continue;
        };
        let code = code_u64 as u16;
        if code == KEY_BACKSPACE {
            chars.pop();
            continue;
        }
        if code == KEY_ENTER || code == KEY_KPENTER {
            chars.push('\n');
            continue;
        }
        if code == KEY_SPACE {
            chars.push(' ');
            continue;
        }
        if is_printable_key(code) {
            let lay_str = ev
                .get("layout")
                .and_then(Value::as_str)
                .or(fallback_layout)
                .unwrap_or("us");
            let layout = Layout::from_code(lay_str).unwrap_or(Layout::Us);
            let shift = ev.get("shift").and_then(Value::as_bool).unwrap_or(false);
            let rendered = render_keystrokes(&[KeyStroke::new(code, shift)], layout);
            chars.extend(rendered.chars());
        }
    }
    let raw: String = chars.into_iter().collect();
    let latest_line = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .last()
        .unwrap_or("");
    if latest_line.is_empty() {
        return String::new();
    }
    let mut sentences: Vec<Vec<String>> = vec![Vec::new()];
    for tok in latest_line.split_whitespace() {
        sentences.last_mut().unwrap().push(tok.to_string());
        if tok.chars().last().map_or(false, is_sentence_end_punct) && !is_common_abbrev(tok) {
            sentences.push(Vec::new());
        }
    }
    let chosen = sentences.iter().rev().find(|s| !s.is_empty());
    match chosen {
        Some(words) => bound_sentence_words(words, max_words, max_chars),
        None => String::new(),
    }
}

/// Extract a clean, bounded sentence around the recent uncorrected word or layout mistake.
pub fn extract_contextual_sentence(
    snapshot: &Value,
    max_words: usize,
    max_chars: usize,
) -> String {
    let decisions = snapshot
        .get("decisions")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let state = snapshot.get("state").unwrap_or(&Value::Null);
    let current_layout = snapshot
        .get("current_layout")
        .and_then(Value::as_str)
        .or_else(|| snapshot.get("initial_layout").and_then(Value::as_str));

    let mut sentences: Vec<Vec<String>> = vec![Vec::new()];
    let mut prev_kind = String::new();

    for dec in decisions {
        let kind = dec.get("kind").and_then(Value::as_str).unwrap_or("");
        if matches!(kind, "shortcut_switch" | "double_space_fix") {
            continue;
        }
        let ft = dec
            .get("from_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let tt = dec
            .get("to_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();

        if kind == "hebrew_comma" {
            let cur = sentences.last_mut().unwrap();
            if let Some(last) = cur.last_mut() {
                if last.ends_with('\'') {
                    last.pop();
                    last.push(',');
                } else if !last.ends_with(',') {
                    last.push(',');
                }
            }
            prev_kind = kind.to_string();
            continue;
        }

        if kind == "typo_undo" {
            let cur = sentences.last_mut().unwrap();
            if !tt.is_empty() {
                if let Some(last) = cur.last_mut() {
                    let trimmed = last.trim_end_matches(['.', ',', '!', '?', ';', ':']);
                    if last == ft || trimmed == ft {
                        let suffix = if let Some(rest) = last.strip_prefix(ft) {
                            rest.to_string()
                        } else {
                            String::new()
                        };
                        *last = format!("{tt}{suffix}");
                    }
                }
            }
            prev_kind = kind.to_string();
            continue;
        }

        let tok = if !tt.is_empty() { tt } else { ft };
        if tok.is_empty() {
            continue;
        }

        {
            let cur = sentences.last_mut().unwrap();
            let replaced_prev = dec
                .get("extra")
                .and_then(|e| e.get("replaced_prev_word"))
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if kind == "keep"
                && matches!(
                    prev_kind.as_str(),
                    "mid_word_switch" | "idle_typo_fix" | "idle_switch"
                )
                && cur
                    .last()
                    .map_or(false, |l| tok == l.as_str() || tok.starts_with(l.as_str()))
            {
                if let Some(last) = cur.last_mut() {
                    *last = tok.to_string();
                }
            } else {
                if replaced_prev && !cur.is_empty() {
                    cur.pop();
                } else if matches!(kind, "switch" | "mid_word_switch" | "seq_switch")
                    && ft.contains(' ')
                    && !cur.is_empty()
                {
                    let ft_parts: Vec<&str> = ft.split_whitespace().collect();
                    let n_back = ft_parts.len().saturating_sub(1);
                    if n_back > 0 && cur.len() >= n_back {
                        let tail_matches = cur[cur.len() - n_back..]
                            .iter()
                            .zip(ft_parts[..n_back].iter())
                            .all(|(a, b)| a == b);
                        if tail_matches {
                            cur.truncate(cur.len() - n_back);
                        }
                    }
                }
                cur.extend(tok.split_whitespace().map(str::to_string));
            }
        }

        let mut started_new = false;
        if let Some(trig) = dec.get("trigger").and_then(Value::as_object) {
            if let Some(t_code_u64) = trig.get("code").and_then(Value::as_u64) {
                let t_code = t_code_u64 as u16;
                let t_shift = trig.get("shift").and_then(Value::as_bool).unwrap_or(false);
                if t_code == KEY_ENTER || t_code == KEY_KPENTER {
                    if !sentences.last().unwrap().is_empty() {
                        sentences.push(Vec::new());
                        started_new = true;
                    }
                } else if is_printable_key(t_code) {
                    let t_lay_str = dec
                        .get("to_layout")
                        .and_then(Value::as_str)
                        .or_else(|| dec.get("from_layout").and_then(Value::as_str))
                        .or(current_layout)
                        .unwrap_or("us");
                    let t_lay = Layout::from_code(t_lay_str).unwrap_or(Layout::Us);
                    let rendered = render_keystrokes(&[KeyStroke::new(t_code, t_shift)], t_lay);
                    if let Some(trig_ch) = rendered.chars().next() {
                        if rendered.chars().count() == 1 {
                            if is_sentence_end_punct(trig_ch) {
                                let cur = sentences.last_mut().unwrap();
                                if let Some(last) = cur.last_mut() {
                                    if !last.ends_with(trig_ch) {
                                        last.push(trig_ch);
                                    }
                                    if !is_common_abbrev(last) {
                                        sentences.push(Vec::new());
                                        started_new = true;
                                    }
                                }
                            } else if is_attached_punct(trig_ch) {
                                let cur = sentences.last_mut().unwrap();
                                if let Some(last) = cur.last_mut() {
                                    if !last.ends_with(trig_ch) {
                                        last.push(trig_ch);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !started_new {
            let ends_sentence = sentences
                .last()
                .and_then(|s| s.last())
                .map_or(false, |w| {
                    w.chars().last().map_or(false, is_sentence_end_punct) && !is_common_abbrev(w)
                });
            if ends_sentence {
                sentences.push(Vec::new());
            }
        }

        prev_kind = kind.to_string();
    }

    // Fallback to state["word_chain"] if richer than decisions
    let decision_words: usize = sentences.iter().map(Vec::len).sum();
    if let Some(chain) = state.get("word_chain").and_then(Value::as_array) {
        if !chain.is_empty() && decision_words < chain.len() {
            sentences = vec![Vec::new()];
            for entry in chain {
                let wtxt = entry
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if wtxt.is_empty() {
                    continue;
                }
                sentences
                    .last_mut()
                    .unwrap()
                    .extend(wtxt.split_whitespace().map(str::to_string));
                let ends = sentences
                    .last()
                    .and_then(|s| s.last())
                    .map_or(false, |w| {
                        w.chars().last().map_or(false, is_sentence_end_punct)
                            && !is_common_abbrev(w)
                    });
                if ends {
                    sentences.push(Vec::new());
                }
            }
        }
    }

    let buf_txt = extract_active_buffer_text(state, current_layout);
    if !buf_txt.is_empty() {
        let cur = sentences.last_mut().unwrap();
        if matches!(
            prev_kind.as_str(),
            "mid_word_switch" | "idle_typo_fix" | "idle_switch"
        ) && cur
            .last()
            .map_or(false, |l| buf_txt.starts_with(l.as_str()))
        {
            if let Some(last) = cur.last_mut() {
                *last = buf_txt;
            }
        } else {
            cur.extend(buf_txt.split_whitespace().map(str::to_string));
        }
    }

    if let Some(chosen) = sentences.iter().rev().find(|s| !s.is_empty()) {
        return bound_sentence_words(chosen, max_words, max_chars);
    }

    if let Some(events) = snapshot.get("events").and_then(Value::as_array) {
        if !events.is_empty() {
            return fallback_sentence_from_events(events, current_layout, max_words, max_chars);
        }
    }

    String::new()
}

/// Build a compact, bounded summary of the most recent retype decisions for upload.
pub fn summarize_recent_decisions(
    decisions: &[Value],
    max_items: usize,
    max_chars: usize,
) -> String {
    if decisions.is_empty() || max_items == 0 || max_chars == 0 {
        return String::new();
    }
    let start = decisions.len().saturating_sub(max_items);
    let mut parts: Vec<String> = Vec::new();
    for dec in &decisions[start..] {
        let kind = dec.get("kind").and_then(Value::as_str).unwrap_or("unknown");
        let fl = dec.get("from_layout").and_then(Value::as_str).unwrap_or("?");
        let tl = dec.get("to_layout").and_then(Value::as_str).unwrap_or(fl);
        let ft = dec
            .get("from_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let tt = dec
            .get("to_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let reason = dec
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let arrow = if fl != tl {
            format!("{fl}->{tl}")
        } else {
            fl.to_string()
        };
        let mut item = if ft != tt || fl != tl {
            let mut s = format!("{kind}[{arrow}]:{ft}->{tt}");
            if !reason.is_empty() {
                s.push_str(&format!("({reason})"));
            }
            s
        } else {
            let txt = if !ft.is_empty() { ft } else { tt };
            let mut s = format!("{kind}[{fl}]:{txt}");
            if !reason.is_empty() && kind != "keep" {
                s.push_str(&format!("({reason})"));
            }
            s
        };
        if item.is_empty() {
            item = kind.to_string();
        }
        parts.push(item);
    }

    let mut joined = parts.join("; ");
    while joined.chars().count() > max_chars && parts.len() > 1 {
        parts.remove(0);
        joined = parts.join("; ");
    }
    if joined.chars().count() > max_chars {
        joined = take_last_chars(&joined, max_chars).to_string();
    }
    joined
}

fn build_summary(decisions: &[Value], state: &Value, current_layout: Option<&str>) -> String {
    let phrase = recent_phrase_preview(decisions, state, current_layout, 8, 64);
    if let Some(last) = decisions.last() {
        let kind = last.get("kind").and_then(Value::as_str).unwrap_or("");
        let fl = last.get("from_layout").and_then(Value::as_str).unwrap_or("?");
        let tl = last.get("to_layout").and_then(Value::as_str).unwrap_or(fl);
        let ft = last.get("from_text").and_then(Value::as_str).unwrap_or("");
        let tt = last.get("to_text").and_then(Value::as_str).unwrap_or("");
        let reason = last.get("reason").and_then(Value::as_str).unwrap_or("");
        if matches!(
            kind,
            "switch"
                | "mid_word_switch"
                | "idle_switch"
                | "typo_fix"
                | "idle_typo_fix"
                | "hebrew_comma"
                | "double_space_fix"
                | "shortcut_switch"
        ) {
            let arrow = if fl != tl {
                format!("{fl}->{tl}")
            } else {
                fl.to_string()
            };
            if !phrase.is_empty() && phrase != tt {
                return format!("[{arrow}] \"{phrase}\" ('{ft}' -> '{tt}')");
            }
            return format!("[{arrow}] '{ft}' -> '{tt}' ({kind}: {reason})");
        }
        if kind == "keep" {
            if !phrase.is_empty() && phrase != ft {
                return format!("[{fl}] \"{phrase}\"");
            }
            return format!("[{fl}] kept '{ft}'");
        }
        if !phrase.is_empty() {
            return format!("[{fl}] \"{phrase}\" ({kind}: {reason})");
        }
        return format!("[{fl}] {kind}: '{ft}' ({reason})");
    }

    if let Some(buf_map) = state.get("word_buf_rendered").and_then(Value::as_object) {
        if let Some(cur) = current_layout {
            if let Some(s) = buf_map.get(cur).and_then(Value::as_str) {
                if !s.is_empty() {
                    return format!("[{cur}] buffer '{s}'");
                }
            }
        }
        if let Some((lay, val)) = buf_map.iter().next() {
            if let Some(s) = val.as_str() {
                return format!("[{lay}] buffer '{s}'");
            }
        }
    }

    format!("[{}] no recent words", current_layout.unwrap_or("?"))
}

// ---------------------------------------------------------------------------
// Local JSONL storage (~/.config/retype/reports.jsonl)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn set_mode_0600(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn set_mode_0600(_path: &Path) {}

pub fn load_reports(path: Option<&Path>) -> Vec<Value> {
    let target = path.map(PathBuf::from).unwrap_or_else(reports_path);
    let Ok(content) = fs::read_to_string(&target) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if val.is_object() {
                items.push(val);
            }
        }
    }
    items
}

fn write_reports_atomic(reports: &[Value], path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("jsonl.tmp");
    let mut content = String::new();
    for r in reports {
        let line = serde_json::to_string(r)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        content.push_str(&line);
        content.push('\n');
    }
    fs::write(&tmp, content)?;
    set_mode_0600(&tmp);
    fs::rename(&tmp, path)
}

pub fn append_report(snapshot: &Value, path: Option<&Path>) -> io::Result<Value> {
    let target = path.map(PathBuf::from).unwrap_or_else(reports_path);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let existing = load_reports(Some(&target));
    let next_id = existing
        .iter()
        .filter_map(|r| r.get("id").and_then(Value::as_u64))
        .max()
        .unwrap_or(0)
        + 1;

    let mut obj = Map::new();
    obj.insert("id".into(), json!(next_id));
    if let Some(src) = snapshot.as_object() {
        for (k, v) in src {
            if k != "id" {
                obj.insert(k.clone(), v.clone());
            }
        }
    }
    let record = Value::Object(obj);
    let line = serde_json::to_string(&record)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&target)?;
    writeln!(file, "{line}")?;
    set_mode_0600(&target);
    Ok(record)
}

pub fn annotate_report(
    note: &str,
    report_id: Option<u64>,
    path: Option<&Path>,
) -> io::Result<Option<Value>> {
    let target = path.map(PathBuf::from).unwrap_or_else(reports_path);
    let mut reports = load_reports(Some(&target));
    if reports.is_empty() {
        return Ok(None);
    }
    let chosen_idx = match report_id {
        None => Some(reports.len() - 1),
        Some(rid) => reports
            .iter()
            .position(|r| r.get("id").and_then(Value::as_u64) == Some(rid)),
    };
    let Some(idx) = chosen_idx else {
        return Ok(None);
    };
    if let Some(obj) = reports[idx].as_object_mut() {
        obj.insert("note".into(), json!(note.trim()));
    }
    let updated = reports[idx].clone();
    write_reports_atomic(&reports, &target)?;
    Ok(Some(updated))
}

pub fn clear_reports(path: Option<&Path>, up_to_id: Option<u64>) -> io::Result<usize> {
    let target = path.map(PathBuf::from).unwrap_or_else(reports_path);
    let existing = load_reports(Some(&target));
    match up_to_id {
        None => {
            let count = existing.len();
            match fs::remove_file(&target) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
            Ok(count)
        }
        Some(max_id) => {
            let remaining: Vec<Value> = existing
                .iter()
                .filter(|r| r.get("id").and_then(Value::as_u64).unwrap_or(0) > max_id)
                .cloned()
                .collect();
            let removed = existing.len() - remaining.len();
            if remaining.is_empty() {
                match fs::remove_file(&target) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            } else if removed > 0 {
                write_reports_atomic(&remaining, &target)?;
            }
            Ok(removed)
        }
    }
}

pub fn format_report_summary_line(report: &Value) -> String {
    let rid = report
        .get("id")
        .map(|v| v.to_string())
        .unwrap_or_else(|| "?".into());
    let captured = report
        .get("captured_at")
        .and_then(Value::as_str)
        .unwrap_or("");
    let ts = take_last_chars(captured, 8);
    let summary = report.get("summary").and_then(Value::as_str).unwrap_or("");
    let note = report
        .get("note")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let n_ev = report
        .get("events")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let n_dec = report
        .get("decisions")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let mut line = format!("  #{rid:<3} {ts}  {summary}  ({n_dec} dec, {n_ev} ev)");
    if !note.is_empty() {
        line.push_str(&format!("  note: '{note}'"));
    }
    line
}

pub fn format_report_detail(report: &Value) -> String {
    let mut lines = Vec::new();
    let rid = report
        .get("id")
        .map(|v| v.to_string())
        .unwrap_or_else(|| "?".into());
    let captured = report
        .get("captured_at")
        .and_then(Value::as_str)
        .unwrap_or("");
    lines.push(format!("Report #{rid}  ({captured})"));
    lines.push(format!(
        "  Source:   {}",
        report.get("source").and_then(Value::as_str).unwrap_or("")
    ));
    lines.push(format!(
        "  Summary:  {}",
        report.get("summary").and_then(Value::as_str).unwrap_or("")
    ));
    if let Some(note) = report.get("note").and_then(Value::as_str) {
        if !note.is_empty() {
            lines.push(format!("  Note:     {note}"));
        }
    }
    lines.push(format!(
        "  Layout:   initial={} -> current={}",
        report
            .get("initial_layout")
            .and_then(Value::as_str)
            .unwrap_or("None"),
        report
            .get("current_layout")
            .and_then(Value::as_str)
            .unwrap_or("None")
    ));
    if let Some(decisions) = report.get("decisions").and_then(Value::as_array) {
        if !decisions.is_empty() {
            lines.push("  Decisions:".to_string());
            for d in decisions {
                let fl = d.get("from_layout").and_then(Value::as_str).unwrap_or("?");
                let tl = d.get("to_layout").and_then(Value::as_str).unwrap_or(fl);
                let arrow = if fl != tl {
                    format!("{fl}->{tl}")
                } else {
                    fl.to_string()
                };
                lines.push(format!(
                    "    +{:>5}ms  [{arrow}] {}: '{}' -> '{}' ({}, ctx={})",
                    d.get("dt_ms").and_then(Value::as_i64).unwrap_or(0),
                    d.get("kind").and_then(Value::as_str).unwrap_or(""),
                    d.get("from_text").and_then(Value::as_str).unwrap_or(""),
                    d.get("to_text").and_then(Value::as_str).unwrap_or(""),
                    d.get("reason").and_then(Value::as_str).unwrap_or(""),
                    d.get("context_words").and_then(Value::as_u64).unwrap_or(0),
                ));
            }
        }
    }
    if let Some(events) = report.get("events").and_then(Value::as_array) {
        if !events.is_empty() {
            let down_keys: Vec<String> = events
                .iter()
                .filter(|e| e.get("val").and_then(Value::as_i64) == Some(1))
                .map(|e| {
                    format!(
                        "{}@{}ms[{}]",
                        e.get("name").and_then(Value::as_str).unwrap_or("?"),
                        e.get("dt_ms").and_then(Value::as_i64).unwrap_or(0),
                        e.get("layout").and_then(Value::as_str).unwrap_or("?"),
                    )
                })
                .collect();
            lines.push(format!(
                "  Keydowns ({} of {} raw events):",
                down_keys.len(),
                events.len()
            ));
            lines.push(format!("    {}", down_keys.join(" ")));
        }
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Explicit PII-verified HTTPS report client
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportPayload {
    pub sentence: String,
    pub layout: String,
    pub app_version: String,
    pub os: String,
    pub recent_decisions_summary: String,
    pub pii_verified_local: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportPreparation {
    pub should_upload: bool,
    pub status: String,
    pub endpoint: String,
    pub payload: Option<ReportPayload>,
    pub pii_reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportUploadResult {
    pub uploaded: bool,
    pub status: String,
    pub http_status: Option<u16>,
    pub error: String,
    pub pii_reasons: Vec<String>,
    pub latest_version: String,
    pub download_url: String,
    pub server_message: String,
}

impl ReportUploadResult {
    fn new(uploaded: bool, status: &str) -> Self {
        Self {
            uploaded,
            status: status.to_string(),
            http_status: None,
            error: String::new(),
            pii_reasons: Vec::new(),
            latest_version: String::new(),
            download_url: String::new(),
            server_message: String::new(),
        }
    }
}

pub fn normalized_os_name(platform_str: Option<&str>) -> String {
    let plat = match platform_str {
        Some(p) => p,
        None => {
            if cfg!(target_os = "macos") {
                "darwin"
            } else if cfg!(target_os = "windows") {
                "win32"
            } else {
                "linux"
            }
        }
    };
    if plat.starts_with("linux") {
        "linux".to_string()
    } else if plat == "darwin" {
        "macos".to_string()
    } else if plat == "win32" {
        "windows".to_string()
    } else {
        plat.to_string()
    }
}

pub fn resolve_report_endpoint(config_endpoint: &str) -> String {
    if let Ok(env_url) = env::var(REPORT_ENV_VAR) {
        let t = env_url.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    let cfg = config_endpoint.trim();
    if !cfg.is_empty() {
        return cfg.to_string();
    }
    DEFAULT_REPORT_ENDPOINT.to_string()
}

fn is_valid_http_endpoint(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return false;
    }
    let Some(sep) = trimmed.find("://") else {
        return false;
    };
    let scheme = trimmed[..sep].to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let after = &trimmed[sep + 3..];
    let auth_end = after.find(['/', '?', '#']).unwrap_or(after.len());
    !after[..auth_end].is_empty()
}

fn normalize_layout(raw: Option<&str>) -> String {
    let val = raw.unwrap_or("").trim().to_ascii_lowercase();
    if (1..=16).contains(&val.len())
        && val
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'>' | b'-'))
    {
        val
    } else {
        "unknown".to_string()
    }
}

fn check_report_fields_pii(sentence: &str, decisions_summary: &str) -> (bool, Vec<String>) {
    let mut reasons = Vec::new();
    let mut seen: FxHashSet<String> = FxHashSet::default();
    for res in [
        check_pii(sentence, true),
        check_decision_summary_pii(decisions_summary),
    ] {
        for r in res.reasons {
            if seen.insert(r.clone()) {
                reasons.push(r);
            }
        }
    }
    (reasons.is_empty(), reasons)
}

/// Construct the minimal JSON upload payload from a local `FlightRecorder` snapshot.
pub fn build_report_payload(
    snapshot: &Value,
    app_version: Option<&str>,
    os_name: Option<&str>,
) -> ReportPayload {
    let raw_sentence = extract_contextual_sentence(
        snapshot,
        DEFAULT_SENTENCE_MAX_WORDS,
        DEFAULT_SENTENCE_MAX_CHARS,
    );
    let sentence = take_first_chars(&raw_sentence, MAX_WIRE_SENTENCE_CHARS)
        .trim()
        .to_string();

    let decisions = snapshot
        .get("decisions")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let raw_summary = summarize_recent_decisions(
        decisions,
        DEFAULT_DECISION_SUMMARY_ITEMS,
        DEFAULT_DECISION_SUMMARY_CHARS,
    );
    let recent_decisions_summary = take_first_chars(&raw_summary, MAX_WIRE_SUMMARY_CHARS)
        .trim()
        .to_string();

    let layout = normalize_layout(
        snapshot
            .get("current_layout")
            .and_then(Value::as_str)
            .or_else(|| snapshot.get("initial_layout").and_then(Value::as_str)),
    );

    ReportPayload {
        sentence,
        layout,
        app_version: app_version.unwrap_or(VERSION).trim().to_string(),
        os: os_name
            .map(str::to_string)
            .unwrap_or_else(|| normalized_os_name(None)),
        recent_decisions_summary,
        pii_verified_local: true,
    }
}

/// Validate toggle, extract bounded sentence, and run strict local PII verification.
pub fn prepare_report_upload(
    snapshot: &Value,
    reporting_enabled: bool,
    config_endpoint: &str,
    app_version: Option<&str>,
    os_name: Option<&str>,
) -> ReportPreparation {
    if !reporting_enabled {
        return ReportPreparation {
            should_upload: false,
            status: "disabled".into(),
            endpoint: String::new(),
            payload: None,
            pii_reasons: Vec::new(),
        };
    }

    let payload = build_report_payload(snapshot, app_version, os_name);
    if payload.sentence.trim().is_empty() {
        return ReportPreparation {
            should_upload: false,
            status: "empty".into(),
            endpoint: String::new(),
            payload: None,
            pii_reasons: Vec::new(),
        };
    }

    let (safe, reasons) =
        check_report_fields_pii(&payload.sentence, &payload.recent_decisions_summary);
    if !safe {
        return ReportPreparation {
            should_upload: false,
            status: "blocked_pii".into(),
            endpoint: String::new(),
            payload: None,
            pii_reasons: reasons,
        };
    }

    let endpoint = resolve_report_endpoint(config_endpoint);
    if !is_valid_http_endpoint(&endpoint) {
        return ReportPreparation {
            should_upload: false,
            status: "invalid_endpoint".into(),
            endpoint,
            payload: None,
            pii_reasons: Vec::new(),
        };
    }

    ReportPreparation {
        should_upload: true,
        status: "ready".into(),
        endpoint,
        payload: Some(payload),
        pii_reasons: Vec::new(),
    }
}

fn parse_outdated_response(raw_bytes: &[u8], status_code: Option<u16>) -> Option<ReportUploadResult> {
    if raw_bytes.is_empty() {
        if status_code == Some(426) {
            let mut res = ReportUploadResult::new(false, "outdated_version");
            res.http_status = Some(426);
            res.download_url = DEFAULT_DOWNLOAD_URL.to_string();
            return Some(res);
        }
        return None;
    }
    let parsed: Option<Value> = serde_json::from_slice(raw_bytes).ok();
    if let Some(obj) = parsed.as_ref().and_then(Value::as_object) {
        let is_outdated = obj.get("status").and_then(Value::as_str) == Some("outdated_version")
            || obj.get("error").and_then(Value::as_str) == Some("outdated_version")
            || status_code == Some(426);
        if is_outdated {
            let mut res = ReportUploadResult::new(false, "outdated_version");
            res.http_status = status_code;
            res.latest_version = obj
                .get("latest_version")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let dl = obj
                .get("download_url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            res.download_url = if dl.is_empty() {
                DEFAULT_DOWNLOAD_URL.to_string()
            } else {
                dl.to_string()
            };
            res.server_message = obj
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            return Some(res);
        }
    }
    None
}

/// Synchronously POST a locally PII-verified report payload via `ureq`.
///
/// Always re-runs local PII verification as defense-in-depth before any network call.
pub fn submit_report(
    payload: &ReportPayload,
    endpoint: &str,
    timeout_s: f64,
) -> ReportUploadResult {
    let sentence = payload.sentence.trim();
    if sentence.is_empty() {
        return ReportUploadResult::new(false, "empty");
    }

    let (safe, reasons) = check_report_fields_pii(sentence, &payload.recent_decisions_summary);
    if !safe {
        let mut res = ReportUploadResult::new(false, "blocked_pii");
        res.pii_reasons = reasons;
        return res;
    }

    let target = resolve_report_endpoint(endpoint);
    if !is_valid_http_endpoint(&target) {
        let mut res = ReportUploadResult::new(false, "invalid_endpoint");
        res.error = format!("Invalid report endpoint: '{target}'");
        return res;
    }

    let app_ver = if payload.app_version.trim().is_empty() {
        VERSION.to_string()
    } else {
        payload.app_version.trim().to_string()
    };
    let os_val = if payload.os.trim().is_empty() {
        normalized_os_name(None)
    } else {
        payload.os.trim().to_ascii_lowercase()
    };
    let wire_payload = ReportPayload {
        sentence: take_first_chars(sentence, MAX_WIRE_SENTENCE_CHARS)
            .trim()
            .to_string(),
        layout: normalize_layout(Some(&payload.layout)),
        app_version: app_ver.clone(),
        os: os_val,
        recent_decisions_summary: take_first_chars(
            &payload.recent_decisions_summary,
            MAX_WIRE_SUMMARY_CHARS,
        )
        .trim()
        .to_string(),
        pii_verified_local: true,
    };

    let body = match serde_json::to_vec(&wire_payload) {
        Ok(b) => b,
        Err(e) => {
            let mut res = ReportUploadResult::new(false, "network_error");
            res.error = e.to_string();
            return res;
        }
    };

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs_f64(timeout_s.max(0.1)))
        .build();

    let resp = agent
        .post(&target)
        .set("Content-Type", "application/json; charset=utf-8")
        .set("User-Agent", &format!("retype/{app_ver}"))
        .send_bytes(&body);

    match resp {
        Ok(r) => {
            let code = r.status();
            let mut raw = Vec::new();
            let _ = r.into_reader().take(4096).read_to_end(&mut raw);
            if let Some(outdated) = parse_outdated_response(&raw, Some(code)) {
                return outdated;
            }
            if (200..300).contains(&code) {
                let mut res = ReportUploadResult::new(true, "uploaded");
                res.http_status = Some(code);
                return res;
            }
            let mut res = ReportUploadResult::new(false, "http_error");
            res.http_status = Some(code);
            res.error = format!("Unexpected HTTP status {code}");
            res
        }
        Err(ureq::Error::Status(code, r)) => {
            let mut err_body = Vec::new();
            let _ = r.into_reader().take(4096).read_to_end(&mut err_body);
            if let Some(outdated) = parse_outdated_response(&err_body, Some(code)) {
                return outdated;
            }
            let mut res = ReportUploadResult::new(false, "http_error");
            res.http_status = Some(code);
            res.error = format!("HTTP {code}");
            res
        }
        Err(ureq::Error::Transport(t)) => {
            let mut res = ReportUploadResult::new(false, "network_error");
            res.error = t.to_string();
            res
        }
    }
}

/// Upload a report in a non-blocking background thread so typing never stalls.
///
/// Performs local PII verification synchronously first; if blocked, empty, or invalid,
/// invokes `on_done` (if supplied) and returns `None` without spawning a thread.
pub fn submit_report_async(
    payload: ReportPayload,
    endpoint: String,
    timeout_s: f64,
    on_done: Option<Box<dyn FnOnce(ReportUploadResult) + Send + 'static>>,
) -> Option<JoinHandle<()>> {
    let sentence = payload.sentence.trim();
    if sentence.is_empty() {
        if let Some(cb) = on_done {
            cb(ReportUploadResult::new(false, "empty"));
        }
        return None;
    }

    let (safe, reasons) = check_report_fields_pii(sentence, &payload.recent_decisions_summary);
    if !safe {
        let mut res = ReportUploadResult::new(false, "blocked_pii");
        res.pii_reasons = reasons;
        if let Some(cb) = on_done {
            cb(res);
        }
        return None;
    }

    let target = resolve_report_endpoint(&endpoint);
    if !is_valid_http_endpoint(&target) {
        let mut res = ReportUploadResult::new(false, "invalid_endpoint");
        res.error = format!("Invalid report endpoint: '{target}'");
        if let Some(cb) = on_done {
            cb(res);
        }
        return None;
    }

    thread::Builder::new()
        .name("retype-report-upload".into())
        .spawn(move || {
            let result = submit_report(&payload, &target, timeout_s);
            if let Some(cb) = on_done {
                cb(result);
            }
        })
        .ok()
}

/// Build a clear desktop notification when report intake asks the user to update first.
pub fn format_update_notification(
    result: &ReportUploadResult,
    current_version: Option<&str>,
    frozen: Option<bool>,
    platform_str: Option<&str>,
) -> String {
    let latest = result.latest_version.trim();
    let url = if result.download_url.trim().is_empty() {
        DEFAULT_DOWNLOAD_URL
    } else {
        result.download_url.trim()
    };
    let cur = current_version.unwrap_or(VERSION).trim();
    let is_pkg = frozen.unwrap_or(false);
    let plat = platform_str.unwrap_or(if cfg!(target_os = "windows") {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else {
        "linux"
    });
    let ver_label = if latest.is_empty() {
        "a newer version".to_string()
    } else if latest.starts_with('v') || latest.starts_with('V') {
        latest.to_string()
    } else {
        format!("v{latest}")
    };
    if is_pkg || plat != "linux" {
        format!(
            "Retype {ver_label} is available (you have {cur}). Download the latest release at {url} and report again if this still happens."
        )
    } else {
        format!(
            "Retype {ver_label} is available (you have {cur}). Run 'retype update' (or download at {url}) and report again if this still happens."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keycodes::{KEY_H, KEY_I};
    use std::net::TcpListener;

    #[test]
    fn test_flight_recorder_caps_and_window() {
        let mut rec = FlightRecorder::new(5, 3, 60.0);
        for i in 0..10 {
            rec.record_event(KEY_H, 1, Some("us"), false, &[], Some(100.0 + i as f64), false, "");
        }
        assert_eq!(rec.event_count(), 5);

        for i in 0..5 {
            rec.record_decision(
                "keep",
                "us",
                "us",
                &format!("w{i}"),
                &format!("w{i}"),
                "ok",
                0,
                None,
                None,
                None,
                None,
                Some(105.0 + i as f64),
            );
        }
        assert_eq!(rec.decision_count(), 3);

        // Snapshot at t=200 excludes events older than t=140
        let snap_empty = rec.build_snapshot("hotkey", "", Some("us"), json!({}), None, 4, Some(200.0));
        assert_eq!(snap_empty["events"].as_array().unwrap().len(), 0);
        assert_eq!(snap_empty["decisions"].as_array().unwrap().len(), 0);

        // Snapshot at t=110 includes all 5 events and 3 decisions
        let snap = rec.build_snapshot("hotkey", "test note", Some("us"), json!({}), None, 4, Some(110.0));
        assert_eq!(snap["events"].as_array().unwrap().len(), 5);
        assert_eq!(snap["decisions"].as_array().unwrap().len(), 3);
        assert_eq!(snap["note"], "test note");
    }

    #[test]
    fn test_extract_sentence_and_summary() {
        let mut rec = FlightRecorder::default();
        rec.record_decision(
            "keep",
            "us",
            "us",
            "hello",
            "hello",
            "ok",
            0,
            None,
            None,
            None,
            None,
            Some(10.0),
        );
        rec.record_decision(
            "typo_fix",
            "us",
            "us",
            "wrold",
            "world",
            "typo:swap",
            1,
            None,
            None,
            None,
            None,
            Some(11.0),
        );
        let snap = rec.build_snapshot("hotkey", "", Some("us"), json!({}), None, 4, Some(12.0));
        let sentence = extract_contextual_sentence(&snap, 20, 240);
        assert_eq!(sentence, "hello world");

        let decs = snap["decisions"].as_array().unwrap();
        let summary = summarize_recent_decisions(decs, 5, 320);
        assert!(summary.contains("keep[us]:hello"));
        assert!(summary.contains("typo_fix[us]:wrold->world(typo:swap)"));
    }

    #[test]
    fn test_extract_sentence_merges_mid_word_and_idle_switch_kinds() {
        // mid_word_switch followed by extended keep and more kept English words
        let mut rec = FlightRecorder::default();
        rec.record_decision("mid_word_switch", "il", "us", "כןךק", "file", "prefix", 0, None, None, None, None, Some(10.0));
        rec.record_decision("keep", "us", "us", "files", "files", "ok", 0, None, None, None, None, Some(11.0));
        rec.record_decision("keep", "us", "us", "are", "are", "ok", 1, None, None, None, None, Some(12.0));
        rec.record_decision("keep", "us", "us", "ready", "ready", "ok", 2, None, None, None, None, Some(13.0));
        let snap = rec.build_snapshot("hotkey", "", Some("us"), json!({}), None, 4, Some(14.0));
        assert_eq!(extract_contextual_sentence(&snap, 20, 240), "files are ready");
        assert!(snap["summary"].as_str().unwrap().contains("files are ready"));

        // mid_word_switch merged with active word_buf_rendered
        let mut rec_buf = FlightRecorder::default();
        rec_buf.record_decision("mid_word_switch", "il", "us", "כןךק", "file", "prefix", 0, None, None, None, None, Some(10.0));
        let snap_buf = rec_buf.build_snapshot(
            "hotkey",
            "",
            Some("us"),
            json!({ "word_buf_rendered": { "us": "files" } }),
            None,
            4,
            Some(11.0),
        );
        assert_eq!(extract_contextual_sentence(&snap_buf, 20, 240), "files");

        // idle_switch followed by keep of same word + another kept word (no duplicate)
        let mut rec_idle = FlightRecorder::default();
        rec_idle.record_decision("idle_switch", "il", "us", "יקךךם", "hello", "switch", 0, None, None, None, None, Some(10.0));
        rec_idle.record_decision("keep", "us", "us", "hello", "hello", "ok", 0, None, None, None, None, Some(11.0));
        rec_idle.record_decision("keep", "us", "us", "world", "world", "ok", 1, None, None, None, None, Some(12.0));
        let snap_idle = rec_idle.build_snapshot("hotkey", "", Some("us"), json!({}), None, 4, Some(13.0));
        assert_eq!(extract_contextual_sentence(&snap_idle, 20, 240), "hello world");

        // idle_switch merged with active word_buf_rendered
        let mut rec_idle_buf = FlightRecorder::default();
        rec_idle_buf.record_decision("idle_switch", "il", "us", "יקךךם", "hello", "switch", 0, None, None, None, None, Some(10.0));
        let snap_idle_buf = rec_idle_buf.build_snapshot(
            "hotkey",
            "",
            Some("us"),
            json!({ "word_buf_rendered": { "us": "hellos" } }),
            None,
            4,
            Some(11.0),
        );
        assert_eq!(extract_contextual_sentence(&snap_idle_buf, 20, 240), "hellos");

        // idle_typo_fix followed by keep of fixed word (no duplicate)
        let mut rec_typo = FlightRecorder::default();
        rec_typo.record_decision("idle_typo_fix", "us", "us", "teh", "the", "typo:swap", 0, None, None, None, None, Some(10.0));
        rec_typo.record_decision("keep", "us", "us", "the", "the", "ok", 0, None, None, None, None, Some(11.0));
        rec_typo.record_decision("keep", "us", "us", "cat", "cat", "ok", 1, None, None, None, None, Some(12.0));
        let snap_typo = rec_typo.build_snapshot("hotkey", "", Some("us"), json!({}), None, 4, Some(13.0));
        assert_eq!(extract_contextual_sentence(&snap_typo, 20, 240), "the cat");
    }

    #[test]
    fn test_jsonl_storage_roundtrip() {
        let dir = env::temp_dir().join(format!(
            "retype_reports_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("reports.jsonl");
        let _ = fs::remove_file(&path);

        let r1 = append_report(&json!({"summary": "first", "note": ""}), Some(&path)).unwrap();
        let r2 = append_report(&json!({"summary": "second", "note": ""}), Some(&path)).unwrap();
        assert_eq!(r1["id"], 1);
        assert_eq!(r2["id"], 2);

        let annotated = annotate_report("my note", Some(1), Some(&path)).unwrap().unwrap();
        assert_eq!(annotated["note"], "my note");

        let loaded = load_reports(Some(&path));
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0]["note"], "my note");

        let removed = clear_reports(Some(&path), Some(1)).unwrap();
        assert_eq!(removed, 1);
        assert_eq!(load_reports(Some(&path)).len(), 1);

        let removed_all = clear_reports(Some(&path), None).unwrap();
        assert_eq!(removed_all, 1);
        assert!(load_reports(Some(&path)).is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pii_blocks_report_upload() {
        let mut rec = FlightRecorder::default();
        rec.record_decision(
            "keep",
            "us",
            "us",
            "alice@example.com",
            "alice@example.com",
            "ok",
            0,
            None,
            None,
            None,
            None,
            Some(10.0),
        );
        let snap = rec.build_snapshot("hotkey", "", Some("us"), json!({}), None, 4, Some(11.0));
        let prep = prepare_report_upload(&snap, true, "https://reports.retype.uriv.me/v1/report", None, None);
        assert!(!prep.should_upload);
        assert_eq!(prep.status, "blocked_pii");
        assert!(prep.pii_reasons.contains(&"email".to_string()));
    }

    #[test]
    fn test_submit_report_local_http() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            let mut full = Vec::new();
            let mut buf = [0u8; 1024];
            while let Ok(n) = stream.read(&mut buf) {
                if n == 0 {
                    break;
                }
                full.extend_from_slice(&buf[..n]);
                if let Some(hdr_end) = full.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdrs = String::from_utf8_lossy(&full[..hdr_end]);
                    let cl = hdrs
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if full.len() >= hdr_end + 4 + cl {
                        break;
                    }
                }
            }
            let req = String::from_utf8_lossy(&full).to_string();
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            let _ = stream.write_all(resp.as_bytes());
            req
        });

        let payload = ReportPayload {
            sentence: "hello world".into(),
            layout: "us".into(),
            app_version: "0.2.5".into(),
            os: "linux".into(),
            recent_decisions_summary: "keep[us]:hello".into(),
            pii_verified_local: true,
        };
        let endpoint = format!("http://{addr}/v1/report");
        let res = submit_report(&payload, &endpoint, 2.0);
        let req = handle.join().unwrap();

        assert!(res.uploaded, "upload failed: {:?}", res);
        assert_eq!(res.status, "uploaded");
        assert_eq!(res.http_status, Some(200));
        assert!(req.contains("\"sentence\":\"hello world\""));
    }

    #[test]
    fn test_summarize_word_timing() {
        let t = summarize_word_timing(&[1.0, 1.1, 1.2], &[Some(1.05), Some(1.18), Some(1.25)], &[(1, 2)]).unwrap();
        assert_eq!(t["n_keys"], 3);
        assert_eq!(t["duration_ms"], 200);
        assert_eq!(t["iki_ms"], json!([100, 100]));
        assert_eq!(t["mash_pairs"], json!([[1, 2]]));
        // Ensure KEY_I is used cleanly
        assert_eq!(keycode_name(KEY_I), "KEY_I");
    }

    #[test]
    fn test_format_update_notification_has_no_python_command() {
        let mut res = ReportUploadResult::new(false, "outdated_version");
        res.latest_version = "0.4.0".into();
        for plat in ["linux", "darwin", "win32"] {
            for frozen in [false, true] {
                let msg = format_update_notification(&res, Some("0.3.0"), Some(frozen), Some(plat));
                assert!(!msg.contains("python"), "unexpected python ref: {msg}");
                assert!(msg.contains("v0.4.0"));
            }
        }
        let linux_msg =
            format_update_notification(&res, Some("0.3.0"), Some(false), Some("linux"));
        assert!(linux_msg.contains("retype update"));
    }
}
