//! Cross-platform Rust daemon loop (Linux evdev/uinput, macOS CGEventTap/TIS, Windows WH_KEYBOARD_LL).

mod desktop;
use desktop::Desktop;
use rustc_hash::FxHashSet;
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::config::{
    load_ignore_words, models_dir, Config, UsageState, STAR_HINT_MESSAGE, VERSION,
};
use crate::detector::{LanguageDetector, SwitchDecision, TypoDecision};
use crate::detector_switch::strip_outer_punct;
use crate::keycodes::{
    is_enter_key, is_layout_sensitive_key, is_non_shift_modifier, is_printable_key, is_reset_key,
    is_shift_key, is_shortcut_exclude_modifier, is_shortcut_switch_modifier, is_universal_trigger,
    map_key, render_keystrokes, string_to_keystrokes, KeyStroke, Layout, KEY_BACKSPACE,
    KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_RIGHTALT, KEY_RIGHTCTRL, KEY_RIGHTSHIFT, KEY_SPACE,
};
#[cfg(not(test))]
use crate::reports::{append_report, prepare_report_upload, submit_report_async};
use crate::reports::FlightRecorder;
use crate::timing::{TimedKey, UserSpeedEstimator, WordTiming};
use crate::tray::{TrayController, TrayHandle, TrayState};
use crate::update_check::{
    fetch_latest_version, format_update_toast, is_newer_version, is_update_check_disabled_by_env,
    open_download_url, DEFAULT_DOWNLOAD_URL, GITHUB_REPO_URL, UPDATE_CHECK_INTERVAL_S,
    UPDATE_CHECK_STARTUP_DELAY_S,
};

#[derive(serde::Serialize, Clone)]
struct RecentSwitch {
    time: String,
    from: String,
    to: String,
    from_text: String,
    to_text: String,
    reason: String,
}

#[derive(Debug, Clone, Copy)]
struct KeyEvent {
    code: u16,
    value: i32,
    timestamp_us: u64,
}

impl KeyEvent {
    #[cfg(test)]
    #[inline]
    const fn untimed(code: u16, value: i32) -> Self {
        Self {
            code,
            value,
            timestamp_us: 0,
        }
    }
}

trait PlatformBackend {
    fn current_layout(&mut self) -> Layout;
    fn invalidate_layout_cache(&mut self) {}
    fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool;
    fn forward_raw(&mut self, code: u16, value: i32);
    fn release_all_held(&mut self) -> Vec<u16>;
    fn send_backspaces(&mut self, count: usize);
    fn send_keystrokes(&mut self, keys: &[KeyStroke]);
    /// True for passive event hooks (Windows `WH_KEYBOARD_LL`, macOS `CGEventTap`): every key
    /// reaches the app before the daemon sees it, so the original text (and trigger key) is
    /// already there. Edits then go through [`replace_while_held`] and use the three methods below
    /// instead of the ones above.
    fn supports_batch_replace(&self) -> bool {
        false
    }
    /// Keep new typing from the app until `end_hold`. Returns the events the app already has but
    /// the daemon hasn't handled; they stay queued.
    fn begin_hold(&mut self) -> Vec<KeyEvent> {
        Vec::new()
    }
    /// Let the held typing through, after everything sent during the hold.
    fn end_hold(&mut self) {}
    /// In one uninterruptible OS call, send `backspaces` and `keys`, then re-send `pending` (from
    /// `begin_hold`) as typing and take it off the queue. On false nothing changed.
    fn replace_batch(
        &mut self,
        _backspaces: usize,
        _keys: &[KeyStroke],
        _pending: &[KeyEvent],
    ) -> bool {
        false
    }
    /// True if the Enter being handled hasn't reached the app yet. Only a backend that otherwise
    /// passes every key through needs this: an app that sends on Enter can't be corrected after.
    fn trigger_withheld(&mut self) -> bool {
        false
    }
    /// Let a withheld Enter through.
    fn release_trigger(&mut self) {}
    fn notify(&self, title: &str, message: &str);
    fn keyboard_names(&self) -> Vec<String>;
}

/// One correction of the text before the cursor.
struct Edit {
    backspaces: usize,
    keys: Vec<KeyStroke>,
    /// The key that completed the word, typed after `keys`.
    trigger: Option<KeyStroke>,
    /// Layout to switch to before typing `keys`.
    switch_to: Option<Layout>,
}

/// Ends the hold on every way out of [`replace_while_held`].
struct Hold<'a, B: PlatformBackend>(&'a mut B);

impl<B: PlatformBackend> Drop for Hold<'_, B> {
    fn drop(&mut self) {
        self.0.end_hold();
    }
}

/// Apply `edit` while new typing is held back. Returns false, with the text untouched, if the
/// layout didn't switch or the user already did something other than keep typing.
fn replace_while_held<B: PlatformBackend>(backend: &mut B, edit: &Edit, timeout_ms: f64) -> bool {
    let pending = backend.begin_hold();
    let hold = Hold(backend);
    let types_char = |ev: &KeyEvent| is_printable_key(ev.code) || ev.code == KEY_SPACE;
    if !pending.iter().all(|ev| types_char(ev) || is_shift_key(ev.code)) {
        return false;
    }
    let layout_before = edit.switch_to.map(|_| hold.0.current_layout());
    if edit.switch_to.is_some_and(|layout| !hold.0.switch_layout(layout, timeout_ms)) {
        return false;
    }
    let pending_chars = pending.iter().filter(|ev| ev.value == 1 && types_char(ev)).count();
    let mut keys = edit.keys.clone();
    keys.extend(edit.trigger);
    let backspaces = edit.backspaces + usize::from(edit.trigger.is_some()) + pending_chars;
    let sent = hold.0.replace_batch(backspaces, &keys, &pending);
    if let (false, Some(layout)) = (sent, layout_before) {
        // The text was left as typed, so the layout it was typed in must come back too.
        hold.0.switch_layout(layout, timeout_ms);
    }
    sent
}

#[cfg(unix)]
static GLOBAL_STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_unix_signal(_sig: libc::c_int) {
    GLOBAL_STOP.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    GLOBAL_STOP.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, handle_unix_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, handle_unix_signal as *const () as libc::sighandler_t);
    }
}

/// Maximum idle gap before an unfinished `word_buf` is treated as stale (e.g. after switching apps/tabs).
const STALE_WORD_GAP: Duration = Duration::from_secs(4);
/// Maximum age of an automatic replacement that can still be reverted via `undo_hotkey`.
const STALE_UNDO_GAP: Duration = Duration::from_secs(6);

fn hotkey_key_code(id: &str) -> Option<u16> {
    match id {
        "double_rshift" => Some(KEY_RIGHTSHIFT),
        "double_lshift" => Some(KEY_LEFTSHIFT),
        "double_rctrl" => Some(KEY_RIGHTCTRL),
        "double_lctrl" => Some(KEY_LEFTCTRL),
        "double_ralt" => Some(KEY_RIGHTALT),
        "scrolllock" => Some(crate::keycodes::KEY_SCROLLLOCK),
        "pause" => Some(crate::keycodes::KEY_PAUSE),
        _ => None,
    }
}

fn is_enter_trigger(trigger: Option<KeyStroke>) -> bool {
    trigger.is_some_and(|t| {
        matches!(
            t.code,
            crate::keycodes::KEY_ENTER | crate::keycodes::KEY_KPENTER
        )
    })
}

#[derive(Debug, Clone)]
enum UndoKind {
    Switch {
        from_text: String,
        to_text: String,
    },
    Typo {
        from_text: String,
        to_text: String,
    },
}

#[derive(Debug, Clone)]
struct LastReplacement {
    /// Exact original physical keystrokes to replay in `from_layout` (including any
    /// back-corrected prefix words and trailing trigger key).
    orig_keys: Vec<KeyStroke>,
    /// Exact number of screen characters emitted by the replacement (to delete on undo).
    replaced_char_count: usize,
    from_layout: Layout,
    to_layout: Layout,
    /// Present for mid-word / idle replacements so continuing to type that word stays suppressed.
    restored_word_buf: Option<Vec<KeyStroke>>,
    /// Original physical keystrokes of the current word (without back-prefix or trigger).
    orig_word_keys: Vec<KeyStroke>,
    /// Trailing trigger key for word-boundary replacements (`None` for mid-word / idle).
    trigger: Option<KeyStroke>,
    prev_words_before: VecDeque<String>,
    prev_word_entry_before: Option<(Vec<KeyStroke>, KeyStroke, Layout)>,
    kind: UndoKind,
    at: Instant,
}

/// Tracks single-key hotkeys (on keydown) and double-tap modifier hotkeys (on standalone keyup).
/// Firing double-taps only on unchorded releases prevents false toggles when hesitating on Shift
/// before typing a shifted symbol (e.g. `RShift` -> `RShift+0` for `)`).
#[derive(Default)]
struct HotkeyTracker {
    active_down: bool,
    chorded: bool,
    last_tap: Option<Instant>,
    /// Tracks a `KEY_LEFTCTRL` press that may be a Windows AltGr synthetic prefix
    /// immediately preceding `KEY_RIGHTALT` (make: `LCtrl↓ RAlt↓`, break: `LCtrl↑ RAlt↑`).
    altgr_lctrl_down: bool,
    altgr_lctrl_paired: bool,
}

impl HotkeyTracker {
    fn reset(&mut self) {
        self.active_down = false;
        self.chorded = false;
        self.last_tap = None;
        self.altgr_lctrl_down = false;
        self.altgr_lctrl_paired = false;
    }

    fn on_event(&mut self, id: &str, code: u16, val: i32) -> bool {
        let Some(key) = hotkey_key_code(id) else {
            return false;
        };
        if matches!(id, "scrolllock" | "pause") {
            return val == 1 && code == key;
        }
        if key == KEY_RIGHTALT && code == KEY_LEFTCTRL {
            match val {
                1 => {
                    if self.active_down {
                        self.chorded = true;
                        self.last_tap = None;
                    } else {
                        self.altgr_lctrl_down = true;
                        self.altgr_lctrl_paired = false;
                    }
                }
                0 => {
                    let was_paired = self.altgr_lctrl_paired;
                    self.altgr_lctrl_down = false;
                    self.altgr_lctrl_paired = false;
                    if !was_paired {
                        self.last_tap = None;
                    }
                }
                _ => {}
            }
            return false;
        }
        if code != key {
            if val == 1 {
                if self.active_down {
                    self.chorded = true;
                }
                self.last_tap = None;
                self.altgr_lctrl_paired = false;
            }
            return false;
        }
        match val {
            1 => {
                self.active_down = true;
                self.chorded = false;
                if key == KEY_RIGHTALT && self.altgr_lctrl_down {
                    self.altgr_lctrl_paired = true;
                }
                false
            }
            0 => {
                let was_clean_tap =
                    self.active_down && !self.chorded && !(key == KEY_RIGHTALT && self.altgr_lctrl_down);
                self.active_down = false;
                self.chorded = false;
                if !was_clean_tap {
                    self.last_tap = None;
                    return false;
                }
                if self.last_tap.take().is_some_and(|t| t.elapsed() <= Duration::from_millis(380)) {
                    return true;
                }
                self.last_tap = Some(Instant::now());
                false
            }
            _ => false,
        }
    }
}

/// Resolve active layouts for wrong-layout switching from config and OS installed keyboard layouts.
///
/// Guarantees zero false positives for non-Russian users: `Layout::Ru` is automatically enabled
/// ONLY when the OS reports a Russian layout installed (and Russian models are loaded), never on
/// English-only or English+Hebrew machines.
pub fn resolve_effective_layouts(
    config: &Config,
    os_sources: &[Layout],
    has_ru_model: bool,
) -> Vec<Layout> {
    if !config.layout_switching {
        return Vec::new();
    }
    let allowed = |l: Layout| l != Layout::Ru || has_ru_model;

    if !os_sources.is_empty() {
        // Respect an explicit single-layout restriction in config (e.g. `layouts: ["us"]`).
        if config.layouts.len() == 1 {
            return config
                .layouts
                .iter()
                .filter_map(|s| Layout::from_code(s))
                .filter(|&l| allowed(l))
                .collect();
        }
        let mut out = Vec::with_capacity(os_sources.len());
        for &l in os_sources {
            if allowed(l) && !out.contains(&l) {
                out.push(l);
            }
        }
        return out;
    }

    // Fallback when OS layout enumeration is unavailable (e.g. headless tests):
    // use configured layouts without blindly enabling Russian.
    let mut out = Vec::with_capacity(config.layouts.len());
    for s in &config.layouts {
        if let Some(l) = Layout::from_code(s) {
            if allowed(l) && !out.contains(&l) {
                out.push(l);
            }
        }
    }
    out
}

pub struct RetypeDaemon {
    pub config: Config,
    pub detector: LanguageDetector,
    pub enabled: bool,
    pub running: Arc<AtomicBool>,
    started_at: Instant,
    os_sources: Vec<Layout>,
    enabled_layouts: Vec<Layout>,
    word_buf: Vec<KeyStroke>,
    word_timing_buf: Vec<TimedKey>,
    user_speed: UserSpeedEstimator,
    last_trigger_down_us: Option<u64>,
    buf_poisoned: bool,
    /// Remaining backspaces needed to finish erasing `prev_word_entry` after backspacing across its
    /// trailing space, so deleting a just-typed word+space returns cleanly to an unpoisoned boundary.
    poison_undo_rem: Option<usize>,
    /// Words completed on the current line since a known clean boundary (`Some(0)` at init, after
    /// Enter, or after Ctrl+A+Backspace; `None` once cursor position is unknown after navigation).
    line_words_from_start: Option<usize>,
    /// Extra empty-buffer Backspaces tolerated at a known empty line/field boundary without
    /// re-poisoning `buf_poisoned` (e.g. mashing 1 extra Backspace at line start).
    clean_bs_grace: u8,
    just_selected_all: bool,
    ctrl_had_partial_word: bool,
    mid_switched: bool,
    idle_corrected: bool,
    last_key_at: Option<Instant>,
    prev_words: VecDeque<String>,
    /// Previous completed word `(keys, trigger, layout)` for space-shift & contextual lookahead typos.
    prev_word_entry: Option<(Vec<KeyStroke>, KeyStroke, Layout)>,
    /// Causal timing snapshot for `prev_word_entry` (with `prev_dt_after_space_ms` populated on next word start).
    prev_word_timing: Option<WordTiming>,
    /// Up to 2 recent short/ambiguous words `(keys, trigger, layout)` eligible for prefix back-correction
    /// when the following word confirms a layout switch (e.g. `מם ן dstill` -> `no i still`).
    prev_ambig_words: VecDeque<(Vec<KeyStroke>, KeyStroke, Layout)>,
    held_shift: bool,
    held_non_shift_mod: bool,
    held_mods: FxHashSet<u16>,
    last_space_at: Option<Instant>,
    last_unshifted_sym: Option<(u16, Instant)>,
    last_typo_fix: Option<(String, String, Instant)>,
    typo_bs_count: u8,
    suppressed_typos: FxHashSet<(String, String)>,
    suppressed_switches: FxHashSet<(String, Layout)>,
    last_replacement: Option<LastReplacement>,
    undo_suppressed_word: bool,
    toggle_hotkey: HotkeyTracker,
    report_hotkey: HotkeyTracker,
    undo_hotkey: HotkeyTracker,
    edit_report_armed_at: Option<Instant>,
    last_auto_report_at: Option<Instant>,
    #[cfg(test)]
    captured_reports: Vec<String>,
    #[cfg(test)]
    secure_input_override: Option<bool>,
    pending_tray_shake: bool,
    pending_notifications: VecDeque<String>,
    flight_recorder: FlightRecorder,
    switch_count: u64,
    recent_switches: VecDeque<RecentSwitch>,
    usage_state: Arc<Mutex<UsageState>>,
    check_updates_enabled: Arc<AtomicBool>,
    update_checker_started: bool,
}

#[cfg(not(test))]
impl Drop for RetypeDaemon {
    fn drop(&mut self) {
        if self.switch_count == 0 {
            return;
        }
        if let Ok(state) = self.usage_state.lock() {
            if let Err(err) = state.save(None) {
                eprintln!("[WARN] Could not save usage state: {err}");
            }
        }
    }
}

impl RetypeDaemon {
    pub fn new(config: Config) -> io::Result<Self> {
        let mdir = models_dir();
        let ignore = load_ignore_words();
        let detector = LanguageDetector::load(&mdir, config.min_word_length, ignore)?;
        Ok(Self::with_detector(config, detector))
    }

    fn with_detector(config: Config, detector: LanguageDetector) -> Self {
        let enabled_layouts = resolve_effective_layouts(&config, &[], detector.has_ru());
        let enabled = config.enabled;
        let check_updates_enabled = Arc::new(AtomicBool::new(config.check_updates));
        let usage_state = Arc::new(Mutex::new(UsageState::load(None)));
        Self {
            config,
            detector,
            enabled,
            running: Arc::new(AtomicBool::new(true)),
            started_at: Instant::now(),
            os_sources: Vec::new(),
            enabled_layouts,
            word_buf: Vec::with_capacity(32),
            word_timing_buf: Vec::with_capacity(32),
            user_speed: UserSpeedEstimator::new(),
            last_trigger_down_us: None,
            buf_poisoned: false,
            poison_undo_rem: None,
            line_words_from_start: Some(0),
            clean_bs_grace: 0,
            just_selected_all: false,
            ctrl_had_partial_word: false,
            mid_switched: false,
            idle_corrected: false,
            last_key_at: None,
            prev_words: VecDeque::with_capacity(8),
            prev_word_entry: None,
            prev_word_timing: None,
            prev_ambig_words: VecDeque::with_capacity(3),
            held_shift: false,
            held_non_shift_mod: false,
            held_mods: FxHashSet::default(),
            last_space_at: None,
            last_unshifted_sym: None,
            last_typo_fix: None,
            typo_bs_count: 0,
            suppressed_typos: FxHashSet::default(),
            suppressed_switches: FxHashSet::default(),
            last_replacement: None,
            undo_suppressed_word: false,
            toggle_hotkey: HotkeyTracker::default(),
            report_hotkey: HotkeyTracker::default(),
            undo_hotkey: HotkeyTracker::default(),
            edit_report_armed_at: None,
            last_auto_report_at: None,
            #[cfg(test)]
            captured_reports: Vec::new(),
            #[cfg(test)]
            secure_input_override: None,
            pending_tray_shake: false,
            pending_notifications: VecDeque::new(),
            flight_recorder: FlightRecorder::new(480, 80, 60.0),
            switch_count: 0,
            recent_switches: VecDeque::with_capacity(16),
            usage_state,
            check_updates_enabled,
            update_checker_started: false,
        }
    }

    fn clear_word(&mut self) {
        self.word_buf.clear();
        self.word_timing_buf.clear();
        self.buf_poisoned = false;
        self.poison_undo_rem = None;
        self.mid_switched = false;
        self.idle_corrected = false;
        self.undo_suppressed_word = false;
        self.last_key_at = None;
    }

    fn is_secure_input_active(&self) -> bool {
        #[cfg(test)]
        if let Some(active) = self.secure_input_override {
            return active;
        }
        crate::platform_mac::is_secure_input_active()
    }

    /// Clear all in-memory typing, context, undo, and edit-arm buffers while OS Secure Event
    /// Input is active so no pre-secure or secure-field state can leak or trigger a rewrite.
    fn clear_for_secure_input(&mut self) {
        self.forget_recent_words();
        self.prev_words.clear();
        self.line_words_from_start = None;
        self.clean_bs_grace = 0;
        self.just_selected_all = false;
        self.ctrl_had_partial_word = false;
        self.held_shift = false;
        self.held_non_shift_mod = false;
        self.held_mods.clear();
        self.last_space_at = None;
        self.last_unshifted_sym = None;
        self.last_typo_fix = None;
        self.typo_bs_count = 0;
        self.last_replacement = None;
        self.edit_report_armed_at = None;
        self.toggle_hotkey.reset();
        self.report_hotkey.reset();
        self.undo_hotkey.reset();
    }

    /// If OS Secure Event Input is active, clear in-memory buffers and return `true`.
    fn check_secure_input(&mut self) -> bool {
        if !self.is_secure_input_active() {
            return false;
        }
        self.clear_for_secure_input();
        true
    }

    fn is_switch_suppressed(&self, dec: &SwitchDecision) -> bool {
        self.suppressed_switches
            .contains(&(dec.from_text.to_lowercase(), dec.from_layout))
    }

    fn is_cur_word_switch_suppressed(&self, cur_layout: Layout) -> bool {
        if self.suppressed_switches.is_empty() || self.word_buf.is_empty() {
            return false;
        }
        let rendered = render_keystrokes(&self.word_buf, cur_layout).to_lowercase();
        self.suppressed_switches.contains(&(rendered, cur_layout))
    }

    fn build_word_timing(&self, trigger_down_us: Option<u64>) -> Option<WordTiming> {
        if self.word_timing_buf.is_empty()
            || self.word_timing_buf.len() != self.word_buf.len()
            || self.word_timing_buf.iter().any(|k| k.down_us == 0)
        {
            return None;
        }
        let first_down = self.word_timing_buf[0].down_us;
        let last_down = self.word_timing_buf.last()?.down_us;
        let dt_before_word_ms = self
            .last_trigger_down_us
            .filter(|&prev| first_down >= prev)
            .map(|prev| (first_down - prev) as f32 / 1000.0);
        let dt_before_space_ms = trigger_down_us
            .filter(|&trig| trig > 0 && trig >= last_down)
            .map(|trig| (trig - last_down) as f32 / 1000.0);
        Some(WordTiming::new(
            self.word_timing_buf.clone(),
            trigger_down_us.filter(|&t| t > 0),
            self.user_speed.median_iki_ms(),
            dt_before_word_ms,
            dt_before_space_ms,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_switch(
        &mut self,
        kind: &str,
        from: Layout,
        to: Layout,
        from_text: &str,
        to_text: &str,
        reason: &str,
        timing: Option<serde_json::Value>,
    ) {
        self.switch_count += 1;
        {
            let mut state = self.usage_state.lock().unwrap();
            state.correction_count += 1;
            if from == to {
                state.typo_count += 1;
            } else {
                state.layout_count += 1;
            }
            #[cfg(not(test))]
            if self.switch_count % 5 == 0 {
                if let Err(err) = state.save(None) {
                    eprintln!("[WARN] Could not save usage state: {err}");
                }
            }
        }
        self.flight_recorder.record_decision(
            kind,
            from.as_str(),
            to.as_str(),
            from_text,
            to_text,
            reason,
            self.prev_words.len(),
            None,
            None,
            None,
            timing,
            None,
        );
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() % 86400)
            .unwrap_or(0);
        let ts = format!("{:02}:{:02}:{:02}", secs / 3600, (secs % 3600) / 60, secs % 60);
        if self.recent_switches.len() >= 15 {
            self.recent_switches.pop_back();
        }
        self.recent_switches.push_front(RecentSwitch {
            time: ts,
            from: from.as_str().to_string(),
            to: to.as_str().to_string(),
            from_text: from_text.to_string(),
            to_text: to_text.to_string(),
            reason: reason.to_string(),
        });
    }

    pub(crate) fn maybe_trigger_star_hint(&mut self, report_hint_fired_now: bool) -> bool {
        let mut state = self.usage_state.lock().unwrap();
        if !state.take_star_hint(report_hint_fired_now) {
            return false;
        }
        #[cfg(not(test))]
        if let Err(err) = state.save(None) {
            eprintln!("[WARN] Could not save usage state: {err}");
        }
        drop(state);
        self.pending_notifications
            .push_back(STAR_HINT_MESSAGE.to_string());
        true
    }

    fn push_prev_word(&mut self, w: String) {
        if w.is_empty() {
            return;
        }
        if self.prev_words.len() >= 6 {
            self.prev_words.pop_front();
        }
        self.prev_words.push_back(w);
    }

    fn update_prev_word_entry(&mut self, text: &str, trigger_ks: KeyStroke, layout: Layout) {
        if trigger_ks.code == KEY_SPACE {
            let last_tok = text.split_whitespace().last().unwrap_or(text);
            self.prev_word_entry = string_to_keystrokes(last_tok, layout)
                .map(|k| (k, trigger_ks, layout));
        } else {
            self.prev_word_entry = None;
        }
    }

    fn start_update_checker(&mut self) {
        if self.update_checker_started
            || !self.config.check_updates
            || is_update_check_disabled_by_env()
        {
            return;
        }
        self.update_checker_started = true;
        let running = Arc::clone(&self.running);
        let check_updates_enabled = Arc::clone(&self.check_updates_enabled);
        let state = Arc::clone(&self.usage_state);
        thread::spawn(move || {
            let mut waited = 0.0;
            while waited < UPDATE_CHECK_STARTUP_DELAY_S {
                if !running.load(Ordering::SeqCst) {
                    return;
                }
                thread::sleep(Duration::from_secs(1));
                waited += 1.0;
            }
            while running.load(Ordering::SeqCst) {
                if check_updates_enabled.load(Ordering::SeqCst) {
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs_f64())
                        .unwrap_or(0.0);
                    let should_check = {
                        let st = state.lock().unwrap();
                        now - st.last_update_check_ts >= UPDATE_CHECK_INTERVAL_S
                    };
                    if should_check {
                        let res = fetch_latest_version(None, 5.0, None);
                        let mut st = state.lock().unwrap();
                        st.last_update_check_ts = now;
                        if res.ok {
                            st.latest_known_version = res.latest_version.clone();
                            st.latest_download_url = res.download_url.clone();
                            if res.update_available
                                && st.last_notified_version != res.latest_version
                            {
                                st.last_notified_version = res.latest_version.clone();
                                let msg = format_update_toast(
                                    &res.latest_version,
                                    Some(VERSION),
                                    None,
                                    None,
                                );
                                eprintln!("[INFO] {msg}");
                                #[cfg(target_os = "linux")]
                                crate::linux_io::send_desktop_notification("retype", &msg);
                            }
                        }
                        let _ = st.save(None);
                    }
                }
                for _ in 0..3600 {
                    if !running.load(Ordering::SeqCst) {
                        return;
                    }
                    thread::sleep(Duration::from_secs(1));
                }
            }
        });
    }

    /// Collect up to 2 contiguous preceding words typed in `from_layout` that belong in
    /// `to_layout` once the current word confirms a layout switch
    /// (e.g. `to t,v` -> `אם אתה`, `גם 'ישא` -> `do what`, `טאםו בשמ` -> `you can`, `jtu,h fcr` -> `אחותי כבר`).
    /// Returns `(original_keys, replacement_keys, trigger_key)` in chronological order.
    fn collect_back_correctable_prefix(
        &self,
        from_layout: Layout,
        to_layout: Layout,
        next_word: &str,
    ) -> Vec<(Vec<KeyStroke>, Vec<KeyStroke>, KeyStroke)> {
        let mut chosen: Vec<(Vec<KeyStroke>, Vec<KeyStroke>, KeyStroke)> = Vec::new();
        let total_ctx = self.context_word_count(from_layout);
        let mut following = next_word.to_string();
        for (idx_from_end, (pkeys, ptrig, play)) in self.prev_ambig_words.iter().rev().enumerate() {
            if *play != from_layout {
                break;
            }
            let ctx_before = total_ctx.saturating_sub(idx_from_end + 1);
            let allow_typo = idx_from_end == 0;
            if let Some(fixed_keys) = self.detector.back_correct_keys(
                pkeys,
                from_layout,
                to_layout,
                allow_typo,
                ctx_before,
                Some(&following),
            ) {
                following = render_keystrokes(&fixed_keys, to_layout);
                chosen.push((pkeys.clone(), fixed_keys, *ptrig));
            } else {
                break;
            }
        }
        chosen.reverse();
        chosen
    }

    fn apply_edit<B: PlatformBackend>(&self, backend: &mut B, edit: &Edit) -> bool {
        if self.is_secure_input_active() {
            return false;
        }
        if backend.supports_batch_replace() {
            return replace_while_held(backend, edit, self.config.switch_timeout_ms);
        }
        // Release all held keys (fast-typing rollover!) so uinput doesn't ignore
        // re-pressing a key that is still physically held down (e.g. 'yes' -> 'ye').
        let released = backend.release_all_held();
        thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
        backend.send_backspaces(edit.backspaces);
        if let Some(layout) = edit.switch_to {
            backend.switch_layout(layout, self.config.switch_timeout_ms);
        }
        backend.send_keystrokes(&edit.keys);
        if let Some(trigger) = edit.trigger {
            let held_mods: Vec<u16> = released
                .into_iter()
                .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                .collect();
            for &mc in &held_mods {
                backend.forward_raw(mc, 1);
            }
            if !held_mods.is_empty() {
                thread::sleep(Duration::from_secs_f64((self.config.key_delay_ms / 1000.0).max(0.002)));
            }
            backend.forward_raw(trigger.code, 1);
        }
        true
    }

    /// Retype the current word, and any preceding words it back-corrects, in `dec.to_layout`.
    #[allow(clippy::too_many_arguments)]
    fn switch_word<B: PlatformBackend>(
        &mut self,
        backend: &mut B,
        dec: &SwitchDecision,
        trigger: Option<KeyStroke>,
        applied_trigger: Option<KeyStroke>,
        label: &str,
        kind: &str,
    ) -> bool {
        // A poisoned buffer has no trustworthy word history to reach back into.
        let back_prefix = if self.buf_poisoned {
            Vec::new()
        } else {
            self.collect_back_correctable_prefix(dec.from_layout, dec.to_layout, &dec.to_text)
        };
        let mut keys = Vec::new();
        let mut orig_keys = Vec::new();
        let mut backspaces = self.word_buf.len();
        for (orig_pk, fixed_pk, pt) in &back_prefix {
            backspaces += orig_pk.len() + 1;
            keys.extend_from_slice(fixed_pk);
            keys.push(*pt);
            orig_keys.extend_from_slice(orig_pk);
            orig_keys.push(*pt);
        }
        keys.extend_from_slice(&self.word_buf);
        orig_keys.extend_from_slice(&self.word_buf);
        let replaced_char_count = keys.len() + usize::from(applied_trigger.is_some());
        let prev_words_before = self.prev_words.clone();
        let prev_word_entry_before = self.prev_word_entry.clone();
        let orig_word_keys = self.word_buf.clone();
        let edit = Edit { backspaces, keys, trigger, switch_to: Some(dec.to_layout) };
        if !self.apply_edit(backend, &edit) {
            return false;
        }
        if !back_prefix.is_empty() {
            for _ in 0..back_prefix.len() {
                let _ = self.prev_words.pop_back();
            }
            for (_, fixed_pk, _) in &back_prefix {
                self.push_prev_word(render_keystrokes(fixed_pk, dec.to_layout));
            }
        }
        self.prev_ambig_words.clear();
        self.prev_word_entry = None;
        self.prev_word_timing = None;
        let timing_json = self
            .build_word_timing(None)
            .and_then(|wt| wt.to_report_timing());
        self.record_switch(
            kind,
            dec.from_layout,
            dec.to_layout,
            &dec.from_text,
            &dec.to_text,
            &dec.reason,
            timing_json,
        );
        // Never arm Quick Undo on Enter-triggered replacements: in chat apps, terminals,
        // and search bars the message/command was already submitted, so replaying Enter
        // would send a duplicate message.
        self.last_replacement = (!is_enter_trigger(applied_trigger)).then(|| {
            if let Some(trig) = applied_trigger {
                orig_keys.push(trig);
            }
            LastReplacement {
                orig_keys,
                replaced_char_count,
                from_layout: dec.from_layout,
                to_layout: dec.to_layout,
                restored_word_buf: applied_trigger.is_none().then(|| orig_word_keys.clone()),
                orig_word_keys,
                trigger: applied_trigger,
                prev_words_before,
                prev_word_entry_before,
                kind: UndoKind::Switch {
                    from_text: dec.from_text.clone(),
                    to_text: dec.to_text.clone(),
                },
                at: Instant::now(),
            }
        });
        eprintln!(
            "[INFO] {label} [{} -> {}] ({}): {:?} -> {:?} (back_prefix={})",
            dec.from_layout.as_str(),
            dec.to_layout.as_str(),
            dec.reason,
            dec.from_text,
            dec.to_text,
            back_prefix.len()
        );
        true
    }

    /// Keystrokes for a typo fix, unless the user has rejected that fix.
    fn typo_keys(&self, td: &TypoDecision) -> Option<Vec<KeyStroke>> {
        if self.suppressed_typos.contains(&(td.from_text.clone(), td.to_text.clone())) {
            return None;
        }
        string_to_keystrokes(&td.to_text, td.layout)
    }

    #[allow(clippy::too_many_arguments)]
    fn fix_typo<B: PlatformBackend>(
        &mut self,
        backend: &mut B,
        td: &TypoDecision,
        backspaces: usize,
        keys: Vec<KeyStroke>,
        mut orig_keys: Vec<KeyStroke>,
        trigger: Option<KeyStroke>,
        applied_trigger: Option<KeyStroke>,
        label: &str,
        kind: &str,
        timing: Option<serde_json::Value>,
    ) -> bool {
        let replaced_char_count = keys.len() + usize::from(applied_trigger.is_some());
        let prev_words_before = self.prev_words.clone();
        let prev_word_entry_before = self.prev_word_entry.clone();
        let orig_word_keys = self.word_buf.clone();
        if !self.apply_edit(backend, &Edit { backspaces, keys, trigger, switch_to: None }) {
            return false;
        }
        self.record_switch(
            kind,
            td.layout,
            td.layout,
            &td.from_text,
            &td.to_text,
            &td.reason,
            timing,
        );
        self.last_typo_fix = Some((td.from_text.clone(), td.to_text.clone(), Instant::now()));
        self.typo_bs_count = 0;
        self.last_replacement = (!is_enter_trigger(applied_trigger)).then(|| {
            if let Some(trig) = applied_trigger {
                orig_keys.push(trig);
            }
            LastReplacement {
                orig_keys,
                replaced_char_count,
                from_layout: td.layout,
                to_layout: td.layout,
                restored_word_buf: applied_trigger.is_none().then(|| orig_word_keys.clone()),
                orig_word_keys,
                trigger: applied_trigger,
                prev_words_before,
                prev_word_entry_before,
                kind: UndoKind::Typo {
                    from_text: td.from_text.clone(),
                    to_text: td.to_text.clone(),
                },
                at: Instant::now(),
            }
        });
        eprintln!(
            "[INFO] {label} [{}] ({}): {:?} -> {:?}",
            td.layout.as_str(),
            td.reason,
            td.from_text,
            td.to_text
        );
        true
    }

    /// Revert the most recent automatic replacement if still fresh and unmodified.
    fn try_undo_last_replacement<B: PlatformBackend>(&mut self, backend: &mut B) -> bool {
        let Some(last) = self.last_replacement.take() else {
            return false;
        };
        if last.at.elapsed() > STALE_UNDO_GAP {
            return false;
        }
        backend.invalidate_layout_cache();
        if backend.current_layout() != last.to_layout {
            return false;
        }
        let edit = Edit {
            backspaces: last.replaced_char_count,
            keys: last.orig_keys,
            trigger: None,
            switch_to: (last.from_layout != last.to_layout).then_some(last.from_layout),
        };
        if !self.apply_edit(backend, &edit) {
            return false;
        }
        let (from_text, to_text) = match last.kind {
            UndoKind::Switch { from_text, to_text } => {
                self.suppressed_switches
                    .insert((from_text.to_lowercase(), last.from_layout));
                (from_text, to_text)
            }
            UndoKind::Typo { from_text, to_text } => {
                self.suppressed_typos
                    .insert((from_text.clone(), to_text.clone()));
                (from_text, to_text)
            }
        };

        self.prev_words = last.prev_words_before;
        self.prev_ambig_words.clear();
        self.prev_word_timing = None;
        self.last_typo_fix = None;
        self.typo_bs_count = 0;

        if let Some(restored_buf) = last.restored_word_buf {
            self.clear_word();
            self.word_buf = restored_buf;
            self.undo_suppressed_word = true;
            self.mid_switched = true;
            self.idle_corrected = true;
            self.prev_word_entry = last.prev_word_entry_before;
        } else {
            self.clear_word();
            let restored_word = render_keystrokes(&last.orig_word_keys, last.from_layout);
            self.push_prev_word(restored_word);
            self.prev_word_entry = last
                .trigger
                .filter(|t| t.code == KEY_SPACE)
                .map(|trig| (last.orig_word_keys, trig, last.from_layout));
        }

        self.switch_count = self.switch_count.saturating_sub(1);
        {
            let mut state = self.usage_state.lock().unwrap();
            state.correction_count = state.correction_count.saturating_sub(1);
            if last.from_layout == last.to_layout {
                state.typo_count = state.typo_count.saturating_sub(1);
            } else {
                state.layout_count = state.layout_count.saturating_sub(1);
            }
        }
        if self.recent_switches.front().is_some_and(|rs| {
            rs.from == last.from_layout.as_str()
                && rs.to == last.to_layout.as_str()
                && rs.from_text == from_text
                && rs.to_text == to_text
        }) {
            self.recent_switches.pop_front();
        }
        self.flight_recorder.record_decision(
            "undo",
            last.to_layout.as_str(),
            last.from_layout.as_str(),
            &to_text,
            &from_text,
            "undo_hotkey",
            self.prev_words.len(),
            None,
            None,
            None,
            None,
            None,
        );
        eprintln!(
            "[INFO] Undo [{} -> {}]: {:?} -> {:?}",
            last.to_layout.as_str(),
            last.from_layout.as_str(),
            to_text,
            from_text
        );
        true
    }

    fn find_space_pair_fix(
        &self,
        prev_keys: &[KeyStroke],
        cur_layout: Layout,
        prev_ctx: &[String],
        prev_timing: Option<&WordTiming>,
        cur_timing: Option<&WordTiming>,
    ) -> Option<TypoDecision> {
        self.detector
            .suggest_space_shift_typo_timed(
                prev_keys,
                &self.word_buf,
                cur_layout,
                prev_ctx,
                prev_timing,
                cur_timing,
            )
            .or_else(|| {
                let prev_txt = render_keystrokes(prev_keys, cur_layout);
                let cur_txt = render_keystrokes(&self.word_buf, cur_layout);
                self.detector
                    .suggest_space_merge(&prev_txt, &cur_txt, cur_layout)
                    .map(|m| TypoDecision {
                        layout: cur_layout,
                        from_text: format!("{prev_txt} {cur_txt}"),
                        to_text: m,
                        kind: "space".to_string(),
                        reason: "typo:space(merge)".to_string(),
                    })
            })
    }

    /// Drop the current word and the ones before it, once they can't be used to locate text
    /// before the cursor any more.
    fn forget_recent_words(&mut self) {
        self.prev_ambig_words.clear();
        self.prev_word_entry = None;
        self.prev_word_timing = None;
        self.last_trigger_down_us = None;
        self.clear_word();
    }

    fn context_word_count(&self, cur_layout: Layout) -> usize {
        self.prev_words
            .iter()
            .rev()
            .take_while(|w| {
                let core = strip_outer_punct(w, cur_layout);
                !core.is_empty()
                    && match cur_layout {
                        Layout::Us => {
                            core.chars()
                                .all(|c| c.is_ascii_alphabetic() || c == '\'' || c == '-')
                                && core.chars().any(|c| c.is_ascii_alphabetic())
                        }
                        Layout::Il => core
                            .chars()
                            .all(|c| ('\u{05d0}'..='\u{05ea}').contains(&c) || c == '"'),
                        Layout::Ru => core
                            .chars()
                            .all(|c| ('\u{0410}'..='\u{044f}').contains(&c) || matches!(c, 'Ё' | 'ё')),
                    }
            })
            .count()
    }

    // Only the Linux loop has an idle tick; other platforms reach this from tests.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn try_idle_correction<B: PlatformBackend>(&mut self, backend: &mut B) {
        if self.check_secure_input() {
            return;
        }
        if self.config.idle_correction_ms == 0
            || !self.enabled
            || self.buf_poisoned
            || self.idle_corrected
            || self.undo_suppressed_word
            || self.word_buf.len() < 2
            || self.held_shift
            || self.held_non_shift_mod
        {
            return;
        }
        let Some(last_t) = self.last_key_at else {
            return;
        };
        if last_t.elapsed() < Duration::from_millis(self.config.idle_correction_ms) {
            return;
        }
        self.idle_corrected = true;
        let cur_layout = backend.current_layout();
        if self.is_cur_word_switch_suppressed(cur_layout) {
            return;
        }

        let idle_core_len = strip_outer_punct(&render_keystrokes(&self.word_buf, cur_layout), cur_layout)
            .chars()
            .count();
        let ctx_words = self.context_word_count(cur_layout);
        // Inside an active English sentence, pausing 350ms on a 3-letter prefix/typo (`cvo` for `covers`)
        // should not flip the layout to Hebrew; require >= 4 chars just like mid-word switching.
        let min_idle_switch_len = if cur_layout == Layout::Us && ctx_words >= 1 {
            4
        } else {
            3
        };
        if idle_core_len >= min_idle_switch_len
            && !self.detector.is_common_prefix(&self.word_buf, cur_layout)
        {
            if let Some(dec) = self.detector.detect_switch(
                &self.word_buf,
                cur_layout,
                &self.enabled_layouts,
                ctx_words,
            ) {
                if !self.is_switch_suppressed(&dec)
                    && self.switch_word(backend, &dec, None, None, "Idle switch", "idle_switch")
                {
                    self.mid_switched = true;
                }
                return;
            }
        }

        if !self.config.minor_typo_correction {
            return;
        }
        let prev_vec: Vec<String> = self.prev_words.iter().cloned().collect();
        let cur_timing = self.build_word_timing(None);
        let cur_timing_json = cur_timing.as_ref().and_then(|wt| wt.to_report_timing());
        let prev_timing = self.prev_word_timing.clone();
        if let Some((prev_keys, prev_trig, prev_lay)) = self.prev_word_entry.clone() {
            if prev_lay == cur_layout
                && prev_trig.code == KEY_SPACE
                && !self.detector.is_common_prefix(&self.word_buf, cur_layout)
            {
                let prev_ctx = &prev_vec[..prev_vec.len().saturating_sub(1)];
                if let Some(td) = self.find_space_pair_fix(
                    &prev_keys,
                    cur_layout,
                    prev_ctx,
                    prev_timing.as_ref(),
                    cur_timing.as_ref(),
                ) {
                    if let Some(new_keys) = self.typo_keys(&td) {
                        let del_len = prev_keys.len() + 1 + self.word_buf.len();
                        let mut orig_keys = Vec::with_capacity(del_len);
                        orig_keys.extend_from_slice(&prev_keys);
                        orig_keys.push(prev_trig);
                        orig_keys.extend_from_slice(&self.word_buf);
                        if !self.fix_typo(
                            backend,
                            &td,
                            del_len,
                            new_keys.clone(),
                            orig_keys,
                            None,
                            None,
                            "Idle space-shift fix",
                            "idle_typo_fix",
                            cur_timing_json.clone(),
                        ) {
                            return;
                        }
                        let _ = self.prev_words.pop_back();
                        self.prev_word_timing = None;
                        self.word_timing_buf.clear();
                        if let Some((fixed_prev, fixed_cur)) = td.to_text.split_once(' ') {
                            self.prev_word_entry = string_to_keystrokes(fixed_prev, cur_layout)
                                .map(|pk| (pk, prev_trig, cur_layout));
                            if let Some(ck) = string_to_keystrokes(fixed_cur, cur_layout) {
                                self.word_buf = ck;
                            }
                            self.push_prev_word(fixed_prev.to_string());
                        } else {
                            self.prev_word_entry = None;
                            self.word_buf = new_keys;
                        }
                        self.prev_ambig_words.clear();
                        return;
                    }
                }
            }
        }
        // Guard idle minor-typo fixes against racing with mid-word pauses on short fragments
        // (`< 4` chars) or valid prefixes of longer words.
        if self.word_buf.len() >= 4 && !self.detector.is_common_prefix(&self.word_buf, cur_layout) {
            if let Some(td) = self.detector.suggest_minor_typo_timed(
                &self.word_buf,
                cur_layout,
                &prev_vec,
                cur_timing.as_ref(),
            ) {
                if let Some(new_keys) = self.typo_keys(&td) {
                    let old_len = self.word_buf.len();
                    let orig_keys = self.word_buf.clone();
                    if !self.fix_typo(
                        backend,
                        &td,
                        old_len,
                        new_keys.clone(),
                        orig_keys,
                        None,
                        None,
                        "Idle typo fix",
                        "idle_typo_fix",
                        cur_timing_json.clone(),
                    ) {
                        return;
                    }
                    self.word_buf = new_keys;
                    self.word_timing_buf.clear();
                    return;
                }
            }
        }

        let Some((prev_keys, prev_trig, prev_lay)) = self.prev_word_entry.clone() else {
            return;
        };
        if prev_lay != cur_layout || prev_trig.code != KEY_SPACE {
            return;
        }
        let prev_ctx = &prev_vec[..prev_vec.len().saturating_sub(1)];
        let Some((td, replaces_prev)) = self.detector.suggest_context_typo_timed(
            &prev_keys,
            &self.word_buf,
            cur_layout,
            prev_ctx,
            prev_timing.as_ref(),
            cur_timing.as_ref(),
        ) else {
            return;
        };
        let Some(new_keys) = self.typo_keys(&td) else {
            return;
        };
        let del_len = self.word_buf.len() + if replaces_prev { prev_keys.len() + 1 } else { 0 };
        let mut orig_keys = Vec::with_capacity(del_len);
        if replaces_prev {
            orig_keys.extend_from_slice(&prev_keys);
            orig_keys.push(prev_trig);
        }
        orig_keys.extend_from_slice(&self.word_buf);
        if !self.fix_typo(
            backend,
            &td,
            del_len,
            new_keys.clone(),
            orig_keys,
            None,
            None,
            "Idle context typo fix",
            "idle_typo_fix",
            cur_timing_json,
        ) {
            return;
        }
        self.word_timing_buf.clear();
        if !replaces_prev {
            self.word_buf = new_keys;
        } else if let Some((fixed_prev, fixed_cur)) = td.to_text.split_once(' ') {
            if let Some(pk) = string_to_keystrokes(fixed_prev, cur_layout) {
                self.prev_word_entry = Some((pk, prev_trig, cur_layout));
            }
            self.prev_word_timing = None;
            if let Some(ck) = string_to_keystrokes(fixed_cur, cur_layout) {
                self.word_buf = ck;
            }
            let _ = self.prev_words.pop_back();
            self.push_prev_word(fixed_prev.to_string());
        }
    }

    fn build_report_state(&self, cur_layout: Layout) -> serde_json::Value {
        let mut word_buf_rendered = serde_json::Map::new();
        if !self.word_buf.is_empty() {
            word_buf_rendered.insert(
                cur_layout.as_str().to_string(),
                serde_json::json!(render_keystrokes(&self.word_buf, cur_layout)),
            );
        }
        serde_json::json!({
            "enabled": self.enabled,
            "minor_typo_correction": self.config.minor_typo_correction,
            "layout": cur_layout.as_str(),
            "version": VERSION,
            "word_buf_rendered": word_buf_rendered,
        })
    }

    fn capture_issue_report<B: PlatformBackend>(
        &mut self,
        source: &str,
        note: &str,
        strip_key: Option<u16>,
        backend: &mut B,
    ) {
        self.edit_report_armed_at = None;
        if !self.enabled {
            return;
        }
        let cur_layout = backend.current_layout();
        let state = self.build_report_state(cur_layout);
        let snap = self.flight_recorder.build_snapshot(
            source,
            note,
            Some(cur_layout.as_str()),
            state,
            strip_key,
            6,
            None,
        );
        #[cfg(test)]
        {
            let _ = snap;
            self.captured_reports.push(source.to_string());
            self.pending_tray_shake = true;
        }
        #[cfg(not(test))]
        match append_report(&snap, None) {
            Ok(saved) => {
                let rid = saved["id"].as_u64().unwrap_or(0);
                let summary = saved["summary"].as_str().unwrap_or("");
                eprintln!("[INFO] Captured issue report #{rid} ({source}): {summary}");
                // Shake the taskbar icon instead of firing a desktop toast (works even in DND/fullscreen)
                self.pending_tray_shake = true;
                if self.config.reporting_enabled {
                    let prep = prepare_report_upload(
                        &saved,
                        true,
                        &self.config.report_endpoint,
                        Some(VERSION),
                        None,
                    );
                    if prep.should_upload {
                        if let Some(payload) = prep.payload {
                            submit_report_async(payload, prep.endpoint, 5.0, None);
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[WARN] Failed to save issue report: {e}");
            }
        }
    }

    fn is_arrow_key(code: u16) -> bool {
        matches!(
            code,
            crate::keycodes::KEY_LEFT
                | crate::keycodes::KEY_RIGHT
                | crate::keycodes::KEY_UP
                | crate::keycodes::KEY_DOWN
        )
    }

    fn is_edit_report_mods(&self) -> bool {
        self.held_mods.is_empty()
            || self
                .held_mods
                .iter()
                .all(|&m| crate::keycodes::is_ctrl_key(m))
            || (cfg!(target_os = "macos")
                && self.held_mods.iter().all(|&m| {
                    matches!(
                        m,
                        crate::keycodes::KEY_LEFTALT | crate::keycodes::KEY_RIGHTALT
                    )
                }))
    }

    fn update_edit_report_arm<B: PlatformBackend>(&mut self, code: u16, backend: &mut B) {
        if !self.enabled || !self.config.auto_report_on_edit {
            self.edit_report_armed_at = None;
            return;
        }
        if Self::is_arrow_key(code) && self.is_edit_report_mods() {
            self.edit_report_armed_at = Some(Instant::now());
        } else if matches!(code, KEY_BACKSPACE | crate::keycodes::KEY_DELETE)
            && self.is_edit_report_mods()
        {
            if let Some(armed_t) = self.edit_report_armed_at.take() {
                if armed_t.elapsed() <= Duration::from_secs(6)
                    && self
                        .last_auto_report_at
                        .map_or(true, |t| t.elapsed() >= Duration::from_secs(15))
                {
                    self.last_auto_report_at = Some(Instant::now());
                    self.capture_issue_report("Auto (arrow-key edit)", "", None, backend);
                }
            }
        } else {
            self.edit_report_armed_at = None;
        }
    }

    fn handle_event<B: PlatformBackend>(&mut self, ev: KeyEvent, backend: &mut B) {
        if self.check_secure_input() {
            backend.forward_raw(ev.code, ev.value);
            return;
        }
        self.handle_key(ev, backend);
        if ev.value == 1 && is_enter_key(ev.code) {
            backend.release_trigger();
        }
    }

    fn handle_key<B: PlatformBackend>(&mut self, ev: KeyEvent, backend: &mut B) {
        if self.check_secure_input() {
            backend.forward_raw(ev.code, ev.value);
            return;
        }
        let code = ev.code;
        let val = ev.value;

        // Record into rolling in-memory flight recorder with live active layout & held modifiers
        if self.enabled {
            let cur_layout_for_rec = backend.current_layout();
            let rec_shift = if is_shift_key(code) {
                val != 0
            } else {
                self.held_shift
            };
            let mut rec_mods: Vec<u16> = self.held_mods.iter().copied().collect();
            if is_non_shift_modifier(code) {
                if val != 0 {
                    if !rec_mods.contains(&code) {
                        rec_mods.push(code);
                    }
                } else {
                    rec_mods.retain(|&m| m != code);
                }
            }
            self.flight_recorder.record_event(
                code,
                val,
                Some(cur_layout_for_rec.as_str()),
                rec_shift,
                &rec_mods,
                None,
                crate::keycodes::is_mouse_button(code),
                "",
            );
        }

        // Attach causal keyup timestamps to matching open keys in `word_timing_buf` before early returns.
        if val == 0 && ev.timestamp_us > 0 {
            for tk in self.word_timing_buf.iter_mut().rev() {
                if tk.code == code && tk.up_us.is_none() {
                    tk.up_us = Some(ev.timestamp_us);
                    break;
                }
            }
        }

        let toggled = self.toggle_hotkey.on_event(&self.config.toggle_hotkey, code, val);
        if toggled {
            self.apply_command("toggle");
            let state_label = if self.enabled { "Active" } else { "Paused" };
            eprintln!("[INFO] Toggle hotkey -> {state_label}");
            backend.notify("retype", state_label);
        }
        if !self.enabled {
            self.report_hotkey.reset();
        } else if !toggled && self.report_hotkey.on_event(&self.config.report_hotkey, code, val) {
            let label = crate::tray::toggle_hotkey_label(&self.config.report_hotkey).to_owned();
            self.capture_issue_report(&label, "", Some(code), backend);
        }

        let undo_key = hotkey_key_code(&self.config.undo_hotkey);
        let altgr_synthetic_lctrl = undo_key == Some(KEY_RIGHTALT) && code == KEY_LEFTCTRL;
        if val != 0 && Some(code) != undo_key && !altgr_synthetic_lctrl {
            self.last_replacement = None;
        } else if altgr_synthetic_lctrl && val != 1 && !self.held_mods.contains(&KEY_RIGHTALT) {
            self.last_replacement = None;
        }
        if !self.enabled {
            self.last_replacement = None;
            self.undo_hotkey.reset();
        } else if self.undo_hotkey.on_event(&self.config.undo_hotkey, code, val) {
            // Update modifier state and release the hotkey key before applying the undo edit
            // so the OS never sees the undo modifier held while backspaces/keys are injected.
            if is_shift_key(code) {
                self.held_shift = val != 0;
            } else if is_non_shift_modifier(code) {
                if val != 0 {
                    self.held_mods.insert(code);
                } else {
                    self.held_mods.remove(&code);
                    if matches!(
                        code,
                        crate::keycodes::KEY_LEFTMETA
                            | crate::keycodes::KEY_RIGHTMETA
                            | crate::keycodes::KEY_LEFTALT
                            | crate::keycodes::KEY_RIGHTALT
                    ) {
                        backend.invalidate_layout_cache();
                    }
                }
                self.held_non_shift_mod = !self.held_mods.is_empty();
                if !self.held_non_shift_mod {
                    self.ctrl_had_partial_word = false;
                }
            }
            backend.forward_raw(code, val);
            let did_undo = self.try_undo_last_replacement(backend);
            if did_undo {
                self.edit_report_armed_at = None;
            } else if is_non_shift_modifier(code) {
                self.clear_word();
            }
            return;
        }

        if is_shift_key(code) {
            self.held_shift = val != 0;
            // Late-shift symbol fix: Shift pressed within 35ms after unshifted symbol (e.g. '/' -> '?')
            if val == 1 && self.enabled {
                if let Some((sym_code, sym_t)) = self.last_unshifted_sym.take() {
                    if sym_t.elapsed() <= Duration::from_millis(35) {
                        let cur_layout = backend.current_layout();
                        if let Some((lo, hi)) = map_key(sym_code, cur_layout) {
                            if !lo.is_alphabetic() && !hi.is_alphabetic() && lo != hi {
                                let edit = Edit {
                                    backspaces: 1,
                                    keys: vec![KeyStroke::new(sym_code, true)],
                                    trigger: None,
                                    switch_to: None,
                                };
                                // Nothing to release or settle here, so not `apply_edit`.
                                let fixed = if backend.supports_batch_replace() {
                                    replace_while_held(backend, &edit, 0.0)
                                } else {
                                    backend.send_backspaces(edit.backspaces);
                                    backend.send_keystrokes(&edit.keys);
                                    true
                                };
                                if fixed {
                                    self.last_replacement = None;
                                    if let Some(last) = self.word_buf.last_mut() {
                                        if last.code == sym_code && !last.shift {
                                            last.shift = true;
                                        }
                                    }
                                    self.record_switch("typo_fix", cur_layout, cur_layout, &lo.to_string(), &hi.to_string(), "typo:late-shift", None);
                                    eprintln!("[INFO] Late-shift symbol fix [{}]: {:?} -> {:?}", cur_layout.as_str(), lo, hi);
                                }
                            }
                        }
                    }
                }
            }
            backend.forward_raw(code, val);
            return;
        }
        if is_non_shift_modifier(code) {
            if val != 0 {
                if crate::keycodes::is_ctrl_key(code) && self.held_mods.is_empty() {
                    self.ctrl_had_partial_word = !self.word_buf.is_empty();
                }
                self.held_mods.insert(code);
            } else {
                self.held_mods.remove(&code);
                if matches!(
                    code,
                    crate::keycodes::KEY_LEFTMETA
                        | crate::keycodes::KEY_RIGHTMETA
                        | crate::keycodes::KEY_LEFTALT
                        | crate::keycodes::KEY_RIGHTALT
                ) {
                    backend.invalidate_layout_cache();
                }
            }
            self.held_non_shift_mod = !self.held_mods.is_empty();
            if !self.held_non_shift_mod {
                self.ctrl_had_partial_word = false;
            }
            self.clear_word();
            backend.forward_raw(code, val);
            return;
        }

        if val == 1 {
            self.update_edit_report_arm(code, backend);
        }

        // Track Ctrl+A so a following Backspace/Delete clears the selection without poisoning the next word
        if val == 1
            && code == crate::keycodes::KEY_A
            && self.held_mods.iter().any(|&m| crate::keycodes::is_ctrl_key(m))
        {
            self.just_selected_all = true;
        }

        // Pure in-field Ctrl editing/clipboard shortcuts (Ctrl+A/C/V/Z/Y/E without Shift/Alt/Meta)
        // work natively in Hebrew across modern apps and never need a layout switch.
        let is_pure_ctrl_edit_shortcut = !self.held_shift
            && !self.held_mods.is_empty()
            && self.held_mods.iter().all(|&m| crate::keycodes::is_ctrl_key(m))
            && matches!(
                code,
                crate::keycodes::KEY_A
                    | crate::keycodes::KEY_C
                    | crate::keycodes::KEY_V
                    | crate::keycodes::KEY_Z
                    | crate::keycodes::KEY_Y
                    | crate::keycodes::KEY_E
            );

        // Any non-shift modifier chord (Ctrl+Backspace, Ctrl+V, Ctrl+Z, Alt+Tab, etc.)
        // invalidates previous-word tracking so follow-up words never over-backspace
        // a deleted or out-of-position word (e.g. `solution fro <Ctrl+BS>that `).
        // Pure Ctrl+Backspace only deletes the current/previous word, so preserve the earlier
        // sentence context in `prev_words` (e.g. `were not really using en<Ctrl+BS>nmue`).
        if val == 1 && self.held_non_shift_mod {
            let is_pure_ctrl_bs = !self.held_shift
                && code == KEY_BACKSPACE
                && !self.held_mods.is_empty()
                && self.held_mods.iter().all(|&m| crate::keycodes::is_ctrl_key(m));
            let may_change_layout = self.held_mods.iter().any(|&m| {
                matches!(
                    m,
                    crate::keycodes::KEY_LEFTMETA
                        | crate::keycodes::KEY_RIGHTMETA
                        | crate::keycodes::KEY_LEFTALT
                        | crate::keycodes::KEY_RIGHTALT
                )
            }) || (code == crate::keycodes::KEY_W
                && self.held_mods.iter().any(|&m| crate::keycodes::is_ctrl_key(m)));
            if may_change_layout {
                backend.invalidate_layout_cache();
            }
            self.clear_word();
            self.clean_bs_grace = 0;
            self.prev_word_entry = None;
            self.prev_word_timing = None;
            self.last_trigger_down_us = None;
            self.prev_ambig_words.clear();
            if is_pure_ctrl_bs {
                if self.ctrl_had_partial_word {
                    self.ctrl_had_partial_word = false;
                } else {
                    let _ = self.prev_words.pop_back();
                    self.line_words_from_start =
                        self.line_words_from_start.map(|n| n.saturating_sub(1));
                }
            } else {
                self.ctrl_had_partial_word = false;
                self.prev_words.clear();
                self.line_words_from_start = None;
            }
        }

        // Keyboard shortcut auto-switch in Hebrew: chord/Alt shortcuts (e.g. Ctrl+x l, Alt+<letter>) -> switch to US.
        // Not on Windows/macOS: the app already has the key, and its shortcuts work in any layout.
        if val == 1
            && self.enabled
            && !backend.supports_batch_replace()
            && self.config.switch_on_shortcut
            && self.held_non_shift_mod
            && !is_pure_ctrl_edit_shortcut
            && self.held_mods.iter().any(|&m| is_shortcut_switch_modifier(m))
            && !self.held_mods.iter().any(|&m| is_shortcut_exclude_modifier(m))
        {
            let cur_layout = backend.current_layout();
            if cur_layout != Layout::Us && is_layout_sensitive_key(code, cur_layout, Layout::Us) {
                let released = backend.release_all_held();
                let mods_to_restore: Vec<u16> = released
                    .into_iter()
                    .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                    .collect();
                if backend.switch_layout(Layout::Us, self.config.switch_timeout_ms) {
                    eprintln!(
                        "[INFO] Shortcut switch [{} -> us]: key={code}",
                        cur_layout.as_str()
                    );
                }
                for &m in &mods_to_restore {
                    backend.forward_raw(m, 1);
                }
                if !mods_to_restore.is_empty() {
                    thread::sleep(Duration::from_secs_f64(
                        (self.config.key_delay_ms / 1000.0).max(0.002),
                    ));
                }
            }
            backend.forward_raw(code, val);
            return;
        }

        if val != 1 || !self.enabled || self.held_non_shift_mod {
            backend.forward_raw(code, val);
            return;
        }

        if code == KEY_BACKSPACE {
            if let Some((ref from_w, ref to_w, t)) = self.last_typo_fix {
                if t.elapsed() <= Duration::from_secs(4) {
                    self.typo_bs_count = self.typo_bs_count.saturating_add(1);
                    if self.typo_bs_count >= 2 {
                        self.suppressed_typos.insert((from_w.clone(), to_w.clone()));
                        self.last_typo_fix = None;
                        self.typo_bs_count = 0;
                    }
                } else {
                    self.last_typo_fix = None;
                    self.typo_bs_count = 0;
                }
            }
            self.word_timing_buf.pop();
            if self.word_buf.pop().is_none() {
                if self.just_selected_all {
                    self.just_selected_all = false;
                    self.buf_poisoned = false;
                    self.poison_undo_rem = None;
                    self.line_words_from_start = Some(0);
                    self.clean_bs_grace = u8::MAX;
                    self.prev_words.clear();
                    self.prev_word_entry = None;
                    self.prev_word_timing = None;
                    self.prev_ambig_words.clear();
                } else if let Some(rem) = self.poison_undo_rem {
                    if rem <= 1 {
                        // Finished erasing the exact just-typed `prev_word + space`: back at a clean boundary.
                        self.poison_undo_rem = None;
                        self.buf_poisoned = false;
                        self.prev_word_entry = None;
                        self.prev_word_timing = None;
                        self.prev_ambig_words.clear();
                        let _ = self.prev_words.pop_back();
                        self.line_words_from_start =
                            self.line_words_from_start.map(|n| n.saturating_sub(1));
                        if self.line_words_from_start == Some(0) {
                            self.clean_bs_grace = 2;
                        }
                    } else {
                        self.poison_undo_rem = Some(rem - 1);
                        self.buf_poisoned = true;
                    }
                } else if !self.buf_poisoned && self.clean_bs_grace > 0 {
                    // Absorb extra Backspaces right after erasing back to an empty line/field start
                    // without re-poisoning the next word.
                    self.clean_bs_grace = self.clean_bs_grace.saturating_sub(1);
                } else {
                    if !self.buf_poisoned {
                        if let (Some((ref pk, ptrig, _)), Some(sp_t)) =
                            (&self.prev_word_entry, self.last_space_at)
                        {
                            if ptrig.code == KEY_SPACE
                                && !pk.is_empty()
                                && sp_t.elapsed() <= Duration::from_millis(2500)
                            {
                                self.poison_undo_rem = Some(pk.len());
                            }
                        }
                    }
                    self.buf_poisoned = true;
                }
            }
            backend.forward_raw(code, val);
            return;
        }

        // Double-space fix: suppress accidental double space within 350ms after a word
        if code == KEY_SPACE && !self.held_shift && self.word_buf.is_empty() && !self.buf_poisoned {
            if let Some(prev_sp) = self.last_space_at {
                if prev_sp.elapsed() <= Duration::from_millis(350) {
                    self.last_space_at = None;
                    eprintln!("[INFO] Double-space fix: '  ' -> ' '");
                    return;
                }
            }
        }

        if is_universal_trigger(code, self.held_shift) || is_enter_key(code) {
            self.clean_bs_grace = 0;
            let is_enter = is_enter_key(code);
            if is_enter {
                self.line_words_from_start = Some(0);
                if self.word_buf.is_empty() {
                    self.prev_word_entry = None;
                    self.prev_word_timing = None;
                    self.prev_ambig_words.clear();
                }
            } else if !self.word_buf.is_empty() {
                self.line_words_from_start =
                    self.line_words_from_start.map(|n| n.saturating_add(1));
            }
            let trigger_ks = KeyStroke::new(code, self.held_shift);
            // A withheld Enter follows the fix by itself. One the app already has may have sent
            // the text, so the word is left alone.
            let withheld = is_enter && backend.trigger_withheld();
            let fixable = withheld || !(is_enter && backend.supports_batch_replace());
            let edit_trigger = (!withheld).then_some(trigger_ks);
            if code == KEY_SPACE && !self.held_shift {
                self.last_space_at = Some(Instant::now());
            } else {
                self.last_space_at = None;
            }
            let trigger_us = (ev.timestamp_us > 0).then_some(ev.timestamp_us);
            let cur_timing = self.build_word_timing(trigger_us);
            let cur_timing_json = cur_timing.as_ref().and_then(|wt| wt.to_report_timing());
            if let Some(tus) = trigger_us {
                self.last_trigger_down_us = Some(tus);
            }
            if !self.word_buf.is_empty()
                && (!self.buf_poisoned || self.word_buf.len() >= 4)
            {
                let cur_layout = backend.current_layout();
                let ctx_words = self.context_word_count(cur_layout);
                let switch_suppressed =
                    self.undo_suppressed_word || self.is_cur_word_switch_suppressed(cur_layout);
                let switch_dec = (fixable && !switch_suppressed)
                    .then(|| {
                        self.detector.detect_switch(
                            &self.word_buf,
                            cur_layout,
                            &self.enabled_layouts,
                            ctx_words,
                        )
                    })
                    .flatten()
                    .filter(|dec| !self.is_switch_suppressed(dec))
                    .filter(|dec| {
                        if !self.buf_poisoned {
                            return true;
                        }
                        // After an empty-buffer Backspace (e.g. mashing BS at start of line),
                        // still rescue high-confidence 4+ char wrong-layout words (`שכאקר` -> `after`)
                        // without touching real words or typo-correction paths.
                        if dec.from_layout == dec.to_layout {
                            return false;
                        }
                        let from_low = dec.from_text.to_lowercase();
                        let to_low = dec.to_text.to_lowercase();
                        self.detector.wf(dec.from_layout).zipf(&from_low) == 0.0
                            && self.detector.wf(dec.to_layout).zipf(&to_low) >= 4.0
                    });
                if let Some(dec) = switch_dec {
                    if self.switch_word(
                        backend,
                        &dec,
                        edit_trigger,
                        Some(trigger_ks),
                        "Auto-switch",
                        "switch",
                    ) {
                        self.update_prev_word_entry(&dec.to_text, trigger_ks, dec.to_layout);
                        self.prev_word_timing = None;
                        self.push_prev_word(dec.to_text);
                        self.clear_word();
                    } else {
                        self.forget_recent_words();
                    }
                    return;
                }

                if !self.buf_poisoned
                    && !switch_suppressed
                    && self.config.minor_typo_correction
                    && fixable
                {
                    let prev_vec: Vec<String> = self.prev_words.iter().cloned().collect();
                    let prev_timing = self.prev_word_timing.clone();

                    // 1) Space-shift & accidental-space merge across (prev_word, cur_word)
                    //    (e.g. `i f -> if`, `t hing -> thing`, `th ecat -> the cat`, `that 's -> that's`, `can t -> can't`)
                    if let Some((prev_keys, prev_trig, prev_lay)) = self.prev_word_entry.clone() {
                        if prev_lay == cur_layout && prev_trig.code == KEY_SPACE {
                            let prev_ctx = if prev_vec.len() > 1 {
                                &prev_vec[..prev_vec.len() - 1]
                            } else {
                                &[]
                            };
                            if let Some(td) = self.find_space_pair_fix(
                                &prev_keys,
                                cur_layout,
                                prev_ctx,
                                prev_timing.as_ref(),
                                cur_timing.as_ref(),
                            ) {
                                if let Some(new_keys) = self.typo_keys(&td) {
                                    let del_len = prev_keys.len() + 1 + self.word_buf.len();
                                    let mut orig_keys = Vec::with_capacity(del_len);
                                    orig_keys.extend_from_slice(&prev_keys);
                                    orig_keys.push(prev_trig);
                                    orig_keys.extend_from_slice(&self.word_buf);
                                    if self.fix_typo(
                                        backend,
                                        &td,
                                        del_len,
                                        new_keys,
                                        orig_keys,
                                        edit_trigger,
                                        Some(trigger_ks),
                                        "Space-shift fix",
                                        "typo_fix",
                                        cur_timing_json.clone(),
                                    ) {
                                        let _ = self.prev_words.pop_back();
                                        let replaced_count = td.to_text.split_whitespace().count();
                                        for tok in td.to_text.split_whitespace() {
                                            self.push_prev_word(tok.to_string());
                                        }
                                        if !is_enter && replaced_count == 1 {
                                            self.line_words_from_start = self
                                                .line_words_from_start
                                                .map(|n| n.saturating_sub(1));
                                        }
                                    }
                                    self.forget_recent_words();
                                    return;
                                }
                            }

                            // 2) Contextual real-word / lookahead / trigram typo fix (e.g. `where ware you -> where are you`)
                            if let Some((td, replaces_prev)) = self.detector.suggest_context_typo_timed(
                                &prev_keys,
                                &self.word_buf,
                                cur_layout,
                                prev_ctx,
                                prev_timing.as_ref(),
                                cur_timing.as_ref(),
                            ) {
                                if let Some(new_keys) = self.typo_keys(&td) {
                                    let del_len = self.word_buf.len()
                                        + if replaces_prev { prev_keys.len() + 1 } else { 0 };
                                    let mut orig_keys = Vec::with_capacity(del_len);
                                    if replaces_prev {
                                        orig_keys.extend_from_slice(&prev_keys);
                                        orig_keys.push(prev_trig);
                                    }
                                    orig_keys.extend_from_slice(&self.word_buf);
                                    if !self.fix_typo(
                                        backend,
                                        &td,
                                        del_len,
                                        new_keys,
                                        orig_keys,
                                        edit_trigger,
                                        Some(trigger_ks),
                                        "Context typo fix",
                                        "typo_fix",
                                        cur_timing_json.clone(),
                                    ) {
                                        self.forget_recent_words();
                                        return;
                                    }
                                    self.prev_ambig_words.clear();
                                    self.update_prev_word_entry(&td.to_text, trigger_ks, cur_layout);
                                    self.prev_word_timing = None;
                                    if replaces_prev {
                                        let _ = self.prev_words.pop_back();
                                        let replaced_count = td.to_text.split_whitespace().count();
                                        for tok in td.to_text.split_whitespace() {
                                            self.push_prev_word(tok.to_string());
                                        }
                                        if !is_enter && replaced_count == 1 {
                                            self.line_words_from_start = self
                                                .line_words_from_start
                                                .map(|n| n.saturating_sub(1));
                                        }
                                    } else {
                                        self.push_prev_word(td.to_text);
                                    }
                                    self.clear_word();
                                    return;
                                }
                            }
                        }
                    }
                    let typo = self
                        .detector
                        .suggest_minor_typo_timed(
                            &self.word_buf,
                            cur_layout,
                            &prev_vec,
                            cur_timing.as_ref(),
                        )
                        .or_else(|| {
                            self.detector.suggest_missing_space_typo_timed(
                                &self.word_buf,
                                cur_layout,
                                &prev_vec,
                                cur_timing.as_ref(),
                            )
                        });
                    if let Some(td) = typo {
                        if let Some(new_keys) = self.typo_keys(&td) {
                            let old_len = self.word_buf.len();
                            let orig_keys = self.word_buf.clone();
                            if self.fix_typo(
                                backend,
                                &td,
                                old_len,
                                new_keys,
                                orig_keys,
                                edit_trigger,
                                Some(trigger_ks),
                                "Minor typo fix",
                                "typo_fix",
                                cur_timing_json.clone(),
                            ) {
                                self.prev_ambig_words.clear();
                                self.update_prev_word_entry(&td.to_text, trigger_ks, cur_layout);
                                self.prev_word_timing = None;
                                let split_count = td.to_text.split_whitespace().count();
                                for tok in td.to_text.split_whitespace() {
                                    self.push_prev_word(tok.to_string());
                                }
                                if !is_enter && split_count > 1 {
                                    self.line_words_from_start = self
                                        .line_words_from_start
                                        .map(|n| n.saturating_add(split_count - 1));
                                }
                                self.clear_word();
                            } else {
                                self.forget_recent_words();
                            }
                            return;
                        }
                    }
                }

                if !self.buf_poisoned {
                    // Update rolling user speed baseline on clean completed words.
                    if let Some(ref wt) = cur_timing {
                        self.user_speed.observe_word(&wt.keys);
                    }

                    // Track previous word for space-shift & contextual lookahead/trigram fixes
                    if code == KEY_SPACE {
                        self.prev_word_entry = Some((self.word_buf.clone(), trigger_ks, cur_layout));
                        self.prev_word_timing = cur_timing;
                    } else {
                        self.prev_word_entry = None;
                        self.prev_word_timing = None;
                    }

                    // Track up to 2 recent words (len <= 20) for retroactive prefix back-correction
                    if code == KEY_SPACE && !self.word_buf.is_empty() && self.word_buf.len() <= 20 {
                        if self.prev_ambig_words.len() >= 2 {
                            self.prev_ambig_words.pop_front();
                        }
                        self.prev_ambig_words.push_back((self.word_buf.clone(), trigger_ks, cur_layout));
                    } else {
                        self.prev_ambig_words.clear();
                    }

                    let rendered = render_keystrokes(&self.word_buf, cur_layout);
                    if !rendered.is_empty() {
                        self.flight_recorder.record_decision(
                            "keep",
                            cur_layout.as_str(),
                            cur_layout.as_str(),
                            &rendered,
                            &rendered,
                            "ok",
                            ctx_words,
                            None,
                            Some(trigger_ks),
                            None,
                            cur_timing_json,
                            None,
                        );
                    }
                    self.push_prev_word(rendered);
                }
            }
            self.clear_word();
            backend.forward_raw(code, val);
            return;
        }

        if is_reset_key(code) {
            self.clear_word();
            self.line_words_from_start = None;
            self.clean_bs_grace = 0;
            self.prev_words.clear();
            self.prev_word_entry = None;
            self.prev_word_timing = None;
            self.last_trigger_down_us = None;
            self.prev_ambig_words.clear();
            self.last_space_at = None;
            backend.forward_raw(code, val);
            return;
        }

        if is_printable_key(code) {
            if !self.word_buf.is_empty()
                && self.last_key_at.is_some_and(|t| t.elapsed() >= STALE_WORD_GAP)
            {
                self.forget_recent_words();
                self.line_words_from_start = None;
            }
            self.just_selected_all = false;
            self.poison_undo_rem = None;
            self.clean_bs_grace = 0;
            self.last_space_at = None;
            if !self.held_shift {
                self.last_unshifted_sym = Some((code, Instant::now()));
            } else {
                self.last_unshifted_sym = None;
            }
            backend.forward_raw(code, val);
            // Populate `prev_dt_after_space_ms` on the first printable key of the next word
            // (used strictly for 2-word boundary lookahead, never single-word classification).
            if self.word_buf.is_empty() && ev.timestamp_us > 0 {
                if let Some(ref mut prev_wt) = self.prev_word_timing {
                    if let Some(prev_trig_us) = prev_wt.trigger_down_us {
                        if ev.timestamp_us >= prev_trig_us {
                            prev_wt.prev_dt_after_space_ms =
                                Some((ev.timestamp_us - prev_trig_us) as f32 / 1000.0);
                        }
                    }
                }
            }
            self.word_buf.push(KeyStroke::new(code, self.held_shift));
            self.word_timing_buf
                .push(TimedKey::new(code, self.held_shift, ev.timestamp_us));
            if !self.buf_poisoned {
                self.last_key_at = Some(Instant::now());
                self.idle_corrected = false;

                if self.config.mid_word_switch
                    && !self.mid_switched
                    && !self.undo_suppressed_word
                    && self.word_buf.len() >= 4
                {
                    let cur_layout = backend.current_layout();
                    if !self.is_cur_word_switch_suppressed(cur_layout) {
                        let ctx_words = self.context_word_count(cur_layout);
                        if let Some(dec) = self.detector.detect_prefix(
                            &self.word_buf,
                            cur_layout,
                            &self.enabled_layouts,
                            ctx_words,
                        ) {
                            if !self.is_switch_suppressed(&dec) {
                                // One attempt per word: if it can't be applied, the word boundary retries.
                                self.mid_switched = true;
                                self.switch_word(
                                    backend,
                                    &dec,
                                    None,
                                    None,
                                    "Mid-word switch",
                                    "mid_word_switch",
                                );
                            }
                        }
                    }
                }
            }
            return;
        }

        backend.forward_raw(code, val);
    }

    fn build_status_json(&self, current_layout: Layout, keyboards: &[String]) -> serde_json::Value {
        let st = self.usage_state.lock().unwrap();
        let latest = st.latest_known_version.clone();
        let url = if st.latest_download_url.is_empty() {
            DEFAULT_DOWNLOAD_URL.to_string()
        } else {
            st.latest_download_url.clone()
        };
        let upd_avail = !latest.is_empty() && is_newer_version(&latest, Some(VERSION));
        let active_layouts: Vec<&'static str> =
            self.enabled_layouts.iter().map(|l| l.as_str()).collect();
        serde_json::json!({
            "version": VERSION,
            "running": self.running.load(Ordering::SeqCst),
            "enabled": self.enabled,
            "layout_switching": self.config.layout_switching,
            "minor_typo_correction": self.config.minor_typo_correction,
            "toggle_hotkey": self.config.toggle_hotkey,
            "report_hotkey": self.config.report_hotkey,
            "undo_hotkey": self.config.undo_hotkey,
            "check_updates": self.config.check_updates,
            "update_available": upd_avail,
            "latest_version": latest,
            "latest_download_url": url,
            "pid": std::process::id(),
            "uptime_s": self.started_at.elapsed().as_secs(),
            "current_layout": current_layout.as_str(),
            "gnome_sources": active_layouts,
            "layouts": active_layouts,
            "switch_method": "native",
            "mode": "passthrough-rust",
            "model": self.detector.model_info(),
            "keyboards": keyboards,
            "switch_count": self.switch_count,
            "correction_count": st.correction_count,
            "typo_count": st.typo_count,
            "layout_count": st.layout_count,
            "recent_switches": self.recent_switches,
        })
    }

    pub fn sync_os_layouts(&mut self, os_sources: Vec<Layout>) {
        if os_sources == self.os_sources {
            return;
        }
        self.os_sources = os_sources;
        let layouts = resolve_effective_layouts(&self.config, &self.os_sources, self.detector.has_ru());
        if layouts != self.enabled_layouts {
            self.enabled_layouts = layouts;
            self.clear_word();
            self.last_replacement = None;
            self.prev_ambig_words.clear();
            self.prev_word_entry = None;
        }
    }

    fn apply_command(&mut self, raw: &str) {
        match raw.trim() {
            "quit" => self.running.store(false, Ordering::SeqCst),
            cmd if self.config.apply_setting(cmd) => {
                let layouts = resolve_effective_layouts(
                    &self.config,
                    &self.os_sources,
                    self.detector.has_ru(),
                );
                if self.enabled != self.config.enabled || layouts != self.enabled_layouts {
                    self.enabled_layouts = layouts;
                    self.enabled = self.config.enabled;
                    self.clear_word();
                    self.last_replacement = None;
                    self.line_words_from_start = None;
                    self.clean_bs_grace = 0;
                    self.prev_ambig_words.clear();
                    self.prev_word_entry = None;
                    self.prev_word_timing = None;
                    self.last_trigger_down_us = None;
                    self.edit_report_armed_at = None;
                }
                if !self.config.auto_report_on_edit {
                    self.edit_report_armed_at = None;
                }
                self.toggle_hotkey.reset();
                self.report_hotkey.reset();
                self.undo_hotkey.reset();
                self.check_updates_enabled
                    .store(self.config.check_updates, Ordering::SeqCst);
                #[cfg(not(test))]
                if self.config.check_updates {
                    self.start_update_checker();
                }
                #[cfg(not(test))]
                if let Err(err) = self.config.save() {
                    eprintln!("[WARN] Could not save config: {err}");
                }
            }
            _ => {}
        }
    }

    #[cfg(unix)]
    fn handle_ipc(&mut self, listener: &std::os::unix::net::UnixListener, current_layout: Layout, keyboards: &[String]) {
        use std::io::Write;
        let Ok((mut conn, _)) = listener.accept() else {
            return;
        };
        let _ = conn.set_read_timeout(Some(Duration::from_millis(150)));
        let _ = conn.set_write_timeout(Some(Duration::from_millis(150)));
        let Ok(raw) = crate::ipc::read_request(&mut conn) else {
            return;
        };
        if raw.is_empty() {
            return;
        }
        self.apply_command(&raw);
        let resp = self.build_status_json(current_layout, keyboards);
        let _ = conn.write_all(format!("{resp}\n").as_bytes());
    }

    #[cfg(target_os = "linux")]
    pub fn run(&mut self) -> io::Result<()> {
        use std::os::fd::AsRawFd;
        use crate::config::control_socket_path;
        use crate::ipc::bind_ipc_listener;
        use crate::linux_io::{
            send_desktop_notification, InputMonitor, LinuxLayoutTracker, VirtualKeyboard,
        };

        struct LinuxBackend {
            vkbd: VirtualKeyboard,
            layout_mgr: LinuxLayoutTracker,
            kb_names: Vec<String>,
            switch_settle_ms: f64,
        }
        impl PlatformBackend for LinuxBackend {
            fn current_layout(&mut self) -> Layout {
                self.layout_mgr.current()
            }
            fn invalidate_layout_cache(&mut self) {
                self.layout_mgr.invalidate();
            }
            fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool {
                self.layout_mgr
                    .switch_to(target, &mut self.vkbd, timeout_ms, self.switch_settle_ms)
            }
            fn forward_raw(&mut self, code: u16, value: i32) {
                self.vkbd.forward_raw(code, value);
            }
            fn release_all_held(&mut self) -> Vec<u16> {
                self.vkbd.release_all_held()
            }
            fn send_backspaces(&mut self, count: usize) {
                self.vkbd.send_backspaces(count);
            }
            fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
                self.vkbd.send_keystrokes(keys);
            }
            fn notify(&self, title: &str, message: &str) {
                send_desktop_notification(title, message);
            }
            fn keyboard_names(&self) -> Vec<String> {
                self.kb_names.clone()
            }
        }

        let listener = bind_ipc_listener()?;
        let vkbd = VirtualKeyboard::new(self.config.key_delay_ms)?;
        let layout_mgr = LinuxLayoutTracker::new();
        self.sync_os_layouts(layout_mgr.installed_sources());
        let mut backend = LinuxBackend {
            vkbd,
            layout_mgr,
            kb_names: Vec::new(),
            switch_settle_ms: self.config.switch_settle_ms,
        };
        self.start_update_checker();

        let mut desktop = Desktop::new(self, backend.current_layout(), true);

        // Refuse to grab keyboards if another remapper (e.g. kanata/xremap/keyd) already
        // exclusively grabbed our own virtual keyboard — otherwise keys loop and typing dies.
        if VirtualKeyboard::is_exclusively_grabbed() {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "Another keyboard remapper grabbed 'retype-virtual-keyboard' (0fac:0104). \
                 Exclude 'retype-virtual-keyboard' (or -0fac:0104) in your remapper config and restart retype.",
            ));
        }

        let mut monitor = InputMonitor::new();
        monitor.scan(true);
        if monitor.devices.is_empty() && !monitor.permission_errors.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("Input permission denied: {}", monitor.permission_errors.join("; ")),
            ));
        }
        backend.kb_names = monitor.devices.iter().map(|d| d.name.clone()).collect();

        eprintln!(
            "[INFO] retype (Rust v{VERSION}) started | layout={} | layout_backend={} | model={} | keyboards={:?}",
            backend.current_layout().as_str(),
            backend.layout_mgr.backend().label(),
            self.detector.model_info(),
            backend.keyboard_names()
        );

        install_signal_handlers();
        let mut last_rescan = Instant::now();
        let mut last_layout_sync = Instant::now();
        while self.running.load(Ordering::SeqCst) && !GLOBAL_STOP.load(Ordering::SeqCst) {
            if last_rescan.elapsed() >= Duration::from_secs(2) {
                last_rescan = Instant::now();
                if monitor.rescan_if_changed(true) > 0
                    || monitor.devices.len() != backend.kb_names.len()
                {
                    backend.kb_names = monitor.devices.iter().map(|d| d.name.clone()).collect();
                }
            }
            if last_layout_sync.elapsed() >= Duration::from_secs(5) {
                last_layout_sync = Instant::now();
                self.sync_os_layouts(backend.layout_mgr.installed_sources());
            }
            let (events, ipc_ready) = monitor.poll_events(Some(listener.as_raw_fd()), 60);
            if events.is_empty() {
                self.try_idle_correction(&mut backend);
            } else {
                for ev in events {
                    self.handle_event(
                        KeyEvent {
                            code: ev.code,
                            value: ev.value,
                            timestamp_us: ev.timestamp_us,
                        },
                        &mut backend,
                    );
                }
            }
            let lay = backend.current_layout();
            if ipc_ready {
                self.handle_ipc(&listener, lay, &backend.keyboard_names());
            }
            desktop.tick(self, lay, true);
        }

        let _ = std::fs::remove_file(control_socket_path());
        eprintln!("[INFO] retype stopped.");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub fn run(&mut self) -> io::Result<()> {
        use crate::ipc::bind_ipc_listener;
        use crate::platform_mac::{
            build_mac_replace_batch, MacInputMonitor, MacLayoutManager, MacVirtualKeyboard,
        };

        struct MacBackend {
            monitor: MacInputMonitor,
            vkbd: MacVirtualKeyboard,
            layout_mgr: MacLayoutManager,
        }
        impl PlatformBackend for MacBackend {
            fn current_layout(&mut self) -> Layout {
                self.layout_mgr.get_current_layout().unwrap_or(Layout::Us)
            }
            fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool {
                if crate::platform_mac::is_secure_input_active() {
                    return false;
                }
                self.layout_mgr.switch_to(target, None, timeout_ms, 12.0)
            }
            fn forward_raw(&mut self, _code: u16, _value: i32) {
                // Passive CGEventTap forwards natively unless held
            }
            fn release_all_held(&mut self) -> Vec<u16> {
                Vec::new()
            }
            fn send_backspaces(&mut self, count: usize) {
                if let Some(batch) = build_mac_replace_batch(count, &[], &[], None) {
                    self.vkbd.post_batch(&batch);
                }
            }
            fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
                if let Some(batch) = build_mac_replace_batch(0, keys, &[], None) {
                    self.vkbd.post_batch(&batch);
                }
            }
            fn supports_batch_replace(&self) -> bool {
                true
            }
            fn begin_hold(&mut self) -> Vec<KeyEvent> {
                let pending = self.monitor.begin_hold();
                pending
                    .iter()
                    .map(|ev| KeyEvent {
                        code: ev.code,
                        value: ev.value,
                        timestamp_us: ev.timestamp_us,
                    })
                    .collect()
            }
            fn end_hold(&mut self) {
                self.monitor.end_hold(&self.vkbd);
            }
            fn trigger_withheld(&mut self) -> bool {
                self.monitor.trigger_withheld()
            }
            fn release_trigger(&mut self) {
                self.monitor.release_trigger(&self.vkbd);
            }
            fn replace_batch(
                &mut self,
                backspaces: usize,
                keys: &[KeyStroke],
                pending: &[KeyEvent],
            ) -> bool {
                self.monitor
                    .replace_batch(&self.vkbd, backspaces, keys, pending.len())
            }
            fn notify(&self, _title: &str, message: &str) {
                eprintln!("[NOTIFY] {message}");
            }
            fn keyboard_names(&self) -> Vec<String> {
                vec!["macOS CGEventTap".to_string()]
            }
        }

        let listener = bind_ipc_listener()?;
        let layout_mgr = MacLayoutManager::new();
        self.sync_os_layouts(layout_mgr.get_sources());
        let mut backend = MacBackend {
            monitor: MacInputMonitor::new(),
            vkbd: MacVirtualKeyboard::new(self.config.key_delay_ms),
            layout_mgr,
        };
        self.start_update_checker();
        install_signal_handlers();

        let initial_layout = backend.current_layout();
        let mut desktop = Desktop::new(self, initial_layout, backend.monitor.has_devices());
        eprintln!("[INFO] retype (Rust v{VERSION}) started on macOS");
        backend.monitor.set_enabled(self.enabled);
        let mut last_layout_sync = Instant::now();
        while self.running.load(Ordering::SeqCst) && !GLOBAL_STOP.load(Ordering::SeqCst) {
            if last_layout_sync.elapsed() >= Duration::from_secs(5) {
                last_layout_sync = Instant::now();
                self.sync_os_layouts(backend.layout_mgr.get_sources());
            }
            // One at a time, so a correction can tell which events are still waiting.
            let mut next = backend.monitor.poll(Duration::from_millis(50));
            if self.check_secure_input() {
                next = None;
            }
            while let Some(ev) = next {
                self.handle_event(
                    KeyEvent {
                        code: ev.code,
                        value: ev.value,
                        timestamp_us: ev.timestamp_us,
                    },
                    &mut backend,
                );
                backend.monitor.set_enabled(self.enabled);
                next = backend.monitor.poll(Duration::ZERO);
                if self.check_secure_input() {
                    next = None;
                }
            }
            let lay = backend.current_layout();
            let kbs = backend.keyboard_names();
            self.handle_ipc(&listener, lay, &kbs);
            desktop.tick(self, lay, backend.monitor.has_devices());
            backend.monitor.set_enabled(self.enabled);
        }
        backend.monitor.close();
        Ok(())
    }

    #[cfg(target_os = "windows")]
    pub fn run(&mut self) -> io::Result<()> {
        use crate::platform_win::{
            WindowsInputMonitor, WindowsLayoutManager, WindowsSingleInstanceLock, WindowsVirtualKeyboard,
            WinKeyEvent,
        };

        struct WinBackend {
            monitor: WindowsInputMonitor,
            vkbd: WindowsVirtualKeyboard,
            layout_mgr: WindowsLayoutManager,
        }
        impl PlatformBackend for WinBackend {
            fn current_layout(&mut self) -> Layout {
                self.layout_mgr.get_current_layout().unwrap_or(Layout::Us)
            }
            fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool {
                self.layout_mgr.switch_to(target, None, timeout_ms, 12.0)
            }
            fn forward_raw(&mut self, _code: u16, _value: i32) {
                // WH_KEYBOARD_LL forwards natively
            }
            fn release_all_held(&mut self) -> Vec<u16> {
                Vec::new()
            }
            fn send_backspaces(&mut self, count: usize) {
                self.vkbd.replace_batch(count, &[], &[]);
            }
            fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
                self.vkbd.replace_batch(0, keys, &[]);
            }
            fn supports_batch_replace(&self) -> bool {
                true
            }
            fn begin_hold(&mut self) -> Vec<KeyEvent> {
                let pending = self.monitor.begin_hold();
                pending
                    .iter()
                    .map(|ev| KeyEvent {
                        code: ev.code,
                        value: ev.value,
                        timestamp_us: ev.timestamp_us,
                    })
                    .collect()
            }
            fn end_hold(&mut self) {
                self.monitor.end_hold();
            }
            fn trigger_withheld(&mut self) -> bool {
                self.monitor.trigger_withheld()
            }
            fn release_trigger(&mut self) {
                self.monitor.release_trigger();
            }
            fn replace_batch(&mut self, backspaces: usize, keys: &[KeyStroke], pending: &[KeyEvent]) -> bool {
                let pending: Vec<_> = pending
                    .iter()
                    .map(|ev| WinKeyEvent {
                        code: ev.code,
                        value: ev.value,
                        timestamp_us: ev.timestamp_us,
                    })
                    .collect();
                let sent = self.monitor.hold_intact() && self.vkbd.replace_batch(backspaces, keys, &pending);
                if sent {
                    self.monitor.discard(pending.len());
                }
                sent
            }
            fn notify(&self, _title: &str, message: &str) {
                eprintln!("[NOTIFY] {message}");
            }
            fn keyboard_names(&self) -> Vec<String> {
                vec!["Windows WH_KEYBOARD_LL".to_string()]
            }
        }

        let _lock = WindowsSingleInstanceLock::acquire(None);
        if _lock.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Retype is already running",
            ));
        }
        let requests = crate::ipc::bind_windows_listener()?;
        let layout_mgr = WindowsLayoutManager::new();
        self.sync_os_layouts(layout_mgr.get_sources());
        let mut backend = WinBackend {
            monitor: WindowsInputMonitor::new(self.config.accept_injected_keys),
            vkbd: WindowsVirtualKeyboard,
            layout_mgr,
        };
        self.start_update_checker();

        let mut desktop = Desktop::new(self, backend.current_layout(), true);
        eprintln!("[INFO] retype (Rust v{VERSION}) started on Windows");
        backend.monitor.set_enabled(self.enabled);
        let mut last_layout_sync = Instant::now();
        while self.running.load(Ordering::SeqCst) {
            if last_layout_sync.elapsed() >= Duration::from_secs(5) {
                last_layout_sync = Instant::now();
                self.sync_os_layouts(backend.layout_mgr.get_sources());
            }
            // One at a time, so a correction can tell which events are still waiting.
            let mut next = backend.monitor.poll(Duration::from_millis(50));
            while let Some(ev) = next {
                self.handle_event(
                    KeyEvent {
                        code: ev.code,
                        value: ev.value,
                        timestamp_us: ev.timestamp_us,
                    },
                    &mut backend,
                );
                backend.monitor.set_enabled(self.enabled);
                next = backend.monitor.poll(Duration::ZERO);
            }
            let layout = backend.current_layout();
            for req in requests.try_iter() {
                self.apply_command(&req.command);
                let _ = req
                    .reply
                    .send(self.build_status_json(layout, &backend.keyboard_names()));
            }
            desktop.tick(self, layout, true);
            backend.monitor.set_enabled(self.enabled);
        }
        backend.monitor.close();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keycodes::KEY_ENTER;

    struct MockBackend {
        layout: Layout,
        screen: String,
        layout_switches: usize,
        shift: bool,
    }

    impl MockBackend {
        fn new(layout: Layout) -> Self {
            Self {
                layout,
                screen: String::new(),
                layout_switches: 0,
                shift: false,
            }
        }
    }

    impl PlatformBackend for MockBackend {
        fn current_layout(&mut self) -> Layout {
            self.layout
        }
        fn switch_layout(&mut self, target: Layout, _timeout_ms: f64) -> bool {
            self.layout_switches += 1;
            self.layout = target;
            true
        }
        fn forward_raw(&mut self, code: u16, value: i32) {
            if is_shift_key(code) {
                self.shift = value != 0;
                return;
            }
            if value != 1 {
                return;
            }
            if code == KEY_BACKSPACE {
                self.screen.pop();
            } else if code == KEY_SPACE {
                self.screen.push(' ');
            } else if is_enter_key(code) {
                self.screen.push('\n');
            } else if let Some((lo, hi)) = map_key(code, self.layout) {
                self.screen.push(if self.shift { hi } else { lo });
            }
        }
        fn release_all_held(&mut self) -> Vec<u16> {
            if std::mem::take(&mut self.shift) {
                vec![KEY_LEFTSHIFT]
            } else {
                Vec::new()
            }
        }
        fn send_backspaces(&mut self, count: usize) {
            for _ in 0..count {
                self.screen.pop();
            }
        }
        fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
            for ks in keys {
                if ks.code == KEY_SPACE {
                    self.screen.push(' ');
                } else if is_enter_key(ks.code) {
                    self.screen.push('\n');
                } else if let Some((lo, hi)) = map_key(ks.code, self.layout) {
                    self.screen.push(if ks.shift { hi } else { lo });
                }
            }
        }
        fn notify(&self, _title: &str, _message: &str) {}
        fn keyboard_names(&self) -> Vec<String> {
            vec!["Mock".to_string()]
        }
    }

    fn tap_double_ralt(daemon: &mut RetypeDaemon, backend: &mut impl PlatformBackend) {
        for _ in 0..2 {
            daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 1), backend);
            daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 0), backend);
        }
    }

    thread_local! {
        static THREAD_HOLDS_DETECTOR: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    struct PooledDaemon {
        daemon: Option<RetypeDaemon>,
        slot: Option<std::sync::MutexGuard<'static, Option<LanguageDetector>>>,
    }

    impl PooledDaemon {
        fn with_config(cfg: Config) -> Self {
            static SHARED_DETECTOR: std::sync::OnceLock<Mutex<Option<LanguageDetector>>> =
                std::sync::OnceLock::new();

            if THREAD_HOLDS_DETECTOR.get() {
                return Self {
                    daemon: Some(RetypeDaemon::new(cfg).unwrap()),
                    slot: None,
                };
            }

            let mut slot = SHARED_DETECTOR
                .get_or_init(|| Mutex::new(None))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut detector = slot.take().unwrap_or_else(|| {
                LanguageDetector::load(&models_dir(), cfg.min_word_length, FxHashSet::default())
                    .unwrap()
            });
            detector.min_word_length = cfg.min_word_length.max(2);
            detector.ignore_words = load_ignore_words();
            let daemon = RetypeDaemon::with_detector(cfg, detector);
            THREAD_HOLDS_DETECTOR.set(true);
            Self {
                daemon: Some(daemon),
                slot: Some(slot),
            }
        }
    }

    impl std::ops::Deref for PooledDaemon {
        type Target = RetypeDaemon;
        fn deref(&self) -> &Self::Target {
            self.daemon.as_ref().unwrap()
        }
    }

    impl std::ops::DerefMut for PooledDaemon {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.daemon.as_mut().unwrap()
        }
    }

    impl Drop for PooledDaemon {
        fn drop(&mut self) {
            if let (Some(mut slot), Some(daemon)) = (self.slot.take(), self.daemon.take()) {
                *slot = Some(daemon.detector);
                THREAD_HOLDS_DETECTOR.set(false);
            }
        }
    }

    fn make_test_daemon_with(cfg: Config) -> PooledDaemon {
        PooledDaemon::with_config(cfg)
    }

    fn make_test_daemon() -> PooledDaemon {
        let mut cfg = Config::default();
        cfg.pre_delete_settle_ms = 0.0;
        cfg.key_delay_ms = 0.0;
        cfg.idle_correction_ms = 500;
        make_test_daemon_with(cfg)
    }

    fn type_text(daemon: &mut RetypeDaemon, backend: &mut MockBackend, text: &str) {
        let keys = string_to_keystrokes(text, Layout::Us).unwrap();
        for ks in keys {
            if ks.shift {
                daemon.handle_event(KeyEvent::untimed(KEY_LEFTSHIFT, 1), backend);
            }
            daemon.handle_event(KeyEvent::untimed(ks.code, 1), backend);
            daemon.handle_event(KeyEvent::untimed(ks.code, 0), backend);
            if ks.shift {
                daemon.handle_event(KeyEvent::untimed(KEY_LEFTSHIFT, 0), backend);
            }
        }
    }

    #[test]
    fn context_typo_fix_updates_prev_word_entry_without_over_backspacing() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "go over reported issuesa nd ");
        // #158: `issuesa` is fixed to `issues`; `prev_word_entry` must reflect `issues`
        // (6 chars) so the subsequent `nd ` never over-backspaces into `reported `.
        assert!(
            backend.screen.starts_with("go over reported issues "),
            "Unexpected screen output (over-backspaced?): {:?}",
            backend.screen
        );
    }

    #[test]
    fn idle_switch_ignores_two_letter_prefix_after_open_paren() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        // Type `(ak` (only 2 alphabetic chars after `(`)
        daemon.handle_event(KeyEvent::untimed(KEY_RIGHTSHIFT, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(10 /* KEY_9 -> '(' */, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(10, 0), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_RIGHTSHIFT, 0), &mut backend);
        type_text(&mut daemon, &mut backend, "ak");

        // Simulate idle timeout expiring
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));
        daemon.try_idle_correction(&mut backend);

        // #131: must stay in US layout and NOT switch `(ak` -> `(של`
        assert_eq!(backend.layout, Layout::Us);
    }

    #[test]
    fn ctrl_a_in_hebrew_does_not_switch_layout() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);

        // Pure in-field editing shortcuts (Ctrl+A, Ctrl+C, Ctrl+V, Ctrl+Z) in Hebrew must
        // pass straight through without switching layouts or triggering Super+Space.
        for key in [
            crate::keycodes::KEY_A,
            crate::keycodes::KEY_C,
            crate::keycodes::KEY_V,
            crate::keycodes::KEY_Z,
        ] {
            daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(key, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(key, 0), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
        }
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.layout_switches, 0);

        // #187/#188: Ctrl+A followed by Backspace clears selection without poisoning word_buf
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_A, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_A, 0), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend);
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.layout_switches, 0);
        assert!(!daemon.buf_poisoned);

        // Chord shortcut Ctrl+X in Hebrew still switches to US and stays in US for follow-up chord key
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_X, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_X, 0), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.layout_switches, 1);
    }

    #[test]
    fn theroughput_fixes_to_throughput_not_throughout() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "if theroughput ");
        assert_eq!(backend.screen, "if throughput ");
    }

    #[test]
    fn ctrl_backspace_clears_prev_word_entry_no_over_backspace() {
        // #210: `solution fro <Ctrl+BS>that ` must NOT trigger trigram `fro that` -> `for that`
        // and over-backspace into `solution `.
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "a solution fro ");
        // Simulate Ctrl+Backspace deleting `fro ` in the editor
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
        // Simulate what the editor actually did on Ctrl+Backspace (deleted `fro `)
        backend.screen = "a solution ".to_string();
        assert!(daemon.prev_word_entry.is_none());

        type_text(&mut daemon, &mut backend, "that ");
        assert_eq!(backend.screen, "a solution that ");
    }

    #[test]
    fn ambiguous_3char_swap_uses_context_and_never_guesses_blindly() {
        // #221: `do not explain hwo ` must fix to `how`, not `who`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "do not explain hwo ");
        assert_eq!(backend.screen, "do not explain how ");
        drop(daemon);

        // Without context, ambiguous `hwo` stays untouched (zero FP)
        let mut daemon2 = make_test_daemon();
        let mut backend2 = MockBackend::new(Layout::Us);
        type_text(&mut daemon2, &mut backend2, "hwo ");
        assert_eq!(backend2.screen, "hwo ");
        drop(daemon2);

        // Ambiguous `onw` (`now` vs `own`) disambiguates cleanly by context
        let mut daemon3 = make_test_daemon();
        let mut backend3 = MockBackend::new(Layout::Us);
        type_text(&mut daemon3, &mut backend3, "on my onw ");
        assert_eq!(backend3.screen, "on my own ");
        drop(daemon3);

        let mut daemon4 = make_test_daemon();
        let mut backend4 = MockBackend::new(Layout::Us);
        type_text(&mut daemon4, &mut backend4, "right onw ");
        assert_eq!(backend4.screen, "right now ");
        drop(daemon4);

        // Unambiguous 3-char swap still works standalone
        let mut daemon5 = make_test_daemon();
        let mut backend5 = MockBackend::new(Layout::Us);
        type_text(&mut daemon5, &mut backend5, "teh ");
        assert_eq!(backend5.screen, "the ");
    }

    #[test]
    fn seven_char_internal_echo_insertion_fixes_reasoan_with_zero_fp() {
        // #220: `reasoan` -> `reason`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "a reasoan ");
        assert_eq!(backend.screen, "a reason ");
        drop(daemon);

        // Negative safety: real 7-char OOV dictionary words must stay untouched
        for word in ["moistly ", "slummer "] {
            let mut d = make_test_daemon();
            let mut b = MockBackend::new(Layout::Us);
            type_text(&mut d, &mut b, word);
            assert_eq!(b.screen, word, "false positive on {word:?}");
        }
    }

    #[test]
    fn empty_backspace_poison_still_switches_strong_wrong_layout_word() {
        // #225: extra Backspace on empty buffer must not block `שכאקר` -> `after`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        type_text(&mut daemon, &mut backend, "i");
        for _ in 0..2 {
            daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend);
        }
        assert!(daemon.buf_poisoned);
        type_text(&mut daemon, &mut backend, "after ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "after ");
        drop(daemon);

        // Negative safety: poisoned buffer still blocks minor typo correction on suffix edits
        let mut daemon2 = make_test_daemon();
        let mut backend2 = MockBackend::new(Layout::Us);
        type_text(&mut daemon2, &mut backend2, "hello ");
        daemon2.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend2);
        daemon2.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend2);
        assert!(daemon2.buf_poisoned);
        type_text(&mut daemon2, &mut backend2, "teh ");
        assert_eq!(backend2.screen, "helloteh ");
    }

    /// A text field plus the event queue between it and the daemon.
    struct FakeBackend {
        /// Windows-style: keys reach `text` before the daemon handles them.
        passive: bool,
        layout: Layout,
        switch_works: bool,
        batch_works: bool,
        text: String,
        queue: VecDeque<KeyEvent>,
        /// Typed while the layout switches, so during the hold.
        typed_during_switch: Vec<KeyEvent>,
        held: Vec<KeyEvent>,
        holding: bool,
        holds: usize,
        batches: usize,
        switches: Vec<Layout>,
        /// Windows-style: Enter waits for the daemon instead of reaching `text` first.
        withholds_enter: bool,
        enter_withheld: bool,
    }

    impl FakeBackend {
        fn new(passive: bool) -> Self {
            Self {
                passive,
                layout: Layout::Us,
                switch_works: true,
                batch_works: true,
                text: String::new(),
                queue: VecDeque::new(),
                typed_during_switch: Vec::new(),
                held: Vec::new(),
                holding: false,
                holds: 0,
                batches: 0,
                switches: Vec::new(),
                withholds_enter: passive,
                enter_withheld: false,
            }
        }

        fn insert(&mut self, code: u16, shift: bool) {
            match code {
                KEY_BACKSPACE => drop(self.text.pop()),
                KEY_SPACE => self.text.push(' '),
                KEY_ENTER => self.text.push('\n'),
                _ => self.text.extend(map_key(code, self.layout).map(|(lo, hi)| if shift { hi } else { lo })),
            }
        }

        /// The user presses keys (given by their US letters) that the daemon hasn't handled yet.
        fn press(&mut self, us_text: &str) {
            for ev in presses(us_text) {
                self.press_event(ev);
            }
        }

        fn press_event(&mut self, ev: KeyEvent) {
            if self.enter_withheld {
                // Everything behind a withheld Enter waits with it.
                self.held.push(ev);
                return;
            }
            if ev.code == KEY_ENTER && ev.value == 1 && self.withholds_enter {
                self.enter_withheld = true;
            } else if self.passive && ev.value == 1 {
                self.insert(ev.code, false);
            }
            self.queue.push_back(ev);
        }
    }

    fn presses(us_text: &str) -> Vec<KeyEvent> {
        let taps = us_text.chars().map(|c| match c {
            ' ' => KEY_SPACE,
            '\n' => KEY_ENTER,
            '\u{8}' => KEY_BACKSPACE,
            '<' => crate::keycodes::KEY_LEFT,
            c => string_to_keystrokes(&c.to_string(), Layout::Us).unwrap()[0].code,
        });
        taps.flat_map(|code| [1, 0].map(|value| KeyEvent::untimed(code, value))).collect()
    }

    impl PlatformBackend for FakeBackend {
        fn current_layout(&mut self) -> Layout {
            self.layout
        }
        fn switch_layout(&mut self, target: Layout, _timeout_ms: f64) -> bool {
            assert!(!self.passive || self.holding, "layout switched without a hold");
            self.held.append(&mut self.typed_during_switch);
            self.switches.push(target);
            if self.switch_works {
                self.layout = target;
            }
            self.switch_works
        }
        fn forward_raw(&mut self, code: u16, value: i32) {
            if !self.passive && value == 1 {
                self.insert(code, false);
            }
        }
        fn release_all_held(&mut self) -> Vec<u16> {
            Vec::new()
        }
        fn send_backspaces(&mut self, count: usize) {
            assert!(!self.passive, "separate backspaces");
            (0..count).for_each(|_| self.insert(KEY_BACKSPACE, false));
        }
        fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
            assert!(!self.passive, "separate keystrokes");
            keys.iter().for_each(|k| self.insert(k.code, k.shift));
        }
        fn supports_batch_replace(&self) -> bool {
            self.passive
        }
        fn begin_hold(&mut self) -> Vec<KeyEvent> {
            assert!(!self.holding);
            self.holding = true;
            self.holds += 1;
            self.queue.iter().copied().collect()
        }
        fn end_hold(&mut self) {
            assert!(self.holding);
            self.holding = false;
            if self.enter_withheld && self.queue.iter().any(|ev| ev.code == KEY_ENTER && ev.value == 1) {
                return;
            }
            if std::mem::take(&mut self.enter_withheld) {
                self.insert(KEY_ENTER, false);
            }
            for ev in std::mem::take(&mut self.held) {
                self.press_event(ev);
            }
        }
        fn replace_batch(&mut self, backspaces: usize, keys: &[KeyStroke], pending: &[KeyEvent]) -> bool {
            assert!(self.holding, "batch sent without a hold");
            if !self.batch_works {
                return false;
            }
            self.batches += 1;
            (0..backspaces).for_each(|_| self.insert(KEY_BACKSPACE, false));
            keys.iter().for_each(|k| self.insert(k.code, k.shift));
            self.queue.drain(..pending.len());
            pending.iter().for_each(|&ev| self.press_event(ev));
            true
        }
        fn trigger_withheld(&mut self) -> bool {
            self.enter_withheld
        }
        fn release_trigger(&mut self) {
            if self.enter_withheld {
                self.holding = true;
                self.end_hold();
            }
        }
        fn notify(&self, _title: &str, _message: &str) {}
        fn keyboard_names(&self) -> Vec<String> {
            Vec::new()
        }
    }

    struct TestDaemon(PooledDaemon);

    impl TestDaemon {
        fn new(mid_word_switch: bool) -> Self {
            let config = Config { mid_word_switch, idle_correction_ms: 1, ..Config::default() };
            let mut daemon = make_test_daemon_with(config);
            daemon.detector.ignore_words.clear();
            Self(daemon)
        }

        /// Handle everything typed so far.
        fn run(&mut self, backend: &mut FakeBackend) {
            while let Some(ev) = backend.queue.pop_front() {
                self.0.handle_event(ev, backend);
                assert!(!backend.holding, "hold not released");
            }
        }

        fn word(&self) -> String {
            render_keystrokes(&self.0.word_buf, Layout::Us)
        }
    }

    impl Drop for TestDaemon {
        fn drop(&mut self) {
            self.0.switch_count = 0; // Don't save test counts as the user's.
        }
    }

    const PASSIVE: bool = true;

    #[test]
    fn mid_word_switch_is_one_batch() {
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(PASSIVE));
        for key in ["a", "k", "u", "o", "g", "k"] {
            app.press(key);
            daemon.run(&mut app);
        }
        assert_eq!((app.text.as_str(), app.layout), ("שלוםעל", Layout::Il));
        assert_eq!((app.holds, app.batches, app.switches.len()), (1, 1, 1));
        assert_eq!(daemon.word(), "akuogk");
    }

    #[test]
    fn a_cancelled_fix_puts_the_layout_back() {
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(PASSIVE));
        app.batch_works = false;
        app.press("akuo ");
        daemon.run(&mut app);
        assert_eq!((app.text.as_str(), app.layout), ("akuo ", Layout::Us));
    }

    #[test]
    fn failed_layout_switch_leaves_the_text_alone() {
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(PASSIVE));
        app.switch_works = false;
        for key in ["a", "k", "u", "o", " "] {
            app.press(key);
            daemon.run(&mut app);
        }
        assert_eq!((app.text.as_str(), app.batches), ("akuo ", 0));
        // Mid-word tried once, not on every further key; the word boundary tried again.
        assert_eq!(app.holds, 2);
        assert_eq!(daemon.0.switch_count, 0);

        app.switch_works = true;
        app.press("akuo ");
        daemon.run(&mut app);
        assert_eq!(app.text, "akuo שלום ");
    }

    #[test]
    fn keys_already_in_the_app_are_deleted_and_typed_after_the_fix() {
        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("teh ca");
        daemon.run(&mut app);
        assert_eq!((app.text.as_str(), app.batches), ("the ca", 1));
        assert_eq!(daemon.word(), "ca");
        drop(daemon);

        // Same across a layout switch: they come back in the new layout.
        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("akuo g");
        app.typed_during_switch = presses("k");
        daemon.run(&mut app);
        assert_eq!(app.text, "שלום על");
        assert_eq!(daemon.word(), "gk");
    }

    #[test]
    fn editing_keys_already_in_the_app_cancel_the_fix() {
        for (typed, left) in [("teh \u{8}", "teh"), ("teh x\u{8}", "teh "), ("teh <", "teh "), ("akuo <", "akuo ")] {
            let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
            app.press(typed);
            daemon.run(&mut app);
            assert_eq!(app.text, left);
            assert_eq!((app.holds, app.batches, app.switches.len()), (1, 0, 0));
            assert!(daemon.0.prev_word_entry.is_none());
        }
        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("teh ");
        app.press_event(KeyEvent::untimed(crate::keycodes::BTN_LEFT, 1));
        daemon.run(&mut app);
        assert_eq!((app.text.as_str(), app.batches), ("teh ", 0));
    }

    #[test]
    fn a_typo_fix_does_not_corrupt_the_next_word() {
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(PASSIVE));
        for key in "i teh f ".chars() {
            app.press(&key.to_string());
            daemon.run(&mut app);
        }
        assert_eq!(app.text, "i the f ");
    }

    #[test]
    fn a_word_ended_by_enter_is_fixed_only_before_the_app_gets_enter() {
        for mid_word_switch in [false, true] {
            for (typed, fixed) in [("teh\n", "the\n"), ("akuo\n", "שלום\n"), ("hello\n", "hello\n")] {
                let (mut daemon, mut app) =
                    (TestDaemon::new(mid_word_switch), FakeBackend::new(PASSIVE));
                app.press(typed);
                daemon.run(&mut app);
                assert_eq!(app.text, fixed, "mid_word_switch={mid_word_switch} typed={typed:?}");
                drop(daemon);

                // Enter got there first (say the hold ran out): the text may already be sent.
                let (mut daemon, mut app) =
                    (TestDaemon::new(mid_word_switch), FakeBackend::new(PASSIVE));
                app.withholds_enter = false;
                app.press(typed);
                daemon.run(&mut app);
                assert_eq!((app.text.as_str(), app.batches), (typed, 0));
                drop(daemon);

                let (mut daemon, mut app) = (TestDaemon::new(mid_word_switch), FakeBackend::new(false));
                app.press(typed);
                daemon.run(&mut app);
                assert_eq!(app.text, fixed);
            }
        }

        // An earlier aborted fix must not prematurely release a queued withheld Enter.
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(PASSIVE));
        app.press("teh akuo\n");
        daemon.run(&mut app);
        assert_eq!(app.text, "teh שלום\n");
    }

    #[test]
    fn idle_and_late_shift_fixes_use_the_same_batch() {
        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("akuo");
        daemon.run(&mut app);
        thread::sleep(Duration::from_millis(5));
        daemon.0.try_idle_correction(&mut app);
        assert_eq!((app.text.as_str(), app.batches, app.holding), ("שלום", 1, false));
        drop(daemon);

        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("definately");
        daemon.run(&mut app);
        thread::sleep(Duration::from_millis(5));
        daemon.0.try_idle_correction(&mut app);
        assert_eq!((app.text.as_str(), app.batches, app.holding), ("definitely", 1, false));
        drop(daemon);

        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("/");
        app.press_event(KeyEvent::untimed(KEY_LEFTSHIFT, 1));
        daemon.run(&mut app);
        assert_eq!((app.text.as_str(), app.batches), ("?", 1));
    }

    #[test]
    fn shortcuts_flip_the_layout_only_when_the_daemon_forwards_keys() {
        // Ctrl+C works in Hebrew and never switches; Ctrl+X still switches to US (and stays).
        for (key, passive, expected) in [
            ("c", false, &[][..]),
            ("x", false, &[Layout::Us][..]),
            ("x", PASSIVE, &[][..]),
        ] {
            let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(passive));
            app.layout = Layout::Il;
            app.queue.push_back(KeyEvent::untimed(KEY_LEFTCTRL, 1));
            app.queue.extend(presses(key));
            app.queue.push_back(KeyEvent::untimed(KEY_LEFTCTRL, 0));
            daemon.run(&mut app);
            assert_eq!(app.switches, expected, "Ctrl+{key} passive={passive}");
        }
    }

    #[test]
    fn forwarding_backend_needs_no_hold() {
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(false));
        app.press("akuo teh ");
        app.press("teh ");
        daemon.run(&mut app);
        assert!(app.text.starts_with("שלום "), "{}", app.text);
        assert_eq!((app.holds, app.batches), (0, 0));
    }

    #[test]
    fn mid_word_switch_uses_context_words_to_avoid_nthi_fp() {
        let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(false));
        for ch in "not spy bot no nthing ".chars() {
            app.press(&ch.to_string());
            daemon.run(&mut app);
        }
        assert_eq!(app.layout, Layout::Us);
        assert!(
            !app.text.contains("מאין"),
            "Must not mid-word switch 'nthi' -> 'מאין' in English context: {:?}",
            app.text
        );

        // Real Hebrew switch mid-sentence still works cleanly
        for ch in "akuo ".chars() {
            app.press(&ch.to_string());
            daemon.run(&mut app);
        }
        assert_eq!(app.layout, Layout::Il);
        assert!(app.text.ends_with("שלום "), "got {:?}", app.text);
    }

    #[test]
    fn double_tap_requires_consecutive_standalone_releases_and_ignores_chords() {
        let mut tracker = HotkeyTracker::default();
        let press_release = |tracker: &mut HotkeyTracker, code| {
            assert!(!tracker.on_event("double_rshift", code, 1));
            tracker.on_event("double_rshift", code, 0)
        };
        assert!(!press_release(&mut tracker, KEY_RIGHTSHIFT));
        assert!(!press_release(&mut tracker, KEY_SPACE));
        assert!(!press_release(&mut tracker, KEY_RIGHTSHIFT));
        assert!(press_release(&mut tracker, KEY_RIGHTSHIFT));
        assert!(!press_release(&mut tracker, KEY_RIGHTSHIFT));

        // Report #404: hesitating on RightShift, then pressing RightShift+0 to type `)` must NOT toggle.
        let mut chord_tracker = HotkeyTracker::default();
        assert!(!chord_tracker.on_event("double_rshift", KEY_RIGHTSHIFT, 1));
        assert!(!chord_tracker.on_event("double_rshift", crate::keycodes::KEY_S, 0)); // prior rollover keyup
        assert!(!chord_tracker.on_event("double_rshift", KEY_RIGHTSHIFT, 0));
        assert!(!chord_tracker.on_event("double_rshift", KEY_RIGHTSHIFT, 1));
        assert!(!chord_tracker.on_event("double_rshift", crate::keycodes::KEY_0, 1));
        assert!(!chord_tracker.on_event("double_rshift", KEY_RIGHTSHIFT, 0));
        assert!(!chord_tracker.on_event("double_rshift", crate::keycodes::KEY_0, 0));

        assert!(tracker.on_event("pause", crate::keycodes::KEY_PAUSE, 1));
        assert!(!tracker.on_event("none", crate::keycodes::KEY_PAUSE, 1));
    }

    #[test]
    fn layout_switching_off_still_fixes_typos() {
        let config = Config {
            layout_switching: false,
            ..Config::default()
        };
        let mut daemon = make_test_daemon_with(config);
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "akuo teh ");
        assert_eq!(backend.screen, "akuo the ");
        assert_eq!(backend.layout_switches, 0);
    }

    #[test]
    fn word_boundary_switch_passes_context_and_guards_hebrew_fps() {
        let mut cfg = Config::default();
        cfg.pre_delete_settle_ms = 0.0;
        cfg.key_delay_ms = 0.0;
        cfg.mid_word_switch = false;
        let mut daemon = make_test_daemon_with(cfg);
        let mut backend = MockBackend::new(Layout::Il);
        // Report #317: physical keys for `בכל זאת, אךף כל זןה ` in IL layout
        // must stay Hebrew and never flip to `tl;` or `ziv`.
        type_text(&mut daemon, &mut backend, "cfk zt,' tl; fk ziv ");
        assert_eq!(backend.layout, Layout::Il);
        assert!(
            !backend.screen.contains("tl;") && !backend.screen.contains("ziv"),
            "Must not false-switch Hebrew typos to tl;/ziv: {:?}",
            backend.screen
        );
        // Real English switch mid-Hebrew sentence still works cleanly (`יקךךם ` -> `hello `)
        type_text(&mut daemon, &mut backend, "hello ");
        assert_eq!(backend.layout, Layout::Us);
        assert!(backend.screen.ends_with("hello "), "got {:?}", backend.screen);
    }

    #[test]
    fn back_corrects_ambiguous_and_typo_prefix_words_on_switch() {
        // #347: `to t,v ` -> `אם אתה `
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "to t,v ");
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.screen, "אם אתה ");
        drop(daemon);

        // #355: `jtu,h fcr ` -> `אחותי כבר `
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "jtu,h fcr ");
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.screen, "אחותי כבר ");
        drop(daemon);

        // #385: `גם 'ישא` (mid-word switch on `what`) -> `do what`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        type_text(&mut daemon, &mut backend, "do what");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "do what");
        drop(daemon);

        // #387: `טאםו בשמ ` (`ytou can`) -> `you can ` (even with length change 4->3)
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        type_text(&mut daemon, &mut backend, "ytou can ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "you can ");
        drop(daemon);

        // Bilingual code-switch safety: `אני עובד עם github ` keeps `עם` in Hebrew
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        type_text(&mut daemon, &mut backend, "tbh gucs go github ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "אני עובד עם github ");
    }

    #[test]
    fn ctrl_backspace_preserves_context_and_guards_nmue_and_idle_cvo() {
        // #342: `1. were not really using en<Ctrl+BS>nmue` keeps English context so `nmue` never switches to `מצוק`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "1. were not really using en");
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
        type_text(&mut daemon, &mut backend, "nmue");
        assert_eq!(backend.layout, Layout::Us);
        assert!(!backend.screen.contains("מצוק"), "got {:?}", backend.screen);

        // #388: pausing 350ms on 3-letter `cvo` after English words must never idle-switch to Hebrew `בהם`
        let mut cfg = Config::default();
        cfg.pre_delete_settle_ms = 0.0;
        cfg.key_delay_ms = 0.0;
        cfg.idle_correction_ms = 1;
        drop(daemon);
        let mut daemon = make_test_daemon_with(cfg);
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "improve knowledge cvo");
        thread::sleep(Duration::from_millis(5));
        daemon.try_idle_correction(&mut backend);
        assert_eq!(backend.layout, Layout::Us);
        assert!(!backend.screen.contains("בהם"), "got {:?}", backend.screen);
    }

    #[test]
    fn exact_prev_word_backspace_recovers_for_waht_while_partial_stays_poisoned() {
        // #361: `i don't understand 0 <BS><BS>waht ` erases exact `0 ` and fixes `waht` -> `what`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "i don't understand 0 ");
        for _ in 0..2 {
            daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend);
        }
        assert!(!daemon.buf_poisoned);
        type_text(&mut daemon, &mut backend, "waht ");
        assert!(backend.screen.ends_with("what "), "got {:?}", backend.screen);
    }

    #[test]
    fn report_capture_preserves_kept_words_after_mid_word_switch() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        // Synthetic IL double-sofit `כןךק` -> `file`, followed by kept English words and an active buffer word.
        type_text(&mut daemon, &mut backend, "file is ready to");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "file is ready to");

        let state = daemon.build_report_state(backend.layout);
        let snap = daemon.flight_recorder.build_snapshot(
            "Double Right Ctrl",
            "",
            Some(backend.layout.as_str()),
            state,
            None,
            6,
            None,
        );
        let decs = snap["decisions"].as_array().unwrap();
        let kinds: Vec<&str> = decs
            .iter()
            .map(|d| d["kind"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(kinds, vec!["mid_word_switch", "keep", "keep", "keep"]);
        assert_eq!(decs[0]["from_text"].as_str(), Some("כןךק"));
        assert_eq!(decs[0]["to_text"].as_str(), Some("file"));

        let sentence = crate::reports::extract_contextual_sentence(&snap, 20, 240);
        assert_eq!(sentence, "file is ready to");
    }

    #[test]
    fn idle_switch_logs_distinct_kind_and_sets_mid_switched() {
        let cfg = Config {
            mid_word_switch: false,
            pre_delete_settle_ms: 0.0,
            key_delay_ms: 0.0,
            idle_correction_ms: 500,
            ..Config::default()
        };
        let mut daemon = make_test_daemon_with(cfg);
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "akuo");
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));
        daemon.try_idle_correction(&mut backend);

        assert_eq!(backend.layout, Layout::Il);
        assert!(daemon.mid_switched);

        let state = daemon.build_report_state(backend.layout);
        let snap = daemon.flight_recorder.build_snapshot(
            "Double Right Ctrl",
            "",
            Some(backend.layout.as_str()),
            state,
            None,
            6,
            None,
        );
        let decs = snap["decisions"].as_array().unwrap();
        assert_eq!(decs.len(), 1);
        assert_eq!(decs[0]["kind"].as_str(), Some("idle_switch"));
        assert_eq!(decs[0]["to_text"].as_str(), Some("שלום"));

        // Further keystrokes on the same word must not trigger a second mid-word switch.
        daemon.config.mid_word_switch = true;
        type_text(&mut daemon, &mut backend, "g ");
        let snap_after = daemon.flight_recorder.build_snapshot(
            "Double Right Ctrl",
            "",
            Some(backend.layout.as_str()),
            daemon.build_report_state(backend.layout),
            None,
            6,
            None,
        );
        let kinds_after: Vec<&str> = snap_after["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["kind"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(kinds_after, vec!["idle_switch", "keep"]);
    }

    #[test]
    fn stale_word_buf_clears_after_long_idle_gap() {
        // Report #407: stray `e` followed by an 8s pause then `xccv` must start fresh and switch `xccv` -> `סבבה`.
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "e");
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(5));
        type_text(&mut daemon, &mut backend, "xccv");
        assert_eq!(backend.layout, Layout::Il);
        assert!(backend.screen.ends_with("סבבה"), "got {:?}", backend.screen);
        drop(daemon);

        // Report #397: stray `e` presses separated by long pauses before `hi ` must stay English `hi `.
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        for _ in 0..4 {
            type_text(&mut daemon, &mut backend, "e");
            daemon.last_key_at = Some(Instant::now() - Duration::from_secs(5));
        }
        type_text(&mut daemon, &mut backend, "hi ");
        assert_eq!(backend.layout, Layout::Us);
        assert!(backend.screen.ends_with("hi "), "got {:?}", backend.screen);
    }

    #[test]
    fn idle_correction_applies_space_shift_and_merge() {
        // Report #393: pausing at end of line after `syria ngovernment` fixes via idle space-shift.
        let mut cfg = Config::default();
        cfg.pre_delete_settle_ms = 0.0;
        cfg.key_delay_ms = 0.0;
        cfg.idle_correction_ms = 1;
        let mut daemon = make_test_daemon_with(cfg);
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "syria ngovernment");
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(1));
        daemon.try_idle_correction(&mut backend);
        assert_eq!(backend.screen, "syrian government");
    }

    /// End-to-end macOS simulator using the real `MacHookState`, `build_mac_replace_batch`,
    /// `classify_user_data`, and an async in-flight `CGEventPost` queue so physical keystrokes
    /// can be injected during `switch_layout` AND during the async post->tap drain window.
    struct SimulatedMacBackend {
        hook: crate::platform_mac::MacHookState,
        layout: Layout,
        screen: String,
        in_flight: VecDeque<(crate::platform_mac::MacRawKey, i64)>,
        /// Physical key events injected during `switch_layout`.
        during_switch: Vec<crate::platform_mac::MacRawKey>,
        /// Mouse click injected during `switch_layout`.
        click_during_switch: bool,
        /// Physical key events injected AFTER `replace_batch` posts to `in_flight`
        /// but BEFORE `tap_callback` observes the batch's drain marker.
        during_drain: Vec<crate::platform_mac::MacRawKey>,
        /// Backspace counts sent in each `replace_batch`.
        backspace_counts: Vec<usize>,
        /// Snapshot of `screen` at the instant Enter actually reached the app.
        screen_before_enter: Vec<String>,
    }

    impl SimulatedMacBackend {
        fn new(layout: Layout) -> Self {
            Self {
                hook: crate::platform_mac::MacHookState::new(),
                layout,
                screen: String::new(),
                in_flight: VecDeque::new(),
                during_switch: Vec::new(),
                click_during_switch: false,
                during_drain: Vec::new(),
                backspace_counts: Vec::new(),
                screen_before_enter: Vec::new(),
            }
        }

        fn raw_presses(us_text: &str) -> Vec<crate::platform_mac::MacRawKey> {
            use crate::platform_mac::{evdev_to_mac, MacRawKey, CG_FLAG_SHIFT};
            let mut out = Vec::new();
            for ch in us_text.chars() {
                let (ev_code, shift) = match ch {
                    ' ' => (KEY_SPACE, false),
                    '\n' => (KEY_ENTER, false),
                    '\u{8}' => (KEY_BACKSPACE, false),
                    c => {
                        let ks = string_to_keystrokes(&c.to_string(), Layout::Us).unwrap()[0];
                        (ks.code, ks.shift)
                    }
                };
                let mac = evdev_to_mac(ev_code).unwrap();
                let flags = if shift { CG_FLAG_SHIFT } else { 0 };
                if shift {
                    out.push(MacRawKey::flags_changed(
                        evdev_to_mac(KEY_LEFTSHIFT).unwrap(),
                        CG_FLAG_SHIFT,
                    ));
                }
                out.push(MacRawKey::key_down(mac, flags));
                out.push(MacRawKey::key_up(mac, flags));
                if shift {
                    out.push(MacRawKey::flags_changed(
                        evdev_to_mac(KEY_LEFTSHIFT).unwrap(),
                        0,
                    ));
                }
            }
            out
        }

        fn deliver_to_app(&mut self, raw: crate::platform_mac::MacRawKey) {
            use crate::platform_mac::{mac_to_evdev, MacRawEventKind, CG_FLAG_SHIFT};
            if raw.kind != MacRawEventKind::KeyDown {
                return;
            }
            let Some(code) = mac_to_evdev(raw.mac_code) else {
                return;
            };
            let shift = (raw.flags & CG_FLAG_SHIFT) != 0;
            match code {
                KEY_BACKSPACE => {
                    self.screen.pop();
                }
                KEY_SPACE => self.screen.push(' '),
                KEY_ENTER => {
                    self.screen_before_enter.push(self.screen.clone());
                    self.screen.push('\n');
                }
                _ => {
                    if let Some((lo, hi)) = map_key(code, self.layout) {
                        self.screen.push(if shift { hi } else { lo });
                    }
                }
            }
        }

        fn tap_receive(&mut self, raw: crate::platform_mac::MacRawKey, user_data: i64) {
            let (source, drain_token) = crate::platform_mac::classify_user_data(user_data);
            let action = self.hook.on_key(raw, source, drain_token, Instant::now());
            if !action.swallow {
                self.deliver_to_app(raw);
            }
        }

        fn type_physical(&mut self, us_text: &str) {
            for raw in Self::raw_presses(us_text) {
                self.tap_receive(raw, 0);
            }
        }

        fn flush_in_flight_through_tap(&mut self) {
            // Simulate physical keys arriving BEFORE the async CGEventPost batch hits tap_callback.
            let extra = std::mem::take(&mut self.during_drain);
            for raw in extra {
                self.tap_receive(raw, 0);
            }
            while let Some((raw, tag)) = self.in_flight.pop_front() {
                self.tap_receive(raw, tag);
            }
        }

        fn replay_held(&mut self) {
            loop {
                self.flush_in_flight_through_tap();
                assert!(
                    self.hook.pending_drain().is_none(),
                    "in-flight batch should clear pending_drain"
                );
                let batch = self.hook.next_replay_batch();
                if batch.is_empty() {
                    return;
                }
                self.in_flight.extend(batch);
            }
        }

        fn drain_daemon(&mut self, daemon: &mut RetypeDaemon) {
            while let Some(ev) = self.hook.pop_queued() {
                daemon.handle_event(
                    KeyEvent {
                        code: ev.code,
                        value: ev.value,
                        timestamp_us: ev.timestamp_us,
                    },
                    self,
                );
                self.hook.set_enabled(daemon.enabled);
            }
        }
    }

    impl PlatformBackend for SimulatedMacBackend {
        fn current_layout(&mut self) -> Layout {
            self.layout
        }
        fn switch_layout(&mut self, target: Layout, _timeout_ms: f64) -> bool {
            assert!(
                self.hook.is_holding(Instant::now()),
                "macOS must hold keys during layout switch"
            );
            let typed = std::mem::take(&mut self.during_switch);
            for raw in typed {
                self.tap_receive(raw, 0);
            }
            if std::mem::take(&mut self.click_during_switch) {
                self.hook.on_mouse_down(crate::keycodes::BTN_LEFT, Instant::now());
            }
            self.layout = target;
            true
        }
        fn forward_raw(&mut self, _code: u16, _value: i32) {}
        fn release_all_held(&mut self) -> Vec<u16> {
            Vec::new()
        }
        fn send_backspaces(&mut self, _count: usize) {
            panic!("macOS batch backend must not call send_backspaces directly");
        }
        fn send_keystrokes(&mut self, _keys: &[KeyStroke]) {
            panic!("macOS batch backend must not call send_keystrokes directly");
        }
        fn supports_batch_replace(&self) -> bool {
            true
        }
        fn begin_hold(&mut self) -> Vec<KeyEvent> {
            self.hook
                .begin_hold(Instant::now())
                .into_iter()
                .map(|ev| KeyEvent {
                    code: ev.code,
                    value: ev.value,
                    timestamp_us: ev.timestamp_us,
                })
                .collect()
        }
        fn end_hold(&mut self) {
            if !self.hook.should_release_hold() {
                return;
            }
            self.replay_held();
        }
        fn replace_batch(
            &mut self,
            backspaces: usize,
            keys: &[KeyStroke],
            pending: &[KeyEvent],
        ) -> bool {
            let Some(batch) =
                self.hook
                    .prepare_replace_batch(backspaces, keys, pending.len(), Instant::now())
            else {
                return false;
            };
            self.backspace_counts.push(backspaces);
            self.in_flight.extend(batch);
            true
        }
        fn trigger_withheld(&mut self) -> bool {
            self.hook.trigger_withheld(Instant::now())
        }
        fn release_trigger(&mut self) {
            self.replay_held();
        }
        fn notify(&self, _title: &str, _message: &str) {}
        fn keyboard_names(&self) -> Vec<String> {
            vec!["SimulatedMac".to_string()]
        }
    }

    #[test]
    fn macos_fast_typing_during_mid_word_switch_does_not_scramble_akuo_nv() {
        // Case 1: Space arrives right before begin_hold (pending in app/queue),
        // 'n' arrives during the 40ms TIS layout switch, and 'v' arrives AFTER
        // replace_batch posts events but BEFORE tap_callback sees the drain marker.
        let mut daemon = TestDaemon::new(true);
        let mut mac = SimulatedMacBackend::new(Layout::Us);
        mac.during_switch = SimulatedMacBackend::raw_presses("n");
        mac.during_drain = SimulatedMacBackend::raw_presses("v");
        mac.type_physical("akuo ");
        mac.drain_daemon(&mut daemon.0);

        assert_eq!(mac.layout, Layout::Il);
        assert_eq!(mac.screen, "שלום מה");
        // 4 chars ("akuo") + 1 pending space = 5 backspaces.
        assert_eq!(mac.backspace_counts, vec![5]);
        assert!(!mac.hook.is_holding(Instant::now()));
        drop(daemon);

        // Case 2: " nv" all typed during layout switch (nothing pending before begin_hold).
        let mut daemon2 = TestDaemon::new(true);
        let mut mac2 = SimulatedMacBackend::new(Layout::Us);
        mac2.during_switch = SimulatedMacBackend::raw_presses(" nv");
        mac2.type_physical("akuo");
        mac2.drain_daemon(&mut daemon2.0);

        assert_eq!(mac2.layout, Layout::Il);
        assert_eq!(mac2.screen, "שלום מה");
        assert_eq!(mac2.backspace_counts, vec![4]);
        assert!(!mac2.hook.is_holding(Instant::now()));
    }

    #[test]
    fn macos_space_and_enter_triggers_count_backspaces_and_withhold_enter() {
        // Space-triggered typo fix: `teh ` -> `the ` (4 backspaces: 3 word + 1 space trigger).
        let mut daemon = TestDaemon::new(true);
        let mut mac = SimulatedMacBackend::new(Layout::Us);
        mac.type_physical("teh ");
        mac.drain_daemon(&mut daemon.0);
        assert_eq!(mac.screen, "the ");
        assert_eq!(mac.backspace_counts, vec![4]);
        drop(daemon);

        // Space-triggered layout switch (mid_word_switch=false): `akuo ` -> `שלום ` (5 backspaces).
        let mut daemon2 = TestDaemon::new(false);
        let mut mac2 = SimulatedMacBackend::new(Layout::Us);
        mac2.type_physical("akuo ");
        mac2.drain_daemon(&mut daemon2.0);
        assert_eq!(mac2.layout, Layout::Il);
        assert_eq!(mac2.screen, "שלום ");
        assert_eq!(mac2.backspace_counts, vec![5]);
        drop(daemon2);

        // Enter-triggered typo fix: `teh\n` -> `the\n` (Enter arrives ONLY after fix).
        let mut daemon3 = TestDaemon::new(true);
        let mut mac3 = SimulatedMacBackend::new(Layout::Us);
        mac3.type_physical("teh\n");
        mac3.drain_daemon(&mut daemon3.0);
        assert_eq!(mac3.screen, "the\n");
        assert_eq!(mac3.screen_before_enter, vec!["the"]);
        assert_eq!(mac3.backspace_counts, vec![3]);
        drop(daemon3);

        // Enter-triggered layout switch: `akuo\n` -> `שלום\n`.
        let mut daemon4 = TestDaemon::new(false);
        let mut mac4 = SimulatedMacBackend::new(Layout::Us);
        mac4.type_physical("akuo\n");
        mac4.drain_daemon(&mut daemon4.0);
        assert_eq!(mac4.layout, Layout::Il);
        assert_eq!(mac4.screen, "שלום\n");
        assert_eq!(mac4.screen_before_enter, vec!["שלום"]);
        assert_eq!(mac4.backspace_counts, vec![4]);
        drop(daemon4);

        // Valid word + Enter passes through cleanly without edits.
        let mut daemon5 = TestDaemon::new(true);
        let mut mac5 = SimulatedMacBackend::new(Layout::Us);
        mac5.type_physical("hello\n");
        mac5.drain_daemon(&mut daemon5.0);
        assert_eq!(mac5.screen, "hello\n");
        assert!(mac5.backspace_counts.is_empty());
    }

    #[test]
    fn macos_mouse_click_during_switch_aborts_and_restores_layout() {
        let mut daemon = TestDaemon::new(true);
        let mut mac = SimulatedMacBackend::new(Layout::Us);
        mac.click_during_switch = true;
        mac.type_physical("akuo");
        mac.drain_daemon(&mut daemon.0);

        assert_eq!(mac.layout, Layout::Us);
        assert_eq!(mac.screen, "akuo");
        assert!(mac.backspace_counts.is_empty());
        assert!(!mac.hook.is_holding(Instant::now()));
    }
    #[test]
    fn flight_recorder_logs_live_mods_and_hardware_word_timing() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);

        // Type "hello " with real monotonic microsecond timestamps (80ms IKI, 60ms hold).
        let keys = string_to_keystrokes("hello ", Layout::Us).unwrap();
        let mut t_us = 1_000_000u64;
        for ks in keys {
            daemon.handle_event(
                KeyEvent {
                    code: ks.code,
                    value: 1,
                    timestamp_us: t_us,
                },
                &mut backend,
            );
            daemon.handle_event(
                KeyEvent {
                    code: ks.code,
                    value: 0,
                    timestamp_us: t_us + 60_000,
                },
                &mut backend,
            );
            t_us += 80_000;
        }
        // Start next word 'w' 120ms after Space so `prev_dt_after_space_ms` populates.
        let w_code = string_to_keystrokes("w", Layout::Us).unwrap()[0].code;
        daemon.handle_event(
            KeyEvent {
                code: w_code,
                value: 1,
                timestamp_us: t_us + 40_000,
            },
            &mut backend,
        );
        let prev_wt = daemon.prev_word_timing.as_ref().expect("prev_word_timing");
        assert!((prev_wt.prev_dt_after_space_ms.unwrap() - 120.0).abs() < 0.5);

        // Hold LeftCtrl and tap 'c' -> recorded event must carry KEY_LEFTCTRL in `mods`.
        daemon.handle_event(
            KeyEvent {
                code: KEY_LEFTCTRL,
                value: 1,
                timestamp_us: t_us + 100_000,
            },
            &mut backend,
        );
        daemon.handle_event(
            KeyEvent {
                code: crate::keycodes::KEY_C,
                value: 1,
                timestamp_us: t_us + 120_000,
            },
            &mut backend,
        );
        daemon.handle_event(
            KeyEvent {
                code: crate::keycodes::KEY_C,
                value: 0,
                timestamp_us: t_us + 150_000,
            },
            &mut backend,
        );
        daemon.handle_event(
            KeyEvent {
                code: KEY_LEFTCTRL,
                value: 0,
                timestamp_us: t_us + 170_000,
            },
            &mut backend,
        );

        let snap = daemon.flight_recorder.build_snapshot(
            "test",
            "",
            Some("us"),
            daemon.build_report_state(Layout::Us),
            None,
            6,
            None,
        );
        let decs = snap["decisions"].as_array().unwrap();
        assert_eq!(decs[0]["kind"].as_str(), Some("keep"));
        let timing = &decs[0]["timing"];
        assert_eq!(timing["n_keys"].as_u64(), Some(5));
        assert_eq!(timing["iki_ms"], serde_json::json!([80, 80, 80, 80]));

        let evs = snap["events"].as_array().unwrap();
        let c_down = evs
            .iter()
            .find(|e| e["name"].as_str() == Some("KEY_C") && e["val"].as_i64() == Some(1))
            .expect("KEY_C event");
        assert_eq!(c_down["mods"], serde_json::json!(["KEY_LEFTCTRL"]));
    }

    #[test]
    fn idle_typo_fix_does_not_race_on_short_3char_fragments() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "teh");
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));
        daemon.try_idle_correction(&mut backend);
        // Short 3-char buffer stays untouched on idle pause; fixes cleanly on Space.
        assert_eq!(backend.screen, "teh");
        type_text(&mut daemon, &mut backend, " ");
        assert_eq!(backend.screen, "the ");
    }

    #[test]
    fn updates_command_toggles_opt_in_background_checker_state() {
        let mut daemon = make_test_daemon();
        assert!(!daemon.config.check_updates);
        assert!(!daemon.check_updates_enabled.load(Ordering::SeqCst));
        assert_eq!(
            daemon.build_status_json(Layout::Us, &[])["check_updates"],
            serde_json::json!(false)
        );

        daemon.apply_command("updates on");
        assert!(daemon.config.check_updates);
        assert!(daemon.check_updates_enabled.load(Ordering::SeqCst));
        assert_eq!(
            daemon.build_status_json(Layout::Us, &[])["check_updates"],
            serde_json::json!(true)
        );

        daemon.apply_command("updates off");
        assert!(!daemon.config.check_updates);
        assert!(!daemon.check_updates_enabled.load(Ordering::SeqCst));
        assert_eq!(
            daemon.build_status_json(Layout::Us, &[])["check_updates"],
            serde_json::json!(false)
        );
    }

    #[test]
    fn resolve_effective_layouts_gates_russian_to_installed_os_layouts() {
        let cfg = Config::default();

        // English-only OS: never enables HE or RU
        assert_eq!(
            resolve_effective_layouts(&cfg, &[Layout::Us], true),
            vec![Layout::Us]
        );
        // English+Hebrew OS: never enables RU
        assert_eq!(
            resolve_effective_layouts(&cfg, &[Layout::Us, Layout::Il], true),
            vec![Layout::Us, Layout::Il]
        );
        // English+Russian OS: enables US+RU automatically (never HE)
        assert_eq!(
            resolve_effective_layouts(&cfg, &[Layout::Us, Layout::Ru], true),
            vec![Layout::Us, Layout::Ru]
        );
        // English+Russian OS when RU models are absent: safely stays US-only
        assert_eq!(
            resolve_effective_layouts(&cfg, &[Layout::Us, Layout::Ru], false),
            vec![Layout::Us]
        );
        // Trilingual OS: enables all three
        assert_eq!(
            resolve_effective_layouts(&cfg, &[Layout::Us, Layout::Il, Layout::Ru], true),
            vec![Layout::Us, Layout::Il, Layout::Ru]
        );
        // Unknown / empty OS sources falls back to config.layouts (US+IL, never RU blindly)
        assert_eq!(
            resolve_effective_layouts(&cfg, &[], true),
            vec![Layout::Us, Layout::Il]
        );
        // Switching disabled in config turns off all layouts
        let off = Config {
            layout_switching: false,
            ..Config::default()
        };
        assert!(resolve_effective_layouts(&off, &[Layout::Us, Layout::Ru], true).is_empty());
    }

    #[test]
    fn daemon_russian_switching_gated_by_os_layouts() {
        let mut daemon = make_test_daemon();

        // 1) English+Hebrew OS: typing Russian QWERTY (`ghbdtn `) must NOT switch to Ru
        daemon.sync_os_layouts(vec![Layout::Us, Layout::Il]);
        let mut b_he = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut b_he, "ghbdtn ");
        assert_ne!(b_he.layout, Layout::Ru);

        // 2) English+Russian OS: `ghbdtn ` switches cleanly to Russian and replays Cyrillic
        daemon.sync_os_layouts(vec![Layout::Us, Layout::Ru]);
        let mut b_ru = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut b_ru, "ghbdtn ");
        assert_eq!(b_ru.layout, Layout::Ru);
        assert_eq!(b_ru.screen, "привет ");

        // 3) Switching back from Russian layout to English (`руддщ ` -> `hello `)
        let mut b_en = MockBackend::new(Layout::Ru);
        for ks in string_to_keystrokes("руддщ", Layout::Ru).unwrap() {
            daemon.handle_event(KeyEvent::untimed(ks.code, 1), &mut b_en);
            daemon.handle_event(KeyEvent::untimed(ks.code, 0), &mut b_en);
        }
        daemon.handle_event(KeyEvent::untimed(KEY_SPACE, 1), &mut b_en);
        daemon.handle_event(KeyEvent::untimed(KEY_SPACE, 0), &mut b_en);
        assert_eq!(b_en.layout, Layout::Us);
        assert_eq!(b_en.screen, "hello ");

        // 4) English-only OS: `ghbdtn ` stays untouched in Us
        daemon.sync_os_layouts(vec![Layout::Us]);
        let mut b_us = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut b_us, "ghbdtn ");
        assert_eq!(b_us.layout, Layout::Us);
        assert_eq!(b_us.screen, "ghbdtn ");
    }

    #[test]
    fn daemon_normal_russian_typing_with_typos_enabled_does_not_panic() {
        let mut daemon = make_test_daemon();
        assert!(daemon.config.minor_typo_correction);
        daemon.sync_os_layouts(vec![Layout::Us, Layout::Ru]);

        let mut backend = MockBackend::new(Layout::Ru);
        // Exercise multiple consecutive Russian words (including an OOV Cyrillic typo) so the
        // daemon invokes all `suggest_*_timed` paths without panicking in `Layout::Ru`.
        let mut t_us = 1_000_000u64;
        for word in ["привет", "как", "дела", "привте", "хорошо"] {
            for ks in string_to_keystrokes(word, Layout::Ru).unwrap() {
                daemon.handle_event(
                    KeyEvent {
                        code: ks.code,
                        value: 1,
                        timestamp_us: t_us,
                    },
                    &mut backend,
                );
                daemon.handle_event(
                    KeyEvent {
                        code: ks.code,
                        value: 0,
                        timestamp_us: t_us + 50_000,
                    },
                    &mut backend,
                );
                t_us += 75_000;
            }
            daemon.handle_event(
                KeyEvent {
                    code: KEY_SPACE,
                    value: 1,
                    timestamp_us: t_us,
                },
                &mut backend,
            );
            daemon.handle_event(
                KeyEvent {
                    code: KEY_SPACE,
                    value: 0,
                    timestamp_us: t_us + 40_000,
                },
                &mut backend,
            );
            t_us += 90_000;
        }

        assert_eq!(backend.layout, Layout::Ru);
        assert_eq!(backend.screen, "привет как дела привте хорошо ");
    }

    #[test]
    fn extra_backspace_at_line_start_preserves_back_correction_while_midline_stays_poisoned() {
        // After Enter + single word + space + 1 extra Backspace at line start, the next
        // ambiguous Hebrew word (`בשן` for `can`) must stay eligible for back-correction
        // when the following word (`'ק` for `we`) triggers an IL->US switch.
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        type_text(&mut daemon, &mut backend, "akuo");
        daemon.handle_event(KeyEvent::untimed(KEY_ENTER, 1), &mut backend);
        daemon.handle_event(KeyEvent::untimed(KEY_ENTER, 0), &mut backend);
        backend.screen.clear();
        type_text(&mut daemon, &mut backend, "i ");
        for _ in 0..3 {
            daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend);
        }
        assert!(!daemon.buf_poisoned, "1 extra BS at line start must not re-poison");
        type_text(&mut daemon, &mut backend, "can we ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "can we ");
        drop(daemon);

        // Negative safety: mid-line extra Backspace into an earlier word MUST still poison
        // so suffix edits like `helloteh ` are never false-corrected.
        let mut daemon2 = make_test_daemon();
        let mut backend2 = MockBackend::new(Layout::Us);
        type_text(&mut daemon2, &mut backend2, "hello i ");
        for _ in 0..3 {
            daemon2.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend2);
            daemon2.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend2);
        }
        assert!(daemon2.buf_poisoned, "mid-line extra BS must re-poison");
        type_text(&mut daemon2, &mut backend2, "teh ");
        assert_eq!(backend2.screen, "helloteh ");
        drop(daemon2);

        // Negative safety: after arrow navigation (unknown cursor position), extra Backspace
        // after erasing a word MUST still poison.
        let mut daemon3 = make_test_daemon();
        let mut backend3 = MockBackend::new(Layout::Us);
        type_text(&mut daemon3, &mut backend3, "hello ");
        daemon3.handle_event(KeyEvent::untimed(crate::keycodes::KEY_LEFT, 1), &mut backend3);
        daemon3.handle_event(KeyEvent::untimed(crate::keycodes::KEY_LEFT, 0), &mut backend3);
        type_text(&mut daemon3, &mut backend3, "i ");
        for _ in 0..3 {
            daemon3.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend3);
            daemon3.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend3);
        }
        assert!(daemon3.buf_poisoned, "extra BS after arrow reset must re-poison");
        drop(daemon3);

        // Ctrl+A followed by repeated Backspaces on the now-empty field stays unpoisoned.
        let mut daemon4 = make_test_daemon();
        let mut backend4 = MockBackend::new(Layout::Il);
        daemon4.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend4);
        daemon4.handle_event(KeyEvent::untimed(crate::keycodes::KEY_A, 1), &mut backend4);
        daemon4.handle_event(KeyEvent::untimed(crate::keycodes::KEY_A, 0), &mut backend4);
        daemon4.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend4);
        for _ in 0..3 {
            daemon4.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 1), &mut backend4);
            daemon4.handle_event(KeyEvent::untimed(KEY_BACKSPACE, 0), &mut backend4);
        }
        assert!(!daemon4.buf_poisoned, "repeated BS after Ctrl+A must stay unpoisoned");
    }

    #[test]
    fn hyphenated_word_preserves_us_context_and_caht_never_switches_to_hebrew() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "open the real-time ");
        assert_eq!(daemon.context_word_count(Layout::Us), 3);
        type_text(&mut daemon, &mut backend, "caht ");
        assert_eq!(backend.layout, Layout::Us);
        assert!(!backend.screen.contains("בשיא"), "got {:?}", backend.screen);
        drop(daemon);

        // Standalone `caht` defers layout switch and fixes cleanly to `chat`.
        let mut daemon2 = make_test_daemon();
        let mut backend2 = MockBackend::new(Layout::Us);
        type_text(&mut daemon2, &mut backend2, "caht ");
        assert_eq!(backend2.layout, Layout::Us);
        assert_eq!(backend2.screen, "chat ");
    }

    #[test]
    fn quick_undo_word_boundary_switch_reverts_and_suppresses_for_session() {
        let mut daemon = make_test_daemon();
        daemon.config.mid_word_switch = false;
        let mut backend = MockBackend::new(Layout::Us);
        let initial_corr = daemon.usage_state.lock().unwrap().correction_count;

        type_text(&mut daemon, &mut backend, "akuo ");
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.screen, "שלום ");
        assert_eq!(daemon.switch_count, 1);
        assert_eq!(daemon.recent_switches.len(), 1);

        tap_double_ralt(&mut daemon, &mut backend);
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "akuo ");
        assert_eq!(daemon.switch_count, 0);
        assert_eq!(
            daemon.usage_state.lock().unwrap().correction_count,
            initial_corr
        );
        assert!(daemon.recent_switches.is_empty());
        assert_eq!(daemon.prev_words.back().map(String::as_str), Some("akuo"));

        // Typing `akuo ` again in the same session stays suppressed (neither switches nor typo-fixes).
        type_text(&mut daemon, &mut backend, "akuo ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "akuo akuo ");
    }

    #[test]
    fn quick_undo_shifted_punctuation_switch_survives_shift_release() {
        let mut daemon = make_test_daemon();
        daemon.config.mid_word_switch = false;
        let mut backend = MockBackend::new(Layout::Us);

        // Type `akuo!` (Shift down -> `1` down -> `1` up -> Shift up)
        type_text(&mut daemon, &mut backend, "akuo!");
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.screen, "שלום!");

        // Releasing Shift after `!` must NOT invalidate undo.
        tap_double_ralt(&mut daemon, &mut backend);
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "akuo!");
    }

    #[test]
    fn quick_undo_does_not_arm_on_enter_triggers() {
        // Enter-triggered layout switch (main Enter and numpad Enter) must NOT arm undo,
        // because chat apps/search bars have already submitted on Enter.
        for enter_code in [KEY_ENTER, crate::keycodes::KEY_KPENTER] {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);

            type_text(&mut daemon, &mut backend, "akuo");
            daemon.handle_event(KeyEvent::untimed(enter_code, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(enter_code, 0), &mut backend);
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "שלום\n");
            assert!(daemon.last_replacement.is_none());

            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "שלום\n");
        }

        // Enter-triggered minor typo fix must also NOT arm undo.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);

            type_text(&mut daemon, &mut backend, "teh");
            daemon.handle_event(KeyEvent::untimed(KEY_ENTER, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_ENTER, 0), &mut backend);
            assert_eq!(backend.screen, "the\n");
            assert!(daemon.last_replacement.is_none());

            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.screen, "the\n");
        }
    }

    #[test]
    fn quick_undo_works_with_windows_altgr_synthetic_lctrl_sequence() {
        // HotkeyTracker unit checks for Windows AltGr (LCtrl↓ RAlt↓ LCtrl↑ RAlt↑).
        let mut tracker = HotkeyTracker::default();
        let tap_altgr = |t: &mut HotkeyTracker| -> bool {
            assert!(!t.on_event("double_ralt", KEY_LEFTCTRL, 1));
            assert!(!t.on_event("double_ralt", KEY_RIGHTALT, 1));
            assert!(!t.on_event("double_ralt", KEY_LEFTCTRL, 0));
            t.on_event("double_ralt", KEY_RIGHTALT, 0)
        };
        assert!(!tap_altgr(&mut tracker));
        assert!(tap_altgr(&mut tracker));
        assert!(!tap_altgr(&mut tracker));

        // Standalone LCtrl between two AltGr taps resets last_tap.
        assert!(!tracker.on_event("double_ralt", KEY_LEFTCTRL, 1));
        assert!(!tracker.on_event("double_ralt", KEY_LEFTCTRL, 0));
        assert!(!tap_altgr(&mut tracker));

        // AltGr+E chord does NOT trigger undo.
        assert!(!tracker.on_event("double_ralt", KEY_LEFTCTRL, 1));
        assert!(!tracker.on_event("double_ralt", KEY_RIGHTALT, 1));
        assert!(!tracker.on_event("double_ralt", crate::keycodes::KEY_E, 1));
        assert!(!tracker.on_event("double_ralt", crate::keycodes::KEY_E, 0));
        assert!(!tracker.on_event("double_ralt", KEY_LEFTCTRL, 0));
        assert!(!tracker.on_event("double_ralt", KEY_RIGHTALT, 0));

        // Holding LCtrl while double-tapping RAlt (Ctrl+Alt) must NOT trigger double_ralt.
        let mut held_ctrl = HotkeyTracker::default();
        assert!(!held_ctrl.on_event("double_ralt", KEY_LEFTCTRL, 1));
        assert!(!held_ctrl.on_event("double_ralt", KEY_RIGHTALT, 1));
        assert!(!held_ctrl.on_event("double_ralt", KEY_RIGHTALT, 0));
        assert!(!held_ctrl.on_event("double_ralt", KEY_RIGHTALT, 1));
        assert!(!held_ctrl.on_event("double_ralt", KEY_RIGHTALT, 0));
        assert!(!held_ctrl.on_event("double_ralt", KEY_LEFTCTRL, 0));

        // End-to-end daemon Quick Undo with Windows AltGr synthetic LCtrl sequence.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "שלום ");

            for _ in 0..2 {
                daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
                daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 1), &mut backend);
                daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
                daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 0), &mut backend);
            }
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "akuo ");
        }

        // Real Ctrl+C after a replacement invalidates undo and does not undo on later AltGr tap.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            assert_eq!(backend.layout, Layout::Il);

            daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_C, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_C, 0), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
            assert!(daemon.last_replacement.is_none());
            let screen_after_ctrl_c = backend.screen.clone();

            for _ in 0..2 {
                daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 1), &mut backend);
                daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 1), &mut backend);
                daemon.handle_event(KeyEvent::untimed(KEY_LEFTCTRL, 0), &mut backend);
                daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 0), &mut backend);
            }
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, screen_after_ctrl_c);
        }
    }

    #[test]
    fn quick_undo_mid_word_switch_restores_word_buf_and_suppresses_rest_of_word() {
        let mut daemon = make_test_daemon();
        assert!(daemon.config.mid_word_switch);
        let mut backend = MockBackend::new(Layout::Us);

        type_text(&mut daemon, &mut backend, "akuo");
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.screen, "שלום");

        tap_double_ralt(&mut daemon, &mut backend);
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "akuo");
        assert!(daemon.undo_suppressed_word);
        assert_eq!(render_keystrokes(&daemon.word_buf, Layout::Us), "akuo");

        // Continuing to type the same word and hitting Space must NOT re-switch or typo-fix it.
        type_text(&mut daemon, &mut backend, "x ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "akuox ");
        assert!(!daemon.undo_suppressed_word);

        // Next unrelated wrong-layout word still switches normally.
        type_text(&mut daemon, &mut backend, "xccv ");
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.screen, "akuox סבבה ");
    }

    #[test]
    fn quick_undo_retroactive_back_corrected_multiword_switch_restores_full_text() {
        // Equal-length back-correction: `to t,v ` -> `אם אתה ` -> undo -> `to t,v `
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);

            type_text(&mut daemon, &mut backend, "to t,v ");
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "אם אתה ");

            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "to t,v ");
            assert_eq!(
                daemon.prev_words.iter().cloned().collect::<Vec<_>>(),
                vec!["to".to_string(), "t,v".to_string()]
            );
        }

        // Length-changing back-correction (IL -> US): `טאםו בשמ ` (`ytou can `) -> `you can ` -> undo -> `טאםו בשמ `
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Il);
            type_text(&mut daemon, &mut backend, "ytou can ");
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "you can ");

            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "טאםו בשמ ");
        }
    }

    #[test]
    fn quick_undo_minor_typo_fix_reverts_and_suppresses_for_session() {
        {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Us);

            type_text(&mut daemon, &mut backend, "teh ");
            assert_eq!(backend.screen, "the ");

            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "teh ");

            // Typing `teh ` again in the session is suppressed.
            type_text(&mut daemon, &mut backend, "teh ");
            assert_eq!(backend.screen, "teh teh ");
        }

        // Idle minor typo fix undo restores word_buf and stays suppressed through Space.
        {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "definately");
            daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));
            daemon.try_idle_correction(&mut backend);
            assert_eq!(backend.screen, "definitely");

            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.screen, "definately");
            type_text(&mut daemon, &mut backend, " ");
            assert_eq!(backend.screen, "definately ");
        }
    }

    #[test]
    fn quick_undo_invalidation_edge_cases() {
        // 1. Typing another key invalidates undo.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "teh a");
            assert_eq!(backend.screen, "the a");
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.screen, "the a");
        }

        // 2. Double-undo does nothing on the second double-tap.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            assert_eq!(backend.screen, "שלום ");
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.screen, "akuo ");
            assert_eq!(backend.layout, Layout::Us);
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.screen, "akuo ");
            assert_eq!(backend.layout, Layout::Us);
        }

        // 3. Chorded Right Alt + key (AltGr) does NOT trigger undo.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "teh ");
            assert_eq!(backend.screen, "the ");
            // Tap 1 clean, then Tap 2 chorded with KEY_E (AltGr+E).
            daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 0), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_E, 1), &mut backend);
            daemon.handle_event(KeyEvent::untimed(crate::keycodes::KEY_E, 0), &mut backend);
            daemon.handle_event(KeyEvent::untimed(KEY_RIGHTALT, 0), &mut backend);
            assert!(backend.screen.starts_with("the "));
        }

        // 4. Stale replacement (> 6s) does not undo.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            assert_eq!(backend.screen, "שלום ");
            daemon.last_replacement.as_mut().unwrap().at =
                Instant::now() - (STALE_UNDO_GAP + Duration::from_secs(1));
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "שלום ");
        }

        // 5. Manual layout switch invalidates undo.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            assert_eq!(backend.layout, Layout::Il);
            backend.layout = Layout::Us; // External/manual OS layout switch
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.screen, "שלום ");
        }

        // 6. `undo_hotkey: "none"` disables undo completely.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            daemon.config.undo_hotkey = "none".to_string();
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            assert_eq!(backend.layout, Layout::Il);
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "שלום ");
        }

        // 7. Pausing clears undo state and ignores undo hotkey.
        {
            let mut daemon = make_test_daemon();
            daemon.config.mid_word_switch = false;
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "akuo ");
            daemon.apply_command("pause");
            assert!(daemon.last_replacement.is_none());
            tap_double_ralt(&mut daemon, &mut backend);
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "שלום ");
        }
    }

    #[test]
    fn quick_undo_works_on_passive_macos_batch_backend() {
        use crate::platform_mac::{evdev_to_mac, MacRawKey, CG_FLAG_ALTERNATE};

        let double_roption = |mac: &mut SimulatedMacBackend| {
            let ralt = evdev_to_mac(KEY_RIGHTALT).unwrap();
            for _ in 0..2 {
                mac.tap_receive(MacRawKey::flags_changed(ralt, CG_FLAG_ALTERNATE), 0);
                mac.tap_receive(MacRawKey::flags_changed(ralt, 0), 0);
            }
        };

        // Word-boundary switch + shifted punctuation (`akuo!`) + undo on macOS CGEventTap backend.
        {
            let mut daemon = TestDaemon::new(false);
            let mut mac = SimulatedMacBackend::new(Layout::Us);
            mac.type_physical("akuo!");
            mac.drain_daemon(&mut daemon.0);
            assert_eq!(mac.layout, Layout::Il);
            assert_eq!(mac.screen, "שלום!");

            double_roption(&mut mac);
            mac.drain_daemon(&mut daemon.0);
            assert_eq!(mac.layout, Layout::Us);
            assert_eq!(mac.screen, "akuo!");
            assert!(!mac.hook.is_holding(Instant::now()));
        }

        // Mid-word switch + undo + continue typing on macOS CGEventTap backend.
        {
            let mut daemon = TestDaemon::new(true);
            let mut mac = SimulatedMacBackend::new(Layout::Us);
            mac.type_physical("akuo");
            mac.drain_daemon(&mut daemon.0);
            assert_eq!(mac.layout, Layout::Il);
            assert_eq!(mac.screen, "שלום");

            double_roption(&mut mac);
            mac.drain_daemon(&mut daemon.0);
            assert_eq!(mac.layout, Layout::Us);
            assert_eq!(mac.screen, "akuo");

            mac.type_physical("x ");
            mac.drain_daemon(&mut daemon.0);
            assert_eq!(mac.layout, Layout::Us);
            assert_eq!(mac.screen, "akuox ");
        }
    }

    #[test]
    fn quick_undo_works_on_passive_windows_style_batch_backend() {
        let (mut daemon, mut app) = (TestDaemon::new(false), FakeBackend::new(PASSIVE));
        app.press("akuo ");
        daemon.run(&mut app);
        assert_eq!((app.text.as_str(), app.layout), ("שלום ", Layout::Il));

        // Double-tap Right Alt reverts cleanly via replace_batch.
        for _ in 0..2 {
            app.queue.push_back(KeyEvent::untimed(KEY_RIGHTALT, 1));
            app.queue.push_back(KeyEvent::untimed(KEY_RIGHTALT, 0));
        }
        daemon.run(&mut app);
        assert_eq!((app.text.as_str(), app.layout), ("akuo ", Layout::Us));
        assert!(!app.holding);
    }

    #[test]
    fn standalone_fi_switches_without_context_but_allows_continuing_or_context() {
        let type_with_enter = |daemon: &mut RetypeDaemon, backend: &mut MockBackend, text: &str| {
            for (i, part) in text.split('\n').enumerate() {
                if i > 0 {
                    daemon.handle_event(KeyEvent::untimed(KEY_ENTER, 1), backend);
                    daemon.handle_event(KeyEvent::untimed(KEY_ENTER, 0), backend);
                }
                if !part.is_empty() {
                    type_text(daemon, backend, part);
                }
            }
        };

        // Standalone US triggers (`fi `, `fi\n`, `fi!`, `fi?`, `fi/ `) switch to Hebrew `כן`.
        for (typed, expected) in [
            ("fi ", "כן "),
            ("fi\n", "כן\n"),
            ("fi!", "כן!"),
            ("fi?", "כן?"),
            ("fi/ ", "כן. "),
        ] {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Us);
            type_with_enter(&mut daemon, &mut backend, typed);
            assert_eq!(backend.layout, Layout::Il, "typed={typed:?}");
            assert_eq!(backend.screen, expected, "typed={typed:?}");
        }

        // Passive backend with Enter withholding also switches `fi\n` -> `כן\n`.
        {
            let (mut daemon, mut app) = (TestDaemon::new(true), FakeBackend::new(PASSIVE));
            app.press("fi\n");
            daemon.run(&mut app);
            assert_eq!((app.text.as_str(), app.layout), ("כן\n", Layout::Il));
        }

        // Pausing on `fi` must NOT idle-switch; continuing `nd ` yields `find ` in US.
        {
            let mut cfg = Config::default();
            cfg.pre_delete_settle_ms = 0.0;
            cfg.key_delay_ms = 0.0;
            cfg.idle_correction_ms = 1;
            let mut daemon = make_test_daemon_with(cfg);
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, "fi");
            daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));
            daemon.try_idle_correction(&mut backend);
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "fi");
            type_text(&mut daemon, &mut backend, "nd ");
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "find ");
        }

        // Continuing into common English words stays US.
        for word in ["file ", "find ", "fix ", "first "] {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Us);
            type_text(&mut daemon, &mut backend, word);
            assert_eq!(backend.layout, Layout::Us, "word={word:?}");
            assert_eq!(backend.screen, word, "word={word:?}");
        }

        // Prior English context (including multi-line bash `if ...; then\necho ok\nfi\n`) keeps `fi`.
        for phrase in ["wi fi ", "sci fi ", "if true; then\necho ok\nfi\n"] {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Us);
            type_with_enter(&mut daemon, &mut backend, phrase);
            assert_eq!(backend.layout, Layout::Us, "phrase={phrase:?}");
            assert_eq!(backend.screen, phrase, "phrase={phrase:?}");
        }

        // IL->US standalone `מם ` switches to `no `, while Hebrew context `זה מם ` stays IL.
        {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Il);
            type_text(&mut daemon, &mut backend, "no ");
            assert_eq!(backend.layout, Layout::Us);
            assert_eq!(backend.screen, "no ");
        }
        {
            let mut daemon = make_test_daemon();
            let mut backend = MockBackend::new(Layout::Il);
            type_text(&mut daemon, &mut backend, "zv no ");
            assert_eq!(backend.layout, Layout::Il);
            assert_eq!(backend.screen, "זה מם ");
        }
    }

    fn tap_key(daemon: &mut TestDaemon, app: &mut FakeBackend, code: u16) {
        app.press_event(KeyEvent::untimed(code, 1));
        app.press_event(KeyEvent::untimed(code, 0));
        daemon.run(app);
    }

    fn tap_chord(daemon: &mut TestDaemon, app: &mut FakeBackend, mods: &[u16], code: u16) {
        for &m in mods {
            app.press_event(KeyEvent::untimed(m, 1));
        }
        app.press_event(KeyEvent::untimed(code, 1));
        app.press_event(KeyEvent::untimed(code, 0));
        for &m in mods.iter().rev() {
            app.press_event(KeyEvent::untimed(m, 0));
        }
        daemon.run(app);
    }

    fn make_auto_report_daemon() -> (TestDaemon, FakeBackend) {
        let (mut daemon, app) = (TestDaemon::new(false), FakeBackend::new(false));
        daemon.0.config.auto_report_on_edit = true;
        daemon.0.config.reporting_enabled = false;
        (daemon, app)
    }

    #[test]
    fn auto_report_on_edit_triggers_on_arrow_then_backspace_and_delete() {
        use crate::keycodes::{KEY_DELETE, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_UP};

        let (mut daemon, mut app) = make_auto_report_daemon();
        app.press("abc ");
        daemon.run(&mut app);

        // Bare Left + Backspace arms, captures, shakes tray, and disarms.
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert_eq!(daemon.0.captured_reports, vec!["Auto (arrow-key edit)"]);
        assert!(daemon.0.pending_tray_shake);
        assert!(daemon.0.last_auto_report_at.is_some());
        assert!(daemon.0.edit_report_armed_at.is_none());

        // A second Backspace does not re-trigger.
        daemon.0.last_auto_report_at = None;
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert_eq!(daemon.0.captured_reports.len(), 1);

        // Arrow + Delete triggers and disarms cleanly.
        tap_key(&mut daemon, &mut app, KEY_RIGHT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_DELETE);
        assert_eq!(daemon.0.captured_reports.len(), 2);
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Shift+Arrow (selection) + Backspace does not disarm on Shift events.
        daemon.0.last_auto_report_at = None;
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTSHIFT], KEY_UP);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert_eq!(daemon.0.captured_reports.len(), 3);
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Down arrow + Delete also triggers.
        daemon.0.last_auto_report_at = None;
        tap_key(&mut daemon, &mut app, KEY_DOWN);
        tap_key(&mut daemon, &mut app, KEY_DELETE);
        assert_eq!(daemon.0.captured_reports.len(), 4);
        assert!(daemon.0.edit_report_armed_at.is_none());
    }

    #[test]
    fn auto_report_on_edit_arms_on_ctrl_arrow_and_triggers_on_backspace_or_ctrl_backspace() {
        use crate::keycodes::{KEY_DELETE, KEY_LEFT, KEY_LEFTALT, KEY_LEFTMETA, KEY_RIGHT};

        let (mut daemon, mut app) = make_auto_report_daemon();
        app.press("abc xy ");
        daemon.run(&mut app);

        // Ctrl+Left (release Ctrl) + bare Backspace triggers cleanly.
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL], KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert_eq!(daemon.0.captured_reports.len(), 1);
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Ctrl+Left followed immediately by Ctrl+Backspace (Ctrl held throughout) triggers cleanly.
        daemon.0.last_auto_report_at = None;
        app.press_event(KeyEvent::untimed(KEY_LEFTCTRL, 1));
        app.press_event(KeyEvent::untimed(KEY_LEFT, 1));
        app.press_event(KeyEvent::untimed(KEY_LEFT, 0));
        app.press_event(KeyEvent::untimed(KEY_BACKSPACE, 1));
        app.press_event(KeyEvent::untimed(KEY_BACKSPACE, 0));
        app.press_event(KeyEvent::untimed(KEY_LEFTCTRL, 0));
        daemon.run(&mut app);
        assert_eq!(daemon.0.captured_reports.len(), 2);
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Ctrl+Right + Ctrl+Delete triggers cleanly.
        daemon.0.last_auto_report_at = None;
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL], KEY_RIGHT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL], KEY_DELETE);
        assert_eq!(daemon.0.captured_reports.len(), 3);
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Non-edit chords (workspace switch / window tile / Ctrl+Alt+Delete) never trigger.
        daemon.0.last_auto_report_at = None;
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL, KEY_LEFTALT], KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_none());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert_eq!(daemon.0.captured_reports.len(), 3);

        tap_chord(&mut daemon, &mut app, &[KEY_LEFTMETA], KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_none());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert_eq!(daemon.0.captured_reports.len(), 3);

        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL, KEY_LEFTALT], KEY_DELETE);
        assert!(daemon.0.edit_report_armed_at.is_none());
        assert_eq!(daemon.0.captured_reports.len(), 3);
    }

    #[test]
    fn auto_report_on_edit_disarms_on_typing_shortcuts_reset_and_mouse() {
        use crate::keycodes::{
            BTN_LEFT, KEY_A, KEY_CAPSLOCK, KEY_END, KEY_ESC, KEY_HOME, KEY_LEFT, KEY_TAB, KEY_V,
            KEY_Z,
        };

        let (mut daemon, mut app) = make_auto_report_daemon();

        // Arrow + Space + printable keys + Backspace must NOT trigger.
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        app.press(" ab");
        daemon.run(&mut app);
        assert!(daemon.0.edit_report_armed_at.is_none());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert!(daemon.0.captured_reports.is_empty());

        // Arrow + suppressed double-space + Backspace must NOT trigger.
        app.press("test ");
        daemon.run(&mut app);
        tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL], KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_SPACE);
        assert!(daemon.0.edit_report_armed_at.is_none());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert!(daemon.0.captured_reports.is_empty());

        // Arrow + Ctrl+V / Ctrl+Z / Ctrl+A + Backspace must NOT trigger.
        for chord_key in [KEY_V, KEY_Z, KEY_A] {
            tap_key(&mut daemon, &mut app, KEY_LEFT);
            assert!(daemon.0.edit_report_armed_at.is_some());
            tap_chord(&mut daemon, &mut app, &[KEY_LEFTCTRL], chord_key);
            assert!(daemon.0.edit_report_armed_at.is_none(), "chord_key={chord_key}");
            tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
            assert!(daemon.0.captured_reports.is_empty(), "chord_key={chord_key}");
        }

        // Arrow + Esc / Enter / Tab / Home / End / mouse click / fallback key + Backspace must NOT trigger.
        for disarm_key in [
            KEY_ESC,
            KEY_ENTER,
            KEY_TAB,
            KEY_HOME,
            KEY_END,
            BTN_LEFT,
            KEY_CAPSLOCK,
        ] {
            tap_key(&mut daemon, &mut app, KEY_LEFT);
            assert!(daemon.0.edit_report_armed_at.is_some());
            tap_key(&mut daemon, &mut app, disarm_key);
            assert!(daemon.0.edit_report_armed_at.is_none(), "disarm_key={disarm_key}");
            tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
            assert!(daemon.0.captured_reports.is_empty(), "disarm_key={disarm_key}");
        }
    }

    #[test]
    fn auto_report_on_edit_clears_stale_arm_on_cooldown_expiry_and_disable() {
        use crate::keycodes::{KEY_DELETE, KEY_LEFT};

        let (mut daemon, mut app) = make_auto_report_daemon();

        // During 15s cooldown, Backspace and Delete both clear `edit_report_armed_at` instead of leaving it stale.
        daemon.0.last_auto_report_at = Some(Instant::now());
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(daemon.0.edit_report_armed_at.is_none());

        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        tap_key(&mut daemon, &mut app, KEY_DELETE);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Expired (>6s) arm is cleared without triggering.
        daemon.0.last_auto_report_at = None;
        daemon.0.edit_report_armed_at = Some(Instant::now() - Duration::from_secs(7));
        tap_key(&mut daemon, &mut app, KEY_BACKSPACE);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(daemon.0.edit_report_armed_at.is_none());

        // Pausing or disabling `auto_report_on_edit` clears any active arm and prevents arming.
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        daemon.0.apply_command("pause");
        assert!(daemon.0.edit_report_armed_at.is_none());
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_none());

        daemon.0.apply_command("resume");
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_some());
        daemon.0.apply_command("auto_report_on_edit off");
        assert!(daemon.0.edit_report_armed_at.is_none());
        tap_key(&mut daemon, &mut app, KEY_LEFT);
        assert!(daemon.0.edit_report_armed_at.is_none());
    }

    #[test]
    fn secure_input_activating_mid_word_clears_buffers_and_suppresses_idle_correction() {
        let mut daemon = make_test_daemon();
        daemon.config.auto_report_on_edit = true;
        let mut backend = MockBackend::new(Layout::Us);

        // 1. After a replacement + armed edit report, activating secure input clears all context,
        //    undo, and edit-report buffers.
        type_text(&mut daemon, &mut backend, "teh ");
        assert_eq!(backend.screen, "the ");
        assert!(daemon.last_replacement.is_some());
        assert!(!daemon.prev_words.is_empty());
        assert!(daemon.prev_word_entry.is_some());
        daemon.edit_report_armed_at = Some(Instant::now());

        daemon.secure_input_override = Some(true);
        daemon.try_idle_correction(&mut backend);
        assert!(daemon.word_buf.is_empty());
        assert!(daemon.prev_words.is_empty());
        assert!(daemon.prev_word_entry.is_none());
        assert!(daemon.prev_ambig_words.is_empty());
        assert!(daemon.last_replacement.is_none());
        assert!(daemon.edit_report_armed_at.is_none());
        assert!(daemon.last_key_at.is_none());

        // 2. Activating secure input mid-word clears the partial word and suppresses idle fixes.
        daemon.secure_input_override = Some(false);
        type_text(&mut daemon, &mut backend, "hello definately");
        assert_eq!(backend.screen, "the hello definately");
        assert!(!daemon.word_buf.is_empty());
        assert!(!daemon.prev_words.is_empty());
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));

        daemon.secure_input_override = Some(true);
        daemon.try_idle_correction(&mut backend);
        assert_eq!(backend.screen, "the hello definately");
        assert!(daemon.word_buf.is_empty());
        assert!(daemon.prev_words.is_empty());
        assert!(daemon.prev_word_entry.is_none());
        assert!(daemon.prev_ambig_words.is_empty());
        assert!(daemon.last_key_at.is_none());
    }

    #[test]
    fn secure_input_active_skips_rewrites_and_flight_recorder() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        let events_before = daemon.flight_recorder.event_count();
        let decisions_before = daemon.flight_recorder.decision_count();

        daemon.secure_input_override = Some(true);
        type_text(&mut daemon, &mut backend, "teh definately akuo ");

        assert_eq!(backend.screen, "teh definately akuo ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.layout_switches, 0);
        assert_eq!(daemon.switch_count, 0);
        assert_eq!(daemon.flight_recorder.event_count(), events_before);
        assert_eq!(daemon.flight_recorder.decision_count(), decisions_before);
        assert!(daemon.word_buf.is_empty());
        assert!(daemon.prev_words.is_empty());
    }

    #[test]
    fn typing_after_secure_input_disables_does_not_stitch_pre_secure_prefix() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);

        // Start a partial word before secure input turns on.
        type_text(&mut daemon, &mut backend, "te");
        assert_eq!(daemon.word_buf.len(), 2);

        // Enter secure input and type synthetic characters (must clear "te" and never buffer).
        daemon.secure_input_override = Some(true);
        type_text(&mut daemon, &mut backend, "q7z4");
        assert!(daemon.word_buf.is_empty());

        // Exit secure input: typing "h " must NOT stitch with pre-secure "te" into "teh" -> "the".
        daemon.secure_input_override = Some(false);
        type_text(&mut daemon, &mut backend, "h ");
        assert_eq!(backend.screen, "teq7z4h ");

        // Normal typo correction resumes cleanly for subsequent words.
        type_text(&mut daemon, &mut backend, "teh ");
        assert_eq!(backend.screen, "teq7z4h the ");
        assert!(daemon.word_buf.is_empty());
    }

    #[test]
    fn issue_reporting_and_flight_recorder_disabled_while_paused() {
        use crate::keycodes::{KEY_PAUSE, KEY_RIGHTCTRL};

        let (mut daemon, mut app) = make_auto_report_daemon();
        daemon.0.apply_command("pause");
        assert!(!daemon.0.enabled);

        let events_before = daemon.0.flight_recorder.event_count();
        app.press("abc ");
        daemon.run(&mut app);

        // Default double-tap Right Ctrl does not capture, shake, or record while paused.
        tap_key(&mut daemon, &mut app, KEY_RIGHTCTRL);
        tap_key(&mut daemon, &mut app, KEY_RIGHTCTRL);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(!daemon.0.pending_tray_shake);
        assert_eq!(daemon.0.flight_recorder.event_count(), events_before);

        // Single-key report hotkey also does not capture while paused.
        daemon.0.config.report_hotkey = "pause".to_string();
        tap_key(&mut daemon, &mut app, KEY_PAUSE);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(!daemon.0.pending_tray_shake);

        // Direct capture_issue_report call is also blocked while paused.
        daemon.0.capture_issue_report("Manual", "", None, &mut app);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(!daemon.0.pending_tray_shake);

        // A single tap while paused must not carry over after resuming.
        daemon.0.config.report_hotkey = "double_rctrl".to_string();
        tap_key(&mut daemon, &mut app, KEY_RIGHTCTRL);
        daemon.0.apply_command("resume");
        assert!(daemon.0.enabled);
        tap_key(&mut daemon, &mut app, KEY_RIGHTCTRL);
        assert!(daemon.0.captured_reports.is_empty());

        // A fresh double-tap after resuming captures normally.
        tap_key(&mut daemon, &mut app, KEY_RIGHTCTRL);
        assert_eq!(daemon.0.captured_reports, vec!["Double-tap Right Ctrl"]);
        assert!(daemon.0.pending_tray_shake);
        assert!(daemon.0.flight_recorder.event_count() > events_before);

        // Even if toggle_hotkey and report_hotkey share a single key, resuming via toggle
        // does not fire a report on the same keypress.
        daemon.0.captured_reports.clear();
        daemon.0.pending_tray_shake = false;
        daemon.0.config.toggle_hotkey = "pause".to_string();
        daemon.0.config.report_hotkey = "pause".to_string();
        daemon.0.apply_command("pause");
        tap_key(&mut daemon, &mut app, KEY_PAUSE);
        assert!(daemon.0.enabled);
        assert!(daemon.0.captured_reports.is_empty());
        assert!(!daemon.0.pending_tray_shake);
    }
}
