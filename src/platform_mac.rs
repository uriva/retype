//! macOS backend for retype using native CoreGraphics, Carbon TIS, CoreFoundation,
//! and ApplicationServices via raw `extern "C"` FFI (zero extra crates).
//!
//! - Permission check: `AXIsProcessTrusted()` / `AXIsProcessTrustedWithOptions()`.
//! - Global input monitor: `CGEventTapCreate` (`kCGSessionEventTap`, `kCGEventTapOptionDefault`),
//!   passive except while a correction is being sent, when [`MacHookState`] holds new typing
//!   back and re-sends it after the tap observes the final posted synthetic event.
//! - Active layout & switching: Carbon `TISCopyCurrentKeyboardInputSource` /
//!   `TISSelectInputSource` (switches directly to the target layout without hotkey conflicts).
//! - Key injection: `CGEventCreateKeyboardEvent` (private event source) + `CGEventPost`.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::keycodes::*;

/// `'ASW1'` magic tag stamped onto `kCGEventSourceUserData` for Retype's own synthetic CGEvents.
pub const RETYPE_MAGIC: i64 = 0x4153_5731;
/// Magic tag stamped onto `kCGEventSourceUserData` for user keys re-sent by Retype after a hold.
pub const RETYPE_REPLAY_MAGIC: i64 = 0x4153_5732;

const OWN_DRAIN_PREFIX: u64 = 0x4153_5741;
const REPLAY_DRAIN_PREFIX: u64 = 0x4153_5742;

/// Hard limit on holding typing back, enforced by the event tap itself.
pub const MAX_HOLD: Duration = Duration::from_millis(1000);

/// Bounded wait for `tap_callback` to observe the final posted synthetic event before
/// releasing a hold, so a disabled or dropped tap can never deadlock typing.
pub const DRAIN_TIMEOUT: Duration = Duration::from_millis(200);

/// Minimum interval between Accessibility permission / `CGEventTap` retry checks
/// when the monitor started before Accessibility was granted.
pub const ACCESSIBILITY_RETRY_INTERVAL: Duration = Duration::from_millis(500);

const MAC_KEY_RETURN: u16 = 0x24;
const MAC_KEY_BACKSPACE: u16 = 0x33;
const MAC_KEY_LEFTSHIFT: u16 = 0x38;
const MAC_KEY_RIGHTSHIFT: u16 = 0x3C;

pub const CG_FLAG_ALPHA_SHIFT: u64 = 1 << 16;
pub const CG_FLAG_SHIFT: u64 = 1 << 17;
pub const CG_FLAG_CONTROL: u64 = 1 << 18;
pub const CG_FLAG_ALTERNATE: u64 = 1 << 19;
pub const CG_FLAG_COMMAND: u64 = 1 << 20;
const SHORTCUT_FLAGS: u64 = CG_FLAG_CONTROL | CG_FLAG_ALTERNATE | CG_FLAG_COMMAND;

/// Throttles repeated retry attempts (e.g. polling `AXIsProcessTrusted` / recreating
/// `CGEventTap` after first-launch permission grant) so the daemon never tight-loops.
#[derive(Debug, Clone)]
pub struct RetryThrottle {
    interval: Duration,
    last_attempt: Option<Instant>,
}

impl RetryThrottle {
    pub fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_attempt: None,
        }
    }

    /// Create a throttle that treats `now` as an already-performed initial attempt,
    /// so the first retry waits a full `interval`.
    pub fn started_at(interval: Duration, now: Instant) -> Self {
        Self {
            interval,
            last_attempt: Some(now),
        }
    }

    /// Returns `true` and records `now` if at least `interval` has elapsed since the
    /// previous recorded attempt (or if no attempt has been recorded yet).
    pub fn allow(&mut self, now: Instant) -> bool {
        if let Some(last) = self.last_attempt {
            if now.saturating_duration_since(last) < self.interval {
                return false;
            }
        }
        self.last_attempt = Some(now);
        true
    }
}

/// Platform-normalized key / pointer event produced by [`MacInputMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacKeyEvent {
    pub code: u16,
    pub value: i32, // 0 = up, 1 = down
    pub timestamp_us: u64,
}

/// CoreGraphics keyboard event kind captured and re-sent by the macOS tap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacRawEventKind {
    KeyDown,
    KeyUp,
    FlagsChanged,
}

/// One macOS keyboard event with everything needed to re-send it unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacRawKey {
    pub mac_code: u16,
    pub kind: MacRawEventKind,
    pub flags: u64,
}

impl MacRawKey {
    pub fn key_down(mac_code: u16, flags: u64) -> Self {
        Self {
            mac_code,
            kind: MacRawEventKind::KeyDown,
            flags,
        }
    }

    pub fn key_up(mac_code: u16, flags: u64) -> Self {
        Self {
            mac_code,
            kind: MacRawEventKind::KeyUp,
            flags,
        }
    }

    pub fn flags_changed(mac_code: u16, flags: u64) -> Self {
        Self {
            mac_code,
            kind: MacRawEventKind::FlagsChanged,
            flags,
        }
    }

    /// True for a `KeyUp` or a modifier `FlagsChanged` whose modifier bit is now cleared.
    pub fn is_release(&self) -> bool {
        match self.kind {
            MacRawEventKind::KeyDown => false,
            MacRawEventKind::KeyUp => true,
            MacRawEventKind::FlagsChanged => mac_to_evdev(self.mac_code)
                .and_then(modifier_flag_for_evdev)
                .is_some_and(|bit| (self.flags & bit) == 0),
        }
    }

    /// Convert to a platform-normalized [`MacKeyEvent`] for the daemon queue.
    pub fn to_key_event(&self) -> Option<MacKeyEvent> {
        self.to_key_event_at(0)
    }

    /// Convert to a platform-normalized [`MacKeyEvent`] carrying an OS microsecond timestamp.
    pub fn to_key_event_at(&self, timestamp_us: u64) -> Option<MacKeyEvent> {
        let code = mac_to_evdev(self.mac_code)?;
        let value = match self.kind {
            MacRawEventKind::KeyDown => 1,
            MacRawEventKind::KeyUp => 0,
            MacRawEventKind::FlagsChanged => {
                let bit = modifier_flag_for_evdev(code)?;
                i32::from((self.flags & bit) != 0)
            }
        };
        Some(MacKeyEvent {
            code,
            value,
            timestamp_us,
        })
    }
}

/// Origin of a `CGEvent` observed by `tap_callback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacKeySource {
    Typing,
    Replayed,
    Own,
}

/// Decisions returned by [`MacHookState::on_key`] to `tap_callback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapAction {
    pub swallow: bool,
    pub wake_queue: bool,
    pub wake_drain: bool,
}

pub fn encode_own_drain(seq: u32) -> i64 {
    debug_assert_ne!(seq, 0);
    ((OWN_DRAIN_PREFIX << 32) | u64::from(seq)) as i64
}

pub fn encode_replay_drain(seq: u32) -> i64 {
    debug_assert_ne!(seq, 0);
    ((REPLAY_DRAIN_PREFIX << 32) | u64::from(seq)) as i64
}

/// Classify a `CGEvent`'s `kCGEventSourceUserData` into its source and optional drain barrier token.
pub fn classify_user_data(user_data: i64) -> (MacKeySource, Option<u32>) {
    if user_data == RETYPE_MAGIC {
        return (MacKeySource::Own, None);
    }
    if user_data == RETYPE_REPLAY_MAGIC {
        return (MacKeySource::Replayed, None);
    }
    let raw = user_data as u64;
    let prefix = raw >> 32;
    let seq = (raw & 0xFFFF_FFFF) as u32;
    if seq != 0 {
        if prefix == OWN_DRAIN_PREFIX {
            return (MacKeySource::Own, Some(seq));
        }
        if prefix == REPLAY_DRAIN_PREFIX {
            return (MacKeySource::Replayed, Some(seq));
        }
    }
    (MacKeySource::Typing, None)
}

/// Build the ordered `(MacRawKey, user_data)` sequence for a macOS replacement batch:
/// `backspaces` taps of macOS Delete (`0x33`), `keys` with explicit Shift flags,
/// then `pending` re-sent with their original `CGEventFlags` as replayed user typing.
///
/// When `drain_seq` is `Some(seq)` (nonzero) and the resulting sequence is non-empty,
/// the final event's `user_data` carries the drain barrier token.
pub fn build_mac_replace_batch(
    backspaces: usize,
    keys: &[KeyStroke],
    pending: &[MacRawKey],
    drain_seq: Option<u32>,
) -> Option<Vec<(MacRawKey, i64)>> {
    let mut seq = Vec::with_capacity(backspaces * 2 + keys.len() * 2 + pending.len());
    for _ in 0..backspaces {
        seq.push((MacRawKey::key_down(MAC_KEY_BACKSPACE, 0), RETYPE_MAGIC));
        seq.push((MacRawKey::key_up(MAC_KEY_BACKSPACE, 0), RETYPE_MAGIC));
    }
    for ks in keys {
        let mac = evdev_to_mac(ks.code)?;
        let flags = if ks.shift { CG_FLAG_SHIFT } else { 0 };
        seq.push((MacRawKey::key_down(mac, flags), RETYPE_MAGIC));
        seq.push((MacRawKey::key_up(mac, flags), RETYPE_MAGIC));
    }
    for &raw in pending {
        seq.push((raw, RETYPE_REPLAY_MAGIC));
    }
    if let (Some(token), Some((_, last_tag))) = (drain_seq.filter(|&s| s != 0), seq.last_mut()) {
        *last_tag = if *last_tag == RETYPE_REPLAY_MAGIC {
            encode_replay_drain(token)
        } else {
            encode_own_drain(token)
        };
    }
    Some(seq)
}

fn non_shift_mod_bit(code: u16) -> u8 {
    match code {
        KEY_LEFTCTRL => 1 << 0,
        KEY_RIGHTCTRL => 1 << 1,
        KEY_LEFTALT => 1 << 2,
        KEY_RIGHTALT => 1 << 3,
        KEY_LEFTMETA => 1 << 4,
        KEY_RIGHTMETA => 1 << 5,
        _ => 0,
    }
}

/// Map an evdev modifier keycode to its CoreGraphics `CGEventFlags` bit.
pub fn modifier_flag_for_evdev(ev_code: u16) -> Option<u64> {
    Some(match ev_code {
        KEY_LEFTSHIFT | KEY_RIGHTSHIFT => CG_FLAG_SHIFT,
        KEY_LEFTCTRL | KEY_RIGHTCTRL => CG_FLAG_CONTROL,
        KEY_LEFTALT | KEY_RIGHTALT => CG_FLAG_ALTERNATE,
        KEY_LEFTMETA | KEY_RIGHTMETA => CG_FLAG_COMMAND,
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueuedMacEvent {
    ev: MacKeyEvent,
    raw: Option<MacRawKey>,
}

/// Everything the macOS `CGEventTap` decides, kept free of CoreGraphics FFI so every state
/// transition and async drain-barrier race can be unit-tested on any OS.
///
/// A key is either passed to the app and queued for the daemon, or held back from both.
/// Held keys are re-sent when the hold ends and come back as [`MacKeySource::Replayed`].
/// Because `CGEventPost` is asynchronous, the last event in every posted batch carries a
/// unique drain token; the hold does not release until `tap_callback` observes that token
/// and no new physical keys were held in the meantime.
pub struct MacHookState {
    queue: VecDeque<QueuedMacEvent>,
    held: Vec<MacRawKey>,
    /// Taken from `held` and currently in flight through `CGEventPost`.
    replaying: Vec<MacRawKey>,
    /// macOS keycodes with an unmatched key-down already in `queue` when `begin_hold` started:
    /// `replace_batch` will re-send their key-down, so their key-up must wait until after.
    pending_downs: Vec<u16>,
    hold_until: Option<Instant>,
    /// Set if a mouse click or tap-disable event arrived during the active hold.
    hold_invalidated: bool,
    /// Drain token of the last event posted by `replace_batch` or `next_replay_batch`
    /// that `tap_callback` has not observed yet.
    pending_drain: Option<u32>,
    drain_seq: u32,
    /// Bitmask of currently held non-shift modifiers (Ctrl/Alt/Meta).
    held_non_shift_mods: u8,
    /// Mirrors `RetypeDaemon::enabled`: when paused, never withhold Enter.
    enabled: bool,
    /// The last key typed was part of a word.
    word_open: bool,
    /// The Enter that ended a word is being kept from the app: an app that sends on Enter
    /// would otherwise send the word before it could be corrected. The daemon already has
    /// the event, so the re-sent key isn't queued again.
    enter_withheld: bool,
}

impl MacHookState {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::with_capacity(128),
            held: Vec::with_capacity(128),
            replaying: Vec::with_capacity(128),
            pending_downs: Vec::with_capacity(16),
            hold_until: None,
            hold_invalidated: false,
            pending_drain: None,
            drain_seq: 0,
            held_non_shift_mods: 0,
            enabled: true,
            word_open: false,
            enter_withheld: false,
        }
    }

    fn alloc_drain_token(&mut self) -> u32 {
        self.drain_seq = self.drain_seq.wrapping_add(1);
        if self.drain_seq == 0 {
            self.drain_seq = 1;
        }
        self.drain_seq
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.word_open = false;
        }
    }

    pub fn queue_is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn pop_queued(&mut self) -> Option<MacKeyEvent> {
        self.queue.pop_front().map(|q| q.ev)
    }

    pub fn pending_drain(&self) -> Option<u32> {
        self.pending_drain
    }

    pub fn clear_pending_drain(&mut self) {
        self.pending_drain = None;
    }

    pub fn is_holding(&self, now: Instant) -> bool {
        self.hold_until.is_some_and(|until| now < until)
    }

    pub fn hold_intact(&self, now: Instant) -> bool {
        self.is_holding(now) && !self.hold_invalidated
    }

    /// Process a keyboard event (`KeyDown`, `KeyUp`, or `FlagsChanged`) in `tap_callback`.
    pub fn on_key(
        &mut self,
        key: MacRawKey,
        source: MacKeySource,
        drain_token: Option<u32>,
        now: Instant,
    ) -> TapAction {
        self.on_key_timed(key, source, drain_token, now, 0)
    }

    /// Process a keyboard event carrying a CoreGraphics microsecond timestamp.
    pub fn on_key_timed(
        &mut self,
        key: MacRawKey,
        source: MacKeySource,
        drain_token: Option<u32>,
        now: Instant,
        timestamp_us: u64,
    ) -> TapAction {
        let wake_drain = drain_token.is_some() && self.pending_drain == drain_token;
        if wake_drain {
            self.pending_drain = None;
        }
        match source {
            MacKeySource::Own => {
                return TapAction {
                    swallow: false,
                    wake_queue: false,
                    wake_drain,
                };
            }
            MacKeySource::Typing if self.must_wait(key, now) => {
                self.held.push(key);
                return TapAction {
                    swallow: true,
                    wake_queue: false,
                    wake_drain,
                };
            }
            MacKeySource::Typing
                if self.enabled
                    && key.mac_code == MAC_KEY_RETURN
                    && key.kind == MacRawEventKind::KeyDown
                    && self.word_open
                    && self.held_non_shift_mods == 0
                    && (key.flags & SHORTCUT_FLAGS) == 0
                    && self.held.is_empty() =>
            {
                self.word_open = false;
                self.enter_withheld = true;
                self.hold_until = Some(now + MAX_HOLD);
                self.hold_invalidated = false;
                self.held.push(key);
                self.queue.push_back(QueuedMacEvent {
                    ev: MacKeyEvent {
                        code: KEY_ENTER,
                        value: 1,
                        timestamp_us,
                    },
                    raw: Some(key),
                });
                return TapAction {
                    swallow: true,
                    wake_queue: true,
                    wake_drain,
                };
            }
            MacKeySource::Replayed
                if key.mac_code == MAC_KEY_RETURN
                    && key.kind == MacRawEventKind::KeyDown
                    && self.enter_withheld =>
            {
                self.enter_withheld = false;
                return TapAction {
                    swallow: false,
                    wake_queue: false,
                    wake_drain,
                };
            }
            _ => {}
        }

        let mut wake_queue = false;
        if let Some(ev) = key.to_key_event_at(timestamp_us) {
            let mod_bit = non_shift_mod_bit(ev.code);
            if mod_bit != 0 {
                if ev.value == 0 {
                    self.held_non_shift_mods &= !mod_bit;
                } else {
                    self.held_non_shift_mods |= mod_bit;
                    self.word_open = false;
                }
            } else if ev.value == 1 && !is_shift_key(ev.code) {
                self.word_open = is_printable_key(ev.code)
                    && (key.flags & SHORTCUT_FLAGS) == 0
                    && self.held_non_shift_mods == 0;
            }
            self.queue.push_back(QueuedMacEvent { ev, raw: Some(key) });
            wake_queue = true;
        }
        TapAction {
            swallow: false,
            wake_queue,
            wake_drain,
        }
    }

    /// Mouse clicks always pass through to the app, reset `word_open`, and invalidate any
    /// in-progress hold so a correction cannot land in a newly focused target.
    pub fn on_mouse_down(&mut self, btn_code: u16, now: Instant) {
        self.word_open = false;
        if self.is_holding(now) {
            self.hold_invalidated = true;
        }
        self.queue.push_back(QueuedMacEvent {
            ev: MacKeyEvent {
                code: btn_code,
                value: 1,
                timestamp_us: 0,
            },
            raw: None,
        });
    }

    /// Handle `kCGEventTapDisabledByTimeout` / `kCGEventTapDisabledByUserInput`:
    /// invalidate any pending hold and unblock any drain wait cleanly.
    /// Returns `true` if a drain waiter should be woken.
    pub fn on_tap_disabled(&mut self) -> bool {
        self.hold_invalidated = true;
        self.pending_drain.take().is_some()
    }

    /// Clear active hold, queued events, and modifier/word tracking when macOS Secure Event
    /// Input becomes active, without replaying stale held keys into the secure field.
    /// Returns `true` if a pending drain waiter should be woken.
    pub fn on_secure_input(&mut self) -> bool {
        self.queue.clear();
        self.held.clear();
        self.replaying.clear();
        self.pending_downs.clear();
        self.hold_until = None;
        self.hold_invalidated = true;
        self.held_non_shift_mods = 0;
        self.word_open = false;
        self.enter_withheld = false;
        self.pending_drain.take().is_some()
    }

    /// Clear hold/drain state when shutting down the monitor.
    pub fn reset_hold(&mut self) {
        self.hold_until = None;
        self.hold_invalidated = false;
        self.pending_drain = None;
        self.pending_downs.clear();
        self.held.clear();
        self.replaying.clear();
        self.enter_withheld = false;
    }

    /// True while the Enter that ended the current word hasn't reached the app. Restarts the
    /// time limit, so the caller has a full hold to correct the word in.
    pub fn trigger_withheld(&mut self, now: Instant) -> bool {
        let withheld = self.enter_withheld
            && self.is_holding(now)
            && self.held.first().is_some_and(|k| {
                k.mac_code == MAC_KEY_RETURN && k.kind == MacRawEventKind::KeyDown
            });
        if withheld {
            self.hold_until = Some(now + MAX_HOLD);
        }
        withheld
    }

    /// True while a withheld Enter is still sitting in `queue` waiting for the daemon to pop it.
    /// An earlier edit's `end_hold` must leave it withheld until the daemon reaches it.
    pub fn enter_still_queued(&self) -> bool {
        self.enter_withheld
            && self
                .queue
                .iter()
                .any(|q| q.ev.code == KEY_ENTER && q.ev.value == 1)
    }

    /// Called by `end_hold`: returns `false` if a queued withheld Enter still owns the hold.
    pub fn should_release_hold(&mut self) -> bool {
        if self.enter_still_queued() {
            self.pending_downs.clear();
            return false;
        }
        true
    }

    fn must_wait(&self, key: MacRawKey, now: Instant) -> bool {
        if !key.is_release() {
            return self.is_holding(now);
        }
        // A key-up follows its key-down: passed through if the app got the key-down (and
        // `replace_batch` won't re-send it), held if the key-down is still waiting or in
        // `pending_downs` (otherwise the replayed key-down would leave the key stuck).
        // Shift releases are always held during a hold so letters waiting behind them keep
        // their Shift state and daemon tracking stays in order.
        let last = self
            .replaying
            .iter()
            .chain(&self.held)
            .rev()
            .find(|k| k.mac_code == key.mac_code);
        last.is_some_and(|k| !k.is_release())
            || (self.is_holding(now)
                && (matches!(key.mac_code, MAC_KEY_LEFTSHIFT | MAC_KEY_RIGHTSHIFT)
                    || self.pending_downs.contains(&key.mac_code)))
    }

    /// Start holding. Returns the events the app already has but the daemon hasn't processed;
    /// they remain queued until `prepare_replace_batch` consumes them.
    pub fn begin_hold(&mut self, now: Instant) -> Vec<MacKeyEvent> {
        self.hold_until = Some(now + MAX_HOLD);
        self.hold_invalidated = false;
        self.pending_downs.clear();
        for item in &self.queue {
            if let Some(raw) = item.raw {
                if !raw.is_release() {
                    if !self.pending_downs.contains(&raw.mac_code) {
                        self.pending_downs.push(raw.mac_code);
                    }
                } else {
                    self.pending_downs.retain(|&c| c != raw.mac_code);
                }
            }
        }
        self.queue.iter().map(|q| q.ev).collect()
    }

    /// Atomically verify the hold is intact, build the ordered `(MacRawKey, user_data)` sequence
    /// (with a drain token on the final event if non-empty), record `pending_drain`, and discard
    /// the consumed `pending_len` prefix from `queue`.
    pub fn prepare_replace_batch(
        &mut self,
        backspaces: usize,
        keys: &[KeyStroke],
        pending_len: usize,
        now: Instant,
    ) -> Option<Vec<(MacRawKey, i64)>> {
        if !self.hold_intact(now) || pending_len > self.queue.len() {
            return None;
        }
        let pending_raw: Vec<MacRawKey> = self
            .queue
            .iter()
            .take(pending_len)
            .map(|q| q.raw)
            .collect::<Option<Vec<_>>>()?;
        let will_emit = backspaces > 0 || !keys.is_empty() || !pending_raw.is_empty();
        let token = will_emit.then(|| self.alloc_drain_token());
        let batch = build_mac_replace_batch(backspaces, keys, &pending_raw, token)?;
        if let Some(tok) = token {
            self.pending_drain = Some(tok);
        }
        self.queue.drain(..pending_len);
        Some(batch)
    }

    /// Take the next held keys to re-send as replayed typing (with a drain token on the final
    /// event). Call after waiting for `pending_drain` until this returns empty: keys typed
    /// meanwhile remain held so they cannot overtake, and the hold ends in the same step that
    /// finds nothing left to send.
    pub fn next_replay_batch(&mut self) -> Vec<(MacRawKey, i64)> {
        self.replaying.clear();
        std::mem::swap(&mut self.held, &mut self.replaying);
        if self.replaying.is_empty() {
            self.hold_until = None;
            self.hold_invalidated = false;
            self.pending_downs.clear();
            self.enter_withheld = false;
            return Vec::new();
        }
        let token = self.alloc_drain_token();
        self.pending_drain = Some(token);
        let mut batch: Vec<(MacRawKey, i64)> = self
            .replaying
            .iter()
            .copied()
            .map(|raw| (raw, RETYPE_REPLAY_MAGIC))
            .collect();
        if let Some((_, last_tag)) = batch.last_mut() {
            *last_tag = encode_replay_drain(token);
        }
        batch
    }
}

impl Default for MacHookState {
    fn default() -> Self {
        Self::new()
    }
}

/// Wait up to `timeout` on `drain_cv` until `tap_callback` observes the pending drain token.
///
/// Returns `true` if no drain was pending or the token was observed before `timeout`; returns
/// `false` and clears `pending_drain` if `timeout` elapsed so a dropped/disabled tap can never
/// deadlock typing.
pub fn wait_for_drain_clear(
    state: &Mutex<MacHookState>,
    drain_cv: &Condvar,
    timeout: Duration,
) -> bool {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    if guard.pending_drain().is_none() {
        return true;
    }
    let deadline = Instant::now() + timeout;
    while guard.pending_drain().is_some() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            guard.clear_pending_drain();
            return false;
        }
        let (next, _) = drain_cv
            .wait_timeout(guard, left)
            .unwrap_or_else(|e| e.into_inner());
        guard = next;
    }
    true
}

/// Map a Linux evdev keycode to a macOS Carbon/CoreGraphics virtual keycode (`Events.h`).
pub fn evdev_to_mac(evdev_code: u16) -> Option<u16> {
    Some(match evdev_code {
        KEY_A => 0x00,
        KEY_S => 0x01,
        KEY_D => 0x02,
        KEY_F => 0x03,
        KEY_H => 0x04,
        KEY_G => 0x05,
        KEY_Z => 0x06,
        KEY_X => 0x07,
        KEY_C => 0x08,
        KEY_V => 0x09,
        KEY_B => 0x0B,
        KEY_Q => 0x0C,
        KEY_W => 0x0D,
        KEY_E => 0x0E,
        KEY_R => 0x0F,
        KEY_Y => 0x10,
        KEY_T => 0x11,
        KEY_1 => 0x12,
        KEY_2 => 0x13,
        KEY_3 => 0x14,
        KEY_4 => 0x15,
        KEY_6 => 0x16,
        KEY_5 => 0x17,
        KEY_EQUAL => 0x18,
        KEY_9 => 0x19,
        KEY_7 => 0x1A,
        KEY_MINUS => 0x1B,
        KEY_8 => 0x1C,
        KEY_0 => 0x1D,
        KEY_RIGHTBRACE => 0x1E,
        KEY_O => 0x1F,
        KEY_U => 0x20,
        KEY_LEFTBRACE => 0x21,
        KEY_I => 0x22,
        KEY_P => 0x23,
        KEY_ENTER => 0x24,
        KEY_L => 0x25,
        KEY_J => 0x26,
        KEY_APOSTROPHE => 0x27,
        KEY_K => 0x28,
        KEY_SEMICOLON => 0x29,
        KEY_BACKSLASH => 0x2A,
        KEY_COMMA => 0x2B,
        KEY_SLASH => 0x2C,
        KEY_N => 0x2D,
        KEY_M => 0x2E,
        KEY_DOT => 0x2F,
        KEY_TAB => 0x30,
        KEY_SPACE => 0x31,
        KEY_GRAVE => 0x32,
        KEY_BACKSPACE => 0x33,
        KEY_ESC => 0x35,
        KEY_RIGHTMETA => 0x36,
        KEY_LEFTMETA => 0x37,
        KEY_LEFTSHIFT => 0x38,
        KEY_CAPSLOCK => 0x39,
        KEY_LEFTALT => 0x3A,
        KEY_LEFTCTRL => 0x3B,
        KEY_RIGHTSHIFT => 0x3C,
        KEY_RIGHTALT => 0x3D,
        KEY_RIGHTCTRL => 0x3E,
        KEY_SCROLLLOCK => 0x6B, // macOS F14
        KEY_PAUSE => 0x71,      // macOS F15
        KEY_HOME => 0x73,
        KEY_PAGEUP => 0x74,
        KEY_DELETE => 0x75,
        KEY_END => 0x77,
        KEY_PAGEDOWN => 0x79,
        KEY_LEFT => 0x7B,
        KEY_RIGHT => 0x7C,
        KEY_DOWN => 0x7D,
        KEY_UP => 0x7E,
        _ => return None,
    })
}

/// Map a macOS Carbon/CoreGraphics virtual keycode back to a Linux evdev keycode.
pub fn mac_to_evdev(mac_code: u16) -> Option<u16> {
    Some(match mac_code {
        0x00 => KEY_A,
        0x01 => KEY_S,
        0x02 => KEY_D,
        0x03 => KEY_F,
        0x04 => KEY_H,
        0x05 => KEY_G,
        0x06 => KEY_Z,
        0x07 => KEY_X,
        0x08 => KEY_C,
        0x09 => KEY_V,
        0x0B => KEY_B,
        0x0C => KEY_Q,
        0x0D => KEY_W,
        0x0E => KEY_E,
        0x0F => KEY_R,
        0x10 => KEY_Y,
        0x11 => KEY_T,
        0x12 => KEY_1,
        0x13 => KEY_2,
        0x14 => KEY_3,
        0x15 => KEY_4,
        0x16 => KEY_6,
        0x17 => KEY_5,
        0x18 => KEY_EQUAL,
        0x19 => KEY_9,
        0x1A => KEY_7,
        0x1B => KEY_MINUS,
        0x1C => KEY_8,
        0x1D => KEY_0,
        0x1E => KEY_RIGHTBRACE,
        0x1F => KEY_O,
        0x20 => KEY_U,
        0x21 => KEY_LEFTBRACE,
        0x22 => KEY_I,
        0x23 => KEY_P,
        0x24 => KEY_ENTER,
        0x25 => KEY_L,
        0x26 => KEY_J,
        0x27 => KEY_APOSTROPHE,
        0x28 => KEY_K,
        0x29 => KEY_SEMICOLON,
        0x2A => KEY_BACKSLASH,
        0x2B => KEY_COMMA,
        0x2C => KEY_SLASH,
        0x2D => KEY_N,
        0x2E => KEY_M,
        0x2F => KEY_DOT,
        0x30 => KEY_TAB,
        0x31 => KEY_SPACE,
        0x32 => KEY_GRAVE,
        0x33 => KEY_BACKSPACE,
        0x35 => KEY_ESC,
        0x36 => KEY_RIGHTMETA,
        0x37 => KEY_LEFTMETA,
        0x38 => KEY_LEFTSHIFT,
        0x39 => KEY_CAPSLOCK,
        0x3A => KEY_LEFTALT,
        0x3B => KEY_LEFTCTRL,
        0x3C => KEY_RIGHTSHIFT,
        0x3D => KEY_RIGHTALT,
        0x3E => KEY_RIGHTCTRL,
        0x6B => KEY_SCROLLLOCK,
        0x71 => KEY_PAUSE,
        0x73 => KEY_HOME,
        0x74 => KEY_PAGEUP,
        0x75 => KEY_DELETE,
        0x77 => KEY_END,
        0x79 => KEY_PAGEDOWN,
        0x7B => KEY_LEFT,
        0x7C => KEY_RIGHT,
        0x7D => KEY_DOWN,
        0x7E => KEY_UP,
        _ => return None,
    })
}

/// Map macOS Carbon TIS input source IDs to [`Layout`] codes.
pub fn parse_mac_input_source_id(source_id: &str) -> Option<Layout> {
    let low = source_id.to_lowercase();
    if low.contains("hebrew") {
        // Phonetic Hebrew-QWERTY uses a different keymap than standard Israeli layout.
        if low.contains("qwerty") {
            return None;
        }
        return Some(Layout::Il);
    }
    if low.contains("russian") {
        // Phonetic / QWERTY Russian uses a different keymap than standard ЙЦУКЕН.
        if low.contains("phonetic") || low.contains("qwerty") {
            return None;
        }
        return Some(Layout::Ru);
    }
    if low.contains(".us")
        || low.contains(".abc")
        || low.contains("british")
        || low.contains("australian")
        || low.contains("canadian")
        || low.contains("english")
    {
        if low.contains("azerty") || low.contains("qwertz") {
            return None;
        }
        return Some(Layout::Us);
    }
    None
}

// ============================================================================
// macOS native implementation (CoreGraphics + Carbon TIS + CoreFoundation + AX)
// ============================================================================

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::sync::{Arc, MutexGuard};
    use std::thread;

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFBooleanRef = *const c_void;
    type CFRunLoopRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFMachPortRef = *mut c_void;
    type TISInputSourceRef = *const c_void;
    type CGEventRef = *mut c_void;
    type CGEventTapProxy = *mut c_void;
    type CGEventSourceRef = *mut c_void;

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;
    const K_CG_EVENT_SOURCE_STATE_PRIVATE: i32 = -1;
    const K_CG_EVENT_SOURCE_STATE_HID_SYSTEM: i32 = 1;

    const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
    const K_CG_EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_KEY_UP: u32 = 11;
    const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;
    const K_CG_EVENT_OTHER_MOUSE_DOWN: u32 = 25;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;
    const K_CG_EVENT_SOURCE_USER_DATA: u32 = 42;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    type CGEventTapCallBack = extern "C" fn(
        proxy: CGEventTapProxy,
        etype: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFRunLoopCommonModes: CFStringRef;
        static kCFRunLoopDefaultMode: CFStringRef;
        static kCFBooleanTrue: CFBooleanRef;

        fn CFRelease(cf: CFTypeRef);
        fn CFEqual(cf1: CFTypeRef, cf2: CFTypeRef) -> bool;
        fn CFBooleanGetValue(boolean: CFBooleanRef) -> bool;
        fn CFDictionaryCreate(
            allocator: CFTypeRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CFArrayGetCount(the_array: CFArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: isize) -> CFTypeRef;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopRun();
        fn CFRunLoopRunInMode(
            mode: CFStringRef,
            seconds: f64,
            return_after_source_handled: bool,
        ) -> i32;
        fn CFRunLoopStop(rl: CFRunLoopRef);
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFMachPortCreateRunLoopSource(
            allocator: CFTypeRef,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        static kAXTrustedCheckOptionPrompt: CFStringRef;

        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> bool;
    }

    #[link(name = "Carbon", kind = "framework")]
    extern "C" {
        static kTISPropertyInputSourceID: CFStringRef;
        static kTISPropertyInputSourceCategory: CFStringRef;
        static kTISCategoryKeyboardInputSource: CFStringRef;
        static kTISPropertyInputSourceIsSelectCapable: CFStringRef;

        fn TISCopyCurrentKeyboardInputSource() -> TISInputSourceRef;
        fn TISCreateInputSourceList(
            properties: CFDictionaryRef,
            include_all_installed: bool,
        ) -> CFArrayRef;
        fn TISGetInputSourceProperty(
            input_source: TISInputSourceRef,
            property_key: CFStringRef,
        ) -> CFTypeRef;
        fn TISSelectInputSource(input_source: TISInputSourceRef) -> i32;
        fn IsSecureEventInputEnabled() -> u8;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: u64,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetTimestamp(event: CGEventRef) -> u64;
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
        fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
        fn CGEventGetFlags(event: CGEventRef) -> u64;
        fn CGEventSetFlags(event: CGEventRef, flags: u64);
        fn CGEventSetType(event: CGEventRef, etype: u32);
        fn CGEventSourceCreate(state_id: i32) -> CGEventSourceRef;
        fn CGEventCreateKeyboardEvent(
            source: CGEventSourceRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CGEventRef;
        fn CGEventPost(tap: u32, event: CGEventRef);
        fn CGEventSourceFlagsState(state_id: i32) -> u64;
    }

    /// Check macOS Accessibility permission (optionally opening the system prompt).
    pub fn is_accessibility_trusted(prompt: bool) -> bool {
        unsafe {
            if !prompt {
                return AXIsProcessTrusted();
            }
            let key: CFTypeRef = kAXTrustedCheckOptionPrompt as CFTypeRef;
            let val: CFTypeRef = kCFBooleanTrue as CFTypeRef;
            let opts = CFDictionaryCreate(ptr::null(), &key, &val, 1, ptr::null(), ptr::null());
            if opts.is_null() {
                return AXIsProcessTrusted();
            }
            let trusted = AXIsProcessTrustedWithOptions(opts);
            CFRelease(opts);
            trusted
        }
    }

    /// Check whether macOS Secure Event Input is currently enabled (e.g. password fields,
    /// password managers, or terminals with Secure Keyboard Entry).
    pub fn is_secure_input_active() -> bool {
        unsafe { IsSecureEventInputEnabled() != 0 }
    }

    fn cfstring_to_string(cf_str: CFStringRef) -> String {
        if cf_str.is_null() {
            return String::new();
        }
        let mut buf = [0u8; 256];
        let ok = unsafe {
            CFStringGetCString(
                cf_str,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
            )
        };
        if !ok {
            return String::new();
        }
        unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned()
    }

    fn pump_main_runloop() {
        unsafe {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, true);
        }
    }

    unsafe fn is_selectable_keyboard_source(src: TISInputSourceRef) -> bool {
        let cat = TISGetInputSourceProperty(src, kTISPropertyInputSourceCategory);
        if cat.is_null() || !CFEqual(cat, kTISCategoryKeyboardInputSource as CFTypeRef) {
            return false;
        }
        let sel = TISGetInputSourceProperty(src, kTISPropertyInputSourceIsSelectCapable);
        if sel.is_null() || !CFBooleanGetValue(sel as CFBooleanRef) {
            return false;
        }
        true
    }

    /// Tracks and switches macOS keyboard input sources via Carbon TIS.
    pub struct MacLayoutManager;

    impl MacLayoutManager {
        pub fn new() -> Self {
            Self
        }

        pub fn get_current_layout(&self) -> Option<Layout> {
            pump_main_runloop();
            unsafe {
                let src = TISCopyCurrentKeyboardInputSource();
                if src.is_null() {
                    return None;
                }
                let prop = TISGetInputSourceProperty(src, kTISPropertyInputSourceID);
                let layout = parse_mac_input_source_id(&cfstring_to_string(prop as CFStringRef));
                CFRelease(src);
                layout
            }
        }

        pub fn get_sources(&self) -> Vec<Layout> {
            pump_main_runloop();
            let mut out = Vec::new();
            unsafe {
                let arr = TISCreateInputSourceList(ptr::null(), false);
                if arr.is_null() {
                    return out;
                }
                let n = CFArrayGetCount(arr);
                for i in 0..n {
                    let src = CFArrayGetValueAtIndex(arr, i) as TISInputSourceRef;
                    if src.is_null() || !is_selectable_keyboard_source(src) {
                        continue;
                    }
                    let prop = TISGetInputSourceProperty(src, kTISPropertyInputSourceID);
                    if let Some(code) =
                        parse_mac_input_source_id(&cfstring_to_string(prop as CFStringRef))
                    {
                        if !out.contains(&code) {
                            out.push(code);
                        }
                    }
                }
                CFRelease(arr);
            }
            out
        }

        pub fn preferred_switch_method(&self) -> &'static str {
            "carbon_tis"
        }

        pub fn switch_to(
            &self,
            target_layout: Layout,
            mut pump_fn: Option<&mut dyn FnMut()>,
            timeout_ms: f64,
            settle_ms: f64,
        ) -> bool {
            if self.get_current_layout() == Some(target_layout) {
                return true;
            }
            let selected = unsafe {
                let arr = TISCreateInputSourceList(ptr::null(), false);
                if arr.is_null() {
                    return false;
                }
                let mut ok = false;
                let n = CFArrayGetCount(arr);
                for i in 0..n {
                    let src = CFArrayGetValueAtIndex(arr, i) as TISInputSourceRef;
                    if src.is_null() || !is_selectable_keyboard_source(src) {
                        continue;
                    }
                    let prop = TISGetInputSourceProperty(src, kTISPropertyInputSourceID);
                    if parse_mac_input_source_id(&cfstring_to_string(prop as CFStringRef))
                        == Some(target_layout)
                        && TISSelectInputSource(src) == 0
                    {
                        ok = true;
                        break;
                    }
                }
                CFRelease(arr);
                ok
            };
            if !selected {
                return false;
            }
            // Give macOS foreground apps a little extra settle time after TISSelectInputSource.
            let effective_settle_ms = settle_ms.max(40.0);
            let deadline = Instant::now() + Duration::from_secs_f64((timeout_ms / 1000.0).max(0.0));
            while Instant::now() < deadline {
                if let Some(ref mut f) = pump_fn {
                    f();
                }
                thread::sleep(Duration::from_millis(5));
                if self.get_current_layout() == Some(target_layout) {
                    if effective_settle_ms > 0.0 {
                        thread::sleep(Duration::from_secs_f64(effective_settle_ms / 1000.0));
                    }
                    return true;
                }
            }
            self.get_current_layout() == Some(target_layout)
        }
    }

    impl Default for MacLayoutManager {
        fn default() -> Self {
            Self::new()
        }
    }

    struct TapContext {
        state: Mutex<MacHookState>,
        queue_cv: Condvar,
        drain_cv: Condvar,
        /// Serializes replay loops so concurrent callers cannot interleave `CGEventPost`.
        replay: Mutex<()>,
        tap_port: AtomicPtr<c_void>,
        runloop: AtomicPtr<c_void>,
        tap_failed: AtomicBool,
    }

    impl TapContext {
        fn state(&self) -> MutexGuard<'_, MacHookState> {
            self.state.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn clear_for_secure_input(&self) {
            let wake_drain = self.state().on_secure_input();
            if wake_drain {
                self.drain_cv.notify_all();
            }
        }

        /// Wait (bounded by `timeout`) until `tap_callback` observes the pending drain token.
        /// While waiting, `hold_until` stays active so new physical keys cannot overtake
        /// still-in-flight `CGEventPost` events.
        fn wait_for_pending_drain(&self, timeout: Duration) {
            if self.tap_failed.load(Ordering::Acquire)
                || self.tap_port.load(Ordering::Acquire).is_null()
            {
                self.state().clear_pending_drain();
                return;
            }
            let _ = wait_for_drain_clear(&self.state, &self.drain_cv, timeout);
        }

        /// Wait for any in-flight batch to clear the event tap, then re-send held keys in a
        /// loop until the tap has seen the final replayed event and no new keys arrived.
        fn replay_held(&self, vkbd: &MacVirtualKeyboard) {
            let _replay = self.replay.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if is_secure_input_active() {
                    self.clear_for_secure_input();
                    return;
                }
                self.wait_for_pending_drain(DRAIN_TIMEOUT);
                if is_secure_input_active() {
                    self.clear_for_secure_input();
                    return;
                }
                let batch = {
                    let mut state = self.state();
                    state.next_replay_batch()
                };
                if batch.is_empty() {
                    return;
                }
                if !vkbd.post_batch(&batch) {
                    self.clear_for_secure_input();
                    return;
                }
            }
        }
    }

    extern "C" fn tap_callback(
        _proxy: CGEventTapProxy,
        etype: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if user_info.is_null() {
            return event;
        }
        let ctx = unsafe { &*(user_info as *const TapContext) };

        if etype == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
            || etype == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
        {
            let tap = ctx.tap_port.load(Ordering::Acquire);
            if !tap.is_null() {
                unsafe { CGEventTapEnable(tap, true) };
            }
            let wake_drain = {
                let mut state = ctx.state();
                state.on_tap_disabled()
            };
            if wake_drain {
                ctx.drain_cv.notify_all();
            }
            return event;
        }

        if etype == K_CG_EVENT_LEFT_MOUSE_DOWN
            || etype == K_CG_EVENT_RIGHT_MOUSE_DOWN
            || etype == K_CG_EVENT_OTHER_MOUSE_DOWN
        {
            if is_secure_input_active() {
                ctx.clear_for_secure_input();
                return event;
            }
            let btn = match etype {
                K_CG_EVENT_LEFT_MOUSE_DOWN => BTN_LEFT,
                K_CG_EVENT_RIGHT_MOUSE_DOWN => BTN_RIGHT,
                _ => BTN_MIDDLE,
            };
            {
                let mut state = ctx.state();
                state.on_mouse_down(btn, Instant::now());
            }
            ctx.queue_cv.notify_one();
            return event;
        }

        let kind = match etype {
            K_CG_EVENT_KEY_DOWN => MacRawEventKind::KeyDown,
            K_CG_EVENT_KEY_UP => MacRawEventKind::KeyUp,
            K_CG_EVENT_FLAGS_CHANGED => MacRawEventKind::FlagsChanged,
            _ => return event,
        };

        let user_data = unsafe { CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_USER_DATA) };
        let (source, drain_token) = classify_user_data(user_data);
        if source == MacKeySource::Own && drain_token.is_none() {
            return event;
        }
        if is_secure_input_active() {
            ctx.clear_for_secure_input();
            return event;
        }

        let mac_code =
            unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) } as u16;
        let flags = unsafe { CGEventGetFlags(event) };
        let timestamp_us = unsafe { CGEventGetTimestamp(event) } / 1_000;
        let raw = MacRawKey {
            mac_code,
            kind,
            flags,
        };

        let action = {
            let mut state = ctx.state();
            state.on_key_timed(raw, source, drain_token, Instant::now(), timestamp_us)
        };
        if action.wake_drain {
            ctx.drain_cv.notify_all();
        }
        if action.wake_queue {
            ctx.queue_cv.notify_one();
        }
        if action.swallow {
            return ptr::null_mut();
        }
        event
    }

    /// macOS `CGEventTap` global keyboard & mouse listener (Accessibility permission only).
    pub struct MacInputMonitor {
        ctx: Arc<TapContext>,
        permission_errors: Vec<String>,
        thread: Option<thread::JoinHandle<()>>,
        retry_throttle: RetryThrottle,
    }

    impl MacInputMonitor {
        pub fn new() -> Self {
            let ctx = Arc::new(TapContext {
                state: Mutex::new(MacHookState::new()),
                queue_cv: Condvar::new(),
                drain_cv: Condvar::new(),
                replay: Mutex::new(()),
                tap_port: AtomicPtr::new(ptr::null_mut()),
                runloop: AtomicPtr::new(ptr::null_mut()),
                tap_failed: AtomicBool::new(true),
            });

            let mut monitor = Self {
                ctx,
                permission_errors: Vec::new(),
                thread: None,
                retry_throttle: RetryThrottle::started_at(
                    ACCESSIBILITY_RETRY_INTERVAL,
                    Instant::now(),
                ),
            };

            let should_prompt = std::env::var_os("CI").is_none();
            if !is_accessibility_trusted(should_prompt) {
                monitor.permission_errors.push(
                    "macOS Accessibility permission is required.\n\
                       1. Open System Settings -> Privacy & Security -> Accessibility\n\
                       2. Enable Retype (or your terminal app) in the list\n\
                       3. Retype will start automatically as soon as permission is enabled."
                        .to_string(),
                );
                eprintln!(
                    "[WARN] Waiting for macOS Accessibility permission — \
                     keystroke monitoring will start automatically once enabled."
                );
                return monitor;
            }

            if !monitor.spawn_tap() {
                monitor.permission_errors.push(
                    "macOS Accessibility permission required \
                     (System Settings -> Privacy & Security -> Accessibility)"
                        .to_string(),
                );
            }

            monitor
        }

        /// Spawn the background `CFRunLoop` thread and install the `CGEventTap`.
        /// Returns `true` only when the tap was created and enabled successfully;
        /// on failure, joins any exited thread handle and leaves `self.thread = None`
        /// with `tap_failed = true` so subsequent retries can succeed once trusted.
        fn spawn_tap(&mut self) -> bool {
            if self.thread.is_some() {
                return true;
            }
            self.ctx.tap_failed.store(false, Ordering::Release);

            let ready = Arc::new((Mutex::new(false), Condvar::new()));
            let ready_bg = Arc::clone(&ready);
            let ctx_bg = Arc::clone(&self.ctx);

            let handle = thread::Builder::new()
                .name("retype-mac-tap".into())
                .spawn(move || {
                    let mask: u64 = (1u64 << K_CG_EVENT_KEY_DOWN)
                        | (1u64 << K_CG_EVENT_KEY_UP)
                        | (1u64 << K_CG_EVENT_FLAGS_CHANGED)
                        | (1u64 << K_CG_EVENT_LEFT_MOUSE_DOWN)
                        | (1u64 << K_CG_EVENT_RIGHT_MOUSE_DOWN)
                        | (1u64 << K_CG_EVENT_OTHER_MOUSE_DOWN);

                    let user_info = Arc::as_ptr(&ctx_bg) as *mut c_void;
                    let tap = unsafe {
                        CGEventTapCreate(
                            K_CG_SESSION_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_DEFAULT,
                            mask,
                            tap_callback,
                            user_info,
                        )
                    };
                    if tap.is_null() {
                        ctx_bg.tap_failed.store(true, Ordering::Release);
                        let (lock, cv) = &*ready_bg;
                        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        cv.notify_all();
                        return;
                    }

                    ctx_bg.tap_port.store(tap, Ordering::Release);
                    unsafe {
                        let src = CFMachPortCreateRunLoopSource(ptr::null(), tap, 0);
                        if src.is_null() {
                            ctx_bg.tap_port.store(ptr::null_mut(), Ordering::Release);
                            CFRelease(tap as CFTypeRef);
                            ctx_bg.tap_failed.store(true, Ordering::Release);
                            let (lock, cv) = &*ready_bg;
                            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            cv.notify_all();
                            return;
                        }
                        let rl = CFRunLoopGetCurrent();
                        ctx_bg.runloop.store(rl, Ordering::Release);
                        CFRunLoopAddSource(rl, src, kCFRunLoopCommonModes);
                        CGEventTapEnable(tap, true);

                        {
                            let (lock, cv) = &*ready_bg;
                            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            cv.notify_all();
                        }

                        CFRunLoopRun();

                        ctx_bg.runloop.store(ptr::null_mut(), Ordering::Release);
                        ctx_bg.tap_port.store(ptr::null_mut(), Ordering::Release);
                        CFRelease(src as CFTypeRef);
                        CFRelease(tap as CFTypeRef);
                    }
                })
                .ok();

            if let Some(handle) = handle {
                let (lock, cv) = &*ready;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let (guard, _) = cv
                    .wait_timeout_while(guard, Duration::from_secs(2), |done| !*done)
                    .unwrap_or_else(|e| e.into_inner());
                let done = *guard;
                drop(guard);

                if !done || self.ctx.tap_failed.load(Ordering::Acquire) {
                    self.ctx.tap_failed.store(true, Ordering::Release);
                    if done {
                        let _ = handle.join();
                    } else {
                        self.thread = Some(handle);
                    }
                    return false;
                }

                self.permission_errors.clear();
                self.thread = Some(handle);
                true
            } else {
                self.ctx.tap_failed.store(true, Ordering::Release);
                false
            }
        }

        /// When `Retype.app` starts before Accessibility is granted, periodically check
        /// `AXIsProcessTrusted()` (throttled) and install the `CGEventTap` automatically
        /// as soon as permission is enabled.
        fn maybe_retry_tap(&mut self) {
            if self.thread.is_some() || !self.ctx.tap_failed.load(Ordering::Acquire) {
                return;
            }
            if !self.retry_throttle.allow(Instant::now()) {
                return;
            }
            if !is_accessibility_trusted(false) {
                return;
            }
            if self.spawn_tap() {
                eprintln!(
                    "[INFO] macOS Accessibility permission granted — \
                     keystroke monitoring is now active."
                );
            }
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            self.thread.is_some() && !self.ctx.tap_failed.load(Ordering::Acquire)
        }

        pub fn is_capslock_on(&self) -> bool {
            let flags = unsafe { CGEventSourceFlagsState(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM) };
            (flags & CG_FLAG_ALPHA_SHIFT) != 0
        }

        /// The next event, waiting up to `timeout` for one.
        pub fn poll(&mut self, timeout: Duration) -> Option<MacKeyEvent> {
            self.maybe_retry_tap();
            if is_secure_input_active() {
                self.ctx.clear_for_secure_input();
                if !timeout.is_zero() {
                    thread::sleep(timeout);
                }
                return None;
            }
            let mut state = self.ctx.state();
            if let Some(ev) = state.pop_queued() {
                return Some(ev);
            }
            if timeout.is_zero() {
                return None;
            }
            let (mut state, _) = self
                .ctx
                .queue_cv
                .wait_timeout_while(state, timeout, |s| s.queue_is_empty())
                .unwrap_or_else(|e| e.into_inner());
            if is_secure_input_active() {
                let wake_drain = state.on_secure_input();
                drop(state);
                if wake_drain {
                    self.ctx.drain_cv.notify_all();
                }
                return None;
            }
            state.pop_queued()
        }

        /// Hold back new typing. Returns the events the app already has but [`Self::poll`]
        /// hasn't returned; they stay queued until [`Self::replace_batch`] consumes them.
        pub fn begin_hold(&mut self) -> Vec<MacKeyEvent> {
            if is_secure_input_active() {
                self.ctx.clear_for_secure_input();
                return Vec::new();
            }
            self.ctx.state().begin_hold(Instant::now())
        }

        pub fn trigger_withheld(&mut self) -> bool {
            if is_secure_input_active() {
                self.ctx.clear_for_secure_input();
                return false;
            }
            self.ctx.state().trigger_withheld(Instant::now())
        }

        pub fn set_enabled(&mut self, enabled: bool) {
            self.ctx.state().set_enabled(enabled);
        }

        /// Post `backspaces`, `keys`, and the `pending_len` queued events (with their original
        /// `CGEventFlags`) as one ordered sequence, arming the drain barrier on the last event.
        pub fn replace_batch(
            &mut self,
            vkbd: &MacVirtualKeyboard,
            backspaces: usize,
            keys: &[KeyStroke],
            pending_len: usize,
        ) -> bool {
            if is_secure_input_active() {
                self.ctx.clear_for_secure_input();
                return false;
            }
            let batch = {
                let mut state = self.ctx.state();
                state.prepare_replace_batch(backspaces, keys, pending_len, Instant::now())
            };
            let Some(batch) = batch else {
                return false;
            };
            if !batch.is_empty() && !vkbd.post_batch(&batch) {
                self.ctx.clear_for_secure_input();
                return false;
            }
            true
        }

        /// Wait for posted replacement events to clear the tap, re-send held keys, and let
        /// typing through again — unless a queued withheld Enter still owns the hold.
        pub fn end_hold(&mut self, vkbd: &MacVirtualKeyboard) {
            if is_secure_input_active() {
                self.ctx.clear_for_secure_input();
                return;
            }
            if !self.ctx.state().should_release_hold() {
                return;
            }
            self.ctx.replay_held(vkbd);
        }

        /// Release a withheld Enter after the daemon finishes handling it.
        pub fn release_trigger(&mut self, vkbd: &MacVirtualKeyboard) {
            self.ctx.replay_held(vkbd);
        }

        pub fn close(&mut self) {
            let rl = self.ctx.runloop.swap(ptr::null_mut(), Ordering::AcqRel);
            if !rl.is_null() {
                unsafe { CFRunLoopStop(rl) };
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            self.ctx.state().reset_hold();
            self.ctx.drain_cv.notify_all();
        }
    }

    impl Default for MacInputMonitor {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for MacInputMonitor {
        fn drop(&mut self) {
            self.close();
        }
    }

    /// macOS `CGEventPost` keyboard injector using an isolated private event source.
    pub struct MacVirtualKeyboard {
        pub key_delay: Duration,
        source: CGEventSourceRef,
    }

    unsafe impl Send for MacVirtualKeyboard {}

    impl MacVirtualKeyboard {
        pub fn new(key_delay_ms: f64) -> Self {
            let source = unsafe { CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE) };
            Self {
                key_delay: Duration::from_secs_f64((key_delay_ms / 1000.0).max(0.0)),
                source,
            }
        }

        fn post_raw(&self, raw: MacRawKey, user_data: i64) -> bool {
            if is_secure_input_active() {
                return false;
            }
            unsafe {
                let key_down = match raw.kind {
                    MacRawEventKind::KeyDown => true,
                    MacRawEventKind::KeyUp => false,
                    MacRawEventKind::FlagsChanged => !raw.is_release(),
                };
                let ev = CGEventCreateKeyboardEvent(self.source, raw.mac_code, key_down);
                if ev.is_null() {
                    return true;
                }
                if raw.kind == MacRawEventKind::FlagsChanged {
                    CGEventSetType(ev, K_CG_EVENT_FLAGS_CHANGED);
                }
                CGEventSetIntegerValueField(ev, K_CG_EVENT_SOURCE_USER_DATA, user_data);
                CGEventSetFlags(ev, raw.flags);
                CGEventPost(K_CG_SESSION_EVENT_TAP, ev);
                CFRelease(ev as CFTypeRef);
            }
            true
        }

        pub fn post_batch(&self, events: &[(MacRawKey, i64)]) -> bool {
            if is_secure_input_active() {
                return false;
            }
            for (idx, &(raw, user_data)) in events.iter().enumerate() {
                if !self.post_raw(raw, user_data) {
                    return false;
                }
                if !self.key_delay.is_zero() && idx + 1 < events.len() {
                    thread::sleep(self.key_delay);
                }
            }
            true
        }

        pub fn close(&mut self) {
            if !self.source.is_null() {
                unsafe { CFRelease(self.source as CFTypeRef) };
                self.source = ptr::null_mut();
            }
        }
    }

    impl Drop for MacVirtualKeyboard {
        fn drop(&mut self) {
            self.close();
        }
    }
}

// ============================================================================
// Non-macOS stubs (so cross-platform code compiles cleanly on Linux / Windows)
// ============================================================================

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::*;

    pub fn is_accessibility_trusted(_prompt: bool) -> bool {
        false
    }

    pub fn is_secure_input_active() -> bool {
        false
    }

    pub struct MacLayoutManager;

    impl MacLayoutManager {
        pub fn new() -> Self {
            Self
        }

        pub fn get_current_layout(&self) -> Option<Layout> {
            None
        }

        pub fn get_sources(&self) -> Vec<Layout> {
            Vec::new()
        }

        pub fn preferred_switch_method(&self) -> &'static str {
            "carbon_tis"
        }

        pub fn switch_to(
            &self,
            _target_layout: Layout,
            _pump_fn: Option<&mut dyn FnMut()>,
            _timeout_ms: f64,
            _settle_ms: f64,
        ) -> bool {
            false
        }
    }

    impl Default for MacLayoutManager {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct MacInputMonitor {
        permission_errors: Vec<String>,
    }

    impl MacInputMonitor {
        pub fn new() -> Self {
            Self {
                permission_errors: vec!["MacInputMonitor is only supported on macOS".to_string()],
            }
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            false
        }

        pub fn is_capslock_on(&self) -> bool {
            false
        }

        pub fn poll(&mut self, _timeout: Duration) -> Option<MacKeyEvent> {
            None
        }

        pub fn begin_hold(&mut self) -> Vec<MacKeyEvent> {
            Vec::new()
        }

        pub fn trigger_withheld(&mut self) -> bool {
            false
        }

        pub fn set_enabled(&mut self, _enabled: bool) {}

        pub fn replace_batch(
            &mut self,
            _vkbd: &MacVirtualKeyboard,
            _backspaces: usize,
            _keys: &[KeyStroke],
            _pending_len: usize,
        ) -> bool {
            false
        }

        pub fn end_hold(&mut self, _vkbd: &MacVirtualKeyboard) {}

        pub fn release_trigger(&mut self, _vkbd: &MacVirtualKeyboard) {}

        pub fn close(&mut self) {}
    }

    impl Default for MacInputMonitor {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct MacVirtualKeyboard {
        pub key_delay: Duration,
    }

    impl MacVirtualKeyboard {
        pub fn new(key_delay_ms: f64) -> Self {
            Self {
                key_delay: Duration::from_secs_f64((key_delay_ms / 1000.0).max(0.0)),
            }
        }

        pub fn post_batch(&self, _events: &[(MacRawKey, i64)]) -> bool {
            false
        }

        pub fn close(&mut self) {}
    }
}

pub use imp::{
    is_accessibility_trusted, is_secure_input_active, MacInputMonitor, MacLayoutManager,
    MacVirtualKeyboard,
};

#[cfg(test)]
mod tests {
    use super::*;

    const MAC_A: u16 = 0x00;
    const MAC_B: u16 = 0x0B;
    const MAC_N: u16 = 0x2D;
    const MAC_V: u16 = 0x09;
    const MAC_SPACE: u16 = 0x31;
    const MAC_F5: u16 = 0x60; // Unmapped in mac_to_evdev

    fn kd(mac_code: u16) -> MacRawKey {
        MacRawKey::key_down(mac_code, 0)
    }

    fn ku(mac_code: u16) -> MacRawKey {
        MacRawKey::key_up(mac_code, 0)
    }

    #[test]
    fn keycode_roundtrip() {
        for ev in [
            KEY_A,
            KEY_Z,
            KEY_0,
            KEY_9,
            KEY_SPACE,
            KEY_ENTER,
            KEY_BACKSPACE,
            KEY_LEFTSHIFT,
            KEY_RIGHTSHIFT,
            KEY_LEFTMETA,
            KEY_RIGHTMETA,
            KEY_SCROLLLOCK,
            KEY_PAUSE,
        ] {
            let mac = evdev_to_mac(ev).expect("evdev key should map to macOS");
            assert_eq!(mac_to_evdev(mac), Some(ev));
        }
    }

    #[test]
    fn parse_input_source_ids() {
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.US"),
            Some(Layout::Us)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.ABC"),
            Some(Layout::Us)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.Hebrew"),
            Some(Layout::Il)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.Hebrew-PC"),
            Some(Layout::Il)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.Hebrew-QWERTY"),
            None
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.Russian"),
            Some(Layout::Ru)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.RussianWin"),
            Some(Layout::Ru)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.Russian-PC"),
            Some(Layout::Ru)
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.Russian-Phonetic"),
            None
        );
        assert_eq!(
            parse_mac_input_source_id("com.apple.keylayout.ABC-AZERTY"),
            None
        );
    }

    #[test]
    fn classify_user_data_distinguishes_own_replayed_typing_and_drain_tokens() {
        assert_eq!(classify_user_data(0), (MacKeySource::Typing, None));
        assert_eq!(
            classify_user_data(0x1234_5678),
            (MacKeySource::Typing, None)
        );
        assert_eq!(classify_user_data(RETYPE_MAGIC), (MacKeySource::Own, None));
        assert_eq!(
            classify_user_data(RETYPE_REPLAY_MAGIC),
            (MacKeySource::Replayed, None)
        );
        assert_eq!(
            classify_user_data(encode_own_drain(1)),
            (MacKeySource::Own, Some(1))
        );
        assert_eq!(
            classify_user_data(encode_own_drain(u32::MAX)),
            (MacKeySource::Own, Some(u32::MAX))
        );
        assert_eq!(
            classify_user_data(encode_replay_drain(42)),
            (MacKeySource::Replayed, Some(42))
        );
    }

    #[test]
    fn build_replace_batch_orders_backspaces_keys_pending_and_drain_tag() {
        let pending = [
            MacRawKey::key_down(MAC_N, CG_FLAG_SHIFT),
            MacRawKey::key_up(MAC_N, CG_FLAG_SHIFT),
        ];
        let batch = build_mac_replace_batch(
            2,
            &[
                KeyStroke::new(KEY_A, true),
                KeyStroke::new(KEY_SPACE, false),
            ],
            &pending,
            Some(7),
        )
        .expect("valid batch");

        // 2 backspaces (4) + 2 replacement keys (4) + 2 pending (2) = 10 events.
        assert_eq!(batch.len(), 10);
        // Backspaces are unshifted OWN events.
        assert_eq!(batch[0], (kd(MAC_KEY_BACKSPACE), RETYPE_MAGIC));
        assert_eq!(batch[1], (ku(MAC_KEY_BACKSPACE), RETYPE_MAGIC));
        // Shifted 'A' carries CG_FLAG_SHIFT.
        assert_eq!(
            batch[4],
            (MacRawKey::key_down(MAC_A, CG_FLAG_SHIFT), RETYPE_MAGIC)
        );
        assert_eq!(
            batch[5],
            (MacRawKey::key_up(MAC_A, CG_FLAG_SHIFT), RETYPE_MAGIC)
        );
        // Space is unshifted.
        assert_eq!(batch[6], (kd(MAC_SPACE), RETYPE_MAGIC));
        assert_eq!(batch[7], (ku(MAC_SPACE), RETYPE_MAGIC));
        // Pending events keep their exact flags and carry REPLAYED + drain tag on last.
        assert_eq!(batch[8], (pending[0], RETYPE_REPLAY_MAGIC));
        assert_eq!(batch[9], (pending[1], encode_replay_drain(7)));

        // Without pending, the last OWN key-up carries the OWN drain tag.
        let own_only =
            build_mac_replace_batch(1, &[KeyStroke::new(KEY_A, false)], &[], Some(9)).unwrap();
        assert_eq!(own_only.last().unwrap().1, encode_own_drain(9));
    }

    #[test]
    fn keys_pass_and_queue_without_a_hold() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        assert!(
            !hook
                .on_key(kd(MAC_A), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(
            !hook
                .on_key(ku(MAC_A), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(!hook.on_key(kd(MAC_B), MacKeySource::Own, None, now).swallow);

        let mut queued = Vec::new();
        while let Some(ev) = hook.pop_queued() {
            queued.push((ev.code, ev.value));
        }
        assert_eq!(queued, [(KEY_A, 1), (KEY_A, 0)]);
    }

    #[test]
    fn hold_swallows_new_keys_and_drain_barrier_prevents_overtaking() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        // Pre-hold 'a' key-down already consumed by daemon.
        hook.on_key(kd(MAC_A), MacKeySource::Typing, None, now);
        assert_eq!(
            hook.pop_queued(),
            Some(MacKeyEvent {
                code: KEY_A,
                value: 1,
                timestamp_us: 0,
            })
        );
        assert!(hook.begin_hold(now).is_empty());

        // Pre-hold 'a' key-up passes through to app so 'a' never sticks down.
        let up_a = hook.on_key(ku(MAC_A), MacKeySource::Typing, None, now);
        assert!(!up_a.swallow);
        assert!(up_a.wake_queue);

        // Replacement batch arms a drain token on its final event.
        let batch = hook
            .prepare_replace_batch(1, &[KeyStroke::new(KEY_B, false)], 0, now)
            .expect("batch prepared");
        let drain_tok = hook.pending_drain().expect("drain token armed");
        assert_eq!(batch.last().unwrap().1, encode_own_drain(drain_tok));

        // Fast physical keystrokes (including unmapped F5) arriving BEFORE tap_callback sees
        // the drain token are swallowed and cannot overtake the replacement batch.
        let typed = [
            kd(MAC_SPACE),
            ku(MAC_SPACE),
            kd(MAC_N),
            ku(MAC_N),
            kd(MAC_F5),
            ku(MAC_F5),
        ];
        for &raw in &typed {
            let act = hook.on_key(raw, MacKeySource::Typing, None, now);
            assert!(act.swallow, "must hold {raw:?} while drain is pending");
            assert!(!act.wake_queue);
        }

        // Now tap_callback observes the replacement batch passing through.
        for &(raw, tag) in &batch {
            let (src, tok) = classify_user_data(tag);
            let act = hook.on_key(raw, src, tok, now);
            assert!(!act.swallow);
            assert!(!act.wake_queue);
        }
        assert!(hook.pending_drain().is_none());

        // Still holding while replaying `typed`!
        assert!(hook.is_holding(now));
        let replay1 = hook.next_replay_batch();
        assert_eq!(replay1.len(), typed.len());
        let replay_tok1 = hook.pending_drain().expect("replay1 drain token");
        assert_eq!(replay1.last().unwrap().1, encode_replay_drain(replay_tok1));

        // Another key ('v') typed WHILE replay1 is still in flight is swallowed for pass 2!
        assert!(
            hook.on_key(kd(MAC_V), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(
            hook.on_key(ku(MAC_V), MacKeySource::Typing, None, now)
                .swallow
        );

        // tap_callback observes replay1 (ending on unmapped F5!) — drain STILL clears!
        for &(raw, tag) in &replay1 {
            let (src, tok) = classify_user_data(tag);
            let act = hook.on_key(raw, src, tok, now);
            assert!(!act.swallow);
        }
        assert!(hook.pending_drain().is_none());

        // Pass 2 replays 'v'.
        let replay2 = hook.next_replay_batch();
        assert_eq!(replay2.len(), 2);
        let replay_tok2 = hook.pending_drain().expect("replay2 drain token");
        for &(raw, tag) in &replay2 {
            let (src, tok) = classify_user_data(tag);
            let act = hook.on_key(raw, src, tok, now);
            assert!(!act.swallow);
            if tok == Some(replay_tok2) {
                assert!(act.wake_drain);
            }
        }
        assert!(hook.pending_drain().is_none());

        // Pass 3 finds nothing left to replay and atomically ends the hold.
        assert!(hook.next_replay_batch().is_empty());
        assert!(!hook.is_holding(now));
        assert!(
            !hook
                .on_key(kd(MAC_A), MacKeySource::Typing, None, now)
                .swallow
        );
    }

    #[test]
    fn pending_key_release_waits_behind_replayed_pending_key_down() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        hook.on_key(kd(MAC_A), MacKeySource::Typing, None, now);
        // Daemon hasn't popped 'a' key-down yet -> it is in pending and will be re-sent.
        assert_eq!(
            hook.begin_hold(now),
            vec![MacKeyEvent {
                code: KEY_A,
                value: 1,
                timestamp_us: 0,
            }]
        );
        // Releasing 'a' during the hold must wait until after replace_batch re-sends key-down.
        assert!(
            hook.on_key(ku(MAC_A), MacKeySource::Typing, None, now)
                .swallow
        );

        let batch = hook
            .prepare_replace_batch(1, &[KeyStroke::new(KEY_B, false)], 1, now)
            .expect("batch");
        // Pending 'a' key-down is included at the end of batch with REPLAYED + drain tag.
        assert_eq!(batch.last().unwrap().0, kd(MAC_A));
        assert_eq!(
            classify_user_data(batch.last().unwrap().1).0,
            MacKeySource::Replayed
        );
        // And 'a' key-up waits for next_replay_batch.
        let replay = hook.next_replay_batch();
        assert_eq!(replay.len(), 1);
        assert_eq!(replay[0].0, ku(MAC_A));
        assert!(hook.next_replay_batch().is_empty());
        assert!(!hook.is_holding(now));
    }

    #[test]
    fn shift_flags_changed_held_during_replacement_preserves_order_and_flags() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        let sh_down = MacRawKey::flags_changed(MAC_KEY_LEFTSHIFT, CG_FLAG_SHIFT);
        let a_down_shifted = MacRawKey::key_down(MAC_A, CG_FLAG_SHIFT);
        let sh_up = MacRawKey::flags_changed(MAC_KEY_LEFTSHIFT, 0);
        let a_up = MacRawKey::key_up(MAC_A, 0);

        hook.on_key(sh_down, MacKeySource::Typing, None, now);
        assert_eq!(
            hook.pop_queued(),
            Some(MacKeyEvent {
                code: KEY_LEFTSHIFT,
                value: 1,
                timestamp_us: 0,
            })
        );
        hook.begin_hold(now);

        for raw in [a_down_shifted, sh_up, a_up] {
            assert!(hook.on_key(raw, MacKeySource::Typing, None, now).swallow);
        }

        let replay = hook.next_replay_batch();
        let raw_seq: Vec<MacRawKey> = replay.iter().map(|&(r, _)| r).collect();
        assert_eq!(raw_seq, vec![a_down_shifted, sh_up, a_up]);
    }

    #[test]
    fn enter_after_word_is_withheld_and_not_double_queued_on_replay() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        // Not after a space: there is no word to correct.
        hook.on_key(kd(MAC_SPACE), MacKeySource::Typing, None, now);
        assert!(
            !hook
                .on_key(kd(MAC_KEY_RETURN), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(!hook.trigger_withheld(now));
        while hook.pop_queued().is_some() {}

        // After a word (even with Shift held for Shift+Enter): Enter is withheld.
        hook.on_key(kd(MAC_A), MacKeySource::Typing, None, now);
        let sh_down = MacRawKey::flags_changed(MAC_KEY_LEFTSHIFT, CG_FLAG_SHIFT);
        hook.on_key(sh_down, MacKeySource::Typing, None, now);
        let shift_enter_down = MacRawKey::key_down(MAC_KEY_RETURN, CG_FLAG_SHIFT);
        let shift_enter_up = MacRawKey::key_up(MAC_KEY_RETURN, CG_FLAG_SHIFT);
        let act_ent = hook.on_key(shift_enter_down, MacKeySource::Typing, None, now);
        assert!(act_ent.swallow);
        assert!(act_ent.wake_queue);
        assert!(
            hook.on_key(shift_enter_up, MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(
            hook.on_key(kd(MAC_B), MacKeySource::Typing, None, now)
                .swallow
        );

        // Daemon sees A, Shift, Enter once — not Enter-up or B yet.
        let mut queued = Vec::new();
        while let Some(ev) = hook.pop_queued() {
            queued.push((ev.code, ev.value));
        }
        assert_eq!(queued, [(KEY_A, 1), (KEY_LEFTSHIFT, 1), (KEY_ENTER, 1)]);
        assert!(hook.trigger_withheld(now));

        // Replaying Enter passes through without re-queuing Enter-down; Enter-up and B queue.
        let replay = hook.next_replay_batch();
        let raw_seq: Vec<MacRawKey> = replay.iter().map(|&(r, _)| r).collect();
        assert_eq!(raw_seq, vec![shift_enter_down, shift_enter_up, kd(MAC_B)]);
        for &(raw, tag) in &replay {
            let (src, tok) = classify_user_data(tag);
            assert!(!hook.on_key(raw, src, tok, now).swallow);
        }
        assert!(hook.pending_drain().is_none());

        let mut after = Vec::new();
        while let Some(ev) = hook.pop_queued() {
            after.push((ev.code, ev.value));
        }
        assert_eq!(after, [(KEY_ENTER, 0), (KEY_B, 1)]);
    }

    #[test]
    fn modified_enter_and_paused_mode_are_not_withheld() {
        let now = Instant::now();
        for flag in [CG_FLAG_CONTROL, CG_FLAG_ALTERNATE, CG_FLAG_COMMAND] {
            let mut hook = MacHookState::new();
            assert!(
                !hook
                    .on_key(kd(MAC_A), MacKeySource::Typing, None, now)
                    .swallow
            );
            assert!(
                !hook
                    .on_key(
                        MacRawKey::key_down(MAC_KEY_RETURN, flag),
                        MacKeySource::Typing,
                        None,
                        now,
                    )
                    .swallow
            );
            assert!(!hook.trigger_withheld(now));
            assert!(!hook.is_holding(now));
        }

        let mut hook = MacHookState::new();
        hook.set_enabled(false);
        assert!(
            !hook
                .on_key(kd(MAC_A), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(
            !hook
                .on_key(kd(MAC_KEY_RETURN), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(!hook.trigger_withheld(now));
    }

    #[test]
    fn earlier_hold_end_keeps_queued_withheld_enter() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        hook.on_key(kd(MAC_A), MacKeySource::Typing, None, now);
        assert!(
            hook.on_key(kd(MAC_KEY_RETURN), MacKeySource::Typing, None, now)
                .swallow
        );
        assert_eq!(
            hook.pop_queued(),
            Some(MacKeyEvent {
                code: KEY_A,
                value: 1,
                timestamp_us: 0,
            })
        );
        assert_eq!(
            hook.begin_hold(now),
            vec![MacKeyEvent {
                code: KEY_ENTER,
                value: 1,
                timestamp_us: 0,
            }]
        );
        assert!(!hook.should_release_hold());
        assert!(hook.trigger_withheld(now));

        assert_eq!(
            hook.pop_queued(),
            Some(MacKeyEvent {
                code: KEY_ENTER,
                value: 1,
                timestamp_us: 0,
            })
        );
        assert!(hook.should_release_hold());
        let replay = hook.next_replay_batch();
        assert_eq!(replay.len(), 1);
        assert_eq!(replay[0].0, kd(MAC_KEY_RETURN));
    }

    #[test]
    fn mouse_click_and_tap_disabled_invalidate_hold_and_clear_drain() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        hook.begin_hold(now);
        assert!(hook.hold_intact(now));
        hook.on_mouse_down(BTN_LEFT, now);
        assert!(!hook.hold_intact(now));
        assert!(hook
            .prepare_replace_batch(1, &[KeyStroke::new(KEY_A, false)], 0, now)
            .is_none());

        // Tap disabled unblocks pending drain wait cleanly.
        let mut hook2 = MacHookState::new();
        hook2.begin_hold(now);
        assert!(hook2
            .prepare_replace_batch(1, &[KeyStroke::new(KEY_A, false)], 0, now)
            .is_some());
        assert!(hook2.pending_drain().is_some());
        assert!(hook2.on_tap_disabled());
        assert!(hook2.pending_drain().is_none());
        assert!(!hook2.hold_intact(now));
    }

    #[test]
    fn noop_replace_batch_does_not_arm_drain_token() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        hook.begin_hold(now);
        let batch = hook
            .prepare_replace_batch(0, &[], 0, now)
            .expect("empty ok");
        assert!(batch.is_empty());
        assert!(hook.pending_drain().is_none());
    }

    #[test]
    fn hold_times_out_without_sticking_keys() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        hook.begin_hold(now);
        assert!(
            hook.on_key(kd(MAC_A), MacKeySource::Typing, None, now)
                .swallow
        );
        let late = now + MAX_HOLD;
        assert!(!hook.is_holding(late));
        assert!(
            !hook
                .on_key(kd(MAC_B), MacKeySource::Typing, None, late)
                .swallow
        );
        assert!(
            !hook
                .on_key(ku(MAC_B), MacKeySource::Typing, None, late)
                .swallow
        );
        // 'a' key-down hasn't been re-sent yet, so its key-up still waits behind it.
        assert!(
            hook.on_key(ku(MAC_A), MacKeySource::Typing, None, late)
                .swallow
        );
        let replay: Vec<MacRawKey> = hook
            .next_replay_batch()
            .into_iter()
            .map(|(r, _)| r)
            .collect();
        assert_eq!(replay, vec![kd(MAC_A), ku(MAC_A)]);
        assert!(hook.next_replay_batch().is_empty());
        assert!(
            !hook
                .on_key(ku(MAC_A), MacKeySource::Typing, None, late)
                .swallow
        );
    }

    #[test]
    fn drain_barrier_wait_wakes_on_marker_and_times_out_safely() {
        use std::sync::Arc;
        use std::thread;

        let state = Arc::new(Mutex::new(MacHookState::new()));
        let drain_cv = Arc::new(Condvar::new());
        let now = Instant::now();

        // 1. Wakes promptly when another thread delivers the matching drain marker.
        let batch = {
            let mut s = state.lock().unwrap();
            s.begin_hold(now);
            s.prepare_replace_batch(1, &[KeyStroke::new(KEY_A, false)], 0, now)
                .unwrap()
        };
        let state_bg = Arc::clone(&state);
        let cv_bg = Arc::clone(&drain_cv);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            for (raw, tag) in batch {
                let (src, tok) = classify_user_data(tag);
                let act = state_bg
                    .lock()
                    .unwrap()
                    .on_key(raw, src, tok, Instant::now());
                if act.wake_drain {
                    cv_bg.notify_all();
                }
            }
        });
        assert!(wait_for_drain_clear(
            &state,
            &drain_cv,
            Duration::from_millis(250)
        ));
        handle.join().unwrap();
        assert!(state.lock().unwrap().pending_drain().is_none());

        // 2. Bounded timeout exits cleanly without deadlock when tap never delivers marker.
        {
            let mut s = state.lock().unwrap();
            s.begin_hold(Instant::now());
            let _ = s
                .prepare_replace_batch(1, &[KeyStroke::new(KEY_A, false)], 0, Instant::now())
                .unwrap();
            assert!(s.pending_drain().is_some());
        }
        let started = Instant::now();
        assert!(!wait_for_drain_clear(
            &state,
            &drain_cv,
            Duration::from_millis(25)
        ));
        assert!(started.elapsed() < Duration::from_millis(200));
        assert!(state.lock().unwrap().pending_drain().is_none());
    }

    #[test]
    fn retry_throttle_allows_first_attempt_then_enforces_interval() {
        let interval = Duration::from_millis(500);
        let t0 = Instant::now();
        let mut throttle = RetryThrottle::new(interval);

        assert!(throttle.allow(t0));
        assert!(!throttle.allow(t0));
        assert!(!throttle.allow(t0 + Duration::from_millis(499)));
        assert!(throttle.allow(t0 + Duration::from_millis(500)));
        assert!(!throttle.allow(t0 + Duration::from_millis(999)));
        assert!(throttle.allow(t0 + Duration::from_millis(1000)));
    }

    #[test]
    fn retry_throttle_started_at_waits_full_interval() {
        let interval = ACCESSIBILITY_RETRY_INTERVAL;
        let t0 = Instant::now();
        let mut throttle = RetryThrottle::started_at(interval, t0);

        assert!(!throttle.allow(t0));
        assert!(!throttle.allow(t0 + interval - Duration::from_millis(1)));
        assert!(throttle.allow(t0 + interval));
        assert!(!throttle.allow(t0 + interval + Duration::from_millis(1)));
    }

    #[test]
    fn secure_input_clears_hold_queue_and_pending_drain() {
        let (mut hook, now) = (MacHookState::new(), Instant::now());
        hook.on_key(kd(MAC_A), MacKeySource::Typing, None, now);
        assert!(
            hook.on_key(kd(MAC_KEY_RETURN), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(hook.trigger_withheld(now));
        assert!(!hook.queue_is_empty());

        // Arm a pending drain token and hold another key behind it.
        assert!(hook
            .prepare_replace_batch(1, &[KeyStroke::new(KEY_B, false)], 0, now)
            .is_some());
        assert!(
            hook.on_key(kd(MAC_N), MacKeySource::Typing, None, now)
                .swallow
        );
        assert!(hook.pending_drain().is_some());
        assert!(hook.is_holding(now));

        // Secure Event Input drops active hold, queued keys, and pending drain without replay.
        assert!(hook.on_secure_input());
        assert!(!hook.on_secure_input());
        assert!(hook.pending_drain().is_none());
        assert!(!hook.is_holding(now));
        assert!(!hook.hold_intact(now));
        assert!(!hook.trigger_withheld(now));
        assert!(hook.queue_is_empty());
        assert!(hook.next_replay_batch().is_empty());
        assert!(hook
            .prepare_replace_batch(1, &[KeyStroke::new(KEY_A, false)], 0, now)
            .is_none());

        // Typing resumes cleanly after Secure Event Input ends.
        let act = hook.on_key(kd(MAC_B), MacKeySource::Typing, None, now);
        assert!(!act.swallow);
        assert!(act.wake_queue);
        assert_eq!(
            hook.pop_queued(),
            Some(MacKeyEvent {
                code: KEY_B,
                value: 1,
                timestamp_us: 0,
            })
        );
    }
}
