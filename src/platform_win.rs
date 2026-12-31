//! Windows backend for retype using native Win32 `extern "system"` FFI
//! (`user32` / `kernel32`, zero extra crates).
//!
//! - Global input monitor: `SetWindowsHookExW(WH_KEYBOARD_LL)` on a background
//!   message-loop thread, plus polled mouse buttons via `GetAsyncKeyState`.
//!   Passive except while a correction is being sent, when it holds new typing
//!   back and re-sends it afterwards ([`HookState`]).
//! - Active layout & switching: `GetKeyboardLayout` + `PostMessageW(WM_INPUTLANGCHANGEREQUEST)`
//!   targeting the exact HKL directly (no Alt+Shift / Win+Space conflicts).
//! - Key injection: `SendInput` with `INPUT_KEYBOARD` / VK codes.
//! - Single-instance guard: `CreateMutexW` (`Local\RetypeSingleInstanceMutex`).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::keycodes::*;

const VK_LSHIFT: u16 = 0xA0;
const VK_RSHIFT: u16 = 0xA1;
const VK_LCONTROL: u16 = 0xA2;
const VK_RETURN: u16 = 0x0D;
/// Unicode text injected with `KEYEVENTF_UNICODE`; not a physical key.
const VK_PACKET: u16 = 0xE7;
/// Windows injects a synthetic `VK_LCONTROL` with scan code `0x021D` immediately
/// before `VK_RMENU` (make and break) on AltGr keyboard layouts (e.g. Hebrew
/// SI-1452-2 and European layouts).
const ALTGR_FAKE_LCTRL_SCAN: u16 = 0x021D;

fn is_altgr_synthetic_lctrl(key: RawKey) -> bool {
    key.vk == VK_LCONTROL && key.scan == ALTGR_FAKE_LCTRL_SCAN
}

/// `dwExtraInfo` on keys Retype types itself: the hook always ignores them.
pub const OWN_KEY: usize = 0x5254_5950;
/// `dwExtraInfo` on the user's own keys when Retype re-sends them: still typing.
pub const REPLAYED_KEY: usize = 0x5254_5951;

/// Hard limit on holding typing back, enforced by the hook itself.
pub const MAX_HOLD: Duration = Duration::from_millis(1000);

/// Build the exact ordered `(key, dwExtraInfo)` sequence for a non-interleavable Windows
/// `SendInput` batch: `backspaces` taps of `VK_BACK`, `keys` with minimal `VK_LSHIFT`
/// press/release transitions, then `pending` re-sent as the user's own typing.
///
/// `shifts_down` are the Shift keys the user is holding now. They are lifted first so they don't
/// alter `keys`, then put back the way they were when the first `pending` key was typed.
pub fn build_replace_batch(
    backspaces: usize,
    keys: &[KeyStroke],
    pending: &[WinKeyEvent],
    shifts_down: &[u16],
) -> Option<Vec<(RawKey, usize)>> {
    let replayed = pending
        .iter()
        .map(|ev| Some(RawKey::new(evdev_to_vk(ev.code)?, ev.value == 0)))
        .collect::<Option<Vec<_>>>()?;
    let bs_vk = evdev_to_vk(KEY_BACKSPACE)?;
    let mut seq = Vec::with_capacity(backspaces * 2 + keys.len() * 4 + pending.len() + 4);
    seq.extend(shifts_down.iter().map(|&vk| (vk, true)));
    for _ in 0..backspaces {
        seq.push((bs_vk, false));
        seq.push((bs_vk, true));
    }
    let mut shifted = false;
    for ks in keys {
        let vk = evdev_to_vk(ks.code)?;
        if shifted != ks.shift {
            seq.push((VK_LSHIFT, shifted));
            shifted = ks.shift;
        }
        seq.push((vk, false));
        seq.push((vk, true));
    }
    if shifted {
        seq.push((VK_LSHIFT, true));
    }
    for vk in [VK_LSHIFT, VK_RSHIFT] {
        // A Shift that `pending` releases was down before it; one that it presses was up.
        let first = replayed.iter().find(|k| k.vk == vk);
        if first.map_or(shifts_down.contains(&vk), |k| k.up) {
            seq.push((vk, false));
        }
    }
    let own = seq.into_iter().map(|(vk, up)| (RawKey::new(vk, up), OWN_KEY));
    Some(own.chain(replayed.into_iter().map(|key| (key, REPLAYED_KEY))).collect())
}

/// One key transition with everything needed to re-send it unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawKey {
    pub vk: u16,
    pub scan: u16,
    pub extended: bool,
    pub up: bool,
}

impl RawKey {
    pub fn new(vk: u16, up: bool) -> Self {
        // Windows reports right Shift as an extended key.
        Self { vk, scan: 0, extended: vk == VK_RSHIFT, up }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    Typing,
    Replayed,
    Ignored,
}

/// Where a hooked key came from. Other software's injected keys are ignored by default:
/// text expanders and password managers type text that must never be "corrected".
pub fn key_source(vk: u16, injected: bool, extra_info: usize, accept_injected: bool) -> KeySource {
    match extra_info {
        OWN_KEY => KeySource::Ignored,
        REPLAYED_KEY => KeySource::Replayed,
        _ if injected && (!accept_injected || vk == VK_PACKET) => KeySource::Ignored,
        _ => KeySource::Typing,
    }
}

/// Everything the keyboard hook decides, kept free of Win32 calls so it can be tested.
///
/// A key is either passed to the app and queued for the daemon, or held back from both.
/// Held keys are re-sent when the hold ends and come back as [`KeySource::Replayed`].
pub struct HookState {
    queue: VecDeque<WinKeyEvent>,
    held: Vec<RawKey>,
    /// Taken from `held` and being re-sent, so possibly not in the app yet.
    replaying: Vec<RawKey>,
    /// Keys with an unmatched key-down already in `queue` when `begin_hold` started:
    /// `replace_batch` will re-send their key-down, so their key-up must wait until after.
    pending_downs: Vec<u16>,
    hold_until: Option<Instant>,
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
    /// Last 32-bit Win32 millisecond tick observed from `KBDLLHOOKSTRUCT.time`.
    last_tick_ms: Option<u32>,
    /// Monotonic unwrapped 64-bit millisecond counter (handles 49.7-day u32 wraparound).
    tick_epoch_ms: u64,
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

impl HookState {
    pub fn new() -> Self {
        // Sized so the hook callback doesn't allocate during a hold.
        Self {
            queue: VecDeque::with_capacity(128),
            held: Vec::with_capacity(128),
            replaying: Vec::with_capacity(128),
            pending_downs: Vec::with_capacity(16),
            hold_until: None,
            held_non_shift_mods: 0,
            enabled: true,
            word_open: false,
            enter_withheld: false,
            last_tick_ms: None,
            tick_epoch_ms: 0,
        }
    }

    /// Convert a wrapping 32-bit Win32 millisecond tick (`KBDLLHOOKSTRUCT.time`) into a monotonic
    /// 64-bit microsecond timestamp, cleanly handling the 49.7-day `u32` wraparound.
    pub fn unwrap_tick_us(&mut self, tick_ms: u32) -> u64 {
        if let Some(prev) = self.last_tick_ms {
            let delta = tick_ms.wrapping_sub(prev) as u64;
            self.tick_epoch_ms = self.tick_epoch_ms.saturating_add(delta);
        } else {
            self.tick_epoch_ms = tick_ms as u64;
        }
        self.last_tick_ms = Some(tick_ms);
        self.tick_epoch_ms.saturating_mul(1_000)
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.word_open = false;
        }
    }

    /// Returns true when the hook must swallow the key.
    pub fn on_key(&mut self, key: RawKey, source: KeySource, now: Instant) -> bool {
        self.on_key_timed(key, source, now, 0)
    }

    /// Returns true when the hook must swallow the key, tagging queued events with `timestamp_us`.
    pub fn on_key_timed(
        &mut self,
        key: RawKey,
        source: KeySource,
        now: Instant,
        timestamp_us: u64,
    ) -> bool {
        match source {
            KeySource::Ignored => return false,
            KeySource::Typing if self.must_wait(key, now) => {
                self.held.push(key);
                return true;
            }
            KeySource::Typing
                if self.enabled
                    && key.vk == VK_RETURN
                    && !key.up
                    && self.word_open
                    && self.held_non_shift_mods == 0
                    && self.held.is_empty() =>
            {
                self.word_open = false;
                self.enter_withheld = true;
                self.hold_until = Some(now + MAX_HOLD);
                self.held.push(key);
                self.queue.push_back(WinKeyEvent {
                    code: KEY_ENTER,
                    value: 1,
                    timestamp_us,
                });
                return true;
            }
            KeySource::Replayed if key.vk == VK_RETURN && !key.up && self.enter_withheld => {
                self.enter_withheld = false;
                return false;
            }
            _ => {}
        }
        // Pass Windows AltGr's synthetic VK_LCONTROL straight through to the app
        // without queuing a fake Ctrl event to the daemon (the paired VK_RMENU
        // carries the modifier state and double-tap Quick Undo signal).
        if is_altgr_synthetic_lctrl(key) {
            return false;
        }
        if let Some(code) = vk_to_evdev(key.vk) {
            let mod_bit = non_shift_mod_bit(code);
            if mod_bit != 0 {
                if key.up {
                    self.held_non_shift_mods &= !mod_bit;
                } else {
                    self.held_non_shift_mods |= mod_bit;
                    self.word_open = false;
                }
            } else if !key.up && !is_shift_key(code) {
                self.word_open = is_printable_key(code);
            }
            self.queue.push_back(WinKeyEvent {
                code,
                value: i32::from(!key.up),
                timestamp_us,
            });
        }
        false
    }

    /// True while the Enter that ended the current word hasn't reached the app. Restarts the
    /// time limit, so the caller has a full hold to correct the word in.
    pub fn trigger_withheld(&mut self, now: Instant) -> bool {
        let withheld = self.enter_withheld
            && self.is_holding(now)
            && self.held.first().is_some_and(|k| k.vk == VK_RETURN && !k.up);
        if withheld {
            self.hold_until = Some(now + MAX_HOLD);
        }
        withheld
    }

    /// True while a withheld Enter is still sitting in `queue` waiting for the daemon to pop it.
    /// An earlier edit's `end_hold` must leave it withheld until the daemon reaches it.
    pub fn enter_still_queued(&self) -> bool {
        self.enter_withheld && self.queue.iter().any(|ev| ev.code == KEY_ENTER && ev.value == 1)
    }

    /// Called by `end_hold`: returns `false` if a queued withheld Enter still owns the hold.
    pub fn should_release_hold(&mut self) -> bool {
        if self.enter_still_queued() {
            self.pending_downs.clear();
            return false;
        }
        true
    }

    fn must_wait(&self, key: RawKey, now: Instant) -> bool {
        if !key.up {
            return self.is_holding(now);
        }
        // A key-up follows its key-down: passed through if the app got the key-down (and
        // `replace_batch` won't re-send it), held if the key-down is still waiting or in
        // `pending_downs` (otherwise the replayed key-down would leave the key stuck).
        // Shift is always held, because the correction lifts and restores a held Shift and
        // the letters waiting behind it still need it.
        let last = self.replaying.iter().chain(&self.held).rev().find(|k| k.vk == key.vk);
        last.is_some_and(|k| !k.up)
            || (self.is_holding(now)
                && (matches!(key.vk, VK_LSHIFT | VK_RSHIFT)
                    || self.pending_downs.contains(&key.vk)))
    }

    pub fn is_holding(&self, now: Instant) -> bool {
        self.hold_until.is_some_and(|until| now < until)
    }

    /// Start holding. Returns the keys the app already has but the daemon hasn't processed.
    pub fn begin_hold(&mut self, now: Instant) -> Vec<WinKeyEvent> {
        self.hold_until = Some(now + MAX_HOLD);
        self.pending_downs.clear();
        for ev in &self.queue {
            if let Some(vk) = evdev_to_vk(ev.code) {
                if ev.value == 1 {
                    if !self.pending_downs.contains(&vk) {
                        self.pending_downs.push(vk);
                    }
                } else {
                    self.pending_downs.retain(|&v| v != vk);
                }
            }
        }
        self.queue.iter().copied().collect()
    }

    /// The next keys to re-send. Call until empty: keys typed meanwhile are still held, so they
    /// can't overtake, and the hold ends in the same step that finds nothing left to send.
    pub fn next_replay(&mut self) -> &[RawKey] {
        self.replaying.clear();
        std::mem::swap(&mut self.held, &mut self.replaying);
        if self.replaying.is_empty() {
            self.hold_until = None;
            self.pending_downs.clear();
        }
        &self.replaying
    }
}

impl Default for HookState {
    fn default() -> Self {
        Self::new()
    }
}

/// Named Win32 mutex used to enforce a single desktop Retype instance on Windows.
pub const WINDOWS_SINGLE_INSTANCE_MUTEX: &str = r"Local\RetypeSingleInstanceMutex";

/// Platform-normalized key / pointer event produced by [`WindowsInputMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WinKeyEvent {
    pub code: u16,
    pub value: i32, // 0 = up, 1 = down
    pub timestamp_us: u64,
}

/// Map a Linux evdev keycode to a Windows Virtual-Key (VK) code.
pub fn evdev_to_vk(evdev_code: u16) -> Option<u16> {
    Some(match evdev_code {
        KEY_ESC => 0x1B,
        KEY_1 => 0x31,
        KEY_2 => 0x32,
        KEY_3 => 0x33,
        KEY_4 => 0x34,
        KEY_5 => 0x35,
        KEY_6 => 0x36,
        KEY_7 => 0x37,
        KEY_8 => 0x38,
        KEY_9 => 0x39,
        KEY_0 => 0x30,
        KEY_MINUS => 0xBD,      // VK_OEM_MINUS
        KEY_EQUAL => 0xBB,      // VK_OEM_PLUS
        KEY_BACKSPACE => 0x08,  // VK_BACK
        KEY_TAB => 0x09,        // VK_TAB
        KEY_Q => 0x51,
        KEY_W => 0x57,
        KEY_E => 0x45,
        KEY_R => 0x52,
        KEY_T => 0x54,
        KEY_Y => 0x59,
        KEY_U => 0x55,
        KEY_I => 0x49,
        KEY_O => 0x4F,
        KEY_P => 0x50,
        KEY_LEFTBRACE => 0xDB,  // VK_OEM_4
        KEY_RIGHTBRACE => 0xDD, // VK_OEM_6
        KEY_ENTER => 0x0D,      // VK_RETURN
        KEY_LEFTCTRL => 0xA2,   // VK_LCONTROL
        KEY_A => 0x41,
        KEY_S => 0x53,
        KEY_D => 0x44,
        KEY_F => 0x46,
        KEY_G => 0x47,
        KEY_H => 0x48,
        KEY_J => 0x4A,
        KEY_K => 0x4B,
        KEY_L => 0x4C,
        KEY_SEMICOLON => 0xBA,  // VK_OEM_1
        KEY_APOSTROPHE => 0xDE, // VK_OEM_7
        KEY_GRAVE => 0xC0,      // VK_OEM_3
        KEY_LEFTSHIFT => 0xA0,  // VK_LSHIFT
        KEY_BACKSLASH => 0xDC,  // VK_OEM_5
        KEY_Z => 0x5A,
        KEY_X => 0x58,
        KEY_C => 0x43,
        KEY_V => 0x56,
        KEY_B => 0x42,
        KEY_N => 0x4E,
        KEY_M => 0x4D,
        KEY_COMMA => 0xBC,      // VK_OEM_COMMA
        KEY_DOT => 0xBE,        // VK_OEM_PERIOD
        KEY_SLASH => 0xBF,      // VK_OEM_2
        KEY_RIGHTSHIFT => 0xA1, // VK_RSHIFT
        KEY_LEFTALT => 0xA4,    // VK_LMENU
        KEY_SPACE => 0x20,      // VK_SPACE
        KEY_CAPSLOCK => 0x14,   // VK_CAPITAL
        KEY_SCROLLLOCK => 0x91, // VK_SCROLL
        KEY_PAUSE => 0x13,      // VK_PAUSE
        KEY_RIGHTCTRL => 0xA3,  // VK_RCONTROL
        KEY_RIGHTALT => 0xA5,   // VK_RMENU
        KEY_HOME => 0x24,
        KEY_UP => 0x26,
        KEY_PAGEUP => 0x21,
        KEY_LEFT => 0x25,
        KEY_RIGHT => 0x27,
        KEY_END => 0x23,
        KEY_DOWN => 0x28,
        KEY_PAGEDOWN => 0x22,
        KEY_INSERT => 0x2D,
        KEY_DELETE => 0x2E,
        KEY_LEFTMETA => 0x5B,   // VK_LWIN
        KEY_RIGHTMETA => 0x5C,  // VK_RWIN
        _ => return None,
    })
}

/// Map a Windows Virtual-Key (VK) code back to a Linux evdev keycode.
pub fn vk_to_evdev(vk: u16) -> Option<u16> {
    Some(match vk {
        0x1B => KEY_ESC,
        0x31 => KEY_1,
        0x32 => KEY_2,
        0x33 => KEY_3,
        0x34 => KEY_4,
        0x35 => KEY_5,
        0x36 => KEY_6,
        0x37 => KEY_7,
        0x38 => KEY_8,
        0x39 => KEY_9,
        0x30 => KEY_0,
        0xBD => KEY_MINUS,
        0xBB => KEY_EQUAL,
        0x08 => KEY_BACKSPACE,
        0x09 => KEY_TAB,
        0x51 => KEY_Q,
        0x57 => KEY_W,
        0x45 => KEY_E,
        0x52 => KEY_R,
        0x54 => KEY_T,
        0x59 => KEY_Y,
        0x55 => KEY_U,
        0x49 => KEY_I,
        0x4F => KEY_O,
        0x50 => KEY_P,
        0xDB => KEY_LEFTBRACE,
        0xDD => KEY_RIGHTBRACE,
        0x0D => KEY_ENTER,
        0xA2 | 0x11 => KEY_LEFTCTRL, // VK_LCONTROL / generic VK_CONTROL
        0x41 => KEY_A,
        0x53 => KEY_S,
        0x44 => KEY_D,
        0x46 => KEY_F,
        0x47 => KEY_G,
        0x48 => KEY_H,
        0x4A => KEY_J,
        0x4B => KEY_K,
        0x4C => KEY_L,
        0xBA => KEY_SEMICOLON,
        0xDE => KEY_APOSTROPHE,
        0xC0 => KEY_GRAVE,
        0xA0 | 0x10 => KEY_LEFTSHIFT, // VK_LSHIFT / generic VK_SHIFT
        0xDC => KEY_BACKSLASH,
        0x5A => KEY_Z,
        0x58 => KEY_X,
        0x43 => KEY_C,
        0x56 => KEY_V,
        0x42 => KEY_B,
        0x4E => KEY_N,
        0x4D => KEY_M,
        0xBC => KEY_COMMA,
        0xBE => KEY_DOT,
        0xBF => KEY_SLASH,
        0xA1 => KEY_RIGHTSHIFT,
        0xA4 | 0x12 => KEY_LEFTALT, // VK_LMENU / generic VK_MENU
        0x20 => KEY_SPACE,
        0x14 => KEY_CAPSLOCK,
        0x91 => KEY_SCROLLLOCK,
        0x13 => KEY_PAUSE,
        0xA3 => KEY_RIGHTCTRL,
        0xA5 => KEY_RIGHTALT,
        0x24 => KEY_HOME,
        0x26 => KEY_UP,
        0x21 => KEY_PAGEUP,
        0x25 => KEY_LEFT,
        0x27 => KEY_RIGHT,
        0x23 => KEY_END,
        0x28 => KEY_DOWN,
        0x22 => KEY_PAGEDOWN,
        0x2D => KEY_INSERT,
        0x2E => KEY_DELETE,
        0x5B => KEY_LEFTMETA,
        0x5C => KEY_RIGHTMETA,
        _ => return None,
    })
}

/// Map a Windows HKL handle (primary LANGID in low 10 bits) to a [`Layout`].
pub fn hkl_to_layout(hkl: usize) -> Option<Layout> {
    match hkl & 0x3FF {
        0x09 => Some(Layout::Us), // LANG_ENGLISH
        0x0D => Some(Layout::Il), // LANG_HEBREW
        0x19 => {
            // Skip Russian - Typewriter (0x00010419) and Russian - Mnemonic (0x00020419),
            // which use different physical keymaps than standard ЙЦУКЕН.
            let device_id = (hkl >> 16) & 0xFFFF;
            if device_id == 0x0001 || device_id == 0x0002 {
                return None;
            }
            Some(Layout::Ru) // LANG_RUSSIAN
        }
        _ => None,
    }
}

// ============================================================================
// Windows native implementation (user32 + kernel32 raw FFI)
// ============================================================================

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::mem;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard};
    use std::thread;

    type HWND = *mut c_void;
    type HKL = *mut c_void;
    type HHOOK = *mut c_void;
    type HINSTANCE = *mut c_void;
    type HANDLE = *mut c_void;
    type BOOL = i32;
    type DWORD = u32;
    type UINT = u32;
    type WORD = u16;
    type LONG = i32;
    type SHORT = i16;
    type WPARAM = usize;
    type LPARAM = isize;
    type LRESULT = isize;

    const WH_KEYBOARD_LL: i32 = 13;
    const WM_KEYDOWN: WPARAM = 0x0100;
    const WM_KEYUP: WPARAM = 0x0101;
    const WM_SYSKEYDOWN: WPARAM = 0x0104;
    const WM_SYSKEYUP: WPARAM = 0x0105;
    const WM_QUIT: UINT = 0x0012;
    const WM_TIMER: UINT = 0x0113;
    const WM_INPUTLANGCHANGEREQUEST: UINT = 0x0050;
    const LLKHF_EXTENDED: DWORD = 0x01;
    const LLKHF_INJECTED: DWORD = 0x10;
    const INPUT_KEYBOARD: DWORD = 1;
    const KEYEVENTF_EXTENDEDKEY: DWORD = 0x0001;
    const KEYEVENTF_KEYUP: DWORD = 0x0002;
    const ERROR_ALREADY_EXISTS: DWORD = 183;

    const MOUSE_BUTTON_VKS: [(i32, u16); 3] = [
        (0x01, BTN_LEFT),   // VK_LBUTTON
        (0x02, BTN_RIGHT),  // VK_RBUTTON
        (0x04, BTN_MIDDLE), // VK_MBUTTON
    ];

    type HookProc = unsafe extern "system" fn(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;

    #[repr(C)]
    struct KBDLLHOOKSTRUCT {
        vk_code: DWORD,
        scan_code: DWORD,
        flags: DWORD,
        time: DWORD,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MOUSEINPUT {
        dx: LONG,
        dy: LONG,
        mouse_data: DWORD,
        dw_flags: DWORD,
        time: DWORD,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KEYBDINPUT {
        w_vk: WORD,
        w_scan: WORD,
        dw_flags: DWORD,
        time: DWORD,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union INPUT_UNION {
        mi: MOUSEINPUT,
        ki: KEYBDINPUT,
    }

    #[repr(C)]
    struct INPUT {
        input_type: DWORD,
        u: INPUT_UNION,
    }

    #[repr(C)]
    #[derive(Default)]
    struct POINT {
        x: LONG,
        y: LONG,
    }

    #[repr(C)]
    struct MSG {
        hwnd: HWND,
        message: UINT,
        w_param: WPARAM,
        l_param: LPARAM,
        time: DWORD,
        pt: POINT,
        l_private: DWORD,
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetKeyboardLayoutList(n_buff: i32, lp_list: *mut HKL) -> i32;
        fn GetForegroundWindow() -> HWND;
        fn GetWindowThreadProcessId(hwnd: HWND, lpdw_process_id: *mut DWORD) -> DWORD;
        fn GetKeyboardLayout(id_thread: DWORD) -> HKL;
        fn PostMessageW(hwnd: HWND, msg: UINT, wparam: WPARAM, lparam: LPARAM) -> BOOL;
        fn SetWindowsHookExW(
            id_hook: i32,
            lpfn: HookProc,
            hmod: HINSTANCE,
            dw_thread_id: DWORD,
        ) -> HHOOK;
        fn UnhookWindowsHookEx(hhk: HHOOK) -> BOOL;
        fn CallNextHookEx(hhk: HHOOK, n_code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn GetMessageW(
            lp_msg: *mut MSG,
            hwnd: HWND,
            w_msg_filter_min: UINT,
            w_msg_filter_max: UINT,
        ) -> BOOL;
        fn TranslateMessage(lp_msg: *const MSG) -> BOOL;
        fn DispatchMessageW(lp_msg: *const MSG) -> LRESULT;
        fn PostThreadMessageW(
            id_thread: DWORD,
            msg: UINT,
            wparam: WPARAM,
            lparam: LPARAM,
        ) -> BOOL;
        fn SetTimer(hwnd: HWND, id: usize, elapse_ms: UINT, timer_proc: *const c_void) -> usize;
        fn KillTimer(hwnd: HWND, id: usize) -> BOOL;
        fn GetKeyState(n_virt_key: i32) -> SHORT;
        fn GetAsyncKeyState(v_key: i32) -> SHORT;
        fn SendInput(c_inputs: UINT, p_inputs: *const INPUT, cb_size: i32) -> UINT;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> DWORD;
        fn CreateMutexW(
            lp_mutex_attributes: *mut c_void,
            b_initial_owner: BOOL,
            lp_name: *const u16,
        ) -> HANDLE;
        fn GetLastError() -> DWORD;
        fn CloseHandle(h_object: HANDLE) -> BOOL;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Named Win32 mutex guard (`CreateMutexW`) preventing duplicate Retype instances.
    pub struct WindowsSingleInstanceLock {
        handle: HANDLE,
    }

    unsafe impl Send for WindowsSingleInstanceLock {}

    impl WindowsSingleInstanceLock {
        /// Acquire the single-instance mutex. Returns `None` if another instance already holds it.
        pub fn acquire(name: Option<&str>) -> Option<Self> {
            let wide = to_wide(name.unwrap_or(WINDOWS_SINGLE_INSTANCE_MUTEX));
            unsafe {
                let handle = CreateMutexW(ptr::null_mut(), 0, wide.as_ptr());
                if handle.is_null() {
                    // Fail open if OS denies mutex creation, matching Python behavior.
                    return Some(Self {
                        handle: ptr::null_mut(),
                    });
                }
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    CloseHandle(handle);
                    return None;
                }
                Some(Self { handle })
            }
        }

        pub fn release(&mut self) {
            if !self.handle.is_null() {
                unsafe { CloseHandle(self.handle) };
                self.handle = ptr::null_mut();
            }
        }
    }

    impl Drop for WindowsSingleInstanceLock {
        fn drop(&mut self) {
            self.release();
        }
    }

    /// Tracks and switches foreground window keyboard layout via Win32 HKL.
    pub struct WindowsLayoutManager;

    impl WindowsLayoutManager {
        pub fn new() -> Self {
            Self
        }

        fn list_hkls(&self) -> Vec<usize> {
            unsafe {
                let count = GetKeyboardLayoutList(0, ptr::null_mut());
                if count <= 0 {
                    return Vec::new();
                }
                let mut buf = vec![ptr::null_mut(); count as usize];
                let got = GetKeyboardLayoutList(count, buf.as_mut_ptr());
                if got <= 0 {
                    return Vec::new();
                }
                buf.into_iter()
                    .take(got as usize)
                    .map(|h| h as usize)
                    .collect()
            }
        }

        pub fn get_sources(&self) -> Vec<Layout> {
            let mut out = Vec::new();
            for hkl in self.list_hkls() {
                if let Some(code) = hkl_to_layout(hkl) {
                    if !out.contains(&code) {
                        out.push(code);
                    }
                }
            }
            out
        }

        pub fn get_current_layout(&self) -> Option<Layout> {
            unsafe {
                let hwnd = GetForegroundWindow();
                let tid = if !hwnd.is_null() {
                    GetWindowThreadProcessId(hwnd, ptr::null_mut())
                } else {
                    0
                };
                let hkl = GetKeyboardLayout(tid) as usize;
                hkl_to_layout(hkl)
            }
        }

        pub fn preferred_switch_method(&self) -> &'static str {
            "win32_hkl"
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
            let target_hkl = self
                .list_hkls()
                .into_iter()
                .find(|&hkl| hkl_to_layout(hkl) == Some(target_layout));
            let Some(target_hkl) = target_hkl else {
                return false;
            };
            let hwnd = unsafe { GetForegroundWindow() };
            if hwnd.is_null() {
                return false;
            }
            unsafe {
                PostMessageW(hwnd, WM_INPUTLANGCHANGEREQUEST, 0, target_hkl as LPARAM);
            }
            let deadline = Instant::now() + Duration::from_secs_f64((timeout_ms / 1000.0).max(0.0));
            while Instant::now() < deadline {
                if let Some(ref mut f) = pump_fn {
                    f();
                }
                thread::sleep(Duration::from_millis(4));
                if self.get_current_layout() == Some(target_layout) {
                    if settle_ms > 0.0 {
                        thread::sleep(Duration::from_secs_f64(settle_ms / 1000.0));
                    }
                    return true;
                }
            }
            self.get_current_layout() == Some(target_layout)
        }
    }

    impl Default for WindowsLayoutManager {
        fn default() -> Self {
            Self::new()
        }
    }

    struct HookShared {
        state: Mutex<HookState>,
        cv: Condvar,
        hook: AtomicPtr<c_void>,
        accept_injected: bool,
        /// Keeps the daemon and the hook's time limit from re-sending keys at the same time.
        replay: Mutex<()>,
    }

    impl HookShared {
        fn state(&self) -> MutexGuard<'_, HookState> {
            self.state.lock().unwrap_or_else(|e| e.into_inner())
        }

        /// Re-send held keys and end the hold. `SendInput` calls the hook before it returns,
        /// so the state lock must not be held across it.
        fn replay_held(&self, blocking: bool, only_if_expired: bool) {
            let _replay = if blocking {
                self.replay.lock().unwrap_or_else(|e| e.into_inner())
            } else {
                match self.replay.try_lock() {
                    Ok(g) => g,
                    Err(_) => return,
                }
            };
            loop {
                let inputs: Vec<INPUT> = {
                    let mut state = self.state();
                    if only_if_expired && state.is_holding(Instant::now()) {
                        return;
                    }
                    state
                        .next_replay()
                        .iter()
                        .map(|&key| key_input(key, REPLAYED_KEY))
                        .collect()
                };
                if inputs.is_empty() {
                    return;
                }
                send_inputs(&inputs);
            }
        }
    }

    fn key_input(key: RawKey, extra_info: usize) -> INPUT {
        INPUT {
            input_type: INPUT_KEYBOARD,
            u: INPUT_UNION {
                ki: KEYBDINPUT {
                    w_vk: key.vk,
                    w_scan: key.scan,
                    dw_flags: if key.up { KEYEVENTF_KEYUP } else { 0 }
                        | if key.extended { KEYEVENTF_EXTENDEDKEY } else { 0 },
                    time: 0,
                    dw_extra_info: extra_info,
                },
            },
        }
    }

    fn send_inputs(inputs: &[INPUT]) -> bool {
        let sent = unsafe {
            SendInput(
                inputs.len() as UINT,
                inputs.as_ptr(),
                mem::size_of::<INPUT>() as i32,
            )
        };
        sent as usize == inputs.len()
    }

    // Active low-level keyboard hook target (Win32 WH_KEYBOARD_LL has no user_data parameter).
    static ACTIVE_HOOK: Mutex<Option<Arc<HookShared>>> = Mutex::new(None);

    /// Returns true when the key must be swallowed.
    fn hooked_key(shared: &HookShared, kb: &KBDLLHOOKSTRUCT, up: bool) -> bool {
        let key = RawKey {
            vk: kb.vk_code as u16,
            scan: kb.scan_code as u16,
            extended: kb.flags & LLKHF_EXTENDED != 0,
            up,
        };
        let injected = kb.flags & LLKHF_INJECTED != 0;
        let source = key_source(key.vk, injected, kb.dw_extra_info, shared.accept_injected);
        let now = Instant::now();
        let mut state = shared.state();
        let timestamp_us = state.unwrap_tick_us(kb.time);
        let swallow = state.on_key_timed(key, source, now, timestamp_us);
        let first_held = swallow && state.held.len() == 1;
        let left = state.hold_until.map_or(Duration::ZERO, |t| t.saturating_duration_since(now));
        drop(state);
        // A withheld Enter is both swallowed and queued, so the daemon is always woken.
        shared.cv.notify_one();
        if first_held {
            // Make sure the key comes back even if nobody ends the hold.
            unsafe { SetTimer(ptr::null_mut(), 0, left.as_millis() as UINT + 20, ptr::null()) };
        }
        swallow
    }

    unsafe extern "system" fn low_level_kbd_proc(
        n_code: i32,
        w_param: WPARAM,
        l_param: LPARAM,
    ) -> LRESULT {
        let mut hhook: HHOOK = ptr::null_mut();
        if let Ok(guard) = ACTIVE_HOOK.lock() {
            if let Some(ref shared) = *guard {
                hhook = shared.hook.load(Ordering::Acquire);
                let up = match w_param {
                    WM_KEYDOWN | WM_SYSKEYDOWN => Some(false),
                    WM_KEYUP | WM_SYSKEYUP => Some(true),
                    _ => None,
                };
                if let (true, Some(up)) = (n_code >= 0 && l_param != 0, up) {
                    if hooked_key(shared, &*(l_param as *const KBDLLHOOKSTRUCT), up) {
                        return 1;
                    }
                }
            }
        }
        CallNextHookEx(hhook, n_code, w_param, l_param)
    }

    /// Low-level Win32 keyboard hook plus polled mouse clicks, delivering [`WinKeyEvent`]s.
    pub struct WindowsInputMonitor {
        shared: Arc<HookShared>,
        stop: Arc<AtomicBool>,
        thread_id: Arc<AtomicU32>,
        thread: Option<thread::JoinHandle<()>>,
        mouse_down: [bool; 3],
        permission_errors: Vec<String>,
    }

    impl WindowsInputMonitor {
        /// `accept_injected` also treats keys injected by other software as typing.
        pub fn new(accept_injected: bool) -> Self {
            let shared = Arc::new(HookShared {
                state: Mutex::new(HookState::new()),
                cv: Condvar::new(),
                hook: AtomicPtr::new(ptr::null_mut()),
                accept_injected,
                replay: Mutex::new(()),
            });
            let stop = Arc::new(AtomicBool::new(false));
            let thread_id = Arc::new(AtomicU32::new(0));
            let ready = Arc::new((Mutex::new(false), Condvar::new()));

            {
                let mut slot = ACTIVE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(Arc::clone(&shared));
            }

            let shared_bg = Arc::clone(&shared);
            let stop_bg = Arc::clone(&stop);
            let tid_bg = Arc::clone(&thread_id);
            let ready_bg = Arc::clone(&ready);

            let handle = thread::Builder::new()
                .name("retype-win-hook".into())
                .spawn(move || {
                    unsafe {
                        tid_bg.store(GetCurrentThreadId(), Ordering::Release);
                        let h = SetWindowsHookExW(
                            WH_KEYBOARD_LL,
                            low_level_kbd_proc,
                            ptr::null_mut(),
                            0,
                        );
                        shared_bg.hook.store(h, Ordering::Release);
                        {
                            let (lock, cv) = &*ready_bg;
                            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            cv.notify_all();
                        }

                        let mut msg: MSG = mem::zeroed();
                        while !stop_bg.load(Ordering::Acquire) {
                            let ret = GetMessageW(&mut msg, ptr::null_mut(), 0, 0);
                            if ret <= 0 {
                                break;
                            }
                            if msg.message == WM_TIMER {
                                KillTimer(ptr::null_mut(), msg.w_param);
                                let now = Instant::now();
                                let (expired, remaining) = {
                                    let state = shared_bg.state();
                                    match state.hold_until {
                                        Some(until) if now >= until => (true, None),
                                        Some(until) if !state.held.is_empty() => {
                                            (false, Some(until.saturating_duration_since(now)))
                                        }
                                        _ => (false, None),
                                    }
                                };
                                if expired {
                                    shared_bg.replay_held(false, true);
                                } else if let Some(left) = remaining {
                                    SetTimer(
                                        ptr::null_mut(),
                                        0,
                                        left.as_millis() as UINT + 20,
                                        ptr::null(),
                                    );
                                }
                                continue;
                            }
                            TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }

                        let h = shared_bg.hook.swap(ptr::null_mut(), Ordering::AcqRel);
                        if !h.is_null() {
                            UnhookWindowsHookEx(h);
                        }
                    }
                })
                .ok();

            if handle.is_some() {
                let (lock, cv) = &*ready;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let _ = cv.wait_timeout_while(guard, Duration::from_millis(500), |done| !*done);
            }

            Self {
                shared,
                stop,
                thread_id,
                thread: handle,
                mouse_down: [false; 3],
                permission_errors: Vec::new(),
            }
        }

        pub fn supports_grab(&self) -> bool {
            false
        }

        pub fn can_grab_while_keys_held(&self) -> bool {
            false
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            !self.shared.hook.load(Ordering::Acquire).is_null()
        }

        pub fn grab_keyboards(&self) {}

        pub fn ungrab_keyboards(&self) {}

        pub fn is_capslock_on(&self) -> bool {
            unsafe { (GetKeyState(0x14) & 0x0001) != 0 }
        }

        /// Queue new mouse clicks. Returns true if there were any.
        fn queue_mouse_clicks(&mut self) -> bool {
            let mut clicked = false;
            for (idx, &(vk, btn)) in MOUSE_BUTTON_VKS.iter().enumerate() {
                let state = unsafe { GetAsyncKeyState(vk) };
                let down = (state as u16 & 0x8000) != 0;
                let tapped = (state as u16 & 0x0001) != 0 && !down;
                if (down && !self.mouse_down[idx]) || tapped {
                    self.shared.state().queue.push_back(WinKeyEvent {
                        code: btn,
                        value: 1,
                        timestamp_us: 0,
                    });
                    clicked = true;
                }
                self.mouse_down[idx] = down;
            }
            clicked
        }

        /// The next event, waiting up to `timeout` for one.
        pub fn poll(&mut self, timeout: Duration) -> Option<WinKeyEvent> {
            // Wake at least every 15 ms so polled mouse clicks are noticed while idle.
            let deadline = Instant::now() + timeout;
            loop {
                self.queue_mouse_clicks();
                let mut state = self.shared.state();
                if let Some(event) = state.queue.pop_front() {
                    return Some(event);
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return None;
                }
                let _ = self.shared.cv.wait_timeout_while(
                    state,
                    left.min(Duration::from_millis(15)),
                    |s| s.queue.is_empty(),
                );
            }
        }

        /// Hold back new typing. Returns the events the app already has but [`Self::poll`]
        /// hasn't returned; they stay queued.
        pub fn begin_hold(&mut self) -> Vec<WinKeyEvent> {
            self.queue_mouse_clicks();
            self.shared.state().begin_hold(Instant::now())
        }

        /// False if the hold timed out or a click may have moved the cursor since it began.
        pub fn hold_intact(&mut self) -> bool {
            !self.queue_mouse_clicks() && self.shared.state().is_holding(Instant::now())
        }

        pub fn trigger_withheld(&mut self) -> bool {
            self.shared.state().trigger_withheld(Instant::now())
        }

        /// Drop the `count` oldest queued events.
        pub fn discard(&mut self, count: usize) {
            self.shared.state().queue.drain(..count);
        }

        pub fn set_enabled(&mut self, enabled: bool) {
            self.shared.state().set_enabled(enabled);
        }

        /// Re-send the held keys and let typing through again, unless a queued withheld Enter
        /// still owns the hold.
        pub fn end_hold(&mut self) {
            if !self.shared.state().should_release_hold() {
                return;
            }
            self.shared.replay_held(true, false);
        }

        /// Release a withheld Enter after the daemon finishes handling it.
        pub fn release_trigger(&mut self) {
            self.shared.replay_held(true, false);
        }

        pub fn close(&mut self) {
            self.stop.store(true, Ordering::Release);
            let tid = self.thread_id.load(Ordering::Acquire);
            if tid != 0 {
                unsafe {
                    PostThreadMessageW(tid, WM_QUIT, 0, 0);
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            if let Ok(mut slot) = ACTIVE_HOOK.lock() {
                if let Some(ref cur) = *slot {
                    if Arc::ptr_eq(cur, &self.shared) {
                        *slot = None;
                    }
                }
            }
        }
    }

    impl Default for WindowsInputMonitor {
        fn default() -> Self {
            Self::new(false)
        }
    }

    impl Drop for WindowsInputMonitor {
        fn drop(&mut self) {
            self.close();
        }
    }

    /// Win32 `SendInput` keyboard injector.
    pub struct WindowsVirtualKeyboard;

    impl WindowsVirtualKeyboard {
        /// Send `backspaces` + `keys`, then re-send `pending` as the user's own typing, as one
        /// non-interleavable Win32 `SendInput` sequence.
        pub fn replace_batch(
            &self,
            backspaces: usize,
            keys: &[KeyStroke],
            pending: &[WinKeyEvent],
        ) -> bool {
            let mut shifts = vec![VK_LSHIFT, VK_RSHIFT];
            shifts.retain(|&vk| unsafe { GetAsyncKeyState(vk as i32) } < 0);
            let Some(batch) = build_replace_batch(backspaces, keys, pending, &shifts) else {
                return false;
            };
            let inputs: Vec<INPUT> = batch.into_iter().map(|(key, mark)| key_input(key, mark)).collect();
            send_inputs(&inputs)
        }
    }
}

// ============================================================================
// Non-Windows stubs (so cross-platform code compiles cleanly on Linux / macOS)
// ============================================================================

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub struct WindowsSingleInstanceLock;

    impl WindowsSingleInstanceLock {
        pub fn acquire(_name: Option<&str>) -> Option<Self> {
            Some(Self)
        }

        pub fn release(&mut self) {}
    }

    pub struct WindowsLayoutManager;

    impl WindowsLayoutManager {
        pub fn new() -> Self {
            Self
        }

        pub fn get_sources(&self) -> Vec<Layout> {
            Vec::new()
        }

        pub fn get_current_layout(&self) -> Option<Layout> {
            None
        }

        pub fn preferred_switch_method(&self) -> &'static str {
            "win32_hkl"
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

    impl Default for WindowsLayoutManager {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct WindowsInputMonitor {
        permission_errors: Vec<String>,
    }

    impl WindowsInputMonitor {
        pub fn new(_accept_injected: bool) -> Self {
            Self {
                permission_errors: vec![
                    "WindowsInputMonitor is only supported on Windows".to_string()
                ],
            }
        }

        pub fn supports_grab(&self) -> bool {
            false
        }

        pub fn can_grab_while_keys_held(&self) -> bool {
            false
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            false
        }

        pub fn grab_keyboards(&self) {}

        pub fn ungrab_keyboards(&self) {}

        pub fn is_capslock_on(&self) -> bool {
            false
        }

        pub fn poll(&mut self, _timeout: Duration) -> Option<WinKeyEvent> {
            None
        }

        pub fn begin_hold(&mut self) -> Vec<WinKeyEvent> {
            Vec::new()
        }

        pub fn hold_intact(&mut self) -> bool {
            false
        }

        pub fn discard(&mut self, _count: usize) {}

        pub fn set_enabled(&mut self, _enabled: bool) {}

        pub fn end_hold(&mut self) {}

        pub fn release_trigger(&mut self) {}

        pub fn trigger_withheld(&mut self) -> bool {
            false
        }

        pub fn close(&mut self) {}
    }

    impl Default for WindowsInputMonitor {
        fn default() -> Self {
            Self::new(false)
        }
    }

    pub struct WindowsVirtualKeyboard;

    impl WindowsVirtualKeyboard {
        pub fn replace_batch(
            &self,
            _backspaces: usize,
            _keys: &[KeyStroke],
            _pending: &[WinKeyEvent],
        ) -> bool {
            false
        }
    }
}

pub use imp::{
    WindowsInputMonitor, WindowsLayoutManager, WindowsSingleInstanceLock, WindowsVirtualKeyboard,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_roundtrip() {
        for ev in [
            KEY_ESC,
            KEY_A,
            KEY_Z,
            KEY_0,
            KEY_9,
            KEY_SPACE,
            KEY_ENTER,
            KEY_BACKSPACE,
            KEY_LEFTSHIFT,
            KEY_RIGHTSHIFT,
            KEY_LEFTCTRL,
            KEY_RIGHTCTRL,
            KEY_LEFTALT,
            KEY_RIGHTALT,
            KEY_LEFTMETA,
            KEY_RIGHTMETA,
            KEY_SCROLLLOCK,
            KEY_PAUSE,
        ] {
            let vk = evdev_to_vk(ev).expect("evdev key should map to Windows VK");
            assert_eq!(vk_to_evdev(vk), Some(ev));
        }
        // Generic modifier VKs map to left modifiers.
        assert_eq!(vk_to_evdev(0x10), Some(KEY_LEFTSHIFT));
        assert_eq!(vk_to_evdev(0x11), Some(KEY_LEFTCTRL));
        assert_eq!(vk_to_evdev(0x12), Some(KEY_LEFTALT));
    }

    #[test]
    fn hkl_mapping() {
        assert_eq!(hkl_to_layout(0x0409_0409), Some(Layout::Us));
        assert_eq!(hkl_to_layout(0x040D_040D), Some(Layout::Il));
        assert_eq!(hkl_to_layout(0x040C_040C), None); // French
    }

    /// `(vk, is_key_up, is_replayed)` for each key in the batch.
    fn batch(keys: &[KeyStroke], pending: &[(u16, i32)], shifts_down: &[u16]) -> Vec<(u16, bool, bool)> {
        let pending: Vec<_> = pending
            .iter()
            .map(|&(code, value)| WinKeyEvent {
                code,
                value,
                timestamp_us: 0,
            })
            .collect();
        let batch = build_replace_batch(1, keys, &pending, shifts_down).expect("valid batch");
        batch.iter().map(|(k, mark)| (k.vk, k.up, *mark == REPLAYED_KEY)).collect()
    }

    #[test]
    fn replace_batch_sequence_order_and_shift_transitions() {
        let seq = batch(&[KeyStroke::new(KEY_A, true), KeyStroke::new(KEY_SPACE, false)], &[], &[]);
        let vks: Vec<u16> = seq.iter().map(|&(vk, ..)| vk).collect();
        let ups: Vec<bool> = seq.iter().map(|&(_, up, _)| up).collect();
        assert_eq!(vks, vec![0x08, 0x08, 0xA0, 0x41, 0x41, 0xA0, 0x20, 0x20]);
        assert_eq!(ups, vec![false, true, false, false, true, true, false, true]);
    }

    #[test]
    fn replace_batch_keeps_shift_out_of_the_fix_and_right_for_pending_keys() {
        let a = [KeyStroke::new(KEY_A, false)];
        let fix = [(0x08, false, false), (0x08, true, false), (A, false, false), (A, true, false)];

        // Held throughout: lifted for the fix, then restored.
        let mut expected = vec![(VK_RSHIFT, true, false)];
        expected.extend(fix);
        expected.push((VK_RSHIFT, false, false));
        assert_eq!(batch(&a, &[], &[VK_RSHIFT]), expected);

        // Pressed after pending B: B stays lowercase.
        let mut expected = vec![(VK_LSHIFT, true, false)];
        expected.extend(fix);
        expected.extend([(B, false, true), (B, true, true), (VK_LSHIFT, false, true)]);
        assert_eq!(batch(&a, &[(KEY_B, 1), (KEY_B, 0), (KEY_LEFTSHIFT, 1)], &[VK_LSHIFT]), expected);

        // Released after pending B: B stays uppercase.
        let mut expected = fix.to_vec();
        expected.push((VK_LSHIFT, false, false));
        expected.extend([(B, false, true), (B, true, true), (VK_LSHIFT, true, true)]);
        assert_eq!(batch(&a, &[(KEY_B, 1), (KEY_B, 0), (KEY_LEFTSHIFT, 0)], &[]), expected);
    }

    #[test]
    fn injected_keys_are_told_apart_by_marker() {
        for accept in [false, true] {
            assert_eq!(key_source(0x41, true, OWN_KEY, accept), KeySource::Ignored);
            assert_eq!(key_source(0x41, true, REPLAYED_KEY, accept), KeySource::Replayed);
            assert_eq!(key_source(0x41, false, 0, accept), KeySource::Typing);
            assert_eq!(key_source(VK_PACKET, true, 0, accept), KeySource::Ignored);
        }
        assert_eq!(key_source(0x41, true, 0, false), KeySource::Ignored);
        assert_eq!(key_source(0x41, true, 0, true), KeySource::Typing);
    }

    const A: u16 = 0x41;
    const B: u16 = 0x42;

    fn down(vk: u16) -> RawKey {
        RawKey::new(vk, false)
    }

    fn up(vk: u16) -> RawKey {
        RawKey::new(vk, true)
    }

    #[test]
    fn keys_pass_and_queue_without_a_hold() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        assert!(!hook.on_key(down(A), KeySource::Typing, now));
        assert!(!hook.on_key(up(A), KeySource::Typing, now));
        assert!(!hook.on_key(down(B), KeySource::Ignored, now));
        let queued: Vec<_> = hook.queue.iter().map(|e| (e.code, e.value)).collect();
        assert_eq!(queued, [(KEY_A, 1), (KEY_A, 0)]);
    }

    #[test]
    fn hold_swallows_new_keys_and_replays_them_in_order() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        hook.on_key(down(A), KeySource::Typing, now);
        // Daemon already consumed A's key-down, so `replace_batch` will not re-send it.
        assert_eq!(
            hook.queue.pop_front(),
            Some(WinKeyEvent {
                code: KEY_A,
                value: 1,
                timestamp_us: 0,
            })
        );
        assert!(hook.begin_hold(now).is_empty());

        // The app has A's key-down, so it gets the key-up too.
        assert!(!hook.on_key(up(A), KeySource::Typing, now));
        // Keys the daemon doesn't know (F5) must keep their place as well.
        let typed = [down(B), up(B), down(0x74), up(0x74), down(A)];
        assert!(typed.iter().all(|&k| hook.on_key(k, KeySource::Typing, now)));
        assert_eq!(hook.queue.len(), 1);
        assert_eq!(hook.next_replay(), typed);

        // Until the re-send is over, more typing (and A's key-up) waits its turn.
        assert!(!hook.on_key(down(B), KeySource::Replayed, now));
        assert!(hook.on_key(up(A), KeySource::Typing, now));
        assert_eq!(hook.next_replay(), [up(A)]);
        assert!(hook.next_replay().is_empty());
        assert!(!hook.is_holding(now));
        assert!(!hook.on_key(down(A), KeySource::Typing, now));
    }

    #[test]
    fn pending_key_release_waits_behind_replayed_key_down() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        hook.on_key(down(A), KeySource::Typing, now);
        // A's key-down is still in `pending` so `replace_batch` will re-send it.
        assert_eq!(
            hook.begin_hold(now),
            [WinKeyEvent {
                code: KEY_A,
                value: 1,
                timestamp_us: 0,
            }]
        );
        // Releasing A during the hold must wait until after the re-sent key-down,
        // otherwise Windows would be left with A stuck down.
        assert!(hook.on_key(up(A), KeySource::Typing, now));
        assert_eq!(hook.next_replay(), [up(A)]);
        assert!(hook.next_replay().is_empty());
        assert!(!hook.is_holding(now));
    }

    #[test]
    fn modified_enter_and_paused_mode_are_not_withheld() {
        const VK_LCONTROL: u16 = 0xA2;
        const VK_LMENU: u16 = 0xA4;
        let now = Instant::now();

        for mod_vk in [VK_LCONTROL, VK_LMENU] {
            let mut hook = HookState::new();
            assert!(!hook.on_key(down(A), KeySource::Typing, now));
            assert!(!hook.on_key(up(A), KeySource::Typing, now));
            assert!(!hook.on_key(down(mod_vk), KeySource::Typing, now));
            assert!(!hook.on_key(down(VK_RETURN), KeySource::Typing, now));
            assert!(!hook.on_key(up(mod_vk), KeySource::Typing, now));
            assert!(!hook.trigger_withheld(now));
            assert!(!hook.is_holding(now));
        }

        // Paused daemon must not withhold Enter or inject synthetic keys.
        let mut hook = HookState::new();
        hook.set_enabled(false);
        assert!(!hook.on_key(down(A), KeySource::Typing, now));
        assert!(!hook.on_key(down(VK_RETURN), KeySource::Typing, now));
        assert!(!hook.trigger_withheld(now));
    }

    #[test]
    fn earlier_hold_end_keeps_queued_withheld_enter() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        hook.on_key(down(A), KeySource::Typing, now);
        assert!(hook.on_key(down(VK_RETURN), KeySource::Typing, now));
        // Daemon pops A and starts a hold while Enter is still queued behind it.
        assert_eq!(
            hook.queue.pop_front(),
            Some(WinKeyEvent {
                code: KEY_A,
                value: 1,
                timestamp_us: 0,
            })
        );
        assert_eq!(
            hook.begin_hold(now),
            [WinKeyEvent {
                code: KEY_ENTER,
                value: 1,
                timestamp_us: 0,
            }]
        );
        assert!(!hook.should_release_hold());
        assert!(hook.trigger_withheld(now));

        // Once the daemon pops Enter, ending the hold releases it.
        assert_eq!(
            hook.queue.pop_front(),
            Some(WinKeyEvent {
                code: KEY_ENTER,
                value: 1,
                timestamp_us: 0,
            })
        );
        assert!(hook.should_release_hold());
        assert_eq!(hook.next_replay(), [down(VK_RETURN)]);
    }

    #[test]
    fn shift_released_during_a_hold_stays_in_order() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        hook.on_key(down(VK_LSHIFT), KeySource::Typing, now);
        hook.begin_hold(now);
        let typed = [down(A), up(VK_LSHIFT), up(A)];
        assert!(typed.iter().all(|&k| hook.on_key(k, KeySource::Typing, now)));
        assert_eq!(hook.next_replay(), typed);
    }

    #[test]
    fn enter_after_a_word_waits_for_the_daemon() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        // Not after a space: there is no word to correct.
        hook.on_key(down(0x20), KeySource::Typing, now);
        assert!(!hook.on_key(down(VK_RETURN), KeySource::Typing, now));
        assert!(!hook.trigger_withheld(now));
        hook.queue.clear();

        hook.on_key(down(A), KeySource::Typing, now);
        hook.on_key(down(VK_LSHIFT), KeySource::Typing, now);
        assert!(hook.on_key(down(VK_RETURN), KeySource::Typing, now));
        assert!(hook.on_key(up(VK_RETURN), KeySource::Typing, now));
        assert!(hook.on_key(down(B), KeySource::Typing, now));
        // The daemon hears about Enter once, now, and not about the keys behind it.
        let queued: Vec<_> = hook.queue.iter().map(|e| (e.code, e.value)).collect();
        assert_eq!(queued, [(KEY_A, 1), (KEY_LEFTSHIFT, 1), (KEY_ENTER, 1)]);
        assert!(hook.trigger_withheld(now));

        assert_eq!(hook.next_replay(), [down(VK_RETURN), up(VK_RETURN), down(B)]);
        assert!(!hook.trigger_withheld(now));
        for key in [down(VK_RETURN), up(VK_RETURN), down(B)] {
            assert!(!hook.on_key(key, KeySource::Replayed, now));
        }
        let queued: Vec<_> = hook.queue.iter().skip(3).map(|e| (e.code, e.value)).collect();
        assert_eq!(queued, [(KEY_ENTER, 0), (KEY_B, 1)]);
    }

    #[test]
    fn a_withheld_enter_comes_back_when_time_runs_out() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        hook.on_key(down(A), KeySource::Typing, now);
        assert!(hook.on_key(down(VK_RETURN), KeySource::Typing, now));
        assert!(!hook.trigger_withheld(now + MAX_HOLD));
        assert_eq!(hook.next_replay(), [down(VK_RETURN)]);
    }

    #[test]
    fn hold_times_out_without_sticking_keys() {
        let (mut hook, now) = (HookState::new(), Instant::now());
        hook.begin_hold(now);
        assert!(hook.on_key(down(A), KeySource::Typing, now));
        let late = now + MAX_HOLD;
        assert!(!hook.is_holding(late));
        assert!(!hook.on_key(down(B), KeySource::Typing, late));
        assert!(!hook.on_key(up(B), KeySource::Typing, late));
        // A's key-down hasn't been re-sent yet, so its key-up still has to wait for it.
        assert!(hook.on_key(up(A), KeySource::Typing, late));
        assert_eq!(hook.next_replay(), [down(A), up(A)]);
        assert!(hook.next_replay().is_empty());
        assert!(!hook.on_key(up(A), KeySource::Typing, late));
    }
    #[test]
    fn unwrap_tick_us_handles_u32_wraparound_monotonically() {
        let mut hook = HookState::new();
        let t1 = hook.unwrap_tick_us(u32::MAX - 50);
        let t2 = hook.unwrap_tick_us(u32::MAX);
        let t3 = hook.unwrap_tick_us(49); // wrapped past u32::MAX by 50ms
        assert_eq!(t2 - t1, 50_000);
        assert_eq!(t3 - t2, 50_000);
    }

    #[test]
    fn altgr_synthetic_lctrl_passes_to_app_without_queuing_fake_ctrl() {
        const VK_RMENU: u16 = 0xA5;
        let (mut hook, now) = (HookState::new(), Instant::now());

        let fake_lctrl = |up: bool| RawKey {
            vk: VK_LCONTROL,
            scan: ALTGR_FAKE_LCTRL_SCAN,
            extended: false,
            up,
        };
        let ralt = |up: bool| RawKey {
            vk: VK_RMENU,
            scan: 0x0038,
            extended: true,
            up,
        };

        // Double-tap Right Alt on an AltGr layout: synthetic LCtrl passes to the app
        // but never queues KEY_LEFTCTRL to the daemon.
        for _ in 0..2 {
            assert!(!hook.on_key(fake_lctrl(false), KeySource::Typing, now));
            assert!(!hook.on_key(ralt(false), KeySource::Typing, now));
            assert!(!hook.on_key(fake_lctrl(true), KeySource::Typing, now));
            assert!(!hook.on_key(ralt(true), KeySource::Typing, now));
        }
        let queued: Vec<_> = hook.queue.iter().map(|e| (e.code, e.value)).collect();
        assert_eq!(
            queued,
            [
                (KEY_RIGHTALT, 1),
                (KEY_RIGHTALT, 0),
                (KEY_RIGHTALT, 1),
                (KEY_RIGHTALT, 0),
            ]
        );
        assert_eq!(hook.held_non_shift_mods, 0);

        // Real physical Left Ctrl (scan 0x001D) still queues normally.
        hook.queue.clear();
        let real_lctrl_down = RawKey {
            vk: VK_LCONTROL,
            scan: 0x001D,
            extended: false,
            up: false,
        };
        let real_lctrl_up = RawKey { up: true, ..real_lctrl_down };
        assert!(!hook.on_key(real_lctrl_down, KeySource::Typing, now));
        assert_ne!(hook.held_non_shift_mods, 0);
        assert!(!hook.on_key(real_lctrl_up, KeySource::Typing, now));
        assert_eq!(hook.held_non_shift_mods, 0);
        let queued: Vec<_> = hook.queue.iter().map(|e| (e.code, e.value)).collect();
        assert_eq!(queued, [(KEY_LEFTCTRL, 1), (KEY_LEFTCTRL, 0)]);

        // During a hold, synthetic LCtrl is still held & replayed in order to the app,
        // and still omitted from the daemon queue upon replay.
        hook.queue.clear();
        hook.begin_hold(now);
        assert!(hook.on_key(fake_lctrl(false), KeySource::Typing, now));
        assert!(hook.on_key(ralt(false), KeySource::Typing, now));
        assert_eq!(hook.next_replay(), [fake_lctrl(false), ralt(false)]);
        assert!(!hook.on_key(fake_lctrl(false), KeySource::Replayed, now));
        assert!(!hook.on_key(ralt(false), KeySource::Replayed, now));
        let queued: Vec<_> = hook.queue.iter().map(|e| (e.code, e.value)).collect();
        assert_eq!(queued, [(KEY_RIGHTALT, 1)]);
    }

    #[test]
    fn hkl_to_layout_maps_us_il_ru_and_skips_nonstandard() {
        assert_eq!(hkl_to_layout(0x0409_0409), Some(Layout::Us));
        assert_eq!(hkl_to_layout(0x040D_040D), Some(Layout::Il));
        assert_eq!(hkl_to_layout(0x0419_0419), Some(Layout::Ru));
        assert_eq!(hkl_to_layout(0x0000_0419), Some(Layout::Ru));
        assert_eq!(hkl_to_layout(0x0001_0419), None); // Russian Typewriter
        assert_eq!(hkl_to_layout(0x0002_0419), None); // Russian Mnemonic (phonetic)
        assert_eq!(hkl_to_layout(0x0407_0407), None); // German
    }
}
