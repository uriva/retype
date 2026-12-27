//! macOS backend for retype using native CoreGraphics, Carbon TIS, CoreFoundation,
//! and ApplicationServices via raw `extern "C"` FFI (zero extra crates).
//!
//! - Permission check: `AXIsProcessTrusted()` / `AXIsProcessTrustedWithOptions()`.
//! - Global input monitor: `CGEventTapCreate` (`kCGSessionEventTap`, `kCGEventTapOptionDefault`)
//!   skipping our own synthetic events tagged with [`RETYPE_MAGIC`], with thread-safe
//!   [`EventGrabGate`] swallowing during corrections.
//! - Active layout & switching: Carbon `TISCopyCurrentKeyboardInputSource` /
//!   `TISSelectInputSource` (switches directly to the target layout without hotkey conflicts).
//! - Key injection: `CGEventCreateKeyboardEvent` (private event source) + `CGEventPost`.

use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::keycodes::*;

/// `'ASW1'` magic tag stamped onto `kCGEventSourceUserData` for our own synthetic CGEvents.
pub const RETYPE_MAGIC: i64 = 0x4153_5731;

/// Default failsafe timeout for [`EventGrabGate`] so a stuck grab can never swallow keys forever.
pub const GRAB_FAILSAFE: Duration = Duration::from_secs(1);

/// Minimum interval between Accessibility permission / `CGEventTap` retry checks
/// when the monitor started before Accessibility was granted.
pub const ACCESSIBILITY_RETRY_INTERVAL: Duration = Duration::from_millis(500);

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
#[derive(Debug, Clone, Copy)]
pub struct MacKeyEvent {
    pub code: u16,
    pub value: i32, // 0 = up, 1 = down, 2 = repeat
    pub is_pointer: bool,
    pub timestamp: Instant,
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

struct GrabGateInner {
    grab_started: Option<Instant>,
    swallowed: Vec<MacKeyEvent>,
    swallowed_down: HashSet<u16>,
    shortcut_down: HashSet<u16>,
}

/// Thread-safe per-event grab gate for passive event-tap monitors (`CGEventTap`).
///
/// Cleanly partitions events delivered to the OS from events swallowed while a
/// correction grab is active, eliminating pre-grab and post-ungrab races.
pub struct EventGrabGate {
    failsafe: Duration,
    inner: Mutex<GrabGateInner>,
}

impl EventGrabGate {
    pub fn new(failsafe: Duration) -> Self {
        Self {
            failsafe,
            inner: Mutex::new(GrabGateInner {
                grab_started: None,
                swallowed: Vec::new(),
                swallowed_down: HashSet::new(),
                shortcut_down: HashSet::new(),
            }),
        }
    }

    fn is_active(inner: &GrabGateInner, now: Instant, failsafe: Duration) -> bool {
        inner
            .grab_started
            .map(|started| now.saturating_duration_since(started) < failsafe)
            .unwrap_or(false)
    }

    pub fn begin_grab<F>(&self, drain_delivered: F) -> Vec<MacKeyEvent>
    where
        F: FnOnce() -> Vec<MacKeyEvent>,
    {
        self.begin_grab_at(drain_delivered, Instant::now())
    }

    pub fn begin_grab_at<F>(&self, drain_delivered: F, now: Instant) -> Vec<MacKeyEvent>
    where
        F: FnOnce() -> Vec<MacKeyEvent>,
    {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.grab_started = Some(now);
        inner.swallowed.clear();
        drain_delivered()
    }

    pub fn drain_swallowed(&self) -> Vec<MacKeyEvent> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut inner.swallowed)
    }

    pub fn end_grab(&self) -> Vec<MacKeyEvent> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.grab_started = None;
        std::mem::take(&mut inner.swallowed)
    }

    pub fn on_key_down<F>(
        &self,
        hw_code: u16,
        ev: MacKeyEvent,
        is_shortcut: bool,
        now: Instant,
        enqueue_delivered: F,
    ) -> bool
    where
        F: FnOnce(MacKeyEvent),
    {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if Self::is_active(&inner, now, self.failsafe) {
            if is_shortcut {
                inner.swallowed_down.remove(&hw_code);
                inner.shortcut_down.insert(hw_code);
                return false;
            }
            inner.shortcut_down.remove(&hw_code);
            inner.swallowed_down.insert(hw_code);
            inner.swallowed.push(ev);
            return true;
        }
        inner.swallowed_down.remove(&hw_code);
        inner.shortcut_down.remove(&hw_code);
        enqueue_delivered(ev);
        false
    }

    pub fn on_key_up<F>(
        &self,
        hw_code: u16,
        ev: MacKeyEvent,
        now: Instant,
        enqueue_delivered: F,
    ) -> bool
    where
        F: FnOnce(MacKeyEvent),
    {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.shortcut_down.remove(&hw_code) {
            return false;
        }
        let was_swallowed = inner.swallowed_down.remove(&hw_code);
        if Self::is_active(&inner, now, self.failsafe) {
            inner.swallowed.push(ev);
            return was_swallowed;
        }
        enqueue_delivered(ev);
        was_swallowed
    }

    pub fn on_modifier<F>(&self, ev: MacKeyEvent, now: Instant, enqueue_delivered: F) -> bool
    where
        F: FnOnce(MacKeyEvent),
    {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if Self::is_active(&inner, now, self.failsafe) {
            inner.swallowed.push(ev);
        } else {
            enqueue_delivered(ev);
        }
        false
    }

    pub fn on_passthrough_event<F>(&self, ev: MacKeyEvent, enqueue_delivered: F)
    where
        F: FnOnce(MacKeyEvent),
    {
        let _inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        enqueue_delivered(ev);
    }
}

impl Default for EventGrabGate {
    fn default() -> Self {
        Self::new(GRAB_FAILSAFE)
    }
}

// ============================================================================
// macOS native implementation (CoreGraphics + Carbon TIS + CoreFoundation + AX)
// ============================================================================

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use std::collections::VecDeque;
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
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

    const K_CG_EVENT_FLAG_MASK_ALPHA_SHIFT: u64 = 1 << 16;
    const K_CG_EVENT_FLAG_MASK_SHIFT: u64 = 1 << 17;
    const K_CG_EVENT_FLAG_MASK_CONTROL: u64 = 1 << 18;
    const K_CG_EVENT_FLAG_MASK_ALTERNATE: u64 = 1 << 19;
    const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 1 << 20;
    const SHORTCUT_FLAGS: u64 =
        K_CG_EVENT_FLAG_MASK_CONTROL | K_CG_EVENT_FLAG_MASK_ALTERNATE | K_CG_EVENT_FLAG_MASK_COMMAND;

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
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
        fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
        fn CGEventGetFlags(event: CGEventRef) -> u64;
        fn CGEventSetFlags(event: CGEventRef, flags: u64);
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
            let opts = CFDictionaryCreate(
                ptr::null(),
                &key,
                &val,
                1,
                ptr::null(),
                ptr::null(),
            );
            if opts.is_null() {
                return AXIsProcessTrusted();
            }
            let trusted = AXIsProcessTrustedWithOptions(opts);
            CFRelease(opts);
            trusted
        }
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
        queue: Mutex<VecDeque<MacKeyEvent>>,
        cv: Condvar,
        gate: EventGrabGate,
        tap_port: AtomicPtr<c_void>,
        runloop: AtomicPtr<c_void>,
        tap_failed: AtomicBool,
    }

    impl TapContext {
        fn enqueue(&self, ev: MacKeyEvent) {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(ev);
            self.cv.notify_one();
        }
    }

    fn modifier_flag_for_evdev(ev_code: u16) -> Option<u64> {
        Some(match ev_code {
            KEY_LEFTSHIFT | KEY_RIGHTSHIFT => K_CG_EVENT_FLAG_MASK_SHIFT,
            KEY_LEFTCTRL | KEY_RIGHTCTRL => K_CG_EVENT_FLAG_MASK_CONTROL,
            KEY_LEFTALT | KEY_RIGHTALT => K_CG_EVENT_FLAG_MASK_ALTERNATE,
            KEY_LEFTMETA | KEY_RIGHTMETA => K_CG_EVENT_FLAG_MASK_COMMAND,
            _ => return None,
        })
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
            return event;
        }

        let user_data = unsafe { CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_USER_DATA) };
        if user_data == RETYPE_MAGIC {
            return event;
        }

        let now = Instant::now();
        if etype == K_CG_EVENT_LEFT_MOUSE_DOWN
            || etype == K_CG_EVENT_RIGHT_MOUSE_DOWN
            || etype == K_CG_EVENT_OTHER_MOUSE_DOWN
        {
            let btn = match etype {
                K_CG_EVENT_LEFT_MOUSE_DOWN => BTN_LEFT,
                K_CG_EVENT_RIGHT_MOUSE_DOWN => BTN_RIGHT,
                _ => BTN_MIDDLE,
            };
            ctx.gate.on_passthrough_event(
                MacKeyEvent {
                    code: btn,
                    value: 1,
                    is_pointer: true,
                    timestamp: now,
                },
                |ev| ctx.enqueue(ev),
            );
            return event;
        }

        let mac_code =
            unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) } as u16;
        let Some(ev_code) = mac_to_evdev(mac_code) else {
            return event;
        };

        if etype == K_CG_EVENT_KEY_DOWN {
            let flags = unsafe { CGEventGetFlags(event) };
            let is_shortcut = (flags & SHORTCUT_FLAGS) != 0;
            let swallow = ctx.gate.on_key_down(
                mac_code,
                MacKeyEvent {
                    code: ev_code,
                    value: 1,
                    is_pointer: false,
                    timestamp: now,
                },
                is_shortcut,
                now,
                |ev| ctx.enqueue(ev),
            );
            if swallow {
                return ptr::null_mut();
            }
        } else if etype == K_CG_EVENT_KEY_UP {
            let swallow = ctx.gate.on_key_up(
                mac_code,
                MacKeyEvent {
                    code: ev_code,
                    value: 0,
                    is_pointer: false,
                    timestamp: now,
                },
                now,
                |ev| ctx.enqueue(ev),
            );
            if swallow {
                return ptr::null_mut();
            }
        } else if etype == K_CG_EVENT_FLAGS_CHANGED {
            if let Some(flag_bit) = modifier_flag_for_evdev(ev_code) {
                let flags = unsafe { CGEventGetFlags(event) };
                let val = if (flags & flag_bit) != 0 { 1 } else { 0 };
                ctx.gate.on_modifier(
                    MacKeyEvent {
                        code: ev_code,
                        value: val,
                        is_pointer: false,
                        timestamp: now,
                    },
                    now,
                    |ev| ctx.enqueue(ev),
                );
            }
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
                queue: Mutex::new(VecDeque::new()),
                cv: Condvar::new(),
                gate: EventGrabGate::default(),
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

        pub fn supports_grab(&self) -> bool {
            true
        }

        pub fn can_grab_while_keys_held(&self) -> bool {
            true
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            self.thread.is_some() && !self.ctx.tap_failed.load(Ordering::Acquire)
        }

        pub fn grab_keyboards(&self) -> Vec<MacKeyEvent> {
            self.ctx.gate.begin_grab(|| self.read_nonblocking())
        }

        pub fn drain_grabbed(&self) -> Vec<MacKeyEvent> {
            self.ctx.gate.drain_swallowed()
        }

        pub fn ungrab_keyboards(&self) -> Vec<MacKeyEvent> {
            self.ctx.gate.end_grab()
        }

        pub fn is_capslock_on(&self) -> bool {
            let flags = unsafe { CGEventSourceFlagsState(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM) };
            (flags & K_CG_EVENT_FLAG_MASK_ALPHA_SHIFT) != 0
        }

        pub fn read_nonblocking(&self) -> Vec<MacKeyEvent> {
            let mut q = self.ctx.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.drain(..).collect()
        }

        pub fn poll(&mut self, timeout: Duration) -> Vec<MacKeyEvent> {
            self.maybe_retry_tap();
            let mut q = self.ctx.queue.lock().unwrap_or_else(|e| e.into_inner());
            if !q.is_empty() {
                return q.drain(..).collect();
            }
            let (mut q, _) = self
                .ctx
                .cv
                .wait_timeout_while(q, timeout, |queue| queue.is_empty())
                .unwrap_or_else(|e| e.into_inner());
            q.drain(..).collect()
        }

        pub fn close(&mut self) {
            let rl = self.ctx.runloop.swap(ptr::null_mut(), Ordering::AcqRel);
            if !rl.is_null() {
                unsafe { CFRunLoopStop(rl) };
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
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

        fn post(&self, mac_code: u16, key_down: bool, shift: bool) {
            unsafe {
                let ev = CGEventCreateKeyboardEvent(self.source, mac_code, key_down);
                if ev.is_null() {
                    return;
                }
                CGEventSetIntegerValueField(ev, K_CG_EVENT_SOURCE_USER_DATA, RETYPE_MAGIC);
                CGEventSetFlags(ev, if shift { K_CG_EVENT_FLAG_MASK_SHIFT } else { 0 });
                CGEventPost(K_CG_SESSION_EVENT_TAP, ev);
                CFRelease(ev as CFTypeRef);
            }
        }

        pub fn tap(&self, evdev_code: u16, shift: bool, delay: Option<Duration>) {
            let Some(mac_code) = evdev_to_mac(evdev_code) else {
                return;
            };
            let d = delay.unwrap_or(self.key_delay);
            self.post(mac_code, true, shift);
            if !d.is_zero() {
                thread::sleep(d);
            }
            self.post(mac_code, false, shift);
            if !d.is_zero() {
                thread::sleep(d);
            }
        }

        pub fn send_backspaces(&self, count: usize) {
            for _ in 0..count {
                self.tap(KEY_BACKSPACE, false, None);
            }
        }

        pub fn send_switch_layout(&self, _method: &str) {
            // Direct Carbon TIS switching happens in MacLayoutManager::switch_to.
        }

        pub fn replay_keystrokes(&self, keys: &[KeyStroke]) {
            for ks in keys {
                self.tap(ks.code, ks.shift, None);
            }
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

        pub fn supports_grab(&self) -> bool {
            true
        }

        pub fn can_grab_while_keys_held(&self) -> bool {
            true
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            false
        }

        pub fn grab_keyboards(&self) -> Vec<MacKeyEvent> {
            Vec::new()
        }

        pub fn drain_grabbed(&self) -> Vec<MacKeyEvent> {
            Vec::new()
        }

        pub fn ungrab_keyboards(&self) -> Vec<MacKeyEvent> {
            Vec::new()
        }

        pub fn is_capslock_on(&self) -> bool {
            false
        }

        pub fn read_nonblocking(&self) -> Vec<MacKeyEvent> {
            Vec::new()
        }

        pub fn poll(&mut self, _timeout: Duration) -> Vec<MacKeyEvent> {
            Vec::new()
        }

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

        pub fn tap(&self, _evdev_code: u16, _shift: bool, _delay: Option<Duration>) {}

        pub fn send_backspaces(&self, _count: usize) {}

        pub fn send_switch_layout(&self, _method: &str) {}

        pub fn replay_keystrokes(&self, _keys: &[KeyStroke]) {}

        pub fn close(&mut self) {}
    }
}

pub use imp::{is_accessibility_trusted, MacInputMonitor, MacLayoutManager, MacVirtualKeyboard};

#[cfg(test)]
mod tests {
    use super::*;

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
            parse_mac_input_source_id("com.apple.keylayout.ABC-AZERTY"),
            None
        );
    }

    #[test]
    fn grab_gate_swallows_and_releases_cleanly() {
        let gate = EventGrabGate::new(Duration::from_secs(1));
        let t0 = Instant::now();
        let mut delivered = Vec::new();

        let pre_ev = MacKeyEvent {
            code: KEY_A,
            value: 1,
            is_pointer: false,
            timestamp: t0,
        };
        assert!(!gate.on_key_down(0x00, pre_ev, false, t0, |e| delivered.push(e)));
        assert_eq!(delivered.len(), 1);

        let drained = gate.begin_grab_at(|| std::mem::take(&mut delivered), t0);
        assert_eq!(drained.len(), 1);

        let sw_down = MacKeyEvent {
            code: KEY_B,
            value: 1,
            is_pointer: false,
            timestamp: t0,
        };
        assert!(gate.on_key_down(0x0B, sw_down, false, t0, |e| delivered.push(e)));
        assert!(delivered.is_empty());

        let swallowed = gate.end_grab();
        assert_eq!(swallowed.len(), 1);
        assert_eq!(swallowed[0].code, KEY_B);

        // Key-up for a swallowed press still returns true (swallow release) even after end_grab,
        // while delivering to daemon so held-key tracking stays accurate.
        let sw_up = MacKeyEvent {
            code: KEY_B,
            value: 0,
            is_pointer: false,
            timestamp: t0,
        };
        assert!(gate.on_key_up(0x0B, sw_up, t0, |e| delivered.push(e)));
        assert_eq!(delivered.len(), 1);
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
}
