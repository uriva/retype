//! Native Linux evdev + uinput pass-through I/O and Wayland/X11 layout tracker (zero C bindings).

use rustc_hash::FxHashSet;
use std::env;
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use crate::keycodes::{
    KeyStroke, Layout, EV_KEY, EV_SYN, KEY_BACKSPACE, KEY_KEYBOARD, KEY_LEFTMETA, KEY_LEFTSHIFT,
    KEY_SPACE, SYN_REPORT,
};

const EVIOCGRAB: libc::c_ulong = 0x4004_4590;
const EVIOCGKEY_96: libc::c_ulong = 0x8060_4518;
const UI_SET_EVBIT: libc::c_ulong = 0x4004_5564;
const UI_SET_KEYBIT: libc::c_ulong = 0x4004_5565;
const UI_DEV_SETUP: libc::c_ulong = 0x405c_5503;
const UI_DEV_CREATE: libc::c_ulong = 0x5501;
const UI_DEV_DESTROY: libc::c_ulong = 0x5502;
const VIRTUAL_KBD_NAME: &str = "retype-virtual-keyboard";
// Vendor 0x0FAC is recognized by `keyd` as a virtual device (`dev->is_virtual`),
// so `keyd` will not grab `retype-virtual-keyboard` and create a feedback deadlock.
// Product 0x0104 stays distinct from keyd's own 0x0ADE/0x1ADE devices.
const VIRTUAL_KBD_VENDOR: u16 = 0x0FAC;
const VIRTUAL_KBD_PRODUCT: u16 = 0x0104;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InputEvent {
    pub tv_sec: libc::time_t,
    pub tv_usec: libc::suseconds_t,
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

#[repr(C)]
struct InputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
struct UinputSetup {
    id: InputId,
    name: [u8; 80],
    ff_effects_max: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct RawKeyEvent {
    pub code: u16,
    pub value: i32, // 0=up, 1=down, 2=repeat
    pub timestamp_us: u64,
}

pub struct VirtualKeyboard {
    file: File,
    pub key_delay: Duration,
    held_keys: FxHashSet<u16>,
}

impl VirtualKeyboard {
    pub fn new(key_delay_ms: f64) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/uinput")?;
        let fd = file.as_raw_fd();

        unsafe {
            if libc::ioctl(fd, UI_SET_EVBIT as _, EV_KEY as libc::c_int) < 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::ioctl(fd, UI_SET_EVBIT as _, EV_SYN as libc::c_int) < 0 {
                return Err(io::Error::last_os_error());
            }
            for code in 1..249u16 {
                let _ = libc::ioctl(fd, UI_SET_KEYBIT as _, code as libc::c_int);
            }
            for code in 352..536u16 {
                let _ = libc::ioctl(fd, UI_SET_KEYBIT as _, code as libc::c_int);
            }
            let _ = libc::ioctl(fd, UI_SET_KEYBIT as _, KEY_KEYBOARD as libc::c_int);

            let mut setup = UinputSetup {
                id: InputId {
                    bustype: 0x03, // BUS_USB
                    vendor: VIRTUAL_KBD_VENDOR,
                    product: VIRTUAL_KBD_PRODUCT,
                    version: 1,
                },
                name: [0u8; 80],
                ff_effects_max: 0,
            };
            let nb = VIRTUAL_KBD_NAME.as_bytes();
            setup.name[..nb.len()].copy_from_slice(nb);

            if libc::ioctl(fd, UI_DEV_SETUP as _, &setup) < 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::ioctl(fd, UI_DEV_CREATE as _) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        // Brief settle for udev/libinput (and any remapper watcher) to register virtual keyboard
        thread::sleep(Duration::from_millis(200));
        Ok(Self {
            file,
            key_delay: Duration::from_secs_f64((key_delay_ms / 1000.0).max(0.001)),
            held_keys: FxHashSet::default(),
        })
    }

    /// Return `true` if another daemon (e.g. a keyboard remapper) holds an exclusive
    /// `EVIOCGRAB` on our own `retype-virtual-keyboard` event node, which would cause a
    /// mutual-grab deadlock and swallow all typing if we also grab its virtual keyboard.
    pub fn is_exclusively_grabbed() -> bool {
        let Ok(entries) = fs::read_dir("/dev/input") else {
            return false;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            if !fname.to_string_lossy().starts_with("event") {
                continue;
            }
            let Ok(file) = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(entry.path())
            else {
                continue;
            };
            let fd = file.as_raw_fd();
            if read_device_name(fd) != VIRTUAL_KBD_NAME {
                continue;
            }
            let rc = unsafe { libc::ioctl(fd, EVIOCGRAB as _, 1 as libc::c_int) };
            if rc == 0 {
                unsafe {
                    let _ = libc::ioctl(fd, EVIOCGRAB as _, 0 as libc::c_int);
                }
                return false;
            }
            if io::Error::last_os_error().raw_os_error() == Some(libc::EBUSY) {
                return true;
            }
        }
        false
    }

    fn emit(&mut self, ev_type: u16, code: u16, value: i32) {
        let ev = InputEvent {
            tv_sec: 0,
            tv_usec: 0,
            ev_type,
            code,
            value,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&ev as *const InputEvent) as *const u8,
                std::mem::size_of::<InputEvent>(),
            )
        };
        let _ = self.file.write_all(bytes);
    }

    pub fn forward_raw(&mut self, code: u16, value: i32) {
        if value == 0 {
            self.held_keys.remove(&code);
        } else {
            self.held_keys.insert(code);
        }
        self.emit(EV_KEY, code, value);
        self.emit(EV_SYN, SYN_REPORT, 0);
    }

    pub fn release_all_held(&mut self) -> Vec<u16> {
        let codes: Vec<u16> = self.held_keys.drain().collect();
        for &code in &codes {
            self.emit(EV_KEY, code, 0);
            self.emit(EV_SYN, SYN_REPORT, 0);
        }
        codes
    }

    pub fn tap(&mut self, code: u16) {
        self.forward_raw(code, 1);
        thread::sleep(self.key_delay);
        self.forward_raw(code, 0);
        thread::sleep(self.key_delay);
    }

    pub fn send_backspaces(&mut self, count: usize) {
        for _ in 0..count {
            self.tap(KEY_BACKSPACE);
        }
    }

    pub fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
        for ks in keys {
            if ks.shift {
                self.forward_raw(KEY_LEFTSHIFT, 1);
                thread::sleep(self.key_delay);
            }
            self.tap(ks.code);
            if ks.shift {
                self.forward_raw(KEY_LEFTSHIFT, 0);
                thread::sleep(self.key_delay);
            }
        }
    }

    pub fn send_super_space(&mut self) {
        self.send_super_space_n(1);
    }

    /// Hold Super and tap Space `taps` times (1 tap switches MRU pair; 2 taps reaches a 3rd layout).
    pub fn send_super_space_n(&mut self, taps: usize) {
        let taps = taps.max(1);
        self.forward_raw(KEY_LEFTMETA, 1);
        thread::sleep(Duration::from_millis(6));
        for _ in 0..taps {
            self.forward_raw(KEY_SPACE, 1);
            thread::sleep(Duration::from_millis(6));
            self.forward_raw(KEY_SPACE, 0);
            thread::sleep(Duration::from_millis(6));
        }
        self.forward_raw(KEY_LEFTMETA, 0);
        thread::sleep(Duration::from_millis(6));
    }
}

impl Drop for VirtualKeyboard {
    fn drop(&mut self) {
        self.release_all_held();
        unsafe {
            let _ = libc::ioctl(self.file.as_raw_fd(), UI_DEV_DESTROY as _);
        }
    }
}

pub struct KeyboardDevice {
    pub path: PathBuf,
    pub name: String,
    pub file: File,
    grabbed: bool,
}

impl Drop for KeyboardDevice {
    fn drop(&mut self) {
        if self.grabbed {
            unsafe {
                let _ = libc::ioctl(self.file.as_raw_fd(), EVIOCGRAB as _, 0 as libc::c_int);
            }
        }
    }
}

fn read_device_name(fd: RawFd) -> String {
    let mut buf = [0u8; 256];
    let req: libc::c_ulong = 0x8000_4506 | ((buf.len() as libc::c_ulong) << 16);
    let n = unsafe { libc::ioctl(fd, req as _, buf.as_mut_ptr()) };
    if n <= 0 {
        return String::new();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).to_string()
}

fn any_key_held(fd: RawFd) -> bool {
    let mut bits = [0u8; 96];
    let n = unsafe { libc::ioctl(fd, EVIOCGKEY_96 as _, bits.as_mut_ptr()) };
    if n < 0 {
        return false;
    }
    bits.iter().any(|&b| b != 0)
}

fn device_has_qwerty_keys(fd: RawFd) -> bool {
    let mut bits = [0u8; 96];
    // EVIOCGBIT(EV_KEY=1, 96)
    let req: libc::c_ulong = 0x8000_4520 | 1 | ((bits.len() as libc::c_ulong) << 16);
    let n = unsafe { libc::ioctl(fd, req as _, bits.as_mut_ptr()) };
    if n <= 0 {
        return false;
    }
    let has_bit = |code: usize| (bits[code / 8] & (1 << (code % 8))) != 0;
    // Must have A, Z, Q, and Space
    has_bit(30) && has_bit(44) && has_bit(16) && has_bit(57)
}

pub struct InputMonitor {
    pub devices: Vec<KeyboardDevice>,
    pub permission_errors: Vec<String>,
    last_dev_input_mtime: Option<SystemTime>,
}

impl InputMonitor {
    pub fn new() -> Self {
        Self {
            devices: Vec::new(),
            permission_errors: Vec::new(),
            last_dev_input_mtime: None,
        }
    }

    pub fn scan(&mut self, grab: bool) -> usize {
        self.permission_errors.clear();
        self.last_dev_input_mtime = fs::metadata("/dev/input")
            .and_then(|m| m.modified())
            .ok();
        let before = self.devices.len();
        let Ok(entries) = fs::read_dir("/dev/input") else {
            return 0;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let fname = entry.file_name();
            let fname_s = fname.to_string_lossy();
            if !fname_s.starts_with("event") {
                continue;
            }
            if self.devices.iter().any(|d| d.path == path) {
                continue;
            }
            match OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&path)
            {
                Ok(file) => {
                    let fd = file.as_raw_fd();
                    let name = read_device_name(fd);
                    if name == VIRTUAL_KBD_NAME || name.to_lowercase().contains("retype") {
                        continue;
                    }
                    if !device_has_qwerty_keys(fd) {
                        continue;
                    }
                    let mut grabbed = false;
                    if grab {
                        // Never EVIOCGRAB while a physical key (especially Ctrl/Alt/Shift) is held,
                        // otherwise the OS never sees the physical key-up and the modifier sticks!
                        let wait_deadline = Instant::now() + Duration::from_millis(1500);
                        while any_key_held(fd) && Instant::now() < wait_deadline {
                            thread::sleep(Duration::from_millis(10));
                        }
                        if any_key_held(fd) {
                            // Retry on the next rescan instead of forwarding from an ungrabbed device.
                            self.last_dev_input_mtime = None;
                            continue;
                        }
                        let rc = unsafe { libc::ioctl(fd, EVIOCGRAB as _, 1 as libc::c_int) };
                        if rc != 0 {
                            // Another daemon (e.g. keyd/kanata) already holds an exclusive grab;
                            // skip rather than attaching ungrabbed (which would double-type on ungrab).
                            continue;
                        }
                        grabbed = true;
                    }
                    self.devices.push(KeyboardDevice {
                        path,
                        name,
                        file,
                        grabbed,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                    self.permission_errors.push(format!("{}: {e}", path.display()));
                }
                Err(_) => {}
            }
        }
        self.devices.len().saturating_sub(before)
    }

    pub fn rescan_if_changed(&mut self, grab: bool) -> usize {
        let cur_mtime = fs::metadata("/dev/input")
            .and_then(|m| m.modified())
            .ok();
        if cur_mtime.is_some() && cur_mtime == self.last_dev_input_mtime {
            return 0;
        }
        let added = self.scan(grab);
        if added > 0 {
            for dev in &self.devices[self.devices.len() - added..] {
                eprintln!(
                    "[INFO] Input device connected: {} ({})",
                    dev.name,
                    dev.path.display()
                );
            }
        }
        added
    }

    pub fn poll_events(&mut self, extra_fd: Option<RawFd>, timeout_ms: i32) -> (Vec<RawKeyEvent>, bool) {
        let mut pfds: Vec<libc::pollfd> = self
            .devices
            .iter()
            .map(|d| libc::pollfd {
                fd: d.file.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        if let Some(efd) = extra_fd {
            pfds.push(libc::pollfd {
                fd: efd,
                events: libc::POLLIN,
                revents: 0,
            });
        }
        if pfds.is_empty() {
            thread::sleep(Duration::from_millis(timeout_ms.max(10) as u64));
            return (Vec::new(), false);
        }
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, timeout_ms) };
        if rc <= 0 {
            return (Vec::new(), false);
        }
        let mut events = Vec::new();
        let dev_count = self.devices.len();
        let ev_size = std::mem::size_of::<InputEvent>();
        let mut raw_buf = [0u8; 24 * 64];
        let mut disconnected: Vec<usize> = Vec::new();
        for i in 0..dev_count {
            let revents = pfds[i].revents;
            let mut dead = (revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0;
            if (revents & libc::POLLIN) != 0 {
                loop {
                    match self.devices[i].file.read(&mut raw_buf) {
                        Ok(0) => {
                            dead = true;
                            break;
                        }
                        Ok(n) => {
                            if n < ev_size {
                                break;
                            }
                            for chunk in raw_buf[..n - (n % ev_size)].chunks_exact(ev_size) {
                                let ev: InputEvent = unsafe {
                                    std::ptr::read_unaligned(chunk.as_ptr() as *const InputEvent)
                                };
                                if ev.ev_type == EV_KEY {
                                    let timestamp_us = if ev.tv_sec >= 0 && ev.tv_usec >= 0 {
                                        (ev.tv_sec as u64)
                                            .saturating_mul(1_000_000)
                                            .saturating_add(ev.tv_usec as u64)
                                    } else {
                                        0
                                    };
                                    events.push(RawKeyEvent {
                                        code: ev.code,
                                        value: ev.value,
                                        timestamp_us,
                                    });
                                }
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            dead = true;
                            break;
                        }
                    }
                }
            }
            if dead {
                disconnected.push(i);
            }
        }
        for i in disconnected.into_iter().rev() {
            let dev = self.devices.remove(i);
            eprintln!(
                "[INFO] Input device disconnected: {} ({})",
                dev.name,
                dev.path.display()
            );
        }
        let extra_ready = extra_fd.is_some() && (pfds[dev_count].revents & libc::POLLIN) != 0;
        (events, extra_ready)
    }
}

/// Parse an IBus engine string (e.g. `xkb:ru::rus`, `xkb:il::heb`, `xkb:us::eng`), XKB layout
/// identifier (e.g. `us`, `il`, `il+si1452`, `ru`, `ru+winkeys`), or human-readable XKB keymap
/// name (e.g. `English (US)`, `Hebrew (SI-1452-2)`, `Russian (winkeys)`) into a [`Layout`].
/// Rejects non-standard/phonetic keymaps whose physical key positions differ from US/IL/ЙЦУКЕН.
pub fn parse_linux_layout_id(raw: &str) -> Option<Layout> {
    let low = raw.trim().to_lowercase();
    if low.is_empty() {
        return None;
    }
    if low.contains("phonetic")
        || low.contains("dvorak")
        || low.contains("colemak")
        || low.contains("workman")
        || low.contains("norman")
        || low.contains("azerty")
        || low.contains("qwertz")
        || low.contains("typewriter")
        || low.contains("yazherty")
        || low.contains("biblical")
        || low.contains("tiro")
        || low.contains("lyx")
        || low.contains("legacy")
        || low.contains("ruchey")
        || low
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| matches!(tok, "dvp" | "dos" | "engineering"))
    {
        return None;
    }

    // IBus engine form: `xkb:<layout>:<variant>:<lang>`
    if let Some(rest) = low.strip_prefix("xkb:") {
        let layout_part = rest.split(':').next().unwrap_or("");
        let variant_part = rest.split(':').nth(1).unwrap_or("");
        return match layout_part {
            "ru" => {
                if variant_part.contains("qwerty") {
                    None
                } else {
                    Some(Layout::Ru)
                }
            }
            "il" => {
                if variant_part.contains("qwerty") {
                    None
                } else {
                    Some(Layout::Il)
                }
            }
            "us" | "gb" => {
                if variant_part.contains("rus") || variant_part.contains("heb") {
                    None
                } else {
                    Some(Layout::Us)
                }
            }
            _ => None,
        };
    }

    // GNOME gsettings / XKB layout[+variant], layout(variant), or human-readable keymap name
    let base = low
        .split(['+', '(', ':', '-'])
        .next()
        .unwrap_or("")
        .trim();
    match base {
        "ru" | "russian" => {
            if low.contains("qwerty") {
                None
            } else {
                Some(Layout::Ru)
            }
        }
        "il" | "he" | "hebrew" => {
            if low.contains("qwerty") {
                None
            } else {
                Some(Layout::Il)
            }
        }
        "us" | "gb" | "en" | "english" => {
            if low.contains("rus") || low.contains("heb") {
                None
            } else {
                Some(Layout::Us)
            }
        }
        _ => None,
    }
}

fn parse_xkb_layout_and_variant(layout: &str, variant: &str) -> Option<Layout> {
    let layout = layout.trim();
    if layout.is_empty() {
        return None;
    }
    let variant = variant.trim();
    if variant.is_empty() {
        parse_linux_layout_id(layout)
    } else {
        parse_linux_layout_id(&format!("{layout}+{variant}"))
    }
}

fn dedup_layouts(slots: &[Option<Layout>]) -> Vec<Layout> {
    let mut out = Vec::new();
    for lay in slots.iter().flatten() {
        if !out.contains(lay) {
            out.push(*lay);
        }
    }
    out
}

/// Parse `gsettings get org.gnome.desktop.input-sources sources` output, e.g.
/// `[('xkb', 'us'), ('xkb', 'ru+winkeys')]`, into deduplicated [`Layout`] values.
pub fn parse_gsettings_sources(raw: &str) -> Vec<Layout> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(open) = rest.find('(') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find(')') else {
            break;
        };
        let tuple = &rest[..close];
        rest = &rest[close + 1..];
        let parts: Vec<&str> = tuple
            .split(',')
            .map(|p| p.trim().trim_matches('\'').trim_matches('"'))
            .collect();
        if parts.len() >= 2 && matches!(parts[0], "xkb" | "ibus") {
            if let Some(lay) = parse_linux_layout_id(parts[1]) {
                if !out.contains(&lay) {
                    out.push(lay);
                }
            }
        }
    }
    out
}

/// Parse `setxkbmap -query` output (`layout: us,ru` and optional `variant: ,winkeys`).
pub fn parse_setxkbmap_query(raw: &str) -> Vec<Layout> {
    let mut layouts_line = "";
    let mut variants_line = "";
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("layout:") {
            layouts_line = v.trim();
        } else if let Some(v) = trimmed.strip_prefix("variant:") {
            variants_line = v.trim();
        }
    }
    if layouts_line.is_empty() {
        return Vec::new();
    }
    let variants: Vec<&str> = variants_line.split(',').collect();
    let mut out = Vec::new();
    for (idx, code) in layouts_line.split(',').enumerate() {
        let variant = variants.get(idx).copied().unwrap_or("");
        if let Some(lay) = parse_xkb_layout_and_variant(code, variant) {
            if !out.contains(&lay) {
                out.push(lay);
            }
        }
    }
    out
}

/// Parsed keyboard layout table and active layout from a Wayland compositor query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositorLayoutState {
    /// Positional XKB layout slots (`None` for unsupported layouts at that index).
    pub slots: Vec<Option<Layout>>,
    /// Currently active supported layout, if resolvable.
    pub active: Option<Layout>,
}

impl CompositorLayoutState {
    /// Supported `(Layout, original_index)` pairs in OS order.
    pub fn indexed_layouts(&self) -> Vec<(Layout, usize)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, lay)| lay.map(|l| (l, i)))
            .collect()
    }

    /// Deduplicated supported layouts in OS order.
    pub fn installed_layouts(&self) -> Vec<Layout> {
        dedup_layouts(&self.slots)
    }
}

#[derive(serde::Deserialize)]
struct HyprDevices {
    #[serde(default)]
    keyboards: Vec<HyprKeyboard>,
}

#[derive(serde::Deserialize)]
struct HyprKeyboard {
    #[serde(default)]
    name: String,
    #[serde(default)]
    layout: String,
    #[serde(default)]
    variant: String,
    #[serde(default)]
    active_keymap: String,
    #[serde(default)]
    active_layout_index: Option<i64>,
    #[serde(default)]
    main: bool,
}

/// Parse `hyprctl -j devices` JSON output into positional layout slots and the active layout.
/// Skips `retype-virtual-keyboard` (or any keyboard whose name contains `retype`), preferring
/// `main: true` over other physical keyboards.
pub fn parse_hyprland_devices(raw: &str) -> Option<CompositorLayoutState> {
    let devices: HyprDevices = serde_json::from_str(raw).ok()?;
    let candidates: Vec<&HyprKeyboard> = devices
        .keyboards
        .iter()
        .filter(|kb| !kb.name.to_lowercase().contains("retype"))
        .collect();
    let kb = candidates
        .iter()
        .copied()
        .find(|kb| kb.main && !kb.layout.trim().is_empty())
        .or_else(|| candidates.iter().copied().find(|kb| kb.main))
        .or_else(|| {
            candidates
                .iter()
                .copied()
                .find(|kb| !kb.layout.trim().is_empty())
        })
        .or_else(|| candidates.first().copied())?;

    let variants: Vec<&str> = kb.variant.split(',').collect();
    let slots: Vec<Option<Layout>> = if kb.layout.trim().is_empty() {
        Vec::new()
    } else {
        kb.layout
            .split(',')
            .enumerate()
            .map(|(idx, code)| {
                let variant = variants.get(idx).copied().unwrap_or("");
                parse_xkb_layout_and_variant(code, variant)
            })
            .collect()
    };

    let active = kb
        .active_layout_index
        .and_then(|v| usize::try_from(v).ok())
        .and_then(|idx| slots.get(idx).copied())
        .unwrap_or_else(|| parse_linux_layout_id(&kb.active_keymap));

    Some(CompositorLayoutState { slots, active })
}

#[derive(serde::Deserialize)]
struct SwayInput {
    #[serde(default)]
    identifier: String,
    #[serde(default)]
    name: String,
    #[serde(rename = "type", default)]
    input_type: String,
    #[serde(default)]
    xkb_layout_names: Option<Vec<String>>,
    #[serde(default)]
    xkb_active_layout_index: Option<i64>,
    #[serde(default)]
    xkb_active_layout_name: Option<String>,
}

/// Parse `swaymsg -t get_inputs` JSON output into positional layout slots and the active layout.
/// Skips virtual `retype` keyboards and prefers a physical keyboard with non-empty `xkb_layout_names`.
pub fn parse_sway_inputs(raw: &str) -> Option<CompositorLayoutState> {
    let inputs: Vec<SwayInput> = serde_json::from_str(raw).ok()?;
    let candidates: Vec<&SwayInput> = inputs
        .iter()
        .filter(|inp| {
            inp.input_type == "keyboard"
                && !inp.name.to_lowercase().contains("retype")
                && !inp.identifier.to_lowercase().contains("retype")
        })
        .collect();
    let kb = candidates
        .iter()
        .copied()
        .find(|inp| inp.xkb_layout_names.as_deref().is_some_and(|n| !n.is_empty()))
        .or_else(|| candidates.first().copied())?;

    let names = kb.xkb_layout_names.as_deref().unwrap_or(&[]);
    let slots: Vec<Option<Layout>> = names.iter().map(|n| parse_linux_layout_id(n)).collect();

    let active = kb
        .xkb_active_layout_index
        .and_then(|v| usize::try_from(v).ok())
        .and_then(|idx| slots.get(idx).copied())
        .unwrap_or_else(|| {
            kb.xkb_active_layout_name
                .as_deref()
                .and_then(parse_linux_layout_id)
        });

    Some(CompositorLayoutState { slots, active })
}

fn read_gvariant_string<I: Iterator<Item = char>>(chars: &mut I, quote: char) -> String {
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(escaped) = chars.next() {
                out.push(escaped);
            }
        } else if c == quote {
            break;
        } else {
            out.push(c);
        }
    }
    out
}

fn skip_gvariant_string<I: Iterator<Item = char>>(chars: &mut I, quote: char) {
    while let Some(c) = chars.next() {
        if c == '\\' {
            let _ = chars.next();
        } else if c == quote {
            break;
        }
    }
}

/// Parse KDE Plasma `org.kde.KeyboardLayouts.getLayoutsList` GVariant output, e.g.
/// `([('us', '', 'English (US)'), ('il', '', 'Hebrew'), ('ru', 'winkeys', 'Russian')],)`.
/// Preserves original positional layout indices (`None` for unsupported layouts).
pub fn parse_kde_layouts_list(raw: &str) -> Vec<Option<Layout>> {
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\'' || c == '"' {
            skip_gvariant_string(&mut chars, c);
        } else if c == '[' {
            break;
        }
    }

    let mut slots = Vec::new();
    while let Some(c) = chars.next() {
        match c {
            ']' => break,
            '\'' | '"' => skip_gvariant_string(&mut chars, c),
            '(' => {
                let mut fields = Vec::new();
                while let Some(tc) = chars.next() {
                    match tc {
                        ')' => break,
                        '\'' | '"' => fields.push(read_gvariant_string(&mut chars, tc)),
                        _ => {}
                    }
                }
                if !fields.is_empty() {
                    let code = fields.first().map(String::as_str).unwrap_or("");
                    let variant = fields.get(1).map(String::as_str).unwrap_or("");
                    let display = fields.get(2).map(String::as_str).unwrap_or("");
                    let layout = if !code.trim().is_empty() {
                        parse_xkb_layout_and_variant(code, variant)
                    } else {
                        parse_linux_layout_id(display)
                    };
                    slots.push(layout);
                }
            }
            _ => {}
        }
    }
    slots
}

/// Parse KDE Plasma `org.kde.KeyboardLayouts.getLayout` GVariant output, e.g. `(uint32 1,)` or `(1,)`.
pub fn parse_kde_layout_index(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix('(')?.strip_suffix(')')?;
    let inner = inner.trim().trim_end_matches(',').trim();
    let num = inner.split_whitespace().last()?;
    num.parse::<usize>().ok()
}

/// Detected Linux desktop/compositor keyboard layout backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesktopBackend {
    Hyprland,
    Sway,
    Kde,
    GnomeIbus,
}

impl DesktopBackend {
    pub fn label(self) -> &'static str {
        match self {
            DesktopBackend::Hyprland => "Hyprland",
            DesktopBackend::Sway => "Sway",
            DesktopBackend::Kde => "KDE Plasma",
            DesktopBackend::GnomeIbus => "GNOME/IBus",
        }
    }
}

/// Command execution seam for Linux layout backends (injectable in unit tests).
pub trait CmdRunner {
    /// Run `program` with `args`, returning `Some(stdout)` if it exited successfully.
    fn run(&self, program: &str, args: &[&str]) -> Option<String>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SystemCmdRunner;

impl CmdRunner for SystemCmdRunner {
    fn run(&self, program: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(program).args(args).output().ok()?;
        if out.status.success() {
            Some(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            None
        }
    }
}

const KDE_GET_LAYOUTS_ARGS: &[&str] = &[
    "call",
    "--session",
    "--dest",
    "org.kde.keyboard",
    "--object-path",
    "/Layouts",
    "--method",
    "org.kde.KeyboardLayouts.getLayoutsList",
];

const KDE_GET_LAYOUT_ARGS: &[&str] = &[
    "call",
    "--session",
    "--dest",
    "org.kde.keyboard",
    "--object-path",
    "/Layouts",
    "--method",
    "org.kde.KeyboardLayouts.getLayout",
];

/// Detect the active Linux desktop layout backend using environment variables and an optional
/// KDE D-Bus probe when the desktop environment is ambiguous.
pub fn detect_desktop_backend_with<F, R>(get_env: F, runner: &R) -> DesktopBackend
where
    F: Fn(&str) -> Option<String>,
    R: CmdRunner,
{
    if get_env("HYPRLAND_INSTANCE_SIGNATURE").is_some_and(|v| !v.trim().is_empty()) {
        return DesktopBackend::Hyprland;
    }
    if get_env("SWAYSOCK").is_some_and(|v| !v.trim().is_empty()) {
        return DesktopBackend::Sway;
    }

    let xdg = get_env("XDG_CURRENT_DESKTOP")
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    let session = get_env("DESKTOP_SESSION")
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    let combined = format!("{xdg}:{session}");

    if combined.contains("kde") || combined.contains("plasma") {
        return DesktopBackend::Kde;
    }

    let is_known_other = [
        "gnome", "ubuntu", "cinnamon", "mate", "xfce", "budgie", "unity", "pantheon", "cosmic",
        "pop", "lxde", "lxqt", "hyprland", "sway",
    ]
    .iter()
    .any(|kw| combined.contains(kw));

    if !is_known_other
        && runner
            .run("gdbus", KDE_GET_LAYOUT_ARGS)
            .as_deref()
            .and_then(parse_kde_layout_index)
            .is_some()
    {
        return DesktopBackend::Kde;
    }

    DesktopBackend::GnomeIbus
}

pub fn detect_desktop_backend<R: CmdRunner>(runner: &R) -> DesktopBackend {
    detect_desktop_backend_with(|k| env::var(k).ok(), runner)
}

/// Cached Linux keyboard layout tracker supporting Hyprland, Sway, KDE Plasma, and GNOME/IBus.
pub struct LinuxLayoutTracker<R: CmdRunner = SystemCmdRunner> {
    backend: DesktopBackend,
    runner: R,
    cached: Layout,
    last_check: Option<Instant>,
    slots: Vec<Option<Layout>>,
    slots_checked: Option<Instant>,
}

/// Backwards-compatible alias for [`LinuxLayoutTracker`].
pub type GnomeLayoutTracker = LinuxLayoutTracker<SystemCmdRunner>;

impl Default for LinuxLayoutTracker<SystemCmdRunner> {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxLayoutTracker<SystemCmdRunner> {
    pub fn new() -> Self {
        let runner = SystemCmdRunner;
        let backend = detect_desktop_backend(&runner);
        Self::with_runner(backend, runner)
    }
}

impl<R: CmdRunner> LinuxLayoutTracker<R> {
    pub fn with_runner(backend: DesktopBackend, runner: R) -> Self {
        let mut t = Self {
            backend,
            runner,
            cached: Layout::Us,
            last_check: None,
            slots: Vec::new(),
            slots_checked: None,
        };
        t.refresh();
        t
    }

    pub fn backend(&self) -> DesktopBackend {
        self.backend
    }

    pub fn current(&mut self) -> Layout {
        if self
            .last_check
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(400))
        {
            self.refresh();
        }
        self.cached
    }

    pub fn invalidate(&mut self) {
        self.last_check = None;
    }

    fn refresh_kde_slots(&mut self) {
        if let Some(out) = self.runner.run("gdbus", KDE_GET_LAYOUTS_ARGS) {
            self.slots = parse_kde_layouts_list(&out);
            self.slots_checked = Some(Instant::now());
        }
    }

    /// Detect supported keyboard layouts installed on the user's Linux desktop.
    /// Uses native compositor IPC on Hyprland, Sway, and KDE Plasma; on GNOME/X11, tries
    /// `gsettings` first (accurate on Wayland), then `setxkbmap -query` (X11), then `ibus engine`.
    pub fn installed_sources(&self) -> Vec<Layout> {
        match self.backend {
            DesktopBackend::Hyprland => self
                .runner
                .run("hyprctl", &["-j", "devices"])
                .as_deref()
                .and_then(parse_hyprland_devices)
                .map(|s| s.installed_layouts())
                .unwrap_or_default(),
            DesktopBackend::Sway => self
                .runner
                .run("swaymsg", &["-t", "get_inputs"])
                .as_deref()
                .and_then(parse_sway_inputs)
                .map(|s| s.installed_layouts())
                .unwrap_or_default(),
            DesktopBackend::Kde => self
                .runner
                .run("gdbus", KDE_GET_LAYOUTS_ARGS)
                .as_deref()
                .map(|out| dedup_layouts(&parse_kde_layouts_list(out)))
                .unwrap_or_default(),
            DesktopBackend::GnomeIbus => {
                if let Some(out) = self
                    .runner
                    .run("gsettings", &["get", "org.gnome.desktop.input-sources", "sources"])
                {
                    let parsed = parse_gsettings_sources(&out);
                    if !parsed.is_empty() {
                        return parsed;
                    }
                }
                if let Some(out) = self.runner.run("setxkbmap", &["-query"]) {
                    let parsed = parse_setxkbmap_query(&out);
                    if !parsed.is_empty() {
                        return parsed;
                    }
                }
                if let Some(out) = self.runner.run("ibus", &["engine"]) {
                    if let Some(lay) = parse_linux_layout_id(&out) {
                        return vec![lay];
                    }
                }
                Vec::new()
            }
        }
    }

    pub fn refresh(&mut self) -> Layout {
        self.last_check = Some(Instant::now());
        match self.backend {
            DesktopBackend::Hyprland => {
                if let Some(state) = self
                    .runner
                    .run("hyprctl", &["-j", "devices"])
                    .as_deref()
                    .and_then(parse_hyprland_devices)
                {
                    self.slots = state.slots;
                    self.slots_checked = Some(Instant::now());
                    if let Some(lay) = state.active {
                        self.cached = lay;
                    }
                }
            }
            DesktopBackend::Sway => {
                if let Some(state) = self
                    .runner
                    .run("swaymsg", &["-t", "get_inputs"])
                    .as_deref()
                    .and_then(parse_sway_inputs)
                {
                    self.slots = state.slots;
                    self.slots_checked = Some(Instant::now());
                    if let Some(lay) = state.active {
                        self.cached = lay;
                    }
                }
            }
            DesktopBackend::Kde => {
                if self.slots.is_empty()
                    || self
                        .slots_checked
                        .is_none_or(|t| t.elapsed() >= Duration::from_secs(5))
                {
                    self.refresh_kde_slots();
                }
                if let Some(idx) = self
                    .runner
                    .run("gdbus", KDE_GET_LAYOUT_ARGS)
                    .as_deref()
                    .and_then(parse_kde_layout_index)
                {
                    if idx >= self.slots.len() {
                        self.refresh_kde_slots();
                    }
                    if let Some(Some(lay)) = self.slots.get(idx).copied() {
                        self.cached = lay;
                    }
                }
            }
            DesktopBackend::GnomeIbus => {
                if let Some(out) = self.runner.run("ibus", &["engine"]) {
                    if let Some(lay) = parse_linux_layout_id(&out) {
                        self.cached = lay;
                    }
                }
            }
        }
        self.cached
    }

    pub fn switch_to(
        &mut self,
        target: Layout,
        vkbd: &mut VirtualKeyboard,
        timeout_ms: f64,
        settle_ms: f64,
    ) -> bool {
        self.switch_to_with_fallback(target, |n| vkbd.send_super_space_n(n), timeout_ms, settle_ms)
    }

    pub(crate) fn switch_to_with_fallback<F: FnMut(usize)>(
        &mut self,
        target: Layout,
        mut send_super_space: F,
        timeout_ms: f64,
        settle_ms: f64,
    ) -> bool {
        let start = self.refresh();
        if start == target {
            return true;
        }
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_ms / 1000.0);

        if self.backend == DesktopBackend::GnomeIbus {
            send_super_space(1);
            let mut retried_third = false;
            while Instant::now() < deadline {
                thread::sleep(Duration::from_millis(6));
                let cur = self.refresh();
                if cur == target {
                    if settle_ms > 0.0 {
                        thread::sleep(Duration::from_secs_f64(settle_ms / 1000.0));
                    }
                    return true;
                }
                // With 3+ installed layouts (e.g. US + IL + RU), a single Super+Space may land on
                // the other non-target layout; hold Super and tap Space twice to reach the 3rd source.
                if cur != start && !retried_third {
                    retried_third = true;
                    send_super_space(2);
                }
            }
            return self.refresh() == target;
        }

        if self.backend == DesktopBackend::Kde {
            self.refresh_kde_slots();
        }
        let Some(idx) = self.slots.iter().position(|&l| l == Some(target)) else {
            return false;
        };
        let idx_str = idx.to_string();
        let switched = match self.backend {
            DesktopBackend::Hyprland => self
                .runner
                .run("hyprctl", &["switchxkblayout", "all", &idx_str])
                .is_some(),
            DesktopBackend::Sway => self
                .runner
                .run(
                    "swaymsg",
                    &["input", "type:keyboard", "xkb_switch_layout", &idx_str],
                )
                .is_some(),
            DesktopBackend::Kde => self
                .runner
                .run(
                    "gdbus",
                    &[
                        "call",
                        "--session",
                        "--dest",
                        "org.kde.keyboard",
                        "--object-path",
                        "/Layouts",
                        "--method",
                        "org.kde.KeyboardLayouts.setLayout",
                        &idx_str,
                    ],
                )
                .is_some_and(|out| !out.contains("false")),
            DesktopBackend::GnomeIbus => unreachable!(),
        };
        if !switched {
            return false;
        }

        loop {
            if self.refresh() == target {
                if settle_ms > 0.0 {
                    thread::sleep(Duration::from_secs_f64(settle_ms / 1000.0));
                }
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(6));
        }
    }
}

pub fn send_desktop_notification(title: &str, body: &str) {
    let title_s = title.to_string();
    let body_s = body.to_string();
    thread::spawn(move || {
        if let Ok(out) = Command::new("gdbus")
            .args([
                "call",
                "--session",
                "--dest",
                "org.freedesktop.Notifications",
                "--object-path",
                "/org/freedesktop/Notifications",
                "--method",
                "org.freedesktop.Notifications.Notify",
                "retype",
                "0",
                "",
                &title_s,
                &body_s,
                "[]",
                "{'transient': <true>, 'urgency': <byte 2>}",
                "2200",
            ])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(num_str) = s.split("uint32 ").nth(1).and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()) {
                if let Ok(id_num) = num_str.parse::<u32>() {
                    if id_num > 0 {
                        thread::sleep(Duration::from_millis(2200));
                        let _ = Command::new("gdbus")
                            .args([
                                "call",
                                "--session",
                                "--dest",
                                "org.freedesktop.Notifications",
                                "--object-path",
                                "/org/freedesktop/Notifications",
                                "--method",
                                "org.freedesktop.Notifications.CloseNotification",
                                &id_num.to_string(),
                            ])
                            .output();
                    }
                }
            }
        }
    });
    let _ = CString::new(title);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::FromRawFd;

    #[test]
    fn poll_events_drops_disconnected_device_without_spinning() {
        let mut fds = [0 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK) }, 0);
        let reader = unsafe { File::from_raw_fd(fds[0]) };
        let writer = unsafe { File::from_raw_fd(fds[1]) };
        drop(writer); // triggers POLLHUP on reader

        let mut monitor = InputMonitor::new();
        monitor.devices.push(KeyboardDevice {
            path: PathBuf::from("/dev/input/event_test"),
            name: "disconnected-test-kbd".to_string(),
            file: reader,
            grabbed: false,
        });

        let (events, extra_ready) = monitor.poll_events(None, 50);
        assert!(events.is_empty());
        assert!(!extra_ready);
        assert!(
            monitor.devices.is_empty(),
            "disconnected device must be removed so poll() does not busy-loop"
        );
    }

    #[test]
    fn parse_linux_layout_ids_and_sources() {
        assert_eq!(parse_linux_layout_id("xkb:us::eng"), Some(Layout::Us));
        assert_eq!(parse_linux_layout_id("xkb:gb::eng"), Some(Layout::Us));
        assert_eq!(parse_linux_layout_id("xkb:il::heb"), Some(Layout::Il));
        assert_eq!(parse_linux_layout_id("xkb:ru::rus"), Some(Layout::Ru));
        assert_eq!(parse_linux_layout_id("xkb:ru:winkeys:rus"), Some(Layout::Ru));
        assert_eq!(parse_linux_layout_id("xkb:ru:phonetic:rus"), None);
        assert_eq!(parse_linux_layout_id("xkb:ru:typewriter:rus"), None);
        assert_eq!(parse_linux_layout_id("xkb:il:lyx:heb"), None);
        assert_eq!(parse_linux_layout_id("xkb:fr::fra"), None);

        assert_eq!(
            parse_gsettings_sources("[('xkb', 'us'), ('xkb', 'ru+winkeys')]"),
            vec![Layout::Us, Layout::Ru]
        );
        assert_eq!(
            parse_gsettings_sources("[('xkb', 'us'), ('xkb', 'il'), ('xkb', 'ru')]"),
            vec![Layout::Us, Layout::Il, Layout::Ru]
        );
        assert_eq!(
            parse_gsettings_sources("[('xkb', 'us'), ('xkb', 'ru+phonetic')]"),
            vec![Layout::Us]
        );
        assert_eq!(parse_gsettings_sources("@a(ss) []"), Vec::<Layout>::new());

        let xkb = "rules:      evdev\nmodel:      pc105\nlayout:     us,ru,de\nvariant:    ,winkeys,\n";
        assert_eq!(parse_setxkbmap_query(xkb), vec![Layout::Us, Layout::Ru]);
        let xkb_phon = "layout:     us,ru\nvariant:    ,phonetic\n";
        assert_eq!(parse_setxkbmap_query(xkb_phon), vec![Layout::Us]);
    }

    #[test]
    fn parse_human_readable_layout_names_accepts_standard_and_rejects_variants() {
        // Accepted US / UK English
        assert_eq!(parse_linux_layout_id("English (US)"), Some(Layout::Us));
        assert_eq!(parse_linux_layout_id("English (UK)"), Some(Layout::Us));
        assert_eq!(
            parse_linux_layout_id("English (US, intl., with dead keys)"),
            Some(Layout::Us)
        );
        assert_eq!(
            parse_linux_layout_id("English (US, euro on 5)"),
            Some(Layout::Us)
        );
        // Accepted Hebrew
        assert_eq!(parse_linux_layout_id("Hebrew"), Some(Layout::Il));
        assert_eq!(parse_linux_layout_id("Hebrew (SI-1452-2)"), Some(Layout::Il));
        assert_eq!(parse_linux_layout_id("Hebrew (standard)"), Some(Layout::Il));
        // Accepted Russian
        assert_eq!(parse_linux_layout_id("Russian"), Some(Layout::Ru));
        assert_eq!(parse_linux_layout_id("Russian (winkeys)"), Some(Layout::Ru));
        assert_eq!(parse_linux_layout_id("Russian (Windows)"), Some(Layout::Ru));

        // Strictly rejected non-standard / alternate keymaps
        for rejected in [
            "English (Dvorak)",
            "English (programmer Dvorak)",
            "English (UK, Dvorak)",
            "us+dvp",
            "English (Colemak)",
            "English (Colemak-DH)",
            "English (Workman)",
            "English (Norman)",
            "Hebrew (Biblical, Tiro)",
            "Hebrew (Tiro)",
            "il+tiro",
            "Hebrew (lyx)",
            "Hebrew (phonetic)",
            "Hebrew (QWERTY)",
            "xkb:il:qwerty:heb",
            "Russian (phonetic)",
            "Russian (phonetic, Windows)",
            "Russian (US, phonetic)",
            "Russian (typewriter)",
            "Russian (legacy)",
            "xkb:ru:legacy:rus",
            "ru+legacy",
            "Russian (DOS)",
            "ru+dos",
            "Russian (engineering, RU)",
            "German",
            "French",
            "Arabic",
            "Ukrainian",
        ] {
            assert_eq!(
                parse_linux_layout_id(rejected),
                None,
                "expected `{rejected}` to be rejected"
            );
        }
    }

    type MockHandler = Box<dyn Fn(&str, &[&str]) -> Option<String>>;

    struct MockRunner {
        handler: MockHandler,
        calls: std::cell::RefCell<Vec<(String, Vec<String>)>>,
    }

    impl MockRunner {
        fn new<F>(f: F) -> Self
        where
            F: Fn(&str, &[&str]) -> Option<String> + 'static,
        {
            Self {
                handler: Box::new(f),
                calls: std::cell::RefCell::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<(String, Vec<String>)> {
            self.calls.borrow().clone()
        }
    }

    impl CmdRunner for MockRunner {
        fn run(&self, program: &str, args: &[&str]) -> Option<String> {
            self.calls.borrow_mut().push((
                program.to_string(),
                args.iter().map(|s| (*s).to_string()).collect(),
            ));
            (self.handler)(program, args)
        }
    }

    #[test]
    fn detect_desktop_backend_respects_priority_and_only_probes_kde_when_ambiguous() {
        let env_from = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|&&(ek, _)| ek == k)
                    .map(|&(_, v)| v.to_string())
            }
        };

        // 1. Hyprland beats Sway and KDE
        let runner = MockRunner::new(|_, _| panic!("should not invoke commands"));
        assert_eq!(
            detect_desktop_backend_with(
                env_from(&[
                    ("HYPRLAND_INSTANCE_SIGNATURE", "abc123"),
                    ("SWAYSOCK", "/run/user/1000/sway.sock"),
                    ("XDG_CURRENT_DESKTOP", "KDE"),
                ]),
                &runner
            ),
            DesktopBackend::Hyprland
        );

        // 2. Sway beats KDE (and ignores blank HYPRLAND_INSTANCE_SIGNATURE)
        assert_eq!(
            detect_desktop_backend_with(
                env_from(&[
                    ("HYPRLAND_INSTANCE_SIGNATURE", "   "),
                    ("SWAYSOCK", "/run/user/1000/sway.sock"),
                    ("XDG_CURRENT_DESKTOP", "KDE"),
                ]),
                &runner
            ),
            DesktopBackend::Sway
        );

        // 3. KDE via XDG_CURRENT_DESKTOP or DESKTOP_SESSION
        assert_eq!(
            detect_desktop_backend_with(
                env_from(&[("XDG_CURRENT_DESKTOP", "KDE")]),
                &runner
            ),
            DesktopBackend::Kde
        );
        assert_eq!(
            detect_desktop_backend_with(
                env_from(&[("DESKTOP_SESSION", "plasmawayland")]),
                &runner
            ),
            DesktopBackend::Kde
        );

        // 4. Explicit GNOME never probes KDE D-Bus
        assert_eq!(
            detect_desktop_backend_with(
                env_from(&[("XDG_CURRENT_DESKTOP", "ubuntu:GNOME")]),
                &runner
            ),
            DesktopBackend::GnomeIbus
        );
        assert!(runner.calls().is_empty());

        // 5. Ambiguous/empty desktop env probes KDE D-Bus and selects Kde when responsive
        let kde_probe_ok = MockRunner::new(|prog, args| {
            if prog == "gdbus" && args.contains(&"org.kde.KeyboardLayouts.getLayout") {
                Some("(uint32 0,)\n".to_string())
            } else {
                None
            }
        });
        assert_eq!(
            detect_desktop_backend_with(env_from(&[]), &kde_probe_ok),
            DesktopBackend::Kde
        );
        assert_eq!(kde_probe_ok.calls().len(), 1);

        // 6. Ambiguous/empty desktop env falls back to GnomeIbus when KDE D-Bus is absent
        let kde_probe_fail = MockRunner::new(|_, _| None);
        assert_eq!(
            detect_desktop_backend_with(env_from(&[]), &kde_probe_fail),
            DesktopBackend::GnomeIbus
        );
        assert_eq!(kde_probe_fail.calls().len(), 1);
    }

    #[test]
    fn parse_hyprland_devices_skips_retype_prefers_main_and_preserves_indices() {
        let json = r#"{
            "keyboards": [
                {
                    "name": "retype-virtual-keyboard",
                    "layout": "us",
                    "variant": "",
                    "active_keymap": "English (US)",
                    "active_layout_index": 0,
                    "main": true
                },
                {
                    "name": "power-button",
                    "layout": "",
                    "variant": "",
                    "active_keymap": "",
                    "main": false
                },
                {
                    "name": "usb-secondary-kbd",
                    "layout": "us",
                    "variant": "",
                    "active_keymap": "English (US)",
                    "active_layout_index": 0,
                    "main": false
                },
                {
                    "name": "at-translated-set-2-keyboard",
                    "layout": "us,de,ru,il",
                    "variant": ",,winkeys",
                    "active_keymap": "Russian (winkeys)",
                    "active_layout_index": 2,
                    "main": true
                }
            ]
        }"#;
        let state = parse_hyprland_devices(json).expect("hyprland state");
        assert_eq!(
            state.slots,
            vec![
                Some(Layout::Us),
                None,
                Some(Layout::Ru),
                Some(Layout::Il),
            ]
        );
        assert_eq!(
            state.indexed_layouts(),
            vec![(Layout::Us, 0), (Layout::Ru, 2), (Layout::Il, 3)]
        );
        assert_eq!(
            state.installed_layouts(),
            vec![Layout::Us, Layout::Ru, Layout::Il]
        );
        assert_eq!(state.active, Some(Layout::Ru));

        // Fallback to active_keymap when active_layout_index is missing (older Hyprland)
        let older_json = r#"{
            "keyboards": [
                {
                    "name": "at-translated-set-2-keyboard",
                    "layout": "us,il",
                    "variant": "",
                    "active_keymap": "Hebrew (SI-1452-2)"
                }
            ]
        }"#;
        let older = parse_hyprland_devices(older_json).expect("older hyprland");
        assert_eq!(older.active, Some(Layout::Il));

        // Active index pointing to unsupported layout returns active = None
        let unsup_json = r#"{
            "keyboards": [
                {
                    "name": "at-translated-set-2-keyboard",
                    "layout": "us,ru",
                    "variant": ",phonetic",
                    "active_keymap": "Russian (phonetic)",
                    "active_layout_index": 1,
                    "main": true
                }
            ]
        }"#;
        let unsup = parse_hyprland_devices(unsup_json).expect("unsupported active");
        assert_eq!(unsup.installed_layouts(), vec![Layout::Us]);
        assert_eq!(unsup.active, None);
    }

    #[test]
    fn hyprland_tracker_switches_all_keyboards_using_original_index() {
        let active_idx = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let active_idx_clone = active_idx.clone();
        let runner = MockRunner::new(move |prog, args| match (prog, args) {
            ("hyprctl", ["-j", "devices"]) => {
                let idx = active_idx_clone.get();
                let keymap = match idx {
                    0 => "English (US)",
                    1 => "German",
                    2 => "Hebrew",
                    3 => "Russian (winkeys)",
                    _ => "",
                };
                Some(format!(
                    r#"{{"keyboards":[
                        {{"name":"retype-virtual-keyboard","layout":"us","variant":"","active_keymap":"English (US)","active_layout_index":0,"main":false}},
                        {{"name":"main-kbd","layout":"us,de,il,ru","variant":",,,winkeys","active_keymap":"{keymap}","active_layout_index":{idx},"main":true}}
                    ]}}"#
                ))
            }
            ("hyprctl", ["switchxkblayout", "all", idx_str]) => {
                active_idx_clone.set(idx_str.parse().unwrap());
                Some("ok\n".to_string())
            }
            _ => None,
        });

        let mut tracker = LinuxLayoutTracker::with_runner(DesktopBackend::Hyprland, runner);
        assert_eq!(tracker.backend(), DesktopBackend::Hyprland);
        assert_eq!(
            tracker.installed_sources(),
            vec![Layout::Us, Layout::Il, Layout::Ru]
        );
        assert_eq!(tracker.current(), Layout::Us);

        // Switching to Russian must pass original index 3 (skipping German at 1) to `all`
        let ok = tracker.switch_to_with_fallback(Layout::Ru, |_| panic!("no Super+Space"), 200.0, 0.0);
        assert!(ok);
        assert_eq!(tracker.current(), Layout::Ru);
        assert_eq!(active_idx.get(), 3);
        assert!(tracker.runner.calls().iter().any(|(p, a)| {
            p == "hyprctl" && a == &vec!["switchxkblayout", "all", "3"]
        }));

        // Switching to Hebrew must pass original index 2
        let ok_il = tracker.switch_to_with_fallback(Layout::Il, |_| panic!("no Super+Space"), 200.0, 0.0);
        assert!(ok_il);
        assert_eq!(tracker.current(), Layout::Il);
        assert_eq!(active_idx.get(), 2);
    }

    #[test]
    fn parse_sway_inputs_skips_retype_and_preserves_indices() {
        let json = r#"[
            {
                "identifier": "2:7:SynPS/2_Synaptics_TouchPad",
                "name": "SynPS/2 Synaptics TouchPad",
                "type": "touchpad"
            },
            {
                "identifier": "4012:260:retype-virtual-keyboard",
                "name": "retype-virtual-keyboard",
                "type": "keyboard",
                "xkb_layout_names": ["English (US)"],
                "xkb_active_layout_index": 0,
                "xkb_active_layout_name": "English (US)"
            },
            {
                "identifier": "1:1:empty_kbd",
                "name": "Empty Kbd",
                "type": "keyboard",
                "xkb_layout_names": []
            },
            {
                "identifier": "1:1:AT_Translated_Set_2_keyboard",
                "name": "AT Translated Set 2 keyboard",
                "type": "keyboard",
                "xkb_layout_names": [
                    "English (US)",
                    "Russian (phonetic)",
                    "Hebrew (SI-1452-2)",
                    "Russian (winkeys)"
                ],
                "xkb_active_layout_index": 2,
                "xkb_active_layout_name": "Hebrew (SI-1452-2)"
            }
        ]"#;
        let state = parse_sway_inputs(json).expect("sway state");
        assert_eq!(
            state.slots,
            vec![
                Some(Layout::Us),
                None,
                Some(Layout::Il),
                Some(Layout::Ru),
            ]
        );
        assert_eq!(
            state.indexed_layouts(),
            vec![(Layout::Us, 0), (Layout::Il, 2), (Layout::Ru, 3)]
        );
        assert_eq!(state.active, Some(Layout::Il));

        // Fallback to xkb_active_layout_name when index is absent
        let no_idx = r#"[{
            "identifier": "1:1:kbd",
            "name": "Kbd",
            "type": "keyboard",
            "xkb_layout_names": ["English (US)", "Russian"],
            "xkb_active_layout_name": "Russian"
        }]"#;
        assert_eq!(parse_sway_inputs(no_idx).unwrap().active, Some(Layout::Ru));
    }

    #[test]
    fn sway_tracker_switches_type_keyboard_using_original_index() {
        let active_idx = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let active_idx_clone = active_idx.clone();
        let runner = MockRunner::new(move |prog, args| match (prog, args) {
            ("swaymsg", ["-t", "get_inputs"]) => {
                let idx = active_idx_clone.get();
                let name = match idx {
                    0 => "English (US)",
                    1 => "German",
                    2 => "Hebrew",
                    _ => "",
                };
                Some(format!(
                    r#"[
                        {{"identifier":"4012:260:retype-virtual-keyboard","name":"retype-virtual-keyboard","type":"keyboard","xkb_layout_names":["English (US)"],"xkb_active_layout_index":0,"xkb_active_layout_name":"English (US)"}},
                        {{"identifier":"1:1:kbd","name":"Physical Keyboard","type":"keyboard","xkb_layout_names":["English (US)","German","Hebrew"],"xkb_active_layout_index":{idx},"xkb_active_layout_name":"{name}"}}
                    ]"#
                ))
            }
            ("swaymsg", ["input", "type:keyboard", "xkb_switch_layout", idx_str]) => {
                active_idx_clone.set(idx_str.parse().unwrap());
                Some(r#"[{"success": true}]"#.to_string())
            }
            _ => None,
        });

        let mut tracker = LinuxLayoutTracker::with_runner(DesktopBackend::Sway, runner);
        assert_eq!(tracker.backend(), DesktopBackend::Sway);
        assert_eq!(tracker.installed_sources(), vec![Layout::Us, Layout::Il]);
        assert_eq!(tracker.current(), Layout::Us);

        let ok = tracker.switch_to_with_fallback(Layout::Il, |_| panic!("no Super+Space"), 200.0, 0.0);
        assert!(ok);
        assert_eq!(tracker.current(), Layout::Il);
        assert_eq!(active_idx.get(), 2);
        assert!(tracker.runner.calls().iter().any(|(p, a)| {
            p == "swaymsg" && a == &vec!["input", "type:keyboard", "xkb_switch_layout", "2"]
        }));

        // Target not installed returns false without invoking switch
        assert!(!tracker.switch_to_with_fallback(Layout::Ru, |_| panic!("no Super+Space"), 200.0, 0.0));
    }

    #[test]
    fn parse_kde_gvariant_layouts_and_indices() {
        let standard = "([('us', '', 'English (US)'), ('il', '', 'Hebrew'), ('ru', 'winkeys', 'Russian')],)\n";
        assert_eq!(
            parse_kde_layouts_list(standard),
            vec![Some(Layout::Us), Some(Layout::Il), Some(Layout::Ru)]
        );

        // Escaped quotes, commas, parentheses, double-quoted strings, and rejected variants
        let tricky = r#"([('us', 'dvorak', 'English (Dvorak)'), ('us', 'intl', 'English (US, intl., with dead keys)'), ('fr', '', "French (Côte d'Ivoire)"), ('xx', '', 'Weird \'label\' (a, b)'), ('ru', 'phonetic', 'Russian (phonetic)'), ('ru', 'winkeys', 'Russian (Windows)'), ('il', 'si2', 'Hebrew (SI-1452-2)')],)"#;
        assert_eq!(
            parse_kde_layouts_list(tricky),
            vec![
                None,
                Some(Layout::Us),
                None,
                None,
                None,
                Some(Layout::Ru),
                Some(Layout::Il),
            ]
        );

        assert_eq!(parse_kde_layouts_list("(@a(sss) [],)"), Vec::<Option<Layout>>::new());
        assert_eq!(parse_kde_layouts_list("([],)"), Vec::<Option<Layout>>::new());
        assert_eq!(parse_kde_layouts_list(""), Vec::<Option<Layout>>::new());

        assert_eq!(parse_kde_layout_index("(uint32 0,)\n"), Some(0));
        assert_eq!(parse_kde_layout_index("(uint32 2,)"), Some(2));
        assert_eq!(parse_kde_layout_index("(1,)"), Some(1));
        assert_eq!(parse_kde_layout_index("(uint32 -1,)"), None);
        assert_eq!(parse_kde_layout_index("Error: org.freedesktop.DBus.Error"), None);
        assert_eq!(parse_kde_layout_index("()"), None);
    }

    #[test]
    fn kde_tracker_switches_via_dbus_preserving_indices() {
        let active_idx = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let active_idx_clone = active_idx.clone();
        let runner = MockRunner::new(move |prog, args| {
            if prog != "gdbus" {
                return None;
            }
            if args.contains(&"org.kde.KeyboardLayouts.getLayoutsList") {
                return Some(
                    "([('us', '', 'English (US)'), ('fr', '', \"French (Côte d'Ivoire)\"), ('il', '', 'Hebrew'), ('ru', 'winkeys', 'Russian')],)\n"
                        .to_string(),
                );
            }
            if args.contains(&"org.kde.KeyboardLayouts.getLayout") {
                return Some(format!("(uint32 {},)\n", active_idx_clone.get()));
            }
            if args.contains(&"org.kde.KeyboardLayouts.setLayout") {
                let idx: usize = args.last()?.parse().ok()?;
                active_idx_clone.set(idx);
                return Some("(true,)\n".to_string());
            }
            None
        });

        let mut tracker = LinuxLayoutTracker::with_runner(DesktopBackend::Kde, runner);
        assert_eq!(tracker.backend(), DesktopBackend::Kde);
        assert_eq!(
            tracker.installed_sources(),
            vec![Layout::Us, Layout::Il, Layout::Ru]
        );
        assert_eq!(tracker.current(), Layout::Us);

        // Switch to Hebrew -> index 2 (skipping French at index 1)
        assert!(tracker.switch_to_with_fallback(Layout::Il, |_| panic!("no Super+Space"), 200.0, 0.0));
        assert_eq!(tracker.current(), Layout::Il);
        assert_eq!(active_idx.get(), 2);

        // Switch to Russian -> index 3
        assert!(tracker.switch_to_with_fallback(Layout::Ru, |_| panic!("no Super+Space"), 200.0, 0.0));
        assert_eq!(tracker.current(), Layout::Ru);
        assert_eq!(active_idx.get(), 3);

        // Already on Russian -> succeeds without invoking setLayout again
        let calls_before = tracker.runner.calls().len();
        assert!(tracker.switch_to_with_fallback(Layout::Ru, |_| panic!("no Super+Space"), 200.0, 0.0));
        assert!(!tracker.runner.calls()[calls_before..]
            .iter()
            .any(|(_, a)| a.iter().any(|s| s.contains("setLayout"))));

        // KDE rejecting setLayout with `(false,)` returns false immediately
        let reject_runner = MockRunner::new(|prog, args| {
            if prog != "gdbus" {
                return None;
            }
            if args.contains(&"org.kde.KeyboardLayouts.getLayoutsList") {
                return Some("([('us', '', 'English (US)'), ('il', '', 'Hebrew')],)\n".to_string());
            }
            if args.contains(&"org.kde.KeyboardLayouts.getLayout") {
                return Some("(uint32 0,)\n".to_string());
            }
            if args.contains(&"org.kde.KeyboardLayouts.setLayout") {
                return Some("(false,)\n".to_string());
            }
            None
        });
        let mut reject_tracker = LinuxLayoutTracker::with_runner(DesktopBackend::Kde, reject_runner);
        assert!(!reject_tracker.switch_to_with_fallback(
            Layout::Il,
            |_| panic!("no Super+Space"),
            200.0,
            0.0
        ));
    }

    #[test]
    fn gnome_ibus_tracker_preserves_gsettings_setxkbmap_and_super_space_switching() {
        // 3-layout GNOME/IBus switch: first Super+Space lands on IL, second (n=2) reaches RU
        let current_engine = std::rc::Rc::new(std::cell::RefCell::new("xkb:us::eng".to_string()));
        let eng_for_runner = current_engine.clone();
        let runner = MockRunner::new(move |prog, args| match (prog, args) {
            ("gsettings", ["get", "org.gnome.desktop.input-sources", "sources"]) => {
                Some("[('xkb', 'us'), ('xkb', 'il'), ('xkb', 'ru+winkeys')]\n".to_string())
            }
            ("ibus", ["engine"]) => Some(format!("{}\n", eng_for_runner.borrow())),
            _ => None,
        });

        let mut tracker = LinuxLayoutTracker::with_runner(DesktopBackend::GnomeIbus, runner);
        assert_eq!(tracker.backend(), DesktopBackend::GnomeIbus);
        assert_eq!(
            tracker.installed_sources(),
            vec![Layout::Us, Layout::Il, Layout::Ru]
        );
        assert_eq!(tracker.current(), Layout::Us);

        let mut super_space_calls = Vec::new();
        let ok = tracker.switch_to_with_fallback(
            Layout::Ru,
            |n| {
                super_space_calls.push(n);
                if n == 1 {
                    *current_engine.borrow_mut() = "xkb:il::heb".to_string();
                } else if n == 2 {
                    *current_engine.borrow_mut() = "xkb:ru:winkeys:rus".to_string();
                }
            },
            200.0,
            0.0,
        );
        assert!(ok);
        assert_eq!(super_space_calls, vec![1, 2]);
        assert_eq!(tracker.current(), Layout::Ru);

        // Fallback chain when gsettings is absent -> setxkbmap -query
        let x11_runner = MockRunner::new(|prog, args| match (prog, args) {
            ("setxkbmap", ["-query"]) => {
                Some("layout:     us,ru\nvariant:    ,winkeys\n".to_string())
            }
            ("ibus", ["engine"]) => Some("xkb:us::eng\n".to_string()),
            _ => None,
        });
        let x11_tracker = LinuxLayoutTracker::with_runner(DesktopBackend::GnomeIbus, x11_runner);
        assert_eq!(x11_tracker.installed_sources(), vec![Layout::Us, Layout::Ru]);
    }
}
