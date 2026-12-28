//! Native Linux evdev + uinput pass-through I/O and GNOME layout tracker (zero C bindings).

use rustc_hash::FxHashSet;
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

/// Parse an IBus engine string (e.g. `xkb:ru::rus`, `xkb:il::heb`, `xkb:us::eng`) or XKB layout
/// identifier (e.g. `us`, `il`, `il+si1452`, `ru`, `ru+winkeys`) into a [`Layout`].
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
        || low.contains("azerty")
        || low.contains("qwertz")
        || low.contains("typewriter")
        || low.contains("yazherty")
        || low.contains("biblical")
        || low.contains("lyx")
    {
        return None;
    }

    // IBus engine form: `xkb:<layout>:<variant>:<lang>`
    if let Some(rest) = low.strip_prefix("xkb:") {
        let layout_part = rest.split(':').next().unwrap_or("");
        let variant_part = rest.split(':').nth(1).unwrap_or("");
        return match layout_part {
            "ru" => Some(Layout::Ru),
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

    // GNOME gsettings / XKB layout[+variant] or layout(variant) form
    let base = low
        .split(['+', '(', ':'])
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
        let code = code.trim();
        if code.is_empty() {
            continue;
        }
        let variant = variants.get(idx).copied().unwrap_or("").trim();
        let combined = if variant.is_empty() {
            code.to_string()
        } else {
            format!("{code}+{variant}")
        };
        if let Some(lay) = parse_linux_layout_id(&combined) {
            if !out.contains(&lay) {
                out.push(lay);
            }
        }
    }
    out
}

/// Lightweight cached GNOME/IBus layout tracker.
pub struct GnomeLayoutTracker {
    cached: Layout,
    last_check: Instant,
}

impl GnomeLayoutTracker {
    pub fn new() -> Self {
        let mut t = Self {
            cached: Layout::Us,
            last_check: Instant::now() - Duration::from_secs(10),
        };
        t.refresh();
        t
    }

    pub fn current(&mut self) -> Layout {
        if self.last_check.elapsed() >= Duration::from_millis(400) {
            self.refresh();
        }
        self.cached
    }

    pub fn invalidate(&mut self) {
        self.last_check = Instant::now() - Duration::from_secs(10);
    }

    /// Detect supported keyboard layouts installed on the user's Linux desktop.
    /// Tries GNOME `gsettings` first (accurate on Wayland), then `setxkbmap -query` (X11),
    /// then active `ibus engine`.
    pub fn installed_sources(&self) -> Vec<Layout> {
        if let Ok(out) = Command::new("gsettings")
            .args(["get", "org.gnome.desktop.input-sources", "sources"])
            .output()
        {
            if out.status.success() {
                let parsed = parse_gsettings_sources(&String::from_utf8_lossy(&out.stdout));
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        if let Ok(out) = Command::new("setxkbmap").arg("-query").output() {
            if out.status.success() {
                let parsed = parse_setxkbmap_query(&String::from_utf8_lossy(&out.stdout));
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        if let Ok(out) = Command::new("ibus").arg("engine").output() {
            if out.status.success() {
                if let Some(lay) = parse_linux_layout_id(&String::from_utf8_lossy(&out.stdout)) {
                    return vec![lay];
                }
            }
        }
        Vec::new()
    }

    pub fn refresh(&mut self) -> Layout {
        self.last_check = Instant::now();
        if let Ok(out) = Command::new("ibus").arg("engine").output() {
            if out.status.success() {
                if let Some(lay) = parse_linux_layout_id(&String::from_utf8_lossy(&out.stdout)) {
                    self.cached = lay;
                    return self.cached;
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
        let start = self.refresh();
        if start == target {
            return true;
        }
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_ms / 1000.0);
        vkbd.send_super_space_n(1);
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
                vkbd.send_super_space_n(2);
            }
        }
        self.refresh() == target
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
}
