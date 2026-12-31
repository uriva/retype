//! Cross-platform native taskbar / system tray icon for retype (zero extra crates).
//!
//! - Linux (`#[cfg(target_os = "linux")]`): `notify-send` / DBus notifications + clean tray abstraction
//!   with procedural SDF swap-arrows icon rendering (`ARGB32` / `RGBA`).
//! - macOS (`#[cfg(target_os = "macos")]`): Native AppKit `NSStatusBar` + `NSMenu` via raw
//!   Objective-C runtime FFI (`objc_msgSend`), pumped on the main thread.
//! - Windows (`#[cfg(target_os = "windows")]`): Native Win32 `Shell_NotifyIconW` +
//!   `CreatePopupMenu` via raw `shell32`/`user32`/`gdi32` FFI on a background thread.
//!
//! Includes `Update available (vX.Y.Z) ↗` and `Check for Updates…` menu items on all platforms.

use std::sync::Arc;

/// Keyboard-only toggle hotkeys (shown in taskbar/tray menu and selectable via config/CLI).
pub const TOGGLE_HOTKEY_OPTIONS: &[(&str, &str)] = &[
    ("double_rshift", "Double-tap Right Shift"),
    ("double_lshift", "Double-tap Left Shift"),
    ("double_rctrl", "Double-tap Right Ctrl"),
    ("double_lctrl", "Double-tap Left Ctrl"),
    ("double_ralt", "Double-tap Right Alt"),
    ("scrolllock", "Scroll Lock"),
    ("pause", "Pause / Break"),
    ("none", "Disabled (Tray only)"),
];

/// Human-readable label for a toggle hotkey identifier.
pub fn toggle_hotkey_label(hotkey_id: &str) -> &str {
    for &(id, label) in TOGGLE_HOTKEY_OPTIONS {
        if id == hotkey_id {
            return label;
        }
    }
    hotkey_id
}

// Menu item IDs shared across platforms
pub const ID_ROOT: i32 = 0;
pub const ID_STATUS: i32 = 1;
pub const ID_TOGGLE_ENABLED: i32 = 2;
pub const ID_SEP1: i32 = 3;
pub const ID_TYPOS: i32 = 4;
pub const ID_HOTKEY_MENU: i32 = 5;
pub const ID_SEP2: i32 = 6;
pub const ID_QUIT: i32 = 7;
pub const ID_AUTOSTART: i32 = 8;
pub const ID_OPEN_ACCESSIBILITY: i32 = 9;
pub const ID_REPORT_SETTINGS: i32 = 10;
pub const ID_UPDATE_AVAILABLE: i32 = 11;
pub const ID_CHECK_UPDATES: i32 = 12;
pub const ID_STAR_GITHUB: i32 = 13;
pub const ID_LAYOUT_SWITCHING: i32 = 14;
pub const ID_AUTOSTART_HINT: i32 = 15;
pub const ID_ACCESSIBILITY_HINT: i32 = 16;
pub const ID_UNDO_HINT: i32 = 17;
pub const ID_HOTKEY_BASE: i32 = 100; // 100 + index in TOGGLE_HOTKEY_OPTIONS

/// Compact platform-appropriate hotkey label (`Right Option ×2` on macOS,
/// `Right Alt ×2` on Windows/Linux).
pub fn compact_hotkey_label(hotkey_id: &str, is_macos: bool) -> String {
    match hotkey_id {
        "double_rshift" => "Right Shift ×2".to_string(),
        "double_lshift" => "Left Shift ×2".to_string(),
        "double_rctrl" => "Right Ctrl ×2".to_string(),
        "double_lctrl" => "Left Ctrl ×2".to_string(),
        "double_ralt" => {
            if is_macos {
                "Right Option ×2".to_string()
            } else {
                "Right Alt ×2".to_string()
            }
        }
        "scrolllock" => "Scroll Lock".to_string(),
        "pause" => "Pause / Break".to_string(),
        "none" => "Disabled".to_string(),
        other => other.to_string(),
    }
}

/// Read-only tray menu label for the Quick Undo shortcut.
pub fn quick_undo_menu_label(undo_hotkey: &str) -> String {
    format!(
        "Quick Undo: {}",
        compact_hotkey_label(undo_hotkey, cfg!(target_os = "macos"))
    )
}

/// Tracks whether the currently visible tray balloon is the 25-fix milestone star toast.
/// Used on Windows (`NIN_BALLOONUSERCLICK`) so clicking the milestone balloon opens GitHub,
/// while clicking report/error/update toasts does nothing.
#[cfg(any(target_os = "windows", test))]
#[derive(Debug, Default)]
struct BalloonClickState {
    active_is_star_milestone: bool,
}

#[cfg(any(target_os = "windows", test))]
impl BalloonClickState {
    fn on_show(&mut self, message: &str) {
        self.active_is_star_milestone = message == crate::config::STAR_HINT_MESSAGE;
    }

    fn on_dismiss(&mut self) {
        self.active_is_star_milestone = false;
    }

    fn take_star_click(&mut self) -> bool {
        std::mem::take(&mut self.active_is_star_milestone)
    }
}

const LAYOUT_SWITCHING_LABEL: &str = "Auto-Switch Wrong Keyboard Layout";
const STAR_GITHUB_LABEL: &str = "Star on GitHub";
const AUTOSTART_DMG_HINT_LABEL: &str = "Move Retype.app to Applications for Start at Login";
const ACCESSIBILITY_UPGRADE_HINT_LABEL: &str =
    "After an update, toggle Retype off & on in Accessibility";

fn format_macos_notification_script(title: &str, body: &str) -> String {
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "display notification \"{}\" with title \"{}\"",
        esc(body),
        esc(title)
    )
}

/// Show a macOS notification synchronously via `osascript` (no-op on non-macOS or in CI).
///
/// Uses `.status()` with null stdio so LaunchServices does not reap the notification
/// process before delivery when a duplicate app launch exits immediately.
pub fn send_macos_notification(title: &str, body: &str) -> bool {
    if !cfg!(target_os = "macos") || std::env::var_os("CI").is_some() {
        return false;
    }
    let script = format_macos_notification_script(title, body);
    std::process::Command::new("osascript")
        .args(["-e", &script])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Snapshot of daemon state rendered by the native tray menu and status indicator.
#[derive(Debug, Clone, PartialEq)]
pub struct TrayState {
    pub enabled: bool,
    pub layout_switching: bool,
    pub minor_typo_correction: bool,
    pub toggle_hotkey: String,
    pub layout: String,
    pub correction_count: u64,
    pub autostart_supported: bool,
    pub running_from_dmg: bool,
    pub autostart_enabled: bool,
    pub needs_accessibility: bool,
    pub report_hotkey: String,
    pub undo_hotkey: String,
    pub auto_report_on_edit: bool,
    pub update_available: bool,
    pub latest_version: String,
}

impl Default for TrayState {
    fn default() -> Self {
        Self {
            enabled: true,
            layout_switching: true,
            minor_typo_correction: true,
            toggle_hotkey: "double_rshift".to_string(),
            layout: "?".to_string(),
            correction_count: 0,
            autostart_supported: false,
            running_from_dmg: false,
            autostart_enabled: false,
            needs_accessibility: false,
            report_hotkey: "double_rctrl".to_string(),
            undo_hotkey: "double_ralt".to_string(),
            auto_report_on_edit: false,
            update_available: false,
            latest_version: String::new(),
        }
    }
}

/// Format the macOS menu bar status item title using monochrome non-emoji text glyphs.
pub fn mac_status_bar_title(st: &TrayState) -> &'static str {
    if st.needs_accessibility {
        "⇄ !"
    } else if st.enabled {
        "⇄"
    } else {
        "‖ ⇄"
    }
}

/// Format the `Update available (vX.Y.Z) ↗` menu item label.
pub fn update_available_label(state: &TrayState) -> String {
    let latest = state.latest_version.trim();
    if latest.is_empty() {
        "Update available ↗".to_string()
    } else {
        format!("Update available (v{latest}) ↗")
    }
}

/// Callbacks passed from the daemon to the platform tray icon.
pub struct TrayController {
    pub get_state: Arc<dyn Fn() -> TrayState + Send + Sync>,
    pub set_enabled: Arc<dyn Fn(bool) + Send + Sync>,
    pub set_layout_switching: Arc<dyn Fn(bool) + Send + Sync>,
    pub set_minor_typo_correction: Arc<dyn Fn(bool) + Send + Sync>,
    pub set_toggle_hotkey: Arc<dyn Fn(&str) + Send + Sync>,
    pub request_quit: Arc<dyn Fn() + Send + Sync>,
    pub set_autostart: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    pub open_accessibility_settings: Option<Arc<dyn Fn() + Send + Sync>>,
    pub set_report_hotkey: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    pub set_auto_report_on_edit: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    pub open_update_url: Option<Arc<dyn Fn() + Send + Sync>>,
    pub check_for_updates: Option<Arc<dyn Fn() + Send + Sync>>,
    pub open_github_url: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl TrayController {
    pub fn has_report_settings(&self) -> bool {
        self.set_report_hotkey.is_some() || self.set_auto_report_on_edit.is_some()
    }

    /// Dispatch a clicked menu item ID. Returns `true` if the tray UI should refresh.
    pub fn handle_menu_action(&self, item_id: i32) -> bool {
        let st = (self.get_state)();
        match item_id {
            ID_OPEN_ACCESSIBILITY => {
                if let Some(ref f) = self.open_accessibility_settings {
                    f();
                }
                false
            }
            ID_TOGGLE_ENABLED => {
                (self.set_enabled)(!st.enabled);
                true
            }
            ID_LAYOUT_SWITCHING => {
                (self.set_layout_switching)(!st.layout_switching);
                true
            }
            ID_TYPOS => {
                (self.set_minor_typo_correction)(!st.minor_typo_correction);
                true
            }
            ID_AUTOSTART => {
                if let Some(ref f) = self.set_autostart {
                    f(!st.autostart_enabled);
                    return true;
                }
                false
            }
            ID_REPORT_SETTINGS => {
                if let Some(ref f) = self.set_auto_report_on_edit {
                    f(!st.auto_report_on_edit);
                    return true;
                }
                false
            }
            ID_UPDATE_AVAILABLE => {
                if let Some(ref f) = self.open_update_url {
                    f();
                }
                false
            }
            ID_CHECK_UPDATES => {
                if let Some(ref f) = self.check_for_updates {
                    f();
                }
                false
            }
            ID_STAR_GITHUB => {
                if let Some(ref f) = self.open_github_url {
                    f();
                }
                false
            }
            ID_QUIT => {
                (self.request_quit)();
                false
            }
            id if id >= ID_HOTKEY_BASE
                && (id - ID_HOTKEY_BASE) < TOGGLE_HOTKEY_OPTIONS.len() as i32 =>
            {
                let (hk_id, _) = TOGGLE_HOTKEY_OPTIONS[(id - ID_HOTKEY_BASE) as usize];
                (self.set_toggle_hotkey)(hk_id);
                true
            }
            _ => false,
        }
    }
}

// ============================================================================
// Procedural SDF swap-arrows ('⇄') icon renderer (RGBA, ARGB32, BGRA)
// ============================================================================

fn dist_seg(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let l2 = dx * dx + dy * dy;
    if l2 == 0.0 {
        return (px - x1).hypot(py - y1);
    }
    let t = (((px - x1) * dx + (py - y1) * dy) / l2).clamp(0.0, 1.0);
    (px - (x1 + t * dx)).hypot(py - (y1 + t * dy))
}

fn sdf_coverage(dist: f64, aa: f64) -> f64 {
    (0.5 - dist / aa).clamp(0.0, 1.0)
}

fn blend_gray_over(dst: (f64, f64), src_luma: f64, src_alpha: f64) -> (f64, f64) {
    let (dl, da) = dst;
    let out_a = src_alpha + da * (1.0 - src_alpha);
    if out_a <= 1e-6 {
        return (0.0, 0.0);
    }
    let out_l = (src_luma * src_alpha + dl * da * (1.0 - src_alpha)) / out_a;
    (out_l, out_a)
}

/// Render a crisp white/black swap-arrows (`⇄`) RGBA icon.
///
/// - Active: clean white opposite swap arrows with a subtle black keyline.
/// - Paused: dimmed swap arrows with a diagonal slash (`\`).
pub fn render_icon_rgba(active: bool, size: usize) -> Vec<u8> {
    render_icon_rgba_rotated(active, size, 0.0)
}

/// Render the swap-arrows (`⇄`) icon rotated clockwise by `angle_deg` around its center.
pub fn render_icon_rgba_rotated(active: bool, size: usize, angle_deg: f64) -> Vec<u8> {
    let mut buf = vec![0u8; size * size * 4];
    if size == 0 {
        return buf;
    }
    let px = 1.0 / (size as f64);
    let aa = 1.15 * px;

    const ARROW_SEGS: [(f64, f64, f64, f64); 6] = [
        // Top arrow pointing right
        (0.18, 0.31, 0.80, 0.31),
        (0.64, 0.165, 0.80, 0.31),
        (0.64, 0.455, 0.80, 0.31),
        // Bottom arrow pointing left
        (0.82, 0.69, 0.20, 0.69),
        (0.36, 0.545, 0.20, 0.69),
        (0.36, 0.835, 0.20, 0.69),
    ];

    let stroke_r = 0.052_f64.max(0.78 * px);
    let outline_w = 0.038_f64.max(0.85 * px);
    let slash_r = 0.044_f64.max(0.68 * px);
    let slash_gap = 0.052_f64.max(1.0 * px);

    let rad = angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();

    for y in 0..size {
        let vy = (y as f64 + 0.5) * px - 0.5;
        let row_off = y * size * 4;
        for x in 0..size {
            let vx = (x as f64 + 0.5) * px - 0.5;
            // Inverse-rotate sample point so the glyph rotates clockwise by `angle_deg`.
            let ux = 0.5 + vx * cos_a + vy * sin_a;
            let uy = 0.5 - vx * sin_a + vy * cos_a;
            let mut d_raw = f64::INFINITY;
            for &(x1, y1, x2, y2) in &ARROW_SEGS {
                let d = dist_seg(ux, uy, x1, y1, x2, y2);
                if d < d_raw {
                    d_raw = d;
                }
            }
            let d_fg = d_raw - stroke_r;
            let d_bg = d_fg - outline_w;

            let mut sample = (0.0, 0.0);
            if active {
                let a_out = sdf_coverage(d_bg, aa) * 0.85;
                if a_out > 0.0 {
                    sample = blend_gray_over(sample, 0.0, a_out);
                }
                let a_fg = sdf_coverage(d_fg, aa);
                if a_fg > 0.0 {
                    sample = blend_gray_over(sample, 255.0, a_fg);
                }
            } else {
                let d_slash = dist_seg(ux, uy, 0.17, 0.17, 0.83, 0.83) - slash_r;
                let cut_mask = 1.0 - sdf_coverage(d_slash - slash_gap, aa);

                let a_out = sdf_coverage(d_bg, aa) * 0.55 * cut_mask;
                if a_out > 0.0 {
                    sample = blend_gray_over(sample, 0.0, a_out);
                }
                let a_fg = sdf_coverage(d_fg, aa) * 0.55 * cut_mask;
                if a_fg > 0.0 {
                    sample = blend_gray_over(sample, 255.0, a_fg);
                }

                let a_so = sdf_coverage(d_slash - outline_w, aa) * 0.85;
                if a_so > 0.0 {
                    sample = blend_gray_over(sample, 0.0, a_so);
                }
                let a_sf = sdf_coverage(d_slash, aa) * 0.95;
                if a_sf > 0.0 {
                    sample = blend_gray_over(sample, 255.0, a_sf);
                }
            }

            let luma = sample.0.round().clamp(0.0, 255.0) as u8;
            let alpha = (sample.1 * 255.0).round().clamp(0.0, 255.0) as u8;
            let off = row_off + x * 4;
            buf[off] = luma;
            buf[off + 1] = luma;
            buf[off + 2] = luma;
            buf[off + 3] = alpha;
        }
    }
    buf
}

/// Convert RGBA byte buffer to big-endian ARGB32 (Linux StatusNotifierItem `IconPixmap` format).
pub fn rgba_to_argb_network(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rgba.len()];
    for (src, dst) in rgba.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        dst[0] = src[3]; // A
        dst[1] = src[0]; // R
        dst[2] = src[1]; // G
        dst[3] = src[2]; // B
    }
    out
}

/// Convert RGBA byte buffer to BGRA (Win32 32bpp DIB / HICON format).
pub fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rgba.len()];
    for (src, dst) in rgba.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        dst[0] = src[2]; // B
        dst[1] = src[1]; // G
        dst[2] = src[0]; // R
        dst[3] = src[3]; // A
    }
    out
}

/// Descriptor for a single menu entry (used by cross-platform menu builders & Linux tray).
#[derive(Debug, Clone)]
pub struct TrayMenuEntry {
    pub id: i32,
    pub label: String,
    pub enabled: bool,
    pub checked: Option<bool>,
    pub is_separator: bool,
    pub children: Vec<TrayMenuEntry>,
}

/// Build the canonical menu layout for the current [`TrayState`] and [`TrayController`].
pub fn build_menu_entries(ctrl: &TrayController, st: &TrayState) -> Vec<TrayMenuEntry> {
    let mut entries = Vec::new();
    if st.needs_accessibility {
        entries.push(TrayMenuEntry {
            id: ID_STATUS,
            label: "retype — Accessibility permission needed".to_string(),
            enabled: false,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
        entries.push(TrayMenuEntry {
            id: ID_OPEN_ACCESSIBILITY,
            label: "Open Accessibility Settings…".to_string(),
            enabled: true,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
        entries.push(TrayMenuEntry {
            id: ID_ACCESSIBILITY_HINT,
            label: ACCESSIBILITY_UPGRADE_HINT_LABEL.to_string(),
            enabled: false,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
        entries.push(TrayMenuEntry {
            id: ID_SEP2,
            label: String::new(),
            enabled: false,
            checked: None,
            is_separator: true,
            children: Vec::new(),
        });
        entries.push(TrayMenuEntry {
            id: ID_QUIT,
            label: "Quit retype".to_string(),
            enabled: true,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
        return entries;
    }

    let status_word = if st.enabled { "Active" } else { "Paused" };
    let layout = if st.layout.is_empty() {
        "?"
    } else {
        st.layout.as_str()
    };
    entries.push(TrayMenuEntry {
        id: ID_STATUS,
        label: format!("retype — {status_word} ({layout}) · {} fixes", st.correction_count),
        enabled: false,
        checked: None,
        is_separator: false,
        children: Vec::new(),
    });
    entries.push(TrayMenuEntry {
        id: ID_TOGGLE_ENABLED,
        label: if st.enabled {
            "Pause retype".to_string()
        } else {
            "Resume retype".to_string()
        },
        enabled: true,
        checked: None,
        is_separator: false,
        children: Vec::new(),
    });
    if ctrl.open_update_url.is_some() && st.update_available {
        entries.push(TrayMenuEntry {
            id: ID_UPDATE_AVAILABLE,
            label: update_available_label(st),
            enabled: true,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
    }
    entries.push(TrayMenuEntry {
        id: ID_SEP1,
        label: String::new(),
        enabled: false,
        checked: None,
        is_separator: true,
        children: Vec::new(),
    });
    entries.push(TrayMenuEntry {
        id: ID_LAYOUT_SWITCHING,
        label: LAYOUT_SWITCHING_LABEL.to_string(),
        enabled: true,
        checked: Some(st.layout_switching),
        is_separator: false,
        children: Vec::new(),
    });
    entries.push(TrayMenuEntry {
        id: ID_TYPOS,
        label: "Minor Typo Fixes".to_string(),
        enabled: true,
        checked: Some(st.minor_typo_correction),
        is_separator: false,
        children: Vec::new(),
    });

    let hk_children = TOGGLE_HOTKEY_OPTIONS
        .iter()
        .enumerate()
        .map(|(idx, &(hk_id, hk_label))| TrayMenuEntry {
            id: ID_HOTKEY_BASE + idx as i32,
            label: hk_label.to_string(),
            enabled: true,
            checked: Some(hk_id == st.toggle_hotkey),
            is_separator: false,
            children: Vec::new(),
        })
        .collect();

    entries.push(TrayMenuEntry {
        id: ID_HOTKEY_MENU,
        label: format!("Toggle Key ({})", toggle_hotkey_label(&st.toggle_hotkey)),
        enabled: true,
        checked: None,
        is_separator: false,
        children: hk_children,
    });
    entries.push(TrayMenuEntry {
        id: ID_UNDO_HINT,
        label: quick_undo_menu_label(&st.undo_hotkey),
        enabled: false,
        checked: None,
        is_separator: false,
        children: Vec::new(),
    });

    if ctrl.set_autostart.is_some() && st.autostart_supported {
        entries.push(TrayMenuEntry {
            id: ID_AUTOSTART,
            label: "Start at Login".to_string(),
            enabled: true,
            checked: Some(st.autostart_enabled),
            is_separator: false,
            children: Vec::new(),
        });
    } else if !st.autostart_supported && st.running_from_dmg {
        entries.push(TrayMenuEntry {
            id: ID_AUTOSTART_HINT,
            label: AUTOSTART_DMG_HINT_LABEL.to_string(),
            enabled: false,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
    }
    if ctrl.has_report_settings() {
        entries.push(TrayMenuEntry {
            id: ID_REPORT_SETTINGS,
            label: "Issue Reporting…".to_string(),
            enabled: true,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
    }
    if ctrl.check_for_updates.is_some() {
        entries.push(TrayMenuEntry {
            id: ID_CHECK_UPDATES,
            label: "Check for Updates…".to_string(),
            enabled: true,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
    }
    if ctrl.open_github_url.is_some() {
        entries.push(TrayMenuEntry {
            id: ID_STAR_GITHUB,
            label: STAR_GITHUB_LABEL.to_string(),
            enabled: true,
            checked: None,
            is_separator: false,
            children: Vec::new(),
        });
    }
    entries.push(TrayMenuEntry {
        id: ID_SEP2,
        label: String::new(),
        enabled: false,
        checked: None,
        is_separator: true,
        children: Vec::new(),
    });
    entries.push(TrayMenuEntry {
        id: ID_QUIT,
        label: "Quit retype".to_string(),
        enabled: true,
        checked: None,
        is_separator: false,
        children: Vec::new(),
    });
    entries
}

/// Common trait implemented by each OS tray backend.
pub trait TrayBackend: Send {
    fn start(&mut self) -> bool;
    fn refresh(&mut self);
    fn show_notification(&mut self, title: &str, message: &str) -> bool;
    fn shake(&mut self) {}
    fn pump(&mut self);
    fn stop(&mut self);
}

struct NoopTray;

impl TrayBackend for NoopTray {
    fn start(&mut self) -> bool {
        false
    }
    fn refresh(&mut self) {}
    fn show_notification(&mut self, _title: &str, _message: &str) -> bool {
        false
    }
    fn pump(&mut self) {}
    fn stop(&mut self) {}
}

// ============================================================================
// Linux: notify-send / DBus notifications + clean tray abstraction
// ============================================================================

#[cfg(target_os = "linux")]
mod linux_tray {
    use super::*;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};

    const LINUX_ICON_SIZES: [usize; 4] = [16, 24, 32, 48];
    const SPIN_ANGLES_DEG: [f64; 6] = [30.0, 65.0, 105.0, 145.0, 192.0, 174.0];

    struct KsniRetypeTray {
        ctrl: Arc<TrayController>,
        icons_active: Vec<ksni::Icon>,
        icons_paused: Vec<ksni::Icon>,
        icons_spin: Vec<Vec<ksni::Icon>>,
        /// 0 = normal, 1..=SPIN_ANGLES_DEG.len() = spin frames
        shake_frame: u8,
    }

    impl ksni::Tray for KsniRetypeTray {
        fn id(&self) -> String {
            "retype".into()
        }

        fn title(&self) -> String {
            "retype".into()
        }

        fn category(&self) -> ksni::Category {
            ksni::Category::ApplicationStatus
        }

        fn icon_pixmap(&self) -> Vec<ksni::Icon> {
            let idx = self.shake_frame as usize;
            if idx >= 1 && idx <= self.icons_spin.len() {
                return self.icons_spin[idx - 1].clone();
            }
            if (self.ctrl.get_state)().enabled {
                self.icons_active.clone()
            } else {
                self.icons_paused.clone()
            }
        }

        fn tool_tip(&self) -> ksni::ToolTip {
            let st = (self.ctrl.get_state)();
            let sub = format!(
                "{} · {}",
                if st.enabled { "Active" } else { "Paused" },
                toggle_hotkey_label(&st.toggle_hotkey)
            );
            ksni::ToolTip {
                title: "retype".into(),
                description: sub,
                ..Default::default()
            }
        }

        fn activate(&mut self, _x: i32, _y: i32) {
            self.ctrl.handle_menu_action(ID_TOGGLE_ENABLED);
        }

        fn watcher_offline(&self, reason: ksni::OfflineReason) -> bool {
            eprintln!(
                "[INFO] Taskbar tray host offline ({reason:?}); waiting for StatusNotifierWatcher"
            );
            true
        }

        fn watcher_online(&self) {
            eprintln!("[INFO] Taskbar tray icon connected");
        }

        fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
            use ksni::menu::*;
            let st = (self.ctrl.get_state)();
            let entries = build_menu_entries(&self.ctrl, &st);
            let mut items: Vec<MenuItem<Self>> = Vec::with_capacity(entries.len());
            for e in entries {
                if e.is_separator {
                    items.push(MenuItem::Separator);
                } else if !e.children.is_empty() {
                    let sub_items: Vec<MenuItem<Self>> = e
                        .children
                        .into_iter()
                        .map(|c| {
                            let cid = c.id;
                            CheckmarkItem {
                                label: c.label,
                                enabled: c.enabled,
                                checked: c.checked.unwrap_or(false),
                                activate: Box::new(move |this: &mut Self| {
                                    this.ctrl.handle_menu_action(cid);
                                }),
                                ..Default::default()
                            }
                            .into()
                        })
                        .collect();
                    items.push(
                        SubMenu {
                            label: e.label,
                            enabled: e.enabled,
                            submenu: sub_items,
                            ..Default::default()
                        }
                        .into(),
                    );
                } else if let Some(checked) = e.checked {
                    let eid = e.id;
                    items.push(
                        CheckmarkItem {
                            label: e.label,
                            enabled: e.enabled,
                            checked,
                            activate: Box::new(move |this: &mut Self| {
                                this.ctrl.handle_menu_action(eid);
                            }),
                            ..Default::default()
                        }
                        .into(),
                    );
                } else {
                    let eid = e.id;
                    items.push(
                        StandardItem {
                            label: e.label,
                            enabled: e.enabled,
                            activate: Box::new(move |this: &mut Self| {
                                this.ctrl.handle_menu_action(eid);
                            }),
                            ..Default::default()
                        }
                        .into(),
                    );
                }
            }
            items
        }
    }

    pub struct LinuxTray {
        ctrl: Arc<TrayController>,
        started: bool,
        revision: u32,
        icons_active: Vec<(usize, Vec<u8>)>,
        icons_paused: Vec<(usize, Vec<u8>)>,
        ksni_handle: Option<ksni::blocking::Handle<KsniRetypeTray>>,
        shaking: Arc<AtomicBool>,
    }

    impl LinuxTray {
        pub fn new(ctrl: Arc<TrayController>) -> Self {
            let icons_active = LINUX_ICON_SIZES
                .iter()
                .map(|&sz| (sz, rgba_to_argb_network(&render_icon_rgba(true, sz))))
                .collect();
            let icons_paused = LINUX_ICON_SIZES
                .iter()
                .map(|&sz| (sz, rgba_to_argb_network(&render_icon_rgba(false, sz))))
                .collect();
            Self {
                ctrl,
                started: false,
                revision: 1,
                icons_active,
                icons_paused,
                ksni_handle: None,
                shaking: Arc::new(AtomicBool::new(false)),
            }
        }

        pub fn current_menu(&self) -> Vec<TrayMenuEntry> {
            let st = (self.ctrl.get_state)();
            build_menu_entries(&self.ctrl, &st)
        }

        pub fn current_icons(&self) -> &[(usize, Vec<u8>)] {
            if (self.ctrl.get_state)().enabled {
                &self.icons_active
            } else {
                &self.icons_paused
            }
        }

        pub fn revision(&self) -> u32 {
            self.revision
        }
    }

    impl TrayBackend for LinuxTray {
        fn start(&mut self) -> bool {
            if std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none()
                && std::env::var_os("DISPLAY").is_none()
                && std::env::var_os("WAYLAND_DISPLAY").is_none()
            {
                return false;
            }
            let active_icons: Vec<ksni::Icon> = self
                .icons_active
                .iter()
                .map(|(sz, data)| ksni::Icon {
                    width: *sz as i32,
                    height: *sz as i32,
                    data: data.clone(),
                })
                .collect();
            let paused_icons: Vec<ksni::Icon> = self
                .icons_paused
                .iter()
                .map(|(sz, data)| ksni::Icon {
                    width: *sz as i32,
                    height: *sz as i32,
                    data: data.clone(),
                })
                .collect();
            let icons_spin: Vec<Vec<ksni::Icon>> = SPIN_ANGLES_DEG
                .iter()
                .map(|&deg| {
                    LINUX_ICON_SIZES
                        .iter()
                        .map(|&sz| {
                            let rot = render_icon_rgba_rotated(true, sz, deg);
                            ksni::Icon {
                                width: sz as i32,
                                height: sz as i32,
                                data: rgba_to_argb_network(&rot),
                            }
                        })
                        .collect()
                })
                .collect();
            let tray = KsniRetypeTray {
                ctrl: Arc::clone(&self.ctrl),
                icons_active: active_icons,
                icons_paused: paused_icons,
                icons_spin,
                shake_frame: 0,
            };
            use ksni::blocking::TrayMethods;
            // Start even if org.kde.StatusNotifierWatcher isn't on D-Bus yet (e.g., at login
            // before GNOME Shell's AppIndicators extension finishes loading); ksni listens for
            // NameOwnerChanged and registers automatically once the tray host comes online.
            match tray.assume_sni_available(true).spawn() {
                Ok(handle) => {
                    self.ksni_handle = Some(handle);
                    self.started = true;
                    true
                }
                Err(e) => {
                    eprintln!("[WARN] Taskbar tray icon unavailable: {e}");
                    false
                }
            }
        }

        fn refresh(&mut self) {
            if self.started {
                self.revision = self.revision.wrapping_add(1);
                if let Some(ref h) = self.ksni_handle {
                    h.update(|_| {});
                }
            }
        }

        fn show_notification(&mut self, title: &str, message: &str) -> bool {
            // Prefer notify-send (standard on GNOME / KDE / XFCE / Sway / Hyprland).
            if Command::new("notify-send")
                .args(["-a", "retype", "-t", "3500", title, message])
                .spawn()
                .is_ok()
            {
                return true;
            }
            // Fallback to org.freedesktop.Notifications via gdbus CLI.
            Command::new("gdbus")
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
                    title,
                    message,
                    "[]",
                    "{}",
                    "3500",
                ])
                .spawn()
                .is_ok()
        }

        fn shake(&mut self) {
            if let Some(ref h) = self.ksni_handle {
                if self.shaking.swap(true, Ordering::SeqCst) {
                    return;
                }
                let handle = h.clone();
                let flag = Arc::clone(&self.shaking);
                std::thread::spawn(move || {
                    for frame in 1u8..=(SPIN_ANGLES_DEG.len() as u8) {
                        handle.update(move |t| t.shake_frame = frame);
                        std::thread::sleep(std::time::Duration::from_millis(60));
                    }
                    handle.update(|t| t.shake_frame = 0);
                    flag.store(false, Ordering::SeqCst);
                });
            }
        }

        fn pump(&mut self) {}

        fn stop(&mut self) {
            if let Some(h) = self.ksni_handle.take() {
                h.shutdown();
            }
            self.started = false;
        }
    }
}

// ============================================================================
// macOS: Native AppKit NSStatusBar + NSMenu via raw Objective-C runtime FFI
// ============================================================================

#[cfg(target_os = "macos")]
mod mac_tray {
    use super::*;
    use rustc_hash::FxHashMap;
    use std::ffi::{c_char, c_void, CString};
    use std::mem;
    use std::process::Command;
    use std::ptr;
    use std::sync::{Mutex, Once};

    type Id = *mut c_void;
    type Class = *mut c_void;
    type Sel = *mut c_void;

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> Class;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_allocateClassPair(
            superclass: Class,
            name: *const c_char,
            extra_bytes: usize,
        ) -> Class;
        fn class_addMethod(
            cls: Class,
            name: Sel,
            imp: *const c_void,
            types: *const c_char,
        ) -> bool;
        fn objc_registerClassPair(cls: Class);
        fn objc_msgSend();
    }

    #[link(name = "AppKit", kind = "framework")]
    extern "C" {}

    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}

    unsafe fn sel(name: &[u8]) -> Sel {
        sel_registerName(name.as_ptr() as *const c_char)
    }

    unsafe fn cls(name: &[u8]) -> Class {
        objc_getClass(name.as_ptr() as *const c_char)
    }

    unsafe fn msg_void(obj: Id, s: Sel) {
        let f: unsafe extern "C" fn(Id, Sel) = mem::transmute(objc_msgSend as *const c_void);
        f(obj, s)
    }

    unsafe fn msg_id(obj: Id, s: Sel) -> Id {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = mem::transmute(objc_msgSend as *const c_void);
        f(obj, s)
    }

    unsafe fn msg_void_id(obj: Id, s: Sel, a1: Id) {
        let f: unsafe extern "C" fn(Id, Sel, Id) = mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg_void_bool(obj: Id, s: Sel, a1: bool) {
        let f: unsafe extern "C" fn(Id, Sel, bool) = mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg_void_long(obj: Id, s: Sel, a1: isize) {
        let f: unsafe extern "C" fn(Id, Sel, isize) = mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg_long(obj: Id, s: Sel) -> isize {
        let f: unsafe extern "C" fn(Id, Sel) -> isize =
            mem::transmute(objc_msgSend as *const c_void);
        f(obj, s)
    }

    unsafe fn msg_bool_long(obj: Id, s: Sel, a1: isize) -> bool {
        let f: unsafe extern "C" fn(Id, Sel, isize) -> bool =
            mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg_id_f64(obj: Id, s: Sel, a1: f64) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, f64) -> Id =
            mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg_id_cstr(obj: Id, s: Sel, a1: *const c_char) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
            mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, a1)
    }

    unsafe fn msg_init_menu_item(obj: Id, s: Sel, title: Id, action: Sel, key_eq: Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, Sel, Id) -> Id =
            mem::transmute(objc_msgSend as *const c_void);
        f(obj, s, title, action, key_eq)
    }

    unsafe fn msg_next_event(
        app: Id,
        s: Sel,
        mask: u64,
        date: Id,
        mode: Id,
        dequeue: bool,
    ) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, u64, Id, Id, bool) -> Id =
            mem::transmute(objc_msgSend as *const c_void);
        f(app, s, mask, date, mode, dequeue)
    }

    unsafe fn nsstring(s: &str) -> Id {
        let cstr = CString::new(s).unwrap_or_else(|_| CString::new("").unwrap());
        msg_id_cstr(
            cls(b"NSString\0"),
            sel(b"stringWithUTF8String:\0"),
            cstr.as_ptr(),
        )
    }

    struct MacTargetRegistry {
        instances: FxHashMap<usize, Arc<TrayController>>,
    }

    static REGISTER_CLASS: Once = Once::new();
    static TARGET_REGISTRY: Mutex<Option<MacTargetRegistry>> = Mutex::new(None);

    unsafe extern "C" fn on_menu_action(objc_self: Id, _cmd: Sel, sender: Id) {
        let tag = msg_long(sender, sel(b"tag\0")) as i32;
        let ctrl = {
            let guard = TARGET_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .and_then(|r| r.instances.get(&(objc_self as usize)).cloned())
        };
        if let Some(ctrl) = ctrl {
            ctrl.handle_menu_action(tag);
        }
    }

    fn ensure_target_class() -> Class {
        REGISTER_CLASS.call_once(|| unsafe {
            let name = b"RetypeTrayTarget\0";
            if cls(name).is_null() {
                let ns_object = cls(b"NSObject\0");
                let target_cls = objc_allocateClassPair(ns_object, name.as_ptr() as *const c_char, 0);
                if !target_cls.is_null() {
                    class_addMethod(
                        target_cls,
                        sel(b"onMenuAction:\0"),
                        on_menu_action as *const c_void,
                        b"v@:@\0".as_ptr() as *const c_char,
                    );
                    objc_registerClassPair(target_cls);
                }
            }
        });
        unsafe { cls(b"RetypeTrayTarget\0") }
    }

    pub struct MacMenuBarTray {
        ctrl: Arc<TrayController>,
        app: Id,
        status_item: Id,
        menu: Id,
        target: Id,
        items: FxHashMap<i32, Id>,
        menu_needs_accessibility: bool,
        started: bool,
    }

    // Main-thread AppKit UI object; TrayHandle owns it on the daemon's main loop.
    unsafe impl Send for MacMenuBarTray {}

    impl MacMenuBarTray {
        pub fn new(ctrl: Arc<TrayController>) -> Self {
            Self {
                ctrl,
                app: ptr::null_mut(),
                status_item: ptr::null_mut(),
                menu: ptr::null_mut(),
                target: ptr::null_mut(),
                items: FxHashMap::default(),
                menu_needs_accessibility: false,
                started: false,
            }
        }

        unsafe fn add_item(
            &mut self,
            tag: i32,
            title: &str,
            parent_menu: Id,
            clickable: bool,
        ) -> Id {
            let ns_menu_item = cls(b"NSMenuItem\0");
            let action_sel = if clickable {
                sel(b"onMenuAction:\0")
            } else {
                ptr::null_mut()
            };
            let item = msg_init_menu_item(
                msg_id(ns_menu_item, sel(b"alloc\0")),
                sel(b"initWithTitle:action:keyEquivalent:\0"),
                nsstring(title),
                action_sel,
                nsstring(""),
            );
            msg_void_long(item, sel(b"setTag:\0"), tag as isize);
            if clickable {
                msg_void_id(item, sel(b"setTarget:\0"), self.target);
            } else {
                msg_void_bool(item, sel(b"setEnabled:\0"), false);
            }
            msg_void_id(parent_menu, sel(b"addItem:\0"), item);
            self.items.insert(tag, item);
            item
        }

        unsafe fn add_sep(parent_menu: Id) {
            let sep = msg_id(cls(b"NSMenuItem\0"), sel(b"separatorItem\0"));
            msg_void_id(parent_menu, sel(b"addItem:\0"), sep);
        }

        unsafe fn rebuild_menu(&mut self, st: &TrayState) {
            let ns_menu = cls(b"NSMenu\0");
            let menu = msg_id(msg_id(ns_menu, sel(b"alloc\0")), sel(b"init\0"));
            msg_void_bool(menu, sel(b"setAutoenablesItems:\0"), false);

            self.items.clear();
            if st.needs_accessibility {
                self.add_item(
                    ID_STATUS,
                    "retype — Accessibility permission needed",
                    menu,
                    false,
                );
                self.add_item(
                    ID_OPEN_ACCESSIBILITY,
                    "Open Accessibility Settings…",
                    menu,
                    true,
                );
                self.add_item(
                    ID_ACCESSIBILITY_HINT,
                    ACCESSIBILITY_UPGRADE_HINT_LABEL,
                    menu,
                    false,
                );
                Self::add_sep(menu);
                self.add_item(ID_QUIT, "Quit retype", menu, true);
            } else {
                self.add_item(ID_STATUS, "retype — Active", menu, false);
                self.add_item(ID_TOGGLE_ENABLED, "Pause retype", menu, true);
                if self.ctrl.open_update_url.is_some() {
                    let upd_item =
                        self.add_item(ID_UPDATE_AVAILABLE, &update_available_label(st), menu, true);
                    msg_void_bool(upd_item, sel(b"setHidden:\0"), !st.update_available);
                }
                Self::add_sep(menu);
                self.add_item(ID_LAYOUT_SWITCHING, LAYOUT_SWITCHING_LABEL, menu, true);
                self.add_item(ID_TYPOS, "Minor Typo Fixes", menu, true);

                let hk_parent = self.add_item(ID_HOTKEY_MENU, "Toggle Key", menu, false);
                msg_void_bool(hk_parent, sel(b"setEnabled:\0"), true);
                let submenu = msg_id(msg_id(ns_menu, sel(b"alloc\0")), sel(b"init\0"));
                msg_void_bool(submenu, sel(b"setAutoenablesItems:\0"), false);
                for (idx, &(_hk_id, hk_label)) in TOGGLE_HOTKEY_OPTIONS.iter().enumerate() {
                    self.add_item(ID_HOTKEY_BASE + idx as i32, hk_label, submenu, true);
                }
                msg_void_id(hk_parent, sel(b"setSubmenu:\0"), submenu);
                self.add_item(
                    ID_UNDO_HINT,
                    &quick_undo_menu_label(&st.undo_hotkey),
                    menu,
                    false,
                );

                if self.ctrl.set_autostart.is_some() && st.autostart_supported {
                    self.add_item(ID_AUTOSTART, "Start at Login", menu, true);
                } else if !st.autostart_supported && st.running_from_dmg {
                    self.add_item(ID_AUTOSTART_HINT, AUTOSTART_DMG_HINT_LABEL, menu, false);
                }
                if self.ctrl.has_report_settings() {
                    self.add_item(ID_REPORT_SETTINGS, "Issue Reporting…", menu, true);
                }
                if self.ctrl.check_for_updates.is_some() {
                    self.add_item(ID_CHECK_UPDATES, "Check for Updates…", menu, true);
                }
                if self.ctrl.open_github_url.is_some() {
                    self.add_item(ID_STAR_GITHUB, STAR_GITHUB_LABEL, menu, true);
                }
                Self::add_sep(menu);
                self.add_item(ID_QUIT, "Quit retype", menu, true);
            }

            msg_void_id(self.status_item, sel(b"setMenu:\0"), menu);
            if !self.menu.is_null() {
                msg_void(self.menu, sel(b"release\0"));
            }
            self.menu = menu;
            self.menu_needs_accessibility = st.needs_accessibility;
        }
    }

    impl TrayBackend for MacMenuBarTray {
        fn start(&mut self) -> bool {
            unsafe {
                let ns_app = cls(b"NSApplication\0");
                if ns_app.is_null() {
                    return false;
                }
                self.app = msg_id(ns_app, sel(b"sharedApplication\0"));
                // NSApplicationActivationPolicyAccessory = 1 (menu bar only, no Dock icon)
                let _ = msg_bool_long(self.app, sel(b"setActivationPolicy:\0"), 1);

                let target_cls = ensure_target_class();
                if target_cls.is_null() {
                    return false;
                }
                self.target = msg_id(msg_id(target_cls, sel(b"alloc\0")), sel(b"init\0"));
                {
                    let mut guard = TARGET_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
                    let reg = guard.get_or_insert_with(|| MacTargetRegistry {
                        instances: FxHashMap::default(),
                    });
                    reg.instances
                        .insert(self.target as usize, Arc::clone(&self.ctrl));
                }

                let bar = msg_id(cls(b"NSStatusBar\0"), sel(b"systemStatusBar\0"));
                self.status_item = msg_id_f64(bar, sel(b"statusItemWithLength:\0"), -1.0);
                if self.status_item.is_null() {
                    return false;
                }
                let _ = msg_id(self.status_item, sel(b"retain\0"));

                let initial = (self.ctrl.get_state)();
                self.rebuild_menu(&initial);
                self.started = true;
                self.refresh();
                self.pump();
                true
            }
        }

        fn refresh(&mut self) {
            if !self.started {
                return;
            }
            unsafe {
                let st = (self.ctrl.get_state)();
                if self.menu.is_null() || st.needs_accessibility != self.menu_needs_accessibility {
                    self.rebuild_menu(&st);
                }
                let button = msg_id(self.status_item, sel(b"button\0"));
                if !button.is_null() {
                    msg_void_id(
                        button,
                        sel(b"setTitle:\0"),
                        nsstring(mac_status_bar_title(&st)),
                    );
                }
                if st.needs_accessibility {
                    return;
                }
                let layout = if st.layout.is_empty() {
                    "?"
                } else {
                    st.layout.as_str()
                };
                if let Some(&item) = self.items.get(&ID_STATUS) {
                    let s = format!(
                        "retype — {} ({}) · {} fixes",
                        if st.enabled { "Active" } else { "Paused" },
                        layout,
                        st.correction_count
                    );
                    msg_void_id(item, sel(b"setTitle:\0"), nsstring(&s));
                }
                if let Some(&item) = self.items.get(&ID_TOGGLE_ENABLED) {
                    let s = if st.enabled {
                        "Pause retype"
                    } else {
                        "Resume retype"
                    };
                    msg_void_id(item, sel(b"setTitle:\0"), nsstring(s));
                }
                if let Some(&item) = self.items.get(&ID_LAYOUT_SWITCHING) {
                    msg_void_long(
                        item,
                        sel(b"setState:\0"),
                        if st.layout_switching { 1 } else { 0 },
                    );
                }
                if let Some(&item) = self.items.get(&ID_TYPOS) {
                    msg_void_long(
                        item,
                        sel(b"setState:\0"),
                        if st.minor_typo_correction { 1 } else { 0 },
                    );
                }
                if let Some(&item) = self.items.get(&ID_HOTKEY_MENU) {
                    let s = format!("Toggle Key ({})", toggle_hotkey_label(&st.toggle_hotkey));
                    msg_void_id(item, sel(b"setTitle:\0"), nsstring(&s));
                }
                if let Some(&item) = self.items.get(&ID_UNDO_HINT) {
                    let s = quick_undo_menu_label(&st.undo_hotkey);
                    msg_void_id(item, sel(b"setTitle:\0"), nsstring(&s));
                }
                if let Some(&item) = self.items.get(&ID_UPDATE_AVAILABLE) {
                    msg_void_id(
                        item,
                        sel(b"setTitle:\0"),
                        nsstring(&update_available_label(&st)),
                    );
                    msg_void_bool(item, sel(b"setHidden:\0"), !st.update_available);
                }
                if let Some(&item) = self.items.get(&ID_AUTOSTART) {
                    msg_void_long(
                        item,
                        sel(b"setState:\0"),
                        if st.autostart_enabled { 1 } else { 0 },
                    );
                }
                for (idx, &(hk_id, _)) in TOGGLE_HOTKEY_OPTIONS.iter().enumerate() {
                    if let Some(&item) = self.items.get(&(ID_HOTKEY_BASE + idx as i32)) {
                        msg_void_long(
                            item,
                            sel(b"setState:\0"),
                            if hk_id == st.toggle_hotkey { 1 } else { 0 },
                        );
                    }
                }
            }
        }

        fn show_notification(&mut self, title: &str, message: &str) -> bool {
            let script = format_macos_notification_script(title, message);
            Command::new("osascript")
                .args(["-e", &script])
                .spawn()
                .is_ok()
        }

        fn pump(&mut self) {
            if !self.started || self.app.is_null() {
                return;
            }
            unsafe {
                let distant_past = msg_id(cls(b"NSDate\0"), sel(b"distantPast\0"));
                let mode = nsstring("kCFRunLoopDefaultMode");
                let next_sel = sel(b"nextEventMatchingMask:untilDate:inMode:dequeue:\0");
                let send_sel = sel(b"sendEvent:\0");
                loop {
                    let ev = msg_next_event(
                        self.app,
                        next_sel,
                        u64::MAX,
                        distant_past,
                        mode,
                        true,
                    );
                    if ev.is_null() {
                        break;
                    }
                    msg_void_id(self.app, send_sel, ev);
                }
            }
        }

        fn stop(&mut self) {
            if !self.target.is_null() {
                if let Ok(mut guard) = TARGET_REGISTRY.lock() {
                    if let Some(ref mut reg) = *guard {
                        reg.instances.remove(&(self.target as usize));
                    }
                }
            }
            if !self.started {
                return;
            }
            unsafe {
                if !self.status_item.is_null() {
                    let bar = msg_id(cls(b"NSStatusBar\0"), sel(b"systemStatusBar\0"));
                    msg_void_id(bar, sel(b"removeStatusItem:\0"), self.status_item);
                }
            }
            self.started = false;
        }
    }
}

// ============================================================================
// Windows: Native Win32 Shell_NotifyIconW + CreatePopupMenu via raw FFI
// ============================================================================

#[cfg(target_os = "windows")]
mod win_tray {
    use super::*;
    use std::ffi::c_void;
    use std::mem;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::Duration;

    type HWND = *mut c_void;
    type HINSTANCE = *mut c_void;
    type HICON = *mut c_void;
    type HCURSOR = *mut c_void;
    type HBRUSH = *mut c_void;
    type HBITMAP = *mut c_void;
    type HMENU = *mut c_void;
    type HGDIOBJ = *mut c_void;
    type BOOL = i32;
    type DWORD = u32;
    type UINT = u32;
    type LONG = i32;
    type WPARAM = usize;
    type LPARAM = isize;
    type LRESULT = isize;

    const WM_TRAY: UINT = 0x0400 + 20;
    const WM_REFRESH: UINT = 0x0400 + 21;
    const WM_NOTIFY: UINT = 0x0400 + 22;
    const WM_DESTROY: UINT = 0x0002;
    const WM_CLOSE: UINT = 0x0010;
    const WM_QUERYENDSESSION: UINT = 0x0011;
    const WM_ENDSESSION: UINT = 0x0016;
    const WM_LBUTTONUP: LPARAM = 0x0202;
    const WM_RBUTTONUP: LPARAM = 0x0205;
    const NIN_BALLOONHIDE: LPARAM = 0x0403;
    const NIN_BALLOONTIMEOUT: LPARAM = 0x0404;
    const NIN_BALLOONUSERCLICK: LPARAM = 0x0405;

    const NIM_ADD: DWORD = 0x0000_0000;
    const NIM_MODIFY: DWORD = 0x0000_0001;
    const NIM_DELETE: DWORD = 0x0000_0002;
    const NIF_MESSAGE: UINT = 0x0000_0001;
    const NIF_ICON: UINT = 0x0000_0002;
    const NIF_TIP: UINT = 0x0000_0004;
    const NIF_INFO: UINT = 0x0000_0010;
    const NIIF_INFO: DWORD = 0x0000_0001;

    const MF_STRING: UINT = 0x0000;
    const MF_GRAYED: UINT = 0x0001;
    const MF_CHECKED: UINT = 0x0008;
    const MF_POPUP: UINT = 0x0010;
    const MF_SEPARATOR: UINT = 0x0800;

    const TPM_LEFTALIGN: UINT = 0x0000;
    const TPM_BOTTOMALIGN: UINT = 0x0020;
    const TPM_RETURNCMD: UINT = 0x0100;

    type WndProc =
        unsafe extern "system" fn(hwnd: HWND, msg: UINT, wparam: WPARAM, lparam: LPARAM) -> LRESULT;

    #[repr(C)]
    struct WNDCLASSEXW {
        cb_size: UINT,
        style: UINT,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: HINSTANCE,
        h_icon: HICON,
        h_cursor: HCURSOR,
        hbr_background: HBRUSH,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: HICON,
    }

    #[repr(C)]
    struct NOTIFYICONDATAW {
        cb_size: DWORD,
        h_wnd: HWND,
        u_id: UINT,
        u_flags: UINT,
        u_callback_message: UINT,
        h_icon: HICON,
        sz_tip: [u16; 128],
        dw_state: DWORD,
        dw_state_mask: DWORD,
        sz_info: [u16; 256],
        u_timeout_or_version: UINT,
        sz_info_title: [u16; 64],
        dw_info_flags: DWORD,
    }

    #[repr(C)]
    struct ICONINFO {
        f_icon: BOOL,
        x_hotspot: DWORD,
        y_hotspot: DWORD,
        hbm_mask: HBITMAP,
        hbm_color: HBITMAP,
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
        fn DefWindowProcW(hwnd: HWND, msg: UINT, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: DWORD,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: DWORD,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            hwnd_parent: HWND,
            h_menu: HMENU,
            h_instance: HINSTANCE,
            lp_param: *mut c_void,
        ) -> HWND;
        fn DestroyWindow(hwnd: HWND) -> BOOL;
        fn PostQuitMessage(n_exit_code: i32);
        fn PostMessageW(hwnd: HWND, msg: UINT, wparam: WPARAM, lparam: LPARAM) -> BOOL;
        fn GetMessageW(
            lp_msg: *mut MSG,
            hwnd: HWND,
            w_msg_filter_min: UINT,
            w_msg_filter_max: UINT,
        ) -> BOOL;
        fn TranslateMessage(lp_msg: *const MSG) -> BOOL;
        fn DispatchMessageW(lp_msg: *const MSG) -> LRESULT;
        fn CreatePopupMenu() -> HMENU;
        fn AppendMenuW(
            h_menu: HMENU,
            u_flags: UINT,
            u_id_new_item: usize,
            lp_new_item: *const u16,
        ) -> BOOL;
        fn TrackPopupMenu(
            h_menu: HMENU,
            u_flags: UINT,
            x: i32,
            y: i32,
            n_reserved: i32,
            hwnd: HWND,
            prc_rect: *const c_void,
        ) -> BOOL;
        fn DestroyMenu(h_menu: HMENU) -> BOOL;
        fn GetCursorPos(lp_point: *mut POINT) -> BOOL;
        fn SetForegroundWindow(hwnd: HWND) -> BOOL;
        fn CreateIconIndirect(piconinfo: *const ICONINFO) -> HICON;
        fn LoadIconW(h_instance: HINSTANCE, lp_icon_name: *const u16) -> HICON;
        fn DestroyIcon(h_icon: HICON) -> BOOL;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn Shell_NotifyIconW(dw_message: DWORD, lp_data: *const NOTIFYICONDATAW) -> BOOL;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateBitmap(
            n_width: i32,
            n_height: i32,
            n_planes: UINT,
            n_bit_count: UINT,
            lp_bits: *const c_void,
        ) -> HBITMAP;
        fn DeleteObject(ho: HGDIOBJ) -> BOOL;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> HINSTANCE;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn copy_wide<const N: usize>(dst: &mut [u16; N], s: &str) {
        dst.fill(0);
        for (i, ch) in s.encode_utf16().take(N.saturating_sub(1)).enumerate() {
            dst[i] = ch;
        }
    }

    unsafe fn make_hicon(active: bool) -> HICON {
        let size = 24usize;
        let bgra = rgba_to_bgra(&render_icon_rgba(active, size));
        let mask_bytes = vec![0u8; size * size / 8];
        let hbm_color = CreateBitmap(
            size as i32,
            size as i32,
            1,
            32,
            bgra.as_ptr() as *const c_void,
        );
        let hbm_mask = CreateBitmap(
            size as i32,
            size as i32,
            1,
            1,
            mask_bytes.as_ptr() as *const c_void,
        );
        let ii = ICONINFO {
            f_icon: 1,
            x_hotspot: 0,
            y_hotspot: 0,
            hbm_mask,
            hbm_color,
        };
        let hicon = CreateIconIndirect(&ii);
        DeleteObject(hbm_color);
        DeleteObject(hbm_mask);
        if hicon.is_null() {
            LoadIconW(ptr::null_mut(), 32512usize as *const u16)
        } else {
            hicon
        }
    }

    struct WinTrayShared {
        ctrl: Arc<TrayController>,
        stopping: AtomicBool,
        pending_notification: Mutex<Option<(String, String)>>,
        balloon_state: Mutex<BalloonClickState>,
        hicon_active: AtomicUsize,
        hicon_paused: AtomicUsize,
    }

    static WIN_TRAY_STATE: Mutex<Option<Arc<WinTrayShared>>> = Mutex::new(None);

    unsafe fn update_nid(hwnd: HWND, action: DWORD, shared: &WinTrayShared) {
        let st = (shared.ctrl.get_state)();
        let hk = toggle_hotkey_label(&st.toggle_hotkey);
        let tip = format!(
            "retype ({} · {hk})",
            if st.enabled { "Active" } else { "Paused" }
        );
        let mut nid: NOTIFYICONDATAW = mem::zeroed();
        nid.cb_size = mem::size_of::<NOTIFYICONDATAW>() as DWORD;
        nid.h_wnd = hwnd;
        nid.u_id = 1;
        nid.u_flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.u_callback_message = WM_TRAY;
        nid.h_icon = if st.enabled {
            shared.hicon_active.load(Ordering::Acquire) as HICON
        } else {
            shared.hicon_paused.load(Ordering::Acquire) as HICON
        };
        copy_wide(&mut nid.sz_tip, &tip);
        Shell_NotifyIconW(action, &nid);
    }

    unsafe fn show_balloon(hwnd: HWND, shared: &WinTrayShared) {
        let pending = shared
            .pending_notification
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let Some((title, message)) = pending else {
            return;
        };
        let mut nid: NOTIFYICONDATAW = mem::zeroed();
        nid.cb_size = mem::size_of::<NOTIFYICONDATAW>() as DWORD;
        nid.h_wnd = hwnd;
        nid.u_id = 1;
        nid.u_flags = NIF_INFO;
        copy_wide(&mut nid.sz_info_title, &title);
        copy_wide(&mut nid.sz_info, &message);
        nid.dw_info_flags = NIIF_INFO;
        let ok = Shell_NotifyIconW(NIM_MODIFY, &nid) != 0;
        let mut balloon = shared
            .balloon_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if ok {
            balloon.on_show(&message);
        } else {
            balloon.on_dismiss();
        }
    }

    unsafe fn show_menu(hwnd: HWND, shared: &WinTrayShared) {
        let st = (shared.ctrl.get_state)();
        let layout = if st.layout.is_empty() {
            "?"
        } else {
            st.layout.as_str()
        };

        let hmenu = CreatePopupMenu();
        let hsub = CreatePopupMenu();
        for (idx, &(hk_id, hk_label)) in TOGGLE_HOTKEY_OPTIONS.iter().enumerate() {
            let flags = MF_STRING | if hk_id == st.toggle_hotkey { MF_CHECKED } else { 0 };
            let w = to_wide(hk_label);
            AppendMenuW(hsub, flags, (ID_HOTKEY_BASE + idx as i32) as usize, w.as_ptr());
        }

        let status_w = to_wide(&format!(
            "retype — {} ({layout}) · {} fixes",
            if st.enabled { "Active" } else { "Paused" },
            st.correction_count
        ));
        AppendMenuW(hmenu, MF_STRING | MF_GRAYED, ID_STATUS as usize, status_w.as_ptr());

        let toggle_w = to_wide(if st.enabled {
            "Pause retype"
        } else {
            "Resume retype"
        });
        AppendMenuW(hmenu, MF_STRING, ID_TOGGLE_ENABLED as usize, toggle_w.as_ptr());

        if shared.ctrl.open_update_url.is_some() && st.update_available {
            let upd_w = to_wide(&update_available_label(&st));
            AppendMenuW(hmenu, MF_STRING, ID_UPDATE_AVAILABLE as usize, upd_w.as_ptr());
        }

        AppendMenuW(hmenu, MF_SEPARATOR, 0, ptr::null());

        let switching_w = to_wide(LAYOUT_SWITCHING_LABEL);
        AppendMenuW(
            hmenu,
            MF_STRING | if st.layout_switching { MF_CHECKED } else { 0 },
            ID_LAYOUT_SWITCHING as usize,
            switching_w.as_ptr(),
        );

        let typos_w = to_wide("Minor Typo Fixes");
        AppendMenuW(
            hmenu,
            MF_STRING | if st.minor_typo_correction { MF_CHECKED } else { 0 },
            ID_TYPOS as usize,
            typos_w.as_ptr(),
        );

        let hk_w = to_wide(&format!("Toggle Key ({})", toggle_hotkey_label(&st.toggle_hotkey)));
        AppendMenuW(hmenu, MF_POPUP, hsub as usize, hk_w.as_ptr());

        let undo_w = to_wide(&quick_undo_menu_label(&st.undo_hotkey));
        AppendMenuW(
            hmenu,
            MF_STRING | MF_GRAYED,
            ID_UNDO_HINT as usize,
            undo_w.as_ptr(),
        );

        if shared.ctrl.set_autostart.is_some() && st.autostart_supported {
            let auto_w = to_wide("Start at Login");
            AppendMenuW(
                hmenu,
                MF_STRING | if st.autostart_enabled { MF_CHECKED } else { 0 },
                ID_AUTOSTART as usize,
                auto_w.as_ptr(),
            );
        }
        if shared.ctrl.has_report_settings() {
            let rep_w = to_wide("Issue Reporting…");
            AppendMenuW(hmenu, MF_STRING, ID_REPORT_SETTINGS as usize, rep_w.as_ptr());
        }
        if shared.ctrl.check_for_updates.is_some() {
            let chk_w = to_wide("Check for Updates…");
            AppendMenuW(hmenu, MF_STRING, ID_CHECK_UPDATES as usize, chk_w.as_ptr());
        }
        if shared.ctrl.open_github_url.is_some() {
            let star_w = to_wide(STAR_GITHUB_LABEL);
            AppendMenuW(hmenu, MF_STRING, ID_STAR_GITHUB as usize, star_w.as_ptr());
        }

        AppendMenuW(hmenu, MF_SEPARATOR, 0, ptr::null());
        let quit_w = to_wide("Quit retype");
        AppendMenuW(hmenu, MF_STRING, ID_QUIT as usize, quit_w.as_ptr());

        let mut pt = POINT::default();
        GetCursorPos(&mut pt);
        SetForegroundWindow(hwnd);
        let cmd = TrackPopupMenu(
            hmenu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RETURNCMD,
            pt.x,
            pt.y,
            0,
            hwnd,
            ptr::null(),
        );
        DestroyMenu(hsub);
        DestroyMenu(hmenu);

        if cmd > 0 && shared.ctrl.handle_menu_action(cmd) {
            update_nid(hwnd, NIM_MODIFY, shared);
        }
    }

    unsafe extern "system" fn tray_wnd_proc(
        hwnd: HWND,
        msg_id: UINT,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let shared = WIN_TRAY_STATE
            .lock()
            .ok()
            .and_then(|g| g.clone());

        if let Some(shared) = shared {
            if msg_id == WM_TRAY {
                if lparam == WM_RBUTTONUP || lparam == WM_LBUTTONUP {
                    show_menu(hwnd, &shared);
                    return 0;
                }
                if lparam == NIN_BALLOONUSERCLICK {
                    let open_star = shared
                        .balloon_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take_star_click();
                    if open_star {
                        if let Some(ref f) = shared.ctrl.open_github_url {
                            f();
                        }
                    }
                    return 0;
                }
                if lparam == NIN_BALLOONTIMEOUT || lparam == NIN_BALLOONHIDE {
                    shared
                        .balloon_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .on_dismiss();
                    return 0;
                }
            }
            if msg_id == WM_REFRESH {
                update_nid(hwnd, NIM_MODIFY, &shared);
                return 0;
            }
            if msg_id == WM_NOTIFY {
                show_balloon(hwnd, &shared);
                return 0;
            }
            if msg_id == WM_QUERYENDSESSION {
                return 1;
            }
            if msg_id == WM_ENDSESSION {
                if wparam != 0 {
                    (shared.ctrl.request_quit)();
                }
                return 0;
            }
            if msg_id == WM_CLOSE {
                if !shared.stopping.load(Ordering::Acquire) {
                    (shared.ctrl.request_quit)();
                }
                DestroyWindow(hwnd);
                return 0;
            }
            if msg_id == WM_DESTROY {
                let mut nid: NOTIFYICONDATAW = mem::zeroed();
                nid.cb_size = mem::size_of::<NOTIFYICONDATAW>() as DWORD;
                nid.h_wnd = hwnd;
                nid.u_id = 1;
                Shell_NotifyIconW(NIM_DELETE, &nid);
                PostQuitMessage(0);
                return 0;
            }
        }
        DefWindowProcW(hwnd, msg_id, wparam, lparam)
    }

    pub struct WindowsSystemTray {
        shared: Arc<WinTrayShared>,
        hwnd: Arc<AtomicUsize>,
        thread: Option<thread::JoinHandle<()>>,
    }

    impl WindowsSystemTray {
        pub fn new(ctrl: Arc<TrayController>) -> Self {
            Self {
                shared: Arc::new(WinTrayShared {
                    ctrl,
                    stopping: AtomicBool::new(false),
                    pending_notification: Mutex::new(None),
                    balloon_state: Mutex::new(BalloonClickState::default()),
                    hicon_active: AtomicUsize::new(0),
                    hicon_paused: AtomicUsize::new(0),
                }),
                hwnd: Arc::new(AtomicUsize::new(0)),
                thread: None,
            }
        }
    }

    impl TrayBackend for WindowsSystemTray {
        fn start(&mut self) -> bool {
            let ready = Arc::new((Mutex::new((false, false)), Condvar::new()));
            let ready_bg = Arc::clone(&ready);
            let shared_bg = Arc::clone(&self.shared);
            let hwnd_bg = Arc::clone(&self.hwnd);

            {
                let mut slot = WIN_TRAY_STATE.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(Arc::clone(&self.shared));
            }

            let handle = thread::Builder::new()
                .name("retype-win-tray".into())
                .spawn(move || unsafe {
                    let hicon_active = make_hicon(true);
                    let hicon_paused = make_hicon(false);
                    shared_bg
                        .hicon_active
                        .store(hicon_active as usize, Ordering::Release);
                    shared_bg
                        .hicon_paused
                        .store(hicon_paused as usize, Ordering::Release);

                    let hinst = GetModuleHandleW(ptr::null());
                    let cls_w = to_wide(&format!("RetypeTrayWnd_{}", std::process::id()));
                    let title_w = to_wide("retype");
                    let wc = WNDCLASSEXW {
                        cb_size: mem::size_of::<WNDCLASSEXW>() as UINT,
                        style: 0,
                        lpfn_wnd_proc: tray_wnd_proc,
                        cb_cls_extra: 0,
                        cb_wnd_extra: 0,
                        h_instance: hinst,
                        h_icon: ptr::null_mut(),
                        h_cursor: ptr::null_mut(),
                        hbr_background: ptr::null_mut(),
                        lpsz_menu_name: ptr::null(),
                        lpsz_class_name: cls_w.as_ptr(),
                        h_icon_sm: ptr::null_mut(),
                    };
                    RegisterClassExW(&wc);

                    let hwnd = CreateWindowExW(
                        0,
                        cls_w.as_ptr(),
                        title_w.as_ptr(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        hinst,
                        ptr::null_mut(),
                    );
                    if hwnd.is_null() {
                        let (lock, cv) = &*ready_bg;
                        *lock.lock().unwrap_or_else(|e| e.into_inner()) = (true, false);
                        cv.notify_all();
                        return;
                    }
                    hwnd_bg.store(hwnd as usize, Ordering::Release);
                    update_nid(hwnd, NIM_ADD, &shared_bg);

                    {
                        let (lock, cv) = &*ready_bg;
                        *lock.lock().unwrap_or_else(|e| e.into_inner()) = (true, true);
                        cv.notify_all();
                    }

                    let mut msg: MSG = mem::zeroed();
                    while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }

                    hwnd_bg.store(0, Ordering::Release);
                    if !hicon_active.is_null() {
                        DestroyIcon(hicon_active);
                    }
                    if !hicon_paused.is_null() {
                        DestroyIcon(hicon_paused);
                    }
                })
                .ok();

            self.thread = handle;
            let (lock, cv) = &*ready;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (guard, _) = cv
                .wait_timeout_while(guard, Duration::from_secs(2), |st| !st.0)
                .unwrap_or_else(|e| e.into_inner());
            guard.1
        }

        fn refresh(&mut self) {
            let h = self.hwnd.load(Ordering::Acquire) as HWND;
            if !h.is_null() {
                unsafe {
                    PostMessageW(h, WM_REFRESH, 0, 0);
                }
            }
        }

        fn show_notification(&mut self, title: &str, message: &str) -> bool {
            let h = self.hwnd.load(Ordering::Acquire) as HWND;
            if h.is_null() {
                return false;
            }
            {
                let mut slot = self
                    .shared
                    .pending_notification
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                *slot = Some((title.to_string(), message.to_string()));
            }
            unsafe {
                PostMessageW(h, WM_NOTIFY, 0, 0);
            }
            true
        }

        fn pump(&mut self) {}

        fn stop(&mut self) {
            self.shared.stopping.store(true, Ordering::Release);
            let h = self.hwnd.load(Ordering::Acquire) as HWND;
            if !h.is_null() {
                unsafe {
                    PostMessageW(h, WM_CLOSE, 0, 0);
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            if let Ok(mut slot) = WIN_TRAY_STATE.lock() {
                if let Some(ref cur) = *slot {
                    if Arc::ptr_eq(cur, &self.shared) {
                        *slot = None;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Cross-platform TrayHandle facade
// ============================================================================

#[cfg(target_os = "linux")]
pub use linux_tray::LinuxTray;

#[cfg(target_os = "macos")]
pub use mac_tray::MacMenuBarTray;

#[cfg(target_os = "windows")]
pub use win_tray::WindowsSystemTray;

/// Cross-platform handle wrapping the native OS tray icon backend.
pub struct TrayHandle {
    backend: Box<dyn TrayBackend>,
}

impl TrayHandle {
    /// Construct the native taskbar / menu bar tray icon for the current OS.
    pub fn new(ctrl: Arc<TrayController>) -> Self {
        #[cfg(target_os = "linux")]
        let backend: Box<dyn TrayBackend> = Box::new(linux_tray::LinuxTray::new(ctrl));

        #[cfg(target_os = "macos")]
        let backend: Box<dyn TrayBackend> = Box::new(mac_tray::MacMenuBarTray::new(ctrl));

        #[cfg(target_os = "windows")]
        let backend: Box<dyn TrayBackend> = Box::new(win_tray::WindowsSystemTray::new(ctrl));

        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        let backend: Box<dyn TrayBackend> = {
            let _ = ctrl;
            Box::new(NoopTray)
        };

        Self { backend }
    }

    /// Create a no-op tray handle (e.g., when `--no-tray` or `tray_enabled = false`).
    pub fn disabled() -> Self {
        Self {
            backend: Box::new(NoopTray),
        }
    }

    pub fn start(&mut self) -> bool {
        self.backend.start()
    }

    pub fn refresh(&mut self) {
        self.backend.refresh();
    }

    pub fn show_notification(&mut self, title: &str, message: &str) -> bool {
        self.backend.show_notification(title, message)
    }

    pub fn shake(&mut self) {
        self.backend.shake();
    }

    pub fn pump(&mut self) {
        self.backend.pump();
    }

    pub fn stop(&mut self) {
        self.backend.stop();
    }
}

impl Drop for TrayHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn mac_status_bar_title_is_language_neutral() {
        let mut st = TrayState::default();
        assert_eq!(mac_status_bar_title(&st), "⇄");
        st.enabled = false;
        let paused = mac_status_bar_title(&st);
        assert_eq!(paused, "‖ ⇄");
        assert!(!paused.contains('\u{23F8}'));
        st.needs_accessibility = true;
        assert_eq!(mac_status_bar_title(&st), "⇄ !");
        st.enabled = true;
        assert_eq!(mac_status_bar_title(&st), "⇄ !");
    }

    #[test]
    fn update_label_formatting() {
        let mut st = TrayState::default();
        assert_eq!(update_available_label(&st), "Update available ↗");
        st.latest_version = "0.3.0".to_string();
        assert_eq!(update_available_label(&st), "Update available (v0.3.0) ↗");
    }

    #[test]
    fn icon_rendering_and_conversions() {
        let active = render_icon_rgba(true, 24);
        let paused = render_icon_rgba(false, 24);
        assert_eq!(active.len(), 24 * 24 * 4);
        assert_eq!(paused.len(), 24 * 24 * 4);
        assert_ne!(active, paused);

        let argb = rgba_to_argb_network(&active);
        let bgra = rgba_to_bgra(&active);
        assert_eq!(argb.len(), active.len());
        assert_eq!(bgra.len(), active.len());
    }

    #[test]
    fn menu_includes_update_items() {
        let clicked_update = Arc::new(AtomicBool::new(false));
        let clicked_check = Arc::new(AtomicBool::new(false));
        let clicked_github = Arc::new(AtomicBool::new(false));
        let switching = Arc::new(AtomicBool::new(true));
        let sw = Arc::clone(&switching);
        let cu = Arc::clone(&clicked_update);
        let cc = Arc::clone(&clicked_check);
        let cg = Arc::clone(&clicked_github);

        let ctrl = TrayController {
            get_state: Arc::new(|| TrayState {
                update_available: true,
                latest_version: "1.2.3".to_string(),
                ..TrayState::default()
            }),
            set_enabled: Arc::new(|_| {}),
            set_layout_switching: Arc::new(move |v| sw.store(v, Ordering::SeqCst)),
            set_minor_typo_correction: Arc::new(|_| {}),
            set_toggle_hotkey: Arc::new(|_| {}),
            request_quit: Arc::new(|| {}),
            set_autostart: None,
            open_accessibility_settings: None,
            set_report_hotkey: None,
            set_auto_report_on_edit: None,
            open_update_url: Some(Arc::new(move || cu.store(true, Ordering::SeqCst))),
            check_for_updates: Some(Arc::new(move || cc.store(true, Ordering::SeqCst))),
            open_github_url: Some(Arc::new(move || cg.store(true, Ordering::SeqCst))),
        };

        let st = (ctrl.get_state)();
        let entries = build_menu_entries(&ctrl, &st);
        assert!(entries
            .iter()
            .any(|e| e.id == ID_UPDATE_AVAILABLE && e.label == "Update available (v1.2.3) ↗"));
        assert!(entries
            .iter()
            .any(|e| e.id == ID_CHECK_UPDATES && e.label == "Check for Updates…"));
        assert!(entries
            .iter()
            .any(|e| e.id == ID_STAR_GITHUB && e.label == "Star on GitHub"));

        assert!(entries.iter().any(|e| e.id == ID_LAYOUT_SWITCHING
            && e.label == "Auto-Switch Wrong Keyboard Layout"
            && e.checked == Some(true)));
        ctrl.handle_menu_action(ID_LAYOUT_SWITCHING);
        assert!(!switching.load(Ordering::SeqCst));

        ctrl.handle_menu_action(ID_UPDATE_AVAILABLE);
        ctrl.handle_menu_action(ID_CHECK_UPDATES);
        ctrl.handle_menu_action(ID_STAR_GITHUB);
        assert!(clicked_update.load(Ordering::SeqCst));
        assert!(clicked_check.load(Ordering::SeqCst));
        assert!(clicked_github.load(Ordering::SeqCst));
    }

    #[test]
    fn macos_notification_script_escapes_quotes_and_backslashes() {
        let script = format_macos_notification_script(
            r#"Retype "Test""#,
            r#"Retype is already running in \menu bar (⇄)."#,
        );
        assert_eq!(
            script,
            r#"display notification "Retype is already running in \\menu bar (⇄)." with title "Retype \"Test\"""#
        );
        #[cfg(not(target_os = "macos"))]
        assert!(!send_macos_notification("Retype", "Already running"));
    }

    #[test]
    fn menu_shows_dmg_autostart_hint_when_running_from_dmg() {
        let ctrl = TrayController {
            get_state: Arc::new(TrayState::default),
            set_enabled: Arc::new(|_| {}),
            set_layout_switching: Arc::new(|_| {}),
            set_minor_typo_correction: Arc::new(|_| {}),
            set_toggle_hotkey: Arc::new(|_| {}),
            request_quit: Arc::new(|| {}),
            set_autostart: None,
            open_accessibility_settings: None,
            set_report_hotkey: None,
            set_auto_report_on_edit: None,
            open_update_url: None,
            check_for_updates: None,
            open_github_url: None,
        };

        let st = TrayState {
            autostart_supported: false,
            running_from_dmg: true,
            ..TrayState::default()
        };
        let entries = build_menu_entries(&ctrl, &st);
        let hint = entries
            .iter()
            .find(|e| e.id == ID_AUTOSTART_HINT)
            .expect("expected DMG autostart hint entry");
        assert_eq!(
            hint.label,
            "Move Retype.app to Applications for Start at Login"
        );
        assert!(!hint.enabled);
        assert_eq!(hint.checked, None);
        assert!(!entries.iter().any(|e| e.id == ID_AUTOSTART));
        assert_ne!(ID_AUTOSTART_HINT, ID_STATUS);
        assert_ne!(ID_AUTOSTART_HINT, ID_AUTOSTART);
        assert!(!ctrl.handle_menu_action(ID_AUTOSTART_HINT));

        // Non-DMG install without autostart omits the DMG hint.
        let non_dmg = TrayState {
            autostart_supported: false,
            running_from_dmg: false,
            ..TrayState::default()
        };
        let non_dmg_entries = build_menu_entries(&ctrl, &non_dmg);
        assert!(!non_dmg_entries.iter().any(|e| e.id == ID_AUTOSTART_HINT));
    }

    #[test]
    fn menu_shows_accessibility_upgrade_hint_right_below_open_settings() {
        let ctrl = TrayController {
            get_state: Arc::new(TrayState::default),
            set_enabled: Arc::new(|_| {}),
            set_layout_switching: Arc::new(|_| {}),
            set_minor_typo_correction: Arc::new(|_| {}),
            set_toggle_hotkey: Arc::new(|_| {}),
            request_quit: Arc::new(|| {}),
            set_autostart: None,
            open_accessibility_settings: Some(Arc::new(|| {})),
            set_report_hotkey: None,
            set_auto_report_on_edit: None,
            open_update_url: None,
            check_for_updates: None,
            open_github_url: None,
        };

        let st = TrayState {
            needs_accessibility: true,
            ..TrayState::default()
        };
        let entries = build_menu_entries(&ctrl, &st);
        let open_idx = entries
            .iter()
            .position(|e| e.id == ID_OPEN_ACCESSIBILITY)
            .expect("expected Open Accessibility Settings item");
        let hint = &entries[open_idx + 1];
        assert_eq!(hint.id, ID_ACCESSIBILITY_HINT);
        assert_eq!(
            hint.label,
            "After an update, toggle Retype off & on in Accessibility"
        );
        assert!(!hint.enabled);
        assert_eq!(hint.checked, None);
        assert_ne!(ID_ACCESSIBILITY_HINT, ID_STATUS);
        assert_ne!(ID_ACCESSIBILITY_HINT, ID_OPEN_ACCESSIBILITY);
        assert_ne!(ID_ACCESSIBILITY_HINT, ID_AUTOSTART_HINT);
        assert!(!ctrl.handle_menu_action(ID_ACCESSIBILITY_HINT));
    }

    #[test]
    fn quick_undo_tray_hint_formats_per_platform_and_is_read_only() {
        assert_eq!(compact_hotkey_label("double_ralt", true), "Right Option ×2");
        assert_eq!(compact_hotkey_label("double_ralt", false), "Right Alt ×2");
        assert_eq!(compact_hotkey_label("double_rshift", false), "Right Shift ×2");
        assert_eq!(compact_hotkey_label("scrolllock", false), "Scroll Lock");
        assert_eq!(compact_hotkey_label("none", false), "Disabled");

        let ctrl = TrayController {
            get_state: Arc::new(TrayState::default),
            set_enabled: Arc::new(|_| {}),
            set_layout_switching: Arc::new(|_| {}),
            set_minor_typo_correction: Arc::new(|_| {}),
            set_toggle_hotkey: Arc::new(|_| {}),
            request_quit: Arc::new(|| {}),
            set_autostart: None,
            open_accessibility_settings: None,
            set_report_hotkey: None,
            set_auto_report_on_edit: None,
            open_update_url: None,
            check_for_updates: None,
            open_github_url: None,
        };
        let st = TrayState::default();
        let entries = build_menu_entries(&ctrl, &st);
        let hk_idx = entries
            .iter()
            .position(|e| e.id == ID_HOTKEY_MENU)
            .expect("expected Toggle Key menu item");
        let undo = &entries[hk_idx + 1];
        assert_eq!(undo.id, ID_UNDO_HINT);
        assert!(!undo.enabled);
        assert_eq!(undo.checked, None);
        assert_eq!(
            undo.label,
            if cfg!(target_os = "macos") {
                "Quick Undo: Right Option ×2"
            } else {
                "Quick Undo: Right Alt ×2"
            }
        );
        assert!(!ctrl.handle_menu_action(ID_UNDO_HINT));
    }

    #[test]
    fn windows_balloon_click_only_triggers_for_star_milestone_toast() {
        let mut st = BalloonClickState::default();
        assert!(!st.take_star_click());

        // Non-milestone toasts (reports, errors, updates) never open GitHub on click.
        st.on_show("Report saved locally.");
        assert!(!st.take_star_click());
        st.on_show("Could not check for updates.");
        assert!(!st.take_star_click());

        // Milestone star toast triggers once on click, then resets.
        st.on_show(crate::config::STAR_HINT_MESSAGE);
        assert!(st.take_star_click());
        assert!(!st.take_star_click());

        // Timeout / hide clears the active milestone flag.
        st.on_show(crate::config::STAR_HINT_MESSAGE);
        st.on_dismiss();
        assert!(!st.take_star_click());

        // A subsequent non-milestone toast supersedes the milestone flag.
        st.on_show(crate::config::STAR_HINT_MESSAGE);
        st.on_show("Auto-report on edit: ON");
        assert!(!st.take_star_click());
    }
}
