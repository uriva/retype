//! Configuration, persistent ignore lists, and runtime paths.

use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn config_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    let base = env::var_os("APPDATA")
        .or_else(|| env::var_os("LOCALAPPDATA"))
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    #[cfg(not(target_os = "windows"))]
    let base = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."));
    let p = base.join("retype");
    let _ = fs::create_dir_all(&p);
    p
}

pub fn runtime_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    let p = env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
        .join("retype")
        .join("run");
    #[cfg(not(target_os = "windows"))]
    let p = env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let uid = unsafe { libc::getuid() };
            PathBuf::from(format!("/tmp/retype-{uid}"))
        });
    let _ = fs::create_dir_all(&p);
    p
}

pub fn control_socket_path() -> PathBuf {
    runtime_dir().join("retype.sock")
}

pub fn usage_state_path() -> PathBuf {
    config_dir().join("state.json")
}

fn is_models_dir(path: &Path) -> bool {
    path.join("char_lm_en.npz").is_file()
}

fn resolve_models_dir(env_override: Option<&Path>, exe_path: Option<&Path>) -> PathBuf {
    if let Some(pb) = env_override {
        if pb.is_dir() {
            return pb.to_path_buf();
        }
    }
    if let Some(exe) = exe_path {
        let resolved = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
        if let Some(exe_dir) = resolved.parent() {
            let direct = exe_dir.join("models");
            if is_models_dir(&direct) {
                return direct;
            }
            if let Some(parent) = exe_dir.parent() {
                // macOS app bundle: Retype.app/Contents/MacOS/Retype -> ../Resources/models
                let mac_resources = parent.join("Resources").join("models");
                if is_models_dir(&mac_resources) {
                    return mac_resources;
                }
                // FHS / Linux package prefix: <prefix>/bin/retype -> <prefix>/share/retype/models
                let fhs_share = parent.join("share").join("retype").join("models");
                if is_models_dir(&fhs_share) {
                    return fhs_share;
                }
            }
            for anc in exe_dir.ancestors().skip(1) {
                let cand = anc.join("models");
                if is_models_dir(&cand) {
                    return cand;
                }
            }
        }
    }
    let linux_pkg = PathBuf::from("/usr/share/retype/models");
    if is_models_dir(&linux_pkg) {
        return linux_pkg;
    }
    let cwd_cand = PathBuf::from("models");
    if is_models_dir(&cwd_cand) {
        return cwd_cand;
    }
    PathBuf::from("../models")
}

pub fn models_dir() -> PathBuf {
    let env_override = env::var_os("RETYPE_MODELS_DIR").map(PathBuf::from);
    let exe_path = env::current_exe().ok();
    resolve_models_dir(env_override.as_deref(), exe_path.as_deref())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub enabled: bool,
    pub layouts: Vec<String>,
    /// Replace words typed in the wrong keyboard layout and switch the OS layout.
    pub layout_switching: bool,
    pub min_word_length: usize,
    pub mid_word_switch: bool,
    pub idle_correction_ms: u64,
    /// Linux and macOS only.
    pub switch_on_shortcut: bool,
    pub minor_typo_correction: bool,
    pub toggle_hotkey: String,
    pub report_hotkey: String,
    pub undo_hotkey: String,
    pub auto_report_on_edit: bool,
    pub report_toast: bool,
    pub reporting_enabled: bool,
    pub report_endpoint: String,
    pub check_updates: bool,
    pub tray_enabled: bool,
    pub key_delay_ms: f64,
    pub pre_delete_settle_ms: f64,
    pub switch_settle_ms: f64,
    pub switch_timeout_ms: f64,
    /// Windows: also treat keys injected by other software as typing. Read at daemon start.
    pub accept_injected_keys: bool,
    pub verbose: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            layouts: vec!["us".to_string(), "il".to_string()],
            layout_switching: true,
            min_word_length: 2,
            mid_word_switch: true,
            idle_correction_ms: 350,
            switch_on_shortcut: true,
            minor_typo_correction: true,
            toggle_hotkey: "double_rshift".to_string(),
            report_hotkey: "double_rctrl".to_string(),
            undo_hotkey: "double_ralt".to_string(),
            auto_report_on_edit: false,
            report_toast: true,
            reporting_enabled: true,
            report_endpoint: String::new(),
            check_updates: false,
            tray_enabled: true,
            key_delay_ms: 3.5,
            pre_delete_settle_ms: 12.0,
            switch_settle_ms: 25.0,
            switch_timeout_ms: 300.0,
            accept_injected_keys: false,
            verbose: false,
        }
    }
}

impl Config {
    pub fn apply_setting(&mut self, command: &str) -> bool {
        let (cmd, arg) = command.split_once(' ').unwrap_or((command, ""));
        match cmd {
            "toggle" => self.enabled = !self.enabled,
            "pause" => self.enabled = false,
            "resume" => self.enabled = true,
            "hotkey" | "report_hotkey" | "undo_hotkey" => {
                if !crate::tray::TOGGLE_HOTKEY_OPTIONS
                    .iter()
                    .any(|(key, _)| *key == arg)
                {
                    return false;
                }
                match cmd {
                    "hotkey" => self.toggle_hotkey = arg.into(),
                    "report_hotkey" => self.report_hotkey = arg.into(),
                    _ => self.undo_hotkey = arg.into(),
                }
            }
            _ => {
                let value = match arg {
                    "on" | "1" | "true" => true,
                    "off" | "0" | "false" => false,
                    _ => return false,
                };
                match cmd {
                    "switching" => self.layout_switching = value,
                    "typos" => self.minor_typo_correction = value,
                    "updates" => self.check_updates = value,
                    "reporting" => self.reporting_enabled = value,
                    "auto_report_on_edit" => self.auto_report_on_edit = value,
                    _ => return false,
                }
            }
        }
        true
    }

    pub fn load() -> Self {
        let path = config_dir().join("config.json");
        match fs::read_to_string(&path) {
            Ok(txt) => serde_json::from_str(&txt).unwrap_or_default(),
            Err(_) => {
                let cfg = Self::default();
                let _ = cfg.save();
                cfg
            }
        }
    }

    pub fn save(&self) -> io::Result<()> {
        let path = config_dir().join("config.json");
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(path, format!("{txt}\n"))
    }
}

pub const STAR_HINT_THRESHOLD: u64 = 25;
pub const STAR_HINT_MESSAGE: &str = "Retype has fixed 25 typos & wrong layouts for you! Enjoying it? You can Star Retype on GitHub from the tray menu.";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageState {
    pub correction_count: u64,
    pub typo_count: u64,
    pub layout_count: u64,
    pub report_hint_shown: bool,
    #[serde(default)]
    pub star_hint_shown: bool,
    pub last_update_check_ts: f64,
    pub latest_known_version: String,
    pub latest_download_url: String,
    pub last_notified_version: String,
}

impl UsageState {
    /// Return `true` and mark `star_hint_shown` once `correction_count` reaches the
    /// 25-fix milestone, skipping if another hint toast fired on the same step.
    pub fn take_star_hint(&mut self, report_hint_fired_now: bool) -> bool {
        if report_hint_fired_now
            || self.star_hint_shown
            || self.correction_count < STAR_HINT_THRESHOLD
        {
            return false;
        }
        self.star_hint_shown = true;
        true
    }

    pub fn load(path: Option<&Path>) -> Self {
        let p = path.map(PathBuf::from).unwrap_or_else(usage_state_path);
        fs::read_to_string(p)
            .ok()
            .and_then(|txt| serde_json::from_str(&txt).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: Option<&Path>) -> io::Result<()> {
        let p = path.map(PathBuf::from).unwrap_or_else(usage_state_path);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = p.with_extension("json.tmp");
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(&tmp, format!("{txt}\n"))?;
        fs::rename(tmp, p)
    }
}

pub fn load_ignore_words() -> FxHashSet<String> {
    let path = config_dir().join("ignore.txt");
    let mut set = FxHashSet::default();
    if let Ok(txt) = fs::read_to_string(path) {
        for line in txt.lines() {
            let w = line.trim();
            if !w.is_empty() && !w.starts_with('#') {
                set.insert(w.to_lowercase());
            }
        }
    }
    set
}

pub fn add_ignore_word(word: &str) -> io::Result<()> {
    let w = word.trim().to_lowercase();
    if w.is_empty() {
        return Ok(());
    }
    let mut existing = load_ignore_words();
    if existing.contains(&w) {
        return Ok(());
    }
    existing.insert(w.clone());
    let path = config_dir().join("ignore.txt");
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{w}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_switching_toggles_without_touching_typo_fixes() {
        // Configs saved before this setting existed keep switching on.
        let mut cfg: Config = serde_json::from_str("{}").unwrap();
        assert!(cfg.layout_switching);
        assert!(cfg.apply_setting("switching off"));
        assert!(!cfg.layout_switching && cfg.minor_typo_correction && cfg.enabled);
        assert!(cfg.apply_setting("switching on"));
        assert!(cfg.layout_switching);
        assert!(!cfg.apply_setting("switching maybe"));
    }

    #[test]
    fn check_updates_defaults_to_false_and_respects_explicit_opt_in() {
        assert!(!Config::default().check_updates);

        let missing: Config = serde_json::from_str("{}").unwrap();
        assert!(!missing.check_updates);

        let explicit_true: Config = serde_json::from_str(r#"{"check_updates": true}"#).unwrap();
        assert!(explicit_true.check_updates);

        let explicit_false: Config = serde_json::from_str(r#"{"check_updates": false}"#).unwrap();
        assert!(!explicit_false.check_updates);

        let mut cfg = Config::default();
        assert!(cfg.apply_setting("updates on"));
        assert!(cfg.check_updates);
        assert!(cfg.apply_setting("updates off"));
        assert!(!cfg.check_updates);
        assert!(!cfg.apply_setting("updates maybe"));
        assert!(!cfg.check_updates);
    }

    #[test]
    fn apply_setting_handles_reporting_auto_report_and_hotkeys() {
        let mut cfg = Config::default();
        assert!(cfg.reporting_enabled);
        assert!(!cfg.auto_report_on_edit);

        assert!(cfg.apply_setting("reporting off"));
        assert!(!cfg.reporting_enabled);
        assert!(cfg.apply_setting("reporting on"));
        assert!(cfg.reporting_enabled);
        assert!(!cfg.apply_setting("reporting invalid"));

        assert!(cfg.apply_setting("auto_report_on_edit on"));
        assert!(cfg.auto_report_on_edit);
        assert!(cfg.apply_setting("auto_report_on_edit off"));
        assert!(!cfg.auto_report_on_edit);
        assert!(!cfg.apply_setting("auto_report_on_edit nope"));

        assert!(cfg.apply_setting("hotkey double_lshift"));
        assert_eq!(cfg.toggle_hotkey, "double_lshift");
        assert!(cfg.apply_setting("report_hotkey pause"));
        assert_eq!(cfg.report_hotkey, "pause");
        assert_eq!(cfg.undo_hotkey, "double_ralt");
        assert!(cfg.apply_setting("undo_hotkey scrolllock"));
        assert_eq!(cfg.undo_hotkey, "scrolllock");
        assert!(cfg.apply_setting("undo_hotkey none"));
        assert_eq!(cfg.undo_hotkey, "none");
        assert!(!cfg.apply_setting("hotkey bogus_key"));
        assert!(!cfg.apply_setting("report_hotkey bogus_key"));
        assert!(!cfg.apply_setting("undo_hotkey bogus_key"));

        let legacy: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy.undo_hotkey, "double_ralt");
    }

    #[test]
    fn resolve_models_dir_finds_app_bundle_and_fhs_layouts() {
        let root = env::temp_dir().join(format!("retype_models_dir_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        // macOS Retype.app/Contents/MacOS/Retype -> ../Resources/models
        let mac_bin = root
            .join("Retype.app")
            .join("Contents")
            .join("MacOS")
            .join("Retype");
        let mac_models = root
            .join("Retype.app")
            .join("Contents")
            .join("Resources")
            .join("models");
        fs::create_dir_all(mac_bin.parent().unwrap()).unwrap();
        fs::create_dir_all(&mac_models).unwrap();
        fs::write(&mac_bin, b"").unwrap();
        fs::write(mac_models.join("char_lm_en.npz"), b"x").unwrap();
        assert_eq!(
            fs::canonicalize(resolve_models_dir(None, Some(&mac_bin))).unwrap(),
            fs::canonicalize(&mac_models).unwrap()
        );

        // Linux FHS: <prefix>/bin/retype -> <prefix>/share/retype/models
        let fhs_bin = root.join("prefix").join("bin").join("retype");
        let fhs_models = root
            .join("prefix")
            .join("share")
            .join("retype")
            .join("models");
        fs::create_dir_all(fhs_bin.parent().unwrap()).unwrap();
        fs::create_dir_all(&fhs_models).unwrap();
        fs::write(&fhs_bin, b"").unwrap();
        fs::write(fhs_models.join("char_lm_en.npz"), b"x").unwrap();
        assert_eq!(
            fs::canonicalize(resolve_models_dir(None, Some(&fhs_bin))).unwrap(),
            fs::canonicalize(&fhs_models).unwrap()
        );

        // Env override wins when directory exists
        let custom = root.join("custom_models");
        fs::create_dir_all(&custom).unwrap();
        assert_eq!(
            fs::canonicalize(resolve_models_dir(Some(&custom), Some(&mac_bin))).unwrap(),
            fs::canonicalize(&custom).unwrap()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn usage_state_star_hint_defaults_and_triggers_once_at_threshold() {
        let legacy: UsageState =
            serde_json::from_str(r#"{"correction_count": 24, "report_hint_shown": true}"#).unwrap();
        assert!(!legacy.star_hint_shown);
        assert_eq!(legacy.correction_count, 24);
        assert!(legacy.report_hint_shown);

        let explicit: UsageState =
            serde_json::from_str(r#"{"correction_count": 40, "star_hint_shown": true}"#).unwrap();
        assert!(explicit.star_hint_shown);

        let mut st = legacy;
        assert!(!st.take_star_hint(false));
        assert!(!st.star_hint_shown);

        st.correction_count = STAR_HINT_THRESHOLD;
        // Skip without consuming if report_hint fired on the same correction/tick.
        assert!(!st.take_star_hint(true));
        assert!(!st.star_hint_shown);

        // Triggers once when no other hint fired.
        assert!(st.take_star_hint(false));
        assert!(st.star_hint_shown);

        // Never fires a second time.
        st.correction_count = 50;
        assert!(!st.take_star_hint(false));
    }
}
