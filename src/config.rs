//! Configuration, persistent ignore lists, and runtime paths (compatible with Python ~/.config/retype).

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

pub fn models_dir() -> PathBuf {
    if let Ok(p) = env::var("RETYPE_MODELS_DIR") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return pb;
        }
    }
    if let Ok(exe) = env::current_exe() {
        let resolved = fs::canonicalize(&exe).unwrap_or(exe);
        for anc in resolved.ancestors().skip(1) {
            let cand = anc.join("models");
            if cand.join("char_lm_en.npz").is_file() {
                return cand;
            }
        }
    }
    let cwd_cand = PathBuf::from("models");
    if cwd_cand.join("char_lm_en.npz").is_file() {
        return cwd_cand;
    }
    PathBuf::from("../models")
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
            auto_report_on_edit: false,
            report_toast: true,
            reporting_enabled: true,
            report_endpoint: String::new(),
            check_updates: true,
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
            "hotkey" | "report_hotkey" => {
                if !crate::tray::TOGGLE_HOTKEY_OPTIONS
                    .iter()
                    .any(|(key, _)| *key == arg)
                {
                    return false;
                }
                if cmd == "hotkey" {
                    self.toggle_hotkey = arg.into();
                } else {
                    self.report_hotkey = arg.into();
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageState {
    pub correction_count: u64,
    pub typo_count: u64,
    pub layout_count: u64,
    pub report_hint_shown: bool,
    pub last_update_check_ts: f64,
    pub latest_known_version: String,
    pub latest_download_url: String,
    pub last_notified_version: String,
}

impl UsageState {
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
    let mut f = fs::OpenOptions::new().create(true).append(true).open(path)?;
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
}
