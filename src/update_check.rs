//! Anonymous, read-only version update checker.
//!
//! Fetches a small static JSON manifest (`https://retype.uriv.me/version.json`)
//! and compares the advertised version locally against `crate::config::VERSION`.
//! No current version, OS, machine ID, or user data is sent in the request.

use serde::{Deserialize, Serialize};
use std::env;
use std::io::Read;
#[cfg(not(target_os = "windows"))]
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::config::VERSION;

pub const DEFAULT_VERSION_URL: &str = "https://retype.uriv.me/version.json";
pub const DEFAULT_DOWNLOAD_URL: &str = "https://github.com/uriva/retype/releases/latest";
pub const GITHUB_REPO_URL: &str = "https://github.com/uriva/retype";
pub const VERSION_URL_ENV_VAR: &str = "RETYPE_VERSION_URL";
pub const NO_UPDATE_CHECK_ENV_VAR: &str = "RETYPE_NO_UPDATE_CHECK";

pub const UPDATE_CHECK_INTERVAL_S: f64 = 24.0 * 60.0 * 60.0;
pub const UPDATE_CHECK_STARTUP_DELAY_S: f64 = 30.0;
pub const UPDATE_CHECK_TIMEOUT_S: f64 = 5.0;
pub const MAX_MANIFEST_BYTES: usize = 16_384;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub ok: bool,
    pub current_version: String,
    pub latest_version: String,
    pub download_url: String,
    pub notes: String,
    pub update_available: bool,
    pub error: String,
}

impl UpdateCheckResult {
    fn err(current_version: String, error: impl Into<String>) -> Self {
        Self {
            ok: false,
            current_version,
            latest_version: String::new(),
            download_url: DEFAULT_DOWNLOAD_URL.to_string(),
            notes: String::new(),
            update_available: false,
            error: error.into(),
        }
    }
}

/// Parse a semantic version string (e.g. `"0.2.5"` or `"v0.2.5-beta"`) into a comparable integer tuple.
/// Accepts 2 to 4 dot-separated numeric components, optional leading `v`/`V`, and optional `-`/`+` suffix.
pub fn parse_version(version_str: &str) -> Option<Vec<u64>> {
    let trimmed = version_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rest = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let core = match rest.find(['-', '+']) {
        Some(idx) => &rest[..idx],
        None => rest,
    };
    let parts: Vec<&str> = core.split('.').collect();
    if !(2..=4).contains(&parts.len()) {
        return None;
    }
    let mut nums = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        nums.push(part.parse::<u64>().ok()?);
    }
    Some(nums)
}

/// Return a clean numeric version string without a leading `'v'`, or `""` if invalid.
pub fn normalize_version(version_str: &str) -> String {
    match parse_version(version_str) {
        Some(parts) => parts
            .into_iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join("."),
        None => String::new(),
    }
}

/// Return `true` iff `latest` is strictly newer than `current` (defaults to `VERSION`).
pub fn is_newer_version(latest: &str, current: Option<&str>) -> bool {
    let cur_str = current.unwrap_or(VERSION);
    let (Some(cur_t), Some(lat_t)) = (parse_version(cur_str), parse_version(latest)) else {
        return false;
    };
    let max_len = cur_t.len().max(lat_t.len());
    for i in 0..max_len {
        let c = cur_t.get(i).copied().unwrap_or(0);
        let l = lat_t.get(i).copied().unwrap_or(0);
        if l != c {
            return l > c;
        }
    }
    false
}

/// Return `true` if `RETYPE_NO_UPDATE_CHECK` is set to a truthy value.
pub fn is_update_check_disabled_by_env() -> bool {
    let raw = env::var(NO_UPDATE_CHECK_ENV_VAR)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    matches!(raw.as_str(), "1" | "true" | "yes" | "on")
}

/// Validate that `url` uses HTTPS (with a non-empty host), or HTTP on localhost when allowed.
pub fn is_allowed_url(url: &str, allow_localhost_http: bool) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let Some(scheme_end) = trimmed.find("://") else {
        return false;
    };
    let scheme = trimmed[..scheme_end].to_ascii_lowercase();
    let after_scheme = &trimmed[scheme_end + 3..];
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    if authority.is_empty() {
        return false;
    }
    // Strip optional userinfo@
    let host_port = match authority.rfind('@') {
        Some(idx) => &authority[idx + 1..],
        None => authority,
    };
    if host_port.is_empty() {
        return false;
    }
    let host = if host_port.starts_with('[') {
        match host_port.find(']') {
            Some(end) => &host_port[1..end],
            None => return false,
        }
    } else {
        match host_port.rfind(':') {
            Some(colon) => &host_port[..colon],
            None => host_port,
        }
    };
    if host.is_empty() {
        return false;
    }
    if scheme == "https" {
        return true;
    }
    if allow_localhost_http && scheme == "http" {
        let h = host.to_ascii_lowercase();
        return matches!(h.as_str(), "localhost" | "127.0.0.1" | "::1");
    }
    false
}

/// Resolve the update manifest URL from an explicit override, `RETYPE_VERSION_URL`, or default.
pub fn resolve_version_url(url: Option<&str>) -> String {
    if let Some(u) = url {
        let t = u.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Ok(env_u) = env::var(VERSION_URL_ENV_VAR) {
        let t = env_u.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    DEFAULT_VERSION_URL.to_string()
}

/// Fetch the static version manifest anonymously and compare locally.
pub fn fetch_latest_version(
    url: Option<&str>,
    timeout_s: f64,
    current_version: Option<&str>,
) -> UpdateCheckResult {
    let cur_raw = current_version.unwrap_or(VERSION);
    let cur_norm = normalize_version(cur_raw);
    let cur = if cur_norm.is_empty() {
        VERSION.to_string()
    } else {
        cur_norm
    };

    let target = resolve_version_url(url);
    if !is_allowed_url(&target, true) {
        return UpdateCheckResult::err(cur, "Invalid update manifest URL");
    }

    let timeout = Duration::from_secs_f64(timeout_s.max(0.1));
    let agent = ureq::AgentBuilder::new().timeout(timeout).build();

    let resp = agent
        .get(&target)
        .set("Accept", "application/json")
        // Deliberately generic — never send current version, OS, or user identifiers.
        .set("User-Agent", "retype")
        .call();

    let raw_bytes = match resp {
        Ok(r) => {
            let mut buf = Vec::new();
            let mut reader = r.into_reader().take(MAX_MANIFEST_BYTES as u64);
            if let Err(e) = reader.read_to_end(&mut buf) {
                return UpdateCheckResult::err(cur, e.to_string());
            }
            buf
        }
        Err(ureq::Error::Status(code, _)) => {
            return UpdateCheckResult::err(cur, format!("HTTP {code}"));
        }
        Err(ureq::Error::Transport(t)) => {
            return UpdateCheckResult::err(cur, t.to_string());
        }
    };

    let text = String::from_utf8_lossy(&raw_bytes);
    let val: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => return UpdateCheckResult::err(cur, "Invalid JSON in update manifest"),
    };

    let Some(obj) = val.as_object() else {
        return UpdateCheckResult::err(cur, "Malformed update manifest");
    };

    let latest_raw = obj
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let latest = normalize_version(latest_raw);
    if latest.is_empty() {
        return UpdateCheckResult::err(cur, "Missing or invalid version in manifest");
    }

    let raw_url = obj
        .get("url")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let download_url = if is_allowed_url(raw_url, false) {
        raw_url.to_string()
    } else {
        DEFAULT_DOWNLOAD_URL.to_string()
    };

    let notes = obj
        .get("notes")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim()
        .to_string();

    let update_available = is_newer_version(&latest, Some(&cur));
    UpdateCheckResult {
        ok: true,
        current_version: cur,
        latest_version: latest,
        download_url,
        notes,
        update_available,
        error: String::new(),
    }
}

fn current_platform_str() -> &'static str {
    if cfg!(target_os = "windows") {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else {
        "linux"
    }
}

/// Build a concise desktop notification message for an available update.
pub fn format_update_toast(
    latest_version: &str,
    current_version: Option<&str>,
    frozen: Option<bool>,
    platform_str: Option<&str>,
) -> String {
    let latest_norm = normalize_version(latest_version);
    let latest = if latest_norm.is_empty() {
        latest_version.trim()
    } else {
        &latest_norm
    };
    let cur_raw = current_version.unwrap_or(VERSION);
    let cur_norm = normalize_version(cur_raw);
    let cur = if cur_norm.is_empty() {
        VERSION
    } else {
        &cur_norm
    };
    let is_pkg = frozen.unwrap_or(false);
    let plat = platform_str.unwrap_or(current_platform_str());
    if is_pkg {
        format!("Retype v{latest} is available (you have v{cur}). Click the tray icon to download.")
    } else if plat == "linux" {
        format!("Retype v{latest} is available (you have v{cur}). Run 'retype update' to upgrade.")
    } else {
        format!(
            "Retype v{latest} is available (you have v{cur}). Click the tray icon to download the latest release."
        )
    }
}

/// Build a single-line CLI update hint for `retype status`.
pub fn format_update_cli_hint(
    latest_version: &str,
    current_version: Option<&str>,
    frozen: Option<bool>,
    platform_str: Option<&str>,
    download_url: Option<&str>,
) -> String {
    let latest_norm = normalize_version(latest_version);
    let latest = if latest_norm.is_empty() {
        latest_version.trim()
    } else {
        &latest_norm
    };
    let cur_raw = current_version.unwrap_or(VERSION);
    let cur_norm = normalize_version(cur_raw);
    let cur = if cur_norm.is_empty() {
        VERSION
    } else {
        &cur_norm
    };
    let is_pkg = frozen.unwrap_or(false);
    let plat = platform_str.unwrap_or(current_platform_str());
    let url = download_url.unwrap_or(DEFAULT_DOWNLOAD_URL);
    if is_pkg || plat != "linux" {
        format!("v{cur} -> v{latest} (download: {url})")
    } else {
        format!("v{cur} -> v{latest} (run 'retype update')")
    }
}

#[cfg(target_os = "windows")]
fn open_url_windows(target: &str) -> bool {
    use std::ffi::c_void;
    use std::ptr;

    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: *mut c_void,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> *mut c_void;
    }

    const SW_SHOWNORMAL: i32 = 1;
    let op: Vec<u16> = "open\0".encode_utf16().collect();
    let file: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
    // ShellExecuteW returns a value > 32 on success.
    let rc = unsafe {
        ShellExecuteW(
            ptr::null_mut(),
            op.as_ptr(),
            file.as_ptr(),
            ptr::null(),
            ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    (rc as usize) > 32
}

/// Open the validated HTTPS release/download URL in the user's default browser.
pub fn open_download_url(url: Option<&str>) -> bool {
    let candidate = url.unwrap_or_default().trim();
    let target = if is_allowed_url(candidate, false) {
        candidate
    } else {
        DEFAULT_DOWNLOAD_URL
    };

    #[cfg(target_os = "windows")]
    {
        open_url_windows(target)
    }

    #[cfg(not(target_os = "windows"))]
    {
        #[cfg(target_os = "macos")]
        let mut cmd = {
            let mut c = Command::new("open");
            c.arg(target);
            c
        };

        #[cfg(not(target_os = "macos"))]
        let mut cmd = {
            let mut c = Command::new("xdg-open");
            c.arg(target);
            c
        };

        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn test_parse_and_normalize_version() {
        assert_eq!(parse_version("0.2.5"), Some(vec![0, 2, 5]));
        assert_eq!(parse_version(" v1.2.3-rc1 "), Some(vec![1, 2, 3]));
        assert_eq!(parse_version("V2.0+build42"), Some(vec![2, 0]));
        assert_eq!(parse_version("1.2.3.4"), Some(vec![1, 2, 3, 4]));
        assert_eq!(parse_version("1"), None);
        assert_eq!(parse_version("1.2.3.4.5"), None);
        assert_eq!(parse_version("abc"), None);
        assert_eq!(normalize_version("v0.3.0"), "0.3.0");
        assert_eq!(normalize_version("invalid"), "");
    }

    #[test]
    fn test_is_newer_version() {
        assert!(is_newer_version("0.2.6", Some("0.2.5")));
        assert!(is_newer_version("0.3", Some("0.2.9")));
        assert!(is_newer_version("0.2.5.1", Some("0.2.5")));
        assert!(!is_newer_version("0.2.5", Some("0.2.5")));
        assert!(!is_newer_version("0.2.5.0", Some("0.2.5")));
        assert!(!is_newer_version("0.2.4", Some("0.2.5")));
        assert!(!is_newer_version("bad", Some("0.2.5")));
    }

    #[test]
    fn test_is_allowed_url() {
        assert!(is_allowed_url("https://retype.uriv.me/version.json", false));
        assert!(!is_allowed_url("http://retype.uriv.me/version.json", false));
        assert!(!is_allowed_url("http://retype.uriv.me/version.json", true));
        assert!(is_allowed_url("http://127.0.0.1:8080/version.json", true));
        assert!(is_allowed_url("http://localhost:9000/v.json", true));
        assert!(is_allowed_url("http://[::1]:8080/v.json", true));
        assert!(!is_allowed_url("http://127.0.0.1:8080/version.json", false));
        assert!(!is_allowed_url("file:///etc/passwd", true));
        assert!(!is_allowed_url("https://", false));
        assert!(!is_allowed_url("https://retype.uriv.me/\0evil", false));
        assert!(!is_allowed_url("https://retype.uriv.me/\x1b[31m", false));
    }

    #[test]
    fn test_format_helpers() {
        assert_eq!(
            format_update_toast("v0.3.0", Some("0.2.5"), Some(false), Some("linux")),
            "Retype v0.3.0 is available (you have v0.2.5). Run 'retype update' to upgrade."
        );
        assert_eq!(
            format_update_toast("0.3.0", Some("0.2.5"), Some(false), Some("win32")),
            "Retype v0.3.0 is available (you have v0.2.5). Click the tray icon to download the latest release."
        );
        assert_eq!(
            format_update_toast("0.3.0", Some("0.2.5"), Some(true), Some("darwin")),
            "Retype v0.3.0 is available (you have v0.2.5). Click the tray icon to download."
        );
        assert_eq!(
            format_update_cli_hint("0.3.0", Some("0.2.5"), Some(false), Some("linux"), None),
            "v0.2.5 -> v0.3.0 (run 'retype update')"
        );
        assert_eq!(
            format_update_cli_hint("0.3.0", Some("0.2.5"), Some(false), Some("win32"), None),
            format!("v0.2.5 -> v0.3.0 (download: {DEFAULT_DOWNLOAD_URL})")
        );
        assert_eq!(
            format_update_cli_hint(
                "0.3.0",
                Some("0.2.5"),
                Some(true),
                Some("darwin"),
                Some("https://example.com/dl")
            ),
            "v0.2.5 -> v0.3.0 (download: https://example.com/dl)"
        );
    }

    #[test]
    fn test_fetch_latest_version_local_http() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(&req_buf[..n]).to_string();
            let body =
                r#"{"version":"0.9.0","url":"https://retype.uriv.me/dl","notes":"Bug fixes"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            req_text
        });

        let url = format!("http://{addr}/version.json");
        let res = fetch_latest_version(Some(&url), 2.0, Some("0.2.5"));
        let req_text = handle.join().unwrap();

        assert!(res.ok, "unexpected error: {}", res.error);
        assert_eq!(res.current_version, "0.2.5");
        assert_eq!(res.latest_version, "0.9.0");
        assert_eq!(res.download_url, "https://retype.uriv.me/dl");
        assert_eq!(res.notes, "Bug fixes");
        assert!(res.update_available);
        assert!(
            req_text
                .lines()
                .any(|l| l.eq_ignore_ascii_case("user-agent: retype")),
            "expected generic User-Agent header, got:\n{req_text}"
        );
    }

    #[test]
    fn test_fetch_rejects_disallowed_url() {
        let res = fetch_latest_version(Some("http://example.com/version.json"), 1.0, Some("0.2.5"));
        assert!(!res.ok);
        assert_eq!(res.error, "Invalid update manifest URL");
    }
}
