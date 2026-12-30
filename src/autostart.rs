//! Cross-platform Start-at-Login management (zero external dependencies).
//!
//! - Linux: systemd user service (`retype.service`) when installed, else `~/.config/autostart/retype.desktop`
//! - macOS: `~/Library/LaunchAgents/me.uriv.retype.plist`
//! - Windows: `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` (value `"Retype"`)

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// `reg.exe` without a console window flash on Windows.
#[cfg(target_os = "windows")]
fn reg_command() -> Command {
    use std::os::windows::process::CommandExt;
    let mut cmd = Command::new("reg");
    cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    cmd
}

pub const MAC_LAUNCH_AGENT_LABEL: &str = "me.uriv.retype";
pub const WIN_RUN_SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
pub const WIN_RUN_VALUE: &str = "Retype";
pub const LINUX_SYSTEMD_UNIT: &str = "retype.service";

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Return the argv used to start Retype at login.
pub fn launch_command() -> Vec<String> {
    let exe = env::current_exe()
        .ok()
        .map(|p| resolve_launch_exe_with(&p, |path| fs::canonicalize(path), |cand| cand.is_file()))
        .unwrap_or_else(|| "retype".to_string());
    vec![exe, "run".to_string()]
}

/// Split a Windows or Unix path into byte ranges of non-empty path segments.
fn path_segments(path: &str) -> Vec<(usize, usize)> {
    let mut segs = Vec::new();
    let bytes = path.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b'\\' || bytes[i] == b'/') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i] != b'\\' && bytes[i] != b'/' {
            i += 1;
        }
        if start < i {
            segs.push((start, i));
        }
    }
    segs
}

/// Return `true` when `path` points inside a Scoop `current` junction
/// (e.g. `C:\Users\alice\scoop\apps\retype\current\retype.exe`).
fn is_scoop_current_path(path: &str) -> bool {
    let plain = without_verbatim_prefix(path);
    let segs = path_segments(&plain);
    let seg = |idx: usize| &plain[segs[idx].0..segs[idx].1];
    for i in 0..segs.len() {
        if i + 4 < segs.len()
            && seg(i).eq_ignore_ascii_case("scoop")
            && seg(i + 1).eq_ignore_ascii_case("apps")
            && seg(i + 3).eq_ignore_ascii_case("current")
        {
            return true;
        }
        if i + 3 < segs.len()
            && seg(i).eq_ignore_ascii_case("apps")
            && seg(i + 1).eq_ignore_ascii_case("retype")
            && seg(i + 2).eq_ignore_ascii_case("current")
        {
            return true;
        }
    }
    false
}

/// If `path` points to a versioned Scoop install dir (e.g. `...\scoop\apps\retype\0.3.29\retype.exe`),
/// return the corresponding `...\current\retype.exe` path while preserving separators and drive prefix.
fn scoop_current_sibling(path: &str) -> Option<String> {
    let plain = without_verbatim_prefix(path);
    let segs = path_segments(&plain);
    let seg = |idx: usize| &plain[segs[idx].0..segs[idx].1];
    for i in 0..segs.len() {
        let ver_idx = if i + 4 < segs.len()
            && seg(i).eq_ignore_ascii_case("scoop")
            && seg(i + 1).eq_ignore_ascii_case("apps")
        {
            Some(i + 3)
        } else if i + 3 < segs.len()
            && seg(i).eq_ignore_ascii_case("apps")
            && seg(i + 1).eq_ignore_ascii_case("retype")
        {
            Some(i + 2)
        } else {
            None
        };
        if let Some(idx) = ver_idx {
            if !seg(idx).eq_ignore_ascii_case("current") {
                let (start, end) = segs[idx];
                return Some(format!("{}current{}", &plain[..start], &plain[end..]));
            }
        }
    }
    None
}

/// Resolve an executable path for Start-at-Login entries without dereferencing
/// Scoop's `current` junction (which would otherwise break autostart after `scoop update`).
fn resolve_launch_exe_with<FCanon, FExists>(
    exe: &Path,
    canonicalize: FCanon,
    exists: FExists,
) -> String
where
    FCanon: FnOnce(&Path) -> io::Result<PathBuf>,
    FExists: FnOnce(&Path) -> bool,
{
    let raw = without_verbatim_prefix(&exe.to_string_lossy());
    if is_scoop_current_path(&raw) {
        return raw;
    }
    if let Some(current) = scoop_current_sibling(&raw) {
        if exists(Path::new(&current)) {
            return current;
        }
    }
    let resolved = canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    without_verbatim_prefix(&resolved.to_string_lossy())
}

/// `canonicalize` returns `\\?\C:\...` on Windows. Write the plain form into login entries.
fn without_verbatim_prefix(path: &str) -> String {
    if let Some(rest) = path.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = path.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        path.to_string()
    }
}

pub fn mac_launch_agent_path(home: Option<&Path>) -> PathBuf {
    let base = home.map(PathBuf::from).unwrap_or_else(home_dir);
    base.join("Library")
        .join("LaunchAgents")
        .join(format!("{MAC_LAUNCH_AGENT_LABEL}.plist"))
}

pub fn linux_autostart_desktop_path(config_home: Option<&Path>) -> PathBuf {
    let base = match config_home {
        Some(p) => p.to_path_buf(),
        None => env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join(".config")),
    };
    base.join("autostart").join("retype.desktop")
}

fn find_in_path(binary: &str) -> bool {
    let Some(paths) = env::var_os("PATH") else {
        return false;
    };
    for dir in env::split_paths(&paths) {
        let cand = dir.join(binary);
        if cand.is_file() {
            return true;
        }
    }
    false
}

pub fn has_linux_systemd_unit(home: Option<&Path>) -> bool {
    if !find_in_path("systemctl") {
        return false;
    }
    let base = home.map(PathBuf::from).unwrap_or_else(home_dir);
    let candidates = [
        PathBuf::from("/usr/lib/systemd/user").join(LINUX_SYSTEMD_UNIT),
        PathBuf::from("/lib/systemd/user").join(LINUX_SYSTEMD_UNIT),
        PathBuf::from("/etc/systemd/user").join(LINUX_SYSTEMD_UNIT),
        base.join(".config")
            .join("systemd")
            .join("user")
            .join(LINUX_SYSTEMD_UNIT),
    ];
    candidates.iter().any(|p| p.is_file())
}

fn quote_cmd(args: &[String]) -> String {
    args.iter()
        .map(|part| {
            if part.contains(' ') {
                format!("\"{part}\"")
            } else {
                part.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render a macOS LaunchAgent XML property list.
pub fn render_macos_plist(label: &str, program_args: &[String]) -> String {
    let mut args_xml = String::new();
    for arg in program_args {
        args_xml.push_str(&format!("        <string>{}</string>\n", xml_escape(arg)));
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
         \t<key>Label</key>\n\
         \t<string>{}</string>\n\
         \t<key>ProgramArguments</key>\n\
         \t<array>\n\
         {}\
         \t</array>\n\
         \t<key>RunAtLoad</key>\n\
         \t<true/>\n\
         \t<key>KeepAlive</key>\n\
         \t<false/>\n\
         \t<key>ProcessType</key>\n\
         \t<string>Interactive</string>\n\
         </dict>\n\
         </plist>\n",
        xml_escape(label),
        args_xml
    )
}

/// Render a Freedesktop XDG autostart `.desktop` entry for Linux.
pub fn render_linux_desktop_entry(cmd_args: &[String]) -> String {
    let cmd = quote_cmd(cmd_args);
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=Retype\n\
         Comment=Local desktop autocorrect and automatic keyboard layout switcher\n\
         Exec={cmd}\n\
         Icon=retype\n\
         Terminal=false\n\
         X-GNOME-Autostart-enabled=true\n"
    )
}

pub fn set_macos_launch_agent_at(
    enabled: bool,
    plist_path: &Path,
    program_args: &[String],
) -> io::Result<()> {
    if enabled {
        if let Some(parent) = plist_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let xml = render_macos_plist(MAC_LAUNCH_AGENT_LABEL, program_args);
        fs::write(plist_path, xml)?;
    } else if plist_path.exists() {
        fs::remove_file(plist_path)?;
    }
    Ok(())
}

pub fn set_linux_desktop_autostart_at(
    enabled: bool,
    desktop_path: &Path,
    cmd_args: &[String],
) -> io::Result<()> {
    if enabled {
        if let Some(parent) = desktop_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let content = render_linux_desktop_entry(cmd_args);
        fs::write(desktop_path, content)?;
    } else if desktop_path.exists() {
        fs::remove_file(desktop_path)?;
    }
    Ok(())
}

/// Return `true` when `path` is inside a mounted macOS DMG volume (`/Volumes/...`)
/// or an App Translocation sandbox (`.../AppTranslocation/...`).
pub fn is_path_in_dmg_or_translocated(path: &Path) -> bool {
    if path.starts_with("/Volumes/") {
        return true;
    }
    path.components()
        .any(|c| c.as_os_str() == "AppTranslocation")
}

/// Return `true` on macOS when the current executable is running from a mounted DMG
/// volume (`/Volumes/...`) or Gatekeeper App Translocation path. Always `false` elsewhere.
pub fn is_running_from_dmg() -> bool {
    #[cfg(target_os = "macos")]
    {
        if let Ok(exe) = env::current_exe() {
            if is_path_in_dmg_or_translocated(&exe) {
                return true;
            }
            if let Ok(canon) = fs::canonicalize(&exe) {
                if is_path_in_dmg_or_translocated(&canon) {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Return `true` if Start-at-Login is supported on this platform and install location.
pub fn is_autostart_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        // Avoid writing a LaunchAgent pointing into a transient mounted DMG or translocated app.
        !is_running_from_dmg()
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        true
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        false
    }
}

/// Inspect whether Start-at-Login is currently enabled.
pub fn is_autostart_enabled() -> bool {
    #[cfg(target_os = "macos")]
    {
        mac_launch_agent_path(None).is_file()
    }

    #[cfg(target_os = "windows")]
    {
        let key = format!("HKCU\\{WIN_RUN_SUBKEY}");
        reg_command()
            .args(["query", &key, "/v", WIN_RUN_VALUE])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[cfg(target_os = "linux")]
    {
        if has_linux_systemd_unit(None) {
            return Command::new("systemctl")
                .args(["--user", "is-enabled", LINUX_SYSTEMD_UNIT])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        }
        linux_autostart_desktop_path(None).is_file()
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        false
    }
}

/// Enable or disable Start-at-Login. Returns `true` on success.
pub fn set_autostart(enabled: bool) -> bool {
    if !is_autostart_supported() {
        return false;
    }

    #[cfg(target_os = "macos")]
    {
        let plist_path = mac_launch_agent_path(None);
        set_macos_launch_agent_at(enabled, &plist_path, &launch_command()).is_ok()
    }

    #[cfg(target_os = "windows")]
    {
        let key = format!("HKCU\\{WIN_RUN_SUBKEY}");
        if enabled {
            let cmd = quote_cmd(&launch_command());
            reg_command()
                .args([
                    "add",
                    &key,
                    "/v",
                    WIN_RUN_VALUE,
                    "/t",
                    "REG_SZ",
                    "/d",
                    &cmd,
                    "/f",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        } else {
            let _ = reg_command()
                .args(["delete", &key, "/v", WIN_RUN_VALUE, "/f"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            true
        }
    }

    #[cfg(target_os = "linux")]
    {
        if has_linux_systemd_unit(None) {
            let action = if enabled { "enable" } else { "disable" };
            return Command::new("systemctl")
                .args(["--user", action, LINUX_SYSTEMD_UNIT])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        }
        let desktop_path = linux_autostart_desktop_path(None);
        set_linux_desktop_autostart_at(enabled, &desktop_path, &launch_command()).is_ok()
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = enabled;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn login_entries_use_plain_windows_paths() {
        assert_eq!(
            without_verbatim_prefix(r"\\?\C:\Users\a\Retype.exe"),
            r"C:\Users\a\Retype.exe"
        );
        assert_eq!(
            without_verbatim_prefix(r"\\?\UNC\srv\share\r.exe"),
            r"\\srv\share\r.exe"
        );
        assert_eq!(
            without_verbatim_prefix("/usr/bin/retype"),
            "/usr/bin/retype"
        );
    }

    #[test]
    fn scoop_current_path_is_preserved_without_canonicalizing() {
        let cases = [
            (
                r"C:\Users\alice\scoop\apps\retype\current\retype.exe",
                r"C:\Users\alice\scoop\apps\retype\current\retype.exe",
            ),
            (
                r"\\?\C:\Users\Alice Smith\Scoop\Apps\Retype\Current\retype.exe",
                r"C:\Users\Alice Smith\Scoop\Apps\Retype\Current\retype.exe",
            ),
            (
                r"D:\mytools\apps\retype\current\retype.exe",
                r"D:\mytools\apps\retype\current\retype.exe",
            ),
            (
                "C:/Users/alice/scoop/apps/retype/current/retype.exe",
                "C:/Users/alice/scoop/apps/retype/current/retype.exe",
            ),
        ];

        for (input, expected) in cases {
            let resolved = resolve_launch_exe_with(
                Path::new(input),
                |_| panic!("canonicalize must not be called for Scoop current path {input}"),
                |_| false,
            );
            assert_eq!(resolved, expected);
        }
    }

    #[test]
    fn scoop_versioned_path_prefers_existing_current_junction() {
        let versioned = Path::new(r"C:\Users\alice\scoop\apps\retype\0.3.29\retype.exe");
        let upgraded = resolve_launch_exe_with(
            versioned,
            |_| panic!("canonicalize should not run when Scoop current junction exists"),
            |cand| cand == Path::new(r"C:\Users\alice\scoop\apps\retype\current\retype.exe"),
        );
        assert_eq!(
            upgraded,
            r"C:\Users\alice\scoop\apps\retype\current\retype.exe"
        );

        let fallback = resolve_launch_exe_with(
            versioned,
            |_| {
                Ok(PathBuf::from(
                    r"\\?\C:\Users\alice\scoop\apps\retype\0.3.29\retype.exe",
                ))
            },
            |_| false,
        );
        assert_eq!(
            fallback,
            r"C:\Users\alice\scoop\apps\retype\0.3.29\retype.exe"
        );
    }

    #[test]
    fn non_scoop_paths_still_canonicalize() {
        let inno = Path::new(r"C:\Users\alice\AppData\Local\Programs\Retype\retype.exe");
        let resolved_win = resolve_launch_exe_with(
            inno,
            |_| {
                Ok(PathBuf::from(
                    r"\\?\C:\Users\alice\AppData\Local\Programs\Retype\retype.exe",
                ))
            },
            |_| true,
        );
        assert_eq!(
            resolved_win,
            r"C:\Users\alice\AppData\Local\Programs\Retype\retype.exe"
        );

        let unix = Path::new("/usr/local/bin/retype");
        let resolved_unix =
            resolve_launch_exe_with(unix, |_| Ok(PathBuf::from("/opt/retype/retype")), |_| true);
        assert_eq!(resolved_unix, "/opt/retype/retype");
    }

    #[test]
    fn test_paths() {
        let fake_home = Path::new("/tmp/fakehome");
        assert_eq!(
            mac_launch_agent_path(Some(fake_home)),
            PathBuf::from("/tmp/fakehome/Library/LaunchAgents/me.uriv.retype.plist")
        );
        assert_eq!(
            linux_autostart_desktop_path(Some(Path::new("/tmp/xdg"))),
            PathBuf::from("/tmp/xdg/autostart/retype.desktop")
        );
    }

    #[test]
    fn test_render_macos_plist() {
        let xml = render_macos_plist(
            MAC_LAUNCH_AGENT_LABEL,
            &[
                "/Applications/Retype.app/Contents/MacOS/retype".into(),
                "run".into(),
            ],
        );
        assert!(xml.contains("<string>me.uriv.retype</string>"));
        assert!(xml.contains("<string>/Applications/Retype.app/Contents/MacOS/retype</string>"));
        assert!(xml.contains("<key>RunAtLoad</key>\n\t<true/>"));
        assert!(xml.contains("<string>Interactive</string>"));
    }

    #[test]
    fn test_render_linux_desktop_entry_quotes_spaces() {
        let content = render_linux_desktop_entry(&["/opt/my apps/retype".into(), "run".into()]);
        assert!(content.contains("[Desktop Entry]"));
        assert!(content.contains(
            "Comment=Local desktop autocorrect and automatic keyboard layout switcher\n"
        ));
        assert!(content.contains("Exec=\"/opt/my apps/retype\" run\n"));
        assert!(content.contains("X-GNOME-Autostart-enabled=true"));
    }

    #[test]
    fn test_linux_and_macos_file_lifecycle() {
        let dir = env::temp_dir().join(format!("retype_autostart_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let desktop = linux_autostart_desktop_path(Some(&dir));
        let args = vec!["/usr/local/bin/retype".to_string(), "run".to_string()];
        set_linux_desktop_autostart_at(true, &desktop, &args).unwrap();
        assert!(desktop.is_file());
        let txt = fs::read_to_string(&desktop).unwrap();
        assert!(txt.contains("Exec=/usr/local/bin/retype run"));
        set_linux_desktop_autostart_at(false, &desktop, &args).unwrap();
        assert!(!desktop.exists());

        let plist = mac_launch_agent_path(Some(&dir));
        set_macos_launch_agent_at(true, &plist, &args).unwrap();
        assert!(plist.is_file());
        set_macos_launch_agent_at(false, &plist, &args).unwrap();
        assert!(!plist.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dmg_and_app_translocation_paths_are_detected() {
        assert!(is_path_in_dmg_or_translocated(Path::new(
            "/Volumes/Retype/Retype.app/Contents/MacOS/retype"
        )));
        assert!(is_path_in_dmg_or_translocated(Path::new(
            "/Volumes/Retype 0.3.30/Retype.app/Contents/MacOS/retype"
        )));
        assert!(is_path_in_dmg_or_translocated(Path::new(
            "/private/var/folders/ab/cd/T/AppTranslocation/1234-5678/d/Retype.app/Contents/MacOS/retype"
        )));
        assert!(is_path_in_dmg_or_translocated(Path::new(
            "/var/folders/xx/yy/T/AppTranslocation/UUID/d/Retype.app/Contents/MacOS/retype"
        )));

        assert!(!is_path_in_dmg_or_translocated(Path::new(
            "/Applications/Retype.app/Contents/MacOS/retype"
        )));
        assert!(!is_path_in_dmg_or_translocated(Path::new(
            "/Users/alice/Applications/Retype.app/Contents/MacOS/retype"
        )));
        assert!(!is_path_in_dmg_or_translocated(Path::new(
            "/opt/homebrew/bin/retype"
        )));
        assert!(!is_path_in_dmg_or_translocated(Path::new(
            "/Users/alice/Volumes/Retype.app"
        )));
        assert!(!is_path_in_dmg_or_translocated(Path::new(
            "/Users/alice/NotAppTranslocation/Retype.app"
        )));

        #[cfg(not(target_os = "macos"))]
        assert!(!is_running_from_dmg());
    }
}
