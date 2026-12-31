//! CLI entrypoint for the Rust `retype` binary.

use std::collections::VecDeque;
use std::env;
use std::process::{Command, ExitCode};
use std::time::Instant;

use retype::config::{add_ignore_word, load_ignore_words, models_dir, Config, VERSION};
use retype::daemon::RetypeDaemon;
use retype::detector::{LanguageDetector, TypoDecision};
use retype::detector_switch::strip_outer_punct;
use retype::ipc::send_ipc;
use retype::keycodes::{render_keystrokes, string_to_keystrokes, KeyStroke, Layout};
use retype::reports::{format_report_summary_line, load_reports, reports_path};
use retype::tray::{send_macos_notification, toggle_hotkey_label, TOGGLE_HOTKEY_OPTIONS};
use retype::update_check::{fetch_latest_version, format_update_cli_hint, DEFAULT_DOWNLOAD_URL};

fn help_text() -> String {
    format!(
        "retype {VERSION}\n\
         \n\
         Usage:\n\
         \x20 retype [run]                     Run the background daemon (default with no args)\n\
         \x20 retype test <text>               Dry-run test layout detection and typo fixes offline\n\
         \x20 retype bench                     Benchmark startup, detection, and typo latency\n\
         \x20 retype status                    Show running daemon status\n\
         \x20 retype toggle|pause|resume       Control running daemon\n\
         \x20 retype switching on|off          Enable or disable automatic keyboard layout switching\n\
         \x20 retype typos on|off              Enable or disable minor typo fixes\n\
         \x20 retype updates on|off            Enable or disable periodic update checks (off by default)\n\
         \x20 retype reporting on|off          Enable or disable uploading PII-verified issue reports\n\
         \x20 retype hotkey [undo] [list|<id>] Show, list, or set toggle or Quick Undo hotkey\n\
         \x20 retype reports                   List saved local issue reports\n\
         \x20 retype update [--check]          Update retype (or check for updates without installing)\n\
         \x20 retype ignore <words...>         Never auto-switch or typo-fix given word(s)\n\
         \x20 retype start|stop|restart        Control systemd user service (Linux)\n\
         \x20 retype logs                      Follow systemd user service logs (Linux)\n\
         \x20 retype --help                    Print this help message\n\
         \x20 retype --version                 Print version"
    )
}

fn print_help() {
    println!("{}", help_text());
}

/// Returns `true` when the process should launch the background daemon:
/// explicit `run`, empty argv (GUI app-bundle / desktop-entry / Windows Start Menu launch),
/// or macOS LaunchServices `-psn_*` process serial number argument.
fn should_run_daemon(args: &[String]) -> bool {
    args.is_empty() || (args.len() == 1 && args[0].starts_with("-psn_")) || args[0] == "run"
}

/// On Windows, keep the console subsystem so CLI commands (`--version`, `test`, `status`)
/// preserve synchronous stdout/stderr in `cmd.exe`, PowerShell, and CI. When the daemon is
/// launched directly from Explorer, Start Menu, or Login autostart, Windows allocates a
/// fresh console owned solely by this process (`GetConsoleProcessList == 1`); hide that
/// window so Retype runs cleanly in the system tray while keeping stderr handles valid.
#[cfg(target_os = "windows")]
fn hide_sole_owner_windows_console() {
    use std::ffi::c_void;

    const SW_HIDE: i32 = 0;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(lpdw_process_list: *mut u32, dw_process_count: u32) -> u32;
        fn GetConsoleWindow() -> *mut c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        fn ShowWindow(h_wnd: *mut c_void, n_cmd_show: i32) -> i32;
    }

    unsafe {
        let mut pids = [0u32; 2];
        if GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1 {
            let hwnd = GetConsoleWindow();
            if !hwnd.is_null() {
                ShowWindow(hwnd, SW_HIDE);
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn hide_sole_owner_windows_console() {}

const ALREADY_RUNNING_MAC_NOTICE: &str = "Retype is already running in the menu bar (⇄).";

fn cmd_run() -> ExitCode {
    hide_sole_owner_windows_console();
    if send_ipc("status").is_some() {
        eprintln!("Error: Retype is already running");
        send_macos_notification("Retype", ALREADY_RUNNING_MAC_NOTICE);
        return ExitCode::FAILURE;
    }
    let cfg = Config::load();
    match RetypeDaemon::new(cfg).and_then(|mut d| d.run()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            if e.kind() == std::io::ErrorKind::AddrInUse {
                send_macos_notification("Retype", ALREADY_RUNNING_MAC_NOTICE);
            }
            ExitCode::FAILURE
        }
    }
}

fn parse_on_off(arg: &str) -> Option<bool> {
    match arg {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

fn cmd_bool_setting(cmd: &str, args: &[String], label: &str) -> ExitCode {
    let Some(arg) = (args.len() == 1).then(|| args[0].as_str()) else {
        eprintln!("Usage: retype {cmd} on|off");
        return ExitCode::FAILURE;
    };
    let Some(enabled) = parse_on_off(arg) else {
        eprintln!("Invalid value {arg:?}. Usage: retype {cmd} on|off");
        return ExitCode::FAILURE;
    };
    let command = format!("{cmd} {arg}");
    let mut cfg = Config::load();
    if !cfg.apply_setting(&command) {
        eprintln!("Usage: retype {cmd} on|off");
        return ExitCode::FAILURE;
    }
    let _ = cfg.save();
    let _ = send_ipc(&command);
    println!("{label}: {}", if enabled { "ON" } else { "OFF" });
    ExitCode::SUCCESS
}

fn run_hotkey_action(
    cfg: &mut Config,
    args: &[String],
) -> Result<(Vec<String>, Option<String>), String> {
    let (is_undo, rest) = match args {
        [first, tail @ ..] if first == "undo" => (true, tail),
        _ => (false, args),
    };
    let (setting_cmd, label_prefix, list_heading, current_id) = if is_undo {
        (
            "undo_hotkey",
            "Undo hotkey",
            "Available undo hotkeys:",
            cfg.undo_hotkey.clone(),
        )
    } else {
        (
            "hotkey",
            "Toggle hotkey",
            "Available toggle hotkeys:",
            cfg.toggle_hotkey.clone(),
        )
    };
    match rest {
        [] => {
            if is_undo {
                Ok((
                    vec![
                        format!(
                            "Undo hotkey: {} ({})",
                            cfg.undo_hotkey,
                            toggle_hotkey_label(&cfg.undo_hotkey)
                        ),
                        "Run 'retype hotkey undo list' to see all available hotkeys.".to_string(),
                    ],
                    None,
                ))
            } else {
                Ok((
                    vec![
                        format!(
                            "Toggle hotkey: {} ({})",
                            cfg.toggle_hotkey,
                            toggle_hotkey_label(&cfg.toggle_hotkey)
                        ),
                        format!(
                            "Undo hotkey:   {} ({})",
                            cfg.undo_hotkey,
                            toggle_hotkey_label(&cfg.undo_hotkey)
                        ),
                        "Run 'retype hotkey list' to see all available hotkeys (or 'retype hotkey undo <id>').".to_string(),
                    ],
                    None,
                ))
            }
        }
        [arg] if arg == "list" => {
            let mut lines = vec![list_heading.to_string()];
            for &(id, label) in TOGGLE_HOTKEY_OPTIONS {
                let marker = if id == current_id { "*" } else { " " };
                lines.push(format!(" {marker} {id:<15} {label}"));
            }
            Ok((lines, None))
        }
        [id] => {
            let command = format!("{setting_cmd} {id}");
            if !cfg.apply_setting(&command) {
                let valid: Vec<&str> = TOGGLE_HOTKEY_OPTIONS.iter().map(|&(k, _)| k).collect();
                return Err(format!(
                    "Unknown hotkey {id:?}. Valid options: {}",
                    valid.join(", ")
                ));
            }
            let updated = if is_undo {
                &cfg.undo_hotkey
            } else {
                &cfg.toggle_hotkey
            };
            Ok((
                vec![format!(
                    "{label_prefix}: {updated} ({})",
                    toggle_hotkey_label(updated)
                )],
                Some(command),
            ))
        }
        _ => Err("Usage: retype hotkey [undo] [list|<id>]".to_string()),
    }
}

fn cmd_hotkey(args: &[String]) -> ExitCode {
    let mut cfg = Config::load();
    match run_hotkey_action(&mut cfg, args) {
        Ok((lines, ipc_cmd)) => {
            if let Some(command) = ipc_cmd {
                let _ = cfg.save();
                let _ = send_ipc(&command);
            }
            for line in lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

fn context_word_count(prev_words: &[String], layout: Layout) -> usize {
    prev_words
        .iter()
        .rev()
        .take_while(|w| {
            let core = strip_outer_punct(w, layout);
            !core.is_empty()
                && match layout {
                    Layout::Us => core.chars().all(|c| c.is_ascii_alphabetic() || c == '\''),
                    Layout::Il => core
                        .chars()
                        .all(|c| ('\u{05d0}'..='\u{05ea}').contains(&c) || c == '"'),
                    Layout::Ru => core
                        .chars()
                        .all(|c| ('\u{0410}'..='\u{044f}').contains(&c) || matches!(c, 'Ё' | 'ё')),
                }
        })
        .count()
}

fn update_prev_word_entry(text: &str, layout: Layout) -> Option<(Vec<KeyStroke>, Layout)> {
    let last_tok = text.split_whitespace().last().unwrap_or(text);
    string_to_keystrokes(last_tok, layout).map(|k| (k, layout))
}

fn run_test_pipeline(
    det: &LanguageDetector,
    text: &str,
    layout_override: Option<Layout>,
    layouts: &[Layout],
    minor_typo_correction: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut prev_words: Vec<String> = Vec::new();
    let mut prev_word_entry: Option<(Vec<KeyStroke>, Layout)> = None;
    let mut prev_ambig_words: VecDeque<(Vec<KeyStroke>, Layout)> = VecDeque::with_capacity(3);

    for word in text.split_whitespace() {
        let layout = layout_override.unwrap_or_else(|| {
            if word.chars().any(|c| ('\u{05d0}'..='\u{05ea}').contains(&c)) {
                Layout::Il
            } else if word
                .chars()
                .any(|c| ('\u{0410}'..='\u{044f}').contains(&c) || matches!(c, 'Ё' | 'ё'))
            {
                Layout::Ru
            } else {
                Layout::Us
            }
        });
        let Some(keys) = string_to_keystrokes(word, layout) else {
            lines.push(format!(
                "  {word:?} [{}] -> (unmappable chars)",
                layout.as_str()
            ));
            prev_word_entry = None;
            prev_ambig_words.clear();
            continue;
        };
        let ctx_words = context_word_count(&prev_words, layout);

        // 1. Layout switch (+ retroactive prefix back-correction for up to 2 preceding words)
        if let Some(dec) = det.detect_switch(&keys, layout, layouts, ctx_words) {
            let mut back_fixed: Vec<(String, String)> = Vec::new();
            let mut following = dec.to_text.clone();
            for (idx_from_end, (pkeys, play)) in prev_ambig_words.iter().rev().enumerate() {
                if *play != dec.from_layout {
                    break;
                }
                let ctx_before = ctx_words.saturating_sub(idx_from_end + 1);
                let allow_typo = idx_from_end == 0;
                if let Some(fixed_keys) = det.back_correct_keys(
                    pkeys,
                    dec.from_layout,
                    dec.to_layout,
                    allow_typo,
                    ctx_before,
                    Some(&following),
                ) {
                    let orig = render_keystrokes(pkeys, dec.from_layout);
                    let fixed = render_keystrokes(&fixed_keys, dec.to_layout);
                    following = fixed.clone();
                    back_fixed.push((orig, fixed));
                } else {
                    break;
                }
            }
            back_fixed.reverse();

            if back_fixed.is_empty() {
                lines.push(format!(
                    "  {word:?} [{} -> {}] -> {:?} ({})",
                    dec.from_layout.as_str(),
                    dec.to_layout.as_str(),
                    dec.to_text,
                    dec.reason
                ));
            } else {
                for _ in 0..back_fixed.len() {
                    let _ = prev_words.pop();
                }
                let orig_prefix = back_fixed
                    .iter()
                    .map(|(o, _)| o.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let fixed_prefix = back_fixed
                    .iter()
                    .map(|(_, f)| f.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                for (_, f) in &back_fixed {
                    prev_words.push(f.clone());
                }
                lines.push(format!(
                    "  {word:?} [{} -> {}] -> {:?} ({}; back-corrected: {:?} -> {:?})",
                    dec.from_layout.as_str(),
                    dec.to_layout.as_str(),
                    dec.to_text,
                    dec.reason,
                    orig_prefix,
                    fixed_prefix
                ));
            }
            prev_ambig_words.clear();
            prev_word_entry = update_prev_word_entry(&dec.to_text, dec.to_layout);
            prev_words.push(dec.to_text);
            continue;
        }

        if minor_typo_correction {
            // 2. Space-shift, space-merge, and contextual real-word / lookahead typos
            if let Some((ref prev_keys, prev_lay)) = prev_word_entry {
                if prev_lay == layout {
                    let prev_ctx = &prev_words[..prev_words.len().saturating_sub(1)];
                    let space_pair = det
                        .suggest_space_shift_typo(prev_keys, &keys, layout, prev_ctx)
                        .or_else(|| {
                            let prev_txt = render_keystrokes(prev_keys, layout);
                            let cur_txt = render_keystrokes(&keys, layout);
                            det.suggest_space_merge(&prev_txt, &cur_txt, layout)
                                .map(|m| TypoDecision {
                                    layout,
                                    from_text: format!("{prev_txt} {cur_txt}"),
                                    to_text: m,
                                    kind: "space".to_string(),
                                    reason: "typo:space(merge)".to_string(),
                                })
                        });
                    if let Some(td) = space_pair {
                        lines.push(format!(
                            "  {:?} [{} typo:{}] -> {:?} ({})",
                            td.from_text,
                            layout.as_str(),
                            td.kind,
                            td.to_text,
                            td.reason
                        ));
                        let _ = prev_words.pop();
                        for tok in td.to_text.split_whitespace() {
                            prev_words.push(tok.to_string());
                        }
                        prev_word_entry = None;
                        prev_ambig_words.clear();
                        continue;
                    }

                    if let Some((td, replaces_prev)) =
                        det.suggest_context_typo(prev_keys, &keys, layout, prev_ctx)
                    {
                        lines.push(format!(
                            "  {:?} [{} typo:{}] -> {:?} ({})",
                            td.from_text,
                            layout.as_str(),
                            td.kind,
                            td.to_text,
                            td.reason
                        ));
                        prev_ambig_words.clear();
                        prev_word_entry = update_prev_word_entry(&td.to_text, layout);
                        if replaces_prev {
                            let _ = prev_words.pop();
                            for tok in td.to_text.split_whitespace() {
                                prev_words.push(tok.to_string());
                            }
                        } else {
                            prev_words.push(td.to_text);
                        }
                        continue;
                    }
                }
            }

            // 3. Standalone minor typo and missing-space split
            if let Some(td) = det
                .suggest_minor_typo(&keys, layout, &prev_words)
                .or_else(|| det.suggest_missing_space_typo_timed(&keys, layout, &prev_words, None))
            {
                lines.push(format!(
                    "  {word:?} [{} typo:{}] -> {:?} ({})",
                    layout.as_str(),
                    td.kind,
                    td.to_text,
                    td.reason
                ));
                prev_ambig_words.clear();
                prev_word_entry = update_prev_word_entry(&td.to_text, layout);
                for tok in td.to_text.split_whitespace() {
                    prev_words.push(tok.to_string());
                }
                continue;
            }
        }

        // 4. Keep word and update recent history
        lines.push(format!("  {word:?} [{}] -> KEEP", layout.as_str()));
        prev_word_entry = Some((keys.clone(), layout));
        if keys.len() <= 20 {
            if prev_ambig_words.len() >= 2 {
                prev_ambig_words.pop_front();
            }
            prev_ambig_words.push_back((keys, layout));
        } else {
            prev_ambig_words.clear();
        }
        prev_words.push(word.to_string());
    }

    lines
}

fn cmd_test(args: &[String]) -> ExitCode {
    let mut layout_override: Option<Layout> = None;
    let mut layouts_override: Option<Vec<Layout>> = None;
    let mut text_parts: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if (args[i] == "-l" || args[i] == "--layout") && i + 1 < args.len() {
            layout_override = Layout::from_code(&args[i + 1]);
            i += 2;
        } else if args[i] == "--layouts" && i + 1 < args.len() {
            layouts_override = Some(
                args[i + 1]
                    .split(',')
                    .filter_map(|s| Layout::from_code(s.trim()))
                    .collect(),
            );
            i += 2;
        } else {
            text_parts.push(&args[i]);
            i += 1;
        }
    }
    let text = text_parts.join(" ");
    let cfg = Config::load();
    let det = match LanguageDetector::load(&models_dir(), cfg.min_word_length, load_ignore_words())
    {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error loading models: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut layouts: Vec<Layout> = layouts_override.unwrap_or_else(|| {
        cfg.layouts
            .iter()
            .filter_map(|s| Layout::from_code(s))
            .collect()
    });
    let has_cyrillic = text
        .chars()
        .any(|c| ('\u{0410}'..='\u{044f}').contains(&c) || matches!(c, 'Ё' | 'ё'));
    if (layout_override == Some(Layout::Ru) || has_cyrillic)
        && det.has_ru()
        && !layouts.contains(&Layout::Ru)
    {
        layouts.push(Layout::Ru);
    }
    for line in run_test_pipeline(
        &det,
        &text,
        layout_override,
        &layouts,
        cfg.minor_typo_correction,
    ) {
        println!("{line}");
    }
    ExitCode::SUCCESS
}

fn cmd_bench() -> ExitCode {
    let t0 = Instant::now();
    let det = match LanguageDetector::load(&models_dir(), 2, load_ignore_words()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error loading models: {e}");
            return ExitCode::FAILURE;
        }
    };
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("init (incl. typo and prefix indexes): {init_ms:.1}ms");

    let words = [
        "hello",
        "definately",
        "characteristcs",
        "thortugh",
        "theagentmail",
        "prmopt2bot",
        "assitant",
        "supercalifragilistic",
        "https://example.com/foo_bar",
        "akuo",
        "tjkv",
    ];
    let layouts = [Layout::Us, Layout::Il];
    for w in words {
        let Some(ks) = string_to_keystrokes(w, Layout::Us) else {
            continue;
        };
        let ta = Instant::now();
        let d = det.detect(&ks, Layout::Us, &layouts);
        let d_ms = ta.elapsed().as_secs_f64() * 1000.0;

        let tb = Instant::now();
        let tp = det.suggest_minor_typo(&ks, Layout::Us, &[]);
        let t_ms = tb.elapsed().as_secs_f64() * 1000.0;

        let tc = Instant::now();
        let ms = det.suggest_missing_space_typo(&ks, Layout::Us);
        let s_ms = tc.elapsed().as_secs_f64() * 1000.0;

        let out = d
            .map(|x| format!("switch->{}", x.to_text))
            .or_else(|| tp.map(|x| format!("typo->{}", x.to_text)))
            .or_else(|| ms.map(|x| format!("space->{}", x.to_text)))
            .unwrap_or_else(|| "KEEP".to_string());
        println!("{w:28} detect={d_ms:6.2}ms  typo={t_ms:6.2}ms  space={s_ms:6.2}ms  ({out})");
    }

    // Realistic ContextGRULM latency benchmark with 6-word left context
    if let Some(ctx) = det.ctx(Layout::Us) {
        let prev6: Vec<String> = ["i", "still", "feel", "we", "are", "missing"]
            .into_iter()
            .map(String::from)
            .collect();
        let cands5: Vec<String> = ["opportunities", "opportunists", "opportunistic", "possibilities", "continuities"]
            .into_iter()
            .map(String::from)
            .collect();
        let next1 = vec!["where".to_string()];

        // Cold prefix (unique prefix not in cache)
        let prev_cold: Vec<String> = ["bench", "cold", "prefix", "we", "are", "missing"]
            .into_iter()
            .map(String::from)
            .collect();
        let t_cold = Instant::now();
        let _ = ctx.score_candidates_batch(&prev_cold, &cands5, &[]);
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

        // Warm prefix (5 candidates, 0 next)
        let _ = ctx.score_candidates_batch(&prev6, &cands5, &[]);
        let iters = 50;
        let t_warm = Instant::now();
        for _ in 0..iters {
            let _ = ctx.score_candidates_batch(&prev6, &cands5, &[]);
        }
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // Warm prefix (5 candidates + 1 lookahead word)
        let t_look = Instant::now();
        for _ in 0..iters {
            let _ = ctx.score_candidates_batch(&prev6, &cands5, &next1);
        }
        let look_ms = t_look.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        println!(
            "ContextGRULM (6 prev, 5 cands): cold={cold_ms:.2}ms  cached={warm_ms:.2}ms  cached+1next={look_ms:.2}ms"
        );
    }
    ExitCode::SUCCESS
}

fn cmd_status() -> ExitCode {
    let Some(resp) = send_ipc("status") else {
        println!("retype is NOT running.");
        return ExitCode::FAILURE;
    };
    let enabled = resp["enabled"].as_bool().unwrap_or(false);
    let check_updates = resp["check_updates"].as_bool().unwrap_or(false);
    println!(
        "Status:       {} (pid {}, uptime {}s)",
        if enabled { "ACTIVE" } else { "PAUSED" },
        resp["pid"],
        resp["uptime_s"]
    );
    println!(
        "Layout:       {}",
        resp["current_layout"].as_str().unwrap_or("?")
    );
    println!("Update check: {}", if check_updates { "ON" } else { "OFF" });
    if resp["update_available"].as_bool().unwrap_or(false) {
        if let Some(latest) = resp["latest_version"].as_str() {
            let hint = format_update_cli_hint(
                latest,
                resp["version"].as_str(),
                None,
                None,
                Some(
                    resp["latest_download_url"]
                        .as_str()
                        .unwrap_or(DEFAULT_DOWNLOAD_URL),
                ),
            );
            println!("Update:       AVAILABLE — {hint}");
        }
    }
    println!("Model:        {}", resp["model"].as_str().unwrap_or("?"));
    println!("This session: {}", resp["switch_count"]);
    println!(
        "All-time:     {} ({} typos, {} layout switches)",
        resp["correction_count"], resp["typo_count"], resp["layout_count"]
    );
    ExitCode::SUCCESS
}

#[cfg(target_os = "linux")]
fn cmd_update_linux_release() -> ExitCode {
    use std::io::Write;
    use std::process::Stdio;

    const INSTALLER_URL: &str = "https://retype.uriv.me/install.sh";

    let check = fetch_latest_version(None, 5.0, Some(VERSION));
    if check.ok && !check.update_available {
        println!("retype {VERSION} is already up to date.");
        return ExitCode::SUCCESS;
    }
    if check.ok && !check.latest_version.is_empty() {
        println!("Updating retype v{VERSION} -> v{}...", check.latest_version);
    }

    let script = match Command::new("curl").args(["-fsSL", INSTALLER_URL]).output() {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => out.stdout,
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!(
                "Failed to download installer from {INSTALLER_URL}: {}",
                err.trim()
            );
            eprintln!("Download manually from {DEFAULT_DOWNLOAD_URL}");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("Could not run curl ({err}). Download manually from {DEFAULT_DOWNLOAD_URL}");
            return ExitCode::FAILURE;
        }
    };

    let mut sh = Command::new("sh");
    sh.arg("-s");
    if check.ok && !check.latest_version.is_empty() {
        sh.args(["--", "--version", &check.latest_version]);
    }
    if env::var_os("RETYPE_INSTALL_DIR").is_none() {
        if let Ok(exe) = env::current_exe().and_then(std::fs::canonicalize) {
            if let Some(dir) = exe.parent() {
                if dir.join("models").is_dir() {
                    sh.env("RETYPE_INSTALL_DIR", dir);
                }
            }
        }
    }
    sh.stdin(Stdio::piped());

    let mut child = match sh.spawn() {
        Ok(c) => c,
        Err(err) => {
            eprintln!(
                "Could not start installer ({err}). Download manually from {DEFAULT_DOWNLOAD_URL}"
            );
            return ExitCode::FAILURE;
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(err) = stdin.write_all(&script) {
            eprintln!("Failed to feed installer script: {err}");
            return ExitCode::FAILURE;
        }
    }
    match child.wait() {
        Ok(status) if status.success() => ExitCode::SUCCESS,
        _ => {
            eprintln!("Installer failed. Download manually from {DEFAULT_DOWNLOAD_URL}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_update_check() -> ExitCode {
    let res = fetch_latest_version(None, 5.0, Some(VERSION));
    if !res.ok {
        eprintln!("Update check failed: {}", res.error);
        return ExitCode::FAILURE;
    }
    if res.update_available {
        let hint = format_update_cli_hint(
            &res.latest_version,
            Some(&res.current_version),
            None,
            None,
            Some(&res.download_url),
        );
        println!("Update available: {hint}");
        if !res.notes.is_empty() {
            println!("Notes: {}", res.notes);
        }
    } else {
        println!(
            "retype v{} is up to date (latest: v{}).",
            res.current_version, res.latest_version
        );
    }
    ExitCode::SUCCESS
}

fn cmd_update(args: &[String]) -> ExitCode {
    match args {
        [flag] if flag == "--check" => return cmd_update_check(),
        [] => {}
        _ => {
            eprintln!("Usage: retype update [--check]");
            return ExitCode::FAILURE;
        }
    }
    let repo = env::current_exe()
        .ok()
        .and_then(|p| std::fs::canonicalize(p).ok())
        .and_then(|p| {
            p.ancestors()
                .find(|a| a.join(".git").exists())
                .map(|a| a.to_path_buf())
        });
    let Some(repo_dir) = repo else {
        #[cfg(target_os = "linux")]
        {
            return cmd_update_linux_release();
        }
        #[cfg(not(target_os = "linux"))]
        {
            eprintln!("Download the latest installer from {DEFAULT_DOWNLOAD_URL}");
            return ExitCode::FAILURE;
        }
    };
    let pull = Command::new("git")
        .args(["-C", &repo_dir.to_string_lossy(), "pull", "--ff-only"])
        .status();
    if !matches!(pull, Ok(s) if s.success()) {
        eprintln!("git pull failed.");
        return ExitCode::FAILURE;
    }
    let build = Command::new("cargo")
        .args([
            "build",
            "--release",
            "--manifest-path",
            &repo_dir.join("Cargo.toml").to_string_lossy(),
        ])
        .status();
    if !matches!(build, Ok(s) if s.success()) {
        eprintln!("cargo build --release failed.");
        return ExitCode::FAILURE;
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("systemctl")
            .args(["--user", "restart", "retype.service"])
            .status();
    }
    println!("Updated retype successfully.");
    ExitCode::SUCCESS
}

fn cmd_systemd(action: &str) -> ExitCode {
    let status = if action == "logs" {
        Command::new("journalctl")
            .args(["--user", "-u", "retype.service", "-f"])
            .status()
    } else {
        Command::new("systemctl")
            .args(["--user", action, "retype.service"])
            .status()
    };
    match status {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if should_run_daemon(&args) {
        return cmd_run();
    }
    if matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("retype {VERSION}");
        return ExitCode::SUCCESS;
    }
    match args[0].as_str() {
        "test" => cmd_test(&args[1..]),
        "bench" => cmd_bench(),
        "status" => cmd_status(),
        "toggle" | "pause" | "resume" => {
            if let Some(resp) = send_ipc(&args[0]) {
                let active = resp["enabled"].as_bool().unwrap_or(false);
                println!("retype: {}", if active { "ACTIVE" } else { "PAUSED" });
                ExitCode::SUCCESS
            } else {
                eprintln!("retype daemon is not running.");
                ExitCode::FAILURE
            }
        }
        "switching" => cmd_bool_setting("switching", &args[1..], "Layout switching"),
        "typos" => cmd_bool_setting("typos", &args[1..], "Minor typo fixes"),
        "updates" => cmd_bool_setting("updates", &args[1..], "Periodic update check"),
        "reporting" => cmd_bool_setting("reporting", &args[1..], "Issue reporting upload"),
        "hotkey" => cmd_hotkey(&args[1..]),
        "reports" => {
            let items = load_reports(None);
            if items.is_empty() {
                println!("No saved reports in {}", reports_path().display());
            } else {
                println!(
                    "Saved reports ({}) in {}:",
                    items.len(),
                    reports_path().display()
                );
                for r in &items {
                    println!("{}", format_report_summary_line(r));
                }
            }
            ExitCode::SUCCESS
        }
        "ignore" if args.len() >= 2 => {
            for w in &args[1..] {
                let _ = add_ignore_word(w);
            }
            println!("Added to ignore list.");
            ExitCode::SUCCESS
        }
        "update" => cmd_update(&args[1..]),
        "start" | "stop" | "restart" | "logs" => cmd_systemd(&args[0]),
        other => {
            eprintln!("Unknown command: {other}");
            print_help();
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustc_hash::FxHashSet;

    #[test]
    fn should_run_daemon_handles_empty_and_macos_psn_args() {
        assert!(should_run_daemon(&[]));
        assert!(should_run_daemon(&["run".into()]));
        assert!(should_run_daemon(&["-psn_0_123456".into()]));
        assert!(!should_run_daemon(&["--help".into()]));
        assert!(!should_run_daemon(&["-h".into()]));
        assert!(!should_run_daemon(&["test".into(), "akuo".into()]));
    }

    #[test]
    fn parse_on_off_is_strict() {
        assert_eq!(parse_on_off("on"), Some(true));
        assert_eq!(parse_on_off("off"), Some(false));
        assert_eq!(parse_on_off("1"), None);
        assert_eq!(parse_on_off("true"), None);
        assert_eq!(parse_on_off("maybe"), None);
        assert_eq!(parse_on_off(""), None);
    }

    #[test]
    fn hotkey_cli_views_lists_and_sets_toggle_and_undo_hotkeys() {
        let help = help_text();
        assert!(help.contains("retype hotkey [undo] [list|<id>]"));
        assert!(help.contains("Quick Undo"));

        let mut cfg = Config::default();

        // Default `retype hotkey` shows both toggle and undo hotkeys.
        let (lines, ipc) = run_hotkey_action(&mut cfg, &[]).unwrap();
        assert!(ipc.is_none());
        assert!(lines.iter().any(|l| l.contains("Toggle hotkey: double_rshift")));
        assert!(lines.iter().any(|l| l.contains("Undo hotkey:") && l.contains("double_ralt")));

        // `retype hotkey list` keeps existing format with `*` on toggle_hotkey.
        let (lines, ipc) = run_hotkey_action(&mut cfg, &["list".into()]).unwrap();
        assert!(ipc.is_none());
        assert_eq!(lines[0], "Available toggle hotkeys:");
        assert!(lines.iter().any(|l| l.starts_with(" * double_rshift")));

        // `retype hotkey double_lshift` still updates toggle_hotkey.
        let (lines, ipc) = run_hotkey_action(&mut cfg, &["double_lshift".into()]).unwrap();
        assert_eq!(ipc.as_deref(), Some("hotkey double_lshift"));
        assert_eq!(cfg.toggle_hotkey, "double_lshift");
        assert_eq!(lines, ["Toggle hotkey: double_lshift (Double-tap Left Shift)"]);

        // `retype hotkey undo` shows current undo_hotkey.
        let (lines, ipc) = run_hotkey_action(&mut cfg, &["undo".into()]).unwrap();
        assert!(ipc.is_none());
        assert!(lines[0].contains("Undo hotkey: double_ralt"));

        // `retype hotkey undo list` marks active undo_hotkey.
        let (lines, ipc) = run_hotkey_action(&mut cfg, &["undo".into(), "list".into()]).unwrap();
        assert!(ipc.is_none());
        assert_eq!(lines[0], "Available undo hotkeys:");
        assert!(lines.iter().any(|l| l.starts_with(" * double_ralt")));

        // `retype hotkey undo scrolllock` updates undo_hotkey and returns IPC command.
        let (lines, ipc) =
            run_hotkey_action(&mut cfg, &["undo".into(), "scrolllock".into()]).unwrap();
        assert_eq!(ipc.as_deref(), Some("undo_hotkey scrolllock"));
        assert_eq!(cfg.undo_hotkey, "scrolllock");
        assert_eq!(lines, ["Undo hotkey: scrolllock (Scroll Lock)"]);

        // `retype hotkey undo none` disables Quick Undo.
        let (_, ipc) = run_hotkey_action(&mut cfg, &["undo".into(), "none".into()]).unwrap();
        assert_eq!(ipc.as_deref(), Some("undo_hotkey none"));
        assert_eq!(cfg.undo_hotkey, "none");

        // Invalid hotkey ID or extra args return errors.
        assert!(run_hotkey_action(&mut cfg, &["undo".into(), "bogus".into()]).is_err());
        assert!(run_hotkey_action(&mut cfg, &["undo".into(), "a".into(), "b".into()]).is_err());
    }

    #[test]
    fn run_test_pipeline_covers_full_detection_stages() {
        let det = LanguageDetector::load(&models_dir(), 2, FxHashSet::default()).unwrap();
        let layouts = [Layout::Us, Layout::Il];

        // Layout switch
        let sw = run_test_pipeline(&det, "akuo", None, &layouts, true);
        assert!(sw.iter().any(|l| l.contains("שלום")), "got {sw:?}");

        // Standalone typo
        let tp = run_test_pipeline(&det, "definately", None, &layouts, true);
        assert!(tp.iter().any(|l| l.contains("definitely")), "got {tp:?}");

        // Context typo (`where ware you` -> `are`)
        let ctx = run_test_pipeline(&det, "where ware you", None, &layouts, true);
        assert!(
            ctx.iter().any(|l| l.contains("where ware")
                || l.contains("\"are\"")
                || l.contains("are you")),
            "expected context typo fix, got {ctx:?}"
        );

        // Space-shift (`also ptal o nthe` -> `on the`)
        let ss = run_test_pipeline(&det, "also ptal o nthe", None, &layouts, true);
        assert!(
            ss.iter().any(|l| l.contains("on the")),
            "expected space-shift fix, got {ss:?}"
        );

        // Space-merge (`i f` -> `if`)
        let sm = run_test_pipeline(&det, "i f", None, &layouts, true);
        assert!(
            sm.iter().any(|l| l.contains("\"if\"")),
            "expected space-merge fix, got {sm:?}"
        );

        // Back-correction (`to t,v` -> `אתה` with back-corrected `to` -> `אם`)
        let bc = run_test_pipeline(&det, "to t,v", Some(Layout::Us), &layouts, true);
        assert!(
            bc.iter()
                .any(|l| l.contains("back-corrected") && l.contains("אם") && l.contains("אתה")),
            "expected back-correction, got {bc:?}"
        );
    }
}
