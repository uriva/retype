//! CLI entrypoint for the Rust `retype` binary.

use std::env;
use std::process::{Command, ExitCode};
use std::time::Instant;

use retype::config::{add_ignore_word, load_ignore_words, models_dir, Config, VERSION};
use retype::daemon::RetypeDaemon;
use retype::detector::LanguageDetector;
use retype::ipc::send_ipc;
use retype::keycodes::{string_to_keystrokes, Layout};
use retype::reports::{format_report_summary_line, load_reports, reports_path};
use retype::update_check::{format_update_cli_hint, DEFAULT_DOWNLOAD_URL};

fn print_help() {
    println!(
        "retype {VERSION}\n\
         \n\
         Usage:\n\
         \x20 retype run                 Run the background daemon in the foreground\n\
         \x20 retype test <text>         Dry-run test layout detection and typo fixes offline\n\
         \x20 retype bench               Benchmark startup, detection, and typo latency\n\
         \x20 retype status              Show running daemon status\n\
         \x20 retype toggle|pause|resume Control running daemon\n\
         \x20 retype switching on|off    Enable or disable Hebrew/English layout switching\n\
         \x20 retype typos on|off        Enable or disable minor typo fixes\n\
         \x20 retype updates on|off      Enable or disable periodic update checks\n\
         \x20 retype reports             List saved local issue reports\n\
         \x20 retype update              Pull latest from GitHub, rebuild, and restart\n\
         \x20 retype ignore <words...>   Never auto-switch or typo-fix given word(s)\n\
         \x20 retype start|stop|restart  Control systemd user service (Linux)\n\
         \x20 retype logs                Follow systemd user service logs (Linux)\n\
         \x20 retype --version           Print version"
    );
}

fn cmd_test(args: &[String]) -> ExitCode {
    let mut layout_override: Option<Layout> = None;
    let mut text_parts: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if (args[i] == "-l" || args[i] == "--layout") && i + 1 < args.len() {
            layout_override = Layout::from_code(&args[i + 1]);
            i += 2;
        } else {
            text_parts.push(&args[i]);
            i += 1;
        }
    }
    let text = text_parts.join(" ");
    let cfg = Config::load();
    let det = match LanguageDetector::load(&models_dir(), cfg.min_word_length, load_ignore_words()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error loading models: {e}");
            return ExitCode::FAILURE;
        }
    };
    let layouts: Vec<Layout> = cfg.layouts.iter().filter_map(|s| Layout::from_code(s)).collect();
    let mut prev_words: Vec<String> = Vec::new();

    for word in text.split_whitespace() {
        let layout = layout_override.unwrap_or_else(|| {
            if word.chars().any(|c| ('\u{05d0}'..='\u{05ea}').contains(&c)) {
                Layout::Il
            } else {
                Layout::Us
            }
        });
        let Some(keys) = string_to_keystrokes(word, layout) else {
            println!("  {word:?} [{}] -> (unmappable chars)", layout.as_str());
            continue;
        };
        let ctx_words = prev_words
            .iter()
            .rev()
            .take_while(|w| {
                let core = retype::detector_switch::strip_outer_punct(w, layout);
                !core.is_empty()
                    && match layout {
                        Layout::Us => core
                            .chars()
                            .all(|c| c.is_ascii_alphabetic() || c == '\''),
                        Layout::Il => core
                            .chars()
                            .all(|c| ('\u{05d0}'..='\u{05ea}').contains(&c) || c == '"'),
                    }
            })
            .count();
        if let Some(dec) = det.detect_switch(&keys, layout, &layouts, ctx_words) {
            println!(
                "  {word:?} [{} -> {}] -> {:?} ({})",
                dec.from_layout.as_str(),
                dec.to_layout.as_str(),
                dec.to_text,
                dec.reason
            );
            prev_words.push(dec.to_text);
            continue;
        }
        if cfg.minor_typo_correction {
            if let Some(td) = det
                .suggest_minor_typo(&keys, layout, &prev_words)
                .or_else(|| det.suggest_missing_space_typo(&keys, layout))
            {
                println!(
                    "  {word:?} [{} typo:{}] -> {:?} ({})",
                    layout.as_str(),
                    td.kind,
                    td.to_text,
                    td.reason
                );
                prev_words.push(td.to_text);
                continue;
            }
        }
        println!("  {word:?} [{}] -> KEEP", layout.as_str());
        prev_words.push(word.to_string());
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
    ExitCode::SUCCESS
}

fn cmd_status() -> ExitCode {
    let Some(resp) = send_ipc("status") else {
        println!("retype is NOT running.");
        return ExitCode::FAILURE;
    };
    let enabled = resp["enabled"].as_bool().unwrap_or(false);
    let check_updates = resp["check_updates"].as_bool().unwrap_or(true);
    println!(
        "Status:       {} (pid {}, uptime {}s)",
        if enabled { "ACTIVE" } else { "PAUSED" },
        resp["pid"],
        resp["uptime_s"]
    );
    println!("Layout:       {}", resp["current_layout"].as_str().unwrap_or("?"));
    println!("Update check: {}", if check_updates { "ON" } else { "OFF" });
    if resp["update_available"].as_bool().unwrap_or(false) {
        if let Some(latest) = resp["latest_version"].as_str() {
            let hint = format_update_cli_hint(
                latest,
                resp["version"].as_str(),
                None,
                None,
                Some(resp["latest_download_url"].as_str().unwrap_or(DEFAULT_DOWNLOAD_URL)),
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

fn cmd_update() -> ExitCode {
    let repo = env::current_exe()
        .ok()
        .and_then(|p| std::fs::canonicalize(p).ok())
        .and_then(|p| p.ancestors().find(|a| a.join(".git").exists()).map(|a| a.to_path_buf()));
    let Some(repo_dir) = repo else {
        eprintln!("Download the latest installer from {DEFAULT_DOWNLOAD_URL}");
        return ExitCode::FAILURE;
    };
    let pull = Command::new("git")
        .args(["-C", &repo_dir.to_string_lossy(), "pull", "--ff-only"])
        .status();
    if !matches!(pull, Ok(s) if s.success()) {
        eprintln!("git pull failed.");
        return ExitCode::FAILURE;
    }
    let build = Command::new("cargo")
        .args(["build", "--release", "--manifest-path", &repo_dir.join("Cargo.toml").to_string_lossy()])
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
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("retype {VERSION}");
        return ExitCode::SUCCESS;
    }
    match args[0].as_str() {
        "run" => {
            let cfg = Config::load();
            match RetypeDaemon::new(cfg).and_then(|mut d| d.run()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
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
        "switching" if args.len() >= 2 => {
            let command = format!("switching {}", args[1]);
            let mut cfg = Config::load();
            if !cfg.apply_setting(&command) {
                eprintln!("Usage: retype switching on|off");
                return ExitCode::FAILURE;
            }
            let _ = cfg.save();
            let _ = send_ipc(&command);
            println!(
                "Hebrew/English switching: {}",
                if cfg.layout_switching { "ON" } else { "OFF" }
            );
            ExitCode::SUCCESS
        }
        "typos" if args.len() >= 2 => {
            let mut cfg = Config::load();
            cfg.minor_typo_correction = args[1] == "on";
            let _ = cfg.save();
            let _ = send_ipc(&format!("typos {}", args[1]));
            println!("Minor typo fixes: {}", if cfg.minor_typo_correction { "ON" } else { "OFF" });
            ExitCode::SUCCESS
        }
        "updates" if args.len() >= 2 => {
            let mut cfg = Config::load();
            cfg.check_updates = args[1] == "on";
            let _ = cfg.save();
            let _ = send_ipc(&format!("updates {}", args[1]));
            println!("Periodic update check: {}", if cfg.check_updates { "ON" } else { "OFF" });
            ExitCode::SUCCESS
        }
        "reports" => {
            let items = load_reports(None);
            if items.is_empty() {
                println!("No saved reports in {}", reports_path().display());
            } else {
                println!("Saved reports ({}) in {}:", items.len(), reports_path().display());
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
        "update" => cmd_update(),
        "start" | "stop" | "restart" | "logs" => cmd_systemd(&args[0]),
        other => {
            eprintln!("Unknown command: {other}");
            print_help();
            ExitCode::from(2)
        }
    }
}
