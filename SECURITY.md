# Security & Privacy

`retype` runs as a local background keyboard utility, so you should be able to verify exactly what it sees, what it stores, and what it never sends anywhere.

## 1. 100% Offline Normal Typing (Zero Background Network Calls)

- **100% offline inference:** During normal typing, the native Rust daemon (`src/daemon.rs`), language detector and typo engine (`src/detector.rs`, `src/detector_switch.rs`, `src/detector_typo.rs`, `src/detector_space_ctx.rs`, `src/typo_model.rs`, `src/neural_lm.rs`, `src/context_lm.rs`, `src/wordfreq.rs`), and local model weights (`models/*.npz`, `models/wordfreq_*.bin.gz`) make **zero** HTTP, TCP, or UDP network calls.
- **No background telemetry, no analytics, no cloud fallback:** Nothing you type ever leaves your machine automatically.
- **Local-only IPC (`src/ipc.rs`):**
  - On **Linux and macOS**, the daemon binds a local `AF_UNIX` control socket with owner-only `0o600` permissions strictly for local CLI commands (`retype status`, `retype toggle`, `retype pause`, `retype resume`, `retype switching on|off`, `retype typos on|off`, `retype updates on|off`, `retype reporting on|off`, `retype hotkey ...`).
  - On **Windows**, the daemon exposes a local named pipe (`\\.\pipe\retype-*`) created with `PIPE_REJECT_REMOTE_CLIENTS` and an explicit owner + LocalSystem DACL (`D:P(A;;GA;;;OW)(A;;GA;;;SY)`).
- **Explicit user-triggered & opt-in network actions (zero background calls by default):**
  1. **An issue report** (`src/reports.rs`) via the report hotkey (default **Double-tap Right Ctrl**, or optional opt-in `auto_report_on_edit` which is disabled by default), only when `reporting_enabled` is enabled and only after strict local PII verification (`src/pii.rs`) passes (details below).
  2. **Anonymous read-only update check (manual by default, periodic checks opt-in)** (`src/update_check.rs`): Background update checks are **disabled by default** (`"check_updates": false`), so fresh installs make zero background network calls. `retype` only performs a single anonymous, read-only `GET https://retype.uriv.me/version.json` with a generic `User-Agent: retype` header when you explicitly click **Check for Updates…** in the tray, run `retype update --check`, or opt in to periodic 24-hour checks via `retype updates on` (which can be disabled again anytime with `retype updates off` or `RETYPE_NO_UPDATE_CHECK=1`). No current version, OS, machine ID, or typed text is sent.
  3. **Manual updates (`retype update` in `src/main.rs`):** Only when you explicitly invoke `retype update` — runs `git pull --ff-only` + `cargo build --release` in a source checkout, or fetches the official Linux release installer (`https://retype.uriv.me/install.sh`) on Linux release installs (on macOS and Windows it directs you to GitHub Releases).

## 2. In-Memory Ring Buffer & Explicit Hotkey Issue Reporting

- While running, `retype` keeps a short, rolling **in-memory** buffer (`FlightRecorder` in `src/reports.rs`: capped at 480 raw key events / 80 decisions / 60 seconds) strictly in RAM.
- **No typed text is written to disk** during normal typing. Local files under `~/.config/retype/` (Unix) or `%APPDATA%\retype\` (Windows) store only:
  - `config.json` — your settings (`src/config.rs`)
  - `ignore.txt` — words you explicitly added via `retype ignore`
  - `state.json` — local correction counters, one-time hint flag, and last update-check timestamp/version
- When **you explicitly trigger an issue report** (default **Double-tap Right Ctrl**):
  1. A full local snapshot is appended to `reports.jsonl` (with owner-only `0o600` permissions on Unix) for your own local inspection via `retype reports`.
  2. Before any upload is attempted, `retype` extracts only a **bounded sentence snippet** around the recent word/mistake (capped at 20 words / 240 chars, wire limit 500 chars) plus a concise summary of up to 5 recent detector decisions (capped at 320 chars, wire limit 600 chars), layout, OS, and app version — **never** the raw 60-second keystroke dump.
  3. A **strict local personal-info & secret verifier** (`src/pii.rs`, zero-regex, 100% offline, and re-run again inside `submit_report` as defense-in-depth) checks the snippet and decision summary and **refuses upload** (keeping the report local-only) if it detects emails, phone numbers (Israeli or international/NANP), credit card numbers (grouped or Luhn-valid), Israeli IDs, US SSNs, IPv4/IPv6 addresses, URLs with query/auth parameters or sensitive fragments, API keys/JWTs/private keys/secret assignments/hex secrets, user home paths, IBANs (MOD-97), or high-entropy password-like tokens.
  4. Only if local verification passes — and `reporting_enabled` is `true` — is that minimal JSON payload POSTed over HTTPS with a 5-second timeout in a background thread (`submit_report_async` in `src/reports.rs`) to `https://reports.retype.uriv.me/v1/report` (open-source in `report-worker/`).
  5. **Strictly private server-side screening & storage (never public):** The Cloudflare Worker (`report-worker/src/`) re-verifies PII (`pii.ts`), screens for prompt injection with `@uriv/chaff` (`screening.ts`), never stores raw IP addresses (rate limiting uses a salted daily SHA-256 hash), redacts any detected PII to `[REDACTED_PII]`, and stores safe reports **strictly privately inside Cloudflare D1** (`retype-reports`) for private triage. **User-submitted reports are never posted to public GitHub issues** or any public tracker, and regression tests added to this repository use only clean synthetic examples.
- **Disable uploads anytime:** Run `retype reporting off` (or set `"reporting_enabled": false` in `config.json`) to keep all explicit reports 100% local-only. You can also override the destination endpoint via `report_endpoint` in config or the `RETYPE_REPORT_URL` environment variable.

## 3. Honest Password-Field Behavior by OS

Because `retype` operates at the OS keyboard layer, password-field visibility depends on what each OS exposes:

- **macOS (`src/platform_mac.rs` — CoreGraphics `CGEventTap` + Carbon `TIS`):** Requires Accessibility permission (`AXIsProcessTrusted`) for Retype (or the terminal running it). Password fields are protected at two layers: macOS automatically enables **Secure Event Input** in system password fields and password managers (blocking `CGEventTap` from observing keystrokes), and as defense-in-depth `retype` explicitly checks Carbon `IsSecureEventInputEnabled()` in the event tap, key-injection paths (`CGEventPost`), and daemon loop — refusing to record or inject keystrokes, cancelling pending holds/delayed corrections, and clearing in-memory word and context buffers while Secure Event Input is active.
- **Linux (`src/linux_io.rs` — `evdev` + `uinput` pass-through):** Runs unprivileged via a `70-retype.rules` udev `uaccess` rule (no root daemon). Because `evdev` reads physical keyboard events below the display server, Linux does not signal when a password field is focused. `retype` leaves random strings, mixed digits/symbols, and code untouched, and you can pause instantly anytime with **Double-tap Right Shift** (or the tray icon).
- **Windows (`src/platform_win.rs` — Win32 `WH_KEYBOARD_LL` + `SendInput`):** Runs with standard user privileges (no admin required). Windows UIPI blocks low-level hooks from observing elevated/UAC windows, and injected keystrokes from password managers or text expanders are ignored by default (`accept_injected_keys: false`). Standard non-elevated password fields are visible to the hook; you can pause anytime with **Double-tap Right Shift** or the system tray icon.

## 4. Test Completely Offline Before Granting Permissions

You can test the local models before starting the daemon or granting any OS keyboard permissions (on macOS, `retype` is on `PATH` with Homebrew; if installed from the `.dmg`, run `/Applications/Retype.app/Contents/MacOS/Retype test "definately wroks teh akuo ,usv/"`):

```bash
retype test "definately wroks teh akuo ,usv/"
```

`retype test` runs the exact same local Rust `CharGRU-LM`, `ContextGRU-LM`, `TypoMLP`, and `wordfreq` detection pipeline on the words you pass on the command line, with zero keyboard hooks active and zero network access.

## 5. Open Source & Auditable

- **MIT licensed** native Rust (`src/*.rs`) plus the open-source Cloudflare Worker (`report-worker/src/*.ts`) — no obfuscated binaries or closed-source helpers.
- The pre-trained weights in `models/` (~7.2 MB total: `char_lm_*.npz`, `ctx_lm_*.npz`, `typo_mlp_*.npz`, and `wordfreq_*.bin.gz`) are standard `.npz` / gzipped frequency tables loaded directly by `src/npy.rs` and `src/wordfreq.rs`.
- To report a security issue, open an issue on [GitHub](https://github.com/uriva/retype/issues) or contact the maintainer directly.
