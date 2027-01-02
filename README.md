# retype

**English** | [עברית](README.he.md) | [Русский](README.ru.md)

[![CI](https://github.com/uriva/retype/actions/workflows/ci.yml/badge.svg)](https://github.com/uriva/retype/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/uriva/retype)](https://github.com/uriva/retype/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms: Linux · macOS · Windows](https://img.shields.io/badge/Platforms-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-informational)

100% local desktop autocorrect and automatic keyboard language switching.

**Live in-browser "Try it" sandbox & docs:** [retype.uriv.me](https://retype.uriv.me) ([try it in your browser](https://retype.uriv.me/?demo=try)) · **Online layout fixer:** [retype.uriv.me/fix/](https://retype.uriv.me/fix/) · **Privacy & trust:** [SECURITY.md](SECURITY.md)

![retype demo showing instant English-to-Hebrew layout switching (akuo ,usv/ to שלום תודה.), English-only autocorrect (this wroks for yuo to this works for you), and zero false positives on code (const user_id = 42)](docs/demo.gif)

## Quick Install

| Platform | Install |
| --- | --- |
| **macOS 12+ (Apple Silicon & Intel)** | Download `.dmg` from [retype.uriv.me](https://retype.uriv.me/#download) (or [Latest Release](https://github.com/uriva/retype/releases/latest)) or run `brew tap uriva/retype https://github.com/uriva/retype && brew install --cask retype` (requires macOS 12 Monterey or later) |
| **Windows** | Download `Setup.exe` from [retype.uriv.me](https://retype.uriv.me/#download) (or [Latest Release](https://github.com/uriva/retype/releases/latest)), run `winget install UriValevski.Retype` (built into Windows 10/11), or use Scoop: `scoop bucket add retype https://github.com/uriva/retype; scoop install retype` |
| **Linux (Ubuntu/Debian, Fedora/RHEL & Wayland/X11)** | Download `.deb` / `.rpm` from [retype.uriv.me](https://retype.uriv.me/#download) (or [Latest Release](https://github.com/uriva/retype/releases/latest)) or run `curl -fsSL https://retype.uriv.me/install.sh \| sh` |

> **macOS first open (unsigned early release):** Click **Open Anyway** (macOS Sequoia) or **Allow Anyway** (older macOS) in **System Settings → Privacy & Security** (or run `xattr -cr /Applications/Retype.app`), then grant **Accessibility** permission — see [macOS setup notes](#macos-apple-silicon--intel).

Open-source, cross-platform alternative to Punto Switcher, Caramba Switcher, RuSwitcher, Kavanati, Unfumble, Boomkey, and הפוך על הפוך / LangOver — see [Comparison & Alternatives](https://retype.uriv.me/alternatives/).

`retype` is a ~3 MB native Rust binary that runs 100% locally in the background with sub-millisecond inference (<1 ms worst-case, ~0.5 ms typical, ~260 ms startup with all indexes pre-warmed). Zero runtime dependencies, no lag spikes, and no cloud calls. It runs small neural models (**`CharGRU-LM` + `TypoMLP` + `ContextGRU-LM` + `wordfreq`**) and works out of the box in two ways:

- **English-only local autocorrect:** If you only have an English keyboard layout installed, `retype` fixes physical keyboard typos, spelling slips, missing spaces, and real-word context errors (`wroks` → `works`, `definately` → `definitely`, `where ware you` → `where are you`) with zero false positives on slang, URLs, and code, without ever switching layouts.
- **Automatic English ↔ Hebrew / Russian layout switching:** Automatically enables switching for whichever supported layouts are installed on your computer (`us` ↔ `il` and/or `us` ↔ `ru` ЙЦУКЕН, zero false positives for English-only users). Detects wrong-layout typing live mid-word (`akuo` → `שלום`, `ghbdtn` → `привет`, `руддщ` → `hello`), deletes the mistyped characters, switches your OS layout, and replays the exact physical keystrokes, including mid-sentence bilingual switching and multi-word prefix back-correction.

## How retype compares

| Tool | OS | Open Source | Switching | Typo Autocorrect | Price |
| --- | --- | --- | --- | --- | --- |
| **retype** | Linux (Wayland/X11), macOS, Windows | MIT (Rust, 100% local) | Auto live mid-word (EN↔HE, EN↔RU) | Yes (neural + contextual EN & HE) | Free |
| **RuSwitcher** | macOS 13+ | MIT (Swift) | Hotkey default + beta auto on Space/Enter/Tab (Latin, Cyrillic, exp. Hebrew) | Optional basic fixes (off by default) | Free |
| **Boomkey** | macOS 14+ | No (closed) | Hotkey + beta auto on Space (many scripts) | No | Free (10/day) or $14.99 / Setapp |
| **Unfumble** | macOS 13+ | No (closed) | Auto mid-word + manual (many scripts) | No | 100-word trial, then $14.99 |
| **Punto Switcher** | Windows, legacy macOS | No (closed) | Auto as-you-type (EN/RU) | Basic rules / auto-replace | Free |

See the full breakdown (including Caramba Switcher, Kavanati, and LangOver / הפוך על הפוך) at [retype.uriv.me/alternatives/](https://retype.uriv.me/alternatives/).

## Security & Privacy

`retype` is MIT open-source and **runs 100% offline with zero background network calls by default** (network access happens only when you explicitly check or install updates via the tray or `retype update --check` / `retype update`, opt in to periodic anonymous update checks with `retype updates on`, or press the report hotkey to submit an issue report). Recent keystrokes stay strictly in a short in-memory ring buffer and are never written to disk unless you press the report hotkey. Any explicit report snippet is checked offline for personal info before upload, stored **strictly privately in Cloudflare D1** for maintainer triage, and is **never posted to public GitHub issues** (run `retype reporting off` anytime to keep reports 100% local-only). On macOS, password fields are guarded at two layers: macOS enables **Secure Event Input**, and `retype` also explicitly checks `IsSecureEventInputEnabled()` to pause recording/injection and clear in-memory buffers while it is active. You can test the models completely offline before granting any OS permissions with `retype test "definately wroks teh akuo"` (on macOS, `retype` is on `PATH` with Homebrew; if installed from the `.dmg`, run `/Applications/Retype.app/Contents/MacOS/Retype test "definately wroks teh akuo"`).

See **[SECURITY.md](SECURITY.md)** for full details, including per-OS password-field behavior.

## Features

- **Native Rust, sub-millisecond inference (<1 ms worst-case):**
  - Single ~3 MB static-style binary with zero runtime dependencies. Pre-warms English/Hebrew `SkipBigramIndex` typo tables and English, Hebrew, and Russian prefix indexes at startup (~260 ms) so there are no mid-typing stalls or GC pauses.
  - Runs pre-trained **Character-level GRU Language Models** (`models/char_lm_{en,he,ru}.npz`), **Physical Keyboard-Aware `TypoMLP`** (`models/typo_mlp_{en,he}.npz`), and **Bilingual BPE `ContextGRU-LM`** (`models/ctx_lm_{en,he}.npz`), paired with compressed `wordfreq` Zipf tables (`models/wordfreq_{en,he,ru}.bin.gz`).
  - Naturally learns slang, capitalization, layout-specific punctuation (Hebrew `,`↔`ת`, `.`↔`ץ`, `/`↔`.`, `'`↔`,`, `q`↔`/`, `w`↔`'`; Russian `,`↔`б`, `.`↔`ю`, `[`↔`х`, `]`↔`ъ`, `;`↔`ж`, `'`↔`э`, `` ` ``↔`ё`, `/`↔`.`), Hebrew final-letter distributions, and typos/OOV names.
- **Live mid-word, bilingual & `@mention` switching:**
  - Switches live mid-word before you even press Space (`כמובן`, `thanks`, `@grok`), intercepts `Enter` before chat apps send, and preserves Hebrew proclitic prefixes like `ש-worker` or `ב-github`.
  - Seamlessly handles bilingual sentences like `אני עובד על github עכשיו` or `I love שלום today`, and back-corrects ambiguous/short prefixes once the next word confirms the switch (`fi kdnrh` → `כן לגמרי`, `דם ן איןמל` → `so i think`).
- **Keyboard shortcuts in Hebrew:**
  - On Linux pass-through mode, `Ctrl+c`, `Ctrl+v`, `Ctrl+x l` (chord shortcuts), `Ctrl+Shift+C`, and `Alt` shortcuts automatically switch to Latin *before* the app sees them — leaving `Super+*`, `AltGr+*`, and navigation/zoom shortcuts untouched.
  - On Windows, `Ctrl` and `Alt` shortcuts do not flip the keyboard layout.
- **Zero-FP neural & contextual typo fixes (opt-out):**
  - Enabled by default (`minor_typo_correction: true`) and toggleable anytime from the taskbar or `retype typos off`. Uses physical keyboard alignment, keystroke overlap timing, and `ContextGRU-LM` to fix rollovers (`wroks` → `works`), omissions (`personal assitance` → `personal assistance`), and real-word context slips (`where ware you` → `where are you`, `humans shoud be` → `humans should be`, `זה מבאמת` → `זה באמת`) without touching slang, code, or real words.
  - Fixes common English misspellings such as `definately` and `recieve` from a built-in list.
- **Taskbar / menu bar icon & customizable hotkeys (all OSes):**
  - Native zero-dependency tray icon on **Linux** (GNOME/KDE/Waybar StatusNotifierItem), **macOS** (menu bar `NSStatusBar`), and **Windows** (system tray) to pause/resume, toggle layout switching and typo fixes separately, pick a keyboard-only toggle key (Double-tap Right/Left Shift, Right/Left Ctrl, Right Alt, Scroll Lock, Pause, or Disabled), or quit cleanly.
  - **Quick Undo:** Double-tap **Right Option** (macOS) or **Right Alt** (Windows & Linux) right after any automatic layout switch or typo fix to revert it and suppress re-fixing that word for the session (configurable via `undo_hotkey` in `config.json`, or `"none"` to disable).
- **Fast-typing & rollover safe:** Single-stream `EVIOCGRAB → uinput` pass-through on Linux guarantees zero race conditions even at 200 WPM overlapping rollover.
- **Cross-platform (Linux, macOS, Windows):**
  - **Linux (Wayland & X11):** Native `evdev` + `uinput` pass-through with native layout detection and switching on **GNOME (IBus)**, **KDE Plasma**, **Sway**, and **Hyprland**, plus X11 and USB/Bluetooth keyboard hotplugging.
  - **macOS:** Native `CoreGraphics` `CGEventTap` + Carbon `TIS` direct input-source switching (raw FFI, zero extra deps).
  - **Windows:** Native Win32 `WH_KEYBOARD_LL` + `SendInput` + direct `WM_INPUTLANGCHANGEREQUEST` (raw FFI, zero extra deps).

## Install Notes & Building from Source

Prebuilt installers for every OS are linked in [Quick Install](#quick-install) above (no terminal or build tools required). Platform-specific setup notes and portable archives:

### macOS (Apple Silicon & Intel)

Requires **macOS 12 Monterey or later**.

- **Homebrew Cask:**
  ```bash
  brew tap uriva/retype https://github.com/uriva/retype
  brew install --cask retype
  ```
- **Direct `.dmg` installer:** Open **`Retype-v<version>-macos-arm64.dmg`** (Apple Silicon M1–M4) or **`Retype-v<version>-macos-x64.dmg`** (Intel), drag **Retype** into **Applications**, and launch it in the menu bar.
- **First-time opening (unsigned early release):** If macOS blocks the app, open **System Settings → Privacy & Security** and click **Open Anyway** (macOS Sequoia) or **Allow Anyway** (older macOS) — or run `xattr -cr /Applications/Retype.app` — then grant **Accessibility** permission when prompted. After upgrading an unsigned build, if the menu bar shows `⇄ !`, toggle Retype off and back on in **System Settings → Privacy & Security → Accessibility** to re-grant permission. If you use Hebrew or Russian layout switching, make sure your input source is standard **Hebrew** / **Hebrew - PC** (not Hebrew - QWERTY) or **Russian** / **Russian - PC** (not Phonetic).
- **Portable CLI archive:** `Retype-<version>-macos-{arm64,x64}.tar.gz` (`./retype run`).

### Windows (64-bit, no admin required)

- **WinGet (built into Windows 10/11):**
  ```powershell
  winget install UriValevski.Retype
  ```
- **Scoop:**
  ```powershell
  scoop bucket add retype https://github.com/uriva/retype
  scoop install retype
  ```
- **`Retype-Setup-v<version>-windows-x64.exe`** installs per-user with a Start Menu shortcut and optional **Start automatically when Windows starts** — no administrator password required.
- **First-time opening (unsigned early release):** If Windows SmartScreen says **"Windows protected your PC"**, click **More info** → **Run anyway**.
- **Portable archive:** `Retype-<version>-windows-x64.zip` (extract and run `retype.exe run`).

### Linux

- **One-line `install.sh`:** Downloads the latest prebuilt `x86_64` binary and models to `~/.local/share/retype`, symlinks `~/.local/bin/retype`, adds the `70-retype.rules` udev rule (no logout needed, daemon runs unprivileged), and enables + starts `retype.service`.
- **Debian / Ubuntu `.deb`:** Open **`retype_<version>_amd64.deb`** in Software Center (or run `sudo apt install ./retype_<version>_amd64.deb`) to install `/usr/bin/retype`, bundled models in `/usr/share/retype/models`, the udev rule, systemd user service, and Applications launcher.
- **Fedora / RHEL / Nobara / openSUSE `.rpm`:** Download **`retype-<version>-1.x86_64.rpm`** and install via Software Center, `sudo dnf install ./retype-<version>-1.x86_64.rpm`, or `sudo zypper install ./retype-<version>-1.x86_64.rpm` (installs `/usr/bin/retype`, bundled models in `/usr/share/retype/models`, the udev rule, systemd user service, and Applications launcher).
- **Manual archive:** `retype-<version>-linux-x86_64.tar.gz` for Arch and other distros.
- **Wayland compositors:** Native layout detection and switching work out of the box on **GNOME (IBus)**, **KDE Plasma**, **Sway**, and **Hyprland** (plus X11). Under `systemd --user`, `retype` automatically discovers live Sway and Hyprland IPC sockets in `$XDG_RUNTIME_DIR` (you only need `systemctl --user import-environment SWAYSOCK HYPRLAND_INSTANCE_SIGNATURE` if your compositor uses a non-standard socket location).

### Nix (Linux and Apple Silicon macOS)

```bash
nix run github:uriva/retype -- run
```

For development, run `nix develop` from the repository root.
See [Nix setup](docs/nix.md) for installation, permissions, and declarative startup on NixOS and nix-darwin.

### From source (requires Rust / Cargo)

#### Linux (Wayland & X11)
```bash
git clone https://github.com/uriva/retype.git
cd retype
./install.sh
```
This builds the release binary (`cargo build --release`), links `~/.local/bin/retype`, adds a `70-retype.rules` udev rule (no logout needed, daemon runs unprivileged), and enables `retype.service`.

#### macOS
```bash
git clone https://github.com/uriva/retype.git
cd retype
./install.sh
retype run
```
Grant Accessibility permission to your terminal in **System Settings → Privacy & Security → Accessibility**. If macOS asks to **Quit & Reopen** Terminal, reopen it and run `retype run` again (keep that Terminal window open or minimized while using it). If you use Hebrew or Russian layout switching, make sure your input source is standard **Hebrew** / **Hebrew - PC** (not Hebrew - QWERTY) or **Russian** / **Russian - PC** (not Phonetic).

#### Windows
```powershell
git clone https://github.com/uriva/retype.git
cd retype
cargo build --release
.\target\release\retype.exe run
```
No administrator privileges required.

## Update

### GUI installers (macOS `.dmg`, Windows `Setup.exe`, Linux `.deb` / `.rpm`)

Click the menu bar / system tray icon → **Check for Updates…**, or download the latest installer directly from [retype.uriv.me](https://retype.uriv.me) or [GitHub Releases](https://github.com/uriva/retype/releases/latest):

- **macOS (`.dmg` / Homebrew):** If installed via Homebrew, run `brew upgrade --cask retype`. Otherwise quit **Retype** from the menu bar, open the new `.dmg`, and drag **Retype** into **Applications** to replace the previous copy. If the menu bar shows `⇄ !` after upgrading an unsigned build, toggle Retype off and back on in **System Settings → Privacy & Security → Accessibility**.
- **Windows (`Setup.exe` / WinGet / Scoop):** If installed via WinGet, run `winget upgrade UriValevski.Retype`; if installed via Scoop, run `scoop update retype`. Otherwise download and run the latest `Retype-Setup-v<version>-windows-x64.exe` to upgrade in place (no admin required).
- **Linux (`.deb` / `.rpm`):** Download the latest `retype_<version>_amd64.deb` (`sudo apt install ./retype_<version>_amd64.deb`) or `retype-<version>-1.x86_64.rpm` (`sudo dnf upgrade ./retype-<version>-1.x86_64.rpm`), or open it in Software Center.

### Linux (one-line `curl` installer)
```bash
curl -fsSL https://retype.uriv.me/install.sh | sh
```
Re-running the installer (or running `retype update`) upgrades the prebuilt binary and models in place and restarts `retype.service`.

### Source builds only (from a `git` checkout)

`retype update` only rebuilds from a cloned git repository (on macOS and Windows installer builds it directs you to GitHub Releases):

- **Linux / macOS:** Run `retype update` (pulls via `git pull --ff-only`, rebuilds, and restarts `retype.service` on Linux; on macOS, quit and re-run `retype run`).
- **Windows:**
  ```powershell
  cd retype
  .\target\release\retype.exe update
  ```
  Pulls the latest commits and rebuilds; restart your running `retype.exe run` process (`Ctrl+C` or system tray → **Quit**) to apply the update.

## CLI Commands

```bash
retype run                # Run the background daemon in the foreground
retype status             # Live daemon status, layout, update status, and correction counts
retype toggle             # Pause or resume auto-switching (also `retype pause` / `retype resume`)
retype switching on|off   # Turn automatic layout switching (Hebrew/Russian/English) on or off without affecting typo fixes
retype typos off|on       # Opt out of (or re-enable) minor single-char typo fixes
retype hotkey list        # List keyboard-only toggle key options (or set e.g. `retype hotkey double_lshift`)
retype ignore <word>      # Never auto-switch or typo-fix a specific word
retype test "akuo ,usv/"  # Dry-run test model scores offline (on macOS: `retype` is on PATH with Homebrew, or use `/Applications/Retype.app/Contents/MacOS/Retype test ...` from the `.dmg`)
retype bench              # Benchmark startup, detection, and typo latency
retype reports            # List saved local issue reports
retype reporting off|on   # Keep issue reports 100% local-only (or re-enable private upload)
retype update --check     # Check for updates (`retype update` upgrades source builds and Linux curl installs)
retype updates on|off     # Opt in to (or disable) periodic anonymous update checks (off by default)
retype logs               # Follow systemd user service logs (Linux)
retype restart            # Restart systemd user service (Linux)
```

On Windows, Retype ignores keys injected by other software, so it leaves text expanders and password managers alone. If you type through a remote-desktop tool or on-screen keyboard, set `"accept_injected_keys": true` in `%APPDATA%\retype\config.json` and restart Retype.

## Windows typing during a correction

Retype holds new keystrokes for up to one second while applying a correction. It checks the layout switch before replacing text, then replays pending typing. If an editing key has already moved the cursor, Retype skips the correction.

When Enter ends a word, Retype checks the word before delivering Enter to the app. If Enter already reached the app, Retype skips the edit to avoid sending a second message.

## Development & Tests

```bash
cargo test --release
```

### Retraining Models & Adding New Layouts

Offline training and export scripts live in `scripts/`. To add another keyboard layout (for example Arabic, Ukrainian, or Greek), add its physical keymap table in `src/keycodes.rs`, register its layout code in `src/config.rs` and the OS layout mappers (`src/linux_io.rs`, `src/platform_mac.rs`, `src/platform_win.rs`), and train its character/typo/context models using the scripts in `scripts/`.

## Uninstall

### Linux
```bash
# If installed via the one-line curl installer:
curl -fsSL https://retype.uriv.me/install.sh | sh -s -- --uninstall          # stops service, removes binary, models, systemd unit, and udev rule
curl -fsSL https://retype.uriv.me/install.sh | sh -s -- --uninstall --purge  # also removes ~/.config/retype

# If installed via the .deb package:
sudo apt remove retype

# If installed via the .rpm package:
sudo dnf remove retype
```
If you installed from a cloned repo, you can also run `./uninstall.sh` (or `./uninstall.sh --purge`) inside the repo and delete the cloned folder.

### macOS
If installed via Homebrew:
```bash
brew uninstall --cask retype          # add --zap to also remove ~/.config/retype and the LaunchAgent
```
If installed from the `.dmg`, quit **Retype** from the menu bar and drag **Retype.app** from **Applications** to Trash. If you installed from source:
```bash
cd retype
./uninstall.sh --purge
```
Optionally revoke Accessibility permission in **System Settings → Privacy & Security → Accessibility**.

### Windows
If installed via WinGet:
```powershell
winget uninstall UriValevski.Retype
```
If installed via Scoop:
```powershell
scoop uninstall retype
```
If you used the installer, uninstall **Retype** from **Settings → Apps → Installed apps** (or Add/Remove Programs). If you used the portable `.zip` or source build, quit Retype from the system tray and delete the extracted/cloned folder (plus `%APPDATA%\retype` if you want to remove config).

## Landing Page

The minimal landing page at [retype.uriv.me](https://retype.uriv.me) lives in `site/` and deploys to Cloudflare Workers via `wrangler.jsonc`:

```bash
npx wrangler deploy
```

If `retype` saves you from retyping sentences in the wrong layout, consider starring the repo on GitHub so more people can find it.

## License

MIT — see [LICENSE](LICENSE).
