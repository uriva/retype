# retype

100% local desktop autocorrect and automatic keyboard language switching.

**Live demo & docs:** [retype.uriv.me](https://retype.uriv.me) · **Privacy & trust:** [SECURITY.md](SECURITY.md)

![retype demo showing instant English-to-Hebrew layout switching (akuo ,usv/ to שלום תודה.), English-only autocorrect (this wroks for yuo to this works for you), and zero false positives on code (const user_id = 42)](docs/demo.gif)

`retype` is a ~3 MB native Rust binary that runs 100% locally in the background with sub-millisecond inference (<1 ms worst-case, ~0.5 ms typical, ~260 ms startup with all indexes pre-warmed). Zero runtime dependencies, no lag spikes, and no cloud calls. It runs small neural models (**`CharGRU-LM` + `TypoMLP` + `ContextGRU-LM` + `wordfreq`**) and works out of the box in two ways:

- **English-only local autocorrect:** If you only have an English keyboard layout installed, `retype` fixes physical keyboard typos, spelling slips, missing spaces, and real-word context errors (`wroks` → `works`, `definately` → `definitely`, `where ware you` → `where are you`) with zero false positives on slang, URLs, and code, without ever switching layouts.
- **Automatic English ↔ Hebrew layout switching:** If you also have Hebrew installed, `retype` detects wrong-layout typing (`us` ↔ `il`) live mid-word, deletes the mistyped characters, switches your OS layout, and replays the exact physical keystrokes, including mid-sentence bilingual switching and multi-word prefix back-correction.

## Security & Privacy

`retype` is MIT open-source and **runs 100% offline during normal typing** (the only network actions are an anonymous once-per-24h read-only version check to `retype.uriv.me/version.json`, which you can disable anytime with `retype updates off`, an explicit `retype update`, or an explicit issue report when you press the report hotkey or run `retype report`). Recent keystrokes stay strictly in a short in-memory ring buffer and are never written to disk unless you press the report hotkey. Any explicit report snippet is checked offline for personal info before upload, stored **strictly privately in Cloudflare D1** for maintainer triage, and is **never posted to public GitHub issues** (run `retype reporting off` anytime to keep reports 100% local-only). You can test the models completely offline before granting any OS permissions with `retype test "definately wroks teh akuo"`.

See **[SECURITY.md](SECURITY.md)** for full details, including per-OS password-field behavior.

## Features

- **Native Rust, sub-millisecond inference (<1 ms worst-case):**
  - Single ~3 MB static-style binary with zero runtime dependencies. Pre-warms both English and Hebrew `SkipBigramIndex` tables at startup (~260 ms) so there are no mid-typing stalls or GC pauses.
  - Runs pre-trained **Character-level GRU Language Models** (`models/char_lm_{en,he}.npz`), **Physical Keyboard-Aware `TypoMLP`** (`models/typo_mlp_{en,he}.npz`), and **Bilingual BPE `ContextGRU-LM`** (`models/ctx_lm_{en,he}.npz`, ~2.7 MB total), paired with compressed `wordfreq` Zipf tables (`models/wordfreq_{en,he}.bin.gz`).
  - Naturally learns slang, capitalization, layout-specific punctuation (`,`↔`ת`, `.`↔`ץ`, `/`↔`.`, `'`↔`,`, `q`↔`/`, `w`↔`'`), Hebrew final-letter distributions, and typos/OOV names.
- **Live mid-word, bilingual & `@mention` switching:**
  - Switches live mid-word before you even press Space (`כמובן`, `thanks`, `@grok`), intercepts `Enter` before chat apps send, and preserves Hebrew proclitic prefixes like `ש-worker` or `ב-github`.
  - Seamlessly handles bilingual sentences like `אני עובד על github עכשיו` or `I love שלום today`, and back-corrects ambiguous/short prefixes once the next word confirms the switch (`fi kdnrh` → `כן לגמרי`, `דם ן איןמל` → `so i think`).
- **Keyboard shortcuts in Hebrew:**
  - On Linux pass-through mode, `Ctrl+c`, `Ctrl+v`, `Ctrl+x l` (chord shortcuts), `Ctrl+Shift+C`, and `Alt` shortcuts automatically switch to Latin *before* the app sees them — leaving `Super+*`, `AltGr+*`, and navigation/zoom shortcuts untouched.
  - On Windows, `Ctrl` and `Alt` shortcuts do not flip the keyboard layout.
- **Zero-FP neural & contextual typo fixes (opt-out):**
  - Enabled by default (`minor_typo_correction: true`) and toggleable anytime from the taskbar or `retype typos off`. Uses physical keyboard alignment, keystroke overlap timing, and `ContextGRU-LM` to fix rollovers (`wroks` → `works`), omissions (`personal assitance` → `personal assistance`), and real-word context slips (`where ware you` → `where are you`, `humans shoud be` → `humans should be`, `זה מבאמת` → `זה באמת`) without touching slang, code, or real words.
  - Fixes common English misspellings such as `definately` and `recieve` from a built-in list.
- **Taskbar / menu bar icon & customizable keyboard toggle (all OSes):**
  - Native zero-dependency tray icon on **Linux** (GNOME/KDE/Waybar StatusNotifierItem), **macOS** (menu bar `NSStatusBar`), and **Windows** (system tray) to pause/resume, toggle layout switching and typo fixes separately, pick a keyboard-only toggle key (Double-tap Right/Left Shift, Right/Left Ctrl, Right Alt, Scroll Lock, Pause, or Disabled), or quit cleanly.
- **Fast-typing & rollover safe:** Single-stream `EVIOCGRAB → uinput` pass-through on Linux guarantees zero race conditions even at 200 WPM overlapping rollover.
- **Cross-platform (Linux, macOS, Windows):**
  - **Linux (GNOME Wayland):** Native `evdev` + `uinput` pass-through + live `IBus` (with USB/Bluetooth keyboard hotplugging).
  - **macOS:** Native `CoreGraphics` `CGEventTap` + Carbon `TIS` direct input-source switching (raw FFI, zero extra deps).
  - **Windows:** Native Win32 `WH_KEYBOARD_LL` + `SendInput` + direct `WM_INPUTLANGCHANGEREQUEST` (raw FFI, zero extra deps).

## Install

### Download a prebuilt release (no build tools required)

Grab the latest native binary from **[GitHub Releases](https://github.com/uriva/retype/releases)**:

- **macOS (Apple Silicon & Intel):** Download `Retype-<version>-macos-arm64.tar.gz` (Apple Silicon) or `Retype-<version>-macos-x64.tar.gz` (Intel), extract it, and run `./retype run`.
  - **First-time opening (unsigned early release):** If macOS blocks the binary, open **System Settings → Privacy & Security** and click **Allow Anyway** (or run `xattr -cr ./retype`), then enable **Accessibility** permission when prompted. If you use Hebrew layout switching, make sure your Hebrew input source is standard **Hebrew** or **Hebrew - PC** (not Hebrew - QWERTY).
- **Windows (64-bit):** Download `Retype-<version>-windows-x64.zip`, extract it, and run `retype.exe run` (no administrator password required).
  - **First-time opening (unsigned early release):** If Windows SmartScreen says **"Windows protected your PC"**, click **More info** → **Run anyway**.
- **Linux (x86_64):** Download `retype-<version>-linux-x86_64.tar.gz`, extract it, and run `./retype run`.

### From source (requires Rust / Cargo)

#### Linux (Ubuntu / GNOME Wayland)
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
Grant Accessibility permission to your terminal in **System Settings → Privacy & Security → Accessibility**. If macOS asks to **Quit & Reopen** Terminal, reopen it and run `retype run` again (keep that Terminal window open or minimized while using it). Make sure your Hebrew input source is standard **Hebrew** or **Hebrew - PC** (not Hebrew - QWERTY).

#### Windows
```powershell
git clone https://github.com/uriva/retype.git
cd retype
cargo build --release
.\target\release\retype.exe run
```
No administrator privileges required.

## Update

### Linux
```bash
retype update
```
Pulls the latest commits via `git pull --ff-only`, rebuilds the release binary, and automatically restarts `retype.service`. Run `retype update --check` to preview available updates without applying them.

### macOS
```bash
retype update
```
Pulls the latest commits and rebuilds. If `retype run` is currently running, restart it (`Ctrl+C` or menu bar → **Quit**, then `retype run`) to apply the update.

### Windows
```powershell
cd retype
.\target\release\retype.exe update
```
Pulls the latest commits and rebuilds; restart your running `retype.exe run` process (`Ctrl+C` or system tray → **Quit**) to apply the update.

## CLI Commands

```bash
retype status             # Live daemon status, toggle key, typo fixes, keyboards, recent switches
retype toggle             # Pause or resume auto-switching
retype switching on|off   # Turn Hebrew/English layout switching on or off without affecting typo fixes
retype typos off|on       # Opt out of (or re-enable) minor single-char typo fixes
retype hotkey list        # List keyboard-only toggle key options (or set e.g. `retype hotkey double_lshift`)
retype ignore <word>      # Never auto-switch or typo-fix a specific word
retype test "akuo ,usv/"  # Dry-run test model scores offline
retype update             # Pull the latest version from GitHub (use --check to preview; auto-restarts on Linux)
retype updates off|on     # Disable or re-enable periodic anonymous update notifications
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

Offline training and export scripts live in `scripts/`. To add another keyboard layout (for example Russian, Arabic, or Ukrainian), add its physical keymap table in `src/keycodes.rs`, register its layout code in `src/config.rs` and the OS layout mappers (`src/linux_io.rs`, `src/platform_mac.rs`, `src/platform_win.rs`), and train its character/typo/context models using the scripts in `scripts/`.

## Uninstall

### Linux
```bash
cd retype
./uninstall.sh          # stops service, removes systemd unit, CLI symlink, and udev rule
./uninstall.sh --purge  # also removes ~/.config/retype
```
Then optionally `rm -rf retype` to remove the cloned repo.

### macOS
```bash
cd retype
./uninstall.sh --purge
```
Optionally revoke Accessibility permission for your terminal in **System Settings → Privacy & Security → Accessibility**, and delete the cloned `retype` folder.

### Windows
Stop `retype.exe run` (`Ctrl+C`) and delete the extracted/cloned `retype` folder (plus `%USERPROFILE%\.config\retype` if present).

## Landing Page

The minimal landing page at [retype.uriv.me](https://retype.uriv.me) lives in `site/` and deploys to Cloudflare Workers via `wrangler.jsonc`:

```bash
npx wrangler deploy
```

## License

MIT — see [LICENSE](LICENSE).
