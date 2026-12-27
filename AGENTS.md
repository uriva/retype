# retype — Agent Guidelines

## Local Issue Report Triage Workflow

When the user says they captured/added retype reports (triggered via double-tap Right Ctrl, stored in `~/.config/retype/reports.jsonl`):

1. **Inspect reports:**
   - Run `retype reports` to list saved local reports, and read `~/.config/retype/reports.jsonl` directly to inspect the captured raw keystroke timeline, decisions (`keep`, `switch`, `mid_word_switch`, `typo_fix`, etc.), timing stats, and ML trace / `wordfreq` scores.
   - **Privacy rule (strict):** Never copy private D1 reports or real user sentences/PII verbatim into public GitHub issues, PRs, commits, code, comments, or tests. Always reproduce issues using synthetic fixtures that isolate the general error class.
2. **Fix safely (zero false positives):**
   - Distinguish clean, high-confidence fixes from ambiguous/multi-edit typos that should intentionally stay untouched to avoid false corrections.
   - Add both positive regression tests and negative safety tests in `tests/correction_rules.rs` and `tests/parity.rs` (and update `tests/golden_cases.json` when extending parity cases).
3. **Verify:**
   - Run the full Rust test suite:
     ```bash
     cargo test --release
     ```
   - Smoke-test offline detection and latency with the built CLI when relevant:
     ```bash
     ./target/release/retype test "akuo ,usv/ teh characteristcs user_id"
     ./target/release/retype bench
     ```
4. **Apply & clean up:**
   - Restart the running user daemon on Linux so changes take effect immediately (after rebuilding/installing the binary):
     ```bash
     retype restart
     ```
   - Clear **only** the processed reports up to the highest ID you actually inspected so any newer reports captured while fixing are preserved (`retype reports` currently lists only; `src/reports.rs::clear_reports` supports `up_to_id`).
   - Commit and push changes to `origin/main` when appropriate.

## Typo Rule & Detector Principles

- **Trace the real blocker before adding a rule:** Before writing any new gate, trace the missed word through the existing Rust pipeline with exact scores (`prob`, `split_z`, `char_lm`, `ctx_lp`, `margin`):
  - `src/detector.rs` (`LanguageDetector` entrypoints: `detect`, `detect_mid_word`, `suggest_minor_typo`, `suggest_missing_space_typo`, `suggest_space_shift_typo`, `suggest_context_typo`, `suggest_space_merge`)
  - `src/detector_switch.rs` (`detect_switch`, `detect_prefix`, `detect_sequence`, `detect_il_to_us_domain`, `back_correct_keys`, `should_back_correct`)
  - `src/detector_typo.rs` (`suggest_minor_typo_extended` and caller-side pre-filters)
  - `src/detector_space_ctx.rs` (`suggest_missing_space_typo`, `suggest_space_shift_typo`, `suggest_context_typo`, `suggest_trigram_context_typo`, and `resolve_oov`)
  - `src/typo_model.rs` (`NoisyChannelTypoEngine`, `NeuralTypoScorer`), `src/context_lm.rs` (`ContextGRULM`), `src/neural_lm.rs` (`NeuralCharLM`), and `src/daemon.rs` (`RetypeDaemon`)
  Prefer fixing an overly blunt caller pre-filter over stacking a parallel rule.
- **Match the mechanism to the signal:** Don't force an orthographic/standalone miss through a context rule when `ContextGRULM` prefers a rival, and don't loosen broad standalone thresholds when the disambiguating signal is contextual.
- **No per-report bespoke gates:** `src/detector_space_ctx.rs`, `src/detector_typo.rs`, `src/detector_switch.rs`, and `src/daemon.rs` are already large. Every new branch must express a clean, general error class rather than a narrow patch tuned to one or two reported words. Leaving a rare or borderline typo untouched is strictly better than adding a fragile special case or risking a false positive.
- **Quantitative 0-FP verification:** Sweep any gate or threshold change against English OOV dictionaries (`/usr/share/dict/*`), low-Zipf English words, code/CSV/numeric identifiers, and real words in Latin-script languages (ES, FR, DE, IT, PT) before proposing or shipping.

## CI & Deployment

- **Landing page auto-deploy:** Pushing changes to `site/**`, `worker.js`, `wrangler.jsonc`, or `.github/workflows/deploy.yml` on `main` automatically deploys `retype.uriv.me` (with 301 redirect from `autoswitch.uriv.me`) via `.github/workflows/deploy.yml` (`Deploy Site`). Do not run `wrangler deploy` manually or ask the user whether to deploy.
- **Cross-platform CI:** `.github/workflows/ci.yml` runs `cargo test --release` and builds/smoke-tests the `retype` binary (`--version` and `test`) on **Linux, macOS, and Windows**, plus `report-worker/` typecheck/tests/dry-run bundle, on every push to `main` and PR. After pushing, check `gh run list` / `gh run watch` (or GitHub Actions) to verify CI is green across all platforms (watch out for OS-specific assumptions across `src/linux_io.rs`, `src/platform_mac.rs`, and `src/platform_win.rs`).

## Continuous Simplification

- **Actively simplify as you go:** Every time you touch a file or fix a bug,
  look for opportunities to delete dead code, collapse duplicated logic into
  shared helpers, flatten nesting, and shrink local complexity rather than
  stacking new layers on top of old ones.
- **Fix the root mechanism, not symptoms:** Prefer removing an unnecessary
  abstraction, branch, or special case over adding another defensive patch or
  flag.
- **Net-simpler diffs:** Leave every module you touch cleaner, smaller, and
  easier to read than you found it, without changing unrelated behavior.
