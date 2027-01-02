//! Exercise the public detector with the shipped dictionaries and neural models.
use retype::detector::LanguageDetector;
use retype::keycodes::{string_to_keystrokes, Layout};
use retype::typo_model::is_valid_morph_form;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

fn detector() -> MutexGuard<'static, LanguageDetector> {
    static DETECTOR: OnceLock<Mutex<LanguageDetector>> = OnceLock::new();
    DETECTOR
        .get_or_init(|| {
            Mutex::new(
                LanguageDetector::load(
                    &Path::new(env!("CARGO_MANIFEST_DIR")).join("models"),
                    2,
                    ["sotry".to_owned()].into_iter().collect(),
                )
                .unwrap(),
            )
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[test]
fn single_edits_survive_misleading_splits_and_suffixes() {
    let detector = detector();
    for (layout, input, expected) in [
        (Layout::Us, "preson", "person"),
        (Layout::Us, "refuseed", "refused"),
        (Layout::Us, "oten", "often"),
        (Layout::Us, "signls", "signals"),
        (Layout::Us, "fimished", "finished"),
        (Layout::Il, "בשיראל", "בישראל"),
        (Layout::Il, "מששום", "משום"),
    ] {
        let keys = string_to_keystrokes(input, layout).unwrap();
        let fix = detector.suggest_minor_typo(&keys, layout, &[]);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }
}

#[test]
fn ambiguous_words_names_and_abbreviations_are_left_alone() {
    let detector = detector();
    for word in ["השירר", "כנונה"] {
        let keys = string_to_keystrokes(word, Layout::Il).unwrap();
        assert!(
            detector
                .suggest_minor_typo(&keys, Layout::Il, &[])
                .is_none(),
            "{word}"
        );
    }
    for word in [
        "baed", "sctors", "shippes", "hwo", "fomr", "elates", "blocage", "bilings", "gorilas",
        "comandos", "sotry", "tbh", "sdk", "otp",
    ] {
        let keys = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            detector
                .detect(&keys, Layout::Us, &[Layout::Us, Layout::Il])
                .is_none(),
            "{word}"
        );
        assert!(
            detector
                .suggest_minor_typo(&keys, Layout::Us, &[])
                .is_none(),
            "{word}"
        );
    }

    // Standalone `tbh` stays English, but still back-corrects to `אני` before Hebrew.
    let tbh_keys = string_to_keystrokes("tbh", Layout::Us).unwrap();
    assert!(detector.should_back_correct(&tbh_keys, Layout::Us, Layout::Il));
}

#[test]
fn context_preserves_real_words_and_prefers_clear_single_word_fixes() {
    let detector = detector();
    for (prefix, typed, expected) in [
        ("he moved his", "rook", "rook"),
        ("the pig ate from the", "trough", "trough"),
        ("she baked a", "tart", "tart"),
        ("a cup of", "latte", "latte"),
        ("wind from the", "north-east", "north-east"),
        ("number and", "squarse", "squares"),
        ("a musical", "ntation", "notation"),
        ("i'd like", "tot", "to"),
    ] {
        let context: Vec<_> = prefix.split_whitespace().map(str::to_owned).collect();
        let (prev, earlier) = context.split_last().unwrap();
        let prev_keys = string_to_keystrokes(prev, Layout::Us).unwrap();
        let keys = string_to_keystrokes(typed, Layout::Us).unwrap();
        let result = match detector.suggest_context_typo(&prev_keys, &keys, Layout::Us, earlier) {
            Some((fix, replace_previous)) => {
                assert!(!replace_previous, "{prefix} {typed}");
                fix.to_text
            }
            None => detector
                .suggest_minor_typo(&keys, Layout::Us, &context)
                .map_or_else(|| typed.to_owned(), |fix| fix.to_text),
        };
        assert_eq!(result, expected, "{prefix} {typed}");
    }
}

#[test]
fn elongated_switch_guards_block_false_positives_and_keep_real_words() {
    let detector = detector();
    let layouts = [Layout::Us, Layout::Il];

    // Held-key leading runs before common English words must stay US.
    for word in ["aaaaok", "oooohi", "uuuugo", "pppgo", "vvvto", "kkkcut"] {
        let keys = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            detector
                .detect_switch(&keys, Layout::Us, &layouts, 0)
                .is_none(),
            "leading run should stay US: {word}"
        );
    }

    // Rare 3-char collapsed Hebrew targets (zipf < 5.0) must stay US even at sentence start.
    for word in ["kujjj", "aeyyy", "rdkkk"] {
        let keys = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            detector
                .detect_switch(&keys, Layout::Us, &layouts, 0)
                .is_none(),
            "rare 3-char elongated target should stay US: {word}"
        );
    }

    // Mid-sentence English context blocks 3-char elongated US->IL targets.
    let yuccc_keys = string_to_keystrokes("yuccc", Layout::Us).unwrap();
    assert!(
        detector
            .detect_switch(&yuccc_keys, Layout::Us, &layouts, 1)
            .is_none(),
        "mid-sentence 3-char elongated target should stay US: yuccc"
    );

    // Genuine stretched words still switch cleanly.
    for (from_layout, input, expected) in [
        (Layout::Us, "yuccc", "טובבב"),
        (Layout::Us, "xcccv", "סבבבה"),
        (Layout::Us, "pgnnhho", "פעמיים"),
        (Layout::Us, "hhtkkv", "ייאללה"),
        (Layout::Il, "טקדדדד", "yessss"),
    ] {
        let keys = string_to_keystrokes(input, from_layout).unwrap();
        let dec = detector.detect_switch(&keys, from_layout, &layouts, 0);
        assert_eq!(dec.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }
}

#[test]
fn recent_report_typos_fix_cleanly_without_false_positives() {
    let detector = detector();

    // Positive fixes from local #389-#407 and remote v0.3.15 reports
    for (layout, input, expected) in [
        (Layout::Us, "taskkbar", "taskbar"),
        (Layout::Il, "מחרתייים", "מחרתיים"),
        (Layout::Us, "ahaven't", "haven't"),
        (Layout::Us, "proceedue", "procedure"),
        (Layout::Us, "ediatable", "editable"),
        (Layout::Us, "interruptsion", "interruption"),
        (Layout::Us, "retpye", "retype"),
        (Layout::Us, "retpye-", "retype-"),
        (Layout::Us, "uncacehd-", "uncached-"),
        (Layout::Us, "remeber", "remember"),
        (Layout::Us, "theoirize", "theorize"),
        (Layout::Us, "harmoinize", "harmonize"),
    ] {
        let keys = string_to_keystrokes(input, layout).unwrap();
        let fix = detector.suggest_minor_typo(&keys, layout, &[]);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }

    // Symmetric trailing 1-char accidental-space merge (`unrelate d` -> `unrelated`)
    let pk = string_to_keystrokes("unrelate", Layout::Us).unwrap();
    let ck = string_to_keystrokes("d", Layout::Us).unwrap();
    let merge = detector.suggest_space_shift_typo(&pk, &ck, Layout::Us, &[]);
    assert_eq!(merge.map(|d| d.to_text).as_deref(), Some("unrelated"));

    // Negative 0-FP guards: real foreign/code/ambiguous words stay untouched
    for (layout, word) in [
        (Layout::Us, "desarrollo"),
        (Layout::Us, "developpement"),
        (Layout::Us, "interruzione"),
        (Layout::Us, "keybinding"),
        (Layout::Us, "spreadsheet"),
        (Layout::Us, "thses"),
        (Layout::Us, "unifty"),
        (Layout::Us, "theorizer"),
        (Layout::Us, "harmonizer"),
        (Layout::Us, "diversitfy"),
        (Layout::Us, "foo-"),
        (Layout::Us, "(considering"),
        (Layout::Us, "feedbacks,"),
        (Layout::Il, "הםגנה"),
        (Layout::Il, "ההפגה"),
    ] {
        let keys = string_to_keystrokes(word, layout).unwrap();
        assert!(
            detector.suggest_minor_typo(&keys, layout, &[]).is_none(),
            "must stay untouched: {word}"
        );
    }
}

#[test]
fn stage5_long_oov_multi_edit_swap_rollover_and_0fp_guards() {
    let detector = detector();

    // Positive synthetic multi-edit swap/rollover cases (including `archtiectrues`, which has
    // prob=0.989 < 0.992 and tz=3.02 < 4.0 and relies directly on the new clen>=9 branch)
    for (input, expected) in [
        ("archtiectrues", "architectures"),
        ("consistnelty", "consistently"),
        ("impelemntnig", "implementing"),
    ] {
        let keys = string_to_keystrokes(input, Layout::Us).unwrap();
        let fix = detector.suggest_minor_typo(&keys, Layout::Us, &[]);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }

    // Negative / 0-FP guards: TitleCase on the new clen>=9 branch (`Archtiectrues`), ambiguous
    // 8-char runner-up (`mnaagres` competes with `manages`), foreign cognates, and valid
    // foreign/OOV words stay untouched.
    for word in [
        "Archtiectrues",
        "mnaagres",
        "membres",
        "filtres",
        "compativel",
        "possivel",
        "developpement",
        "interruzione",
    ] {
        let keys = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            detector
                .suggest_minor_typo(&keys, Layout::Us, &[])
                .is_none(),
            "must stay untouched: {word}"
        );
    }
}

#[test]
fn long_oov_morph_swap_length_dilution_and_0fp_guards() {
    let detector = detector();

    // Positive synthetic long OOV morphological 1-edit swaps
    for (input, expected) in [
        ("sectinoality", "sectionality"),
        ("unpredcitably", "unpredictably"),
    ] {
        let keys = string_to_keystrokes(input, Layout::Us).unwrap();
        let fix = detector.suggest_minor_typo(&keys, Layout::Us, &[]);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }

    // Negative / 0-FP guards: valid morph form, TitleCase, and European double-letter words/names
    for word in [
        "sectionality",
        "Sectinoality",
        "bellissima",
        "rossellini",
        "botticelli",
        "cappuccini",
        "desarrollo",
    ] {
        let keys = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            detector
                .suggest_minor_typo(&keys, Layout::Us, &[])
                .is_none(),
            "must stay untouched: {word}"
        );
    }
}

#[test]
fn hebrew_two_char_illegal_sofit_reversal_and_english_protection() {
    let detector = detector();

    // Positive synthetic 2-char reversed illegal non-final sofit fixes
    for (input, expected) in [
        ("םג", "גם"),
        ("םע", "עם"),
        ("םה", "הם"),
        ("ךל", "לך"),
        ("(םג)", "(גם)"),
    ] {
        let keys = string_to_keystrokes(input, Layout::Il).unwrap();
        let fix = detector.suggest_minor_typo(&keys, Layout::Il, &[]);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }

    // Negative / 0-FP guards: English 2-char words typed on IL layout (`if`, `in`, `is`, `id`,
    // `oh`, `os`, `iv`) must NOT be mangled by the typo detector, nor valid Hebrew words or rare
    // non-word reversals.
    for word in ["ןכ", "ןמ", "ןד", "ןג", "םי", "םד", "ןה", "גם", "כן", "ףז"] {
        let keys = string_to_keystrokes(word, Layout::Il).unwrap();
        assert!(
            detector
                .suggest_minor_typo(&keys, Layout::Il, &[])
                .is_none(),
            "must stay untouched by typo detector: {word}"
        );
    }
}

#[test]
fn phase1_long_multiedit_cross_space_split_edit_and_punct_rollover() {
    use retype::timing::{TimedKey, WordTiming};

    let det = detector();

    // 1. Long multi-edit OOVs with deconfounded context / uniqueness
    for (prev, typed, expected) in [
        (&["quite", "a", "few"][..], "woporutniieties", "opportunities"),
        (&["writing", "this"][..], "sentencneic", "sentence"),
        (&["how", "it's", "not"][..], "ofperfet", "perfect"),
    ] {
        let prev_v: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let ks = string_to_keystrokes(typed, Layout::Us).unwrap();
        let fix = det
            .suggest_minor_typo_timed(&ks, Layout::Us, &prev_v, None)
            .or_else(|| {
                let last = prev_v.last().unwrap();
                let pk = string_to_keystrokes(last, Layout::Us).unwrap();
                det.suggest_context_typo_timed(
                    &pk,
                    &ks,
                    Layout::Us,
                    &prev_v[..prev_v.len() - 1],
                    None,
                    None,
                )
                .map(|(td, _)| td)
            });
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{typed}");
    }

    // 2. Joint cross-space + edit and cross-space trailing-letter echo
    for (ctx, w1, w2, expected) in [
        (&["i", "still", "feel", "we"][..], "carem", "issinig", "are missing"),
        (&["talking", "about"][..], "syria", "ngovernment", "syrian government"),
        (&["at"][..], "the", "etime", "the time"),
    ] {
        let ctx_v: Vec<String> = ctx.iter().map(|s| (*s).to_string()).collect();
        let k1 = string_to_keystrokes(w1, Layout::Us).unwrap();
        let k2 = string_to_keystrokes(w2, Layout::Us).unwrap();
        let fix = det.suggest_space_shift_typo_timed(&k1, &k2, Layout::Us, &ctx_v, None, None);
        assert_eq!(
            fix.map(|d| d.to_text).as_deref(),
            Some(expected),
            "{w1} {w2}"
        );
    }
    // Negative guard: clean real word pairs must never shift
    for (ctx, w1, w2) in [
        (&["we", "need"][..], "more", "time"),
        (&["using"][..], "the", "code"),
    ] {
        let ctx_v: Vec<String> = ctx.iter().map(|s| (*s).to_string()).collect();
        let k1 = string_to_keystrokes(w1, Layout::Us).unwrap();
        let k2 = string_to_keystrokes(w2, Layout::Us).unwrap();
        assert!(
            det.suggest_space_shift_typo_timed(&k1, &k2, Layout::Us, &ctx_v, None, None)
                .is_none(),
            "must not shift clean pair: {w1} {w2}"
        );
    }

    // 3. 1-char split+edit (`abdfw -> a few`) & 2-char function / gerund missing-space splits
    let ks_abdfw = string_to_keystrokes("abdfw", Layout::Us).unwrap();
    let prev_abdfw: Vec<String> = ["we", "are", "missing", "quite"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    assert_eq!(
        det.suggest_missing_space_typo_timed(&ks_abdfw, Layout::Us, &prev_abdfw, None)
            .map(|d| d.to_text)
            .as_deref(),
        Some("a few")
    );
    for (merged, expected) in [
        ("tofacebook", "to facebook"),
        ("anoption", "an option"),
        ("userknowing", "user knowing"),
    ] {
        let ks = string_to_keystrokes(merged, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_missing_space_typo_timed(&ks, Layout::Us, &[], None)
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected),
            "{merged}"
        );
    }
    // Negative guards: Latin `in-`/compound stems & real words must NOT split
    for safe in [
        "inaccurate",
        "informal",
        "offset",
        "offline",
        "adoption",
        "backporting",
        "keybinding",
        "lockfile",
        "worktree",
        "tailscale",
    ] {
        let ks = string_to_keystrokes(safe, Layout::Us).unwrap();
        assert!(
            det.suggest_missing_space_typo_timed(&ks, Layout::Us, &prev_abdfw, None)
                .is_none(),
            "must not split: {safe}"
        );
    }

    // 4. Modern lexicon & article-echo (`an allm -> llm`)
    let k_an = string_to_keystrokes("an", Layout::Us).unwrap();
    let k_allm = string_to_keystrokes("allm", Layout::Us).unwrap();
    let prev_an: Vec<String> = ["where"].iter().map(|s| (*s).to_string()).collect();
    let (td_llm, replaces_prev) = det
        .suggest_context_typo_timed(&k_an, &k_allm, Layout::Us, &prev_an, None, None)
        .expect("Expected 'an allm' -> 'llm'");
    assert!(!replaces_prev);
    assert_eq!(td_llm.to_text, "llm");
    // Modern tech words themselves stay untouched
    for safe_tech in ["llm", "llms", "agentic", "ollama", "pydantic", "ripgrep"] {
        let ks = string_to_keystrokes(safe_tech, Layout::Us).unwrap();
        assert!(det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(), "{safe_tech}");
    }

    // 5. Fat-finger mid-word punctuation rollovers & strict code/URL/CSV guards
    for (bad, good) in [("candidat,e", "candidate"), ("update?d", "updated")] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Us, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "{bad}"
        );
    }
    // Dotted rollover (`proble.m` -> `problem`) with fast rollover timing on non-word left half
    let ks_dot = string_to_keystrokes("proble.m", Layout::Us).unwrap();
    let timed_dot = WordTiming::new(
        ks_dot
            .iter()
            .enumerate()
            .map(|(i, k)| TimedKey {
                code: k.code,
                shift: k.shift,
                down_us: match i {
                    0..=5 => (i as u64) * 100_000,
                    6 => 518_000, // 18ms fast rollover on '.'
                    _ => 518_000 + ((i - 6) as u64) * 100_000,
                },
                up_us: Some((i as u64) * 100_000 + 80_000),
            })
            .collect(),
        Some(800_000),
        100.0,
        None,
        Some(90.0),
    );
    assert_eq!(
        det.suggest_minor_typo_timed(&ks_dot, Layout::Us, &[], Some(&timed_dot))
            .map(|d| d.to_text)
            .as_deref(),
        Some("problem")
    );
    for safe_punct in [
        "foo.bar",
        "src/main.rs",
        "user.name",
        "file.txt",
        "example.com",
        "in,to",
        "with,out",
        "don't",
        "v0.3.20",
        "user@example.com",
    ] {
        if let Some(ks) = string_to_keystrokes(safe_punct, Layout::Us) {
            assert!(
                det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
                "must not alter {safe_punct:?}"
            );
        }
    }

    // 6. Causal edit-site timing localization helper sanity + missing-timing zero-shift
    let ks_clean = string_to_keystrokes("developpement", Layout::Us).unwrap();
    let fast_timing = WordTiming::new(
        ks_clean
            .iter()
            .enumerate()
            .map(|(i, k)| TimedKey {
                code: k.code,
                shift: k.shift,
                down_us: (i as u64) * 80_000,
                up_us: Some((i as u64) * 80_000 + 70_000),
            })
            .collect(),
        Some(1_200_000),
        80.0,
        None,
        Some(80.0),
    );
    assert!(
        det.suggest_minor_typo_timed(&ks_clean, Layout::Us, &["le".into()], Some(&fast_timing))
            .is_none(),
        "Foreign word with clean timing must never trigger FP"
    );

    // 7. 1-swap of rare real word (`currinyg` -> `currying`, NOT `during`) must never be hijacked
    //    by a distant 3-edit high-frequency word.
    let k_using = string_to_keystrokes("using", Layout::Us).unwrap();
    let k_curr = string_to_keystrokes("currinyg", Layout::Us).unwrap();
    let prev_using: Vec<String> = ["using"].iter().map(|s| (*s).to_string()).collect();
    if let Some(td) = det.suggest_minor_typo(&k_curr, Layout::Us, &prev_using) {
        assert_ne!(td.to_text, "during", "currinyg must never be hijacked to during");
    }
    if let Some((td, _)) = det.suggest_context_typo(&k_using, &k_curr, Layout::Us, &[]) {
        assert_ne!(td.to_text, "during", "currinyg must never be hijacked to during in ctx");
    }
}

#[test]
fn timed_oov_contractions_hyphens_split_swap_echo_and_trigram_guards() {
    use retype::detector_space_ctx::suggest_trigram_context_typo;
    use retype::timing::{TimedKey, WordTiming};

    let det = detector();

    let make_word_timing = |word: &str, ikis: &[u64], holds: &[Option<u64>]| -> WordTiming {
        let ks = string_to_keystrokes(word, Layout::Us).unwrap();
        let mut keys = Vec::new();
        let mut t_us = 1_000_000u64;
        for (i, k) in ks.iter().enumerate() {
            if i > 0 {
                t_us += ikis[i - 1] * 1000;
            }
            let mut tk = TimedKey::new(k.code, k.shift, t_us);
            if let Some(Some(h)) = holds.get(i) {
                tk.up_us = Some(t_us + h * 1000);
            }
            keys.push(tk);
        }
        WordTiming::new(keys, Some(t_us + 80_000), 100.0, Some(100.0), None)
    };

    // 1. Timed edit-site rollover in `resolve_oov` disambiguates 4-char low-Zipf web-noise
    //    (`what to saty` -> `say` with 6ms `t-y` rollover, while clean steady timing stays safe).
    {
        let prev: Vec<String> = ["she", "forgot", "what"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let pk = string_to_keystrokes("to", Layout::Us).unwrap();
        let ck = string_to_keystrokes("saty", Layout::Us).unwrap();
        let t_mash = make_word_timing("saty", &[260, 185, 6], &[Some(200), Some(180), None, Some(95)]);
        let t_clean = make_word_timing("saty", &[110, 105, 115], &[Some(90), Some(90), Some(90), Some(90)]);
        let fixed = det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &prev, None, Some(&t_mash));
        assert_eq!(fixed.map(|(d, p)| (d.to_text, p)), Some(("say".to_string(), false)));
        assert!(
            det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &prev, None, Some(&t_clean))
                .is_none(),
            "clean steady timing must not over-correct 4-char low-Zipf token"
        );
    }

    // 2. Contextual contraction internal echo (`ist's` -> `it's`, `thast's` -> `that's`)
    //    while strictly preserving real English possessives (including `hue's`).
    for (prev, last, typed, expected) in [
        (&["i", "think"][..], "that", "ist's", "it's"),
        (&["we"][..], "think", "thast's", "that's"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(last, Layout::Us).unwrap();
        let ck = string_to_keystrokes(typed, Layout::Us).unwrap();
        let fix = det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &pv, None, None);
        assert_eq!(
            fix.map(|(d, p)| (d.to_text, p)),
            Some((expected.to_string(), false)),
            "{last} {typed}"
        );
    }
    for (prev, last, poss) in [
        (&["check", "the"][..], "where", "list's"),
        (&["check", "the"][..], "where", "artist's"),
        (&["check", "the"][..], "where", "fist's"),
        (&["check", "the"][..], "where", "guest's"),
        (&["check", "the"][..], "where", "host's"),
        (&["check", "the"][..], "where", "post's"),
        (&["check", "the"][..], "where", "cost's"),
        (&["check", "the"][..], "where", "left's"),
        (&["check", "the"][..], "where", "belt's"),
        (&["check", "the"][..], "where", "MIT's"),
        (&["check", "the"][..], "where", "IST's"),
        (&["i"][..], "think", "hue's"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(last, Layout::Us).unwrap();
        let ck = string_to_keystrokes(poss, Layout::Us).unwrap();
        assert!(
            det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &pv, None, None)
                .is_none(),
            "possessive must stay untouched in context: {last} {poss}"
        );
    }

    // 3. `resolve_oov` cliff smoothings: 6-char 2-edit (`bttere` -> `better`),
    //    7->6 low-cost 3-op (`misewsd` -> `missed`), long prefix truncation (`understan` -> `understand`).
    for (prev, last, typed, expected) in [
        (&["tell", "us", "if"][..], "it's", "bttere", "better"),
        (&["perhaps"][..], "i", "misewsd", "missed"),
        (&["they", "never"][..], "really", "understan", "understand"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(last, Layout::Us).unwrap();
        let ck = string_to_keystrokes(typed, Layout::Us).unwrap();
        let fix = det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &pv, None, None);
        assert_eq!(
            fix.map(|(d, p)| (d.to_text, p)),
            Some((expected.to_string(), false)),
            "{last} {typed}"
        );
    }

    // 4. 4-char low-Zipf cross-space trailing-letter echo (`app pand` -> `app and`),
    //    while preserving real 4-char words.
    {
        let prev: Vec<String> = ["install", "the", "new"].iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes("app", Layout::Us).unwrap();
        let ck = string_to_keystrokes("pand", Layout::Us).unwrap();
        let fix = det.suggest_space_shift_typo_timed(&pk, &ck, Layout::Us, &prev, None, None);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some("app and"));

        let ck_safe = string_to_keystrokes("plan", Layout::Us).unwrap();
        assert!(
            det.suggest_space_shift_typo_timed(&pk, &ck_safe, Layout::Us, &prev, None, None)
                .is_none()
        );
    }

    // 5. Hyphenated prose compound 1-edit fix (`eruslt-based` -> `result-based`, `well-knwon` -> `well-known`)
    //    while excluding CLI flags, code tokens, and valid compounds.
    for (bad, good) in [
        ("eruslt-based", "result-based"),
        ("well-knwon", "well-known"),
        ("proejct-wide", "project-wide"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Us, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "{bad}"
        );
    }
    for safe_hyph in [
        "--dry-run", "--no-verify", "utf-8", "well-known", "x-ray", "foo-bar", "pre-commit",
        "anti-virus", "kebab-case", "role-play", "self-hosted", "open-source",
    ] {
        let ks = string_to_keystrokes(safe_hyph, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "hyphenated token must stay untouched: {safe_hyph}"
        );
    }

    // 6. Bounded missing-space + 1-swap (`i'm notusre` -> `not sure`, `i want tohlep` -> `to help`).
    for (prev, merged, expected) in [
        (&["i'm"][..], "notusre", "not sure"),
        (&["i", "want"][..], "tohlep", "to help"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let ks = string_to_keystrokes(merged, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_missing_space_typo_timed(&ks, Layout::Us, &pv, None)
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected),
            "{merged}"
        );
    }

    // 7. Trigram leading-slip 3->2 into top function words (`sure sif it's` -> `if`, `for you wto look` -> `to`)
    //    while protecting real 3-char words and tech acronyms.
    for (prev, typed, next, expected) in [
        (&["we", "are", "not", "sure"][..], "sif", "it's", "if it's"),
        (&["here", "is", "a", "link", "for", "you"][..], "wto", "look", "to look"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(typed, Layout::Us).unwrap();
        let nk = string_to_keystrokes(next, Layout::Us).unwrap();
        assert_eq!(
            suggest_trigram_context_typo(&det, &pk, &nk, Layout::Us, &pv)
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected),
            "{typed}"
        );
    }
    for safe3 in ["git", "cli", "sdk", "api", "sql", "cpu", "gif", "bin", "kit", "wit", "tin", "cat"] {
        let pv: Vec<String> = ["i'm", "not", "sure"].iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(safe3, Layout::Us).unwrap();
        let nk = string_to_keystrokes("it's", Layout::Us).unwrap();
        assert!(
            suggest_trigram_context_typo(&det, &pk, &nk, Layout::Us, &pv).is_none(),
            "3-char word/acronym must stay untouched in trigram: {safe3}"
        );
    }
}

#[test]
fn resolve_oov_7char_lowcost_3op_5char_and_leading_swap_recovery() {
    let det = detector();

    // Positive synthetic cases: 7-char strictly-OOV low-cost 3-op typos targeting common 5-char
    // English words (both matching-first-char and leading-transposition anchors).
    for (prev, last, typed, expected) in [
        (&["on"][..], "the", "ohteeer", "other"),
        (&["pick", "the"][..], "one", "hwihchh", "which"),
        (&["i", "know"][..], "you", "owulddd", "would"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(last, Layout::Us).unwrap();
        let ck = string_to_keystrokes(typed, Layout::Us).unwrap();
        let fix = det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &pv, None, None);
        assert_eq!(
            fix.map(|(d, p)| (d.to_text, p)),
            Some((expected.to_string(), false)),
            "{last} {typed}"
        );
    }

    // Negative 0-FP guards: 7-char OOV technical identifiers, foreign Latin-script words,
    // and lowercase proper-noun possessives must stay untouched even in strong English context.
    for (prev, last, safe_tok) in [
        (&["we", "need"][..], "to", "kubectl"),
        (&["check", "the"][..], "new", "systemd"),
        (&["check", "the"][..], "new", "graphql"),
        (&["i", "think"][..], "that", "trabajo"),
        (&["he", "told"][..], "me", "bonjour"),
        (&["they", "want"][..], "to", "braucht"),
        (&["i", "think"][..], "that", "shlomit"),
        (&["i", "think"][..], "that", "yonatan"),
        (&["i'm", "not", "sure"][..], "if", "irit's"),
        (&["i'm", "not", "sure"][..], "if", "idit's"),
        (&["i'm", "not", "sure"][..], "if", "amit's"),
        (&["i'm", "not", "sure"][..], "if", "orit's"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(last, Layout::Us).unwrap();
        let ck = string_to_keystrokes(safe_tok, Layout::Us).unwrap();
        assert!(
            det.suggest_context_typo_timed(&pk, &ck, Layout::Us, &pv, None, None)
                .is_none(),
            "safe 7-char / proper-noun token must stay untouched in context: {last} {safe_tok}"
        );
    }
}

#[test]
fn context_rerank_preserves_dominant_edit2_and_disambiguates_rivals() {
    let det = detector();

    // Positive: dominant edit2 typos must not be dropped to KEEP when preceded by English context
    // just because a more-distant rival is a single frequent BPE token in ContextGRULM.
    for (prev, typed, expected) in [
        (&[][..], "proviodedrs", "providers"),
        (&["the"][..], "proviodedrs", "providers"),
        (&["the", "various"][..], "proviodedrs", "providers"),
        (&["cloud"][..], "proviodedrs", "providers"),
        (&["the", "various"][..], "archtiectrues", "architectures"),
        (&["the", "various"][..], "depednencies", "dependencies"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let ks = string_to_keystrokes(typed, Layout::Us).unwrap();
        let fix = det.suggest_minor_typo(&ks, Layout::Us, &pv);
        assert_eq!(
            fix.map(|d| d.to_text).as_deref(),
            Some(expected),
            "prev={prev:?} typed={typed}"
        );
    }

    // Context disambiguation still works among lexically competitive candidates.
    let pred_form = det
        .typo_en
        .predict_with_context(
            "fomr",
            0.0,
            &det.lm_en,
            det.ctx_en.as_ref(),
            &["fill".into(), "out".into(), "the".into()],
            None,
            16,
        )
        .unwrap();
    assert_eq!(pred_form.target, "form");
    let pred_from = det
        .typo_en
        .predict_with_context(
            "fomr",
            0.0,
            &det.lm_en,
            det.ctx_en.as_ref(),
            &["came".into(), "back".into()],
            None,
            16,
        )
        .unwrap();
    assert_eq!(pred_from.target, "from");

    // Negative / 0-FP guards: ambiguous typos, real OOV/foreign/tech words, and 2-char omissions
    // that collide with real English words must stay untouched in context.
    for (prev, safe_tok) in [
        (&["she", "always"][..], "mnaagres"),
        (&["the", "team"][..], "mnaagres"),
        (&["the", "various"][..], "proviers"),
        (&["the", "various"][..], "membres"),
        (&["the", "various"][..], "desarrollo"),
        (&["the", "various"][..], "compativel"),
        (&["the", "various"][..], "interruzione"),
        (&["the", "various"][..], "keybinding"),
        (&["the"][..], "folksiest"),
        (&[][..], "autonously"),
        (&["the", "agent", "runs"][..], "autonously"),
    ] {
        let pv: Vec<String> = prev.iter().map(|s| (*s).to_string()).collect();
        let ks = string_to_keystrokes(safe_tok, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &pv).is_none(),
            "must stay untouched: prev={prev:?} tok={safe_tok}"
        );
    }
}

#[test]
fn neural_oov_contractions_hebrew_triples_sofit_shift_and_compound_echo_fixes() {
    let det = detector();

    // 1. `neural-oov` must not hijack 1-edit transpositions or 1-char deletions of
    //    attested z>=1.8 words into distant 2-3 edit higher-frequency words.
    for (earlier, last, typed, forbidden) in [
        (&["it", "was"][..], "very", "clukcing", "clicking"),
        (&["it", "was"][..], "very", "congrazt", "contrast"),
        (&["it", "was"][..], "very", "lpacated", "located"),
        (&["it", "was"][..], "very", "rfeeborn", "reborn"),
        (&["they", "will"][..], "be", "fereborn", "reborn"),
        (&["it", "was"][..], "very", "medigdap", "medical"),
        (&["we"][..], "will", "medigdap", "medical"),
        (&["we"][..], "will", "artistta", "artists"),
    ] {
        let pv: Vec<String> = earlier.iter().map(|s| (*s).to_string()).collect();
        let pk = string_to_keystrokes(last, Layout::Us).unwrap();
        let ck = string_to_keystrokes(typed, Layout::Us).unwrap();
        if let Some((td, false)) = det.suggest_context_typo(&pk, &ck, Layout::Us, &pv) {
            assert_ne!(
                td.to_text, forbidden,
                "{last} {typed} must not be hijacked to {forbidden}"
            );
        }
    }

    // 2. Closed-list `EN_CONTRACTIONS` 2-edit recovery: swap + apostrophe-shift and
    //    2 disjoint swaps (+ optional ±1 apostrophe shift), preserving capitalization.
    for (bad, good) in [
        ("woudl'tn", "wouldn't"),
        ("shoudl'nt", "shouldn't"),
        ("does'tn", "doesn't"),
        ("coudl'tn", "couldn't"),
        ("has'tn", "hasn't"),
        ("hsoudln't", "shouldn't"),
        ("was'tn", "wasn't"),
        ("did'tn", "didn't"),
        ("do'tn", "don't"),
        ("Woudl'tn", "Wouldn't"),
        ("Does'tn", "Doesn't"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Us, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "{bad}"
        );
    }
    for safe_apos in [
        "ain't", "y'all", "'tis", "o'clock", "ma'am", "list's", "host's", "hue's", "irit's",
        "don't", "wouldn't", "shouldn't",
    ] {
        let ks = string_to_keystrokes(safe_apos, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "apostrophe token must stay untouched: {safe_apos}"
        );
    }

    // 3. Hebrew triple-repeat typos with low web-noise frequency (`0 < cur_z <= 1.6`)
    //    while keeping valid Hebrew words and 4-char trailing expressive elongations safe.
    for (bad, good) in [
        ("הייינו", "היינו"),
        ("היייתה", "הייתה"),
        ("עדייין", "עדיין"),
        ("שנתייים", "שנתיים"),
        ("חיייב", "חייב"),
        ("ענייין", "עניין"),
        ("קייים", "קיים"),
        ("בגללל", "בגלל"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Il).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Il, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "{bad}"
        );
    }
    for safe_he in ["היינו", "הייתה", "עדיין", "ממנה", "ללמוד", "זההה", "פייי", "כללל"] {
        let ks = string_to_keystrokes(safe_he, Layout::Il).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Il, &[]).is_none(),
            "Hebrew token must stay untouched: {safe_he}"
        );
    }

    // 4. Hebrew early-space shift leaving an orthographically impossible leading final-sofit
    //    (including visual-RTL web-noise `l2` and `3.6 <= zb < 3.8`), plus single-char merge.
    for (w1, w2, expected) in [
        ("עדיי", "ןלא", "עדיין לא"),
        ("אנשי", "םאגודות", "אנשים אגודות"),
        ("אנשי", "םאוניות", "אנשים אוניות"),
        ("שלו", "םלך", "שלום לך"),
        ("יכולי", "םלהיות", "יכולים להיות"),
        ("שלו", "ם", "שלום"),
    ] {
        let k1 = string_to_keystrokes(w1, Layout::Il).unwrap();
        let k2 = string_to_keystrokes(w2, Layout::Il).unwrap();
        assert_eq!(
            det.suggest_space_shift_typo(&k1, &k2, Layout::Il, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected),
            "{w1} {w2}"
        );
    }
    for (w1, w2) in [
        ("שלום", "לך"),
        ("אנשים", "אחרים"),
        ("עדיין", "לא"),
        ("אתם", "יודעים"),
        ("שלו", "םג"),
    ] {
        let k1 = string_to_keystrokes(w1, Layout::Il).unwrap();
        let k2 = string_to_keystrokes(w2, Layout::Il).unwrap();
        assert!(
            det.suggest_space_shift_typo(&k1, &k2, Layout::Il, &[])
                .is_none(),
            "Hebrew pair must stay untouched: {w1} {w2}"
        );
    }

    // 5. 8+ char OOV internal echo insertions across `is_strong_compound` when missing-space
    //    splitting does not apply, while preserving non-echo compounds, missing-space merges,
    //    TitleCase, and 12+ char European cognates.
    for (bad, good) in [
        ("thingking", "thinking"),
        ("happenend", "happened"),
        ("everynone", "everyone"),
        ("serveice", "service"),
        ("hitstory", "history"),
        ("actuallay", "actually"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Us, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "{bad}"
        );
    }
    // Genuine missing-space merges (`forevery` -> `for every`, `tofacebook` -> `to facebook`)
    // must still split cleanly instead of being rewritten by single-word typo rules.
    for (merged, expected_split) in [("tofacebook", "to facebook"), ("userknowing", "user knowing")]
    {
        let ks = string_to_keystrokes(merged, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "missing-space merge must not be hijacked by minor typo: {merged}"
        );
        assert_eq!(
            det.suggest_missing_space_typo(&ks, Layout::Us)
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected_split),
            "{merged}"
        );
    }
    for safe_en in [
        "understake",
        "downaside",
        "notebrook",
        "Thingking",
        "tailscale",
        "keybinding",
        "worktree",
        "spreadsheet",
        "konfiguration",
        "organizacion",
        "administracion",
        "implementacion",
        "convencional",
    ] {
        let ks = string_to_keystrokes(safe_en, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "word must stay untouched: {safe_en}"
        );
    }
}

#[test]
fn standalone_two_char_bos_prior_catches_fi_and_guards_context_and_fps() {
    let det = detector();

    // Positive standalone (ctx == 0) in both bilingual and trilingual configurations
    for layouts in [
        &[Layout::Us, Layout::Il][..],
        &[Layout::Us, Layout::Il, Layout::Ru][..],
    ] {
        for (typed, expected) in [
            ("fi", "כן"),
            ("fi/", "כן."),
            ("fi'", "כן,"),
            ("fi!", "כן!"),
            ("fi?", "כן?"),
            ("nh", "מי"),
            ("nh?", "מי?"),
            ("tl", "אך"),
        ] {
            let ks = string_to_keystrokes(typed, Layout::Us).unwrap();
            let dec = det
                .detect_switch(&ks, Layout::Us, layouts, 0)
                .unwrap_or_else(|| panic!("expected US->IL switch for {typed:?} ({layouts:?})"));
            assert_eq!(dec.to_layout, Layout::Il, "{typed}");
            assert_eq!(dec.to_text, expected, "{typed}");
        }

        for (typed, expected) in [("מם", "no"), ("מם!", "no!"), ("מם?", "no?")] {
            let ks = string_to_keystrokes(typed, Layout::Il).unwrap();
            let dec = det
                .detect_switch(&ks, Layout::Il, layouts, 0)
                .unwrap_or_else(|| panic!("expected IL->US switch for {typed:?} ({layouts:?})"));
            assert_eq!(dec.to_layout, Layout::Us, "{typed}");
            assert_eq!(dec.to_text, expected, "{typed}");
        }
    }

    // Context protection: never fire when prior same-layout context exists
    let us_il = [Layout::Us, Layout::Il];
    for ctx in [1, 3] {
        for typed in ["fi", "fi/", "nh", "tl"] {
            let ks = string_to_keystrokes(typed, Layout::Us).unwrap();
            assert!(
                det.detect_switch(&ks, Layout::Us, &us_il, ctx).is_none(),
                "must stay US with context={ctx}: {typed}"
            );
        }
        let ks_mem = string_to_keystrokes("מם", Layout::Il).unwrap();
        assert!(
            det.detect_switch(&ks_mem, Layout::Il, &us_il, ctx).is_none(),
            "must stay IL with context={ctx}: מם"
        );
    }

    // Layout isolation: EN-only and EN+RU never emit switches for fi/nh/tl
    for layouts in [&[Layout::Us][..], &[Layout::Us, Layout::Ru][..]] {
        for typed in ["fi", "nh", "tl"] {
            let ks = string_to_keystrokes(typed, Layout::Us).unwrap();
            assert!(
                det.detect_switch(&ks, Layout::Us, layouts, 0).is_none(),
                "must not switch {typed:?} under {layouts:?}"
            );
        }
    }

    // Prefix / continuation safety: typing further never triggers mid-word switch
    for prefix in [
        "fi", "fil", "file", "find", "fix", "firs", "first", "fini", "finish", "filt", "filter",
    ] {
        let ks = string_to_keystrokes(prefix, Layout::Us).unwrap();
        assert!(
            det.detect_prefix(&ks, Layout::Us, &us_il, 0).is_none(),
            "must not mid-word switch prefix {prefix:?}"
        );
    }

    // Negative 0-FP guards at ctx == 0
    for safe_us in [
        "ci", "kv", "cv", "pv", "gs", "cu", "vo", "fl", "rc", "kc", "ct", "sh", "vi", "ph", "ha",
        "re", "go", "do", "to", "si", "id", "fo", "yo", "ah", "no", "ok", "hi", "if", "in", "is",
        "it", "wi-fi", "sci-fi", "hi-fi", "lo-fi", "fi,", "fi.", "fi;", "fi:", "(fi)", "\"fi\"",
        "Fi", "FI", "NH", "TL", "file", "find", "fix", "first", "finish",
    ] {
        let ks = string_to_keystrokes(safe_us, Layout::Us).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Us, &us_il, 0).is_none(),
            "false positive US->IL switch on {safe_us:?}"
        );
    }
    for safe_il in ["דם", "שד", "שא", "שמ", "נק", "נט", "גם", "עם", "אם", "וד"] {
        let ks = string_to_keystrokes(safe_il, Layout::Il).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Il, &us_il, 0).is_none(),
            "false positive IL->US switch on {safe_il:?}"
        );
    }

    drop(det);

    // Ignore-list safety
    let det_ign = LanguageDetector::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("models"),
        2,
        ["fi".to_owned()].into_iter().collect(),
    )
    .unwrap();
    let ks_fi = string_to_keystrokes("fi", Layout::Us).unwrap();
    assert!(det_ign.detect_switch(&ks_fi, Layout::Us, &us_il, 0).is_none());
}

#[test]
fn long_oov_us_to_il_switches_with_english_context_and_guards_fps() {
    let det = detector();
    let us_il = [Layout::Us, Layout::Il];

    // Positive: 6+ char OOV US-layout gibberish mapping to an attested Hebrew word
    // switches even after English context words (symmetric with IL->US ctx>=1 margin cap).
    for (typed_us, expected_he) in [("eurbpkex", "קורנפלקס"), ("pruheyho", "פרויקטים")] {
        let ks = string_to_keystrokes(typed_us, Layout::Us).unwrap();
        let dec = det
            .detect_switch(&ks, Layout::Us, &us_il, 1)
            .unwrap_or_else(|| panic!("expected US->IL switch at ctx=1 for {typed_us:?}"));
        assert_eq!(dec.to_layout, Layout::Il);
        assert_eq!(dec.to_text, expected_he);
    }

    // Negative 0-FP guards at ctx=1: OOV tech/code/foreign/English words must never switch.
    for safe_us in [
        "graphql",
        "kubectl",
        "webpack",
        "pyproject",
        "tsconfig",
        "symlinks",
        "subshell",
        "schnitzel",
        "croissant",
        "cappuccino",
        "shakshuka",
    ] {
        let ks = string_to_keystrokes(safe_us, Layout::Us).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Us, &us_il, 1).is_none(),
            "false positive US->IL switch at ctx=1 on {safe_us:?}"
        );
    }
}

#[test]
fn en_3char_internal_omission_and_long_smooth_adj_insertion_with_0fp_guards() {
    let det = detector();

    // Positive standalone fixes
    for (input, expected) in [("tht", "that"), ("expland", "expand")] {
        let ks = string_to_keystrokes(input, Layout::Us).unwrap();
        let fix = det.suggest_minor_typo(&ks, Layout::Us, &[]);
        assert_eq!(fix.map(|d| d.to_text).as_deref(), Some(expected), "{input}");
    }

    // Positive in-sentence context fixes (and surrounding words remain untouched)
    for (sentence, expected_words) in [
        ("the tools tht help", &["the", "tools", "that", "help"][..]),
        (
            "please expland the suite",
            &["please", "expand", "the", "suite"][..],
        ),
    ] {
        let mut prev: Vec<String> = Vec::new();
        let mut out: Vec<String> = Vec::new();
        for tok in sentence.split_whitespace() {
            let ks = string_to_keystrokes(tok, Layout::Us).unwrap();
            let resolved = det
                .suggest_minor_typo(&ks, Layout::Us, &prev)
                .map_or_else(|| tok.to_owned(), |d| d.to_text);
            prev.push(resolved.clone());
            out.push(resolved);
        }
        assert_eq!(out, expected_words, "{sentence}");
    }

    // Negative 0-FP guards: real words, abbreviations, attested-stem derivatives, and TitleCase
    for word in [
        "jut", "frm", "thn", "wth", "abt", "tme", "thm", "ovr", "bck", "perter", "dearths",
        "wriest", "appliers", "quoited", "irtish", "Tht", "Expland",
    ] {
        let ks = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "must stay untouched: {word}"
        );
    }
}

#[test]
fn en_5char_oov_swap_and_tech_suffix_0fp_guards() {
    let det = detector();
    let w2z = &det.typo_en.index.word_to_zipf;

    // 3-char tech-suffix stems require stem_z >= 2.6 ("cah" z=2.40 is rejected),
    // while real 3-char stems ("api" z=3.68, "dev" z=3.76, "git" z=3.36) and
    // 4+ char stems with z >= 2.4 ("json" z=2.75, "tokio" z=2.53) remain protected.
    assert!(!is_valid_morph_form("cahts", Layout::Us, w2z, false));
    for tech in ["apits", "devts", "gitjs", "jsonts", "tokiots"] {
        assert!(
            is_valid_morph_form(tech, Layout::Us, w2z, false),
            "expected tech-suffix identifier to stay protected: {tech}"
        );
    }

    // Positive standalone fix
    let ks_cahts = string_to_keystrokes("cahts", Layout::Us).unwrap();
    let fix = det.suggest_minor_typo(&ks_cahts, Layout::Us, &[]);
    assert_eq!(fix.map(|d| d.to_text).as_deref(), Some("chats"));

    // Positive in-sentence context fix (surrounding words remain untouched)
    let sentence = "there are many cahts here";
    let mut prev: Vec<String> = Vec::new();
    let mut out: Vec<String> = Vec::new();
    for tok in sentence.split_whitespace() {
        let ks = string_to_keystrokes(tok, Layout::Us).unwrap();
        let resolved = det
            .suggest_minor_typo(&ks, Layout::Us, &prev)
            .map_or_else(|| tok.to_owned(), |d| d.to_text);
        prev.push(resolved.clone());
        out.push(resolved);
    }
    assert_eq!(out, ["there", "are", "many", "chats", "here"]);

    // Negative 0-FP guards: real OOV/attested words, qutoa, and tech-suffix identifiers
    for word in [
        "slily", "qutoa", "casts", "carts", "cats", "apits", "devts", "gitjs", "jsonts", "tokiots",
    ] {
        let ks = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "must stay untouched: {word}"
        );
    }
}
