//! Exercise the public detector with the shipped dictionaries and neural models.
use retype::detector::LanguageDetector;
use retype::keycodes::{string_to_keystrokes, Layout};
use std::path::Path;

fn detector() -> LanguageDetector {
    LanguageDetector::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("models"),
        2,
        ["sotry".to_owned()].into_iter().collect(),
    )
    .unwrap()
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
