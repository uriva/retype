//! Integration & zero-FP tests for offline English <-> Russian (QWERTY <-> ЙЦУКЕН) layout switching.

use retype::detector::LanguageDetector;
use retype::keycodes::{render_keystrokes, string_to_keystrokes, Layout};
use rustc_hash::FxHashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

fn models_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("models")
}

fn detector() -> MutexGuard<'static, LanguageDetector> {
    static DETECTOR: OnceLock<Mutex<LanguageDetector>> = OnceLock::new();
    DETECTOR
        .get_or_init(|| {
            Mutex::new(LanguageDetector::load(&models_dir(), 2, FxHashSet::default()).unwrap())
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[test]
fn russian_keymap_roundtrip_including_punctuation_cyrillic_keys() {
    let pairs = [
        ("ghbdtn", "привет"),
        ("Ghbdtn", "Привет"),
        ("rfr", "как"),
        ("ltkf", "дела"),
        ("[jhjij", "хорошо"),
        ("{jhjij", "Хорошо"),
        ("ghjuhfvvf", "программа"),
        (",jkmit", "больше"),
        (";bpym", "жизнь"),
        ("'nj", "это"),
        ("k.,jdm", "любовь"),
        ("j,]trn", "объект"),
        ("`krf", "ёлка"),
        ("ghbdtn/", "привет."),
    ];
    for (us, ru) in pairs {
        let ks_from_us = string_to_keystrokes(us, Layout::Us).expect(us);
        assert_eq!(
            render_keystrokes(&ks_from_us, Layout::Ru),
            ru,
            "US->RU {us}"
        );

        let ks_from_ru = string_to_keystrokes(ru, Layout::Ru).expect(ru);
        assert_eq!(
            render_keystrokes(&ks_from_ru, Layout::Us),
            us,
            "RU->US {ru}"
        );
    }

    // Uppercase shifted punctuation-letter Cyrillic equivalents
    let shifted_pairs = [
        ("{kt,", "Хлеб"),
        (":bpym", "Жизнь"),
        ("\"nj", "Это"),
        ("<jkmit", "Больше"),
        (">hf", "Юра"),
        ("~krf", "Ёлка"),
        ("j,}trn", "обЪект"),
    ];
    for (us, ru) in shifted_pairs {
        let ks = string_to_keystrokes(us, Layout::Us).expect(us);
        assert_eq!(render_keystrokes(&ks, Layout::Ru), ru, "shifted {us}");
    }
}

#[test]
fn us_to_ru_wrong_layout_word_switches() {
    let det = detector();
    assert!(det.has_ru(), "Russian models must be loaded from models/");
    let layouts = [Layout::Us, Layout::Ru];

    for (typed_us, expected_ru) in [
        ("ghbdtn", "привет"),
        ("Ghbdtn", "Привет"),
        ("rfr", "как"),
        ("ltkf", "дела"),
        ("ltlf", "деда"),
        ("[jhjij", "хорошо"),
        ("{jhjij", "Хорошо"),
        ("ghjuhfvvf", "программа"),
        (",jkmit", "больше"),
        (";bpym", "жизнь"),
        ("'nj", "это"),
        ("k.,jdm", "любовь"),
        ("j,]trn", "объект"),
        ("`krf", "ёлка"),
        ("cgfcb,j", "спасибо"),
        ("ghbdtn/", "привет."),
        ("gjxtve", "почему"),
        ("ctujlyz", "сегодня"),
    ] {
        let ks = string_to_keystrokes(typed_us, Layout::Us).expect(typed_us);
        let dec = det.detect_switch(&ks, Layout::Us, &layouts, 0);
        assert_eq!(
            dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
            Some((Layout::Ru, expected_ru)),
            "Expected US->RU {typed_us:?} -> {expected_ru:?}, got {dec:?}"
        );
    }
}

#[test]
fn ru_to_us_wrong_layout_word_switches() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Ru];

    for (typed_ru, expected_us) in [
        ("руддщ", "hello"),
        ("Руддщ", "Hello"),
        ("цщкдв", "world"),
        ("еуые", "test"),
        ("сдш", "cli"),
        ("фзш", "api"),
        ("пше", "git"),
        ("гкд", "url"),
        ("ыыр", "ssh"),
        ("знерщт", "python"),
        ("пшерги", "github"),
    ] {
        let ks = string_to_keystrokes(typed_ru, Layout::Ru).expect(typed_ru);
        let dec = det.detect_switch(&ks, Layout::Ru, &layouts, 0);
        assert_eq!(
            dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
            Some((Layout::Us, expected_us)),
            "Expected RU->US {typed_ru:?} -> {expected_us:?}, got {dec:?}"
        );
    }

    // Slash command typed in Russian layout (`.рудз` -> `/help`)
    let ks_cmd = string_to_keystrokes(".рудз", Layout::Ru).unwrap();
    let dec_cmd = det.detect_switch(&ks_cmd, Layout::Ru, &layouts, 0);
    assert_eq!(
        dec_cmd.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
        Some((Layout::Us, "/help"))
    );
}

#[test]
fn russian_mid_word_sequence_and_back_correction() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Ru];

    // Live mid-word prefix switching (both directions)
    for (from_lay, typed, to_lay, expected) in [
        (Layout::Us, "ghbdt", Layout::Ru, "приве"),
        (Layout::Us, "ghjuh", Layout::Ru, "прогр"),
        (Layout::Ru, "рудд", Layout::Us, "hell"),
        (Layout::Ru, "цщкд", Layout::Us, "worl"),
    ] {
        let ks = string_to_keystrokes(typed, from_lay).expect(typed);
        let dec = det.detect_prefix(&ks, from_lay, &layouts, 0);
        assert_eq!(
            dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
            Some((to_lay, expected)),
            "Expected mid-word {typed:?} -> {expected:?}, got {dec:?}"
        );
    }

    // Multi-word sequence detection
    let seq_words: Vec<_> = ["rfr", "ltkf"]
        .into_iter()
        .map(|w| string_to_keystrokes(w, Layout::Us).unwrap())
        .collect();
    let seq_dec = det.detect_sequence(&seq_words, Layout::Us, &layouts, 0);
    assert_eq!(
        seq_dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
        Some((Layout::Ru, "как дела"))
    );

    // Retroactive 1-char Russian preposition back-correction (`d` -> `в`, `z` -> `я`)
    for (prev_us, expected_ru) in [("d", "в"), ("z", "я"), ("b", "и")] {
        let prev_ks = string_to_keystrokes(prev_us, Layout::Us).unwrap();
        let fixed =
            det.back_correct_keys(&prev_ks, Layout::Us, Layout::Ru, false, 0, Some("привет"));
        assert_eq!(
            fixed
                .as_ref()
                .map(|ks| render_keystrokes(ks, Layout::Ru))
                .as_deref(),
            Some(expected_ru),
            "Expected back-correction {prev_us:?} -> {expected_ru:?}"
        );
    }
}

#[test]
fn trilingual_us_il_ru_switches_to_the_right_target_layout() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Il, Layout::Ru];

    for (from_lay, typed, expected_lay, expected_text) in [
        (Layout::Us, "akuo", Layout::Il, "שלום"),
        (Layout::Us, "ghbdtn", Layout::Ru, "привет"),
        (Layout::Us, "[jhjij", Layout::Ru, "хорошо"),
        (Layout::Il, "יקךךם", Layout::Us, "hello"),
        (Layout::Ru, "руддщ", Layout::Us, "hello"),
    ] {
        let ks = string_to_keystrokes(typed, from_lay).expect(typed);
        let dec = det.detect_switch(&ks, from_lay, &layouts, 0);
        assert_eq!(
            dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
            Some((expected_lay, expected_text)),
            "Trilingual {typed:?} expected ({expected_lay:?}, {expected_text:?}), got {dec:?}"
        );
    }
}

#[test]
fn en_only_and_en_he_configs_never_emit_russian_switches() {
    let det = detector();
    let en_only = [Layout::Us];
    let en_he = [Layout::Us, Layout::Il];

    for word in [
        "ghbdtn",
        "rfr",
        "ltkf",
        "[jhjij",
        "ghjuhfvvf",
        ",jkmit",
        ";bpym",
        "'nj",
    ] {
        let ks = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Us, &en_only, 0).is_none(),
            "EN-only must never switch {word:?}"
        );
        if let Some(dec) = det.detect_switch(&ks, Layout::Us, &en_he, 0) {
            assert_ne!(
                dec.to_layout,
                Layout::Ru,
                "EN+HE must never emit Layout::Ru for {word:?}"
            );
        }
        if let Some(dec) = det.detect_prefix(&ks, Layout::Us, &en_he, 0) {
            assert_ne!(
                dec.to_layout,
                Layout::Ru,
                "EN+HE mid-word must never emit Layout::Ru for {word:?}"
            );
        }
    }
}

#[test]
fn zero_false_positives_when_russian_is_enabled() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Ru];

    // Real English words, short abbreviations, English typos (should be typo-fixed, not flipped to RU),
    // code identifiers, URLs, paths, CLI flags, 1-letter + punct, and European words.
    let must_stay_us = [
        // Common & low-Zipf English
        "hello",
        "world",
        "retype",
        "keyboard",
        "layout",
        "rust",
        "cargo",
        "linux",
        "macos",
        "windows",
        "offline",
        "privacy",
        "local",
        "the",
        "and",
        "for",
        "you",
        "with",
        "that",
        "from",
        "this",
        "have",
        "are",
        "not",
        "but",
        "what",
        "all",
        "were",
        "when",
        "can",
        "trough",
        "rook",
        "tart",
        "latte",
        "north-east",
        "sectionality",
        "unpredictably",
        // Common English typos that must NOT be misclassified as Russian
        "teh",
        "yuo",
        "wroks",
        "definately",
        "btho",
        "hteh",
        "fpr",
        "rhe",
        "supprt",
        "fopr",
        // Code, CLI flags, paths, URLs, vim commands, 1-letter fragments
        "user_id",
        "camelCase",
        "getElementById",
        "foo_bar",
        "src",
        "git",
        "npm",
        "ssh",
        "cfg",
        "tmp",
        "vec",
        "ptr",
        "len",
        "idx",
        "ctx",
        "env",
        "api",
        "cli",
        "sdk",
        "sql",
        "juxt(",
        "foo[",
        "bar{",
        "jq",
        "rg",
        "fd",
        "gh",
        "--layout",
        "-rf",
        "./install.sh",
        "~/config",
        ":wq",
        ":q",
        "https://example.com",
        "a,",
        "e.",
        "j,",
        "b.",
        "o,",
        // European Latin-script words (FR, ES, DE, IT, PT)
        "bonjour",
        "merci",
        "avec",
        "pour",
        "developpement",
        "hola",
        "gracias",
        "pero",
        "como",
        "desarrollo",
        "danke",
        "nicht",
        "mehr",
        "schon",
        "ciao",
        "bene",
        "sono",
        "interruzione",
        "obrigado",
        "tudo",
        "muito",
        "possivel",
    ];

    for word in must_stay_us {
        let Some(ks) = string_to_keystrokes(word, Layout::Us) else {
            continue;
        };
        let dec = det.detect_switch(&ks, Layout::Us, &layouts, 0);
        assert!(
            dec.is_none(),
            "False positive US->RU switch on {word:?}: {dec:?}"
        );
        let mid = det.detect_prefix(&ks, Layout::Us, &layouts, 0);
        assert!(
            mid.is_none(),
            "False positive US->RU mid-word switch on {word:?}: {mid:?}"
        );
    }

    // Real Russian words stay Russian (never flipped to US)
    for ru_word in [
        "привет",
        "как",
        "дела",
        "хорошо",
        "программа",
        "спасибо",
        "жизнь",
        "больше",
        "любовь",
        "объект",
        "ёлка",
        "сегодня",
        "работа",
        "время",
        "человек",
        "система",
    ] {
        let ks = string_to_keystrokes(ru_word, Layout::Ru).expect(ru_word);
        let dec = det.detect_switch(&ks, Layout::Ru, &layouts, 0);
        assert!(
            dec.is_none(),
            "False positive RU->US switch on {ru_word:?}: {dec:?}"
        );
        // Russian typo detector stays disabled in MVP (zero risky RU typo rewrites)
        assert!(det.suggest_minor_typo(&ks, Layout::Ru, &[]).is_none());
    }
}

#[test]
fn optional_russian_models_missing_degrades_gracefully() {
    let tmp = std::env::temp_dir().join(format!("retype_no_ru_models_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let src = models_dir();
    for name in [
        "wordfreq_en.bin.gz",
        "wordfreq_he.bin.gz",
        "char_lm_en.npz",
        "char_lm_he.npz",
    ] {
        std::fs::copy(src.join(name), tmp.join(name)).unwrap();
    }

    let det = LanguageDetector::load(&tmp, 2, FxHashSet::default()).unwrap();
    assert!(!det.has_ru());
    // Must not panic when Layout::Ru is passed in available_layouts without RU models.
    let ks = string_to_keystrokes("ghbdtn", Layout::Us).unwrap();
    assert!(det
        .detect_switch(&ks, Layout::Us, &[Layout::Us, Layout::Ru], 0)
        .is_none());
    // EN/HE still work normally.
    let ks_he = string_to_keystrokes("akuo", Layout::Us).unwrap();
    assert_eq!(
        det.detect_switch(&ks_he, Layout::Us, &[Layout::Us, Layout::Il], 0)
            .map(|d| d.to_text)
            .as_deref(),
        Some("שלום")
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn timed_typo_helpers_return_none_without_panicking_for_russian() {
    let det = detector();
    let prev = string_to_keystrokes("привет", Layout::Ru).unwrap();
    let cur = string_to_keystrokes("привте", Layout::Ru).unwrap();
    let merged = string_to_keystrokes("какдела", Layout::Ru).unwrap();
    let ctx = vec!["сегодня".to_string()];

    assert!(det
        .suggest_minor_typo_timed(&cur, Layout::Ru, &ctx, None)
        .is_none());
    assert!(det
        .suggest_missing_space_typo_timed(&merged, Layout::Ru, &ctx, None)
        .is_none());
    assert!(det
        .suggest_space_shift_typo_timed(&prev, &cur, Layout::Ru, &ctx, None, None)
        .is_none());
    assert!(det
        .suggest_context_typo_timed(&prev, &cur, Layout::Ru, &ctx, None, None)
        .is_none());
}

#[test]
fn bug1_zero_fp_on_two_char_code_and_punct_tokens() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Ru];

    // Explicit 2-char code/punct tokens that previously switched to 2-char Russian fragments
    let explicit_2char = [
        "e[", "f[", "j[", "b[", "c[", "e;", "'a", "l'", "[f", ";t", "t`", "a,", "e.", "j,", "b.",
        "o,", "(b[", "e[/", "b[&", "e[)",
    ];
    for tok in explicit_2char {
        let ks = string_to_keystrokes(tok, Layout::Us).expect(tok);
        assert!(
            det.detect_switch(&ks, Layout::Us, &layouts, 0).is_none(),
            "2-char punct token {tok:?} must NOT switch to RU"
        );
        assert!(
            det.detect_prefix(&ks, Layout::Us, &layouts, 0).is_none(),
            "2-char punct token {tok:?} must NOT mid-word switch to RU"
        );
    }

    // Exhaustive sweep over all 2-char ASCII letter + punct / punct + letter pairs
    let puncts = "[]{}';:,./<>`~\"?!@$^&";
    for ch in 'a'..='z' {
        for p in puncts.chars() {
            for tok in [format!("{ch}{p}"), format!("{p}{ch}")] {
                let Some(ks) = string_to_keystrokes(&tok, Layout::Us) else {
                    continue;
                };
                assert!(
                    det.detect_switch(&ks, Layout::Us, &layouts, 0).is_none(),
                    "Exhaustive 2-char punct FP on {tok:?}"
                );
            }
        }
    }

    // Multi-word sequence of 2-char punct fragments must also stay US
    let seq: Vec<_> = ["e[", "f["]
        .into_iter()
        .map(|w| string_to_keystrokes(w, Layout::Us).unwrap())
        .collect();
    assert!(
        det.detect_sequence(&seq, Layout::Us, &layouts, 0).is_none(),
        "2-char punct sequence must NOT switch to RU"
    );

    // Valid 3+ char Russian words with punctuation keys and 2-char pure-letter words still switch
    for (typed_us, expected_ru) in [
        ("'nj", "это"),
        ("[jhjij", "хорошо"),
        ("vj;yj", "можно"),
        ("k.,k.", "люблю"),
        ("`krf", "ёлка"),
        ("e;t", "уже"),
        (";bpym", "жизнь"),
        (",jkmit", "больше"),
        ("yt", "не"),
        ("yf", "на"),
    ] {
        let ks = string_to_keystrokes(typed_us, Layout::Us).expect(typed_us);
        let dec = det.detect_switch(&ks, Layout::Us, &layouts, 0);
        assert_eq!(
            dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
            Some((Layout::Ru, expected_ru)),
            "Expected US->RU {typed_us:?} -> {expected_ru:?}, got {dec:?}"
        );
    }
}

#[test]
fn bug2_shifted_cyrillic_and_russian_punctuation_us_to_ru() {
    let det = detector();
    let us_ru = [Layout::Us, Layout::Ru];
    let trilingual = [Layout::Us, Layout::Il, Layout::Ru];
    let us_il = [Layout::Us, Layout::Il];

    let positive_cases = [
        ("<jkmit", "Больше"),
        (">hbq", "Юрий"),
        ("~krf", "Ёлка"),
        (":bpym", "Жизнь"),
        ("{jhjij", "Хорошо"),
        ("\"nj", "Это"),
        (">hf", "Юра"),
        ("ltkf&", "дела?"),
        ("rfr$", "как;"),
        ("ghbdtn^", "привет:"),
        ("@ghbdtn@", "\"привет\""),
        ("@ghbdtn", "\"привет"),
        ("ghbdtn@", "привет\""),
        ("ltkf&@", "дела?\""),
        ("<jkmit&", "Больше?"),
    ];

    for (typed_us, expected_ru) in positive_cases {
        let ks = string_to_keystrokes(typed_us, Layout::Us).expect(typed_us);
        for layouts in [us_ru.as_slice(), trilingual.as_slice()] {
            let dec = det.detect_switch(&ks, Layout::Us, layouts, 0);
            assert_eq!(
                dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
                Some((Layout::Ru, expected_ru)),
                "Expected US->RU {typed_us:?} -> {expected_ru:?} under {layouts:?}, got {dec:?}"
            );
        }
    }

    // Multi-word quoted Russian question (`"как дела?"`)
    let seq: Vec<_> = ["@rfr", "ltkf&@"]
        .into_iter()
        .map(|w| string_to_keystrokes(w, Layout::Us).unwrap())
        .collect();
    let seq_dec = det.detect_sequence(&seq, Layout::Us, &us_ru, 0);
    assert_eq!(
        seq_dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
        Some((Layout::Ru, "\"как дела?\""))
    );

    // EN+HE without Russian must never relax non-prose guards for RU shifted chars
    for tok in [
        "<jkmit", ">hbq", "~krf", ":bpym", "ltkf&", "rfr$", "ghbdtn^", "@ghbdtn@",
    ] {
        let ks = string_to_keystrokes(tok, Layout::Us).expect(tok);
        assert!(
            det.detect_switch(&ks, Layout::Us, &us_il, 0).is_none(),
            "EN+HE must keep {tok:?} untouched"
        );
    }

    // HTML tags, shell vars, emails, URLs, key:value, :emoji:, vim commands, code & ALL-CAPS acronyms
    let must_stay_us = [
        "<div>",
        "</div>",
        "<span>",
        "</span>",
        "<p>",
        "<br/>",
        "<T>",
        "<ID>",
        "<DIV>",
        "<SPAN>",
        "<Vec<u8>>",
        "x<y",
        "a>b",
        "a->b",
        "a=>b",
        "$HOME",
        "$PATH",
        "$USER",
        "$WT",
        "$foo",
        "${foo}",
        "foo$",
        "end$",
        "word$",
        "foo@bar.com",
        "user@example.org",
        "@user",
        "@admin",
        "@here",
        "@channel",
        "@hello@",
        "https://example.com",
        "http://localhost:8080",
        "~/config",
        "~/.bashrc",
        "~user",
        "key:value",
        "foo:bar",
        "std::vec",
        "vj:yj",
        ":emoji:",
        ":smile:",
        ":OK:",
        ":wq",
        ":q",
        ":q!",
        ":set",
        ":tab",
        "&mut",
        "&ref",
        "a&b",
        "foo&",
        "cmd&",
        "^foo",
        "a^b",
        "CFG",
        "SQL",
        "API",
        "CLI",
        "URL",
        "SSH",
        "HTTP",
        "JSON",
        "HTML",
    ];
    for tok in must_stay_us {
        let Some(ks) = string_to_keystrokes(tok, Layout::Us) else {
            continue;
        };
        for layouts in [us_ru.as_slice(), trilingual.as_slice()] {
            assert!(
                det.detect_switch(&ks, Layout::Us, layouts, 0).is_none(),
                "False positive on {tok:?} under {layouts:?}"
            );
            assert!(
                det.detect_prefix(&ks, Layout::Us, layouts, 0).is_none(),
                "False positive mid-word on {tok:?} under {layouts:?}"
            );
        }
    }
}

#[test]
fn bug3_russian_mid_word_prefix_and_ru_to_us_domain() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Ru];
    let trilingual = [Layout::Us, Layout::Il, Layout::Ru];

    // US->RU mid-word prefix switching when Russian-letter keys `.`, `:`, `,`, `<` appear
    for (typed_us, expected_ru) in [
        ("k.,k.", "люблю"),
        ("k.,jd", "любов"),
        ("k.lb", "люди"),
        ("levf.", "думаю"),
        (":bpym", "Жизнь"),
        ("<jkmi", "Больш"),
        (",jkmi", "больш"),
        ("cgfcb,", "спасиб"),
    ] {
        let ks = string_to_keystrokes(typed_us, Layout::Us).expect(typed_us);
        for ls in [layouts.as_slice(), trilingual.as_slice()] {
            let dec = det.detect_prefix(&ks, Layout::Us, ls, 0);
            assert_eq!(
                dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
                Some((Layout::Ru, expected_ru)),
                "Expected US->RU mid-word {typed_us:?} -> {expected_ru:?} under {ls:?}, got {dec:?}"
            );
        }
    }

    // URLs, paths, decimals, domains, filenames, and word+punct must NOT mid-word switch
    for safe_us in [
        "3.14",
        "0.5",
        "./install.sh",
        "../foo",
        "https://example.com",
        "google.com",
        "self.wf",
        "app.rs",
        "main.py",
        "user.name",
        "hello.",
        "hello,",
        "world,",
        "key:val",
        "foo:bar",
        "<div>",
        ":emoji:",
        "x<y",
        "a>b",
        "~/config",
    ] {
        let Some(ks) = string_to_keystrokes(safe_us, Layout::Us) else {
            continue;
        };
        assert!(
            det.detect_prefix(&ks, Layout::Us, &layouts, 0).is_none(),
            "False positive mid-word switch on {safe_us:?}"
        );
    }

    // RU->US domain parity (Cyrillic-typed domains switch cleanly to US)
    for (typed_ru, expected_us) in [
        ("пщщпдуюсщь", "google.com"),
        ("пшергиюсщь", "github.com"),
        ("нфтвучюкг", "yandex.ru"),
        ("ьфшдюкг", "mail.ru"),
        ("куензуюгкшмюьу", "retype.uriv.me"),
    ] {
        let ks = string_to_keystrokes(typed_ru, Layout::Ru).expect(typed_ru);
        for ls in [layouts.as_slice(), trilingual.as_slice()] {
            let dec = det.detect_switch(&ks, Layout::Ru, ls, 0);
            assert_eq!(
                dec.as_ref().map(|d| (d.to_layout, d.to_text.as_str())),
                Some((Layout::Us, expected_us)),
                "Expected RU->US domain {typed_ru:?} -> {expected_us:?} under {ls:?}, got {dec:?}"
            );
        }
    }

    // Real Russian words containing `ю` (including OOV / inflected forms) must stay Russian
    for ru_word in [
        "люблю",
        "люди",
        "бюджет",
        "компьютер",
        "интервью",
        "союз",
        "приют",
        "каюта",
        "июнь",
        "июль",
        "сюжет",
        "меню",
        "плюс",
        "ключ",
        "юрист",
        "думаю",
        "знаю",
        "воюем",
        "плюем",
        "клюем",
        "перевоюем",
        "выплюем",
        "плюше",
    ] {
        let ks = string_to_keystrokes(ru_word, Layout::Ru).expect(ru_word);
        assert!(
            det.detect_switch(&ks, Layout::Ru, &layouts, 0).is_none(),
            "Real Russian word {ru_word:?} must NOT switch to US domain"
        );
    }
}
