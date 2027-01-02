//! Numerical parity tests verifying Rust ML models match Python NumPy/PyTorch outputs.

use rustc_hash::FxHashSet;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use retype::context_lm::ContextGRULM;
use retype::detector::LanguageDetector;
use retype::keycodes::{string_to_keystrokes, Layout};
use retype::neural_lm::NeuralCharLM;
use retype::typo_model::NoisyChannelTypoEngine;
use retype::wordfreq::WordFreqTable;

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")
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
fn char_gru_lm_matches_python_reference() {
    let lm = NeuralCharLM::load(&models_dir().join("char_lm_en.npz")).unwrap();
    let cases = [
        ("hello", -2.2687f32),
        ("definately", -1.4851),
        ("characteristcs", -2.4736),
        ("assitant", -2.0525),
        ("thortugh", -2.5043),
    ];
    for (word, expected) in cases {
        let got = lm.mean_log_prob(word);
        assert!(
            (got - expected).abs() < 1e-3,
            "CharGRU-LM mismatch for {word}: got {got:.4}, expected {expected:.4}"
        );
    }
}

#[test]
fn typo_mlp_and_align_match_python_reference() {
    let m = models_dir();
    let wf = WordFreqTable::load(&m.join("wordfreq_en.bin"), "en").unwrap();
    let lm = NeuralCharLM::load(&m.join("char_lm_en.npz")).unwrap();
    let eng = NoisyChannelTypoEngine::build(Layout::Us, &wf, Some(&m.join("typo_mlp_en.npz")));

    let p = eng.predict("characteristcs", wf.zipf("characteristcs"), &lm, 16).unwrap();
    assert_eq!(p.target, "characteristics");
    assert!((p.align.cost - 0.85).abs() < 1e-3, "cost={}", p.align.cost);
    assert!((p.prob - 0.9985).abs() < 5e-3, "prob={}", p.prob);

    let p2 = eng.predict("thortugh", wf.zipf("thortugh"), &lm, 16).unwrap();
    assert_eq!(p2.target, "through");
    assert!((p2.align.cost - 1.00).abs() < 1e-3, "cost={}", p2.align.cost);
    assert!((p2.prob - 0.8895).abs() < 5e-3, "prob={}", p2.prob);
}

#[test]
fn context_gru_lm_matches_python_reference() {
    let ctx = ContextGRULM::load(&models_dir().join("ctx_lm_en.npz"), "en").unwrap();
    let scores = ctx.score_candidates(
        &["where".to_string()],
        &["ware".to_string(), "are".to_string()],
        &["you".to_string()],
    );
    assert_eq!(scores.len(), 2);
    assert!(
        (scores[0] - (-15.0369)).abs() < 2e-2,
        "ware score={}, expected -15.0369",
        scores[0]
    );
    assert!(
        (scores[1] - (-2.6307)).abs() < 2e-2,
        "are score={}, expected -2.6307",
        scores[1]
    );
}

#[test]
fn detector_handles_layout_switches_typos_and_code() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Il];

    // US -> IL layout switch
    let ks = string_to_keystrokes("akuo", Layout::Us).unwrap();
    let dec = det.detect(&ks, Layout::Us, &layouts).unwrap();
    assert_eq!(dec.to_layout, Layout::Il);
    assert_eq!(dec.to_text, "שלום");

    // IL -> US layout switch
    let ks_il = string_to_keystrokes("יקךךם", Layout::Il).unwrap();
    let dec_il = det.detect(&ks_il, Layout::Il, &layouts).unwrap();
    assert_eq!(dec_il.to_layout, Layout::Us);
    assert_eq!(dec_il.to_text, "hello");

    // Typo fix
    let ks_t = string_to_keystrokes("characteristcs", Layout::Us).unwrap();
    let td = det.suggest_minor_typo(&ks_t, Layout::Us, &[]).unwrap();
    assert_eq!(td.to_text, "characteristics");

    // 3-char swap
    let ks_teh = string_to_keystrokes("teh", Layout::Us).unwrap();
    let td_teh = det.suggest_minor_typo(&ks_teh, Layout::Us, &[]).unwrap();
    assert_eq!(td_teh.to_text, "the");

    // Zero false positives on code, URLs, and 3-char rare Hebrew typos (e.g. "אםז" != "toz")
    for safe in ["user_id", "camelCase", "https://example.com", "hello"] {
        if let Some(k) = string_to_keystrokes(safe, Layout::Us) {
            assert!(det.detect(&k, Layout::Us, &layouts).is_none(), "false switch on {safe}");
            assert!(det.suggest_minor_typo(&k, Layout::Us, &[]).is_none(), "false typo on {safe}");
        }
    }
    let ks_toz = string_to_keystrokes("אםז", Layout::Il).unwrap();
    assert!(det.detect(&ks_toz, Layout::Il, &layouts).is_none(), "false 3-char switch on אםז -> toz");

    // Contraction leading-graze & leading-graze on common words
    let ks_sdont = string_to_keystrokes("sdon't", Layout::Us).unwrap();
    assert_eq!(det.suggest_minor_typo(&ks_sdont, Layout::Us, &[]).unwrap().to_text, "don't");
    let ks_dstill = string_to_keystrokes("dstill", Layout::Us).unwrap();
    assert_eq!(det.suggest_minor_typo(&ks_dstill, Layout::Us, &[]).unwrap().to_text, "still");
    let ks_fdeels = string_to_keystrokes("fdeels", Layout::Us).unwrap();
    assert_eq!(det.suggest_minor_typo(&ks_fdeels, Layout::Us, &[]).unwrap().to_text, "feels");
    let ks_beter = string_to_keystrokes("beter", Layout::Us).unwrap();
    assert_eq!(det.suggest_minor_typo(&ks_beter, Layout::Us, &[]).unwrap().to_text, "better");
    assert_eq!(det.suggest_space_merge("i", "f", Layout::Us).as_deref(), Some("if"));
    assert_eq!(det.suggest_space_merge("t", "hing", Layout::Us).as_deref(), Some("thing"));
    assert!(det.suggest_space_merge("a", "dog", Layout::Us).is_none());
}

#[test]
fn golden_detector_parity_report() {
    #[derive(serde::Deserialize)]
    struct Case {
        word: String,
        layout: String,
        action: String,
        to_text: String,
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden_cases.json");
    let raw = std::fs::read_to_string(&path).unwrap();
    let cases: Vec<Case> = serde_json::from_str(&raw).unwrap();
    let det = detector();
    let layouts = [Layout::Us, Layout::Il];

    let mut exact = 0usize;
    let mut fp_on_keep = 0usize;
    let mut diffs = Vec::new();
    for c in &cases {
        let lay = Layout::from_code(&c.layout).unwrap();
        let ks = string_to_keystrokes(&c.word, lay).unwrap();
        let (got_act, got_txt) = if let Some(sw) = det.detect(&ks, lay, &layouts) {
            ("switch".to_string(), sw.to_text)
        } else if let Some(tp) = det.suggest_minor_typo(&ks, lay, &[]) {
            ("typo".to_string(), tp.to_text)
        } else if let Some(sp) = det.suggest_missing_space_typo(&ks, lay) {
            ("space".to_string(), sp.to_text)
        } else {
            ("keep".to_string(), c.word.clone())
        };
        if got_act == c.action && got_txt == c.to_text {
            exact += 1;
        } else {
            if c.action == "keep" {
                fp_on_keep += 1;
            }
            diffs.push(format!(
                "  [{}] {:?}: py={}:{} | rs={}:{}",
                c.layout, c.word, c.action, c.to_text, got_act, got_txt
            ));
        }
    }
    eprintln!(
        "Golden parity: {exact}/{} exact ({:.1}%), FP on keep: {fp_on_keep}",
        cases.len(),
        100.0 * exact as f64 / cases.len() as f64
    );
    for d in &diffs {
        eprintln!("{d}");
    }
    assert_eq!(fp_on_keep, 0, "False positives on keep cases!");
    assert_eq!(exact, cases.len(), "Expected 100% golden parity!");
}

#[test]
fn context_lookahead_replaces_prev_returns_both_words_once() {
    let det = detector();
    let prev_ctx: Vec<String> = ["where"].iter().map(|s| s.to_string()).collect();
    let k_ware = string_to_keystrokes("ware", Layout::Us).unwrap();
    let k_you = string_to_keystrokes("you", Layout::Us).unwrap();
    let (td, replaces_prev) = det
        .suggest_context_typo(&k_ware, &k_you, Layout::Us, &prev_ctx)
        .expect("Expected 'where ware you' -> 'where are you'");
    assert!(replaces_prev);
    assert_eq!(td.to_text, "are you");
}

#[test]
fn silent_e_ing_orthographic_fixes_and_guards() {
    let det = detector();
    for (bad, good) in [
        ("updateing", "updating"),
        ("makeing", "making"),
        ("useing", "using"),
        ("createing", "creating"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        let td = det
            .suggest_minor_typo(&ks, Layout::Us, &[])
            .unwrap_or_else(|| panic!("Expected {bad} -> {good}"));
        assert_eq!(td.to_text, good);
    }
    for real in ["being", "seeing", "agreeing", "freeing", "queueing"] {
        let ks = string_to_keystrokes(real, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "Must not touch real -eing word: {real}"
        );
    }
}

#[test]
fn space_shift_fixes_o_nthe_and_roundtrips_space_keystrokes() {
    let det = detector();
    let k1 = string_to_keystrokes("o", Layout::Us).unwrap();
    let k2 = string_to_keystrokes("nthe", Layout::Us).unwrap();
    let prev: Vec<String> = ["also", "ptal"].iter().map(|s| s.to_string()).collect();
    let td = det
        .suggest_space_shift_typo(&k1, &k2, Layout::Us, &prev)
        .expect("Expected 'o nthe' -> 'on the'");
    assert_eq!(td.to_text, "on the");
    // Multi-word replacements MUST convert back to keystrokes (with KEY_SPACE) so the daemon replays them!
    let replay = string_to_keystrokes(&td.to_text, Layout::Us)
        .expect("string_to_keystrokes must support spaces in multi-word fixes");
    assert_eq!(retype::keycodes::render_keystrokes(&replay, Layout::Us), "on the");
    let he_replay = string_to_keystrokes("שלום עולם", Layout::Il)
        .expect("string_to_keystrokes must support spaces in Hebrew multi-word fixes");
    assert_eq!(retype::keycodes::render_keystrokes(&he_replay, Layout::Il), "שלום עולם");
}

#[test]
fn fixes_dialy_and_contextual_slve() {
    let det = detector();
    let k_dialy = string_to_keystrokes("dialy", Layout::Us).unwrap();
    let td_d = det
        .suggest_minor_typo(&k_dialy, Layout::Us, &["running".into()])
        .expect("Expected 'dialy' -> 'daily'");
    assert_eq!(td_d.to_text, "daily");

    let k_we = string_to_keystrokes("we", Layout::Us).unwrap();
    let k_slve = string_to_keystrokes("slve?", Layout::Us).unwrap();
    let prev_slve: Vec<String> = ["how", "can"].iter().map(|s| s.to_string()).collect();
    let (td_s, replaces_prev) = det
        .suggest_context_typo(&k_we, &k_slve, Layout::Us, &prev_slve)
        .expect("Expected 'how can we slve?' -> 'solve?'");
    assert!(!replaces_prev);
    assert_eq!(td_s.to_text, "solve?");
}

#[test]
fn guards_bets_and_fixes_blocerk_offten_yhou() {
    let det = detector();

    // #156 FP guard: common real word `bets,` must not be rewritten to `best,`
    let k_bets = string_to_keystrokes("bets,", Layout::Us).unwrap();
    let prev_bets: Vec<String> = ["make", "more"].iter().map(|s| s.to_string()).collect();
    assert!(
        det.suggest_minor_typo(&k_bets, Layout::Us, &prev_bets).is_none(),
        "Must not rewrite 'make more bets,' -> 'best,'"
    );
    let k_bets_plain = string_to_keystrokes("bets", Layout::Us).unwrap();
    assert!(
        det.suggest_minor_typo(&k_bets_plain, Layout::Us, &prev_bets).is_none(),
        "Must not rewrite 'make more bets' -> 'best'"
    );

    // #156: 3-char cyclic rollover `blocerk` -> `blocker`
    let k_blocerk = string_to_keystrokes("blocerk", Layout::Us).unwrap();
    let td_b = det
        .suggest_minor_typo(&k_blocerk, Layout::Us, &["is".into(), "the".into()])
        .expect("Expected 'blocerk' -> 'blocker'");
    assert_eq!(td_b.to_text, "blocker");

    // #157: contextual doubled-letter repeat `offten` -> `often` despite `off`+`ten` split
    let k_and = string_to_keystrokes("and", Layout::Us).unwrap();
    let k_offten = string_to_keystrokes("offten", Layout::Us).unwrap();
    let prev_offten: Vec<String> = ["too", "low"].iter().map(|s| s.to_string()).collect();
    let (td_o, replaces_prev) = det
        .suggest_context_typo(&k_and, &k_offten, Layout::Us, &prev_offten)
        .expect("Expected 'too low and offten' -> 'often'");
    assert!(!replaces_prev);
    assert_eq!(td_o.to_text, "often");

    // #160: 4-char OOV -> 3-char ultra-high-freq adjacent-key graze `yhou` -> `you`
    let k_that = string_to_keystrokes("that", Layout::Us).unwrap();
    let k_yhou = string_to_keystrokes("yhou", Layout::Us).unwrap();
    let prev_yhou: Vec<String> = ["an", "intuition"].iter().map(|s| s.to_string()).collect();
    let (td_y, replaces_prev_y) = det
        .suggest_context_typo(&k_that, &k_yhou, Layout::Us, &prev_yhou)
        .expect("Expected 'an intuition that yhou' -> 'you'");
    assert!(!replaces_prev_y);
    assert_eq!(td_y.to_text, "you");

    // Negative safety: real 4-char words/names must remain untouched
    for safe in ["thou", "chou", "zhou"] {
        let k_safe = string_to_keystrokes(safe, Layout::Us).unwrap();
        assert!(
            det.suggest_context_typo(&k_that, &k_safe, Layout::Us, &prev_yhou).is_none(),
            "Must not touch real 4-char word/name: {safe}"
        );
    }

    // #171: 2-edit neural-oov rival (`throughout`) must never override a clean 1-edit
    // dictionary word (`throughput`) on `if theroughput`.
    let k_if = string_to_keystrokes("if", Layout::Us).unwrap();
    let k_tp = string_to_keystrokes("theroughput", Layout::Us).unwrap();
    assert!(
        det.suggest_context_typo(&k_if, &k_tp, Layout::Us, &[]).is_none(),
        "resolve_oov must not override 1-edit 'throughput' with 2-edit 'throughout'"
    );
    let td_tp = det
        .suggest_minor_typo(&k_tp, Layout::Us, &["if".into()])
        .expect("Expected 'theroughput' -> 'throughput'");
    assert_eq!(td_tp.to_text, "throughput");
}

#[test]
fn fixes_webnoise_ctx_and_contraction_adj_sub_safely() {
    let det = detector();

    // Positive regressions from reports #191, #204, #207
    for (prev, typed, expected) in [
        (&["confirm", "you"][..], "relased", "released"),
        (&["i"][..], "anm", "am"),
        (&["and"][..], "weer", "were"),
        (&["so"][..], "ket's", "let's"),
        (&["i"][..], "don'r", "don't"),
        (&["i"][..], "can'r", "can't"),
    ] {
        let prev_v: Vec<String> = prev.iter().map(|s| s.to_string()).collect();
        let ks = string_to_keystrokes(typed, Layout::Us).unwrap();
        let td = det
            .suggest_minor_typo(&ks, Layout::Us, &prev_v)
            .unwrap_or_else(|| panic!("Expected {prev:?} {typed:?} -> {expected:?}"));
        assert_eq!(td.to_text, expected);
    }

    // Negative safety: real possessives, capitalized names, valid contractions, and real words
    for (prev, safe) in [
        (&["my"][..], "pet's"),
        (&["the"][..], "Sue's"),
        (&["the"][..], "Ket's"),
        (&["and"][..], "he'd"),
        (&["and"][..], "she'd"),
        (&["the"][..], "hr's"),
        (&["and"][..], "veer"),
        (&["the"][..], "mire"),
        (&["and"][..], "whiled"),
        (&["i"][..], "gelt"),
        (&["the"][..], "tike"),
        (&["a"][..], "mullion"),
        (&["the", "landing"][..], "pge"),
        (&["looks", "like"][..], "thae"),
        (&["the"][..], "bog"),
        (&["to"][..], "foo"),
        (&["the"][..], "aft"),
        (&["a", "good"][..], "dea?"),
        (&["got"][..], "id'd"),
    ] {
        let prev_v: Vec<String> = prev.iter().map(|s| s.to_string()).collect();
        let ks = string_to_keystrokes(safe, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &prev_v).is_none(),
            "Must not rewrite safe word/possessive {prev:?} {safe:?}"
        );
    }

    // #216/#217: 3-char high-confidence contextual real-word slip (`i'd like tot` -> `to`)
    // and leading-'a' web-noise missing-space split (`agood` -> `a good`), protecting `abased`/`abetter`.
    let k_tot = string_to_keystrokes("tot", Layout::Us).unwrap();
    let td_tot = det
        .suggest_minor_typo(&k_tot, Layout::Us, &["i'd".into(), "like".into()])
        .expect("Expected 'i'd like tot' -> 'to'");
    assert_eq!(td_tot.to_text, "to");

    let k_agood = string_to_keystrokes("agood", Layout::Us).unwrap();
    let td_agood = det
        .suggest_missing_space_typo(&k_agood, Layout::Us)
        .expect("Expected 'agood' -> 'a good'");
    assert_eq!(td_agood.to_text, "a good");
    for safe_a in ["abased", "abetter"] {
        let ks_a = string_to_keystrokes(safe_a, Layout::Us).unwrap();
        assert!(
            det.suggest_missing_space_typo(&ks_a, Layout::Us).is_none(),
            "Must not split real word {safe_a:?}"
        );
    }
}

#[test]
fn standalone_spelling_list_respects_case_and_ignored_words() {
    let mut ignore = FxHashSet::default();
    ignore.insert("recomend".to_string());
    let det = LanguageDetector::load(&models_dir(), 2, ignore).unwrap();
    let suggest = |word: &str| {
        let keys = string_to_keystrokes(word, Layout::Us).unwrap();
        det.suggest_minor_typo(&keys, Layout::Us, &[]).map(|t| t.to_text)
    };
    assert_eq!(suggest("recieve").as_deref(), Some("receive"));
    assert_eq!(suggest("Definately").as_deref(), Some("Definitely"));
    for word in ["recomend", "Ture", "ReCieve", "receive", "user_id"] {
        assert!(suggest(word).is_none(), "unexpected change to {word}");
    }
}

#[test]
fn guards_ues_and_meidval_and_fixes_contractions_and_long_oov() {
    let det = detector();

    // #230: 3-char swap with strong adjacent-key substitution rival (`ues` = `use` vs `yes`)
    let k_ues = string_to_keystrokes("ues", Layout::Us).unwrap();
    assert!(
        det.suggest_minor_typo(&k_ues, Layout::Us, &[]).is_none(),
        "Must not blindly guess 'ues' -> 'use' without context"
    );
    let ctx_use: Vec<String> = ["i", "want", "to"].iter().map(|s| s.to_string()).collect();
    assert_eq!(
        det.suggest_minor_typo(&k_ues, Layout::Us, &ctx_use)
            .map(|d| d.to_text)
            .as_deref(),
        Some("use")
    );

    // #247: 2-edit contextual rival guard (`meidval` must not become `medical` when `medieval` competes)
    let k_for = string_to_keystrokes("for", Layout::Us).unwrap();
    let k_meidval = string_to_keystrokes("meidval", Layout::Us).unwrap();
    let prev_earlier: Vec<String> = ["castle", "scenario"].iter().map(|s| s.to_string()).collect();
    let prev_full: Vec<String> = ["castle", "scenario", "for"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert!(
        det.suggest_context_typo(&k_for, &k_meidval, Layout::Us, &prev_earlier)
            .is_none(),
        "resolve_oov must not replace 'meidval' with 'medical'"
    );
    assert!(
        det.suggest_minor_typo(&k_meidval, Layout::Us, &prev_full)
            .is_none(),
        "Contextual OOV rescue must not replace 'meidval' with 'medical'"
    );

    // #238 & #297: contraction `;` graze next to `'` and internal adjacent-key insertion
    for (bad, good) in [
        ("don';t", "don't"),
        ("Don';t", "Don't"),
        ("it';s", "it's"),
        ("can;'t", "can't"),
        ("dopesn't", "doesn't"),
        ("coulfdn't", "couldn't"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Us, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "Expected {bad:?} -> {good:?}"
        );
    }
    for safe_contr in ["doesn't", "don't", "pet's", "Sue's", "User's", "foo';"] {
        let ks = string_to_keystrokes(safe_contr, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "Must not alter {safe_contr:?}"
        );
    }

    // #242 & #292: long (9+ char) OOV 1-edit words with strong MLP/CharLM evidence
    for (bad, good) in [
        ("dropdowbn", "dropdown"),
        ("orchestartor", "orchestrator"),
    ] {
        let ks = string_to_keystrokes(bad, Layout::Us).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, Layout::Us, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(good),
            "Expected {bad:?} -> {good:?}"
        );
    }
    for safe_long in [
        "Dropdowbn",
        "Orchestartor",
        "kubernetes",
        "postgresql",
        "importante",
        "entwicklung",
        "safescript",
    ] {
        let ks = string_to_keystrokes(safe_long, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "Must not alter {safe_long:?}"
        );
    }
}

#[test]
fn fixes_hebrew_switch_guards_morph_swaps_and_rot3_over_spurious_split() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Il];

    // #317: IL->US must not switch Hebrew typos to weak `;`-terminated or rare 3-char targets
    for (he_word, ctx) in [("אךף", 0), ("אךף", 2), ("זןה", 0), ("זןה", 2)] {
        let ks = string_to_keystrokes(he_word, Layout::Il).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Il, &layouts, ctx).is_none(),
            "Must not switch {he_word:?} (ctx={ctx})"
        );
    }
    // Genuine English ending in `;` typed in Hebrew still switches cleanly
    let ks_hello_semi = string_to_keystrokes("יקךךםף", Layout::Il).unwrap();
    assert_eq!(
        det.detect_switch(&ks_hello_semi, Layout::Il, &layouts, 0)
            .map(|d| d.to_text)
            .as_deref(),
        Some("hello;")
    );

    // #305: 8+ char English compound with 1 adjacent swap typed in Hebrew switches to US
    let ks_sueprgreen = string_to_keystrokes("דוקפרערקקמ", Layout::Il).unwrap();
    for ctx in [0, 1] {
        assert_eq!(
            det.detect_switch(&ks_sueprgreen, Layout::Il, &layouts, ctx)
                .map(|d| d.to_text)
                .as_deref(),
            Some("sueprgreen"),
            "Expected IL->US switch for swapped compound (ctx={ctx})"
        );
    }
    // Real long Hebrew words never false-switch
    for safe_he in ["סופרמרקט", "אופטימיזציה", "האירוניה", "רלוונטי"] {
        let ks = string_to_keystrokes(safe_he, Layout::Il).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Il, &layouts, 0).is_none(),
            "Must not switch real Hebrew word {safe_he:?}"
        );
    }

    // #307: 1-edit swap in productive OOV morphological words (`uncacehd` -> `uncached`)
    let ks_uncacehd = string_to_keystrokes("uncacehd", Layout::Us).unwrap();
    assert_eq!(
        det.suggest_minor_typo(&ks_uncacehd, Layout::Us, &[])
            .map(|d| d.to_text)
            .as_deref(),
        Some("uncached")
    );
    for safe_morph in ["uncached", "Uncacehd", "unmerged", "overfitted", "deserialized"] {
        let ks = string_to_keystrokes(safe_morph, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "Must not alter {safe_morph:?}"
        );
    }

    // #302: Hebrew 7+ char 1-edit adjacent-key insertion (`ראלוונטי` -> `רלוונטי`)
    let ks_he_ins = string_to_keystrokes("ראלוונטי", Layout::Il).unwrap();
    assert_eq!(
        det.suggest_minor_typo(&ks_he_ins, Layout::Il, &[])
            .map(|d| d.to_text)
            .as_deref(),
        Some("רלוונטי")
    );

    // #301: 3-char rollover past spurious split (`supergreen now upsports` -> `supports`)
    let pk_now = string_to_keystrokes("now", Layout::Us).unwrap();
    let ck_upsports = string_to_keystrokes("upsports", Layout::Us).unwrap();
    let ear = vec!["supergreen".to_string()];
    assert_eq!(
        det.suggest_context_typo(&pk_now, &ck_upsports, Layout::Us, &ear)
            .map(|(d, _)| d.to_text)
            .as_deref(),
        Some("supports")
    );
}

#[test]
fn fixes_reports_334_to_388_with_zero_fp_guards() {
    let det = detector();
    let layouts = [Layout::Us, Layout::Il];

    // #370 & #388: 3-char US typos/prefixes mid-English sentence must never flip to Hebrew
    for (word, ctx) in [("fpr", 1), ("fpr", 3), ("cvo", 6)] {
        let ks = string_to_keystrokes(word, Layout::Us).unwrap();
        assert!(
            det.detect_switch(&ks, Layout::Us, &layouts, ctx).is_none(),
            "Must not switch {word:?} (ctx={ctx})"
        );
    }
    // Genuine Hebrew 3-char words at sentence start still switch cleanly
    for (keys_us, expected_he) in [("fcr", "כבר"), ("t,v", "אתה"), ("thl", "איך")] {
        let ks = string_to_keystrokes(keys_us, Layout::Us).unwrap();
        assert_eq!(
            det.detect_switch(&ks, Layout::Us, &layouts, 0)
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected_he)
        );
    }

    // #377: RTL leading `)` paren (`)knru,` -> `)למרות`) switches cleanly while `(hello` stays US
    let ks_paren_he = string_to_keystrokes(")knru,", Layout::Us).unwrap();
    assert_eq!(
        det.detect_switch(&ks_paren_he, Layout::Us, &layouts, 0)
            .map(|d| d.to_text)
            .as_deref(),
        Some(")למרות")
    );
    let ks_paren_en = string_to_keystrokes("(hello", Layout::Us).unwrap();
    assert!(det.detect_switch(&ks_paren_en, Layout::Us, &layouts, 0).is_none());

    // #363: function-call / index-open code tokens (`juxt(`, `foo[`, `bar{`) must never be altered
    for code_tok in ["juxt(", "foo[", "bar{"] {
        let ks = string_to_keystrokes(code_tok, Layout::Us).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, Layout::Us, &[]).is_none(),
            "Must not alter code token {code_tok:?}"
        );
    }

    // #334, #335, #336, #381, #341, #356, #369, #387: missed typos
    for (lay, typed, expected) in [
        (Layout::Il, "אינסטינטק", "אינסטינקט"),
        (Layout::Il, "ירשרלאים", "ישראלים"),
        (Layout::Il, "שוקראים", "שקוראים"),
        (Layout::Il, "בטויפול", "בטיפול"),
        (Layout::Us, "proviodedrs", "providers"),
        (Layout::Us, "supprt", "support"),
        (Layout::Us, "fopr", "for"),
        (Layout::Us, "ytou", "you"),
    ] {
        let ks = string_to_keystrokes(typed, lay).unwrap();
        assert_eq!(
            det.suggest_minor_typo(&ks, lay, &[])
                .map(|d| d.to_text)
                .as_deref(),
            Some(expected),
            "Expected {typed:?} -> {expected:?}"
        );
    }

    // #338: contextual `gert` -> `get`
    let ks_gert = string_to_keystrokes("gert", Layout::Us).unwrap();
    let ctx_gert: Vec<String> = ["how", "will", "other", "users"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        det.suggest_minor_typo(&ks_gert, Layout::Us, &ctx_gert)
            .map(|d| d.to_text)
            .as_deref(),
        Some("get")
    );

    // #367: missing-space split `weeasily` -> `we easily`
    let ks_we = string_to_keystrokes("weeasily", Layout::Us).unwrap();
    assert_eq!(
        det.suggest_missing_space_typo(&ks_we, Layout::Us)
            .map(|d| d.to_text)
            .as_deref(),
        Some("we easily")
    );

    // Negative safety: real foreign/rare words remain untouched
    for (lay, safe) in [
        (Layout::Us, "pour"),
        (Layout::Us, "sesion"),
        (Layout::Us, "fptr"),
        (Layout::Il, "אפוטרופסו"),
    ] {
        let ks = string_to_keystrokes(safe, lay).unwrap();
        assert!(
            det.suggest_minor_typo(&ks, lay, &[]).is_none(),
            "Must not alter {safe:?}"
        );
    }
}
