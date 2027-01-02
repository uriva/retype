//! Fast deterministic 0-FP Corpus Guardrail integration test.
//!
//! Ensures common English OOV/slang/tech words & contractions, code/CLI/URL/path/flag
//! tokens, and real words in Spanish, French, German, Italian, and Portuguese produce
//! ZERO unwanted layout switches, typo rewrites, or missing-space splits.

use rustc_hash::FxHashSet;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use retype::detector::LanguageDetector;
use retype::keycodes::{string_to_keystrokes, Layout};

fn detector() -> MutexGuard<'static, LanguageDetector> {
    static DETECTOR: OnceLock<Mutex<LanguageDetector>> = OnceLock::new();
    DETECTOR
        .get_or_init(|| {
            Mutex::new(
                LanguageDetector::load(
                    &Path::new(env!("CARGO_MANIFEST_DIR")).join("models"),
                    2,
                    FxHashSet::default(),
                )
                .unwrap(),
            )
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn assert_zero_fp_tokens(det: &LanguageDetector, category: &str, tokens: &[&str]) {
    let layout_sets: [&[Layout]; 2] = [&[Layout::Us, Layout::Il], &[Layout::Us, Layout::Ru]];
    let mut violations = Vec::new();

    for &tok in tokens {
        let Some(keys) = string_to_keystrokes(tok, Layout::Us) else {
            panic!("token {tok:?} in {category} must map to US keystrokes");
        };
        for layouts in layout_sets {
            if let Some(sw) = det.detect_switch(&keys, Layout::Us, layouts, 0) {
                violations.push(format!(
                    "[{category}] {tok:?} -> switch({:?} {:?}, {})",
                    sw.to_layout, sw.to_text, sw.reason
                ));
            }
        }
        if let Some(tp) = det.suggest_minor_typo(&keys, Layout::Us, &[]) {
            violations.push(format!(
                "[{category}] {tok:?} -> typo({:?}, {})",
                tp.to_text, tp.reason
            ));
        }
        if let Some(sp) = det.suggest_missing_space_typo(&keys, Layout::Us) {
            violations.push(format!(
                "[{category}] {tok:?} -> space({:?}, {})",
                sp.to_text, sp.reason
            ));
        }
    }

    assert!(
        violations.is_empty(),
        "0-FP guardrail failed for {category} ({} violations):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn zero_fp_english_oov_slang_tech_and_contractions() {
    let det = detector();
    let tokens = [
        // Common contractions & informal English
        "don't",
        "can't",
        "won't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "didn't",
        "doesn't",
        "haven't",
        "hasn't",
        "hadn't",
        "shouldn't",
        "couldn't",
        "wouldn't",
        "you're",
        "we're",
        "they're",
        "it's",
        "that's",
        "there's",
        "i'm",
        "i've",
        "i'll",
        "i'd",
        "y'all",
        "ain't",
        "gonna",
        "wanna",
        "kinda",
        "sorta",
        "dunno",
        "outta",
        "gotcha",
        "bruh",
        "bestie",
        "lowkey",
        "highkey",
        "vibe",
        "vibes",
        "legit",
        "tldr",
        "lgtm",
        "ptal",
        "afaik",
        "iirc",
        "imho",
        "fwiw",
        "tbh",
        "ngl",
        // Modern engineering / OOV / derived words (including 9+ char low-Zipf derivatives)
        "theorizer",
        "harmonizer",
        "symbolizer",
        "stabilizer",
        "monorepo",
        "polyrepo",
        "worktree",
        "lockfile",
        "autoscaler",
        "subcommand",
        "microkernel",
        "devcontainer",
        "backporting",
        "unmarshaling",
        "idempotency",
        "observability",
        "ergonomics",
        "rehydrate",
        "debounce",
        "memoize",
        "hotfix",
        "rollout",
        "rollback",
        "dogfooding",
        "ratelimit",
        "playbook",
        "runbook",
        "shippable",
        "unshipped",
        "triaging",
        "unmerged",
        "uncached",
        "retype",
        "keybinding",
        "spreadsheet",
        "tailscale",
        "wireguard",
        "autoswitch",
        "feedbacks",
        "(considering",
    ];
    assert_zero_fp_tokens(&det, "en_oov_slang_tech", &tokens);
}

#[test]
fn zero_fp_code_cli_url_path_and_flag_tokens() {
    let det = detector();
    let tokens = [
        // CLI tools, libraries & crates
        "kubectl",
        "tsconfig",
        "serde",
        "tokio",
        "eslint",
        "rustc",
        "rustup",
        "cargo",
        "clippy",
        "wrangler",
        "tmux",
        "nvim",
        "ripgrep",
        "fzf",
        "jq",
        "yq",
        "psql",
        "redis",
        "nginx",
        "systemd",
        "journalctl",
        "systemctl",
        "docker",
        "podman",
        "terraform",
        "pulumi",
        "webpack",
        "esbuild",
        "prettier",
        "vitest",
        "pytest",
        "mypy",
        "ruff",
        "pnpm",
        "bun",
        "deno",
        "graphql",
        "grpc",
        "protobuf",
        "oauth",
        "jwt",
        "sha256",
        "decl",
        "sdk",
        "otp",
        // Flags, versions, identifiers, paths, URLs, operators
        "--no-verify",
        "--all-targets",
        "--release",
        "--frozen-lockfile",
        "-xvf",
        "-la",
        "v0.3.16",
        "v2",
        "h264",
        "int32",
        "uint64",
        "usize",
        "f32",
        "camelCase",
        "PascalCase",
        "snake_case",
        "SCREAMING_SNAKE",
        "kebab-case",
        "user_id",
        "src/main.rs",
        "./target/release",
        "~/config.toml",
        "https://example.com/api/v1",
        "user@example.com",
        "std::collections",
        "foo->bar",
        "x=>y",
        "foo-",
        "custom-",
    ];
    assert_zero_fp_tokens(&det, "code_cli_url_flags", &tokens);
}

#[test]
fn zero_fp_spanish_words() {
    let det = detector();
    let tokens = [
        "varios",
        "posible",
        "comandos",
        "desarrollo",
        "trabajar",
        "problema",
        "problemas",
        "siempre",
        "tambien",
        "despues",
        "porque",
        "cuando",
        "entonces",
        "mientras",
        "ejemplo",
        "ejemplos",
        "necesario",
        "importante",
        "diferente",
        "diferentes",
        "cualquier",
        "respuesta",
        "pregunta",
        "preguntas",
        "proyecto",
        "proyectos",
        "archivo",
        "archivos",
        "sistema",
        "sistemas",
        "usuario",
        "usuarios",
        "cambiar",
        "cambios",
        "mensaje",
        "mensajes",
        "ventana",
        "pantalla",
        "teclado",
        "momento",
        "minutos",
        "segundos",
        "palabras",
        "escribir",
        "funciona",
        "funcionar",
        "conectar",
        "instalar",
    ];
    assert_zero_fp_tokens(&det, "spanish", &tokens);
}

#[test]
fn zero_fp_french_words() {
    let det = detector();
    let tokens = [
        "membres",
        "filtres",
        "monstres",
        "blocage",
        "developpement",
        "bonjour",
        "merci",
        "toujours",
        "souvent",
        "beaucoup",
        "maintenant",
        "pourquoi",
        "comment",
        "ensemble",
        "exemple",
        "exemples",
        "question",
        "reponse",
        "message",
        "messages",
        "fichier",
        "fichiers",
        "dossier",
        "dossiers",
        "clavier",
        "fenetre",
        "systeme",
        "projet",
        "projets",
        "travail",
        "version",
        "nouveau",
        "nouvelle",
        "premier",
        "premiere",
        "dernier",
        "derniere",
        "besoin",
        "compte",
        "service",
        "donnees",
        "utilisation",
        "fonction",
        "fonctions",
        "verifier",
        "changer",
        "installer",
        "afficher",
        "envoyer",
    ];
    assert_zero_fp_tokens(&det, "french", &tokens);
}

#[test]
fn zero_fp_german_words() {
    let det = detector();
    let tokens = [
        "musst",
        "nicht",
        "immer",
        "wieder",
        "heute",
        "morgen",
        "gestern",
        "vielleicht",
        "wirklich",
        "einfach",
        "wichtig",
        "richtig",
        "falsch",
        "beispiel",
        "beispiele",
        "problem",
        "probleme",
        "antwort",
        "fragen",
        "nachricht",
        "dateien",
        "ordner",
        "tastatur",
        "fenster",
        "bildschirm",
        "projekt",
        "projekte",
        "arbeit",
        "arbeiten",
        "benutzer",
        "einstellung",
        "aktualisieren",
        "installieren",
        "verbinden",
        "schreiben",
        "sprechen",
        "verstehen",
        "funktion",
        "funktionen",
        "schnell",
        "langsam",
        "zusammen",
        "zwischen",
        "brauchen",
        "machen",
        "kommen",
    ];
    assert_zero_fp_tokens(&det, "german", &tokens);
}

#[test]
fn zero_fp_italian_words() {
    let det = detector();
    let tokens = [
        "interruzione",
        "sempre",
        "ancora",
        "adesso",
        "subito",
        "quando",
        "perche",
        "mentre",
        "esempio",
        "esempi",
        "problema",
        "problemi",
        "risposta",
        "domanda",
        "domande",
        "messaggio",
        "messaggi",
        "progetto",
        "progetti",
        "sistema",
        "sistemi",
        "utente",
        "utenti",
        "tastiera",
        "finestra",
        "schermo",
        "lavoro",
        "lavorare",
        "scrivere",
        "leggere",
        "cambiare",
        "funziona",
        "funzionare",
        "installare",
        "collegare",
        "possibile",
        "necessario",
        "importante",
        "diverso",
        "diversi",
        "momento",
        "minuti",
        "secondi",
        "parole",
        "grazie",
        "prego",
    ];
    assert_zero_fp_tokens(&det, "italian", &tokens);
}

#[test]
fn zero_fp_portuguese_words() {
    let det = detector();
    let tokens = [
        "sempre",
        "tambem",
        "depois",
        "porque",
        "quando",
        "enquanto",
        "exemplo",
        "exemplos",
        "problema",
        "problemas",
        "resposta",
        "pergunta",
        "perguntas",
        "mensagem",
        "mensagens",
        "projeto",
        "projetos",
        "arquivo",
        "arquivos",
        "sistema",
        "sistemas",
        "usuario",
        "usuarios",
        "teclado",
        "janela",
        "trabalho",
        "trabalhar",
        "escrever",
        "mudar",
        "funciona",
        "funcionar",
        "instalar",
        "conectar",
        "possivel",
        "visivel",
        "flexivel",
        "compativel",
        "acessivel",
        "notavel",
        "duravel",
        "necessario",
        "importante",
        "diferente",
        "diferentes",
        "qualquer",
        "momento",
        "minutos",
        "segundos",
        "palavras",
        "obrigado",
        "precisa",
        "melhor",
    ];
    assert_zero_fp_tokens(&det, "portuguese", &tokens);
}

#[test]
fn zero_fp_phase1_compounds_and_punct_guards() {
    let det = detector();
    let tokens = [
        // Real English compounds & an- + vowel words guarded against missing-space splits
        "faultfinding",
        "uppercutting",
        "backporting",
        "dogfooding",
        "keybinding",
        "anionic",
        "anatomic",
        "anaerobic",
        "anemone",
        "whitelabel",
        // Modern tech terms & mid-word punctuation / code / CSV guards
        "llm",
        "llms",
        "agentic",
        "pydantic",
        "ripgrep",
        "foo.bar",
        "user.name",
        "in,to",
        "with,out",
        "v0.3.20",
        // Real possessives & hyphenated prose/CLI/code compounds
        "list's",
        "artist's",
        "fist's",
        "guest's",
        "host's",
        "post's",
        "cost's",
        "irit's",
        "idit's",
        "amit's",
        "orit's",
        "--dry-run",
        "utf-8",
        "well-known",
        "x-ray",
        "foo-bar",
        "pre-commit",
        "anti-virus",
        "self-hosted",
        "open-source",
        "read-only",
    ];
    assert_zero_fp_tokens(&det, "phase1-guards", &tokens);
}
