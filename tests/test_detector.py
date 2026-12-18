"""Comprehensive tests for retype language detector."""

import unittest

from retype.detector import LanguageDetector
from retype.keycodes import render_keystrokes, string_to_keystrokes


class TestDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.det = LanguageDetector(min_word_length=2)
        cls.layouts = ["us", "il"]

    def _detect_intended(self, intended: str, intended_layout: str, wrong_layout: str):
        keys = string_to_keystrokes(intended, intended_layout)
        self.assertIsNotNone(keys, f"Failed to map {intended!r} under {intended_layout}")
        typed_wrong = render_keystrokes(keys, wrong_layout)
        dec = self.det.detect(keys, wrong_layout, self.layouts)
        return typed_wrong, dec

    def _detect_raw(self, typed: str, layout: str):
        keys = string_to_keystrokes(typed, layout)
        self.assertIsNotNone(keys, f"Failed to map {typed!r} under {layout}")
        return self.det.detect(keys, layout, self.layouts)

    def test_us_to_il_common_hebrew_words(self) -> None:
        intended_hebrew = [
            "שלום",
            "עולם",
            "תודה",       # starts with KEY_COMMA
            "תודה.",      # ends with KEY_SLASH
            "תודה,",      # ends with KEY_APOSTROPHE
            "בית",        # ends with KEY_COMMA
            "כיף",        # ends with KEY_SEMICOLON
            "ארץ",        # ends with KEY_DOT
            "מה",
            "לא",
            "את",
            "זה",
            "על",
            "סבבה",
            "וואלה",
            "אוקיי",
            "בסדר",
            "מצוין",
            "צ'יפס",
            'צה"ל',
            "בבית",
            "לעבוד",
            "היום",
            "עכשיו",
            "מגניב",
            "יאללה",
            "אחלה",
        ]
        for word in intended_hebrew:
            typed_wrong, dec = self._detect_intended(word, "il", "us")
            self.assertIsNotNone(
                dec, f"Expected US->IL switch for {typed_wrong!r} (intended {word!r})"
            )
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, word)

    def test_il_to_us_common_english_words(self) -> None:
        intended_english = [
            "hello",
            "Hello",       # Shift+H preserved!
            "world",       # KEY_W -> ' in Hebrew
            "quick",       # KEY_Q -> / in Hebrew
            "what",        # KEY_W -> '
            "don't",       # KEY_APOSTROPHE -> , in Hebrew
            "hello,",      # KEY_COMMA -> ת in Hebrew
            "hello.",      # KEY_DOT -> ץ in Hebrew
            "the",
            "linux",
            "github",
            "python",
            "is",
            "in",
            "on",
            "we",
            "ok",
            "thanks",
            "meeting",
            "tomorrow",
            "awesome",
            "ubuntu",
            "wayland",
        ]
        for word in intended_english:
            typed_wrong, dec = self._detect_intended(word, "us", "il")
            self.assertIsNotNone(
                dec, f"Expected IL->US switch for {typed_wrong!r} (intended {word!r})"
            )
            self.assertEqual(dec.to_layout, "us")
            self.assertEqual(dec.to_text, word)

    def test_il_to_us_orthographic_fallback_typos_and_names(self) -> None:
        # Unknown English words / typos / usernames typed on Hebrew layout should STILL switch
        intended_unknown_en = [
            "helo",
            "uriva",
            "autoswitch",
            "localhost",
            "kubernetis",
            "kubernetes",
            "myproject",
            "wxyzhello",
            "quickfix",
        ]
        for word in intended_unknown_en:
            typed_wrong, dec = self._detect_intended(word, "us", "il")
            self.assertIsNotNone(
                dec, f"Expected fallback IL->US switch for {typed_wrong!r} (intended {word!r})"
            )
            self.assertEqual(dec.to_layout, "us")
            self.assertEqual(dec.to_text, word)

    def test_no_false_positives_english_and_code(self) -> None:
        keep_us = [
            "hello", "world", "linux", "ubuntu", "github", "sudo", "dont", "cant",
            "ok", "lol", "yeah", "haha", "bang",
            # Ambiguous 2-letter words (valid in both or common EN/CLI)
            "do", "go", "to", "so", "no", "hi", "at", "as", "an", "ha", "sh", "re",
            "cd", "ls", "rm", "cp", "mv", "ps", "vi", "su", "py", "js", "ts",
            "id", "ip", "db", "ui", "ux", "ai", "ml", "os", "io", "pr", "ci",
            "px", "ms", "kb", "mb", "gb", "gg", "ez", "op",
            # 1-letter + comma/dot English edit fragments / list items (never false-switch to 'קת'/'קץ'/'שת')
            "e,", "e.", "a,", "c,", "d,", "g,", "g.", "n,", "r.", "s,", "t.",
            # Code, CLI, URLs, numbers, camelCase, gibberish
            "csv", "env",
            "elad", "elad:", "itay", "erel", "liad", "ginat", "ruti",
            "myVar", "getElementById", "snake_case", "user@host.com",
            "-rf", "--help", "src/main.py", "file.py", "v2", "mp4", "utf8",
            "HTTP", "JSON", "README", "asdfgh", "qwerty", "foo", "bar",
            "jj", ":shru", ":smile", ":hover", ":wq",
        ]
        for word in keep_us:
            dec = self._detect_raw(word, "us")
            self.assertIsNone(dec, f"False positive on US word {word!r}: got {dec}")

    def test_no_false_positives_hebrew(self) -> None:
        keep_il = [
            "שלום", "עולם", "תודה", "תודה.", "בסדר", "מה", "לא", "כן", "את",
            "זה", "על", "גם", "עם", "אם", "דם", "סבבה", "וואלה", "אוקיי",
            "יאללה", "אחלה", "צ'יפס", 'צה"ל', "בבית", "הבית", "לעבוד",
        ]
        for word in keep_il:
            dec = self._detect_raw(word, "il")
            self.assertIsNone(dec, f"False positive on IL word {word!r}: got {dec}")

    def test_back_correction_and_bilingual_boundaries(self) -> None:
        # Ambiguous & 1-letter prefix words SHOULD be back-corrected
        should_back = [
            ("fi", "us", "il"),    # כן
            ("do", "us", "il"),    # גם
            ("re", "us", "il"),    # רק
            ("bang", "us", "il"),  # נשמע
            ("עם", "il", "us"),    # go
            ("גם", "il", "us"),    # do
            ("ן", "il", "us"),     # i
            ("ש", "il", "us"),     # a
            ("דם", "il", "us"),    # so
            ("אם", "il", "us"),    # to
            ("חדוא", "il", "us"),  # jsut -> just (wrong-layout + 1-edit swap typo)
            ("jj", "us", "il"),    # חח (Hebrew laughter before a Hebrew word)
            ("jjj", "us", "il"),   # חחח
            ("jjjj", "us", "il"),  # חחחח
        ]
        for word, frm, to in should_back:
            keys = string_to_keystrokes(word, frm)
            self.assertTrue(
                self.det.should_back_correct(keys, frm, to),
                f"Expected back-correction for {word!r} ({frm}->{to})",
            )
        bc_just = self.det.back_correct_keys(string_to_keystrokes("חדוא", "il"), "il", "us")
        self.assertIsNotNone(bc_just)
        self.assertEqual(render_keystrokes(bc_just, "us"), "just")

        # Genuine mid-sentence bilingual words MUST NOT be back-corrected
        should_not_back = [
            ("על", "il", "us"),       # before 'github' in 'אני עובד על github'
            ("בבית", "il", "us"),     # Hebrew word before English word
            ("שלום", "il", "us"),
            ("כמו", "il", "us"),      # maps to 'fnu' (typo of 'fun'), must stay Hebrew!
            ("חודר", "il", "us"),     # maps to 'jusr' (typo of 'just'), must stay Hebrew!
            ("github", "us", "il"),   # English word before Hebrew word
            ("love", "us", "il"),
            ("hello", "us", "il"),
            ("play", "us", "il"),
            ("too", "us", "il"),
            ("JJ", "us", "il"),       # capitalized initials must NOT back-correct to חח
            (":shru", "us", "il"),    # emoji shortcode prefix must NOT back-correct
        ]
        for word, frm, to in should_not_back:
            keys = string_to_keystrokes(word, frm)
            self.assertFalse(
                self.det.should_back_correct(keys, frm, to),
                f"Must NOT back-correct bilingual word {word!r} ({frm}->{to})",
            )

    def test_mentions_and_hashtags(self) -> None:
        # Mistyped @mentions and #hashtags must switch cleanly (even mid-sentence!)
        for intended, tgt, src in [
            ("@grok", "us", "il"),
            ("@claude", "us", "il"),
            ("@uriva", "us", "il"),
            ("@openai", "us", "il"),
            ("@grok,", "us", "il"),
            ("#python", "us", "il"),
            ("#חדשות", "il", "us"),
            ("@שלום", "il", "us"),
            (":giggle", "us", "il"),
            (":smile", "us", "il"),
            (":fire", "us", "il"),
            (":rocket", "us", "il"),
        ]:
            keys = string_to_keystrokes(intended, tgt)
            for ctx in (0, 2):
                dec = self.det.detect(keys, src, ["us", "il"], context_words=ctx)
                self.assertIsNotNone(dec, f"Expected switch for {intended!r} ({src}->{tgt}, ctx={ctx})")
                self.assertEqual(dec.to_layout, tgt)
                self.assertEqual(dec.to_text, intended)

        # Valid code decorators, directives, emails, and short handles MUST NOT false-switch
        for keep, layout in [
            ("@dataclass", "us"),
            ("@property", "us"),
            ("@override", "us"),
            ("@grok", "us"),
            ("@uriva", "us"),
            ("@ak", "us"),
            ("@user_123", "us"),
            ("user@gmail.com", "us"),
            ("#include", "us"),
            ("#define", "us"),
            ("#ifdef", "us"),
            ("#חדשות", "il"),
            (":edit", "us"),
            (":help", "us"),
            (":wq", "us"),
            (":שלום", "il"),
        ]:
            dec = self._detect_raw(keep, layout)
            self.assertIsNone(dec, f"False positive on {keep!r} [{layout}]: got {dec}")

    def test_mid_word_prefix_detection_and_safety(self) -> None:
        # Must trigger mid-word (before Space) on clearly impossible prefixes
        for intended, tgt, src in [
            ("כמובן", "il", "us"),
            ("שלום", "il", "us"),
            ("לגמרי", "il", "us"),
            ("מסוכן", "il", "us"),
            ("יודע", "il", "us"),
            ("חושב", "il", "us"),
            ("hello", "us", "il"),
            ("thanks", "us", "il"),
            ("something", "us", "il"),
            ("working", "us", "il"),
            ("@grok", "us", "il"),
            # 3-char impossible Hebrew prefixes (e.g. non-final sofit 'ם'/'ן'/'ך' from o/i/l)
            ("bob", "us", "il"),
            ("you", "us", "il"),
            ("for", "us", "il"),
            ("not", "us", "il"),
            ("lol", "us", "il"),
            ("git", "us", "il"),
            ("who", "us", "il"),
            ("how", "us", "il"),
            ("now", "us", "il"),
            ("out", "us", "il"),
            ("@bob", "us", "il"),
        ]:
            keys = string_to_keystrokes(intended, tgt)
            fired = any(
                (d := self.det.detect_prefix(keys[:k], src, ["us", "il"])) is not None
                and d.to_layout == tgt
                for k in range(3, len(keys) + 1)
            )
            self.assertTrue(fired, f"Expected mid-word prefix switch for {intended!r} ({src}->{tgt})")

        # Must NEVER falsely trigger mid-word on real English/Hebrew words, tech terms, or paths
        for safe, layout in [
            ("autoswitch", "us"),
            ("pyproject", "us"),
            ("kubectl", "us"),
            ("cloudflare", "us"),
            ("shakshuka", "us"),
            ("daemon.py", "us"),
            ("/usr/bin", "us"),
            ("@dataclass", "us"),
            ("HTTP", "us"),
            ("getElementById", "us"),
            # 3-char US CLI/tech acronyms must never mid-word trigger
            ("npx", "us"),
            ("ctx", "us"),
            ("btn", "us"),
            ("npm", "us"),
            ("afk", "us"),
            ("csv", "us"),
            ("env", "us"),
            ("sdk", "us"),
            ("tbh", "us"),
            ("pkt", "us"),
            # Real Hebrew words, 2-letter Hebrew words + comma, and geresh abbreviations
            ("כמובן", "il"),
            ("לגמרי", "il"),
            ("גם,", "il"),
            ("עם,", "il"),
            ("אם,", "il"),
            ("נם,", "il"),
            ("כן,", "il"),
            ("דק'", "il"),
            ("רש'", "il"),
            ("עמ'", "il"),
            ("מס'", "il"),
            ("צ'יפס", "il"),
            ("ג'ינס", "il"),
        ]:
            keys = string_to_keystrokes(safe, layout)
            for k in range(3, len(keys) + 1):
                d = self.det.detect_prefix(keys[:k], layout, ["us", "il"])
                self.assertIsNone(d, f"Mid-word false positive on {safe!r} at char {k}: {d}")

    def test_minor_typo_correction_rep_swap_omit_and_safety(self) -> None:
        # Must fix clear single-char repetitions, adjacent swaps, and omissions
        should_fix = [
            ("teh", "us", "the"),
            ("cna", "us", "can"),
            ("Cna", "us", "Can"),
            ("hsa", "us", "has"),
            ("hsi", "us", "his"),
            ("ehr", "us", "her"),
            ("thse", "us", "these"),
            ("Thse", "us", "These"),
            ("suers", "us", "users"),
            ("todya", "us", "today"),
            ("agani", "us", "again"),
            ("swtich", "us", "switch"),
            ("swtiched", "us", "switched"),
            ("latnecy", "us", "latency"),
            ("paylaod", "us", "payload"),
            ("tiemout", "us", "timeout"),
            ("rutnime", "us", "runtime"),
            ("baclkog", "us", "backlog"),
            ("hadnle", "us", "handle"),
            ("isntructions", "us", "instructions"),
            ("tailsacle", "us", "tailscale"),
            ("autoswtich", "us", "autoswitch"),
            ("wiregaurd", "us", "wireguard"),
            ("typescirpt", "us", "typescript"),
            ("keyborad", "us", "keyboard"),
            ("somehwere", "us", "somewhere"),
            ("shouln'dt", "us", "shouldn't"),
            ("Shouln'dt", "us", "Shouldn't"),
            ("should'nt", "us", "shouldn't"),
            ("couln'dt", "us", "couldn't"),
            ("wouln'dt", "us", "wouldn't"),
            ("do'nt", "us", "don't"),
            ("don''t", "us", "don't"),
            ("ca'nt", "us", "can't"),
            ("hav'ent", "us", "haven't"),
            ("you'er", "us", "you're"),
            ("yoru'e", "us", "you're"),
            ("we'er", "us", "we're"),
            ("i'ev", "us", "i've"),
            ("should't", "us", "shouldn't"),
            ("shouldn'tt", "us", "shouldn't"),
            ("thhe", "us", "the"),
            ("helllo", "us", "hello"),
            ("guaranteee", "us", "guarantee"),
            ("agreee", "us", "agree"),
            ("stufff", "us", "stuff"),
            ("processs", "us", "process"),
            ("woorld", "us", "world"),
            ("uninstal", "us", "uninstall"),
            ("diferent", "us", "different"),
            ("desribe", "us", "describe"),
            ("fierst", "us", "first"),
            ("switcgh", "us", "switch"),
            ("giuthub", "us", "github"),
            ("pyhthon", "us", "python"),
            ("clauide", "us", "claude"),
            ("reddiyt", "us", "reddit"),
            ("keyboadrd", "us", "keyboard"),
            ("becausde", "us", "because"),
            ("subsicriptions", "us", "subscriptions"),
            ("documenitation", "us", "documentation"),
            ("configurartion", "us", "configuration"),
            ("notificiations", "us", "notifications"),
            ("dfidn't", "us", "didn't"),
            ("fdidn't", "us", "didn't"),
            ("can'yt", "us", "can't"),
            ("shouldn'rt", "us", "shouldn't"),
            ("tis'", "us", "it's"),
            ("Tis'", "us", "It's"),
            ("its'", "us", "it's"),
            ("dont'", "us", "don't"),
            ("thats'", "us", "that's"),
            ("im'", "us", "i'm"),
            ("Im'", "us", "I'm"),
            ("lets'", "us", "let's"),
            ("agetns.md", "us", "agents.md"),
            ("cnofig.json", "us", "config.json"),
            ("servre.py", "us", "server.py"),
            ("cnetralie", "us", "centralize"),
            ("cnetralize", "us", "centralize"),
            ("subscirptions", "us", "subscriptions"),
            ("comunicatoin", "us", "communication"),
            ("expeirnece", "us", "experience"),
            ("epxerienmt", "us", "experiment"),
            ("experienmt", "us", "experiment"),
            ("dcomuenttaion", "us", "documentation"),
            ("imlpementtaion", "us", "implementation"),
            ("senstence:", "us", "sentence:"),
            ("senstrence:", "us", "sentence:"),
            ("sentec:", "us", "sentence:"),
            ("sentce", "us", "sentence"),
            ("expernce", "us", "experience"),
            ("langug", "us", "language"),
            ("sexpected.", "us", "expected."),
            ("tfast", "us", "fast"),
            ("eright?", "us", "right?"),
            ("p[olymarket", "us", "polymarket"),
            ("p[roblem", "us", "problem"),
            ("p[lease", "us", "please"),
            ("l;ike", "us", "like"),
            ("reall;y", "us", "really"),
            ("let;'s", "us", "let's"),
            ("let';s", "us", "let's"),
            ("don;'t", "us", "don't"),
            ("it;'s", "us", "it's"),
            ("I;'m", "us", "I'm"),
            ("Let;'s", "us", "Let's"),
            ("toekn", "us", "token"),
            ("inptu", "us", "input"),
            ("pathc", "us", "patch"),
            ("fethc", "us", "fetch"),
            ("stakc", "us", "stack"),
            ("queyr", "us", "query"),
            ("lsits", "us", "lists"),
            ("slakc", "us", "slack"),
            ("proyx", "us", "proxy"),
            ("theis", "us", "this"),
            ("wirth", "us", "with"),
            ("tjat", "us", "that"),
            ("wjen", "us", "when"),
            ("becsuse", "us", "because"),
            ("corrwct", "us", "correct"),
            ("expecyed", "us", "expected"),
            ("somethibg", "us", "something"),
            ("sentebce", "us", "sentence"),
            ("thibk", "us", "think"),
            ("maintentce", "us", "maintenance"),
            ("maintenace", "us", "maintenance"),
            ("maintenence", "us", "maintenance"),
            ("feroget", "us", "forget"),
            ("ferogets", "us", "forgets"),
            ("ferogetting", "us", "forgetting"),
            ("filaing", "us", "failing"),
            ("bferore", "us", "before"),
            ("swtiich", "us", "switch"),
            ("swticgh", "us", "switch"),
            ("porlbem", "us", "problem"),
            ("beucase", "us", "because"),
            ("wroknig", "us", "working"),
            ("lok", "us", "look"),
            ("wil", "us", "will"),
            ("wel", "us", "well"),
            ("wek", "us", "week"),
            ("fod", "us", "food"),
            ("correcT:", "us", "correct:"),
            ("CorrecT:", "us", "Correct:"),
            ("don'T:", "us", "don't:"),
            ("THis", "us", "This"),
            ("HEllo", "us", "Hello"),
            ("THe", "us", "The"),
            ("dillema", "us", "dilemma"),
            ("Dillema,", "us", "Dilemma,"),
            ("knowledgable", "us", "knowledgeable"),
            ("tommorow", "us", "tomorrow"),
            ("neccesary", "us", "necessary"),
            ("proffesional", "us", "professional"),
            ("acommodate", "us", "accommodate"),
            ("reccomend", "us", "recommend"),
            ("milennium", "us", "millennium"),
            ("definately", "us", "definitely"),
            ("seperate", "us", "separate"),
            ("accomodate", "us", "accommodate"),
            ("recieve", "us", "receive"),
            ("untill", "us", "until"),
            ("Teh", "us", "The"),
            ("Swtich,", "us", "Switch,"),
            ("שלוום", "il", "שלום"),
            ("כמובבן", "il", "כמובן"),
            ("תדוה", "il", "תודה"),
            ("שלםו", "il", "שלום"),
            ("לגמי", "il", "לגמרי"),
            ("בסדגר", "il", "בסדר"),
            ("יכויל", "il", "יכול"),
            ("אנמשים", "il", "אנשים"),
            ("ביכף", "il", "בכיף"),
            ("ראשוינת", "il", "ראשונית"),
            ("בתאילדנ", "il", "בתאילנד"),
            ("מתעינין", "il", "מתעניין"),
            ("מולשם,", "il", "מושלם,"),
            ("הורגץת", "il", "הורגת"),
            ("שלוןם", "il", "שלום"),
            ("בבבקשה", "il", "בבקשה"),
            ("ככבר", "il", "כבר"),
            ("לככל", "il", "לכל"),
            ("צרייך", "il", "צריך"),
            ("לההיות", "il", "להיות"),
            ("שסתצם", "il", "שסתם"),
            ("סתצם", "il", "סתם"),
            ("אינ", "il", "אני"),
            ("עודמ", "il", "עומד"),
            ("ללכ", "il", "לכל"),
            ("והמ", "il", "ומה"),
            ("צריכ", "il", "צריכה"),
            ("באמצ", "il", "באמצע"),
            ("אנחנ", "il", "אנחנו"),
            ("איחנטרקציה", "il", "אינטרקציה"),
            ("אפליחקציה", "il", "אפליקציה"),
            ("אינפוחרמציה", "il", "אינפורמציה"),
            ("טכנולוחגיה", "il", "טכנולוגיה"),
        ]
        for typo, lay, expected in should_fix:
            keys = string_to_keystrokes(typo, lay)
            res = self.det.suggest_minor_typo(keys, lay)
            self.assertIsNotNone(res, f"Expected minor typo fix for {typo!r} [{lay}] -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Must NEVER touch valid words, slang, elongations, tech tokens, names, or code
        must_keep = [
            ("nooo", "us"), ("sooo", "us"), ("oof", "us"), ("form", "us"), ("thee", "us"),
            ("foo;'bar", "us"), ("a;'s", "us"), ("x;'y", "us"),
            ("autoswitch", "us"), ("opencode", "us"), ("tailscale", "us"), ("alacritty", "us"), ("kubectl", "us"), ("uriva", "us"),
            ("uinput", "us"), ("fstring", "us"), ("vtable", "us"), ("devs", "us"), ("bobs", "us"),
            ("grok", "us"), ("plz", "us"), ("tbh", "us"), ("ctrl", "us"), ("HTTP", "us"),
            ("myVar", "us"), ("foo", "us"), ("שלוםםם", "il"), ("חחחח", "il"), ("סבבה", "il"),
            ("shouldn't", "us"), ("don't", "us"), ("uri's", "us"), ("hat's", "us"), ("her's", "us"),
            ("app's", "us"), ("o'clock", "us"), ("y'all", "us"), ("ma'am", "us"), ("o'connor", "us"),
            ("users'", "us"), ("friends'", "us"), ("chris'", "us"), ("boss'", "us"), ("'tis'", "us"), ("'dont'", "us"),
            ("gsettings", "us"), ("daemon.py", "us"), ("pyproject.toml", "us"), ("README.md", "us"),
            ("evdev.py", "us"), ("self.py", "us"), ("os.path", "us"),
            ("prompt2bot", "us"), ("myVar:", "us"), ("macOS:", "us"), ("iOS:", "us"),
            ("OpenAI:", "us"), ("HTTP:", "us"), ("correcT", "us"), ("pointY:", "us"),
            ("varA:", "us"), ("nodeX:", "us"), ("TVs", "us"), ("PCs", "us"), ("IDs", "us"),
            ("MHz", "us"), ("GHz", "us"), ("OSes", "us"), ("ADs", "us"), ("ITs", "us"),
            ("tok", "us"), ("dor", "us"), ("tal", "us"), ("fal", "us"), ("wal", "us"),
            ("dep", "us"), ("sem", "us"), ("god", "us"), ("ned", "us"), ("gh", "us"),
            ("porpoised", "us"), ("xserver", "us"), ("postgre", "us"), ("gabbles", "us"),
            ("fgets", "us"), ("fclose", "us"), ("fstat", "us"), ("rtime", "us"),
            ("readv", "us"), ("vcode", "us"), ("Theis", "us"), ("Wirth", "us"),
            ("amd", "us"), ("fadt", "us"), ("thinkg", "us"), ("thnk", "us"),
            ("p[x", "us"), ("dp[idx", "us"), ("map[key", "us"), ("arr[i]", "us"),
            ("foo;bar", "us"), ("out;put", "us"), ("[polymarket", "us"),
            # Transliterated Hebrew names / Heblish / international names & real English words
            ("elad", "us"), ("elad:", "us"), ("Elad:", "us"), ("itay", "us"), ("Itay", "us"),
            ("erel", "us"), ("liad", "us"), ("ginat", "us"), ("ruti", "us"), ("valev", "us"),
            ("beseder", "us"), ("shtein", "us"), ("techina", "us"),
            ("davi", "us"), ("amil", "us"), ("eben", "us"), ("leda", "us"), ("noe", "us"),
            ("acme", "us"), ("veer", "us"), ("untied", "us"), ("minuet", "us"), ("fromm", "us"),
            ("CNA", "us"), ("HSA", "us"), ("HSI", "us"), ("EHR", "us"),
            ("gte", "us"), ("nwo", "us"), ("blankest", "us"), ("contuses", "us"),
            ("sanserif", "us"), ("tinseled", "us"),
            ("פופ", "il"), ("ראפ", "il"), ("טיפ", "il"), ("ליפ", "il"),
            ("וואלה", "il"), ("אורי", "il"), ("לשום", "il"),
            # Real Hebrew inflections / slang / proclitics must NEVER be overcorrected
            ("הוטרגת", "il"), ("הוטרדת", "il"), ("הוחלפת", "il"), ("הוטבעת", "il"),
            ("הוסרת", "il"), ("הוחזרת", "il"), ("בהתקשורת", "il"), ("בשעבר", "il"),
            ("ממשתמשים", "il"), ("התשקורת", "il"), ("חורז", "il"), ("סיבב", "il"),
            ("אישש", "il"), ("ממחשב", "il"), ("ששלחתי", "il"), ("בבלוג", "il"),
            ("ללקוחה", "il"), ("ככולם", "il"), ("ככלל", "il"), ("ככזה", "il"),
            ("גבוהו", "il"),
        ]
        for word, lay in must_keep:
            keys = string_to_keystrokes(word, lay)
            res = self.det.suggest_minor_typo(keys, lay)
            self.assertIsNone(res, f"False positive typo fix on {word!r} [{lay}]: {res}")

        # 1-char shifted space across two adjacent words (e.g. 'creat ebias' -> 'create bias')
        space_fix = [
            ("creat", "ebias", "us", "create bias"),
            ("mak", "esure", "us", "make sure"),
            ("wor", "kwith", "us", "work with"),
            ("workw", "ith", "us", "work with"),
            ("firs", "ttime", "us", "first time"),
            ("goodi", "dea,", "us", "good idea,"),
            ("didn", "ot", "us", "did not"),
            ("doesn", "ot", "us", "does not"),
            ("isn", "ot", "us", "is not"),
            ("tha", "tis", "us", "that is"),
            ("thi", "sis", "us", "this is"),
            ("an", "dthe", "us", "and the"),
            ("i", "nthe", "us", "in the"),
            ("o", "fthe", "us", "of the"),
            ("t", "othe", "us", "to the"),
            ("can", "t", "us", "can't"),
            ("don", "t", "us", "don't"),
            ("didn", "t", "us", "didn't"),
            ("shouldn", "t", "us", "shouldn't"),
            ("Can", "t", "us", "Can't"),
            ("a", "nother", "us", "another"),
            ("A", "nother", "us", "Another"),
            ("to", "gether", "us", "together"),
            ("be", "tween", "us", "between"),
            ("a", "lmost", "us", "almost"),
            ("a", "gainst", "us", "against"),
            ("rep", "ort", "us", "report"),
            ("pro", "blem", "us", "problem"),
            ("שלו", "םעולם", "il", "שלום עולם"),
            ("לגמר", "ינכון", "il", "לגמרי נכון"),
        ]
        for w1, w2, lay, expected in space_fix:
            k1 = string_to_keystrokes(w1, lay)
            k2 = string_to_keystrokes(w2, lay)
            res = self.det.suggest_space_shift_typo(k1, k2, lay)
            self.assertIsNotNone(res, f"Expected space-shift fix for {w1!r} {w2!r} [{lay}]")
            self.assertEqual(res.to_text, expected)

        for w1, w2, lay in [
            ("install", "uinput", "us"),
            ("use", "evdev", "us"),
            ("run", "autoswitch", "us"),
            ("hi", "uriva", "us"),
            ("use", "npx", "us"),
            ("hello", "world", "us"),
            ("a", "lot", "us"),
            ("a", "part", "us"),
            ("a", "round", "us"),
            ("a", "way", "us"),
            ("a", "gent", "us"),
            ("in", "to", "us"),
            ("with", "out", "us"),
            ("some", "one", "us"),
            ("re", "port", "us"),
            ("fo", "r", "us"),
        ]:
            k1 = string_to_keystrokes(w1, lay)
            k2 = string_to_keystrokes(w2, lay)
            self.assertIsNone(
                self.det.suggest_space_shift_typo(k1, k2, lay),
                f"False positive space-shift fix on {w1!r} {w2!r}",
            )

        # Missing-space split across two merged high-frequency words (e.g. 'thisnew' -> 'this new')
        split_fix = [
            ("thisnew", "us", "this new"),
            ("Thisnew", "us", "This new"),
            ("thisfeature", "us", "this feature"),
            ("thisbug", "us", "this bug"),
            ("thisis", "us", "this is"),
            ("ofthe", "us", "of the"),
            ("inthe", "us", "in the"),
            ("tothe", "us", "to the"),
            ("andthe", "us", "and the"),
            ("thatis", "us", "that is"),
            ("aboutthis", "us", "about this"),
            ("fixthis", "us", "fix this"),
            ("wantto", "us", "want to"),
            ("haveto", "us", "have to"),
            ("goingto", "us", "going to"),
            ("needto", "us", "need to"),
            ("theyare", "us", "they are"),
            ("doesnot", "us", "does not"),
            ("isnot", "us", "is not"),
            ("reallyknowledgable", "us", "really knowledgeable"),
            ("reallygood", "us", "really good"),
            ("veryimportant", "us", "very important"),
            ("actuallyworking", "us", "actually working"),
            ("thesntence", "us", "the sentence"),
            ("theproblm", "us", "the problem"),
            ("themessge", "us", "the message"),
            ("thisswtich", "us", "this switch"),
            ("reallyimprtant", "us", "really important"),
            ("שלוםעולם", "il", "שלום עולם"),
            ("אניחושב", "il", "אני חושב"),
            ("איןבעיה", "il", "אין בעיה"),
            ("תודהרבה", "il", "תודה רבה"),
            ("גםאני", "il", "גם אני"),
            ("איךזה", "il", "איך זה"),
            ("רקרגע", "il", "רק רגע"),
            ("עודמעט", "il", "עוד מעט"),
        ]
        for merged, lay, expected in split_fix:
            keys = string_to_keystrokes(merged, lay)
            res = self.det.suggest_missing_space_typo(keys, lay)
            self.assertIsNotNone(res, f"Expected missing-space split for {merged!r} [{lay}] -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Must NEVER split real words, tech compounds, or code keywords/operators
        must_not_split = [
            ("tailscale", "us"), ("autoswitch", "us"), ("wireguard", "us"), ("opencode", "us"),
            ("typescript", "us"), ("worktree", "us"), ("websearch", "us"), ("backend", "us"),
            ("frontend", "us"), ("endpoint", "us"), ("localhost", "us"), ("filename", "us"),
            ("newline", "us"), ("whitespace", "us"), ("backspace", "us"), ("passthrough", "us"),
            ("typeof", "us"), ("sizeof", "us"), ("nameof", "us"), ("oneof", "us"), ("anyof", "us"),
            ("allof", "us"), ("isspace", "us"), ("isfile", "us"), ("islower", "us"), ("foreach", "us"),
            ("forall", "us"), ("forloop", "us"), ("init", "us"), ("asin", "us"), ("todo", "us"), ("readme", "us"),
            ("fixme", "us"), ("cannot", "us"), ("without", "us"), ("within", "us"), ("outreach", "us"),
            ("something", "us"), ("somewhere", "us"), ("therefore", "us"), ("otherwise", "us"),
            ("outdoes", "us"), ("overdoes", "us"), ("whereon", "us"), ("hereabout", "us"),
            ("שלום", "il"), ("בסדר", "il"), ("לגמרי", "il"), ("מחשבים", "il"), ("בישראל", "il"),
        ]
        for safe_w, lay in must_not_split:
            keys = string_to_keystrokes(safe_w, lay)
            res = self.det.suggest_missing_space_typo(keys, lay)
            self.assertIsNone(res, f"False positive missing-space split on {safe_w!r} [{lay}]: {res}")

        # Contextual disambiguation (lookbehind & 1-word lookahead back-correction)
        ctx_fix = [
            ("i", "thnk", "think", False),
            ("don't", "thnk", "think", False),
            ("i", "thinkg", "think", False),
            ("this", "thinkg", "thing", False),
            ("as", "fadt", "fast", False),
            ("in", "fadt", "fact", False),
            ("beginning", "onf", "of", False),
            ("thnk", "you", "thank you", True),
            ("thnk", "about", "think about", True),
            ("thinkg", "is", "thing is", True),
            ("thinkg", "about", "think about", True),
            ("fadt", "as", "fast as", True),
            ("fadt", "that", "fact that", True),
            ("amd", "the", "and the", True),
            ("amd", "i", "and i", True),
            ("amd", "when", "and when", True),
            ("som", "now", "so now", True),
            ("som", "i", "so i", True),
            ("som", "we", "so we", True),
            ("som", "more", "some more", True),
            ("som", "of", "some of", True),
            ("for", "yu", "you", False),
            ("thank", "yu", "you", False),
            ("yu", "can", "you can", True),
            ("yu", "know", "you know", True),
        ]
        for w1, w2, expected, exp_replaces_prev in ctx_fix:
            k1 = string_to_keystrokes(w1, "us")
            k2 = string_to_keystrokes(w2, "us")
            res = self.det.suggest_context_typo(k1, k2, "us")
            self.assertIsNotNone(res, f"Expected context typo fix for {w1!r} {w2!r}")
            dec, replaces_prev = res
            self.assertEqual(dec.to_text, expected)
            self.assertEqual(replaces_prev, exp_replaces_prev)

        for w1, w2 in [
            ("amd", "gpu"),
            ("amd", "ryzen"),
            ("amd", "also"),
            ("AMD", "the"),
            ("SOM", "now"),
            ("for", "Yu"),
            ("Yu", "can"),
            ("hello", "world"),
        ]:
            k1 = string_to_keystrokes(w1, "us")
            k2 = string_to_keystrokes(w2, "us")
            self.assertIsNone(
                self.det.suggest_context_typo(k1, k2, "us"),
                f"False positive context typo fix on {w1!r} {w2!r}",
            )

    def test_slash_commands_typed_in_hebrew_switch_to_us(self) -> None:
        """Slash commands typed while stuck in Hebrew (e.g. `.מק'` -> `/new`, `.יקךפ` -> `/help`)
        must switch cleanly both on word boundary and live mid-word, while keeping `.שלום`, `...שלום`,
        and Unix paths in US (`/etc`, `/usr`, `/new`) untouched."""
        for cmd in [
            "/new", "/help", "/clear", "/exit", "/quit", "/compact", "/status",
            "/model", "/init", "/diff", "/fix", "/commit", "/reset",
            "/bug", "/run", "/set", "/get", "/push", "/chat",
        ]:
            keys = string_to_keystrokes(cmd, "us")
            res = self.det.detect(keys, "il", ["us", "il"])
            self.assertIsNotNone(res, f"Expected slash command switch for {cmd!r}")
            self.assertEqual(res.to_layout, "us")
            self.assertEqual(res.to_text, cmd)

        # Live mid-word detection before Space/Enter (including commands whose Hebrew core is attested, e.g. `.נוע` -> `/bug`)
        for cmd in ["/new", "/bug", "/run", "/set", "/get", "/push", "/chat"]:
            cmd_keys = string_to_keystrokes(cmd, "us")
            pref = self.det.detect_prefix(cmd_keys, "il", ["us", "il"])
            self.assertIsNotNone(pref, f"Expected live mid-word slash switch for {cmd!r}")
            self.assertEqual(pref.to_layout, "us")
            self.assertEqual(pref.to_text, cmd)

        # Safety: accidental leading '.' before real Hebrew words or ellipsis must NOT switch
        slash_key = string_to_keystrokes("/", "us")
        for hw in ["שלום", "תודה", "לגמרי", "אחלה", "שניר"]:
            keys = slash_key + string_to_keystrokes(hw, "il")
            self.assertIsNone(self.det.detect(keys, "il", ["us", "il"]), f"False positive on .{hw}")
            self.assertIsNone(self.det.detect_prefix(keys, "il", ["us", "il"]), f"Mid-word FP on .{hw}")
        ellipsis_keys = slash_key * 3 + string_to_keystrokes("שלום", "il")
        self.assertIsNone(self.det.detect(ellipsis_keys, "il", ["us", "il"]))

        # Safety: slash commands and Unix paths typed in US must NEVER switch to Hebrew
        for path in ["/new", "/etc", "/usr", "/var", "/bin", "/tmp", "/home"]:
            keys = string_to_keystrokes(path, "us")
            self.assertIsNone(self.det.detect(keys, "us", ["us", "il"]), f"False positive on US {path}")

    def test_joint_multi_word_sequence_detection_and_safety(self) -> None:
        """Joint Bayesian multi-word detection catches 2-word wrong-layout phrases where
        neither word crosses single-word threshold alone (e.g. 'guss purr' -> 'עודד פורר',
        'nh pv' -> 'מי פה', 'vo pv' -> 'הם פה', 'ha kv' -> 'יש לה'), while never false-triggering
        on real English phrases ('ha ha', 'go go', 'cat purr', 'ac dc', 'pr ci')."""
        for intended_he in ["עודד פורר", "מי פה", "הם פה", "יש לה", "עד כה", "אמא באה", "אדון שלם"]:
            word_keys = [string_to_keystrokes(w, "il") for w in intended_he.split()]
            dec = self.det.detect_sequence(word_keys, "us", ["us", "il"])
            self.assertIsNotNone(dec, f"Expected sequence switch for {intended_he!r}")
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, intended_he)

        # Mid-word Path C also catches catastrophically improbable US prefixes whose full Hebrew word is attested
        for us_typed, expected_he in [("tfkx", "אכלס"), ("euabhr", "קושניר"), ("khcrni", "ליברמן")]:
            keys = string_to_keystrokes(us_typed, "us")
            dec = self.det.detect_prefix(keys, "us", ["us", "il"])
            self.assertIsNotNone(dec, f"Expected live mid-word switch for {us_typed!r} -> {expected_he!r}")
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, expected_he)

        # Safety: real English phrases & tech terms must NEVER trigger sequence or Path C switches
        for safe_phrase in ["ha ha", "go go", "cat purr", "my purr", "drug guns", "ac dc", "tv hd", "pr ci"]:
            word_keys = [string_to_keystrokes(w, "us") for w in safe_phrase.split()]
            self.assertIsNone(
                self.det.detect_sequence(word_keys, "us", ["us", "il"]),
                f"False positive sequence switch on {safe_phrase!r}",
            )
        for safe_tech in ["nvtop", "gsettings", "xwayland", "journalctl"]:
            keys = string_to_keystrokes(safe_tech, "us")
            for k in range(3, len(keys) + 1):
                self.assertIsNone(
                    self.det.detect_prefix(keys[:k], "us", ["us", "il"]),
                    f"False positive mid-word switch on {safe_tech!r} at {k}",
                )

    def test_lead_nonadj_tech_compound_double_fatfinger_and_ou_context(self) -> None:
        """Regression + safety tests for Reports #4–#7:
        - Non-adjacent stray leading letter ('wbeing' -> 'being', 'wthat' -> 'that', 'wfrom' -> 'from')
        - Tech-suffix compounds ('isntantdb' -> 'instantdb', 'fasatpi' -> 'fastapi', 'locladb' -> 'localdb')
        - Double non-consecutive adjacent-key fat-finger ('topklen' -> 'token', 'swiotcgh' -> 'switch')
        - Contextual lowercase 'ou' -> 'you' ('ou don't' -> 'you don't', 'thank ou' -> 'you')."""
        for typed, expected in [
            ("wbeing", "being"),
            ("Wbeing", "Being"),
            ("wthat", "that"),
            ("wfrom", "from"),
            ("bthere", "there"),
            ("olately", "lately"),
            ("isntantdb", "instantdb"),
            ("fasatpi", "fastapi"),
            ("locladb", "localdb"),
            ("chratjs", "chartjs"),
            ("topklen", "token"),
            ("swiotcgh", "switch"),
            ("prtoblerm", "problem"),
            ("comnpuiter", "computer"),
            ("mressagre", "message"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected typo fix for {typed!r} -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Safety: tech prefixes, capitalized names, valid tech compounds, and 'ou'/'OU' alone stay untouched
        for safe in [
            "uinput", "cgroups", "cgroup", "qsort", "bsearch", "pkill", "pthreads", "fstring",
            "jquery", "iphone", "ebook", "zshell", "Hwhite", "Wblack", "Lyoung",
            "xserver", "xclient", "zstream", "wstring", "wstream", "ostream", "plighting",
            "instantdb", "duckdb", "vectordb", "threejs", "nextjs", "fastapi", "localdb", "webgpu",
            "bucksaw", "ou", "OU",
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive typo fix on {safe!r}",
            )

        # Space-shift Tier 2: 'weh ave' -> 'we have' (while protecting real street names like 'park ave')
        res_weh = self.det.suggest_space_shift_typo(
            string_to_keystrokes("weh", "us"), string_to_keystrokes("ave", "us"), "us"
        )
        self.assertIsNotNone(res_weh)
        self.assertEqual(res_weh.to_text, "we have")
        for w1, w2 in [("park", "ave"), ("fifth", "ave"), ("oak", "ave"), ("the", "ave"), ("we", "ave")]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                ),
                f"False positive space-shift on {w1!r} {w2!r}",
            )

        # Contextual lowercase 'ou' -> 'you' (never touches 'way ou', 'go ou', 'OU', 'Ou', 'ou guys')
        for w1, w2, expected_text, expected_prev in [
            ("ou", "don't", "you don't", True),
            ("ou", "can", "you can", True),
            ("ou", "are", "you are", True),
            ("thank", "ou", "you", False),
            ("can", "ou", "you", False),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
            )
            self.assertIsNotNone(res, f"Expected context fix for {w1!r} {w2!r}")
            self.assertEqual(res[0].to_text, expected_text)
            self.assertEqual(res[1], expected_prev)

        for w1, w2 in [
            ("way", "ou"),
            ("go", "ou"),
            ("find", "ou"),
            ("OU", "don't"),
            ("Ou", "don't"),
            ("ou", "guys"),
            ("ou", "all"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                ),
                f"False positive context fix on {w1!r} {w2!r}",
            )

    def test_apos_s_contractions_6char_double_insert_and_7char_swap_omit(self) -> None:
        """Regression + safety tests for `'s` contraction typos (`waht's` -> `what's`),
        6-char double-insertion (`sopmoe` -> `some`), and 7-char swap+omission (`lknedin` -> `linkedin`)."""
        for typed, expected in [
            ("waht's", "what's"),
            ("Waht's", "What's"),
            ("waht's?", "what's?"),
            ("taht's", "that's"),
            ("thta's", "that's"),
            ("whta's", "what's"),
            ("tehre's", "there's"),
            ("wehre's", "where's"),
            ("hree's", "here's"),
            ("hwo's", "who's"),
            ("seh's", "she's"),
            ("someoen's", "someone's"),
            ("tdoay's", "today's"),
            ("it''s", "it's"),
            ("that''s", "that's"),
            ("what''s", "what's"),
            ("let''s", "let's"),
            ("sopmoe", "some"),
            ("thaqtr", "that"),
            ("wiythj", "with"),
            ("fropmn", "from"),
            ("whsaty", "what"),
            ("thsius", "this"),
            ("lknedin", "linkedin"),
            ("prbolms", "problems"),
            ("mssaegs", "messages"),
            ("paltfrm", "platform"),
            ("encyption", "encryption"),
            ("corect", "correct"),
            ("corect)", "correct)"),
            ("beter", "better"),
            ("ofice", "office"),
            ("efect", "effect"),
            ("folow", "follow"),
            ("hapen", "happen"),
            ("adition", "addition"),
            ("imediate", "immediate"),
            ("ppor", "poor"),
            ("Ppor", "Poor"),
            ("llok", "look"),
            ("bbok", "book"),
            ("ggod", "good"),
            ("ffod", "food"),
            ("sstil", "still"),
            ("fllor", "floor"),
            ("hhelo", "hello"),
            ("delte", "delete"),
            ("buttn", "button"),
            ("flter", "filter"),
            ("servr", "server"),
            ("thiss", "this"),
            ("forr", "for"),
            ("likee", "like"),
            ("aree", "are"),
            ("froom", "from"),
            ("srtat", "start"),
            ("wlka", "walk"),
            ("htru", "thru"),
            ("wthi", "with"),
            ("bcka", "back"),
            ("wnta", "want"),
            ("tkea", "take"),
            ("mkea", "make"),
            ("fsirt", "first"),
            ("tnhik", "think"),
            ("abtou", "about"),
            ("smlla", "small"),
            ("myt", "my"),
            ("myu", "my"),
            ("myg", "my"),
            ("inb", "in"),
            ("ofg", "of"),
            ("onb", "on"),
            ("dupate", "update"),
            ("udapte", "update"),
            ("ldeete", "delete"),
            ("ecrate", "create"),
            ("rsever", "server"),
            ("achnge", "change"),
            ("fbeore", "before"),
            ("walays", "always"),
            ("dekstop", "desktop"),
            ("meail", "email"),
            ("emial", "email"),
            ("mty", "my"),
            ("aqs", "as"),
            ("bgy", "by"),
            ("ijt", "it"),
            ("wqe", "we"),
            ("gemiin", "gemini"),
            ("withdrawas", "withdrawals"),
            ("higlihgtes", "highlights"),
            ("higlhigtes", "highlights"),
            ("enterpuenrer", "entrepreneur"),
            ("basicall", "basically"),
            ("specificall", "specifically"),
            ("automaticall", "automatically"),
            ("m,ake", "make"),
            ("k,now", "know"),
            ("wor,k", "work"),
            ("fro,m", "from"),
            ("neverinnd", "nevermind"),
            ("mesage", "message"),
            ("especialy", "especially"),
            ("conveiton", "convention"),
            ("ehre", "here"),
            ("donw", "down"),
            ("jnot", "not"),
            ("dfor", "for"),
            ("uyou", "you"),
            ("sacn", "scan"),
            ("csah", "cash"),
            ("taem", "team"),
            ("opur", "our"),
            ("thge", "the"),
            ("fopr", "for"),
            ("anmd", "and"),
            ("arfe", "are"),
            ("yoyu", "you"),
            ("cluodfalre", "cloudflare"),
            ("jaavscirpt", "javascript"),
            ("tyepscirpt", "typescript"),
            ("kuebrneets", "kubernetes"),
            ("menaingulf", "meaningful"),
            ("fitler", "filter"),
            ("peolpe", "people"),
            ("reveiw", "review"),
            ("desgin", "design"),
            ("woont", "won't"),
            ("wontt", "won't"),
            ("doont", "don't"),
            ("caant", "can't"),
            ("isntt", "isn't"),
            ("osomeone", "someone"),
            ("basicaly", "basically"),
            ("actualy", "actually"),
            ("whyu", "why"),
            ("notg", "not"),
            ("cldouflare", "cloudflare"),
            ("swiope", "swipe"),
            ("dssktop", "desktop"),
            ("vemuies", "venues"),
            ("performers/vemuies", "performers/venues"),
            ("status/nexxt", "status/next"),
            ("before/atfer", "before/after"),
            ("suggggeestions", "suggestions"),
            ("commmmments", "comments"),
            ("probbbaably", "probably"),
            ("mistrake", "mistake"),
            ("mistrake)", "mistake)"),
            ("artricle", "article"),
            ("systerms", "systems"),
            ("centrury", "century"),
            ("ncie", "nice"),
            ("hepl", "help"),
            ("watn", "want"),
            ("opne", "open"),
            ("tehm", "them"),
            ("ocde", "code"),
            ("messagef", "message"),
            ("becausew", "because"),
            ("peoplek", "people"),
            ("languagef", "language"),
            ("keybod?", "keyboard?"),
            ("keybrd", "keyboard"),
            ("lke", "like"),
            ("hve", "have"),
            ("tey", "they"),
            ("tme", "time"),
            ("liek", "like"),
            ("thye", "they"),
            ("succinet", "succinct"),
            ("exmplae", "example"),
            ("exmplaes", "examples"),
            ("imagef", "image"),
            ("esaiyl", "easily"),
            ("poelpe", "people"),
            ("heandle", "handle"),
            ("il'll", "i'll"),
            ("im'm", "i'm"),
            ("iv've", "i've"),
            ("dont't", "don't"),
            ("wer're", "we're"),
            ("youl'll", "you'll"),
            ("succeded", "succeeded"),
            ("eys", "yes"),
            ("yse", "yes"),
            ("oen", "one"),
            ("egt", "get"),
            ("uor", "our"),
            ("wrk", "work"),
            ("bck", "back"),
            ("tke", "take"),
            ("evn", "even"),
            ("ony", "only"),
            ("wih", "with"),
            ("wht", "what"),
            ("whn", "when"),
            ("geting", "getting"),
            ("loking", "looking"),
            ("suport", "support"),
            ("posible", "possible"),
            ("sitll", "still"),
            ("abotu", "about"),
            ("whcih", "which"),
            ("woudl", "would"),
            ("fisrt", "first"),
            ("wolrd", "world"),
            ("disconnctes", "disconnects"),
            ("usernam,e", "username"),
            ("uisernmam,e", "username"),
            ("m,alfucntion", "malfunction"),
            ("exmpl,ae", "example"),
            ("thje", "the"),
            ("trhe", "the"),
            ("ansd", "and"),
            ("fotr", "for"),
            ("thse", "these"),
            ("deksotp", "desktop"),
            ("porbelm", "problem"),
            ("wroknig", "working"),
            ("tsetnig", "testing"),
            ("laso", "also"),
            ("tiem", "time"),
            ("wnat", "want"),
            ("nede", "need"),
            ("maed", "made"),
            ("software-factorty", "software-factory"),
            ("open-soruce", "open-source"),
            ("auto-swtich", "auto-switch"),
            ("sofwtare-factory", "software-factory"),
            ("cross-paltform", "cross-platform"),
            ("experiemmtn", "experiment"),
            ("sundso", "sounds"),
            ("wrkingo", "working"),
            ("tattention", "attention"),
            ("tattention.", "attention."),
            ("tisrelf", "itself"),
            ("tisrelf,", "itself,"),
            ("shuld", "should"),
            ("shold", "should"),
            ("relly", "really"),
            ("befoe", "before"),
            ("ireversisble", "irreversible"),
            ("ture", "true"),
            ("ture.", "true."),
            ("uri.valevski@gmial.com", "uri.valevski@gmail.com"),
            ("alice@gamil.com", "alice@gmail.com"),
            ("bob@gmail.con", "bob@gmail.com"),
            ("dev@hotmial.com", "dev@hotmail.com"),
            ("user@outlok.com", "user@outlook.com"),
            ("me@protonmial.com", "me@protonmail.com"),
            ("moer", "more"),
            ("soem", "some"),
            ("receipet", "receipt"),
            ("receipet?", "receipt?"),
            ("interst", "interest"),
            ("govenment", "government"),
            ("avaiable", "available"),
            ("ecnypted", "encrypted"),
            ("dayu", "day"),
            ("hadr", "had"),
            ("oveffit", "overfit"),
            ("oveffit)", "overfit)"),
            ("webhhook", "webhook"),
            ("webhhook,", "webhook,"),
            ("subttask", "subtask"),
            ("paywwall", "paywall"),
            ("webhhok.", "webhook."),
            ("runbbok", "runbook"),
            ("paywwal", "paywall"),
            ("schhol", "school"),
            ("sttret", "street"),
            ("smmoth", "smooth"),
            ("gtibhu", "github"),
            ("ptynho", "python"),
            ("bttuno", "button"),
            ("whwy", "why"),
            ("adnd", "and"),
            ("ntot", "not"),
            ("btut", "but"),
            ("hihs", "his"),
            ("cacn", "can"),
            ("whwo", "who"),
            ("hohw", "how"),
            ("susbcirtiopsn", "subscriptions"),
            ("susbcripitons", "subscriptions"),
            ("docuemntaiton", "documentation"),
            ("enviornmetn", "environment"),
            ("usnderstsand", "understand"),
            ("exspescting", "expecting"),
            ("implsemesnt", "implement"),
            ("devseloepment", "development"),
            ("releated", "related"),
            ("relayted", "related"),
            ("uneless", "unless"),
            ("(uneless", "(unless"),
            ("attenition", "attention"),
            ("pelease", "please"),
            ("beofore", "before"),
            ("startted", "started"),
            ("tbhrough", "through"),
            ("ptla", "ptal"),
            ("lgmt", "lgtm"),
            ("tdlr", "tldr"),
            ("alsop", "also"),
            ("everyt", "every"),
            ("outsdie", "outside"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected typo fix for {typed!r} -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Space-shift Tier 3: two unnatural lowercase abbreviations/artifacts ('ar ea' -> 'are a', etc.)
        for w1, w2, expected in [
            ("ar", "ea", "are a"),
            ("th", "ea", "the a"),
            ("toy", "ou", "to you"),
            ("ih", "ave", "i have"),
            ("wa", "snot", "was not"),
            ("t", "he", "the"),
            ("th", "e", "the"),
            ("t", "his", "this"),
            ("w", "ith", "with"),
            ("hav", "e", "have"),
            ("fro", "m", "from"),
            ("ont", "his", "on this"),
            ("ont", "he", "on the"),
            ("tot", "he", "to the"),
            ("oft", "he", "of the"),
            ("tot", "his", "to this"),
            ("oft", "his", "of this"),
            ("itt", "he", "it the"),
            ("itt", "his", "it this"),
            ("an", "dit", "and it"),
            ("t", "odo", "to do"),
            ("t", "obe", "to be"),
            ("h", "eis", "he is"),
            ("o", "nme", "on me"),
            ("c", "ontext", "context"),
            ("c", "omment", "comment"),
            ("p", "roblem", "problem"),
            ("d", "ocument", "document"),
            ("w", "orking", "working"),
            ("justm", "anages", "just manages"),
            ("thisp", "roblem", "this problem"),
            ("thec", "ontext", "the context"),
            ("abou", "tthe", "about the"),
            ("migh", "tthink", "might think"),
        ]:
            res_ss = self.det.suggest_space_shift_typo(
                string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
            )
            self.assertIsNotNone(res_ss, f"Expected space-shift fix for {w1!r} {w2!r}")
            self.assertEqual(res_ss.to_text, expected)
        # Override metadata: broken w1 overrides minor omit/repeat on w2, while valid w1 does not
        for w1, w2, exp_override in [
            ("justm", "anages", ("omit",)),
            ("thisp", "roblem", ("omit",)),
            ("thec", "ontext", ("omit",)),
            ("c", "ontext", ("omit",)),
            ("a", "lmost", ("omit",)),
            ("abou", "tthe", ("repeat", "insert")),
            ("migh", "tthink", ("repeat", "insert")),
            ("your", "esponse", ()),
            ("its", "ervice", ()),
            ("them", "anages", ()),
            ("no", "tthe", ()),
        ]:
            res_ov = self.det.suggest_space_shift_typo(
                string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
            )
            self.assertIsNotNone(res_ov, f"Expected space-shift decision for {w1!r} {w2!r}")
            self.assertEqual(res_ov.override_kinds, exp_override, f"Unexpected override_kinds for {w1!r} {w2!r}")
        for w1, w2 in [
            ("AR", "EA"), ("park", "ave"), ("inn", "ot"), ("ally", "ou"),
            ("f", "or"), ("h", "is"), ("h", "as"), ("w", "as"), ("c", "an"),
            ("on", "e"), ("no", "t"), ("you", "r"), ("a", "bout"), ("x", "or"), ("T", "he"),
            ("inf", "or"), ("fort", "he"), ("not", "his"), ("on", "his"), ("T", "odo"),
            ("x", "axis"), ("f", "string"), ("c", "style"), ("c", "lang"),
            ("p", "val"), ("m", "alloc"), ("g", "mail"), ("n", "ginx"), ("C", "ontext"),
        ]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                ),
                f"False positive space-shift on {w1!r} {w2!r}",
            )

        # Missing space before compound/medium-freq words ('havewebhook' -> 'have webhook')
        for typed, expected in [
            ("havewebhook", "have webhook"),
            ("thiswebhook", "this webhook"),
            ("haveautoswitch", "have autoswitch"),
            ("theopencode", "the opencode"),
            ("havetailscale", "have tailscale"),
            ("thispermission", "this permission"),
            ("seea", "see a"),
            ("havea", "have a"),
            ("makea", "make a"),
            ("froma", "from a"),
            ("ascene", "a scene"),
            ("abook", "a book"),
            ("afeature", "a feature"),
            ("aproblem", "a problem"),
            ("missedone", "missed one"),
            ("goodone", "good one"),
            ("niceone", "nice one"),
            ("newone", "new one"),
            ("fixedone", "fixed one"),
            ("triedone", "tried one"),
            ("bebable", "be able"),
            ("inbthe", "in the"),
            ("tobthe", "to the"),
            ("canbbe", "can be"),
            ("willbbe", "will be"),
            ("isee", "i see"),
            ("ihave", "i have"),
            ("iwas", "i was"),
            ("iwant", "i want"),
            ("ineed", "i need"),
            ("ithink", "i think"),
            ("iknow", "i know"),
            ("iwill", "i will"),
            ("iwould", "i would"),
            ("ishould", "i should"),
            ("icould", "i could"),
        ]:
            res = self.det.suggest_missing_space_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected missing-space split for {typed!r} -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Safety: productive `'s` possessives, proper names, and 6-7 char tech/name identifiers stay untouched
        for safe in [
            "uri's", "hat's", "app's", "her's", "alice's", "claude's", "elad's", "uriva's",
            "shlomi's", "kushnir's", "bob's", "dan's", "cat's", "git's", "llm's", "gpt's",
            "lte's", "ti's", "eh's", "Btu's", "davi's", "itay's", "fromm's",
            "Sopmoe", "shlomi", "urivak", "kushni", "xorgcf", "libzst", "zlibng",
            "systemd", "wayland", "xserver", "kushnir", "shlomit", "cgroups", "vmlinuz",
            "deceasing", "notwithstanding", "therewithal", "whatsoever", "heretofore",
            "webhook", "autoswitch", "opencode",
            "mmio", "mmap", "sshd", "ttys", "uuid", "ggml", "gguf", "llvm", "ttft", "llms", "ddns",
            "deice", "wrier", "fromm", "thee", "yess", "nooo", "butt", "cann", "nott",
            "htop", "btop", "lsof", "fsck", "mkfs", "nvim", "tmux", "htmx", "trpc", "pnpm",
            "uwsgi", "glibc", "btrfs", "nmcli", "evdev", "dmesg", "lsblk", "lspci",
            "Myt", "MYT", "IFD", "awt", "bge", "bne", "odf", "tfo", "mne", "qat", "azt", "wriest",
            "zurich", "england", "alines", "ginat", "odr", "okr", "Mty", "MTY", "uman",
            "Seea", "oura", "alice@gmail.com", "user@example.com", "kreaken",
            "factotums", "highlanders", "higlihgte", "replensiihes",
            "misdealing", "conservation", "conversation",
            "so,me", "co,me", "we,ll", "a,ll", "al,so", "key,val", "x,y", "1,000",
            "Ascene", "async", "await", "coffined", "porpoised", "enconmis",
            "cadr", "copr", "imke", "enck", "lnk", "Jnot",
            "Opur", "hostlers", "infields", "reputing",
            "Fitler", "decnet", "arised", "wont", "dont", "cant", "cantt",
            "Whyu", "savvies", "usr/bin", "src/vemuies", "etc/hosts", "a/b", "w/o", "permfremrs/",
            "gooood", "woooow", "pleeease", "reeeally", "yessss", "yeeessss", "hmmmm",
            "blankest", "Mistrake", ":shru", ":smil", ":thumbsup", ":wq",
            "Ncie", "ptal", "guuy", "missedonec", "someone", "milestone", "timezone",
            "standalone", "CapitalOne", "MediaOne", "Missedone",
            "journald", "dockerd", "bluetoothd", "printf", "sprintf", "fprintf", "Messagef",
            "Keybod", "passwd", "stdout", "stderr", "youll", "ned",
            "epepaelaing", "juts", "weer", "evry", "Liek", "Thye", "Tey", "TME", "slummer",
            "inband", "canbus", "webable", "webonly", "outbox", "onboard", "forbid",
            "Shevat", "Indianan", "wth", "tht", "frm", "sababa", "shabbat", "bebop",
            "id'd", "ID'd", "bill's", "suer", "exampection", "tis", "Tis", "TIS", "Eys", "EYS",
            "WRK", "Wrk", "Ony", "ONY", "Thm", "THM", "Valey", "Sitll", "Balck", "sepak",
            "sueraneme", "Thje", "omne", "yoku", "bhut",
            "mask,img", "val,idx", "k,means", "m,step", "l,value", "yaml,toml",
            "Laso", "Tahn", "Nede", "Yera", "Tiem",
            "software-factory", "auto-scaler", "grid-cols", "flex-shrink", "bg-slate",
            "--factorty", "x-ray", "UTF-8", "react-dom", "node-gyp", "py-yaml",
            "SIGTTIN", "mcommerce", "Rieman", "issue0", "var0", "item0",
            "pap", "tst", "bne", "iu", "yt", "prpose", "neded", "campign", "provde", "trned",
            "omments", "poposed", "erform", "defned", "deined", "Shuld", "Relly",
            "Ture", "fisable",
            "Moer", "MOER", "Soem", "SOEM", "Receipet",
            "Isee", "iSee", "ISEE", "Ihave", "iget", "iput", "iset", "iman", "ione", "iago", "IITs",
            "sleeking", "bushiness", "crooking",
            "Dayu", "Hadr", "Interst", "Ecnypted", "thenm", "PTLA", "Ptla", "LGMT", "TDLR",
            "webhho", "nitzan", "ofof", "Oveffit", "Webhhook", "Webhhok", "Gtibhu", "Whwy",
            "dwyane", "gaertn", "lpadmin", "setleds", "poophead", "gnudate",
            "Susbcirtiopsn", "actualises", "redevelops", "Israelite", "intaglios", "lagniappe",
            "Usnderstsand", "leogged", "amaaazing", "pleeease", "sieveking",
            "oto", "OTO", "Oto", "Releated", "Relayted", "Uneless",
            "goround", "redport", "listgen", "redtail", "multipole",
            "Alsop", "ALSOP", "thanh", "wellp", "willo", "looki",
            "fomr", "eflt", "ofrm", "elft", "rcae",
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive typo fix on {safe!r}",
            )
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive split on {safe!r}",
            )

        # Leaked trailing-omit rollover prefix stripping (e.g. 'suppor' + Space -> 'support '
        # while rollover 't' lands on 'twebhhook,' -> 'webhook,' or 'twebhook' -> 'webhook')
        for leaked_ch, typed, expected in [
            ("t", "twebhhook,", "webhook,"),
            ("t", "twebhook,", "webhook,"),
            ("t", "twebhook", "webhook"),
            ("t", "tservices", "services"),
            ("t", "tgithub", "github"),
        ]:
            res_lk = self.det.suggest_leaked_omit_prefix_typo(
                string_to_keystrokes(typed, "us"), "us", leaked_ch
            )
            self.assertIsNotNone(res_lk, f"Expected leaked-omit fix for [{leaked_ch}] {typed!r}")
            self.assertEqual(res_lk.to_text, expected)
        for leaked_ch, safe_lk in [
            ("t", "tissues"), ("t", "the"), ("t", "tools"), ("t", "tailscale"),
            ("t", "tapis"), ("t", "(twebhook"), ("t", "Twebhook"), ("t", "txyz"),
        ]:
            self.assertIsNone(
                self.det.suggest_leaked_omit_prefix_typo(
                    string_to_keystrokes(safe_lk, "us"), "us", leaked_ch
                ),
                f"False positive leaked-omit fix on [{leaked_ch}] {safe_lk!r}",
            )

        # Hebrew internal-sofit adjacent-key insertion ('מתקןם' -> 'מתקן', 'כןם' -> 'כן', 'איןם' -> 'אין', 'זיוןני' -> 'זיוני')
        for typed_he, expected_he in [
            ("מתקןם", "מתקן"),
            ("כמובןם", "כמובן"),
            ("זמןם", "זמן"),
            ("איןם", "אין"),
            ("כןם", "כן"),
            ("זיוןני", "זיוני"),
            ("בהלחה", "בהצלחה"),
            ("לפמים", "לפעמים"),
            ("שאנחו", "שאנחנו"),
            ("שבוות", "שבועות"),
            ("בפופריל", "בפרופיל"),
            ("פופריל", "פרופיל"),
            ("שכאיול", "שכאילו"),
            ("פעממיים", "פעמיים"),
            ("עצמאית,ף", "עצמאית,"),
            ("שלום,ף", "שלום,"),
            ("טוב.ף", "טוב."),
            ('"עצמאית,ף', '"עצמאית,'),
            ("לגיב", "לגבי"),
            ("לבגי", "לגבי"),
            ("כעשיו", "עכשיו"),
            ("אתוך", "אותך"),
            ("כולמר", "כלומר"),
        ]:
            res_he = self.det.suggest_minor_typo(string_to_keystrokes(typed_he, "il"), "il")
            self.assertIsNotNone(res_he, f"Expected Hebrew typo fix for {typed_he!r} -> {expected_he!r}")
            self.assertEqual(res_he.to_text, expected_he)
        for safe_he_omit in (
            "אומים", "המלחה", "פילות", "להאין", "להכיס", "שהכרזתי", "ושהמטרה", "לעדין",
            "מקוממות", "מקוררות", "ייאללה", "כסף,", "סוף,", "אלף,", "א,ף",
            "שתפ", "לשתפ", "בשתפ", "קקל", "בדצ", "שבכ", "מנכל", "רפק",
            "ואתך", "לשיראל", "יועדת", "הנאשים",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_he_omit, "il"), "il"),
                f"False positive Hebrew typo fix on {safe_he_omit!r}",
            )

        # Attested consonant-heavy English acronyms typed in Hebrew ("'גטצ" -> 'wdym', 'ד/ך' -> 'sql',
        # 'יאצך' -> 'html', 'צטד/ך' -> 'mysql') switch IL->US while normal Hebrew stays untouched.
        for acro in ("wdym", "sql", "html", "mysql"):
            ks_ac = string_to_keystrokes(acro, "us")
            dec_ac = self.det.detect(ks_ac, "il", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec_ac, f"Expected IL->US switch for {acro!r}")
            self.assertEqual(dec_ac.to_text, acro)

        # Common vs rare prefix helper: 'euk' (only 'eukaryotic' z=2.74) is a known prefix
        # (protected mid-word) but NOT a common prefix (eligible on 350ms idle pause).
        self.assertTrue(self.det.is_known_prefix(string_to_keystrokes("euk", "us"), "us"))
        self.assertFalse(self.det.is_common_prefix(string_to_keystrokes("euk", "us"), "us"))
        self.assertTrue(self.det.is_common_prefix(string_to_keystrokes("myt", "us"), "us"))
        self.assertTrue(self.det.is_common_prefix(string_to_keystrokes("gua", "us"), "us"))

        # US->IL quality guard: English typo + trailing apostrophe ('etcx'' -> 'קאבס,') must NOT
        # false-switch to obscure poor-LM Hebrew, while real Hebrew(+comma) & elongated words still switch,
        # and wrong-layout double-tap ('pgnnhho' -> 'פעממיים') fixes to 'פעמיים' (preserving 'ייאללה'/'סבבבה').
        self.assertIsNone(
            self.det.detect(string_to_keystrokes("etcx'", "us"), "us", ["us", "il"], context_words=0)
        )
        for hw in ("שלום,", "טוב,", "תודה,", "בסדר,", "אבל,", "כאילו,", "תמצמץ", "ווטסאפ"):
            dec_hw = self.det.detect(string_to_keystrokes(hw, "il"), "us", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec_hw, f"Expected US->IL switch for {hw!r}")
            self.assertEqual(dec_hw.to_text, hw)
        dec_pg = self.det.detect(string_to_keystrokes("pgnnhho", "us"), "us", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_pg)
        self.assertEqual(dec_pg.to_text, "פעמיים")
        self.assertIsNotNone(dec_pg.replay_keys)
        dec_hh = self.det.detect(string_to_keystrokes("hhtkkv", "us"), "us", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_hh)
        self.assertEqual(dec_hh.to_text, "ייאללה")
        self.assertIsNone(dec_hh.replay_keys)

        # English context disambiguation for tst / bne / iu / neded / prpose + negative safety
        for prev_w, cur_w, exp_txt, exp_rep in [
            ("we'll", "tst.", "test.", False),
            ("should", "bne", "be", False),
            ("bne", "able", "be able", True),
            ("may", "iu", "i", False),
            ("iu", "think", "i think", True),
            ("if", "neded).", "needed).", False),
            ("as", "neded", "needed", False),
            ("can", "prpose", "propose", False),
            ("on", "prpose", "purpose", False),
        ]:
            res_c = self.det.suggest_context_typo(
                string_to_keystrokes(prev_w, "us"), string_to_keystrokes(cur_w, "us"), "us"
            )
            self.assertIsNotNone(res_c, f"Expected ctx fix for ({prev_w!r}, {cur_w!r})")
            self.assertEqual(res_c[0].to_text, exp_txt)
            self.assertEqual(res_c[1], exp_rep)
        for prev_s, cur_s in [
            ("the", "tst"), ("to", "tst"), ("we'll", "TST"), ("in", "tst"),
            ("to", "bne"), ("should", "BNE"), ("BNE", "able"), ("bne", "r0"),
            ("5000", "iu"), ("may", "IU"), ("does", "iu"), ("IU", "think"),
            ("it", "neded"), ("we", "neded"), ("they", "neded"),
            ("the", "pap?"), ("don't", "yt"), ("do", "yt"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s, "us"), string_to_keystrokes(cur_s, "us"), "us"
                ),
                f"False positive ctx fix on ({prev_s!r}, {cur_s!r})",
            )

        # Wrong-layout + minor-typo back-correction for 6-char OOV Hebrew swap ('afthuk' -> 'שכאילו')
        bc_afthuk = self.det.back_correct_keys(string_to_keystrokes("afthuk", "us"), "us", "il")
        self.assertIsNotNone(bc_afthuk)
        self.assertEqual(render_keystrokes(bc_afthuk, "il"), "שכאילו")

        # Known sites / modern dev tools typed in Hebrew layout ('טמקא' -> 'ynet' at ctx=0 only,
        # protecting mid-sentence Hebrew 'טמקא'; OOV modern tools 'בישאעפא' -> 'chatgpt', etc.)
        dec_ynet0 = self.det.detect(string_to_keystrokes("טמקא", "il"), "il", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_ynet0)
        self.assertEqual(dec_ynet0.to_text, "ynet")
        self.assertIsNone(
            self.det.detect(string_to_keystrokes("טמקא", "il"), "il", ["us", "il"], context_words=1)
        )
        for tool in ("chatgpt", "kubectl", "pytest", "pnpm", "tmux"):
            dec_tool = self.det.detect(string_to_keystrokes(tool, "us"), "il", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec_tool, f"Expected Hebrew-typed {tool!r} to switch to 'us'")
            self.assertEqual(dec_tool.to_text, tool)

        # Hebrew lookbehind context disambiguation ('אני ראוה' -> 'אני רואה', 'את אוצה' -> 'את רוצה';
        # keeps 'חלון ראוה' and 'הזמן אוצה' untouched) and deep prefix check for idle final-swap safety.
        res_ctx_he = self.det.suggest_context_typo(
            string_to_keystrokes("אני", "il"), string_to_keystrokes("ראוה", "il"), "il"
        )
        self.assertIsNotNone(res_ctx_he)
        self.assertEqual(res_ctx_he[0].to_text, "רואה")
        self.assertFalse(res_ctx_he[1])
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("חלון", "il"), string_to_keystrokes("ראוה", "il"), "il"
            )
        )
        for prev_he in ("את", "אתה", "אני", "לא", "מה"):
            res_otza = self.det.suggest_context_typo(
                string_to_keystrokes(prev_he, "il"), string_to_keystrokes("אוצה", "il"), "il"
            )
            self.assertIsNotNone(res_otza, f"Expected '{prev_he} אוצה' -> 'רוצה'")
            self.assertEqual(res_otza[0].to_text, "רוצה")
            self.assertFalse(res_otza[1])
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("הזמן", "il"), string_to_keystrokes("אוצה", "il"), "il"
            )
        )
        # Context-disambiguated lowercase 'tis' -> 'this' after prepositions/verbs ('in tis' -> 'this'),
        # while protecting capitalized 'TIS'/'Tis' and poetic "'tis" contexts.
        for prev_tis in ("in", "on", "for", "with", "fix", "use", "is"):
            res_tis = self.det.suggest_context_typo(
                string_to_keystrokes(prev_tis, "us"), string_to_keystrokes("tis", "us"), "us"
            )
            self.assertIsNotNone(res_tis, f"Expected '{prev_tis} tis' -> 'this'")
            self.assertEqual(res_tis[0].to_text, "this")
            self.assertFalse(res_tis[1])
        for prev_safe, cur_safe in (("in", "TIS"), ("in", "Tis"), ("well", "tis")):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_safe, "us"), string_to_keystrokes(cur_safe, "us"), "us"
                ),
                f"False positive context typo on {prev_safe!r} {cur_safe!r}",
            )
        # Strictly singular determiner + rolled-over possessive 'Xs'' -> "X's"
        # (protects complementizer 'that' + plural possessive and singular -s nouns).
        for prev_poss, cur_poss, exp_poss in (
            ("this", "accounts'", "account's"),
            ("a", "friends'", "friend's"),
            ("an", "accounts'", "account's"),
            ("each", "users'", "user's"),
            ("every", "customers'", "customer's"),
            ("one", "teams'", "team's"),
            ("another", "phones'", "phone's"),
        ):
            res_poss = self.det.suggest_context_typo(
                string_to_keystrokes(prev_poss, "us"), string_to_keystrokes(cur_poss, "us"), "us"
            )
            self.assertIsNotNone(res_poss, f"Expected '{prev_poss} {cur_poss}' -> {exp_poss!r}")
            self.assertEqual(res_poss[0].to_text, exp_poss)
            self.assertFalse(res_poss[1])
        for prev_safe, cur_safe in (
            ("that", "accounts'"),
            ("that", "users'"),
            ("the", "accounts'"),
            ("a", "boss'"),
            ("this", "status'"),
            ("this", "news'"),
            ("a", "class'"),
            ("a", "lens'"),
            ("this", "virus'"),
            ("this", "'accounts'"),
        ):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_safe, "us"), string_to_keystrokes(cur_safe, "us"), "us"
                ),
                f"False positive singular possessive fix on {prev_safe!r} {cur_safe!r}",
            )
        self.assertFalse(self.det.is_deep_prefix(string_to_keystrokes("רוהצ", "il"), "il"))
        for deep_pre, lay in [("מיינ", "il"), ("האתמ", "il"), ("לדרב", "il"), ("shti", "us"), ("veyr", "us")]:
            self.assertTrue(
                self.det.is_deep_prefix(string_to_keystrokes(deep_pre, lay), lay),
                f"Expected is_deep_prefix=True for {deep_pre!r} [{lay}]",
            )

        # Context typo 'si this' -> 'is this' and 'you se' / 'se if' -> 'see',
        # while keeping 'SI units', 'si units', 'us this', 'iPhone SE', 'se portland' untouched
        res_si = self.det.suggest_context_typo(
            string_to_keystrokes("si", "us"), string_to_keystrokes("this", "us"), "us"
        )
        self.assertIsNotNone(res_si)
        self.assertEqual(res_si[0].to_text, "is this")
        self.assertTrue(res_si[1])
        for w1_se, w2_se, exp_se, exp_prev_se in [
            ("you", "se", "see", False),
            ("i", "se", "see", False),
            ("can't", "se", "see", False),
            ("se", "if", "see if", True),
            ("se", "fit.", "see fit.", True),
            ("se", "what", "see what", True),
            ("it's", "oto", "too", False),
            ("way", "oto", "too", False),
            ("not", "oto", "too", False),
            ("me", "oto", "too", False),
            ("oto", "hard,)", "too hard,)", True),
            ("oto", "much", "too much", True),
            ("oto", "late.", "too late.", True),
        ]:
            res_se = self.det.suggest_context_typo(
                string_to_keystrokes(w1_se, "us"), string_to_keystrokes(w2_se, "us"), "us"
            )
            self.assertIsNotNone(res_se, f"Expected context fix for {w1_se!r} {w2_se!r}")
            self.assertEqual(res_se[0].to_text, exp_se)
            self.assertEqual(res_se[1], exp_prev_se)
        for w1_safe, w2_safe in [
            ("SI", "this"), ("si", "units"), ("si", "es"), ("us", "this"),
            ("iphone", "SE"), ("iphone", "se"), ("you", "SE"), ("SE", "if"), ("se", "portland"),
            ("an", "oto"), ("the", "oto"), ("it's", "OTO"), ("it's", "Oto"),
            ("OTO", "hard"), ("Oto", "hard"), ("oto", "offer"), ("oto", "funnel"), ("it's", "oto-"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_safe, "us"), string_to_keystrokes(w2_safe, "us"), "us"
                ),
                f"False positive context fix on {w1_safe!r} {w2_safe!r}",
            )

        # Enter-graze trailing apostrophe ('using'<Enter> -> 'using') while keeping quotes & possessives safe
        res_eg = self.det.suggest_minor_typo(
            string_to_keystrokes("using'", "us"), "us", open_single_quote=False, enter_graze_apos=True
        )
        self.assertIsNotNone(res_eg)
        self.assertEqual(res_eg.to_text, "using")
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("using'", "us"), "us", open_single_quote=True, enter_graze_apos=True
            )
        )
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("using'", "us"), "us", open_single_quote=False, enter_graze_apos=False
            )
        )
        for safe_eg in ("users'", "doin'", "'using'"):
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_eg, "us"), "us", open_single_quote=False, enter_graze_apos=True
                )
            )

        # Question-graze trailing colon ('session:?' -> 'session?', 'שלום:?' -> 'שלום?')
        # while keeping slow intentional 'session: ?', bash '${var:?', ':foo:', and ':?' untouched
        res_qc = self.det.suggest_minor_typo(
            string_to_keystrokes("session:", "us"), "us", question_graze_colon=True
        )
        self.assertIsNotNone(res_qc)
        self.assertEqual(res_qc.to_text, "session")
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("session:", "us"), "us", question_graze_colon=False
            )
        )
        res_qc_he = self.det.suggest_minor_typo(
            string_to_keystrokes("שלום:", "il"), "il", question_graze_colon=True
        )
        self.assertIsNotNone(res_qc_he)
        self.assertEqual(res_qc_he.to_text, "שלום")
        for safe_qc in ("${var:", ":foo:", ":"):
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_qc, "us"), "us", question_graze_colon=True
                )
            )

        # Trigram context typos: 'while your at' -> "while you're at" and 'the y created' -> 'they created',
        # while protecting 'during your at bat', 'the y axis', 'the y value', 'the y mean', 'the y used'
        for w0_t, w1_t, w2_t, exp_t, exp_cnt in [
            ("while", "your", "at", "you're at", 1),
            ("if", "your", "at", "you're at", 1),
            ("when", "your", "at", "you're at", 1),
            ("hope", "your", "at", "you're at", 1),
            ("the", "y", "created", "they created", 2),
            ("the", "y", "are", "they are", 2),
            ("the", "y", "have", "they have", 2),
            ("the", "y", "don't", "they don't", 2),
            ("The", "y", "shipped", "They shipped", 2),
        ]:
            res_tri = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0_t, "us"),
                string_to_keystrokes(w1_t, "us"),
                string_to_keystrokes(w2_t, "us"),
                "us",
            )
            self.assertIsNotNone(res_tri, f"Expected trigram fix for {w0_t!r} {w1_t!r} {w2_t!r}")
            self.assertEqual(res_tri[0].to_text, exp_t)
            self.assertEqual(res_tri[1], exp_cnt)
        for w0_s, w1_s, w2_s in [
            ("during", "your", "at"), ("in", "your", "at"), ("and", "your", "at"),
            ("while,", "your", "at"), ("while", "your", "AT"), ("while", "your", "at-home"),
            ("the", "y", "axis"), ("the", "y", "value"), ("the", "y", "coordinate"),
            ("the", "y", "mean"), ("the", "y", "change"), ("the", "y", "is"),
            ("the", "y", "was"), ("the", "y", "used"), ("the", "y", "found"),
            ("the", "Y", "created"), ("the", "y", "Created"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_s, "us"),
                    string_to_keystrokes(w1_s, "us"),
                    string_to_keystrokes(w2_s, "us"),
                    "us",
                ),
                f"False positive trigram fix on {w0_s!r} {w1_s!r} {w2_s!r}",
            )

        # Hebrew trailing-geresh loanword back-correction ('vet.w' -> "הקאץ'", 'avet.w' -> "שהקאץ'",
        # 'ph.w' -> "פיץ'", 'xbsuuh.w' -> "סנדוויץ'", plus 'dwhnhhk' -> "ג'ימייל") when followed by Hebrew,
        # while protecting code/domains/filenames ('rect.w', 'box.w', 'github.com', 'p.w', 'window', 'bmw')
        for bc_us in ("vet.w", "et.w", "avet.w", "ph.w", "xbsuuh.w", "dwhnhhk"):
            self.assertTrue(
                self.det.should_back_correct(string_to_keystrokes(bc_us, "us"), "us", "il"),
                f"Expected back-correction for {bc_us!r} -> Hebrew",
            )
        for bc_safe in ("rect.w", "box.w", "github.com", "google.com", "p.w", "window", "bmw"):
            self.assertFalse(
                self.det.should_back_correct(string_to_keystrokes(bc_safe, "us"), "us", "il"),
                f"False positive back-correction on {bc_safe!r}",
            )

        # IL->US domain detection ('דופקרערקקמץבב' -> 'supergreen.cc', 'עםםעךקץבםצ' -> 'google.com',
        # 'ורןהץצק' -> 'uriv.me', 'טמקאץבםץןך' -> 'ynet.co.il', 'פרםצפא2נםאץבםצ' -> 'prompt2bot.com')
        # and IL->US compound detection ('דופקרערקקמ' -> 'supergreen' both live mid-word and at boundary),
        # while protecting Hebrew missing-space pairs ending in 'ץ' ('ארץאם', 'לחץדם', 'עץבב', 'ארץישראל')
        for dom in (
            "supergreen.cc", "google.com", "github.com", "claude.ai", "uriv.me",
            "autoswitch.uriv.me", "ynet.co.il", "haaretz.co.il", "mycoolapp.dev",
            "prompt2bot.com", "x.com",
        ):
            dec_dom = self.det.detect(string_to_keystrokes(dom, "us"), "il", ["us", "il"], context_words=4)
            self.assertIsNotNone(dec_dom, f"Expected IL->US domain switch for {dom!r}")
            self.assertEqual(dec_dom.to_text, dom)
        for comp_en in ("supergreen", "autoswitch", "agentmail", "tailscale", "worktree", "codebase"):
            ks_c = string_to_keystrokes(comp_en, "us")
            pre_c = self.det.detect_prefix(ks_c, "il", ["us", "il"], context_words=4)
            dec_c = self.det.detect(ks_c, "il", ["us", "il"], context_words=4)
            self.assertIsNotNone(pre_c, f"Expected mid-word IL->US compound switch for {comp_en!r}")
            self.assertEqual(pre_c.to_text, comp_en)
            self.assertIsNotNone(dec_c, f"Expected word-boundary IL->US compound switch for {comp_en!r}")
            self.assertEqual(dec_c.to_text, comp_en)
        for safe_he_dom in ("ארץאם", "לחץדם", "עץבב", "חץבם", "ארץישראל", "שלום"):
            self.assertIsNone(
                self.det.detect(string_to_keystrokes(safe_he_dom, "il"), "il", ["us", "il"], context_words=0),
                f"False positive IL->US switch on Hebrew {safe_he_dom!r}",
            )

        # Reports batch (Dec 8 evening):
        # - Context disambiguation: 'u loko' -> 'u look', 'this fromp' -> 'this from',
        #   'one ata' -> 'one at a', 'club fomr' -> 'club from' (minor-typo abstains on the
        #   ambiguous 'fomr' form/from swap), Hebrew 'או שנאי' -> 'או שאני',
        #   'שלא נתוגמל' -> 'שלא מתוגמל'; other prev words and Title/UPPER stay untouched.
        for w1_c, w2_c, exp_c in [
            ("u", "loko", "look"),
            ("you", "loko", "look"),
            ("this", "fromp", "from"),
            ("one", "ata", "at a"),
            ("club", "fomr", "from"),
        ]:
            res_c = self.det.suggest_context_typo(
                string_to_keystrokes(w1_c, "us"), string_to_keystrokes(w2_c, "us"), "us"
            )
            self.assertIsNotNone(res_c, f"Expected context fix for {w1_c!r} {w2_c!r}")
            self.assertEqual(res_c[0].to_text, exp_c)
            self.assertEqual(res_c[1], False)
        for w1_cn, w2_cn in [
            ("the", "loko"), ("u", "Loko"), ("u", "LOKO"),
            ("that", "fromp"), ("this", "Fromp"),
            ("two", "ata"), ("one", "Ata"), ("one", "ATA"),
            ("bar", "fomr"), ("club", "Fomr"), ("club", "form"), ("club", "from"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_cn, "us"), string_to_keystrokes(w2_cn, "us"), "us"
                ),
                f"False positive context fix on {w1_cn!r} {w2_cn!r}",
            )
        for _amb in ("fomr", "eflt", "ofrm", "elft", "rcae"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(_amb, "us"), "us"),
                f"Ambiguous swap {_amb!r} must abstain in suggest_minor_typo",
            )
        for w1_h, w2_h, exp_h in [("או", "שנאי", "שאני"), ("שלא", "נתוגמל", "מתוגמל")]:
            res_h = self.det.suggest_context_typo(
                string_to_keystrokes(w1_h, "il"), string_to_keystrokes(w2_h, "il"), "il"
            )
            self.assertIsNotNone(res_h, f"Expected Hebrew context fix for {w1_h!r} {w2_h!r}")
            self.assertEqual(res_h[0].to_text, exp_h)
            self.assertEqual(res_h[1], False)
        for w1_hn, w2_hn in [("אתה", "שנאי"), ("אתה", "נתוגמל"), ("או", "שאני")]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_hn, "il"), string_to_keystrokes(w2_hn, "il"), "il"
                ),
                f"False positive Hebrew context fix on {w1_hn!r} {w2_hn!r}",
            )

        # US->IL ctx==0 short-token guard: 'xpro' (identifier fragment, IL 'ספרם' z=3.13)
        # must not switch at a sentence start, while legit switches still fire.
        self.assertIsNone(
            self.det.detect(string_to_keystrokes("xpro", "us"), "us", ["us", "il"], context_words=0)
        )
        for us_tok, exp_il in [("akbu", "שלנו"), ("zv", "זה"), ("chuo", "ביום")]:
            dec_tok = self.det.detect(
                string_to_keystrokes(us_tok, "us"), "us", ["us", "il"], context_words=0
            )
            self.assertIsNotNone(dec_tok, f"Expected legit US->IL switch for {us_tok!r} -> {exp_il!r}")
            self.assertEqual(dec_tok.to_text, exp_il)

        # Reports #10-#12 (Dec 8 late):
        # - 'good egenerate' -> 'regenerate' (leading-'r' omission; standalone 'egenerate'
        #   stays ambiguous with 'degenerate' in suggest_minor_typo)
        # - 'i any' -> 'if any' lookahead ('f' omission; pronoun 'i' before verbs and
        #   capital 'I' stay untouched)
        # - 'better t than' -> 'better than' trigram (stray anticipatory 't' deleted only
        #   once 'than' confirms; 'better t-shirt', 'better T than', 'better, t than' safe)
        res_eg = self.det.suggest_context_typo(
            string_to_keystrokes("good", "us"), string_to_keystrokes("egenerate", "us"), "us"
        )
        self.assertIsNotNone(res_eg)
        self.assertEqual(res_eg[0].to_text, "regenerate")
        self.assertEqual(res_eg[1], False)
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("egenerate", "us"), "us"))
        for w1_eg, w2_eg in [("bad", "egenerate"), ("good", "Egenerate"), ("good", "degenerate")]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_eg, "us"), string_to_keystrokes(w2_eg, "us"), "us"
                ),
                f"False positive egenerate context fix on {w1_eg!r} {w2_eg!r}",
            )
        res_ia = self.det.suggest_context_typo(
            string_to_keystrokes("i", "us"), string_to_keystrokes("any", "us"), "us"
        )
        self.assertIsNotNone(res_ia)
        self.assertEqual(res_ia[0].to_text, "if any")
        self.assertEqual(res_ia[1], True)
        for w1_ia, w2_ia in [("i", "give"), ("i", "treat"), ("I", "any"), ("else", "i")]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_ia, "us"), string_to_keystrokes(w2_ia, "us"), "us"
                ),
                f"False positive i-any lookahead fix on {w1_ia!r} {w2_ia!r}",
            )
        for w0_bt, w1_bt, w2_bt, exp_bt in [
            ("better", "t", "than", "than"),
            ("Better", "t", "than", "than"),
        ]:
            res_bt = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0_bt, "us"),
                string_to_keystrokes(w1_bt, "us"),
                string_to_keystrokes(w2_bt, "us"),
                "us",
            )
            self.assertIsNotNone(res_bt, f"Expected trigram fix for {w0_bt!r} {w1_bt!r} {w2_bt!r}")
            self.assertEqual(res_bt[0].to_text, exp_bt)
            self.assertEqual(res_bt[1], 1)
        for w0_bn, w1_bn, w2_bn in [
            ("better", "t", "then"), ("worse", "t", "than"), ("better", "T", "than"),
            ("better,", "t", "than"), ("better", "t-shirt", "design"), ("better", "t", "Than"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_bn, "us"),
                    string_to_keystrokes(w1_bn, "us"),
                    string_to_keystrokes(w2_bn, "us"),
                    "us",
                ),
                f"False positive better-t trigram fix on {w0_bn!r} {w1_bn!r} {w2_bn!r}",
            )

        # 'hour vwindow' -> 'window' (leading-'v' fat-finger); other prev words and
        # Title/UPPER 'Vwindow' stay untouched, standalone minor typo stays None.
        res_vw = self.det.suggest_context_typo(
            string_to_keystrokes("hour", "us"), string_to_keystrokes("vwindow", "us"), "us"
        )
        self.assertIsNotNone(res_vw)
        self.assertEqual(res_vw[0].to_text, "window")
        self.assertEqual(res_vw[1], False)
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("vwindow", "us"), "us"))
        for w1_vw, w2_vw in [("the", "vwindow"), ("hour", "Vwindow"), ("hour", "window")]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_vw, "us"), string_to_keystrokes(w2_vw, "us"), "us"
                ),
                f"False positive vwindow context fix on {w1_vw!r} {w2_vw!r}",
            )

        # Hebrew 'במאת' -> 'באמת' on clause-end (Enter or punctuation) & non-complement lookahead,
        # while keeping construct phrases ('במאת האחוזים', 'במאת השנים', 'במאת אלף', 'במאת ה-20') untouched,
        # plus deep-internal Hebrew adjacent-key fat-finger ('תכעסבי' -> 'תכעסי', protecting 'כבמקרה'/'ככלבלב')
        res_tk = self.det.suggest_minor_typo(string_to_keystrokes("תכעסבי", "il"), "il")
        self.assertIsNotNone(res_tk)
        self.assertEqual(res_tk.to_text, "תכעסי")
        for safe_he_ins in ("כבמקרה", "ככלבלב", "הוטרגת", "שיאכפת", "מדגיעים"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_he_ins, "il"), "il"),
                f"False positive on {safe_he_ins!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("במאת", "il"), "il", clause_end=False)
        )
        res_bm_ent = self.det.suggest_minor_typo(string_to_keystrokes("במאת", "il"), "il", clause_end=True)
        self.assertIsNotNone(res_bm_ent)
        self.assertEqual(res_bm_ent.to_text, "באמת")
        for s_bm, exp_bm in [("במאת.", "באמת."), ("במאת,", "באמת,"), ("במאת?", "באמת?"), ("במאת!", "באמת!")]:
            res_bmp = self.det.suggest_minor_typo(string_to_keystrokes(s_bm, "il"), "il")
            self.assertIsNotNone(res_bmp, f"Expected clause-end fix for {s_bm!r}")
            self.assertEqual(res_bmp.to_text, exp_bm)
        for next_fix in ("לא", "אני", "שזה", "כן", "אין", "צריך", "חושב"):
            res_bmc = self.det.suggest_context_typo(
                string_to_keystrokes("במאת", "il"), string_to_keystrokes(next_fix, "il"), "il"
            )
            self.assertIsNotNone(res_bmc, f"Expected lookahead fix for 'במאת {next_fix}'")
            self.assertEqual(res_bmc[0].to_text, f"באמת {next_fix}")
            self.assertTrue(res_bmc[1])
        for next_safe in ("האחוזים", "אחוזים", "אחוז", "השנים", "אלף", "מיליון", "שקל", "שקלים", "המאה", "ה-20"):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes("במאת", "il"), string_to_keystrokes(next_safe, "il"), "il"
                ),
                f"False positive on 'במאת {next_safe}'",
            )

        # Elongated / expressively stretched wrong-layout words ('xcccv' -> 'סבבבה', 'טקדדדד' -> 'yessss')
        for cur_lay, tgt_lay, typed_word, expected_word in [
            ("us", "il", "xcccv", "סבבבה"),
            ("us", "il", "xccccv", "סבבבבה"),
            ("us", "il", "yuccc", "טובבב"),
            ("us", "il", "akuooo", "שלוםםם"),
            ("us", "il", "hhtkkv", "ייאללה"),
            ("us", "il", "qabhv", "/שניה"),
            ("il", "us", "טקדדדד", "yessss"),
            ("il", "us", "יקךךםםם", "hellooo"),
            ("il", "us", "פךקשששדק", "pleaaase"),
        ]:
            dec_el = self.det.detect(string_to_keystrokes(typed_word, cur_lay), cur_lay, ["us", "il"], context_words=1)
            self.assertIsNotNone(dec_el, f"Expected elongated switch for {typed_word!r} -> {expected_word!r}")
            self.assertEqual(dec_el.to_layout, tgt_lay)
            self.assertEqual(dec_el.to_text, expected_word)
        for safe_el in ["yessss", "noooo", "hellooo", "xxx", "zzz", "errcode", "llvmlib", "ccache", "soooo", "qptr", "qwen", "qwik", "qemu"]:
            self.assertIsNone(
                self.det.detect(string_to_keystrokes(safe_el, "us"), "us", ["us", "il"]),
                f"False positive elongated switch on {safe_el!r}",
            )

        # Reports batch (Dec 8 night, captured #3-#10):
        # - Lookbehind: 'appear fater' -> 'after' (leading swap; the 'later' reading would
        #   need a non-adjacent l->f substitution), 'is fromally' -> 'formally' (the
        #   from+ally compound guard blocks the minor-typo swap), 'the comcics' ->
        #   'comics' (echoed-'c' insertion), 'a priavaacyt' -> 'privacy' (triple deletion
        #   with a unique attested outcome), 'i odnnt' -> "don't" (swap + echoed 'n').
        # - Lookahead: 'hwo much' -> 'how much' (the minor-typo swap abstains because
        #   'who' z=6.34 vs 'how' z=6.24 are within 0.1 Zipf; 'much' resolves it).
        # - Standalone: 'verificable' -> 'verifiable' classic misspelling.
        # - Trigrams: 'like int he' -> 'in the' (space typed one char early, rejected by
        #   the space-shift tiers because both halves are attested) and 'this i s' ->
        #   'is' (accidental space splitting the copula).
        # Other prev words, Title/UPPER forms, and the correct spellings stay untouched.
        for w1_r, w2_r, exp_r, repl_r in [
            ("appear", "fater", "after", False),
            ("is", "fromally", "formally", False),
            ("the", "comcics", "comics", False),
            ("a", "priavaacyt", "privacy", False),
            ("i", "odnnt", "don't", False),
            ("hwo", "much", "how much", True),
        ]:
            res_r = self.det.suggest_context_typo(
                string_to_keystrokes(w1_r, "us"), string_to_keystrokes(w2_r, "us"), "us"
            )
            self.assertIsNotNone(res_r, f"Expected context fix for {w1_r!r} {w2_r!r}")
            self.assertEqual(res_r[0].to_text, exp_r)
            self.assertEqual(res_r[1], repl_r)
        for w1_rn, w2_rn in [
            ("will", "fater"), ("appear", "Fater"), ("appear", "FATER"), ("appear", "later"),
            ("was", "fromally"), ("is", "Fromally"),
            ("the", "Comcics"),
            ("a", "Priavaacyt"),
            ("you", "odnnt"), ("i", "Odnnt"),
            ("hwo", "many"), ("Hwo", "much"), ("who", "much"), ("how", "much"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_rn, "us"), string_to_keystrokes(w2_rn, "us"), "us"
                ),
                f"False positive context fix on {w1_rn!r} {w2_rn!r}",
            )
        for amb_r in ("fater", "fromally", "comcics", "priavaacyt", "odnnt", "hwo"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(amb_r, "us"), "us"),
                f"Standalone {amb_r!r} must abstain in suggest_minor_typo (context decides)",
            )
        res_vf = self.det.suggest_minor_typo(string_to_keystrokes("verificable", "us"), "us")
        self.assertIsNotNone(res_vf)
        self.assertEqual(res_vf.to_text, "verifiable")
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("verifiable", "us"), "us"))
        for w0_r, w1_r, w2_r, exp_r in [
            ("like", "int", "he", "in the"),
            ("looks", "int", "he", "in the"),
            ("as", "int", "he", "in the"),
            ("this", "i", "s", "is"),
            ("what", "i", "s", "is"),
            ("it", "i", "s", "is"),
            ("there", "i", "s", "is"),
        ]:
            res_tr = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0_r, "us"),
                string_to_keystrokes(w1_r, "us"),
                string_to_keystrokes(w2_r, "us"),
                "us",
            )
            self.assertIsNotNone(res_tr, f"Expected trigram fix for {w0_r!r} {w1_r!r} {w2_r!r}")
            self.assertEqual(res_tr[0].to_text, exp_r)
            self.assertEqual(res_tr[1], 1)
        for w0_rn, w1_rn, w2_rn in [
            ("like", "int", "here"), ("like", "Int", "he"), ("like", "int", "He"),
            ("with", "int", "he"), ("like,", "int", "he"),
            ("this", "I", "s"), ("this", "i", "see"), ("that", "i", "s."), ("when", "i", "s"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_rn, "us"),
                    string_to_keystrokes(w1_rn, "us"),
                    string_to_keystrokes(w2_rn, "us"),
                    "us",
                ),
                f"False positive trigram fix on {w0_rn!r} {w1_rn!r} {w2_rn!r}",
            )

        # Reports batch (Dec 9 early morning, captured #7/#8/#11):
        # - Lookbehind: 'new repots' -> 'reports' ('repots' is OOV everywhere; the
        #   competing insert-1 reading 'reposts' z=2.26 loses to 'reports' z=4.90
        #   after 'new'). 'incoing' already fixes standalone to 'incoming' (omit).
        # - Lookahead: 'muc better' -> 'much better' ('muc' is an attested token
        #   z=2.23 so minor typo abstains, but it cannot precede 'better').
        # - Trigram: 'v id lenght' -> 'video length' (space rollover after 'v',
        #   missing 'eo', and the g/h swap in 'lenght'; exact lowercase triple only).
        # Other prev/next words, Title/UPPER forms, and correct spellings stay untouched.
        res_rep = self.det.suggest_context_typo(
            string_to_keystrokes("new", "us"), string_to_keystrokes("repots", "us"), "us"
        )
        self.assertIsNotNone(res_rep)
        self.assertEqual(res_rep[0].to_text, "reports")
        self.assertEqual(res_rep[1], False)
        res_inc = self.det.suggest_minor_typo(string_to_keystrokes("incoing", "us"), "us")
        self.assertIsNotNone(res_inc)
        self.assertEqual(res_inc.to_text, "incoming")
        for w2_muc, exp_muc in [("better", "much better"), ("better.", "much better.")]:
            res_muc = self.det.suggest_context_typo(
                string_to_keystrokes("muc", "us"), string_to_keystrokes(w2_muc, "us"), "us"
            )
            self.assertIsNotNone(res_muc, f"Expected lookahead fix for 'muc {w2_muc}'")
            self.assertEqual(res_muc[0].to_text, exp_muc)
            self.assertEqual(res_muc[1], True)
        res_vid = self.det.suggest_trigram_context_typo(
            string_to_keystrokes("v", "us"),
            string_to_keystrokes("id", "us"),
            string_to_keystrokes("lenght", "us"),
            "us",
        )
        self.assertIsNotNone(res_vid)
        self.assertEqual(res_vid[0].to_text, "video length")
        self.assertEqual(res_vid[1], 2)
        for w1_n9, w2_n9 in [
            ("the", "repots"), ("new", "reposts"), ("new", "reports"),
            ("new", "Repots"), ("new", "REPOTS"),
            ("muc", "best"), ("Muc", "better"), ("MUC", "better"), ("much", "better"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_n9, "us"), string_to_keystrokes(w2_n9, "us"), "us"
                ),
                f"False positive context fix on {w1_n9!r} {w2_n9!r}",
            )
        for w0_n9, w1_n9t, w2_n9t in [
            ("v", "id", "length"), ("V", "id", "lenght"), ("v", "ID", "lenght"),
            ("v", "id", "Lenght"), ("a", "id", "lenght"), ("v", "is", "lenght"),
            ("v", "id", "lenght."), ("v", "id", "lengths"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_n9, "us"),
                    string_to_keystrokes(w1_n9t, "us"),
                    string_to_keystrokes(w2_n9t, "us"),
                    "us",
                ),
                f"False positive trigram fix on {w0_n9!r} {w1_n9t!r} {w2_n9t!r}",
            )
        for amb_n9 in ("repots", "muc", "lenght", "thim"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(amb_n9, "us"), "us"),
                f"Standalone {amb_n9!r} must abstain in suggest_minor_typo (context decides)",
            )

        # Report #4 (Dec 9): 'i thiguoght:' -> 'thought:' lookbehind (3-edit typo for
        # 'thought', OOV everywhere; other prev words, Title/UPPER, and standalone stay
        # untouched). Reports #5-#6: alphanumeric identifier 'prompt2bnot' stays untouched
        # (protected by NON_PROSE_CHARS; 'bnot' is also ambiguous between 'not' and 'bot').
        for w1_th, w2_th, exp_th in [
            ("i", "thiguoght", "thought"),
            ("i", "thiguoght:", "thought:"),
            ("I", "thiguoght:", "thought:"),
            ("we", "thiguoght", "thought"),
            ("they", "thiguoght:", "thought:"),
        ]:
            res_th = self.det.suggest_context_typo(
                string_to_keystrokes(w1_th, "us"), string_to_keystrokes(w2_th, "us"), "us"
            )
            self.assertIsNotNone(res_th, f"Expected context fix for {w1_th!r} {w2_th!r}")
            self.assertEqual(res_th[0].to_text, exp_th)
            self.assertEqual(res_th[1], False)
        for w1_thn, w2_thn in [
            ("i", "Thiguoght"), ("i", "THIGUOGHT"), ("i", "thought"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_thn, "us"), string_to_keystrokes(w2_thn, "us"), "us"
                ),
                f"False positive context fix on {w1_thn!r} {w2_thn!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("thiguoght", "us"), "us"),
            "Standalone 'thiguoght' must abstain in suggest_minor_typo (context decides)",
        )
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("prompt2bnot", "us"), "us", mash_pairs=((7, 8),)
            ),
            "Alphanumeric identifier 'prompt2bnot' must stay untouched",
        )

        # Report #1 (Dec 9 03:00): 'ok thianks' -> 'thanks' lookbehind (stray-'i' OOV
        # typo ambiguous standalone between 'thanks' z=5.43 and 'thinks' z=4.78;
        # 'ok'/'okay'/'many' select 'thanks', while other prev words, Title/UPPER, and
        # standalone 'thianks' stay untouched).
        for w1_tk, w2_tk, exp_tk in [
            ("ok", "thianks", "thanks"),
            ("Ok", "thianks", "thanks"),
            ("ok,", "thianks", "thanks"),
            ("ok", "thianks!", "thanks!"),
            ("okay", "thianks", "thanks"),
            ("many", "thianks", "thanks"),
        ]:
            res_tk = self.det.suggest_context_typo(
                string_to_keystrokes(w1_tk, "us"), string_to_keystrokes(w2_tk, "us"), "us"
            )
            self.assertIsNotNone(res_tk, f"Expected context fix for {w1_tk!r} {w2_tk!r}")
            self.assertEqual(res_tk[0].to_text, exp_tk)
            self.assertEqual(res_tk[1], False)
        for w1_tkn, w2_tkn in [
            ("he", "thianks"), ("she", "thianks"), ("who", "thianks"), ("we", "thianks"),
            ("ok", "Thianks"), ("ok", "THIANKS"), ("ok", "thanks"), ("ok", "thinks"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_tkn, "us"), string_to_keystrokes(w2_tkn, "us"), "us"
                ),
                f"False positive context fix on {w1_tkn!r} {w2_tkn!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("thianks", "us"), "us"),
            "Standalone 'thianks' must abstain in suggest_minor_typo (thanks/thinks ambiguity)",
        )

        # Reports #2-#4 (Dec 9 03:18-03:28):
        # - #2: 6+ char lowercase English 2-word compound typed while stuck in Hebrew
        #   whose Hebrew rendering has an impossible non-final sofit ('מםשואי' -> 'noauth',
        #   'םמיםךג' -> 'onhold', 'מםכשןך' -> 'nofail') switches live mid-word in
        #   detect_prefix() (both ctx=0 and mid-sentence) and in detect(), while protecting
        #   concatenated Hebrew missing-space pairs ('בןאדם', 'גםמאוד', 'איןדוד', 'עםשאין',
        #   'ביןאדם', 'שלוםלכם') and single-sofit-typo Hebrew words ('פרםיקט', 'רןבלין').
        for us_sc in ("noauth", "onhold", "nofail"):
            ks_sc = string_to_keystrokes(us_sc, "us")
            for ctx_sc in (0, 3):
                dec_pre = self.det.detect_prefix(ks_sc, "il", ["us", "il"], context_words=ctx_sc)
                self.assertIsNotNone(dec_pre, f"Expected mid-word IL->US switch for {us_sc!r} (ctx={ctx_sc})")
                self.assertEqual(dec_pre.to_layout, "us")
                self.assertEqual(dec_pre.to_text, us_sc)
            dec_full = self.det.detect(ks_sc, "il", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec_full, f"Expected full IL->US switch for {us_sc!r}")
            self.assertEqual(dec_full.to_layout, "us")
            self.assertEqual(dec_full.to_text, us_sc)
        for safe_he_sc in ("בןאדם", "גםמאוד", "איןדוד", "ביןאדם", "עםשאין", "שלוםלכם", "פרםיקט", "רןבלין", "רםבלין", "םמעשמ"):
            self.assertIsNone(
                self.det.detect_prefix(string_to_keystrokes(safe_he_sc, "il"), "il", ["us", "il"], context_words=0),
                f"False positive mid-word IL->US switch on Hebrew {safe_he_sc!r}",
            )

        # - #3: classic unambiguous English misspelling 'poweful' -> 'powerful'
        #   (web-noise z=1.25, 0 in /usr/share/dict, unique edit-1 neighbor 'powerful' z=4.85).
        for typed_pf, exp_pf in [("poweful", "powerful"), ("Poweful", "Powerful"), ("poweful.", "powerful.")]:
            res_pf = self.det.suggest_minor_typo(string_to_keystrokes(typed_pf, "us"), "us")
            self.assertIsNotNone(res_pf, f"Expected misspelling fix for {typed_pf!r}")
            self.assertEqual(res_pf.to_text, exp_pf)
        for safe_pf in ("POWEFUL", "powerful"):
            self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes(safe_pf, "us"), "us"))

        # - #4: lookbehind 'grocery shoipping' -> 'shopping' (standalone 'shoipping' stays
        #   ambiguous between 'shopping' z=4.68 and 'shipping' z=4.52; other prev words and
        #   Title/UPPER stay untouched).
        res_sh = self.det.suggest_context_typo(
            string_to_keystrokes("grocery", "us"), string_to_keystrokes("shoipping", "us"), "us"
        )
        self.assertIsNotNone(res_sh)
        self.assertEqual(res_sh[0].to_text, "shopping")
        self.assertEqual(res_sh[1], False)
        for w1_shn, w2_shn in [
            ("free", "shoipping"), ("online", "shoipping"),
            ("grocery", "Shoipping"), ("grocery", "SHOIPPING"),
            ("grocery", "shopping"), ("grocery", "shipping"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_shn, "us"), string_to_keystrokes(w2_shn, "us"), "us"
                ),
                f"False positive context fix on {w1_shn!r} {w2_shn!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("shoipping", "us"), "us"),
            "Standalone 'shoipping' must abstain in suggest_minor_typo (shopping/shipping ambiguity)",
        )

        # Report #2 (Dec 9 03:00): 'iss mo much' -> 'is so much' trigram (attested 'iss'
        # z=3.45 + attested 'mo' z=4.38 stay protected in isolation and 2-word contexts like
        # 'this iss claim' / 'per mo much', while exact lowercase 'iss mo much' fixes).
        for w0_im, w1_im, w2_im, exp_im in [
            ("iss", "mo", "much", "is so much"),
            ("iss", "mo", "much.", "is so much."),
            ("iss", "mo", "much!", "is so much!"),
        ]:
            res_im = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0_im, "us"),
                string_to_keystrokes(w1_im, "us"),
                string_to_keystrokes(w2_im, "us"),
                "us",
            )
            self.assertIsNotNone(res_im, f"Expected trigram fix for {w0_im!r} {w1_im!r} {w2_im!r}")
            self.assertEqual(res_im[0].to_text, exp_im)
            self.assertEqual(res_im[1], 2)
        for w0_imn, w1_imn, w2_imn in [
            ("ISS", "mo", "much"), ("Iss", "mo", "much"),
            ("iss", "Mo", "much"), ("iss", "MO", "much"),
            ("iss", "mo", "Much"), ("iss", "mo", "MUCH"),
            ("iss,", "mo", "much"), ("iss", "mo,", "much"), ("iss", "mo", "(much)"),
            ("this", "iss", "claim"), ("this", "iss", "so"),
            ("per", "mo", "much"), ("this", "is", "mo"),
            ("iss", "mo", "fun"), ("is", "so", "much"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_imn, "us"),
                    string_to_keystrokes(w1_imn, "us"),
                    string_to_keystrokes(w2_imn, "us"),
                    "us",
                ),
                f"False positive trigram fix on {w0_imn!r} {w1_imn!r} {w2_imn!r}",
            )
        for safe_im in ("iss", "mo"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_im, "us"), "us"),
                f"Attested token {safe_im!r} must stay untouched in suggest_minor_typo",
            )

        # Report #1 (Dec 9 05:11): 'whats going on' -> "what's going on" trigram (attested
        # plural noun 'whats' z=3.88 stays protected in isolation and 2-word contexts like
        # 'the whys and whats' / 'whats going forward', while exact 'whats going on' fixes).
        for w0_wg, w1_wg, w2_wg, exp_wg in [
            ("whats", "going", "on", "what's going on"),
            ("Whats", "going", "on", "What's going on"),
            ("whats", "going", "on.", "what's going on."),
            ("whats", "going", "on,", "what's going on,"),
            ("whats", "going", "on!", "what's going on!"),
        ]:
            res_wg = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0_wg, "us"),
                string_to_keystrokes(w1_wg, "us"),
                string_to_keystrokes(w2_wg, "us"),
                "us",
            )
            self.assertIsNotNone(res_wg, f"Expected trigram fix for {w0_wg!r} {w1_wg!r} {w2_wg!r}")
            self.assertEqual(res_wg[0].to_text, exp_wg)
            self.assertEqual(res_wg[1], 2)
        for w0_wgn, w1_wgn, w2_wgn in [
            ("WHATS", "going", "on"),
            ("whats", "Going", "on"), ("whats", "GOING", "on"),
            ("whats", "going", "On"), ("whats", "going", "ON"),
            ("whats,", "going", "on"), ("whats", "going,", "on"),
            ("'whats", "going", "on"), ('"whats', "going", "on"),
            ("whats", "going", "on'"), ("whats", "going", 'on"'),
            ("whats", "going", "(on)"),
            ("whats", "going", "forward"), ("whats", "going", "into"),
            ("whats", "going", "to"), ("whats", "going", "onto"),
            ("whats", "going", "once"),
            ("whys", "and", "whats"), ("the", "whats", "and"),
            ("what's", "going", "on"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_wgn, "us"),
                    string_to_keystrokes(w1_wgn, "us"),
                    string_to_keystrokes(w2_wgn, "us"),
                    "us",
                ),
                f"False positive trigram fix on {w0_wgn!r} {w1_wgn!r} {w2_wgn!r}",
            )
        for safe_wg in ("whats", "Whats", "WHATS", "whats_going_on"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_wg, "us"), "us"),
                f"Protected token {safe_wg!r} must stay untouched in suggest_minor_typo",
            )

        # Report #1 (Dec 9): physical simultaneous same-finger adjacent-key mash
        # ('secrtion' with r+t mashed -> 'section', '(secrtion)' -> '(section)',
        # 'Secrtion' -> 'Section', 'internmet' -> 'internet', 'sedction' -> 'section')
        # overrides speculative letter omission ('secretion', z=3.11) while keeping
        # sequential omissions (no mash), different-finger/hand pairs ('firsty', 'sincre'),
        # non-adjacent pairs, UPPER/camelCase/code tokens, real words, and OOV dict words safe.
        for typed_m, pairs_m, exp_m in [
            ("secrtion", ((3, 4),), "section"),
            ("(secrtion)", ((4, 5),), "(section)"),
            ("Secrtion", ((3, 4),), "Section"),
            ("internmet", ((5, 6),), "internet"),
            ("sedction", ((1, 2),), "section"),
        ]:
            res_m = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_m, "us"), "us", mash_pairs=pairs_m
            )
            self.assertIsNotNone(res_m, f"Expected mash insert fix for {typed_m!r} -> {exp_m!r}")
            self.assertEqual(res_m.kind, "insert")
            self.assertEqual(res_m.to_text, exp_m)
        # Without mash_pairs, or with non-adjacent/different-finger pairs, omit stays intact
        res_nomash = self.det.suggest_minor_typo(string_to_keystrokes("secrtion", "us"), "us")
        self.assertIsNotNone(res_nomash)
        self.assertEqual(res_nomash.kind, "omit")
        self.assertEqual(res_nomash.to_text, "secretion")
        res_nonadj = self.det.suggest_minor_typo(
            string_to_keystrokes("secrtion", "us"), "us", mash_pairs=((1, 2),)
        )
        self.assertIsNotNone(res_nonadj)
        self.assertEqual(res_nonadj.kind, "omit")
        self.assertEqual(res_nonadj.to_text, "secretion")
        for typed_df, pairs_df, exp_omit in [
            ("firsty", ((4, 5),), "firstly"),
            ("sincre", ((4, 5),), "sincere"),
        ]:
            res_df = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_df, "us"), "us", mash_pairs=pairs_df
            )
            self.assertIsNotNone(res_df)
            self.assertEqual(res_df.kind, "omit")
            self.assertEqual(res_df.to_text, exp_omit)
        for safe_mash in (
            "SECRTION",
            "mySecrtion",
            "secrtion_1",
            "section",
            "secretion",
            "sedater",
            "lazying",
            "Martin",
            "assert",
            "strtok",
        ):
            ks_sm = string_to_keystrokes(safe_mash, "us")
            all_p = tuple((i, i + 1) for i in range(len(ks_sm) - 1))
            self.assertIsNone(
                self.det.suggest_minor_typo(ks_sm, "us", mash_pairs=all_p),
                f"False positive mash fix on {safe_mash!r}",
            )

        # Report #2 (Dec 9): bounced leading echo of previous Space-terminated word's final key
        # ('the eheader' -> 'the header' when 'e' bounced <=35ms while Space was still held).
        # General suggest_minor_typo() must keep abstaining on standalone 'eheader'.
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("eheader", "us"), "us"))
        for typed_le, echo_ch, exp_le in [
            ("eheader", "e", "header"),
            ("eheader,", "e", "header,"),
            ("eheader.", "e", "header."),
            ("epackage", "e", "package"),
            ("tshould", "t", "should"),
        ]:
            res_le = self.det.suggest_lead_echo_prefix_typo(
                string_to_keystrokes(typed_le, "us"), "us", echo_ch
            )
            self.assertIsNotNone(res_le, f"Expected lead-echo fix for {typed_le!r} ({echo_ch!r})")
            self.assertEqual(res_le.kind, "insert")
            self.assertEqual(res_le.to_text, exp_le)
        for safe_le, echo_ch in [
            ("eheader", "t"),
            ("Eheader", "e"),
            ("EHEADER", "e"),
            ("eHeader", "e"),
            ("e_header", "e"),
            ("e-header", "e"),
            ("e/header", "e"),
            ("eheader()", "e"),
            (":eheader", "e"),
            ("ebook", "e"),
            ("email", "e"),
            ("error", "e"),
            ("element", "e"),
            ("eroses", "e"),
            ("ispell", "i"),
            ("epoll", "e"),
            ("ethe", "e"),
            ("eend", "e"),
            ("header", "h"),
        ]:
            self.assertIsNone(
                self.det.suggest_lead_echo_prefix_typo(
                    string_to_keystrokes(safe_le, "us"), "us", echo_ch
                ),
                f"False positive lead-echo fix on {safe_le!r} ({echo_ch!r})",
            )
        self.assertIsNone(
            self.det.suggest_lead_echo_prefix_typo(
                string_to_keystrokes("שלום", "il"), "il", "ש"
            )
        )

        # Reports #1-#3 (Dec 9):
        # - Report #1: 8+ char lowercase OOV internal adjacent-key vowel insertion echoed at
        #   distance 2 on both sides ('referesh' -> 'refresh', 'referesh,' -> 'refresh,').
        # - Report #2: severely un-English anchored 2-char omission ('abrpty' -> 'abruptly')
        #   and same-length anchored 1-omit + 1-internal-echo-delete ('abrptyly' -> 'abruptly').
        # - Report #3: 8+ char lowercase OOV strictly-internal adjacent vowel-to-vowel sub
        #   ('abriptly' -> 'abruptly').
        # Protects Title-Case/UPPER/camelCase/code tokens, real dict words, and attested/foreign words.
        for typed_r, exp_r, exp_kind in [
            ("referesh", "refresh", "insert"),
            ("referesh,", "refresh,", "insert"),
            ("beteween", "between", "insert"),
            ("perefect", "perfect", "insert"),
            ("themeselves", "themselves", "insert"),
            ("seceretary", "secretary", "insert"),
            ("abrpty", "abruptly", "omit2"),
            ("abrptyly", "abruptly", "edit2"),
            ("abriptly", "abruptly", "sub"),
        ]:
            res_r9 = self.det.suggest_minor_typo(string_to_keystrokes(typed_r, "us"), "us")
            self.assertIsNotNone(res_r9, f"Expected typo fix for {typed_r!r} -> {exp_r!r}")
            self.assertEqual(res_r9.to_text, exp_r)
            self.assertEqual(res_r9.kind, exp_kind)
        for safe_r9 in (
            "Referesh",
            "REFERESH",
            "reFeresh",
            "referesh_1",
            "refresh",
            "funereal",
            "andrewes",
            "planetes",
            "Abrpty",
            "ABRPTY",
            "Abrptyly",
            "ABRPTYLY",
            "abrpty_1",
            "passwd",
            "citoyens",
            "craufurd",
            "exeggcute",
            "wanxiang",
            "abrupt",
            "abruptly",
            "Abriptly",
            "ABRIPTLY",
            "abRiptly",
            "abriptly_1",
            "humidify",
            "vapidity",
            "nobelist",
            "advocare",
            "numerius",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_r9, "us"), "us"),
                f"False positive minor typo fix on {safe_r9!r}",
            )

        # Report #6 (Dec 9):
        # 1) 6-char lowercase OOV severely un-English same-finger adjacent-key hardware mash
        #    ('quotqa,' with q+a mashed -> 'quota,', 'quotqa' -> 'quota', 'staqll' -> 'stall',
        #    'notgch' -> 'notch', 'qaueue' -> 'queue'). Abstains without hardware mash_pairs,
        #    on Title-Case/UPPER/camelCase/code tokens, and on real/attested words ('kleijn', 'livecd').
        for typed_m6, pairs_m6, exp_m6 in [
            ("quotqa,", ((4, 5),), "quota,"),
            ("quotqa", ((4, 5),), "quota"),
            ("staqll", ((2, 3),), "stall"),
            ("notgch", ((2, 3),), "notch"),
            ("qaueue", ((0, 1),), "queue"),
        ]:
            res_m6 = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_m6, "us"), "us", mash_pairs=pairs_m6
            )
            self.assertIsNotNone(res_m6, f"Expected mash6 insert fix for {typed_m6!r} -> {exp_m6!r}")
            self.assertEqual(res_m6.kind, "insert")
            self.assertEqual(res_m6.to_text, exp_m6)
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("quotqa,", "us"), "us"),
            "Without hardware mash_pairs, 'quotqa,' must abstain",
        )
        for safe_m6 in (
            "Quotqa",
            "Quotqa,",
            "QUOTQA",
            "quOtqa",
            "quotqa_1",
            "quota",
            "quotas",
            "kleijn",
            "colijn",
            "lucija",
            "livecd",
            "wavecd",
            "strtok",
            "strcpy",
        ):
            ks_sm6 = string_to_keystrokes(safe_m6, "us")
            all_p6 = tuple((i, i + 1) for i in range(len(ks_sm6) - 1))
            self.assertIsNone(
                self.det.suggest_minor_typo(ks_sm6, "us", mash_pairs=all_p6),
                f"False positive mash6 fix on {safe_m6!r}",
            )

        # 2) 8+ char lowercase OOV same-length 1-omit + 1-internal-echo-delete anchored on
        #    matching 4-char prefix AND final char into high-frequency clean targets
        #    ('happaend' -> 'happened', 'diffrtent' -> 'different', 'somehihng' -> 'something',
        #    'actultly' -> 'actually'). Protects Title/UPPER/camelCase/code/real words.
        for typed_do4, exp_do4 in [
            ("happaend", "happened"),
            ("happaend.", "happened."),
            ("diffrtent", "different"),
            ("somehihng", "something"),
            ("actultly", "actually"),
        ]:
            res_do4 = self.det.suggest_minor_typo(string_to_keystrokes(typed_do4, "us"), "us")
            self.assertIsNotNone(res_do4, f"Expected edit2 fix for {typed_do4!r} -> {exp_do4!r}")
            self.assertEqual(res_do4.kind, "edit2")
            self.assertEqual(res_do4.to_text, exp_do4)
        for safe_do4 in (
            "Happaend",
            "HAPPAEND",
            "hapPaend",
            "happaend_1",
            "happened",
            "happend",
            "happiest",
            "appendix",
            "different",
            "something",
            "actually",
            "subcommand",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_do4, "us"), "us"),
                f"False positive anchored edit2 fix on {safe_do4!r}",
            )

        # Report #1 (Dec 9): 10+ char lowercase OOV English words combining 1 adjacent-key
        # fat-finger insertion + 1 adjacent swap whose phonetic surface keeps cur_lm above -2.22
        # ('defiferent' -> 'different', 'smorething' -> 'something', 'inchulding' -> 'including',
        # 'expleirence' -> 'experience', 'infolmration' -> 'information'). Protects Title/UPPER/
        # camelCase/code tokens, nearby real words, compounds, and words with 1-edit rivals.
        for typed_2ehi, exp_2ehi in [
            ("defiferent", "different"),
            ("defiferent.", "different."),
            ("smorething", "something"),
            ("inchulding", "including"),
            ("expleirence", "experience"),
            ("infolmration", "information"),
        ]:
            res_2ehi = self.det.suggest_minor_typo(string_to_keystrokes(typed_2ehi, "us"), "us")
            self.assertIsNotNone(res_2ehi, f"Expected edit2 fix for {typed_2ehi!r} -> {exp_2ehi!r}")
            self.assertEqual(res_2ehi.kind, "edit2")
            self.assertEqual(res_2ehi.to_text, exp_2ehi)
        for safe_2ehi in (
            "Defiferent",
            "DEFIFERENT",
            "deFiferent",
            "defiferent_1",
            "deferent",
            "defilement",
            "efferent",
            "different",
            "deference",
            "indifferent",
            "prodecution",
            "satrating",
            "perassure",
            "strayting",
            "stratfing",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_2ehi, "us"), "us"),
                f"False positive 10+ char adj-ins+swap edit2 fix on {safe_2ehi!r}",
            )

        # Report #3 (Dec 9): Trigram 'a t <once|least|most>' -> 'at <once|least|most>'
        # (premature Space rollover splitting 'at' into two single-letter tokens).
        # Protects uppercase 'T', quoted/punctuated 't'/'a', capitalized/prefixed w2,
        # and all 'a t <noun>' / 'a t <determiner>' phrases ('a t shirt', 'a t test',
        # 'a t cell', 'a t rex', 'a t value', 'a t the', 'a t that').
        # Also verify Report #2's ambiguous 3-edit 'imporinig' stays untouched.
        for w0_at, w1_at, w2_at, exp_at in [
            ("a", "t", "once", "at once"),
            ("A", "t", "once", "At once"),
            ("(a", "t", "once)", "(at once)"),
            ("a", "t", "once.", "at once."),
            ("a", "t", "once,", "at once,"),
            ("a", "t", "least", "at least"),
            ("A", "t", "least", "At least"),
            ("a", "t", "most", "at most"),
            ("a", "t", "most.", "at most."),
        ]:
            res_at = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0_at, "us"),
                string_to_keystrokes(w1_at, "us"),
                string_to_keystrokes(w2_at, "us"),
                "us",
            )
            self.assertIsNotNone(res_at, f"Expected trigram fix for {w0_at!r} {w1_at!r} {w2_at!r}")
            self.assertEqual(res_at[0].to_text, exp_at)
            self.assertEqual(res_at[1], 2)
        for w0_atn, w1_atn, w2_atn in [
            ("a", "T", "once"),
            ("A", "T", "once"),
            ("a", "'t'", "once"),
            ("a", "t,", "once"),
            ("a", "t.", "once"),
            ("a,", "t", "once"),
            ("a.", "t", "once"),
            ("'a'", "t", "once"),
            ("a", "t", "Once"),
            ("a", "t", "ONCE"),
            ("a", "t", "(once)"),
            ("a", "t", "shirt"),
            ("a", "t", "test"),
            ("a", "t", "cell"),
            ("a", "t", "rex"),
            ("a", "t", "bone"),
            ("a", "t", "bar"),
            ("a", "t", "value"),
            ("a", "t", "score"),
            ("a", "t", "bill"),
            ("a", "t", "junction"),
            ("a", "t", "the"),
            ("a", "t", "that"),
            ("a", "t", "this"),
            ("a", "t", "all"),
            ("an", "t", "once"),
            ("at", "t", "once"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_atn, "us"),
                    string_to_keystrokes(w1_atn, "us"),
                    string_to_keystrokes(w2_atn, "us"),
                    "us",
                ),
                f"False positive a-t trigram fix on {w0_atn!r} {w1_atn!r} {w2_atn!r}",
            )
        self.assertIsNone(
            self.det.suggest_space_shift_typo(
                string_to_keystrokes("a", "us"), string_to_keystrokes("t", "us"), "us"
            ),
            "Standalone 'a t' must not merge without idiom complement",
        )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("imporinig", "us"), "us"),
            "Ambiguous 3-edit 'imporinig' (importing/imposing/improving) must abstain",
        )

    def test_thb_wrong_layout_swap_back_correction_and_safety(self) -> None:
        """Report #1 (Dec 9): wrong-layout transposed 'thb' ('אינ' -> 'אני') before a Hebrew
        switch must back-correct to 'אני', while standalone 'thb', uppercase/Title 'THB'/'Thb',
        'guis', currency codes, acronyms, and Hebrew 'שנבל'/'נשלב' stay untouched."""
        ks_thb = string_to_keystrokes("thb", "us")
        bc = self.det.back_correct_keys(ks_thb, "us", "il")
        self.assertIsNotNone(bc)
        self.assertEqual(render_keystrokes(bc, "il"), "אני")
        self.assertTrue(self.det.should_back_correct(ks_thb, "us", "il"))
        self.assertIsNone(
            self.det.back_correct_keys(ks_thb, "us", "il", allow_typo=False),
            "allow_typo=False must suppress wrong-layout swap back-correction",
        )
        # Standalone 'thb' in English must never switch or typo-fix on its own
        self.assertIsNone(self.det.detect(ks_thb, "us", ["us", "il"], context_words=0))
        self.assertIsNone(self.det.suggest_minor_typo(ks_thb, "us"))

        # Safety: uppercase/Title variants, real words ('guis'), currencies, and acronyms
        for safe_us in (
            "THB", "Thb", "tHb", "thB", "guis",
            "usd", "ils", "gbp", "jpy", "cad", "aud", "chf", "krw", "sgd",
            "kot", "glo", "gol", "tio", "ttl", "bsd", "svg", "pkg", "xrp", "alk", "pog", "zin",
        ):
            self.assertIsNone(
                self.det.back_correct_keys(string_to_keystrokes(safe_us, "us"), "us", "il"),
                f"False positive US->IL back-correction on {safe_us!r}",
            )
        # Safety: Hebrew words whose US swap maps to 'back' (z=6.04) must stay Hebrew
        for safe_il in ("שנבל", "נשלב"):
            self.assertIsNone(
                self.det.back_correct_keys(string_to_keystrokes(safe_il, "il"), "il", "us"),
                f"False positive IL->US back-correction on {safe_il!r}",
            )

    def test_pre_typo_space_shift_recovery_and_safety(self) -> None:
        """Report #1 (Dec 9): when word 1 was prematurely fixed by a final-2-char swap
        ('movei' -> 'movie' from rolling 'i' of 'it' before Space) and word 2 is strictly
        broken ('t', 'n', 's', 'f', or OOV), recover via space-shift ('movie t' -> 'move it'),
        while attested words, 'a'/'i', low-freq 2-letter abbreviations, Title/UPPER/code tokens,
        and non-final swaps stay untouched."""
        for raw1, fixed1, w2, expected in [
            ("movei", "movie", "t", "move it"),
            ("movei", "movie", "n", "move in"),
            ("movei", "movie", "s", "move is"),
            ("movei", "movie", "f", "move if"),
            ("Movei", "Movie", "t", "Move it"),
            ("(movei", "(movie", "t)", "(move it)"),
            ("movei", "movie", "t,", "move it,"),
            ("movei", "movie", "ncluding", "move including"),
            ("planst", "plants", "o", "plans to"),
            ("stateu", "statue", "p", "state up"),
            ("replya", "replay", "t", "reply at"),
            ("swapm", "swamp", "y", "swap my"),
        ]:
            res = self.det.suggest_pre_typo_space_shift_typo(
                string_to_keystrokes(raw1, "us"),
                string_to_keystrokes(fixed1, "us"),
                string_to_keystrokes(w2, "us"),
                "us",
            )
            self.assertIsNotNone(res, f"Expected pre-swap space-shift fix for ({raw1!r}->{fixed1!r}, {w2!r})")
            self.assertEqual(res.from_text, f"{fixed1} {w2}")
            self.assertEqual(res.to_text, expected)
            self.assertEqual(res.kind, "space")

        # Safety: attested w2 words, 'a'/'i', non-final swaps, low-freq 2-letter targets,
        # Title/UPPER/code/punctuated tokens must never fire.
        for raw1, fixed1, w2 in [
            ("movie", "movie", "t"),       # not a swap
            ("orw", "row", "e"),           # initial swap, not final-2-char swap
            ("niceh", "niche", "is"),      # attested w2
            ("letf", "left", "or"),        # attested w2
            ("planst", "plants", "he"),    # attested w2
            ("canont", "cannot", "he"),    # attested w2
            ("fatc", "fact", "are"),       # attested w2
            ("movei", "movie", "to"),      # attested w2
            ("movei", "movie", "the"),     # attested w2
            ("movei", "movie", "there"),   # attested w2
            ("movei", "movie", "a"),       # standalone 'a'
            ("movei", "movie", "i"),       # standalone 'i'
            ("statr", "start", "e"),       # 're' (zb < 5.75)
            ("barnd", "brand", "r"),       # 'dr' (zb < 5.75)
            ("mathc", "match", "o"),       # 'co' (zb < 5.75)
            ("beatss", "beasts", "t"),     # 'st' (zb < 5.75)
            ("movei", "movie", "T"),       # uppercase w2
            ("MOVEI", "MOVIE", "T"),       # ALL CAPS
            ("movei", "movie", "(t"),      # leading punct on w2
            ("movei", "movie", "t-shirt"), # hyphenated token
            ("movei", "movie", "t2"),      # alphanumeric token
            ("movei", "movie", "t_1"),     # code identifier
        ]:
            self.assertIsNone(
                self.det.suggest_pre_typo_space_shift_typo(
                    string_to_keystrokes(raw1, "us"),
                    string_to_keystrokes(fixed1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                ),
                f"False positive pre-swap space-shift fix on ({raw1!r}->{fixed1!r}, {w2!r})",
            )

        # Ignore words must block recovery
        det_ign = LanguageDetector()
        det_ign.ignore_words = {"movie"}
        self.assertIsNone(
            det_ign.suggest_pre_typo_space_shift_typo(
                string_to_keystrokes("movei", "us"),
                string_to_keystrokes("movie", "us"),
                string_to_keystrokes("t", "us"),
                "us",
            )
        )

    def test_report2_double_overlap_6char_and_4char_trailing_mash_safety(self) -> None:
        """Report #2 (Dec 9):
        1) 6-char lowercase OOV hardware-proven double-overlap (adjacent-key mash + disjoint
           adjacent swap, e.g. 'asgani' with a+s and n+i overlaps -> 'again').
        2) 4-char lowercase OOV hardware-proven trailing same-finger adjacent-key mash
           (e.g. 'youj' with right-index u+j overlap -> 'you').
        Without hardware mash_pairs, or on Title/UPPER/camelCase/code/attested/rival words,
        both rules strictly abstain."""
        # 1) Positive 6-char double-overlap cases
        for typed_6, pairs_6, exp_6 in [
            ("asgani", ((0, 1), (4, 5)), "again"),
            ("asgani.", ((0, 1), (4, 5)), "again."),
            ("(asgani)", ((1, 2), (5, 6)), "(again)"),
            ("asobut", ((0, 1), (2, 3)), "about"),
        ]:
            res_6 = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_6, "us"), "us", mash_pairs=pairs_6
            )
            self.assertIsNotNone(res_6, f"Expected edit2 double-overlap fix for {typed_6!r}")
            self.assertEqual(res_6.kind, "edit2")
            self.assertEqual(res_6.to_text, exp_6)

        # Safety for 6-char double-overlap: missing/partial overlaps, Title/UPPER/code,
        # attested/rare names, and synthetic compounds stay untouched.
        for typed_6n, pairs_6n in [
            ("asgani", None),
            ("asgani", ((0, 1),)),
            ("asgani", ((4, 5),)),
            ("asgani", ((0, 1), (1, 2))),
            ("Asgani", ((0, 1), (4, 5))),
            ("ASGANI", ((0, 1), (4, 5))),
            ("asGani", ((0, 1), (4, 5))),
            ("asgani_1", ((0, 1), (4, 5))),
            ("aghani", ((1, 2), (4, 5))),
            ("gerwen", ((1, 2), (4, 5))),
            ("maenas", ((0, 1), (3, 4))),
            ("uisign", ((0, 1), (4, 5))),
            ("again", ((0, 1), (3, 4))),
            ("agains", ((0, 1), (4, 5))),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(typed_6n, "us"), "us", mash_pairs=pairs_6n
                ),
                f"False positive 6-char double-overlap fix on {typed_6n!r} (mash={pairs_6n})",
            )

        # 2) Positive 4-char trailing same-finger adjacent-key mash cases
        for typed_4, pairs_4, exp_4 in [
            ("youj", ((2, 3),), "you"),
            ("youj?", ((2, 3),), "you?"),
            ("(youj)", ((3, 4),), "(you)"),
            ("wasw", ((2, 3),), "was"),
            ("canm", ((2, 3),), "can"),
        ]:
            res_4 = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_4, "us"), "us", mash_pairs=pairs_4
            )
            self.assertIsNotNone(res_4, f"Expected 4-char trailing mash fix for {typed_4!r}")
            self.assertEqual(res_4.kind, "insert")
            self.assertEqual(res_4.to_text, exp_4)

        # Safety for 4-char trailing mash: no mash, Title/UPPER/code, adj-sub rivals
        # ('notr'/'note', 'butg'/'butt', 'butr'/'butt', 'manm'/'mann'), and real words abstain.
        for typed_4n, pairs_4n in [
            ("youj", None),
            ("youj", ((1, 2),)),
            ("Youj", ((2, 3),)),
            ("YOUJ", ((2, 3),)),
            ("yoUj", ((2, 3),)),
            ("youj_1", ((2, 3),)),
            ("getf", None),
            ("outf", None),
            ("canm", None),
            ("notr", ((2, 3),)),
            ("butg", ((2, 3),)),
            ("butr", ((2, 3),)),
            ("manm", ((2, 3),)),
            ("your", ((2, 3),)),
            ("you", ((1, 2),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(typed_4n, "us"), "us", mash_pairs=pairs_4n
                ),
                f"False positive 4-char trailing mash fix on {typed_4n!r} (mash={pairs_4n})",
            )

    def test_report6_5char_cross_hand_mash_swap_and_safety(self) -> None:
        """Report #6 (Dec 9): 5-char lowercase OOV hardware-proven cross-hand rollover swap
        (e.g. 'alcie' with 8ms overlapping c+i -> 'alice'). Must abstain without matching
        mash_pairs, on same-hand pairs, Title/UPPER/camelCase/code, DL=1 rivals, or real
        words/names ('ginat', 'valev', 'miens', 'blats', 'elads')."""
        for typed_5, pairs_5, exp_5 in [
            ("alcie", ((2, 3),), "alice"),
            ("alcie,", ((2, 3),), "alice,"),
            ("(alcie)", ((3, 4),), "(alice)"),
            ("balst", ((1, 2),), "blast"),
            ("fraem", ((3, 4),), "frame"),
            ("calbe", ((2, 3),), "cable"),
            ("biref", ((1, 2),), "brief"),
        ]:
            res_5 = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_5, "us"), "us", mash_pairs=pairs_5
            )
            self.assertIsNotNone(res_5, f"Expected 5-char cross-hand mash swap for {typed_5!r}")
            self.assertEqual(res_5.kind, "swap")
            self.assertEqual(res_5.to_text, exp_5)

        for typed_5n, pairs_5n in [
            ("alcie", None),
            ("alcie", ((0, 1),)),
            ("alcie", ((1, 2),)),
            ("alcie", ((3, 4),)),
            ("Alcie", ((2, 3),)),
            ("ALCIE", ((2, 3),)),
            ("alCie", ((2, 3),)),
            ("alcie_1", ((2, 3),)),
            ("alcieandbot.com", ((2, 3),)),
            ("ginat", ((2, 3),)),
            ("valev", ((3, 4),)),
            ("miens", ((2, 3),)),
            ("blats", ((3, 4),)),
            ("setas", ((2, 3),)),
            ("flals", ((1, 2),)),
            ("novle", ((3, 4),)),
            ("otwer", ((0, 1),)),
            ("thmee", ((2, 3),)),
            ("firsm", ((3, 4),)),
            ("alice", ((2, 3),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(typed_5n, "us"), "us", mash_pairs=pairs_5n
                ),
                f"False positive 5-char cross-hand mash swap on {typed_5n!r} (mash={pairs_5n})",
            )

    def test_report7_nelines_lookbehind_and_safety(self) -> None:
        """Report #7 (Dec 9): lowercase 'nelines' after count/line qualifiers ('two', 'three',
        'multiple', 'extra', 'blank', 'empty') -> 'newlines'. Standalone, other prev words,
        Title-Case/UPPER/code tokens, and real words ('felines', 'newlines') stay untouched."""
        for prev_w, cur_w, exp_w in [
            ("two", "nelines", "newlines"),
            ("Two", "nelines", "newlines"),
            ("two", "nelines,", "newlines,"),
            ("three", "nelines", "newlines"),
            ("multiple", "nelines", "newlines"),
            ("extra", "nelines", "newlines"),
            ("blank", "nelines", "newlines"),
            ("empty", "nelines", "newlines"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_w, "us"),
                string_to_keystrokes(cur_w, "us"),
                "us",
            )
            self.assertIsNotNone(res, f"Expected lookbehind fix for {prev_w!r} {cur_w!r}")
            dec, replaces_prev = res
            self.assertFalse(replaces_prev)
            self.assertEqual(dec.to_text, exp_w)

        # Standalone minor_typo must abstain
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("nelines", "us"), "us"))

        # Safety: other prev words, Title/UPPER/camelCase/code, and real words stay untouched
        for prev_n, cur_n in [
            ("the", "nelines"),
            ("these", "nelines"),
            ("some", "nelines"),
            ("two", "Nelines"),
            ("two", "NELINES"),
            ("two", "neLines"),
            ("two", "nelines_1"),
            ("two", "felines"),
            ("two", "newlines"),
            ("two", "lines"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_n, "us"),
                    string_to_keystrokes(cur_n, "us"),
                    "us",
                ),
                f"False positive lookbehind fix on {prev_n!r} {cur_n!r}",
            )

    def test_report9_3char_leading_mash_and_safety(self) -> None:
        """Report #9 (Dec 9): 3-char lowercase hardware-proven <=30ms leading adjacent-key
        mash into ultra-high-frequency 2-char English words ('uin' -> 'in', 'yto' -> 'to').
        Untimed typing, wrong mash pair, Title/UPPER/code, and real 3-char words/acronyms
        stay strictly untouched."""
        for typed_3, pairs_3, exp_3 in [
            ("uin", ((0, 1),), "in"),
            ("uin,", ((0, 1),), "in,"),
            ("(uin)", ((1, 2),), "(in)"),
            ("yto", ((0, 1),), "to"),
            ("yto.", ((0, 1),), "to."),
        ]:
            res_3 = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_3, "us"), "us", mash_pairs=pairs_3
            )
            self.assertIsNotNone(res_3, f"Expected 3-char leading mash fix for {typed_3!r}")
            self.assertEqual(res_3.kind, "insert")
            self.assertEqual(res_3.to_text, exp_3)

        for typed_3n, pairs_3n in [
            ("uin", None),
            ("uin", ((1, 2),)),
            ("yto", None),
            ("yto", ((1, 2),)),
            ("Uin", ((0, 1),)),
            ("UIN", ((0, 1),)),
            ("Yto", ((0, 1),)),
            ("YTO", ((0, 1),)),
            ("uIn", ((0, 1),)),
            ("uin_1", ((0, 1),)),
            ("qwe", ((0, 1),)),
            ("jme", ((0, 1),)),
            ("nbe", ((0, 1),)),
            ("vbe", ((0, 1),)),
            ("ion", ((0, 1),)),
            ("jit", ((0, 1),)),
            ("kit", ((0, 1),)),
            ("kin", ((0, 1),)),
            ("oin", ((0, 1),)),
            ("rto", ((0, 1),)),
            ("gto", ((0, 1),)),
            ("pon", ((0, 1),)),
            ("win", ((0, 1),)),
            ("bin", ((0, 1),)),
            ("pin", ((0, 1),)),
            ("sin", ((0, 1),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(typed_3n, "us"), "us", mash_pairs=pairs_3n
                ),
                f"False positive 3-char leading mash fix on {typed_3n!r} (mash={pairs_3n})",
            )

    def test_report11_us_trailing_slash_fair_scoring_and_safety(self) -> None:
        """Report #11 (Dec 9): US trailing-'/' -> IL trailing-'.' scoring symmetry.
        Clean English words / Unix path segments ending in '/' (e.g. 'etc/' -> 'קאב.',
        'src/' -> 'דרב.', 'var/' -> 'השר.', 'usr/' -> 'ודר.', 'api/' -> 'שפן.', 'to/' -> 'אם.')
        must NOT false-switch US->IL at ctx=0 or mid-sentence, while genuine Hebrew words
        ending in '.' typed in US ('akuo/' -> 'שלום.', 'yuc/' -> 'טוב.', 'em,/' -> 'קצת.',
        ',usv/' -> 'תודה.', 'zv/' -> 'זה.', 'kt/' -> 'לא.') still switch cleanly."""
        # 1) Safety: English words, Title/UPPER variants, and Unix dirs + '/' never switch US->IL
        for tok in (
            "etc/", "etc//", "Etc/", "ETC/",
            "src/", "var/", "usr/", "api/", "cmd/", "mnt/", "ssh/", "bin/", "dev/", "tmp/", "lib/",
            "to/", "do/", "go/", "be/", "as/", "are/", "car/", "far/", "bar/", "her/", "she/",
            "key/", "pre/", "pro/", "fact/", "near/", "pay/", "buy/", "act/", "cut/",
        ):
            ks = string_to_keystrokes(tok, "us")
            for ctx in (0, 1, 5):
                self.assertIsNone(
                    self.det.detect(ks, "us", ["us", "il"], context_words=ctx),
                    f"False US->IL switch on {tok!r} at ctx={ctx}",
                )

        # 2) Sequence safety: English word + English-word/'/' must not trigger detect_sequence
        for w1, w2 in (
            ("go", "etc/"),
            ("go", "var/"),
            ("go", "usr/"),
            ("go", "to/"),
            ("do", "src/"),
            ("bios", "etc/"),
        ):
            ks1 = string_to_keystrokes(w1, "us")
            ks2 = string_to_keystrokes(w2, "us")
            for ctx in (0, 1):
                self.assertIsNone(
                    self.det.detect_sequence([ks1, ks2], "us", ["us", "il"], context_words=ctx),
                    f"False sequence switch on ({w1!r}, {w2!r}) at ctx={ctx}",
                )

        # 3) Positive: genuine Hebrew words + '.' (typed as '/' in US) still switch to IL
        for he_word in (
            "שלום.", "שלום...", "טוב.", "בסדר.", "תודה.", "קצת.", "בית.", "את.",
            "זה.", "לא.", "של.", "אני.",
        ):
            ks = string_to_keystrokes(he_word, "il")
            dec = self.det.detect(ks, "us", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec, f"Expected US->IL switch for {he_word!r}")
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, he_word)

        # 4) Positive: Hebrew 2-word sequences ending in '.' still trigger detect_sequence
        for w1, w2, exp_he in (
            ("nh", "pv/", "מי פה."),
            ("ha", "kv/", "יש לה."),
            ("guss", "purr/", "עודד פורר."),
        ):
            ks1 = string_to_keystrokes(w1, "us")
            ks2 = string_to_keystrokes(w2, "us")
            sdec = self.det.detect_sequence([ks1, ks2], "us", ["us", "il"], context_words=0)
            self.assertIsNotNone(sdec, f"Expected Hebrew sequence switch for ({w1!r}, {w2!r})")
            self.assertEqual(sdec.to_layout, "il")
            self.assertEqual(sdec.to_text, exp_he)

    def test_reports12_to_14_ekeep_eg_agentsmd_clouflare_and_safety(self) -> None:
        """Reports #12-#14 (Dec 9):
        - #12: hardware-proven <=30ms cross-hand anticipatory leading mash ('ekeep' -> 'keep',
          'hthat' -> 'that', 'iwith' -> 'with'); abstains without mash_pairs, on Title/UPPER,
          and on real/e-prefixed words ('ebook', 'email', 'event', 'elearn', 'eyear').
        - #13: adjacent comma/dot graze in Latin abbreviations ('e,.g.'/'e.,g.' -> 'e.g.',
          'i,.e.'/'i.,e.' -> 'i.e.', preserving outer punct & Title case); leaves valid
          'e.g.', 'e.g.,', 'i.e.', 'i.e.,', 'E,.G.', and 'e,.g' untouched.
        - #14a: dot transposed past 1st char of a 2-char file ext on OOV lowercase stem
          ('agentsm.d' -> 'agents.md', 'readmem.d' -> 'readme.md', 'claudem.d' -> 'claude.md',
          'configp.y' -> 'config.py', 'serverj.s' -> 'server.js'); protects Linux '/etc/*.d'
          dirs ('pam.d', 'system.d', 'systemd.d', 'cron.d'), code member access ('item.d',
          'point.y', 'self.s'), dict words ('interj.s'), and Title/UPPER ('Agentsm.d', 'AGENTSM.D').
        - #14b: unambiguous brand misspelling 'clouflare' -> 'cloudflare'."""
        # #12: hardware-proven cross-hand anticipatory leading mash
        for typed_ek, pairs_ek, exp_ek in [
            ("ekeep", ((0, 1),), "keep"),
            ("(ekeep)", ((1, 2),), "(keep)"),
            ("hthat", ((0, 1),), "that"),
            ("iwith", ((0, 1),), "with"),
        ]:
            res_ek = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_ek, "us"), "us", mash_pairs=pairs_ek
            )
            self.assertIsNotNone(res_ek, f"Expected anticipatory mash fix for {typed_ek!r}")
            self.assertEqual(res_ek.kind, "insert")
            self.assertEqual(res_ek.to_text, exp_ek)
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("ekeep", "us"), "us"),
            "Untimed 'ekeep' without mash_pairs must abstain",
        )
        for safe_ek in ("Ekeep", "EKEEP", "ebook", "email", "event", "elect", "elearn", "eyear"):
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_ek, "us"), "us", mash_pairs=((0, 1),)
                ),
                f"False positive anticipatory mash fix on {safe_ek!r}",
            )

        # #13: adjacent comma/dot graze in 'e.g.' / 'i.e.'
        for typed_eg, exp_eg in [
            ("e,.g.", "e.g."),
            ("e.,g.", "e.g."),
            ("(e,.g.", "(e.g."),
            ("e,.g.,", "e.g.,"),
            ("E,.g.", "E.g."),
            ("i,.e.", "i.e."),
            ("i.,e.", "i.e."),
            ("(i,.e.,", "(i.e.,"),
        ]:
            res_eg = self.det.suggest_minor_typo(string_to_keystrokes(typed_eg, "us"), "us")
            self.assertIsNotNone(res_eg, f"Expected Latin abbr comma-graze fix for {typed_eg!r}")
            self.assertEqual(res_eg.to_text, exp_eg)
        for safe_eg in ("e.g.", "e.g.,", "i.e.", "i.e.,", "E,.G.", "I,.E.", "e,.g", "i,.e"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_eg, "us"), "us"),
                f"False positive Latin abbr fix on {safe_eg!r}",
            )

        # #14a: dot-swap before 2-char file extension
        for typed_ds, exp_ds in [
            ("agentsm.d", "agents.md"),
            ("(agentsm.d)", "(agents.md)"),
            ("agentsm.d.", "agents.md."),
            ("readmem.d", "readme.md"),
            ("claudem.d", "claude.md"),
            ("notesm.d", "notes.md"),
            ("configp.y", "config.py"),
            ("serverj.s", "server.js"),
        ]:
            res_ds = self.det.suggest_minor_typo(string_to_keystrokes(typed_ds, "us"), "us")
            self.assertIsNotNone(res_ds, f"Expected filename dot-swap fix for {typed_ds!r}")
            self.assertEqual(res_ds.to_text, exp_ds)
        for safe_ds in (
            "pam.d", "system.d", "systemd.d", "cron.d", "custom.d", "random.d",
            "item.d", "param.d", "stream.d", "forum.d", "album.d",
            "point.y", "step.y", "self.s", "obj.s", "interj.s",
            "Agentsm.d", "AGENTSM.D", "agents.md", "readme.md",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_ds, "us"), "us"),
                f"False positive filename dot-swap fix on {safe_ds!r}",
            )

        # #14b: unambiguous brand misspelling 'clouflare' -> 'cloudflare'
        for typed_cf, exp_cf in [("clouflare", "cloudflare"), ("Clouflare", "Cloudflare")]:
            res_cf = self.det.suggest_minor_typo(string_to_keystrokes(typed_cf, "us"), "us")
            self.assertIsNotNone(res_cf, f"Expected misspelling fix for {typed_cf!r}")
            self.assertEqual(res_cf.to_text, exp_cf)
        for safe_cf in ("CLOUFLARE", "cloudflare"):
            self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes(safe_cf, "us"), "us"))

    def test_report1_targged_same_finger_rollover_graze_and_safety(self) -> None:
        """Report #1 (Dec 9 07:35): same-finger 2-step rollover graze on 7+ char lowercase
        OOV English words ('targged' -> 'tagged' from left-index t->[a]->r->g, 'shonuld' -> 'should',
        'somethiyng' -> 'something', 'bebtween' -> 'between', 'thiyngs' -> 'things',
        'diffevrent' -> 'different', 'tryiyng' -> 'trying'); leaves Title/UPPER/camelCase/code
        tokens and real words ('tagged', 'targeted', 'tarred', 'tangled', 'triggered', 'tigres',
        'beseder', 'tailscale', 'autoswitch') untouched."""
        for typed_sfr, exp_sfr in [
            ("targged", "tagged"),
            ("(targged)", "(tagged)"),
            ("targged.", "tagged."),
            ("targged,", "tagged,"),
            ("shonuld", "should"),
            ("somethiyng", "something"),
            ("bebtween", "between"),
            ("thiyngs", "things"),
            ("diffevrent", "different"),
            ("tryiyng", "trying"),
        ]:
            res_sfr = self.det.suggest_minor_typo(string_to_keystrokes(typed_sfr, "us"), "us")
            self.assertIsNotNone(res_sfr, f"Expected same-finger rollover graze fix for {typed_sfr!r}")
            self.assertEqual(res_sfr.kind, "insert")
            self.assertEqual(res_sfr.to_text, exp_sfr)

        for safe_sfr in (
            "Targged", "TARGGED", "tarGged", "targged_1",
            "tagged", "targeted", "tarred", "tangled", "target", "triggered", "tragedies",
            "tigres", "beseder", "tailscale", "autoswitch", "wireguard", "THIYNGS",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_sfr, "us"), "us"),
                f"False positive same-finger rollover graze fix on {safe_sfr!r}",
            )

    def test_report1_partitive_of_my_plural_trigram_and_safety(self) -> None:
        """Report #1 (Dec 9 16:24): trigram '<partitive> of my<plural>' -> 'my <plural>'
        (replaces_prev_count=0, e.g. 'some of myprojects' -> 'my projects', 'one of myideas' ->
        'my ideas'). Protects standalone 'myprojects', non-partitive 'contents of myprojects',
        singular 'part of myproject'/'all of myproject', Title/UPPER/camelCase, quoted/dotted/
        slashed code tokens, and attested 'my*' words/brands ('myspace', 'myfriends')."""
        for w0, w1, w2, exp in [
            ("some", "of", "myprojects", "my projects"),
            ("Some", "of", "myprojects", "my projects"),
            ("some", "of", "myprojects,", "my projects,"),
            ("some", "of", "myprojects.", "my projects."),
            ("one", "of", "myprojects", "my projects"),
            ("most", "of", "myideas", "my ideas"),
            ("many", "of", "mytests", "my tests"),
            ("several", "of", "myusers", "my users"),
            ("few", "of", "mytools", "my tools"),
            ("both", "of", "myaccounts", "my accounts"),
            ("none", "of", "myissues", "my issues"),
            ("each", "of", "mydevices", "my devices"),
        ]:
            res = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0, "us"),
                string_to_keystrokes(w1, "us"),
                string_to_keystrokes(w2, "us"),
                "us",
            )
            self.assertIsNotNone(res, f"Expected trigram split for {w0!r} {w1!r} {w2!r}")
            self.assertEqual(res[0].kind, "split")
            self.assertEqual(res[0].to_text, exp)
            self.assertEqual(res[1], 0)

        # Standalone 'myprojects' and 'myproject' must remain untouched (code/CLI/repo names)
        for standalone in ("myprojects", "myproject", "myapp", "myclass", "myserver"):
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(standalone, "us"), "us"),
                f"Standalone {standalone!r} must not split",
            )

        # Safety: non-partitives, singulars, casing, quotes, code/paths, attested 'my*' words
        for w0_n, w1_n, w2_n in [
            ("part", "of", "myproject"),
            ("part", "of", "myprojects"),
            ("all", "of", "myproject"),
            ("rest", "of", "myproject"),
            ("contents", "of", "myprojects"),
            ("clone", "of", "myprojects"),
            ("list", "of", "myprojects"),
            ("some", "of", "myproject"),
            ("some", "of", "MyProjects"),
            ("some", "of", "Myprojects"),
            ("some", "of", "MYPROJECTS"),
            ("some", "of", "myProjects"),
            ("some", "of", '"myprojects"'),
            ("some", "of", "'myprojects'"),
            ("some", "of", "(myprojects)"),
            ("some", "of", "myprojects'"),
            ("some", "of", "myprojects.py"),
            ("some", "of", "myprojects/a"),
            ("some", "of", "myprojects_1"),
            ("some", "of", "my-projects"),
            ("some", "of", "myspace"),
            ("some", "of", "myfriends"),
            ("some", "of", "myself"),
            ("some", "of", "myclass"),
            ("some", "of", "mythis"),
            ("some,", "of", "myprojects"),
            ("some.", "of", "myprojects"),
            ("some", "Of", "myprojects"),
            ("some", "in", "myprojects"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0_n, "us"),
                    string_to_keystrokes(w1_n, "us"),
                    string_to_keystrokes(w2_n, "us"),
                    "us",
                ),
                f"False positive partitive-of-my trigram fix on {w0_n!r} {w1_n!r} {w2_n!r}",
            )

    def test_report4_latin_abbr_comma_and_4char_dist2_omit(self) -> None:
        """Report #4 (Dec 9 16:29):
        - Latin abbreviation comma-for-dot substitution:
          * 'e,g.'/'i,e.' (trailing dot) in suggest_minor_typo -> 'e.g.'/'i.e.' (preserving
            leading '(' / trailing punct / Title case), while leaving bare 'e,g'/'i,e',
            code member 'e.g,'/'i.e,', valid 'e.g.'/'e.g.,', and ALL-CAPS untouched.
          * Prose lookbehind 'concisely, e,g,' -> 'concisely, e.g.', 'projects (e,g,' ->
            'projects (e.g.', 'meaning, i,e,' -> 'meaning, i.e.'; leaves code tuples/lists
            ('return e,g,', 'for e,g,', 'd, e,g,', 'foo(bar, e,g,', 'echo e,g,'), standalone
            'e,g,', and ALL-CAPS untouched.
        - 4-char lowercase OOV internal omission of a distance-2 repeated letter:
          '\"limt' -> '\"limit', 'limt' -> 'limit', 'lmit' -> 'limit', 'phto' -> 'photo';
          leaves Title/UPPER ('Limt', 'LIMT', 'Phto'), nearby real words ('lint', 'list',
          'lift', 'lime', 'limb', 'limp', 'lim', 'lit'), and disemvoweled/DB shorthands
          ('crwd', 'prnt', 'hlds', 'ownr', 'adlt', 'fixd', 'rbot', 'fevr') untouched."""
        # Single-word trailing-dot comma-for-dot Latin abbreviations
        for typed_la, exp_la in [
            ("e,g.", "e.g."),
            ("(e,g.", "(e.g."),
            ("e,g.,", "e.g.,"),
            ("E,g.", "E.g."),
            ("i,e.", "i.e."),
            ("(i,e.", "(i.e."),
            ("i,e.,", "i.e.,"),
            ("I,e.", "I.e."),
        ]:
            res_la = self.det.suggest_minor_typo(string_to_keystrokes(typed_la, "us"), "us")
            self.assertIsNotNone(res_la, f"Expected Latin abbr fix for {typed_la!r}")
            self.assertEqual(res_la.to_text, exp_la)
        for safe_la in (
            "e,g", "i,e", "e,g,", "i,e,", "e.g,", "i.e,",
            "e.g.", "e.g.,", "i.e.", "i.e.,", "E,G.", "I,E.",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_la, "us"), "us"),
                f"False positive standalone Latin abbr fix on {safe_la!r}",
            )

        # Prose lookbehind double-comma Latin abbreviations ('concisely, e,g,' -> 'e.g.')
        for prev_la, cur_la, exp_la in [
            ("concisely,", "e,g,", "e.g."),
            ("projects,", "e,g,", "e.g."),
            ("options:", "e,g,", "e.g."),
            ("items;", "e,g,", "e.g."),
            ("projects", "(e,g,", "(e.g."),
            ("concisely,", "E,g,", "E.g."),
            ("meaning,", "i,e,", "i.e."),
            ("things", "(i,e,", "(i.e."),
            ("meaning,", "I,e,", "I.e."),
        ]:
            res_ctx = self.det.suggest_context_typo(
                string_to_keystrokes(prev_la, "us"),
                string_to_keystrokes(cur_la, "us"),
                "us",
            )
            self.assertIsNotNone(res_ctx, f"Expected ctx Latin abbr fix for {prev_la!r} {cur_la!r}")
            self.assertEqual(res_ctx[0].to_text, exp_la)
            self.assertFalse(res_ctx[1])
        for prev_safe, cur_safe in [
            ("return", "e,g,"),
            ("for", "e,g,"),
            ("yield", "e,g,"),
            ("echo", "e,g,"),
            ("return", "(e,g,"),
            ("d,", "e,g,"),
            ("a,", "e,g,"),
            ("x,", "i,e,"),
            ("id,", "e,g,"),
            ("foo(bar,", "e,g,"),
            ("[bar,", "e,g,"),
            ("foo_bar,", "e,g,"),
            ("item1,", "e,g,"),
            ("concisely", "e,g,"),
            ("concisely,", "e,g"),
            ("concisely,", "e.g,"),
            ("concisely,", "e,g,,"),
            ("concisely,", "E,G,"),
            ("concisely,", "I,E,"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_safe, "us"),
                    string_to_keystrokes(cur_safe, "us"),
                    "us",
                ),
                f"False positive ctx Latin abbr fix on {prev_safe!r} {cur_safe!r}",
            )

        # 4-char lowercase OOV distance-2 repeated-letter omission ('"limt' -> '"limit')
        for typed_o4, exp_o4 in [
            ('"limt', '"limit'),
            ("limt", "limit"),
            ("(limt)", "(limit)"),
            ("limt,", "limit,"),
            ("lmit", "limit"),
            ("phto", "photo"),
        ]:
            res_o4 = self.det.suggest_minor_typo(string_to_keystrokes(typed_o4, "us"), "us")
            self.assertIsNotNone(res_o4, f"Expected 4-char dist-2 omit fix for {typed_o4!r}")
            self.assertEqual(res_o4.kind, "omit")
            self.assertEqual(res_o4.to_text, exp_o4)
        for safe_o4 in (
            "Limt", "LIMT", '"Limt', "Lmit", "LMIT", "Phto", "PHTO",
            "lint", "list", "lift", "lime", "limb", "limp", "lim", "lit",
            "crwd", "prnt", "hlds", "ownr", "adlt", "fixd", "equl", "rbot", "fevr",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_o4, "us"), "us"),
                f"False positive 4-char omit fix on {safe_o4!r}",
            )

    def test_reports5_to_15_swap9_ins4_ot_thex_coed_and_safety(self) -> None:
        """Reports #5, #6, #7, #13, #15 (Dec 9 16:36-16:55):
        - #5: 9+ char lowercase OOV swap into attested lower-freq word ('bootstrapepd' -> 'bootstrapped')
        - #6: trigram '<infinitive_trigger> ot <bare_verb>' -> '<trigger> to <verb>' ('sense ot test')
        - #7: 4-char lowercase OOV internal adjacent-key insert with zero DL=1 rivals ('oiwn' -> 'own')
        - #13: 'the<x> <word>' space shift into 'the <x><word>' ('thel ink' -> 'the link')
        - #15: 'coed' -> 'code' in software/prose coordination ('coed or ideas') and code-domain bigrams."""
        # #5: bootstrapepd -> bootstrapped
        res_b = self.det.suggest_minor_typo(string_to_keystrokes("bootstrapepd", "us"), "us")
        self.assertIsNotNone(res_b)
        self.assertEqual(res_b.kind, "swap")
        self.assertEqual(res_b.to_text, "bootstrapped")
        for safe_b in ("Bootstrapepd", "BOOTSTRAPEPD", "bootstrapped", "tailscale", "autoswitch"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_b, "us"), "us"),
                f"False positive long swap on {safe_b!r}",
            )

        # #6: trigram '<trigger> ot <bare_verb>' -> 'to <verb>'
        for p0, p1, p2, exp_ot in [
            ("sense", "ot", "test", "to test"),
            ("able", "ot", "fix", "to fix"),
            ("want", "ot", "build", "to build"),
            ("going", "ot", "be", "to be"),
            ("trying", "ot", "explain", "to explain"),
        ]:
            res_ot = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(p0, "us"),
                string_to_keystrokes(p1, "us"),
                string_to_keystrokes(p2, "us"),
                "us",
            )
            self.assertIsNotNone(res_ot, f"Expected ot->to trigram fix on {(p0, p1, p2)!r}")
            self.assertEqual(res_ot[0].to_text, exp_ot)
            self.assertEqual(res_ot[1], 1)
        for p0, p1, p2 in [
            ("in", "ot", "test"),
            ("sense,", "ot", "test"),
            ("sense", "OT", "test"),
            ("sense", "Ot", "test"),
            ("sense", "ot", "Test"),
            ("need", "ot", "pay"),
            ("have", "ot", "work"),
            ("want", "ot", "hours"),
            ("sense", "ot", "humor"),
            ("sense", "ot", "focus"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(p0, "us"),
                    string_to_keystrokes(p1, "us"),
                    string_to_keystrokes(p2, "us"),
                    "us",
                ),
                f"False positive ot->to trigram on {(p0, p1, p2)!r}",
            )

        # #7: 4-char OOV internal adjacent-key insert ('oiwn' -> 'own')
        for typed_i4, exp_i4 in [
            ("oiwn", "own"),
            ("okld", "old"),
            ("ujse", "use"),
            ("pjut", "put"),
            ("wbhy", "why"),
            ("gfot", "got"),
        ]:
            res_i4 = self.det.suggest_minor_typo(string_to_keystrokes(typed_i4, "us"), "us")
            self.assertIsNotNone(res_i4, f"Expected 4-char adj insert fix for {typed_i4!r}")
            self.assertEqual(res_i4.kind, "insert")
            self.assertEqual(res_i4.to_text, exp_i4)
        for safe_i4 in (
            "Oiwn", "OIWN", "own",
            "opwn", "majn", "sxay", "leyt", "lokt", "dikd",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_i4, "us"), "us"),
                f"False positive 4-char adj insert on {safe_i4!r}",
            )

        # #13: 'the<x> <word>' -> 'the <x><word>' ('thel ink' -> 'the link')
        for a_tx, b_tx, exp_tx in [
            ("thel", "ink", "the link"),
            ("thel", "ink?", "the link?"),
            ("thep", "art", "the part"),
            ("theb", "est", "the best"),
            ("thec", "ore", "the core"),
            ("thec", "heck", "the check"),
        ]:
            res_tx = self.det.suggest_space_shift_typo(
                string_to_keystrokes(a_tx, "us"),
                string_to_keystrokes(b_tx, "us"),
                "us",
            )
            self.assertIsNotNone(res_tx, f"Expected the<x> space-shift fix for {a_tx!r} {b_tx!r}")
            self.assertEqual(res_tx.to_text, exp_tx)
        for a_sf, b_sf in [
            ("Thel", "ink"),
            ("them", "ink"),
            ("then", "ink"),
            ("theo", "ink"),
            ("thew", "ink"),
            ("thea", "ink"),
            ("thel", "in"),
        ]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(a_sf, "us"),
                    string_to_keystrokes(b_sf, "us"),
                    "us",
                ),
                f"False positive the<x> space-shift on {a_sf!r} {b_sf!r}",
            )

        # #15: 'coed' -> 'code' in software/prose coordination & code-domain bigrams
        for p0, p1, p2, exp_c in [
            ("coed", "or", "ideas", "code or ideas"),
            ("coed", "and", "tests", "code and tests"),
            ("coed", "or", "docs", "code or docs"),
        ]:
            res_c3 = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(p0, "us"),
                string_to_keystrokes(p1, "us"),
                string_to_keystrokes(p2, "us"),
                "us",
            )
            self.assertIsNotNone(res_c3, f"Expected coed->code trigram on {(p0, p1, p2)!r}")
            self.assertEqual(res_c3[0].to_text, exp_c)
            self.assertEqual(res_c3[1], 2)
        for p0, p1, p2 in [
            ("Coed", "or", "ideas"),
            ("COED", "or", "ideas"),
            ("coed", "or", "dorms"),
            ("coed", "and", "schools"),
            ("coed", "or", "Ideas"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(p0, "us"),
                    string_to_keystrokes(p1, "us"),
                    string_to_keystrokes(p2, "us"),
                    "us",
                ),
                f"False positive coed trigram on {(p0, p1, p2)!r}",
            )
        for a_c, b_c, exp_c2, exp_prev in [
            ("source", "coed", "code", False),
            ("error", "coed", "code", False),
            ("coed", "review", "code review", True),
            ("coed", "snippet", "code snippet", True),
        ]:
            res_c2 = self.det.suggest_context_typo(
                string_to_keystrokes(a_c, "us"),
                string_to_keystrokes(b_c, "us"),
                "us",
            )
            self.assertIsNotNone(res_c2, f"Expected coed bigram on {a_c!r} {b_c!r}")
            self.assertEqual(res_c2[0].to_text, exp_c2)
            self.assertEqual(res_c2[1], exp_prev)
        for a_cs, b_cs in [
            ("some", "coed"),
            ("coed", "dorm"),
            ("coed", "school"),
            ("coed", "team"),
            ("coed", "sports"),
            ("source", "Coed"),
            ("Coed", "review"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(a_cs, "us"),
                    string_to_keystrokes(b_cs, "us"),
                    "us",
                ),
                f"False positive coed bigram on {a_cs!r} {b_cs!r}",
            )

    def test_reports1_to_3_he_echo_he_lead_graze_how_ware_and_safety(self) -> None:
        """Reports #1-#3 (Dec 9 17:11-17:13):
        - #1: Hebrew 5+ char OOV internal consonant dist-2 echo insertion ('עבובד' -> 'עובד',
          'יורתר' -> 'יותר', 'לפנפי' -> 'לפני', 'צרציך' -> 'צריך', 'רורצה' -> 'רוצה', 'אחנחנו' -> 'אנחנו')
        - #2: English lookbehind 'how ware' -> 'how are' (protects 'how, ware', 'how Ware', 'the ware')
        - #3: Hebrew 6+ char OOV leading strictly-non-prefix adjacent-key graze ('קרציתי' -> 'רציתי',
          'טעכשיו' -> 'עכשיו', 'חלעשות' -> 'לעשות', 'טאנחנו' -> 'אנחנו'); protects all Hebrew proclitics
          (בהוכלמש), future prefixes (איתן), and Aramaic ד."""
        # #1: Hebrew consonant dist-2 echo insertion
        for typed_ec, exp_ec in [
            ("עבובד", "עובד"),
            ("יורתר", "יותר"),
            ("לפנפי", "לפני"),
            ("צרציך", "צריך"),
            ("רורצה", "רוצה"),
            ("אחנחנו", "אנחנו"),
        ]:
            res_ec = self.det.suggest_minor_typo(string_to_keystrokes(typed_ec, "il"), "il")
            self.assertIsNotNone(res_ec, f"Expected Hebrew echo fix for {typed_ec!r}")
            self.assertEqual(res_ec.kind, "insert")
            self.assertEqual(res_ec.to_text, exp_ec)
        for safe_ec in ("עובד", "לדלעת", "קרקוב", "אמארה", "אראגון", "באראש", "מאיאר"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_ec, "il"), "il"),
                f"False positive Hebrew echo fix on {safe_ec!r}",
            )

        # #2: 'how ware' -> 'how are'
        for p_hw, c_hw in [("how", "ware"), ("How", "ware")]:
            res_hw = self.det.suggest_context_typo(
                string_to_keystrokes(p_hw, "us"),
                string_to_keystrokes(c_hw, "us"),
                "us",
            )
            self.assertIsNotNone(res_hw, f"Expected how ware fix on {p_hw!r} {c_hw!r}")
            self.assertEqual(res_hw[0].to_text, "are")
            self.assertFalse(res_hw[1])
        for p_hs, c_hs in [
            ("how,", "ware"),
            ("how", "Ware"),
            ("how", "WARE"),
            ("the", "ware"),
            ("some", "ware"),
            ("glass", "ware"),
            ("how", "wares"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(p_hs, "us"),
                    string_to_keystrokes(c_hs, "us"),
                    "us",
                ),
                f"False positive how ware fix on {p_hs!r} {c_hs!r}",
            )

        # #3: Hebrew leading strictly-non-prefix adjacent-key graze
        for typed_hl, exp_hl in [
            ("קרציתי", "רציתי"),
            ("טעכשיו", "עכשיו"),
            ("חלעשות", "לעשות"),
            ("טאנחנו", "אנחנו"),
            ("טאנשים", "אנשים"),
            ("עהייתי", "הייתי"),
        ]:
            res_hl = self.det.suggest_minor_typo(string_to_keystrokes(typed_hl, "il"), "il")
            self.assertIsNotNone(res_hl, f"Expected Hebrew leading graze fix for {typed_hl!r}")
            self.assertEqual(res_hl.kind, "insert")
            self.assertEqual(res_hl.to_text, exp_hl)
        for safe_hl in (
            "רציתי", "שרציתי", "ורציתי", "לרציתי",
            "נהייתה", "אעמוד", "אעבור", "דשנים", "יחייב", "יואילו", "דשבועות",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_hl, "il"), "il"),
                f"False positive Hebrew leading graze fix on {safe_hl!r}",
            )

    def test_report1_alnum_2_4_left_swap_propmt2bot_and_safety(self) -> None:
        """Report #1 (Dec 9 17:24): lowercase '<swap_typo><2|4><word>' phonetic-digit compounds
        ('propmt2bot' -> 'prompt2bot', 'promtp2bot' -> 'prompt2bot', 'speehc2text' -> 'speech2text',
        'imaeg2video' -> 'image2video'); protects URLs/domains, 'prompt2bnot', 'oauth2token',
        'http2client', 'sqlite3db', 'base64url', 'word2vec', Title/UPPER, and multi-digit tokens."""
        for typed_d, exp_d in [
            ("propmt2bot", "prompt2bot"),
            ("(propmt2bot)", "(prompt2bot)"),
            ("propmt2bot,", "prompt2bot,"),
            ("promtp2bot", "prompt2bot"),
            ("speehc2text", "speech2text"),
            ("imaeg2video", "image2video"),
        ]:
            res_d = self.det.suggest_minor_typo(string_to_keystrokes(typed_d, "us"), "us")
            self.assertIsNotNone(res_d, f"Expected alnum-joiner swap fix for {typed_d!r}")
            self.assertEqual(res_d.kind, "swap")
            self.assertEqual(res_d.to_text, exp_d)

        for safe_d in (
            "prompt2bot", "prompt2bnot", "Propmt2bot", "PROPMT2BOT",
            "propmt2bot.com", "propmt2bot1", "propmt2b", "propmt2xyz", "propmt3bot",
            "oauth2token", "http2client", "sqlite3db", "python3env",
            "base64url", "utf8str", "sha256sum", "word2vec", "f0mo",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_d, "us"), "us"),
                f"False positive alnum-joiner fix on {safe_d!r}",
            )

        # Report #2 (Dec 9 17:26): doubled-initial internet initialism typos ('aafaik' -> 'afaik')
        for typed_ini, exp_ini in [
            ("aafaik", "afaik"),
            ("Aafaik", "Afaik"),
            ("afaikk", "afaik"),
            ("iiirc", "iirc"),
            ("iiiuc", "iiuc"),
            ("iimho", "imho"),
            ("ffwiw", "fwiw"),
            ("aasap", "asap"),
            ("llmao", "lmao"),
        ]:
            res_ini = self.det.suggest_minor_typo(string_to_keystrokes(typed_ini, "us"), "us")
            self.assertIsNotNone(res_ini, f"Expected initialism fix for {typed_ini!r}")
            self.assertEqual(res_ini.to_text, exp_ini)
        for safe_ini in ("AAFAIK", "afaik", "iirc", "imho", "fwiw", "ddebug", "lloyd", "aamir"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_ini, "us"), "us"),
                f"False positive initialism/lead-double fix on {safe_ini!r}",
            )

    def test_reports3_and_4_prioroitized_textent_stravation_godo_and_safety(self) -> None:
        """Reports #3-#4 (Dec 9 17:28-17:29):
        - #3a: 10+ char lowercase OOV adjacent-key insert ('prioroitized' -> 'prioritized')
        - #3b: lookbehind '<det> textent' -> '<det> extent' ('to the textent of')
        - #3c: 9+ char lowercase OOV swap with mild negative Δlm ('stravation' -> 'starvation')
        - #4: 4-char lowercase attested swap ('godo' -> 'good') + lookbehind ('sounds godo' -> 'good')
          while protecting 'evry', 'Godo', 'use godo' (prefix of 'godot'), and Title/UPPER."""
        res_pr = self.det.suggest_minor_typo(string_to_keystrokes("prioroitized", "us"), "us")
        self.assertIsNotNone(res_pr)
        self.assertEqual(res_pr.kind, "insert")
        self.assertEqual(res_pr.to_text, "prioritized")

        res_st = self.det.suggest_minor_typo(string_to_keystrokes("stravation", "us"), "us")
        self.assertIsNotNone(res_st)
        self.assertEqual(res_st.kind, "swap")
        self.assertEqual(res_st.to_text, "starvation")

        res_gd = self.det.suggest_minor_typo(string_to_keystrokes("godo", "us"), "us")
        self.assertIsNotNone(res_gd)
        self.assertEqual(res_gd.kind, "swap")
        self.assertEqual(res_gd.to_text, "good")

        for safe_w in (
            "Prioroitized", "PRIOROITIZED", "prioritized",
            "Stravation", "STRAVATION", "starvation", "christina", "compliant",
            "Godo", "GODO", "evry", "textent",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_w, "us"), "us"),
                f"False positive minor typo on {safe_w!r}",
            )

        for p_tx, c_tx, exp_tx in [
            ("the", "textent", "extent"),
            ("some", "textent", "extent"),
            ("what", "textent", "extent"),
            ("sounds", "godo", "good"),
            ("looks", "godo", "good"),
            ("very", "godo", "good"),
        ]:
            rc = self.det.suggest_context_typo(
                string_to_keystrokes(p_tx, "us"),
                string_to_keystrokes(c_tx, "us"),
                "us",
            )
            self.assertIsNotNone(rc, f"Expected ctx fix on {p_tx!r} {c_tx!r}")
            self.assertEqual(rc[0].to_text, exp_tx)
            self.assertFalse(rc[1])

        for p_sf, c_sf in [
            ("the", "Textent"),
            ("my", "textent"),
            ("in", "godo"),
            ("use", "godo"),
            ("sounds", "Godo"),
            ("sounds", "GODO"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(p_sf, "us"),
                    string_to_keystrokes(c_sf, "us"),
                    "us",
                ),
                f"False positive ctx fix on {p_sf!r} {c_sf!r}",
            )

    def test_report2_re_prefix_trailing_repeat_requeuee_and_safety(self) -> None:
        """Report #2 (Dec 9 18:03): lowercase 8+ char OOV productive 're-' prefix words with a
        single trailing double-letter typo ('requeuee' -> 'requeue', 'rerenderr' -> 'rerender',
        'redeployy' -> 'redeploy', 'recheckk' -> 'recheck', 'retriggerr' -> 'retrigger',
        'republishh' -> 'republish', 'reindexx' -> 'reindex', 'reuploadd' -> 'reupload');
        protects Title/UPPER, triple-letter endings, '-ee' agent nouns ('retiree'/'retirees'/
        'referee'/'refugee'/'reinvitee'/'reexaminee'/'relicensee'/'reemployee'/'retrainee'),
        and prefix compounds ('reddwarf'/'reddevils'/'redditch'/'reposeed'/'respport')."""
        for typed_re, exp_re in [
            ("requeuee", "requeue"),
            ("(requeuee)", "(requeue)"),
            ("requeuee.", "requeue."),
            ("rerenderr", "rerender"),
            ("redeployy", "redeploy"),
            ("recheckk", "recheck"),
            ("retriggerr", "retrigger"),
            ("republishh", "republish"),
            ("reindexx", "reindex"),
            ("reuploadd", "reupload"),
        ]:
            res_re = self.det.suggest_minor_typo(string_to_keystrokes(typed_re, "us"), "us")
            self.assertIsNotNone(res_re, f"Expected re-prefix trailing repeat fix for {typed_re!r}")
            self.assertEqual(res_re.kind, "repeat")
            self.assertEqual(res_re.to_text, exp_re)

        for safe_re in (
            "requeue", "Requeuee", "REQUEUEE", "requeueee",
            "retiree", "retirees", "referee", "refugee",
            "reinvitee", "reexaminee", "relicensee", "reemployee", "retrainee", "reassignee",
            "reddwarf", "reddevils", "redditch", "reposeed", "respport", "reserveer", "rebel",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_re, "us"), "us"),
                f"False positive re-prefix trailing repeat fix on {safe_re!r}",
            )

    def test_reports3_and_5_ptgal_acronym_mash_and_a_lot_fo_trigram_and_safety(self) -> None:
        """Reports #3 & #5 (Dec 9 18:32-18:34):
        - #3: hardware <=30ms same-finger adjacent-key mash on 5-char lowercase OOV dev/chat
          acronyms ('ptgal' -> 'ptal' with 2ms t+g mash, 'lgtgm' -> 'lgtm', 'tldrf' -> 'tldr');
          protects untimed typing, wrong mash_pairs, Title/UPPER/camelCase/code, and DL=1 rivals
          ('toldr', 'lgbtm', 'tlder', 'ptalo', 'pftal', 'pgtal', 'prtal'->'portal').
        - #5: trigram 'a <quantifier> fo' -> 'of' (replaces_prev_count=0, e.g. 'a lot fo' -> 'of',
          'a bunch fo' -> 'of'); protects standalone 'fo', 'fo sho', 'fee fi fo', 'a set fo',
          'parking lot fo', 'a lot, fo', 'a lot Fo/FO', and 'a lot fo.'.
        - #4 safety: attested 'forme' (z=2.44; English printing / French loanword / brand /
          omitted-'r'/'d' from 'former'/'formed') stays untouched."""
        # #3: positive hardware-mash acronym fixes
        for typed_ac, pairs_ac, exp_ac in [
            ("ptgal", ((1, 2),), "ptal"),
            ("(ptgal)", ((2, 3),), "(ptal)"),
            ("ptgal,", ((1, 2),), "ptal,"),
            ("lgtgm", ((2, 3),), "lgtm"),
            ("tldrf", ((3, 4),), "tldr"),
        ]:
            res_ac = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_ac, "us"), "us", mash_pairs=pairs_ac
            )
            self.assertIsNotNone(res_ac, f"Expected acronym mash fix for {typed_ac!r}")
            self.assertEqual(res_ac.kind, "insert")
            self.assertEqual(res_ac.to_text, exp_ac)

        # #3: negative safety — untimed, wrong mash_pairs, casing, code, DL=1 rivals
        for untimed_ac in ("ptgal", "lgtgm", "tldrf"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(untimed_ac, "us"), "us"),
                f"Untimed {untimed_ac!r} without mash_pairs must abstain",
            )
        for bad_ac, bad_pairs in [
            ("ptgal", ((0, 1),)),
            ("ptgal", ((3, 4),)),
            ("Ptgal", ((1, 2),)),
            ("PTGAL", ((1, 2),)),
            ("ptGal", ((1, 2),)),
            ("ptgal_1", ((1, 2),)),
            ("Lgtgm", ((2, 3),)),
            ("TLDRF", ((3, 4),)),
            ("lgbtm", ((1, 2),)),
            ("tlder", ((2, 3),)),
            ("ptalo", ((3, 4),)),
            ("pftal", ((1, 2),)),
            ("pgtal", ((1, 2),)),
            ("ptal", ((1, 2),)),
            ("lgtm", ((1, 2),)),
            ("tldr", ((1, 2),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(bad_ac, "us"), "us", mash_pairs=bad_pairs
                ),
                f"False positive acronym mash fix on {bad_ac!r} pairs={bad_pairs!r}",
            )
        # Real-word DL=1 rivals ('prtal'->'portal', 'toldr'->'told') must never turn into acronyms
        for rival_w, rival_p, bad_tgt in [
            ("prtal", ((1, 2),), "ptal"),
            ("toldr", ((1, 2),), "tldr"),
        ]:
            res_riv = self.det.suggest_minor_typo(
                string_to_keystrokes(rival_w, "us"), "us", mash_pairs=rival_p
            )
            if res_riv is not None:
                self.assertNotEqual(res_riv.to_text, bad_tgt)

        # #5: positive trigram 'a <quantifier> fo' -> 'of' (replaces only 'fo')
        for w0, w1, w2 in [
            ("a", "lot", "fo"),
            ("A", "lot", "fo"),
            ("(a", "lot", "fo"),
            ("a", "bunch", "fo"),
            ("a", "couple", "fo"),
            ("a", "ton", "fo"),
            ("a", "kind", "fo"),
            ("a", "sort", "fo"),
            ("a", "lack", "fo"),
        ]:
            res_fo = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0, "us"),
                string_to_keystrokes(w1, "us"),
                string_to_keystrokes(w2, "us"),
                "us",
            )
            self.assertIsNotNone(res_fo, f"Expected a-<quant>-fo fix on {(w0, w1, w2)!r}")
            self.assertEqual(res_fo[0].to_text, "of")
            self.assertEqual(res_fo[1], 0)

        # #5: negative safety — casing, punct, non-quantifiers, code/slang, already-valid words
        for s0, s1, s2 in [
            ("a", "lot", "Fo"),
            ("a", "lot", "FO"),
            ("a", "lot", "fo."),
            ("a", "lot", "fo,"),
            ("a", "lot,", "fo"),
            ("a.", "lot", "fo"),
            ("a", "set", "fo"),
            ("a", "list", "fo"),
            ("a", "group", "fo"),
            ("parking", "lot", "fo"),
            ("the", "lot", "fo"),
            ("fee", "fi", "fo"),
            ("with", "open", "fo"),
            ("a", "lot", "of"),
            ("a", "lot", "for"),
            ("a", "lot", "foo"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(s0, "us"),
                    string_to_keystrokes(s1, "us"),
                    string_to_keystrokes(s2, "us"),
                    "us",
                ),
                f"False positive fo trigram on {(s0, s1, s2)!r}",
            )
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("lot", "us"), string_to_keystrokes("fo", "us"), "us"
            )
        )
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("fo", "us"), string_to_keystrokes("sho", "us"), "us"
            )
        )

        # #4 safety: 'forme' stays untouched standalone, at clause_end, and after 'the instagram'
        ks_forme = string_to_keystrokes("forme", "us")
        self.assertIsNone(self.det.suggest_minor_typo(ks_forme, "us", clause_end=True))
        self.assertIsNone(self.det.suggest_missing_space_typo(ks_forme, "us"))
        self.assertIsNone(
            self.det.suggest_context_typo(string_to_keystrokes("instagram", "us"), ks_forme, "us")
        )
        self.assertIsNone(
            self.det.suggest_trigram_context_typo(
                string_to_keystrokes("the", "us"),
                string_to_keystrokes("instagram", "us"),
                ks_forme,
                "us",
            )
        )

    def test_report6_ambiguous_4char_tau2_rollover_abstention_dmoe_and_safety(self) -> None:
        """Report #6 (Dec 9 18:41): 4-char OOV adjacent-swap must abstain whenever a
        Kendall-tau distance-2 rollover candidate is at least as frequent as the single-swap
        target — prevents rewriting 'dmoe' (intended 'demo' z=4.06 / rival 'mode' z=4.63)
        into the less frequent single-swap 'dome' (z=3.90), and likewise protects 'Dmoe',
        'Fomr', 'aanl'/'Aanl' (alan vs anal), 'ubys' (busy vs buys), 'olsd' (sold vs olds),
        'lmae' (male vs lame), 'mtea' (meat/mate vs meta), 'gdos' (dogs vs gods), etc.,
        while preserving unambiguous 4-char swaps ('htru'->'thru', 'ncie'->'nice', 'hepl'->'help')."""
        # Ambiguous 4-char OOV rollovers (lowercase and TitleCase) must abstain
        for amb4 in (
            "dmoe", "Dmoe", "DMOE",
            "fomr", "Fomr",
            "aanl", "Aanl",
            "olsd", "lmae", "mtea", "ubys", "gdos", "ifst", "itde", "tdie",
            "osre", "sroe", "oisl", "spna", "cpae", "lsip", "gayr", "toyr",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(amb4, "us"), "us"),
                f"Ambiguous 4-char rollover {amb4!r} must abstain",
            )

        # Real nearby English words & Title/UPPER variants stay untouched
        for real4 in ("dome", "demo", "mode", "Dome", "Demo", "Mode", "alan", "Alan", "sold", "busy"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(real4, "us"), "us"),
                f"False positive on real word {real4!r}",
            )

        # Unambiguous 4-char OOV swaps (and Report #6's other real typos) still fix cleanly
        for typed_ok, exp_ok in [
            ("htru", "thru"),
            ("ncie", "nice"),
            ("hepl", "help"),
            ("watn", "want"),
            ("tehm", "them"),
            ("opne", "open"),
            ("ocde", "code"),
            ("isntruct", "instruct"),
            ("alternaticvely", "alternatively"),
        ]:
            res_ok = self.det.suggest_minor_typo(string_to_keystrokes(typed_ok, "us"), "us")
            self.assertIsNotNone(res_ok, f"Expected typo fix for {typed_ok!r}")
            self.assertEqual(res_ok.to_text, exp_ok)

    def test_report7_justadded_5char_missing_space_and_report8_teeing_safety(self) -> None:
        """Reports #7-#8 (Dec 9 19:19):
        - #7: lowercase OOV 8+ char merge of non-compounding function word + 5-char high-freq
          word ('justadded' -> 'just added', 'justfixed' -> 'just fixed', 'justtried' ->
          'just tried', 'haveadded' -> 'have added', 'notadded' -> 'not added'), while
          protecting TitleCase ('Justadded'), attested words/handles ('withdrawn', 'thevoice',
          'sheknows'), 7-char 2+5 ('weadded', 'itviews', 'wescott'), and stdlib identifiers.
        - #8 safety: real English word 'teeing' ('used to teeing them up/off') stays untouched."""
        for typed, expected in [
            ("justadded", "just added"),
            ("justfixed", "just fixed"),
            ("justtried", "just tried"),
            ("justbuilt", "just built"),
            ("justwrote", "just wrote"),
            ("justmoved", "just moved"),
            ("justsaved", "just saved"),
            ("haveadded", "have added"),
            ("alsoadded", "also added"),
            ("andadded", "and added"),
            ("theyadded", "they added"),
            ("notadded", "not added"),
            ("wasadded", "was added"),
        ]:
            res = self.det.suggest_missing_space_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected missing-space split for {typed!r}")
            self.assertEqual(res.to_text, expected)

        for safe in (
            "Justadded", "JUSTADDED", "withdrawn", "thevoice", "sheknows", "thejudge",
            "thetruth", "weadded", "itviews", "wescott", "heworth", "andslope", "shouldflush",
            "teeing", "Teeing",
        ):
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive missing-space split on {safe!r}",
            )

        # #8 safety: 'teeing' is a real English verb and must never be rewritten
        ks_tee = string_to_keystrokes("teeing", "us")
        self.assertIsNone(self.det.suggest_minor_typo(ks_tee, "us"))
        self.assertIsNone(self.det.suggest_context_typo(string_to_keystrokes("to", "us"), ks_tee, "us"))
        self.assertIsNone(
            self.det.suggest_trigram_context_typo(
                string_to_keystrokes("used", "us"),
                string_to_keystrokes("to", "us"),
                ks_tee,
                "us",
            )
        )

    def test_report9_hebrew_long_internal_graze_optimizatzia_and_safety(self) -> None:
        """Report #9 (Dec 9 19:23): 10+ char OOV Hebrew loanword/compound deep-internal
        distinct adjacent-key graze ('אופטעימיזציה' -> 'אופטימיזציה', cur_lm=-3.07,
        best_lm=-2.48, Δlm=+0.59, z=3.30), while protecting ambiguous 'עובודות'
        ('עבודות' z=4.84 vs 'עובדות' z=4.56) and suffixed/attested Hebrew words
        ('הרפובליקניתך', 'הסתייגותך', 'דמוגראפיים')."""
        res = self.det.suggest_minor_typo(string_to_keystrokes("אופטעימיזציה", "il"), "il")
        self.assertIsNotNone(res)
        self.assertEqual(res.kind, "insert")
        self.assertEqual(res.to_text, "אופטימיזציה")

        for safe_he in ("עובודות", "הרפובליקניתך", "הסתייגותך", "דמוגראפיים", "אופטימיזציה", "עבודות"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_he, "il"), "il"),
                f"False positive Hebrew typo fix on {safe_he!r}",
            )

    def test_report2_hebrew_internal_sofit_adj_sub_and_safety(self) -> None:
        """Report #2 (Dec 9 19:34): 5+ char OOV Hebrew single strictly-internal impossible sofit
        adjacent-key substitution ('להםיץ' -> 'להפיץ', 'להיןת' -> 'להיות', 'במקןם' -> 'במקום',
        'המשףט' -> 'המשפט', 'לראןת' -> 'לראות'), while protecting wrong-sofit medial->sofit
        typos ('פעיםות', 'טלםון', 'לכיןון'), ambiguous adjacent-key/DL=1 rivals ('באוךן',
        'עבןדה'), missing-space pairs & mid-word pauses ('שלוםלך', 'איןלי', 'שלוםלב', 'סוףסוף'),
        English words mapped to IL ('נשןחו', 'אוךכם', 'שמעךם'), and leading-sofit tokens."""
        for typed_he, exp_he in [
            ("להםיץ", "להפיץ"),
            ("להיןת", "להיות"),
            ("במקןם", "במקום"),
            ("המשףט", "המשפט"),
            ("לראןת", "לראות"),
            ("(להםיץ)", "(להפיץ)"),
            ("להםיץ.", "להפיץ."),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed_he, "il"), "il")
            self.assertIsNotNone(res, f"Expected Hebrew internal-sofit sub fix for {typed_he!r}")
            self.assertEqual(res.kind, "sub")
            self.assertEqual(res.to_text, exp_he)

        for safe_he in (
            "פעיםות",
            "טלםון",
            "לכיןון",
            "באוךן",
            "עבןדה",
            "שלוםלך",
            "איןלי",
            "שלוםלב",
            "סוףסוף",
            "נשןחו",
            "אוךכם",
            "שמעךם",
            "ןיא",
            "ךיא",
            "םתוא",
            "ןיידע",
            "להפיץ",
            "להריץ",
            "להציץ",
            "להאיץ",
            "נראה",
            "סבבה",
            "אפשר",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_he, "il"), "il"),
                f"False positive Hebrew internal-sofit sub on {safe_he!r}",
            )

    def test_report3_contraction_apostrophe_bracket_graze_and_safety(self) -> None:
        """Report #3 (Dec 9 19:44): right-pinky '[' grazed immediately after "'" in an English
        contraction/possessive ("can'[t" -> "can't", "don'[t" -> "don't", "it'[s" -> "it's",
        "I'[m" -> "I'm", "Can'[t" -> "Can't"). Protects Python/JS dict indexing ("can['t",
        "it['s", "i['m", "user['s", "p['s"), closed brackets ("can'[t]", "p[i]"), quoted
        strings ("'can'[t]", "'can'[t", open_single_quote=True), ALL-CAPS/mixed-case
        ("CAN'[T", "Can'[T", "I'[M"), and low-freq/code tokens ("a'[s", "foo'[bar")."""
        for typed_cb, exp_cb in [
            ("can'[t", "can't"),
            ("Can'[t", "Can't"),
            ("can'[t,", "can't,"),
            ("can'[t.", "can't."),
            ("(can'[t", "(can't"),
            ("don'[t", "don't"),
            ("Don'[t", "Don't"),
            ("won'[t", "won't"),
            ("didn'[t", "didn't"),
            ("doesn'[t", "doesn't"),
            ("isn'[t", "isn't"),
            ("let'[s", "let's"),
            ("it'[s", "it's"),
            ("It'[s", "It's"),
            ("that'[s", "that's"),
            ("I'[m", "I'm"),
            ("you'[re", "you're"),
            ("we'[ve", "we've"),
            ("i'[ll", "i'll"),
        ]:
            res_cb = self.det.suggest_minor_typo(string_to_keystrokes(typed_cb, "us"), "us")
            self.assertIsNotNone(res_cb, f"Expected contraction '[' graze fix for {typed_cb!r}")
            self.assertEqual(res_cb.kind, "insert")
            self.assertEqual(res_cb.to_text, exp_cb)

        for safe_cb, osq in [
            ("can['t", False),
            ("it['s", False),
            ("i['m", False),
            ("don['t", False),
            ("user['s", False),
            ("let['s", False),
            ("we['re", False),
            ("p['s", False),
            ("p[i]", False),
            ("p[a]", False),
            ("arr[i]", False),
            ("can'[t]", False),
            ("'can'[t]", False),
            ("'can'[t", False),
            ("'it'[s]", False),
            ("can'[t'", False),
            ("'can'[t'", False),
            ("can'[t", True),
            ("it'[s", True),
            ("don'[t", True),
            ("CAN'[T", False),
            ("Can'[T", False),
            ("I'[M", False),
            ("DON'[T", False),
            ("a'[s", False),
            ("x'[y", False),
            ("foo'[bar", False),
            ("d'[t", False),
            ("can't", False),
            ("don't", False),
            ("it's", False),
            ("I'm", False),
            ("let's", False),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_cb, "us"), "us", open_single_quote=osq
                ),
                f"False positive contraction '[' graze fix on {safe_cb!r} (open_single_quote={osq})",
            )

    def test_report4_il_to_us_internal_sofit_swap_and_safety(self) -> None:
        """Report #4 (Dec 9 19:52): 6+ char lowercase English 1-swap typo typed while stuck
        in Hebrew with an impossible strictly-internal Hebrew sofit ('פרצםפא' -> 'prmopt' for
        'prompt', 'פרםפצא' -> 'propmt', 'פםרגובא' -> 'porduct', 'פםרחקבא' -> 'porject',
        'דיםךוג' -> 'sholud', 'דרקהןבק' -> 'srevice') switches IL->US cleanly in both
        detect_prefix() and detect() (keeping exact user keystrokes so English names/words
        are never corrupted mid-word). Protects Hebrew words, Hebrew missing-space pairs,
        Hebrew sofit typos, Title/UPPER case, and short (<6 char) tokens."""
        for us_swap in (
            "prmopt",
            "propmt",
            "promtp",
            "porduct",
            "porject",
            "wroking",
            "sholud",
            "improt",
            "exprot",
            "srevice",
            "sesison",
        ):
            ks = string_to_keystrokes(us_swap, "us")
            for ctx in (0, 2):
                dp = self.det.detect_prefix(ks, "il", ["us", "il"], context_words=ctx)
                self.assertIsNotNone(dp, f"Expected mid-word IL->US switch for {us_swap!r} (ctx={ctx})")
                self.assertEqual(dp.to_layout, "us")
                self.assertEqual(dp.to_text, us_swap)
                self.assertIsNone(dp.replay_keys)

                dt = self.det.detect(ks, "il", ["us", "il"], context_words=ctx)
                self.assertIsNotNone(dt, f"Expected boundary IL->US switch for {us_swap!r} (ctx={ctx})")
                self.assertEqual(dt.to_layout, "us")
                self.assertEqual(dt.to_text, us_swap)

        # Safety: Hebrew missing-space pairs, Hebrew sofit typos, real Hebrew words,
        # short (<6 char) tokens, and Title/UPPER variants must NOT trigger IL->US switch.
        for safe_he in (
            "שלוםלך",
            "בןאדם",
            "אםאתה",
            "שלוםלכם",
            "להםיץ",
            "הםפרד",
            "פעיםות",
            "באוךן",
            "עבןדה",
            "פרםיקט",
            "רןבלין",
            "מתקןם",
            "המשףט",
            "פרצם",
            "פרצםפ",
        ):
            ks = string_to_keystrokes(safe_he, "il")
            self.assertIsNone(
                self.det.detect_prefix(ks, "il", ["us", "il"]),
                f"False positive mid-word IL->US switch on Hebrew {safe_he!r}",
            )
            self.assertIsNone(
                self.det.detect(ks, "il", ["us", "il"]),
                f"False positive boundary IL->US switch on Hebrew {safe_he!r}",
            )

        # TitleCase / UPPERCASE US swap typed in IL (Shift held) stays untouched
        for safe_us in ("Prmopt", "PRMOPT", "Porduct", "PORDUCT"):
            ks = string_to_keystrokes(safe_us, "us")
            self.assertIsNone(
                self.det.detect_prefix(ks, "il", ["us", "il"]),
                f"False positive mid-word switch on cased {safe_us!r}",
            )

    def test_reports5_to_7_itts_contraction_link_top_it_and_tewx_safety(self) -> None:
        """Reports #5-#7 (Dec 9 20:36):
        - #5: strictly lowercase doubled-letter stem in top-tier `'s` contractions
          (`itt's` -> `it's`, `iit's` -> `it's`, `whatt's` -> `what's`, `shhe's` -> `she's`,
          `llet's` -> `let's`, `heere's` -> `here's`, `wwho's` -> `who's`), while protecting
          Title/UPPER (`Itt's`, `ITT's`, `Iit's`, `IIT's`), surnames (`hee's`, `shee's`,
          `lett's`, `leet's`, `herre's`, `whoo's`), and possessives (`uri's`, `hat's`).
        - #6 safety: 4-char multi-edit `tewx` stays untouched (competes with `tex`, `test`, `two`).
        - #7: trigram `<to-verb/adj> top <it|them|him|me>` -> `<prev> to <pronoun>`
          (`link top it` -> `to it`, `link top it.` -> `to it.`, `reply top me` -> `to me`),
          while protecting `can top it`, `to top it off`, `link top items`, `link top us`,
          `link Top it`, and `link, top it`."""
        for typed_c, exp_c in [
            ("itt's", "it's"),
            ("iit's", "it's"),
            ("whatt's", "what's"),
            ("thatt's", "that's"),
            ("shhe's", "she's"),
            ("llet's", "let's"),
            ("heere's", "here's"),
            ("wwho's", "who's"),
        ]:
            rc = self.det.suggest_minor_typo(string_to_keystrokes(typed_c, "us"), "us")
            self.assertIsNotNone(rc, f"Expected contraction repeat fix for {typed_c!r}")
            self.assertEqual(rc.to_text, exp_c)

        for safe_c in (
            "Itt's", "ITT's", "Iit's", "IIT's", "Whatt's",
            "hee's", "shee's", "lett's", "leet's", "herre's", "whoo's",
            "it's", "uri's", "hat's", "tewx",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_c, "us"), "us"),
                f"False positive minor typo on {safe_c!r}",
            )

        for a, b, c, exp_t in [
            ("link", "top", "it", "to it"),
            ("link", "top", "it.", "to it."),
            ("link", "top", "them", "to them"),
            ("reply", "top", "me", "to me"),
            ("refer", "top", "him", "to him"),
            ("similar", "top", "it", "to it"),
            ("according", "top", "them", "to them"),
        ]:
            rt = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(a, "us"),
                string_to_keystrokes(b, "us"),
                string_to_keystrokes(c, "us"),
                "us",
            )
            self.assertIsNotNone(rt, f"Expected top->to trigram fix on {(a, b, c)!r}")
            self.assertEqual(rt[0].to_text, exp_t)
            self.assertEqual(rt[1], 1)

        for a, b, c in [
            ("can", "top", "it"),
            ("will", "top", "it"),
            ("to", "top", "it"),
            ("and", "top", "it"),
            ("never", "top", "it"),
            ("go", "top", "it"),
            ("come", "top", "it"),
            ("link", "top", "items"),
            ("link", "top", "results"),
            ("link", "top", "bar"),
            ("link", "top", "us"),
            ("link", "Top", "it"),
            ("link", "TOP", "it"),
            ("link,", "top", "it"),
            ("link", "top", "It"),
            ("link", "top", "IT"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(a, "us"),
                    string_to_keystrokes(b, "us"),
                    string_to_keystrokes(c, "us"),
                    "us",
                ),
                f"False positive top->to trigram on {(a, b, c)!r}",
            )

    def test_hebrew_et_takpidu_context_and_leading_sofit_sub(self) -> None:
        """Reports #1-#2 (Dec 9 21:09):
        - #1: Hebrew lookbehind context disambiguation '<את|במסגרת|...> תקפידו' -> 'תפקידו'
          (adjacent swap of 'תפקידו' colliding with 2nd-pl verb 'תקפידו'), while protecting
          standalone 'תקפידו', 'אתם/אתן/רק/לא/אל/על/אם/בבקשה/ואת תקפידו', punctuated 'את, תקפידו',
          and valid f.sg. 'את תקפידי'.
        - #2: 5+ char Hebrew leading-sofit adjacent-key substitution ('ץפקידו' -> 'תפקידו',
          'ץוכנית' -> 'תוכנית', 'ץוצאות' -> 'תוצאות', 'ףעילות' -> 'פעילות', 'ףרויקט' -> 'פרויקט'),
          while protecting wrong-sofit medial typos ('ץמיד', 'ךתובת', 'םשחקים', 'םשימה'),
          deletion rivals ('ץפקיד' vs 'פקיד', 'ץקופה' vs 'קופה'), missing-space pairs ('שלוםלך'),
          and English words/dotfiles typed while stuck in Hebrew."""
        for prev_he in ("את", "במסגרת", "מתוקף", "בתום", "במהלך", "בזכות", "בעקבות", "בגלל", "סיום", "מילוי"):
            rc = self.det.suggest_context_typo(
                string_to_keystrokes(prev_he, "il"),
                string_to_keystrokes("תקפידו", "il"),
                "il",
            )
            self.assertIsNotNone(rc, f"Expected context fix for {prev_he!r} 'תקפידו'")
            self.assertEqual(rc[0].to_text, "תפקידו")
            self.assertFalse(rc[1])

        rc_dot = self.det.suggest_context_typo(
            string_to_keystrokes("את", "il"),
            string_to_keystrokes("תקפידו.", "il"),
            "il",
        )
        self.assertIsNotNone(rc_dot)
        self.assertEqual(rc_dot[0].to_text, "תפקידו.")

        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("תקפידו", "il"), "il"))
        for safe_prev in ("אתם", "אתן", "רק", "לא", "אל", "על", "אם", "בבקשה", "ואת", "את,", "את."):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(safe_prev, "il"),
                    string_to_keystrokes("תקפידו", "il"),
                    "il",
                ),
                f"False positive context fix for {safe_prev!r} 'תקפידו'",
            )
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("את", "il"),
                string_to_keystrokes("תקפידי", "il"),
                "il",
            ),
            "Valid f.sg. 'את תקפידי' must stay untouched",
        )

        for typed_il, exp_il in [
            ("ץפקידו", "תפקידו"),
            ("ץפקידו.", "תפקידו."),
            ("ץוכנית", "תוכנית"),
            ("ץוצאות", "תוצאות"),
            ("ץקשורת", "תקשורת"),
            ("ףעילות", "פעילות"),
            ("ףרויקט", "פרויקט"),
            ("ףתרון", "פתרון"),
            ("להםיץ", "להפיץ"),
        ]:
            rs = self.det.suggest_minor_typo(string_to_keystrokes(typed_il, "il"), "il")
            self.assertIsNotNone(rs, f"Expected Hebrew sofit sub fix for {typed_il!r}")
            self.assertEqual(rs.to_text, exp_il)

        for safe_il in ("ץמיד", "ךתובת", "םשחקים", "םשימה", "ץפקיד", "ץקופה", "ץמונה", "שלוםלך", "פעיםות"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_il, "il"), "il"),
                f"False positive Hebrew sofit sub on {safe_il!r}",
            )

        # English words & dotfiles typed while stuck in IL layout must never become Hebrew typos
        for us_tok in (".config", ".bashrc", ".gitignore", ".json", "open", "input", "linux"):
            ks_us = string_to_keystrokes(us_tok, "us")
            self.assertIsNone(
                self.det.suggest_minor_typo(ks_us, "il"),
                f"False positive Hebrew typo on US token {us_tok!r} typed in IL",
            )

    def test_report1_hebrew_trigram_lash_to_shel_and_safety(self) -> None:
        """Report #1 (Dec 9 21:34): Hebrew trigram '<institutional/abstract noun> לש <possessor>'
        -> '<prev> של <possessor>' ('איך קוראים לסיעה לש בנט' -> 'איך קוראים לסיעה של בנט'),
        while protecting standalone 'לש', 2-word windows, verb 'לש' ("kneads"), surnames/brands
        (Lasch/Lesch/Lush/Lash), verb/adverb homographs, punctuation/geresh/quotes, and
        pronoun/existential/copula predicates."""
        positives = [
            ("לסיעה", "לש", "בנט", "של בנט"),
            ("(לסיעה", "לש", "בנט", "של בנט"),
            ("לסיעה", "לש", "בנט.", "של בנט."),
            ("למפלגה", "לש", "לפיד", "של לפיד"),
            ("המפלגה", "לש", "בנט", "של בנט"),
            ("מפלגה", "לש", "גנץ", "של גנץ"),
            ("הממשלה", "לש", "נתניהו", "של נתניהו"),
            ("לממשלה", "לש", "בנט", "של בנט"),
            ("לקואליציה", "לש", "נתניהו", "של נתניהו"),
            ("האופוזיציה", "לש", "ישראל", "של ישראל"),
            ("המדיניות", "לש", "הממשלה", "של הממשלה"),
            ("ההחלטה", "לש", "הממשלה", "של הממשלה"),
            ("ההצעה", "לש", "בנט", "של בנט"),
            ("הקבינט", "לש", "המלחמה", "של המלחמה"),
        ]
        for w0, w1, w2, expected in positives:
            res = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(w0, "il"),
                string_to_keystrokes(w1, "il"),
                string_to_keystrokes(w2, "il"),
                "il",
            )
            self.assertIsNotNone(res, f"Expected trigram fix for {w0!r} {w1!r} {w2!r}")
            self.assertEqual(res[0].to_text, expected)
            self.assertEqual(res[1], 1)

        # Standalone and 2-word windows stay untouched
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("לש", "il"), "il"))
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("לסיעה", "il"),
                string_to_keystrokes("לש", "il"),
                "il",
            )
        )
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("לש", "il"),
                string_to_keystrokes("בנט", "il"),
                "il",
            )
        )

        # Negative safety cases
        negatives = [
            # Verb 'לש' ("kneads/kneaded")
            ("הוא", "לש", "את"),
            ("הוא", "לש", "בצק"),
            ("אני", "לש", "בצק"),
            ("האופה", "לש", "בצק"),
            ("למחרת", "לש", "האופה"),
            ("לפעמים", "לש", "בצק"),
            ("למשפחה", "לש", "אבא"),
            ("ליאור", "לש", "בצק"),
            # Verb/adverb homographs excluded from prev2
            ("הסיעה", "לש", "בנט"),
            ("סיעה", "לש", "בנט"),
            ("מסיעה", "לש", "בנט"),
            ("בממשלה", "לש", "בנט"),
            ("בוועדה", "לש", "בנט"),
            ("בתגובה", "לש", "בנט"),
            # Surname / syndrome / brand / loanword
            ("כריסטופר", "לש", "כתב"),
            ("תסמונת", "לש", "ניהן"),
            ("לתסמונת", "לש", "ניהן"),
            ("לטיפול", "לש", "ליפט"),
            ("לחנות", "לש", "יש"),
            ("לחברה", "לש", "יש"),
            ("ללהקה", "לש", "יש"),
            # Punctuation, geresh, quotes, hyphens
            ("לסיעה,", "לש", "בנט"),
            ("לסיעה)", "לש", "בנט"),
            ("לסיעה", "לש.", "בנט"),
            ("לסיעה", "לש'", "בנט"),
            ("לסיעה", 'לש"', "בנט"),
            ("לסיעה", "לש", '"בנט"'),
            ("לסיעה", "לש", "בנט-לפיד"),
            # Excluded predicates / pronouns / kneading / self / target
            ("לסיעה", "לש", "יש"),
            ("לסיעה", "לש", "אין"),
            ("לסיעה", "לש", "היא"),
            ("לסיעה", "לש", "הוא"),
            ("לסיעה", "לש", "את"),
            ("לסיעה", "לש", "בצק"),
            ("לסיעה", "לש", "ניהן"),
            ("לסיעה", "לש", "לש"),
            ("לסיעה", "לש", "של"),
            # OOV w2
            ("לסיעה", "לש", "זקגכד"),
        ]
        for w0, w1, w2 in negatives:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0, "il"),
                    string_to_keystrokes(w1, "il"),
                    string_to_keystrokes(w2, "il"),
                    "il",
                ),
                f"False positive trigram fix for {w0!r} {w1!r} {w2!r}",
            )

        # ignore_words respected
        orig_ignore = self.det.ignore_words
        try:
            for ig in ("לש", "של", "לסיעה", "בנט"):
                self.det.ignore_words = {ig}
                self.assertIsNone(
                    self.det.suggest_trigram_context_typo(
                        string_to_keystrokes("לסיעה", "il"),
                        string_to_keystrokes("לש", "il"),
                        string_to_keystrokes("בנט", "il"),
                        "il",
                    ),
                    f"ignore_words={ig!r} did not suppress trigram fix",
                )
        finally:
            self.det.ignore_words = orig_ignore

    def test_report1_pxiel_5char_severe_cross_hand_mash_swap_and_safety(self) -> None:
        """Report #1 (Dec 9): severely un-English (cur_lm <= -3.50) 5-char lowercase OOV
        hardware-proven cross-hand rollover swap into medium-frequency targets (z >= 3.6,
        Δlm >= +0.70, best_lm >= -2.90, zero DL=1 rivals; e.g. 'pxiel' with 10ms x+i overlap
        -> 'pixel'). Must abstain without matching mash_pairs, on same-hand pairs, on
        Title/UPPER/camelCase/code tokens, on DL=1 rival cases, and on real words/names."""
        for typed_5, pairs_5, exp_5 in [
            ("pxiel", ((1, 2),), "pixel"),
            ("pxiel,", ((1, 2),), "pixel,"),
            ("(pxiel)", ((2, 3),), "(pixel)"),
            ("cirsp", ((1, 2),), "crisp"),
            ("ivrus", ((0, 1),), "virus"),
            ("ruelr", ((2, 3),), "ruler"),
            ("cbuic", ((1, 2),), "cubic"),
        ]:
            res_5 = self.det.suggest_minor_typo(
                string_to_keystrokes(typed_5, "us"), "us", mash_pairs=pairs_5
            )
            self.assertIsNotNone(res_5, f"Expected 5-char severe cross-hand mash swap for {typed_5!r}")
            self.assertEqual(res_5.kind, "swap")
            self.assertEqual(res_5.to_text, exp_5)

        for typed_5n, pairs_5n in [
            ("pxiel", None),
            ("pxiel", ((0, 1),)),
            ("pxiel", ((2, 3),)),
            ("pxiel", ((3, 4),)),
            ("cirsp", None),
            ("ivrus", None),
            ("Pxiel", ((1, 2),)),
            ("PXIEL", ((1, 2),)),
            ("pxIel", ((1, 2),)),
            ("pxiel_1", ((1, 2),)),
            ("pxiel2", ((1, 2),)),
            ("pxi", ((1, 2),)),
            # Same-hand pairs must abstain even with matching mash_pairs
            ("feilx", ((2, 3),)),
            ("setpu", ((3, 4),)),
            # DL=1 English rival within 1.0 Zipf must abstain
            ("dxion", ((1, 2),)),
            ("eprez", ((0, 1),)),
            # Real words & transliterated names stay untouched
            ("pixel", ((1, 2),)),
            ("ginat", ((2, 3),)),
            ("valev", ((3, 4),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(typed_5n, "us"), "us", mash_pairs=pairs_5n
                ),
                f"False positive 5-char severe mash swap on {typed_5n!r} (mash={pairs_5n})",
            )

    def test_report3_hebrew_ma_tshgidu_context_swap_and_safety(self) -> None:
        """Report #3 (Dec 9): OOV Hebrew leading swap 'תשגידו'/'תשגיד'/'תשגידי' after
        unpunctuated clause-introducing words ('מה תשגידו' -> 'שתגידו', 'מה תשגיד' -> 'שתגיד',
        'מה תשגידי' -> 'שתגידי'). Must abstain standalone, after punctuated prev words, after
        non-clause prev words (including 'איך'/'כמו'/'רוצה' before 'תשגיד'/'תשגידי'), on real
        nearby Hebrew words ('תגידו', 'תשמידו', 'תשגיחו', 'תשרצו', 'תשקפו', 'מצה'), and when
        in ignore_words."""
        for prev_he in (
            "מה", "איך", "מתי", "איפה", "כמה", "כמו",
            "לפני", "אחרי", "עד", "ברגע", "כדי", "רוצה",
        ):
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_he, "il"),
                string_to_keystrokes("תשגידו", "il"),
                "il",
            )
            self.assertIsNotNone(res, f"Expected context fix for '{prev_he} תשגידו'")
            typo, replaces_prev = res
            self.assertFalse(replaces_prev)
            self.assertEqual(typo.to_text, "שתגידו")

        # Trailing punctuation preserved
        for punct_w, exp_w in [("תשגידו.", "שתגידו."), ("תשגידו!", "שתגידו!")]:
            res_p = self.det.suggest_context_typo(
                string_to_keystrokes("מה", "il"),
                string_to_keystrokes(punct_w, "il"),
                "il",
            )
            self.assertIsNotNone(res_p, f"Expected punctuated context fix for 'מה {punct_w}'")
            self.assertEqual(res_p[0].to_text, exp_w)

        # Singular forms strictly gated on clause-only triggers
        for prev_sg in ("מה", "כדי", "ברגע"):
            for typed_sg, exp_sg in [("תשגיד", "שתגיד"), ("תשגידי", "שתגידי")]:
                res_sg = self.det.suggest_context_typo(
                    string_to_keystrokes(prev_sg, "il"),
                    string_to_keystrokes(typed_sg, "il"),
                    "il",
                )
                self.assertIsNotNone(res_sg, f"Expected context fix for '{prev_sg} {typed_sg}'")
                self.assertFalse(res_sg[1])
                self.assertEqual(res_sg[0].to_text, exp_sg)

        # Standalone forms stay untouched by suggest_minor_typo
        for standalone in ("תשגידו", "תשגיד", "תשגידי", "תשרצו", "תשקפו", "מצה"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(standalone, "il"), "il"),
                f"Unexpected standalone minor typo fix on {standalone!r}",
            )

        # Negative safety cases: punctuated prev, unrelated prev, real nearby Hebrew words
        for w1_n, w2_n in [
            ("מה,", "תשגידו"),
            ("מה?", "תשגידו"),
            ("מה.", "תשגידו"),
            ("אתם", "תשגידו"),
            ("לא", "תשגידו"),
            ("של", "תשגידו"),
            ("איך", "תשגיד"),
            ("כמו", "תשגיד"),
            ("איך", "תשגידי"),
            ("מה", "תגידו"),
            ("מה", "שתגידו"),
            ("מה", "תשמידו"),
            ("מה", "תשגיחו"),
            ("מה", "תאגיד"),
            ("מה", "תשרצו"),
            ("מה", "תשקפו"),
            ("אכלתי", "מצה"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_n, "il"),
                    string_to_keystrokes(w2_n, "il"),
                    "il",
                ),
                f"False positive context fix for '{w1_n} {w2_n}'",
            )

        # ignore_words respected
        orig_ignore = self.det.ignore_words
        try:
            self.det.ignore_words = {"תשגידו"}
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes("מה", "il"),
                    string_to_keystrokes("תשגידו", "il"),
                    "il",
                )
            )
        finally:
            self.det.ignore_words = orig_ignore

    def test_hebrew_doubly_adjacent_consonant_graze_and_safety(self) -> None:
        """Report #6 (Dec 10 00:55): 6-8 char OOV Hebrew doubly-adjacent internal consonant
        graze ('מחצחיק' -> 'מצחיק' where ח[j] sits right between מ[n] and צ[m], plus
        'נמחצאת' -> 'נמצאת', 'מוקגדם' -> 'מוקדם', 'במעכרכת' -> 'במערכת', 'בעבגרית' -> 'בעברית',
        'המרגכז' -> 'המרכז', 'הרעיוחן' -> 'הרעיון'), while protecting Hebrew binyan morphology
        ('הוטרגת', 'הוטרדת', 'הוחלפת', 'הוטבעת', 'הזדקנה'), loanwords ('דוקטוראט', 'דמוקראטי'),
        Hebrew missing-space pairs ('כוחלכם', 'מגיעכה', 'ידועכה', 'עליוחן', 'בשבילחי'),
        and vowel insertions ('מיחלקת', 'מיחלוקת', 'מפחויד')."""
        for typed_il, exp_il in [
            ("מחצחיק", "מצחיק"),
            ("מחצחיק.", "מצחיק."),
            ("נמחצאת", "נמצאת"),
            ("מוקגדם", "מוקדם"),
            ("במעכרכת", "במערכת"),
            ("בעבגרית", "בעברית"),
            ("המרגכז", "המרכז"),
            ("הרעיוחן", "הרעיון"),
            ("בתחיחלת", "בתחילת"),
            ("התחיחל", "התחיל"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed_il, "il"), "il")
            self.assertIsNotNone(res, f"Expected doubly-adjacent IL fix for {typed_il!r}")
            self.assertEqual(res.kind, "insert")
            self.assertEqual(res.to_text, exp_il)

        for safe_il in (
            "הוטרגת", "הוטרדת", "הוחלפת", "הוטבעת", "הזדקנה", "דוקטוראט", "דמוקראטי",
            "כוחלכם", "מגיעכה", "ידועכה", "עליוחן", "בשבילחי",
            "מיחלקת", "מיחלוקת", "מפחויד",
            "מצחיק", "נמצאת", "מוקדם",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_il, "il"), "il"),
                f"False positive doubly-adjacent IL fix on {safe_il!r}",
            )

    def test_report1_latin_abbr_wg_and_7char_attested_swap_and_safety(self) -> None:
        """Report #1 (Dec 10 04:06):
        1) Adjacent-key 'w' for 'e' in lowercase 'e.g.' after prose punctuation or '('
           ('cases, w.g.' -> 'cases, e.g.', 'options: w.g.' -> 'options: e.g.',
           'items; w.g.' -> 'items; e.g.', 'projects (w.g.' -> 'projects (e.g.',
           'cases, w.g.,' -> 'cases, e.g.,'), while protecting initials ('W.G.', 'W.g.'),
           HVAC/engineering/jewelry units ('in. w.g.', 'inches w.g.', 'mm w.g.', '18 w.g.',
           '14k w.g.', 'pressure (w.g.)'), code attribute access ('w.g', 'set w.g.',
           'w.f, w.g.', 'a, b, w.g.'), and standalone 'w.g.'.
        2) Lowercase 7+ char low-Zipf attested adjacent-swap typos ('certian' -> 'certain',
           'certianly' -> 'certainly', 'reserach' -> 'research', 'buidling' -> 'building',
           'firends' -> 'friends', 'striaght' -> 'straight', 'invloved' -> 'involved'),
           while protecting Title/UPPER variants ('Certian', 'CERTIAN') and ambiguous-rival
           tokens ('countires', 'borther', 'realted')."""
        # 1) Positive prose lookbehind cases for 'w.g.' -> 'e.g.'
        for w1, w2, expected in [
            ("cases,", "w.g.", "e.g."),
            ("projects,", "w.g.,", "e.g.,"),
            ("options:", "w.g.", "e.g."),
            ("items;", "w.g.", "e.g."),
            ("projects", "(w.g.", "(e.g."),
            ("projects", "(w.g.,", "(e.g.,"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(w1, "us"),
                string_to_keystrokes(w2, "us"),
                "us",
            )
            self.assertIsNotNone(res, f"Expected latin-abbr-wg fix for '{w1} {w2}'")
            self.assertFalse(res[1])
            self.assertEqual(res[0].to_text, expected)

        # Standalone 'w.g.' must stay untouched by suggest_minor_typo
        for standalone in ("w.g.", "w.g.,", "(w.g.", "W.G.", "W.g.", "w.g"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(standalone, "us"), "us"),
                f"Unexpected standalone minor typo fix on {standalone!r}",
            )

        # Negative safety cases for 'w.g.' (initials, units, code, closing paren, non-w.g.)
        for w1_n, w2_n in [
            ("cases,", "W.G."),
            ("cases,", "W.g."),
            ("cases,", "w.G."),
            ("cases,", "w.g"),
            ("cases,", "w.g.."),
            ("cases,", "w.g,"),
            ("projects", "(w.g.)"),
            ("pressure", "(w.g.)"),
            ("in.", "w.g."),
            ("in.", "(w.g."),
            ("inches", "w.g."),
            ("mm", "w.g."),
            ("18", "w.g."),
            ("14k", "w.g."),
            ("set", "w.g."),
            ("equals", "w.g."),
            ("return", "w.g."),
            ("return", "(w.g."),
            ("w.f,", "w.g."),
            ("b,", "w.g."),
            ("foo_bar,", "w.g."),
            ("item1,", "w.g."),
            ("cases,", "s.g."),
            ("cases,", "e.t."),
            ("cases,", "e.v."),
            ("cases,", "i.d."),
            ("cases,", "e.g."),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_n, "us"),
                    string_to_keystrokes(w2_n, "us"),
                    "us",
                ),
                f"False positive context fix for '{w1_n} {w2_n}'",
            )

        # ignore_words respected for 'w.g.'
        orig_ignore = self.det.ignore_words
        try:
            self.det.ignore_words = {"w.g."}
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes("cases,", "us"),
                    string_to_keystrokes("w.g.", "us"),
                    "us",
                )
            )
        finally:
            self.det.ignore_words = orig_ignore

        # 2) Positive cases for 7+ char lowercase attested swap typos
        for typed_w, exp_w in [
            ("certian", "certain"),
            ("certian,", "certain,"),
            ("certianly", "certainly"),
            ("reserach", "research"),
            ("buidling", "building"),
            ("firends", "friends"),
            ("striaght", "straight"),
            ("invloved", "involved"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed_w, "us"), "us")
            self.assertIsNotNone(res, f"Expected 7+ char swap fix for {typed_w!r}")
            self.assertEqual(res.kind, "swap")
            self.assertEqual(res.to_text, exp_w)

        # Negative safety cases: Title/UPPER surnames, real words, and smooth/ambiguous tokens
        for safe_w in (
            "Certian", "CERTIAN", "Reserach", "Firends", "Russain",
            "certain", "tertian", "martian", "persian", "christian",
            "countires", "borther", "realted",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_w, "us"), "us"),
                f"False positive 7+ char swap fix on {safe_w!r}",
            )

    def test_report2_5char_oov_internal_omit_unque_and_safety(self) -> None:
        """Report #2 (Dec 10 04:06): 5-char lowercase OOV internal-omission typos into
        unambiguous 6-char English words just below the 4.80 bar ('unque' -> 'unique',
        'deide' -> 'decide', 'usful' -> 'useful', 'lbour' -> 'labour'), while protecting
        Title/UPPER variants, filenames/code identifiers, '-s' plurals of attested 4-char
        stems ('awads'), real OOV dict/tech/proper tokens ('deice', 'wrier', 'stdio',
        'vitim'), nearby real words, and ambiguous DL=1 rival tokens."""
        for typed_w, exp_w in [
            ("unque", "unique"),
            ("unque,", "unique,"),
            ("unque.", "unique."),
            ("(unque)", "(unique)"),
            ("deide", "decide"),
            ("usful", "useful"),
            ("lbour", "labour"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed_w, "us"), "us")
            self.assertIsNotNone(res, f"Expected 5-char OOV internal omit fix for {typed_w!r}")
            self.assertEqual(res.kind, "omit")
            self.assertEqual(res.to_text, exp_w)

        for safe_w in (
            "Unque", "UNQUE", "Deide", "DEIDE", "Usful", "USFUL", "Lbour", "LBOUR",
            "unque.py", "unque_id", "unque2", "my_unque",
            "awads", "deice", "wrier", "stdio", "vitim",
            "unique", "undue", "deque",
            "buing", "chrit", "hoest", "huses", "houss",
            "joind", "movis", "offes", "piecs", "powes", "tward", "vieos",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_w, "us"), "us"),
                f"False positive 5-char OOV omit fix on {safe_w!r}",
            )

        orig_ignore = self.det.ignore_words
        try:
            self.det.ignore_words = {"unque"}
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes("unque", "us"), "us")
            )
        finally:
            self.det.ignore_words = orig_ignore

    def test_en_an_emila_context_typo_and_safety(self) -> None:
        """Report #1 (Dec 10 04:27): context disambiguation for lowercase 'emila' -> 'email'
        (3-char cyclic rollover 'ail' -> 'ila') after unambiguous email determiners/modifiers
        ('an', 'via', 'unread', 'incoming', 'confirmation', 'verification', 'notification',
        'spam', 'phishing', 'forwarded'), preserving outer punctuation ('emila:' -> 'email:').
        Protects standalone 'emila', Title-Case/UPPER 'Emila'/'EMILA', punctuated prev
        ('an, emila', 'an. emila'), name contexts ('hi/dear/from/to/by/my emila'), and
        DL=1 neighbors ('emilia', 'emily', 'emil')."""
        for prev_w in (
            "an", "An", "via", "unread", "incoming", "confirmation",
            "verification", "notification", "spam", "phishing", "forwarded",
        ):
            for cur_w, exp in [("emila", "email"), ("emila:", "email:"), ("emila.", "email.")]:
                rc = self.det.suggest_context_typo(
                    string_to_keystrokes(prev_w, "us"),
                    string_to_keystrokes(cur_w, "us"),
                    "us",
                )
                self.assertIsNotNone(rc, f"Expected context fix for '{prev_w} {cur_w}'")
                self.assertEqual(rc[0].to_text, exp)
                self.assertFalse(rc[1])

        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("emila", "us"), "us"))
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("emila:", "us"), "us"))

        for prev_w, cur_w in [
            ("an", "Emila"),
            ("an", "EMILA"),
            ("an", "Emila:"),
            ("an,", "emila"),
            ("an.", "emila"),
            ("an:", "emila"),
            ("hi", "emila"),
            ("dear", "emila"),
            ("from", "emila"),
            ("to", "emila"),
            ("by", "emila"),
            ("my", "emila"),
            ("an", "emilia"),
            ("an", "emily"),
            ("an", "emil"),
            ("an", "email"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_w, "us"),
                    string_to_keystrokes(cur_w, "us"),
                    "us",
                ),
                f"False positive context fix for '{prev_w} {cur_w}'",
            )

        orig_ignore = self.det.ignore_words
        try:
            self.det.ignore_words = {"emila"}
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes("an", "us"),
                    string_to_keystrokes("emila:", "us"),
                    "us",
                )
            )
        finally:
            self.det.ignore_words = orig_ignore

    def test_en_long_doubled_stray_swap_usbortiidnate_and_safety(self) -> None:
        """Report #1 (Dec 10 04:39): 12..20 char lowercase OOV English doubled+stray internal
        deletion + disjoint adjacent-swap anagram fallback ('usbortiidnate' -> 'subordinate':
        leading 'us'->'su' swap, internal doubled 'ii'->'i', stray internal 't', and 'id'->'di'
        swap), preserving outer punctuation. Protects TitleCase/UPPERCASE, real/OOV dict and
        scientific words, nearby words, code identifiers, and ignore_words."""
        for typed, expected in [
            ("usbortiidnate", "subordinate"),
            ("usbortiidnate)", "subordinate)"),
            ("(usbortiidnate,", "(subordinate,"),
            ("usbortiidnate.", "subordinate."),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected edit4 fix for {typed!r}")
            self.assertEqual(res.to_text, expected)
            self.assertEqual(res.kind, "edit4")

        for safe in (
            "Usbortiidnate",
            "USBORTIIDNATE",
            "subordinate",
            "subordinates",
            "subordinated",
            "insubordinate",
            "deoxygenated",
            "reoccurring",
            "decussation",
            "apparelling",
            "gemmological",
            "environnement",
            "developpement",
            "ressentiment",
            "usbortiidnate_id",
            "usbortiidnate.py",
            "getsubordinate",
            "subordinate2",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive edit4 fix on {safe!r}",
            )

        orig_ignore = self.det.ignore_words
        try:
            self.det.ignore_words = {"usbortiidnate"}
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes("usbortiidnate", "us"), "us")
            )
        finally:
            self.det.ignore_words = orig_ignore

    def test_reports1_to_8_generalized_rules_and_safety(self) -> None:
        """Reports #1-#8 (Dec 10 04:55-05:50):
        - #1: 9+ char OOV echoed insertion ('publicicze)' -> 'publicize)')
        - #2: 2-swap OOV compound recovery ('autosiwthc' -> 'autoswitch', 'backgorudn' -> 'background')
        - #3a: trailing single '-' on strictly-OOV alphabetic word ('proceeses-' -> 'processes-')
        - #3b: hardware-mashed leading adjacent char ('hjudgement' with (0,1) mash -> 'judgement')
        - #4: shifted-double xxy<->xyy ('scrool,' -> 'scroll,', 'strret' -> 'street', 'shooping' -> 'shopping')
        - #6: hardware-chatter triple repeat ('willl' with (3,4) chatter -> 'will')
        - #8: Hebrew pre-'?' '<' graze ('לא<' + question_graze_lt -> 'לא')"""
        # #1: 9+ char echoed insertion
        for typed, exp in [("publicicze)", "publicize)"), ("publicicze", "publicize"), ("Publicicze", "Publicize")]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected echoed-insert fix for {typed!r}")
            self.assertEqual(res.to_text, exp)

        # #2: 2-swap compound recovery
        for typed, exp in [
            ("autosiwthc", "autoswitch"),
            ("backgorudn", "background"),
            ("wrokflwo", "workflow"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected compound 2-swap fix for {typed!r}")
            self.assertEqual(res.to_text, exp)
        for safe_c2 in ("Autosiwthc", "AUTOSIWTHC", "autoswitch", "background", "workflow"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_c2, "us"), "us"),
                f"False positive compound 2-swap on {safe_c2!r}",
            )

        # #3a: trailing single '-' on OOV alphabetic word
        res_hy = self.det.suggest_minor_typo(string_to_keystrokes("proceeses-", "us"), "us")
        self.assertIsNotNone(res_hy)
        self.assertEqual(res_hy.to_text, "processes-")
        for safe_hy in ("-proceeses-", "proceeses--", "processes-", "pseudo-", "micro-", "multi-", "foo-"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_hy, "us"), "us"),
                f"False positive trailing-hyphen fix on {safe_hy!r}",
            )

        # #3b: hardware-mashed leading adjacent char
        res_la = self.det.suggest_minor_typo(
            string_to_keystrokes("hjudgement", "us"), "us", mash_pairs=((0, 1),)
        )
        self.assertIsNotNone(res_la)
        self.assertEqual(res_la.to_text, "judgement")
        # Untimed, Title/UPPER, and C headers without mash must stay untouched
        for safe_la in ("hjudgement", "Hjudgement", "HJUDGEMENT", "fclose", "xdigit", "tgamma"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_la, "us"), "us"),
                f"False positive untimed leading-mash fix on {safe_la!r}",
            )

        # #4: shifted-double xxy <-> xyy
        for typed_sd, exp_sd in [
            ("scrool,", "scroll,"),
            ("scrool", "scroll"),
            ("strret", "street"),
            ("shooping", "shopping"),
        ]:
            res_sd = self.det.suggest_minor_typo(string_to_keystrokes(typed_sd, "us"), "us")
            self.assertIsNotNone(res_sd, f"Expected shifted-double fix for {typed_sd!r}")
            self.assertEqual(res_sd.to_text, exp_sd)
        for safe_sd in ("scroll", "school", "street", "shopping", "SCROOL", "scrool_y"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_sd, "us"), "us"),
                f"False positive shifted-double fix on {safe_sd!r}",
            )

        # #6: hardware-chatter triple repeat ('willl' with (3,4) chatter -> 'will')
        res_tr = self.det.suggest_minor_typo(
            string_to_keystrokes("willl", "us"), "us", mash_pairs=((3, 4),)
        )
        self.assertIsNotNone(res_tr)
        self.assertEqual(res_tr.to_text, "will")
        # Untimed deliberate elongations & acronyms stay untouched
        for safe_tr in ("willl", "welll", "soooo", "noooo", "ooops", "ifttt", "xlviii"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_tr, "us"), "us"),
                f"False positive untimed triple-repeat fix on {safe_tr!r}",
            )

        # #8: Hebrew pre-'?' '<' graze (strictly il-only)
        res_ql = self.det.suggest_minor_typo(
            string_to_keystrokes("לא<", "il"), "il", question_graze_lt=True
        )
        self.assertIsNotNone(res_ql)
        self.assertEqual(res_ql.to_text, "לא")
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("לא<", "il"), "il", question_graze_lt=False)
        )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("php<", "us"), "us", question_graze_lt=True)
        )

    def test_report1_hebrew_same_finger_mash_and_long_internal_sofit_deletion(self) -> None:
        """Report #1 (Dec 10 10:34):
        1) 6+ char OOV Hebrew physical simultaneous same-finger adjacent-key mash
           ('בקבטוצה' -> 'בקבוצה' with 5ms ט[y]+ו[u] mash, plus 'בתקטופה' -> 'בתקופה').
        2) 7+ char OOV Hebrew single strictly-internal impossible sofit adjacent-key insertion
           ('ההצטרפוןת' / 'ההצטרפוןת)' -> 'ההצטרפות' / 'ההצטרפות)', plus 'התארגנוןת' -> 'התארגנות').
        """
        # 1) Hebrew hardware same-finger adjacent-key mash
        for typed, mp, exp in [
            ("בקבטוצה", ((3, 4),), "בקבוצה"),
            ("(בקבטוצה)", ((4, 5),), "(בקבוצה)"),
            ("בשימטוש", ((4, 5),), "בשימוש"),
            ("בעבטודה", ((3, 4),), "בעבודה"),
        ]:
            res = self.det.suggest_minor_typo(
                string_to_keystrokes(typed, "il"), "il", mash_pairs=mp
            )
            self.assertIsNotNone(res, f"Expected IL same-finger mash fix for {typed!r}")
            self.assertEqual(res.to_text, exp)
            self.assertEqual(res.kind, "insert")

        # Safety: untimed 'בקבטוצה'/'בשימטוש'/'בעבטודה' (no hardware mash) and OOV passive
        # inflections / attested Hebrew words (even with mash_pairs) must stay untouched.
        for safe_untimed in ("בקבטוצה", "בשימטוש", "בעבטודה"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_untimed, "il"), "il"),
                f"False positive untimed IL insert on {safe_untimed!r}",
            )
        for safe_he, mp in [
            ("הוטרגת", ((1, 2),)),
            ("הוטרדת", ((1, 2),)),
            ("הוחלפת", ((1, 2),)),
            ("הוטבעת", ((1, 2),)),
            ("פרחחים", ((2, 3),)),
            ("אזוטרי", ((2, 3),)),
            ("להגשימם", ((5, 6),)),
            ("בקבוצה", ((2, 3),)),
            ("הציעל", ((2, 3),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_he, "il"), "il", mash_pairs=mp
                ),
                f"False positive IL mash fix on {safe_he!r}",
            )

        # 2) 7+ char Hebrew single strictly-internal impossible sofit adjacent-key insertion
        for typed_s, exp_s in [
            ("ההצטרפוןת", "ההצטרפות"),
            ("ההצטרפוןת)", "ההצטרפות)"),
            ("התארגנוןת", "התארגנות"),
        ]:
            res_s = self.det.suggest_minor_typo(string_to_keystrokes(typed_s, "il"), "il")
            self.assertIsNotNone(res_s, f"Expected IL internal-sofit deletion for {typed_s!r}")
            self.assertEqual(res_s.to_text, exp_s)
            self.assertEqual(res_s.kind, "insert")

        # Safety: missing-space pairs, mid-word pauses, wrong-sofit medial->sofit typos,
        # trailing sofits, and internal-sofit adjacent-key substitutions must not be mis-deleted.
        for safe_sofit in ("שלוםלך", "שלוםלב", "פעיםות", "הסתברותן", "הציעל", "ההצטרפות"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_sofit, "il"), "il"),
                f"False positive IL internal-sofit deletion on {safe_sofit!r}",
            )
        res_sub = self.det.suggest_minor_typo(string_to_keystrokes("להםיץ", "il"), "il")
        self.assertIsNotNone(res_sub)
        self.assertEqual(res_sub.to_text, "להפיץ")
        self.assertEqual(res_sub.kind, "sub")

    def test_report1_hebrew_webnoise_ctx_swap_and_safety(self) -> None:
        """Report #1 (Dec 10 11:52): Hebrew low-zipf web-noise single adjacent-swap recovery
        in Mode A ContextTypoResolver ('ליטרלי לא מוכן לעשות לכום' -> 'כלום', 'הוא אמר לי אשני' ->
        'שאני', 'זה אמור הליות' -> 'להיות', 'כל הנאשים' -> 'האנשים', 'המצב השתנה בעקובת' ->
        'בעקבות', 'אני לא יודע אזיה' -> 'איזה'). Protects standalone 'לכום', clause-punctuated
        boundaries, and rare real Hebrew words/names ('אמורת', 'שינם', 'היודים', 'צבורה', 'רושת',
        'ביעות', 'שעיתי', 'גרנל', 'הקמרים', 'בלסון', 'פעילתו', 'חסור', 'עיקב')."""
        for prev_he, typed_he, exp_he in [
            (["ליטרלי", "לא", "מוכן", "לעשות"], "לכום", "כלום"),
            (["לא", "עשיתי"], "לכום", "כלום"),
            (["לא", "קרה"], "לכום", "כלום"),
            (["הוא", "אמר", "לי"], "אשני", "שאני"),
            (["זה", "אמור"], "הליות", "להיות"),
            (["כל"], "הנאשים", "האנשים"),
            (["המצב", "השתנה"], "בעקובת", "בעקבות"),
            (["אני", "לא", "יודע"], "אזיה", "איזה"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_he[-1], "il"),
                string_to_keystrokes(typed_he, "il"),
                "il",
                prev_context_words=tuple(prev_he[:-1]),
            )
            self.assertIsNotNone(res, f"Expected HE web-noise ctx swap for {prev_he} + {typed_he!r}")
            self.assertEqual(res[0].to_text, exp_he)
            self.assertFalse(res[1])

        # Safety: standalone 'לכום' without context and clause-separated 'לעשות, לכום' stay untouched
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("לכום", "il"), "il"))
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("לעשות,", "il"),
                string_to_keystrokes("לכום", "il"),
                "il",
                prev_context_words=("ליטרלי", "לא", "מוכן"),
            )
        )

        # Safety: rare real Hebrew words/names/construct forms in context must stay untouched
        for prev_s, safe_he in [
            (["זו", "הייתה"], "אמורת"),
            (["לפי"], "אמורת"),
            (["כאב"], "שינם"),
            (["היגיינת"], "שינם"),
            (["האותיות"], "היודים"),
            (["הוא", "טס", "אל"], "אזיה"),
            (["אנרגיה"], "צבורה"),
            (["יש", "כאן", "עייפות"], "צבורה"),
            (["הבניין", "כולו"], "רושת"),
            (["הוא", "סבל", "מחלום"], "ביעות"),
            (["אני", "לא"], "שעיתי"),
            (["הגענו", "לרחוב"], "גרנל"),
            (["ראינו", "את"], "הקמרים"),
            (["הוא", "הלך", "עם"], "בלסון"),
            (["אני", "מכיר", "את"], "פעילתו"),
            (["יש", "בזה"], "חסור"),
            (["הוא", "קצת"], "עיקב"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s[-1], "il"),
                    string_to_keystrokes(safe_he, "il"),
                    "il",
                    prev_context_words=tuple(prev_s[:-1]),
                ),
                f"False positive HE web-noise ctx swap on {prev_s} + {safe_he!r}",
            )

    def test_report2_us_uk_spelling_twin_typo_and_safety(self) -> None:
        """Report #2 (Dec 10 17:15): excluding strictly worse-aligned US/UK -ize/-ise
        spelling twins from TypoEngine ambiguity features recovers 'moentiatzation' ->
        'monetization' and unseen '-ization' multi-edit typos while keeping British
        spellings, real words, Title/UPPER variants, and filenames untouched."""
        for typ, exp in [
            ("moentiatzation", "monetization"),
            ("personlaiatzation", "personalization"),
            ("standardiatzation", "standardization"),
            ("amortiatzation", "amortization"),
            ("organisatoin", "organisation"),
            ("organziation", "organization"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typ, "us"), "us")
            self.assertIsNotNone(res, f"Expected minor typo fix for {typ!r}")
            self.assertEqual(res.to_text, exp)

        for safe in (
            "Moentiatzation",
            "MOENTIATZATION",
            "moentiatzation.py",
            "moentiatzation_v2",
            "monetisation",
            "monetization",
            "personalisation",
            "standardisation",
            "amortisation",
            "tokenisation",
            "containerisation",
            "organisation",
            "analyse",
            "realise",
            "devises",
            "devizes",
            "analyses",
            "analyzes",
            "modernization",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive detector fix on {safe!r}",
            )

    def test_report4_four_char_same_finger_internal_mash_and_safety(self) -> None:
        """Report #4 (Dec 10 17:22): hardware-proven <=30ms overlapping same-finger
        adjacent-key internal mash on 4-char lowercase OOV English words fixes
        'yues' -> 'yes' (5ms right-index y+u overlap) and generalizes to unseen
        4-char same-finger internal mashes ('thde' -> 'the', 'byut' -> 'but',
        'yhou' -> 'you', 'geft' -> 'get', 'njow' -> 'now', 'yues!' -> 'yes!',
        '(yues)' -> '(yes)'), while keeping untimed typing, non-mashed pairs,
        Title/UPPER variants, nearby real words, deep prefixes, and ambiguous
        omit/Hebrew rivals untouched."""
        for typ, mp, exp in [
            ("yues", ((0, 1),), "yes"),
            ("yues!", ((0, 1),), "yes!"),
            ("(yues)", ((1, 2),), "(yes)"),
            ("thde", ((2, 3),), "the"),
            ("byut", ((1, 2),), "but"),
            ("yhou", ((0, 1),), "you"),
            ("geft", ((2, 3),), "get"),
            ("njow", ((0, 1),), "now"),
            ("ouft", ((2, 3),), "out"),
            ("sdee", ((1, 2),), "see"),
            ("waws", ((2, 3),), "was"),
        ]:
            res = self.det.suggest_minor_typo(
                string_to_keystrokes(typ, "us"), "us", mash_pairs=mp
            )
            self.assertIsNotNone(res, f"Expected same-finger mash fix for {typ!r} mash={mp}")
            self.assertEqual(res.to_text, exp)
            self.assertEqual(res.kind, "insert")

        # Safety: untimed typing, mismatched/different-finger mash pair, Title/UPPER,
        # nearby real words, deep prefixes ('aglo' -> 'aglow'), omit rivals ('truy' -> 'truly'),
        # and code tokens
        for safe, mp in [
            ("yues", None),
            ("yues", ((1, 2),)),
            ("yues", ((2, 3),)),
            ("sdee", ((0, 1),)),
            ("Yues", ((0, 1),)),
            ("YUES", ((0, 1),)),
            ("Thde", ((2, 3),)),
            ("BYUT", ((1, 2),)),
            ("hues", ((0, 1),)),
            ("tues", ((0, 1),)),
            ("dues", ((0, 1),)),
            ("cues", ((0, 1),)),
            ("rues", ((0, 1),)),
            ("sues", ((0, 1),)),
            ("truy", ((2, 3),)),
            ("aglo", ((2, 3),)),
            ("yues_id", ((0, 1),)),
            ("yues.py", ((0, 1),)),
            ("yues2", ((0, 1),)),
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe, "us"), "us", mash_pairs=mp
                ),
                f"False positive 4-char mash fix on {safe!r} mash={mp}",
            )

    def test_reports6_to_8_hebrew_deep_sub_sofit_ctx_and_bracket_graze(self) -> None:
        """Reports #6-#8 (Dec 10 18:06-18:07):
        - #6: 8+ char OOV non-sofit Hebrew deep-internal adjacent-key substitution
          ('פרלמהטים' -> 'פרלמנטים', 'סטטיסטעקה' -> 'סטטיסטיקה'), while protecting
          proclitic-position words ('כקלאסיקה'), attested words, OOV inflections,
          missing-space pairs, and English words typed in IL.
        - #7: Hebrew impossible non-final sofit contextual recovery in Mode A
          ('שהולכים מכות גם אני םשוט' -> 'פשוט', 'אני ףשוט' -> 'פשוט',
          'זה טוב מאןד' -> 'מאוד', 'לא יכול לעשןת' -> 'לעשות', 'הוא תמיד םניח' -> 'מניח'),
          while protecting standalone 'םשוט', medial-rival contexts ('אוחז ב םשוט',
          'הסירה בלי םשוט'), stretched slang ('כןןן', 'איןן', 'שלוםםם'), and missing-space
          sofit pairs ('סוףסוף', 'בןאדם', 'שלוםלך').
        - #8: Hebrew stray unmatched internal ']' (KEY_LEFTBRACE) grazed beside 'פ' (KEY_P)
          ('פ]שוט' -> 'פשוט', 'לפ]ני' -> 'לפני', 'אפ]שר' -> 'אפשר', 'מ]פני' -> 'מפני',
          'פ]רויקט' -> 'פרויקט', 'פ]שוט.' -> 'פשוט.'), while protecting matched/edge
          brackets ('[פ]שוט', 'פ]שוט[', ']פשוט', 'פשוט]'), non-adjacent ']', and English
          'p[...' words typed while stuck in Hebrew layout ('פ]שט'='p[ay', 'פ]רק'='p[re',
          'פ]ורק'='p[ure', 'פ]ומבי'='p[unch')."""
        # #6: 8+ char OOV non-sofit Hebrew deep-internal adjacent-key substitution
        for typ6, exp6 in [
            ("פרלמהטים", "פרלמנטים"),
            ("פרלמהטים.", "פרלמנטים."),
            ("(פרלמהטים)", "(פרלמנטים)"),
            ("סטטיסטעקה", "סטטיסטיקה"),
        ]:
            res6 = self.det.suggest_minor_typo(string_to_keystrokes(typ6, "il"), "il")
            self.assertIsNotNone(res6, f"Expected HE deep-internal adj-sub fix for {typ6!r}")
            self.assertEqual(res6.to_text, exp6)
            self.assertEqual(res6.kind, "sub")

        for safe6 in ("פרלמנטים", "כקלאסיקה", "הקלאסיקה", "סטטיסטיקה", "שלוםלכולם"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe6, "il"), "il"),
                f"False positive HE deep-internal adj-sub on {safe6!r}",
            )

        # #7: Hebrew impossible non-final sofit contextual disambiguation
        for prev7, typ7, exp7 in [
            (["שהולכים", "מכות", "גם", "אני"], "םשוט", "פשוט"),
            (["אני"], "םשוט", "פשוט"),
            (["אני"], "ףשוט", "פשוט"),
            (["זה", "טוב"], "מאןד", "מאוד"),
            (["לא", "יכול"], "לעשןת", "לעשות"),
            (["הוא", "תמיד"], "םניח", "מניח"),
        ]:
            res7 = self.det.suggest_context_typo(
                string_to_keystrokes(prev7[-1], "il"),
                string_to_keystrokes(typ7, "il"),
                "il",
                prev_context_words=tuple(prev7[:-1]),
            )
            self.assertIsNotNone(res7, f"Expected HE non-final sofit ctx fix for {prev7} + {typ7!r}")
            self.assertEqual(res7[0].to_text, exp7)
            self.assertFalse(res7[1])

        # Safety for #7: standalone 'םשוט' (medial rival 'משוט'), medial-rival contexts,
        # clause boundary, stretched slang, and missing-space pairs stay untouched
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("םשוט", "il"), "il"))
        for prev7_s, safe7 in [
            (["אוחז", "ב"], "םשוט"),
            (["הסירה", "בלי"], "םשוט"),
            (["אני,"], "םשוט"),
            (["אני"], "כןןן"),
            (["זה"], "איןן"),
            (["תגיד"], "שלוםםם"),
            (["זה"], "סוףסוף"),
            (["אני"], "בןאדם"),
            (["תודה"], "שלוםלך"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev7_s[-1], "il"),
                    string_to_keystrokes(safe7, "il"),
                    "il",
                    prev_context_words=tuple(prev7_s[:-1]),
                ),
                f"False positive HE non-final sofit ctx fix on {prev7_s} + {safe7!r}",
            )

        # #8: Hebrew stray internal ']' grazed immediately beside 'פ'
        for typ8, exp8 in [
            ("פ]שוט", "פשוט"),
            ("פ]שוט.", "פשוט."),
            ("(פ]שוט)", "(פשוט)"),
            ("לפ]ני", "לפני"),
            ("אפ]שר", "אפשר"),
            ("בפ]ני", "בפני"),
            ("מ]פני", "מפני"),
            ("ל]פני", "לפני"),
            ("ספ]ר", "ספר"),
            ("פ]רויקט", "פרויקט"),
            ("פ]תאום", "פתאום"),
        ]:
            res8 = self.det.suggest_minor_typo(string_to_keystrokes(typ8, "il"), "il")
            self.assertIsNotNone(res8, f"Expected HE internal ']' graze fix for {typ8!r}")
            self.assertEqual(res8.to_text, exp8)
            self.assertEqual(res8.kind, "insert")

        for safe8 in (
            "[פ]שוט",
            "פ]שוט[",
            "]פשוט",
            "פשוט]",
            "מה]פשוט",
            "של]פשוט",
            "שלום]פשוט",
            "פ]ש",
            "פ]123",
            "פ]שט",
            "פ]רק",
            "פ]ורק",
            "פ]ומבי",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe8, "il"), "il"),
                f"False positive HE internal ']' fix on {safe8!r}",
            )

    def test_report13_en_4char_oov_contextual_swap_and_safety(self) -> None:
        """Report #13 (Dec 10 18:54): 'in the rpev ' -> 'in the prev ' via Mode A
        ContextTypoResolver.resolve_oov 4-char strictly-OOV severely un-English single
        adjacent swap with decisive left context. Generalizes to unseen dev/prose 4-char
        swaps while protecting standalone 'rpev', Kendall-tau-2 rollovers ('dmoe'/'fomr'),
        real words/names, POSIX/code identifiers, Title/UPPER, and punctuated boundaries."""
        for prev_w, typ, exp in [
            (["in", "the"], "rpev", "prev"),
            (["in", "the"], "rpev.", "prev."),
            (["use", "the"], "rpev", "prev"),
            (["check", "the"], "rpev", "prev"),
            (["in", "the"], "ocnf", "conf"),
            (["need", "to"], "sepc", "spec"),
            (["on", "the"], "xeec", "exec"),
            (["in", "the"], "ocmm", "comm"),
            (["in", "the"], "ocnt", "cont"),
            (["in", "the"], "rpov", "prov"),
            (["in", "the"], "ocmb", "comb"),
            (["in", "the"], "egrm", "germ"),
            (["in", "the"], "hpys", "phys"),
            (["in", "the"], "omrn", "morn"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_w[-1], "us"),
                string_to_keystrokes(typ, "us"),
                "us",
                prev_context_words=tuple(prev_w[:-1]),
            )
            self.assertIsNotNone(res, f"Expected 4-char OOV ctx swap fix for {prev_w} + {typ!r}")
            self.assertEqual(res[0].to_text, exp)
            self.assertFalse(res[1])

        # Safety: standalone 'rpev' (no left context) stays untouched
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("rpev", "us"), "us"))

        # Safety: Title/UPPER, punctuated left context, code tokens, ambiguous tau2 rollovers,
        # nearby real words, POSIX/stdlib/include/PATH identifiers, and names stay untouched
        for prev_s, safe_tok in [
            (["in", "the"], "Rpev"),
            (["in", "the"], "RPEV"),
            (["in", "the."], "rpev"),
            (["in", "the,"], "rpev"),
            (["in", "the"], "rpev.py"),
            (["in", "the"], "rpev_id"),
            (["in", "the"], "rpev2"),
            (["in", "the"], "prev"),
            (["in", "the"], "prep"),
            (["in", "the"], "rev"),
            (["in", "the"], "dmoe"),
            (["use", "a"], "dmoe"),
            (["in", "the"], "fomr"),
            (["in", "the"], "rcae"),
            (["in", "the"], "eflt"),
            (["in", "the"], "eplt"),
            (["in", "the"], "lbip"),
            (["in", "the"], "omti"),
            (["in", "the"], "rpod"),
            (["in", "the"], "rseq"),
            (["in", "the"], "pgrp"),
            (["in", "the"], "vdev"),
            (["in", "the"], "ptmx"),
            (["in", "the"], "wtmp"),
            (["in", "the"], "rlim"),
            (["in", "the"], "spwd"),
            (["in", "the"], "sbrk"),
            (["in", "the"], "ohsa"),
            (["in", "the"], "widl"),
            (["in", "the"], "apid"),
            (["in", "the"], "edns"),
            (["in", "the"], "opst"),
            (["in", "the"], "rgid"),
            (["in", "the"], "setp"),
            (["in", "the"], "uriv"),
            (["in", "the"], "dvir"),
            (["in", "the"], "tzvi"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s[-1], "us"),
                    string_to_keystrokes(safe_tok, "us"),
                    "us",
                    prev_context_words=tuple(prev_s[:-1]),
                ),
                f"False positive 4-char OOV ctx swap on {prev_s} + {safe_tok!r}",
            )

    def test_productive_ize_derivative_typo_recovery_and_safety(self) -> None:
        """Report #14: 9+ char lowercase strictly-OOV English 1-edit typos (adjacent-key insertion,
        adjacent swap, single repeat) into productive '-ize' derivatives ('productioniaze' ->
        'productionize', 'containeriaze' -> 'containerize', 'productiaze' -> 'productize',
        'componentiaze' -> 'componentize', 'operationaliaze' -> 'operationalize', etc.) recover
        cleanly while protecting real/morphological words, British double-l stems, ambiguous
        1-edit pairs, Title/UPPER/camelCase variants, and code identifiers."""
        for typo, expected, exp_kind in [
            ("productioniaze", "productionize", "insert"),
            ("productionzie", "productionize", "swap"),
            ("productionizze", "productionize", "repeat"),
            ("productionizee", "productionize", "repeat"),
            ("productioniazed", "productionized", "insert"),
            ("productioniazing", "productionizing", "insert"),
            ("productioniazation", "productionization", "insert"),
            ("prodcutionize", "productionize", "swap"),
            ("productinoize", "productionize", "swap"),
            ("containeriaze", "containerize", "insert"),
            ("containerzie", "containerize", "swap"),
            ("containerizze", "containerize", "repeat"),
            ("productiaze", "productize", "insert"),
            ("productzie", "productize", "swap"),
            ("componentiaze", "componentize", "insert"),
            ("componentzie", "componentize", "swap"),
            ("operationaliaze", "operationalize", "insert"),
            ("operationalzie", "operationalize", "swap"),
            ("serialiaze", "serialize", "insert"),
            ("vectoriaze", "vectorize", "insert"),
        ]:
            ks = string_to_keystrokes(typo, "us")
            self.assertIsNotNone(ks)
            res = self.det.suggest_minor_typo(ks, "us")
            self.assertIsNotNone(res, f"Expected productive -ize fix for {typo!r}")
            self.assertEqual(res.to_text, expected)
            self.assertEqual(res.kind, exp_kind)

        # Safety: valid derivatives, -izer/-izers agent nouns, double-l British forms, ambiguous
        # pairs ('productionizse' -> productionize vs productionizes), Title/UPPER/camelCase,
        # real/foreign/code tokens must stay untouched
        for safe in [
            "productionize",
            "productionized",
            "productionizing",
            "productionization",
            "productionizer",
            "productionizers",
            "productionizse",
            "Productioniaze",
            "PRODUCTIONIAZE",
            "productionIaze",
            "productioniaze_v2",
            "productioniaze2",
            "crystallize",
            "crystallization",
            "metallize",
            "metallization",
            "metallizes",
            "labellize",
            "channellize",
            "reionization",
            "grandiose",
            "blastoise",
            "plasticizer",
            "womanizer",
            "womanizers",
            "sanitize",
            "sanitizing",
            "bakeries",
            "factories",
            "difficulties",
            "deliveries",
        ]:
            ks = string_to_keystrokes(safe, "us")
            self.assertIsNotNone(ks)
            self.assertIsNone(
                self.det.suggest_minor_typo(ks, "us"),
                f"False positive productive -ize fix on {safe!r}",
            )

    def test_report1_short_graze_lookahead_and_safety(self) -> None:
        """Report #1 (Dec 10 20:55): Mode D hardware-confirmed 2-char trailing adjacent-key graze
        lookahead ('io don't' -> 'i don't' at BOS and mid-sentence) generalizes across trailing
        grazes ('io', 'ik', 'ij', 'iu') while requiring physical <=30ms mash_pairs and protecting
        deliberate untimed typing, leading grazes ('oi', 'ui'), real tech/slang/plural phrases,
        Title/UPPER case, and punctuated tokens."""
        # Positive cases (with hardware mash_pairs=((0, 1),))
        for prev_ctx, w1, w2, expected in [
            ((), "io", "don't", "i don't"),
            ((), "io", "don't.", "i don't."),
            (("so",), "io", "don't", "i don't"),
            (("but",), "io", "don't", "i don't"),
            (("and",), "io", "don't", "i don't"),
            (("if",), "io", "don't", "i don't"),
            (("because",), "io", "don't", "i don't"),
            (("i", "think"), "io", "don't", "i don't"),
            ((), "ik", "don't", "i don't"),
            ((), "ij", "don't", "i don't"),
            ((), "iu", "don't", "i don't"),
            (("because",), "ik", "want", "i want"),
            (("because",), "ij", "think", "i think"),
            (("because",), "ij", "know", "i know"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(w1, "us"),
                string_to_keystrokes(w2, "us"),
                "us",
                prev_context_words=prev_ctx,
                prev_mash_pairs=((0, 1),),
            )
            self.assertIsNotNone(res, f"Expected short-graze fix on {(prev_ctx, w1, w2)!r}")
            self.assertEqual(res[0].to_text, expected)
            self.assertTrue(res[1])

        # Safety 1: untimed typing (no hardware mash_pairs) must stay untouched for 'io'/'ik'/'ij'
        for prev_ctx, w1, w2 in [
            ((), "io", "don't"),
            (("but",), "io", "don't"),
            ((), "ik", "don't"),
            ((), "ij", "don't"),
            (("because",), "ik", "want"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev_ctx,
                ),
                f"False positive untimed short-graze fix on {(prev_ctx, w1, w2)!r}",
            )

        # Safety 2: even WITH hardware mash_pairs=((0, 1),), leading grazes ('oi'/'ui'/'ki'/'ji'),
        # real tech/slang/plural/code phrases, Title/UPPER case, and punctuated tokens stay untouched
        for prev_ctx, w1, w2 in [
            # Leading grazes (British 'oi don't!', 'ui can't', etc.)
            ((), "oi", "don't"),
            ((), "ui", "don't"),
            ((), "ui", "want"),
            ((), "ki", "don't"),
            ((), "ji", "don't"),
            # Real I/O, UI, IU, IK, IJ, AW, AZ, AS phrases
            ((), "io", "wait"),
            ((), "io", "bound"),
            ((), "io", "error"),
            ((), "io", "is"),
            ((), "io", "was"),
            ((), "io", "doesn't"),
            ((), "io", "can't"),
            ((), "io", "won't"),
            ((), "io", "didn't"),
            (("but",), "io", "can't"),
            (("so",), "io", "won't"),
            (("the",), "io", "don't"),
            (("cpu", "and"), "io", "don't"),
            (("disk", "and"), "io", "don't"),
            (("network", "and"), "io", "don't"),
            (("files", "and"), "io", "don't"),
            (("you", "and"), "io", "don't"),
            (("she", "and"), "io", "don't"),
            (("import",), "io", "as"),
            (("from",), "io", "import"),
            ((), "ik", "right"),
            ((), "ik", "that"),
            ((), "ik", "can't"),
            (("but",), "ik", "can't"),
            (("yeah",), "ik", "don't"),
            (("lol",), "ik", "don't"),
            (("fk", "and"), "ik", "don't"),
            ((), "iu", "can't"),
            (("so",), "iu", "can't"),
            (("because",), "iu", "got"),
            (("can",), "iu", "see"),
            ((), "ij", "can't"),
            (("but",), "ij", "can't"),
            (("a", "and"), "ij", "don't"),
            ((), "as", "don't"),
            ((), "aw", "man"),
            (("in",), "az", "today"),
            # Case & punctuation safety
            ((), "Io", "don't"),
            ((), "IO", "don't"),
            ((), "Ik", "don't"),
            ((), "IK", "don't"),
            ((), "io,", "don't"),
            ((), "io", "Don't"),
            ((), "io", "DON'T"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev_ctx,
                    prev_mash_pairs=((0, 1),),
                ),
                f"False positive short-graze fix on {(prev_ctx, w1, w2)!r}",
            )

        # Direct resolver safety check on plural-coordination 'purdue and iu don't'
        # (independent of the legacy _EN_CTX_BEFORE_NEXT['iu'] entry)
        self.assertIsNone(
            self.det._ctx_resolvers["us"].resolve_short_graze_lookahead(
                ("purdue", "and"), "iu", "don't"
            )
        )

    def test_report2_hebrew_sofit_split_rival_guard_and_safety(self) -> None:
        """Report #2 (Dec 10 21:04): Hebrew sofit_at_split missing-space guard must not
        falsely split low-probability Hebrew bigrams that have a competing 1-char Hebrew
        internal-sofit typo rival ('אךגר' -> 'אתגר'/'tldr', 'בןגר' -> 'בוגר'/'cidr',
        'אךשר' -> 'אפשר', 'אןתה' -> 'אותה', 'בןקר' -> 'בוקר', 'אךמול' -> 'אתמול',
        'כןראה' -> 'כנראה', 'פעםים' -> 'פעמים', 'הםקום' -> 'המקום', 'הםלך' -> 'המלך',
        'הןלך' -> 'הולך'), while preserving all real Hebrew missing-space splits
        (including 'הםלא', 'שםיש', 'לךמה', 'ביןאדם', 'איןבעיה', 'שלוםלך', 'כןכן', 'גםיש', 'איןמה')."""
        # 1) Must NOT falsely split low-probability sofit_at_split tokens with a strong
        #    single-word Hebrew sofit typo rival (including Report #2's 'אךגר' / 'tldr')
        for blocked in (
            "אךגר",   # Report #2: 'tldr' in IL / 'אתגר' (z=4.27), lp('גר'|'אך')=-8.00
            "בןגר",   # 'cidr' in IL / 'בוגר' (z=4.48), lp('גר'|'בן')=-8.10
            "אןתה",   # 'אותה' (z=5.97) adj-key sofit typo -> was 'אן תה'
            "אךשר",   # 'אפשר' (z=5.87) adj-key sofit typo -> was 'אך שר'
            "שםנו",   # 'שלנו' (z=5.86) adj-key sofit typo -> was 'שם נו'
            "עםיו",   # 'עליו' (z=5.74) adj-key sofit typo -> was 'עם יו'
            "בךבד",   # 'בלבד' (z=5.55) adj-key sofit typo -> was 'בך בד'
            "בןקר",   # 'בוקר' (z=5.23) adj-key sofit typo -> was 'בן קר'
            "אךמול",  # 'אתמול' (z=5.20) adj-key sofit typo -> was 'אך מול'
            "מיןחד",  # 'מיוחד' (z=5.20) adj-key sofit typo -> was 'מין חד'
            "כןראה",  # 'כנראה' (z=5.40) medial->sofit typo -> was 'כן ראה'
            "הםקום",  # 'המקום' (z=5.37) medial->sofit typo -> was 'הם קום'
            "פעםים",  # 'פעמים' (z=5.37) medial->sofit typo -> was 'פעם ים'
            "קטןים",  # 'קטנים' (z=5.08) medial->sofit typo -> was 'קטן ים'
            "הםלך",   # 'המלך' (z=5.30) medial->sofit typo -> was 'הם לך'
            "הןלך",   # 'הולך' (z=5.46) adj-key sofit typo -> was 'הן לך'
        ):
            ks = string_to_keystrokes(blocked, "il")
            self.assertIsNotNone(ks)
            self.assertIsNone(
                self.det.suggest_missing_space_typo(ks, "il"),
                f"False positive HE sofit missing-space split on {blocked!r}",
            )

        # 2) Real Hebrew missing-space pairs must still split cleanly (including pairs whose
        #    sofit position has a real rival word but high ContextGRU bigram probability)
        for merged, expected in (
            ("איןבעיה", "אין בעיה"),
            ("גםאני", "גם אני"),
            ("איךזה", "איך זה"),
            ("שלוםלך", "שלום לך"),
            ("איןלי", "אין לי"),
            ("ביןאדם", "בין אדם"),
            ("לךמה", "לך מה"),
            ("גםזה", "גם זה"),
            ("איןמה", "אין מה"),
            ("גםיש", "גם יש"),
            ("שםיש", "שם יש"),
            ("הםלא", "הם לא"),
            ("כןכן", "כן כן"),
            ("לךואז", "לך ואז"),
            ("שלוםעולם", "שלום עולם"),
            ("בדרךכלל", "בדרך כלל"),
        ):
            ks = string_to_keystrokes(merged, "il")
            self.assertIsNotNone(ks)
            res = self.det.suggest_missing_space_typo(ks, "il")
            self.assertIsNotNone(res, f"Expected HE missing-space split for {merged!r}")
            self.assertEqual(res.to_text, expected)

    def test_report1_oov_us_to_il_wrong_layout_and_safety(self) -> None:
        """Report #1 (Dec 11 10:30): 7+ char lowercase strictly-OOV US gibberish at sentence
        start (ctx == 0) whose Hebrew rendering is natural, orthographically valid pure-Hebrew
        OOV text ('rhbpuav' -> 'רינפושה', 'xytrytphxyho' -> 'סטארטאפיסטים', 'kchchxyho' ->
        'לביביסטים', 'bypkhexho' -> 'נטפליקסים', 'rhpeyurhbd' -> 'ריפקטורינג', etc.) switches
        US->IL cleanly while protecting mid-sentence English (ctx >= 1), Title/UPPER/camelCase,
        short tokens (<7 chars), 1/2/3-edit English typos, German/foreign words, code/tech/brand
        identifiers, Israeli Latin transliterations, non-final Hebrew sofit, and keyboard mashes."""
        # 1) Positive cases at sentence start (ctx == 0)
        for us_typed, expected_he in (
            ("rhbpuav", "רינפושה"),
            ("xytrytphxyho", "סטארטאפיסטים"),
            ("kchchxyho", "לביביסטים"),
            ("bypkhexho", "נטפליקסים"),
            ("uukuuho", "וולווים"),
            ("rhpeyurhbd", "ריפקטורינג"),
            ("uvfhpurho", "והכיפורים"),
            ("uveurubv", "והקורונה"),
            ("usvhhbu", "ודהיינו"),
        ):
            ks = string_to_keystrokes(us_typed, "us")
            self.assertIsNotNone(ks)
            dec = self.det.detect(ks, "us", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec, f"Expected OOV US->IL switch for {us_typed!r} -> {expected_he!r}")
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, expected_he)
            self.assertTrue(dec.reason.startswith("oov-us-to-il("), dec.reason)

        # 2) Safety: mid-sentence English (ctx >= 1) must NOT switch OOV US->IL
        self.assertIsNone(
            self.det.detect(string_to_keystrokes("rhbpuav", "us"), "us", ["us", "il"], context_words=1)
        )

        # 3) Safety: Title/UPPER/camelCase, short tokens, 1/2/3-edit EN typos, German words,
        #    code/tech/Israeli transliterations, sigils/digits/underscores, non-final sofit, mashes
        for safe in (
            "Rhbpuav",
            "RHBPUAV",
            "rhbPuav",
            "rhbpua",
            "xxcvv",
            # 1-edit and 2-edit English typos whose IL rendering happens to score well
            "nauyhty",
            "vrntrue",
            "cfrunfh",
            "vfugnus",
            "adrhtur",
            "avbsutd",
            "cauhghr",
            "keybprd",
            # Foreign/German words with closer EN neighbors
            "abfahrt",
            "anfahrt",
            # Code / CLI / tech / brand / Israeli Latin transliterations
            "kubectl",
            "systemd",
            "rinpoche",
            "netanyahu",
            "shakshuka",
            "valevski",
            "autoswitch",
            "supergreen",
            "composio",
            "polymarket",
            "prompt2bot",
            # Sigils, digits, underscores, internal non-final Hebrew sofit ('i'->'ן')
            "@rhbpuav",
            "#rhbpuav",
            "rhbpuav2",
            "rhbpuav_x",
            "rhbipav",
            # Keyboard mashes
            "asdfghj",
            "zxcvbnm",
            "hjklhjk",
            "jjjjjjj",
            "vcvcvcv",
        ):
            ks = string_to_keystrokes(safe, "us")
            self.assertIsNotNone(ks)
            self.assertIsNone(
                self.det.detect(ks, "us", ["us", "il"], context_words=0),
                f"False positive OOV US->IL switch on {safe!r}",
            )

    def test_report1_acronym_missing_space_split_and_safety(self) -> None:
        """Report #1 (Dec 11 10:51): lowercase OOV missing-space merges of dev/chat acronyms
        ('ptal', 'lgtm', 'tldr') + English closed-class function word or high-frequency 4+ char
        word ('ptalon' -> 'ptal on', 'ptalthis' -> 'ptal this', 'ptalplease' -> 'ptal please',
        'lgtmthanks' -> 'lgtm thanks', 'tldris' -> 'tldr is') split cleanly while protecting
        Title/UPPER/camelCase, code/digit/punctuation identifiers, 1-edit real-word rivals
        ('ptalin' vs 'stalin'/'palin', 'ptalking' vs 'talking'/'stalking', 'ptalian' vs 'italian'),
        suffix real words ('septal', 'chaptal', 'trileptal'), nearby real words, and ignore_words."""
        # 1) Positive cases (Report #1 'ptalon' + unseen generalizations across ptal/lgtm/tldr)
        for merged, expected in (
            ("ptalon", "ptal on"),
            ("ptalthis", "ptal this"),
            ("ptalat", "ptal at"),
            ("ptalto", "ptal to"),
            ("ptalfor", "ptal for"),
            ("ptalwith", "ptal with"),
            ("ptalhere", "ptal here"),
            ("ptalplease", "ptal please"),
            ("ptalthanks", "ptal thanks"),
            ("ptalon:", "ptal on:"),
            ("lgtmon", "lgtm on"),
            ("lgtmto", "lgtm to"),
            ("lgtmfor", "lgtm for"),
            ("lgtmbut", "lgtm but"),
            ("lgtmthanks", "lgtm thanks"),
            ("lgtmship", "lgtm ship"),
            ("tldris", "tldr is"),
            ("tldron", "tldr on"),
            ("tldrof", "tldr of"),
            ("tldrthis", "tldr this"),
            ("tldrhere", "tldr here"),
            ("tldrplease", "tldr please"),
        ):
            ks = string_to_keystrokes(merged, "us")
            self.assertIsNotNone(ks)
            res = self.det.suggest_missing_space_typo(ks, "us")
            self.assertIsNotNone(res, f"Expected acronym missing-space split for {merged!r}")
            self.assertEqual(res.to_text, expected)
            self.assertEqual(res.kind, "split")

        # 2) Negative safety cases: casing, code/digit tokens, 1-edit rivals, suffix words, bare acronyms
        for safe in (
            "Ptalon",
            "PTALON",
            "ptalOn",
            "pTalon",
            "Lgtmthanks",
            "LGTMTHANKS",
            "Tldris",
            "TLDRIS",
            "ptalon2",
            "ptal_on",
            "ptal-on",
            "/ptalon",
            "ptalin",
            "ptalking",
            "ptalian",
            "ptalled",
            "ptallet",
            "ptallion",
            "ptaltry",
            "talon",
            "paton",
            "platon",
            "septal",
            "chaptal",
            "trileptal",
            "ptal",
            "lgtm",
            "tldr",
            "ptala",
            "ptalx",
            "lgtmx",
            "tldrf",
        ):
            ks = string_to_keystrokes(safe, "us")
            self.assertIsNotNone(ks)
            self.assertIsNone(
                self.det.suggest_missing_space_typo(ks, "us"),
                f"False positive acronym missing-space split on {safe!r}",
            )

        # 3) ignore_words protection for the acronym, right-half word, or full merged token
        orig_ignore = self.det.ignore_words
        try:
            for ignored in ("ptal", "on", "ptalon"):
                self.det.ignore_words = {ignored}
                ks = string_to_keystrokes("ptalon", "us")
                self.assertIsNotNone(ks)
                self.assertIsNone(
                    self.det.suggest_missing_space_typo(ks, "us"),
                    f"ignore_words={ignored!r} failed to protect 'ptalon'",
                )
        finally:
            self.det.ignore_words = orig_ignore

    def test_report1_snake_and_caps_sandwich_mash_and_safety(self) -> None:
        """Report #1 (Dec 11 11:13): hardware-proven 3-key overlapping sandwich-mash
        recovery for US UPPER_SNAKE_CASE, lower_snake_case, and ALL_CAPS identifiers
        ('GITHUB_TOIKEN' -> 'GITHUB_TOKEN' where O->I->K overlapped <=30ms+<=30ms with
        I adjacent to both O and K and same-finger with K). Protects deliberate typing
        without double-mash, single-pair mash, C/POSIX/stdlib snake_case identifiers,
        dunder/private/mixed-case/alnum/flag tokens, short acronyms, deep prefixes,
        real-word plurals, and ignore_words."""
        # 1) Positive cases with 3-key hardware sandwich mash
        for typed, mp, expected in [
            ("GITHUB_TOIKEN", ((8, 9), (9, 10)), "GITHUB_TOKEN"),
            ("github_toiken", ((8, 9), (9, 10)), "github_token"),
            ("TOIKEN", ((1, 2), (2, 3)), "TOKEN"),
            ("STRIPE_SECRERT", ((11, 12), (12, 13)), "STRIPE_SECRET"),
            ("APP_SEDCTION", ((5, 6), (6, 7)), "APP_SECTION"),
            ("SOFTWARE_FACTORTY", ((14, 15), (15, 16)), "SOFTWARE_FACTORY"),
            ("GITHUB_TOIKEN_ID", ((8, 9), (9, 10)), "GITHUB_TOKEN_ID"),
            ("(GITHUB_TOIKEN)", ((9, 10), (10, 11)), "(GITHUB_TOKEN)"),
            ("GITHUB_TOIKEN:", ((8, 9), (9, 10)), "GITHUB_TOKEN:"),
        ]:
            ks = string_to_keystrokes(typed, "us")
            self.assertIsNotNone(ks)
            res = self.det.suggest_minor_typo(ks, "us", mash_pairs=mp)
            self.assertIsNotNone(res, f"Expected sandwich-mash fix for {typed!r} mp={mp}")
            self.assertEqual(res.kind, "insert")
            self.assertEqual(res.to_text, expected)

        # 2) Negative safety: no mash or only 1-side mash must never touch UPPER/snake_case
        for safe, mp in [
            ("GITHUB_TOIKEN", ()),
            ("GITHUB_TOIKEN", ((8, 9),)),
            ("GITHUB_TOIKEN", ((9, 10),)),
            ("github_toiken", ()),
            ("github_toiken", ((9, 10),)),
            ("TOIKEN", ()),
            ("TOIKEN", ((2, 3),)),
            ("STRIPE_SECRERT", ()),
            # Real C/POSIX/stdlib snake_case even with adversarial mash_pairs
            ("FUSE_STATFS", ((8, 9), (9, 10))),
            ("KEY_CLOSECD", ((8, 9), (9, 10))),
            ("KEY_PAUSECD", ((8, 9), (9, 10))),
            ("HOSTFS_SUPER_MAGIC", ((3, 4), (4, 5))),
            ("strtoll_l", ((2, 3), (3, 4))),
            # Private/dunder, mixed-case, digits, non-prose chars, flags, colon-prefix
            ("__GITHUB_TOIKEN", ((10, 11), (11, 12))),
            ("GITHUB_TOIKEN_", ((8, 9), (9, 10))),
            ("GITHUB__TOIKEN", ((9, 10), (10, 11))),
            ("GitHub_Toiken", ((8, 9), (9, 10))),
            ("GITHUB_TOIKEN2", ((8, 9), (9, 10))),
            ("$GITHUB_TOIKEN", ((9, 10), (10, 11))),
            ("--github_toiken", ((10, 11), (11, 12))),
            (":TOIKEN", ((2, 3), (3, 4))),
            # Short <=4-char tokens/acronyms
            ("HTTP", ((1, 2), (2, 3))),
            ("TOIK", ((1, 2), (2, 3))),
            # Deep prefixes & real-word plurals
            ("USER_HATRE", ((7, 8), (8, 9))),
            ("CASWE", ((2, 3), (3, 4))),
            ("HUYGE", ((1, 2), (2, 3))),
            ("SHEPHERDES", ((7, 8), (8, 9))),
            ("ASSUREDS", ((5, 6), (6, 7))),
            ("WIREDS", ((3, 4), (4, 5))),
            ("USER_WIREDS", ((8, 9), (9, 10))),
        ]:
            ks = string_to_keystrokes(safe, "us")
            self.assertIsNotNone(ks)
            self.assertIsNone(
                self.det.suggest_minor_typo(ks, "us", mash_pairs=mp),
                f"False positive sandwich-mash fix on {safe!r} mp={mp}",
            )

        # 3) ignore_words protection
        orig_ignore = self.det.ignore_words
        try:
            for ignored in ("github_toiken", "toiken"):
                self.det.ignore_words = {ignored}
                ks = string_to_keystrokes("GITHUB_TOIKEN", "us")
                self.assertIsNotNone(ks)
                self.assertIsNone(
                    self.det.suggest_minor_typo(ks, "us", mash_pairs=((8, 9), (9, 10))),
                    f"ignore_words={ignored!r} failed to protect 'GITHUB_TOIKEN'",
                )
        finally:
            self.det.ignore_words = orig_ignore

    def test_report4_swap_lead_echo_econtextual_and_safety(self) -> None:
        """Report #4 (Dec 11): Space-held leaked echo of the corrected final key after a
        final-2-char swap ('teh' -> 'the' + Space-held 'e' -> 'econtextual' -> 'contextual'),
        while protecting code/tech prefixes ('eheader', 'econsent', 'fstat', 'epoll', 'einvoice'),
        real words, Title/UPPER/camelCase/code tokens, and non-swap calls."""
        for typed, ch, exp in [
            ("econtextual", "e", "contextual"),
            ("econtextual,", "e", "contextual,"),
            ("edetector", "e", "detector"),
            ("hproblem", "h", "problem"),
            ("hcontextual", "h", "contextual"),
            ("mcontextual", "m", "contextual"),
            ("tcontextual", "t", "contextual"),
        ]:
            res = self.det.suggest_lead_echo_prefix_typo(
                string_to_keystrokes(typed, "us"), "us", ch, from_swap=True
            )
            self.assertIsNotNone(res, f"Expected swap-lead-echo fix for {typed!r} -> {exp!r}")
            self.assertEqual(res.kind, "insert")
            self.assertEqual(res.to_text, exp)
            self.assertIn("swap-lead-echo", res.reason)

        # Without from_swap=True, 'econtextual' (rest_z=3.14 < 3.8) stays untouched
        self.assertIsNone(
            self.det.suggest_lead_echo_prefix_typo(
                string_to_keystrokes("econtextual", "us"), "us", "e", from_swap=False
            )
        )

        # Safety: code/tech single-letter prefixes, real words, mismatched char, casing, non-prose
        for safe, ch in [
            ("eheader", "e"),
            ("econsent", "e"),
            ("einvoice", "e"),
            ("epoll", "e"),
            ("ebook", "e"),
            ("elearning", "e"),
            ("fstat", "f"),
            ("ctime", "c"),
            ("fgets", "f"),
            ("uinput", "u"),
            ("example", "e"),
            ("eventual", "e"),
            ("Econtextual", "e"),
            ("ECONTEXTUAL", "e"),
            ("eContextual", "e"),
            ("econtextual_1", "e"),
            ("econtextual", "s"),
        ]:
            self.assertIsNone(
                self.det.suggest_lead_echo_prefix_typo(
                    string_to_keystrokes(safe, "us"), "us", ch, from_swap=True
                ),
                f"False positive swap-lead-echo fix on {safe!r} (ch={ch!r})",
            )

    def test_report5_long_deep_internal_omit_autnomously_and_safety(self) -> None:
        """Report #5 (Dec 11): 10+ char lowercase strictly-OOV deep-internal single-char
        omissions with >=3 trailing chars past the missing letter ('autnomously' -> 'autonomously',
        'asyncronous' -> 'asynchronous', 'permutaion' -> 'permutation', 'recofigured' ->
        'reconfigured'), while protecting Title/UPPER/camelCase/code/filenames, productive
        morphology, compounds, and prefixes."""
        for typed, exp in [
            ("autnomously", "autonomously"),
            ("autnomously.", "autonomously."),
            ("asyncronous", "asynchronous"),
            ("permutaion", "permutation"),
            ("recofigured", "reconfigured"),
            ("mutichannel", "multichannel"),
            ("simultaneosly", "simultaneously"),
            ("intermittntly", "intermittently"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected deep-internal omit fix for {typed!r} -> {exp!r}")
            self.assertEqual(res.kind, "omit")
            self.assertEqual(res.to_text, exp)

        for safe in (
            "autonomously",
            "asynchronous",
            "autonomous",
            "Autnomously",
            "AUTNOMOUSLY",
            "autNomously",
            "autnomously_1",
            "autonomousl",
            "contextualiz",
            "precontextual",
            "supercontextual",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive deep-internal omit fix on {safe!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("autnomously", "us"), "us", _filename_stem=True
            ),
            "Filename stem 'autnomously' must stay untouched",
        )

    def test_reports1_to_3_usure_theq_uota_qutoa_implementit_sory_and_safety(self) -> None:
        """Reports #1-#3 (Dec 11 13:48-14:11):
        - #1: Hardware-confirmed cross-hand leading anticipation echo ('usure' -> 'sure')
        - #2a: Strictly-OOV dual-half space-shift ('theq uota' -> 'the quota')
        - #2b: 5-char severely un-English OOV cross-hand swap ('qutoa' -> 'quota')
        - #2c: 9+ char lowercase OOV '<word>it' missing-space split ('implementit)' -> 'implement it)')
        - #3a: 4-char lowercase US web-noise doubled-letter omission with right context
               ('sory i' -> 'sorry i', 'it sems like' -> 'it seems like'); protects
               'tell me a sory about', 'read the sory now', 'go to boks now', and 'for em'."""
        # #1: usure -> sure (only with hardware-confirmed cross-hand (0,1) mash)
        r_usure = self.det.suggest_minor_typo(
            string_to_keystrokes("usure", "us"), "us", mash_pairs=((0, 1),)
        )
        self.assertIsNotNone(r_usure)
        self.assertEqual(r_usure.kind, "insert")
        self.assertEqual(r_usure.to_text, "sure")
        # Without mash, TitleCase, or non-echo prefix ('uinput') must stay untouched
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("usure", "us"), "us"))
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("Usure", "us"), "us", mash_pairs=((0, 1),)
            )
        )
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("uinput", "us"), "us", mash_pairs=((0, 1),)
            )
        )

        # #2a: theq uota -> the quota (strictly OOV dual-half space-shift)
        r_ss = self.det.suggest_space_shift_typo(
            string_to_keystrokes("theq", "us"),
            string_to_keystrokes("uota", "us"),
            "us",
        )
        self.assertIsNotNone(r_ss)
        self.assertEqual(r_ss.kind, "space")
        self.assertEqual(r_ss.to_text, "the quota")

        # #2b: qutoa -> quota (only with hardware-confirmed cross-hand (2,3) mash)
        r_qutoa = self.det.suggest_minor_typo(
            string_to_keystrokes("qutoa", "us"), "us", mash_pairs=((2, 3),)
        )
        self.assertIsNotNone(r_qutoa)
        self.assertEqual(r_qutoa.kind, "swap")
        self.assertEqual(r_qutoa.to_text, "quota")
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("qutoa", "us"), "us"))
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("Qutoa", "us"), "us", mash_pairs=((2, 3),)
            )
        )

        # #2c: implementit) -> implement it)
        for typed_it, exp_it in [
            ("implementit", "implement it"),
            ("implementit)", "implement it)"),
            ("rememberit", "remember it"),
            ("downloadit", "download it"),
        ]:
            r_it = self.det.suggest_missing_space_typo(string_to_keystrokes(typed_it, "us"), "us")
            self.assertIsNotNone(r_it, f"Expected <word>it split for {typed_it!r}")
            self.assertEqual(r_it.kind, "split")
            self.assertEqual(r_it.to_text, exp_it)
        for safe_it in ("explicit", "implicit", "revisit", "Implementit", "IMPLEMENTIT"):
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(safe_it, "us"), "us"),
                f"False positive <word>it split on {safe_it!r}",
            )

        # #3a: sory i -> sorry i & it sems like -> it seems like
        r_sory = self.det.suggest_context_typo(
            string_to_keystrokes("sory", "us"),
            string_to_keystrokes("i", "us"),
            "us",
        )
        self.assertIsNotNone(r_sory)
        self.assertTrue(r_sory[1])
        self.assertEqual(r_sory[0].to_text, "sorry i")

        r_sems = self.det.suggest_context_typo(
            string_to_keystrokes("sems", "us"),
            string_to_keystrokes("like", "us"),
            "us",
            prev_context_words=("it",),
        )
        self.assertIsNotNone(r_sems)
        self.assertTrue(r_sems[1])
        self.assertEqual(r_sems[0].to_text, "seems like")

        # Safety: confusable contexts ('tell me a sory about', 'read the sory now', 'go to boks now')
        # and real word 'em' ('for em') stay untouched
        for prev_w, w1, w2 in [
            (("tell", "me", "a"), "sory", "about"),
            (("read", "the"), "sory", "now"),
            (("go", "to"), "boks", "now"),
            (("do", "it", "again"), "for", "em"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev_w,
                ),
                f"False positive context fix on {prev_w} {w1!r} {w2!r}",
            )

    def test_three_char_reversal_rollover_and_safety(self) -> None:
        """3-char reversal (non-adjacent swap across 1 letter: abc -> cba) recovery
        for strictly-OOV lowercase English words ('ohsuld' -> 'should', 'uowld' -> 'would',
        'orpject' -> 'project', 'orpblem' -> 'problem', 'ihwch' -> 'which', 'ehwre' -> 'where'),
        while strictly protecting TitleCase/UPPER/filenames, real words, slang, names,
        Hebrew transliterations, foreign/rare words, ambiguous DL=1 rivals, and code IDs."""
        for typed, exp in [
            ("ohsuld", "should"),
            ("ohsuld.", "should."),
            ("(ohsuld)", "(should)"),
            ("shluod", "should"),
            ("uowld", "would"),
            ("uocld", "could"),
            ("ihwch", "which"),
            ("ihtnk", "think"),
            ("ihtng", "thing"),
            ("ehwre", "where"),
            ("ehtir", "their"),
            ("orpject", "project"),
            ("orpblem", "problem"),
            ("devepol", "develop"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected 3-char reversal fix for {typed!r} -> {exp!r}")
            self.assertEqual(res.kind, "rollover")
            self.assertEqual(res.to_text, exp)

        for safe in (
            # TitleCase / ALL-CAPS / filenames
            "Ohsuld", "OHSULD", "ohsuld.py", "ohsuld.md",
            "Uowld", "UOWLD", "uowld.txt",
            "Orpject", "ORPJECT", "orpject.json",
            # Real words, slang, Hebrew transliterations, and names
            "should", "sababa", "yalla", "balagan", "tachles", "chutzpa",
            "shakshuka", "neshama", "nitzan", "yonatan", "herzliya", "raanana",
            # Borderline foreign/rare/proper names & ambiguous DL=1 rivals
            "deveci", "domnia", "engega", "poleci", "bronek", "inveti",
            "sedert", "cemara", "joiden", "macera", "aludt", "velel",
            "siyang", "waldek", "samter", "aelst", "rerutn", "ehtre",
            # Productive morphology and code identifiers
            "prerape", "actsers", "fgets", "fstat", "ctime", "uinput",
            "duckdb", "instantdb", "pthread", "strtok", "memcpy", "ioctl", "sysctl",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive 3-char reversal fix on {safe!r}",
            )

        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("ohsuld", "us"), "us", _filename_stem=True
            ),
            "Filename stem 'ohsuld' must stay untouched",
        )

    def test_attested_ie_ei_vowel_transposition_swaps_and_safety(self) -> None:
        """Lowercase 5+ char web-attested English ie<->ei vowel-transposition typos
        ('peices' -> 'pieces', 'peice' -> 'piece', 'beleive' -> 'believe', 'freinds' -> 'friends',
        'feild' -> 'field', 'cheif' -> 'chief', 'acheive' -> 'achieve', 'wieght' -> 'weight',
        'bieng' -> 'being', 'protien' -> 'protein', 'sheild' -> 'shield') must be corrected while
        keeping real word pairs, Title-Case surnames, foreign words, and code/filenames untouched."""
        for typed, expected in [
            ("peices", "pieces"),
            ("peices.", "pieces."),
            ("(peices)", "(pieces)"),
            ("peice", "piece"),
            ("bieng", "being"),
            ("beleive", "believe"),
            ("beleived", "believed"),
            ("beleives", "believes"),
            ("freinds", "friends"),
            ("feild", "field"),
            ("cheif", "chief"),
            ("wieght", "weight"),
            ("veiws", "views"),
            ("acheive", "achieve"),
            ("acheived", "achieved"),
            ("releif", "relief"),
            ("protien", "protein"),
            ("breif", "brief"),
            ("sheild", "shield"),
        ]:
            with self.subTest(typed=typed):
                r = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(r, f"Expected ie/ei swap fix for {typed!r}")
                self.assertEqual(r.kind, "swap")
                self.assertEqual(r.to_text, expected)

        # Zero false positives on real pairs, Title-Case names, ALL-CAPS, foreign words, and code
        for safe in (
            "weird", "wired", "their", "there", "quiet", "quite", "form", "from",
            "trial", "trail", "angle", "angel", "causal", "casual", "diary", "dairy",
            "martial", "marital", "board", "broad", "united", "untied", "filed", "field",
            "piece", "pieces", "prices", "price", "feint", "seine", "reign", "heir",
            "Peices", "Peice", "Feild", "Cheif", "Breif", "Sheild", "Beleive", "PEICES",
            "preist", "deigo", "marei", "kieth", "freid", "viens", "thiers",
            "klien", "stien", "wiess", "shiela", "neilsen",
            "mein", "sein", "dein", "meir", "leib", "lieb", "seifer", "shpiel",
            "peices.txt", "feild.py", "self.peices",
        ):
            with self.subTest(safe=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                    f"False positive ie/ei swap on {safe!r}",
                )

    def test_hebrew_plural_icm_transposition_swaps_and_safety(self) -> None:
        """6+ char strictly-OOV Hebrew masculine-plural rollover typos ('-יCם' -> '-Cים',
        e.g. 'טוקינם' -> 'טוקנים', 'הטוקינם' -> 'הטוקנים', 'בטוקינם' -> 'בטוקנים',
        'קלייניטם' -> 'קליינטים', 'פילטירם' -> 'פילטרים', 'ספריניטם' -> 'ספרינטים')
        must be corrected while protecting real Hebrew words, '-יתם'/'-יהם'/'-יכם' endings,
        possessive/object '-ם' stems (including sofit-normalized and Hif'il future forms),
        proclitic+word compounds, names/loanwords, and English typed on Hebrew layout."""
        for typed, expected in [
            ("טוקינם", "טוקנים"),
            ("טוקינם.", "טוקנים."),
            ("(טוקינם)", "(טוקנים)"),
            ("הטוקינם", "הטוקנים"),
            ("בטוקינם", "בטוקנים"),
            ("לטוקינם", "לטוקנים"),
            ("וטוקינם", "וטוקנים"),
            ("שטוקינם", "שטוקנים"),
            ("מטוקינם", "מטוקנים"),
            ("קלייניטם", "קליינטים"),
            ("הקלייניטם", "הקליינטים"),
            ("בקלייניטם", "בקליינטים"),
            ("הטריגירם", "הטריגרים"),
            ("פילטירם", "פילטרים"),
            ("ספריניטם", "ספרינטים"),
            ("דוקירם", "דוקרים"),
            ("פוסיטם", "פוסטים"),
        ]:
            with self.subTest(typed=typed):
                r = self.det.suggest_minor_typo(string_to_keystrokes(typed, "il"), "il")
                self.assertIsNotNone(r, f"Expected Hebrew plural swap fix for {typed!r}")
                self.assertEqual(r.kind, "swap")
                self.assertEqual(r.to_text, expected)

        # Zero false positives on real Hebrew words, inflections, possessives, names,
        # loanwords, and English typed on Hebrew layout
        for safe in (
            # Real plural/singular forms
            "טוקנים", "הטוקנים", "קליינטים", "פילטרים", "שולחן", "מחשב", "דפדפן",
            # 2pl past '-יתם', 3pl/2pl possessives '-יהם'/'-יכם'
            "ראיתם", "עשיתם", "הייתם", "ניסיתם", "חיכיתם", "שריתם", "השריתם",
            "עליהם", "אליהם", "אחיהם", "ביניהם", "דבריהם", "פניהם",
            "עליכם", "אליכם", "חייכם", "דבריכם", "מסיכם",
            # Possessive / object suffix '-ם' on real stems (incl. sofit & Hif'il future)
            "הגדירם", "העבירם", "החזירם", "הזכירם", "הכירם", "הדפיסם", "להדפיסם",
            "הענישם", "ומחירם", "מכשירם", "מושיעם", "מבינם", "מחליפם",
            "מעדיפם", "מפתיחם", "תקינם", "מדידם", "ונכחידם", "תכחידם", "יכחידם",
            "שיחזירם", "וכשיחזירם", "שמחליפם",
            # Israeli/foreign names, slang, and loanwords (+ proclitics)
            "אבירם", "לאבירם", "עמירם", "ועמירם", "נירם",
            "אופירם", "פולירם", "פילם", "והפילם",
            "מינימום", "מקסימום", "מדיום", "פודיום", "טיטניום", "אלומיניום",
        ):
            with self.subTest(safe=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "il"), "il"),
                    f"False positive Hebrew plural swap on {safe!r}",
                )

        # Direct verification that morphological guard protects edge cases too
        from retype.detector import _is_hebrew_icm_morph_protected
        for morph_protected in ("מכינם", "לאחירם", "העוילם", "תכחידם", "וכשיחזירם", "שמחליפם"):
            with self.subTest(morph_protected=morph_protected):
                self.assertTrue(_is_hebrew_icm_morph_protected(morph_protected))

        # English words typed on Hebrew layout must never trigger Hebrew plural swap
        for en_word in ("ethno", "anthro", "hello", "world", "python", "tokens"):
            with self.subTest(en_word=en_word):
                ks_en = string_to_keystrokes(en_word, "us")
                self.assertIsNone(
                    self.det.suggest_minor_typo(ks_en, "il"),
                    f"False positive Hebrew plural swap on EN-in-IL {en_word!r}",
                )

    def test_context_gated_short_3char_transpositions_and_safety(self) -> None:
        """Context-gated 3-char lowercase English adjacent-swap typos ('seh' -> 'she',
        'gte' -> 'get', 'ahd' -> 'had', 'ddi' -> 'did', 'hmi'/'ihm' -> 'him', 'aer' -> 'are')
        must resolve cleanly in natural prose (both mid-sentence and at sentence start), while
        preserving standalone tokens, uppercase/Title-Case acronyms & names ('SEH', 'Seh'),
        Windows SEH / code contexts, real 3-letter words/identifiers, foreign phrases, and
        Hebrew-on-US tokens."""
        # Standalone 'seh' and other 3-letter acronym/code collisions must stay untouched
        for standalone in ("seh", "SEH", "Seh", "gte", "GTE", "ahd", "nto", "aws", "fro"):
            with self.subTest(standalone=standalone):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(standalone, "us"), "us"),
                    f"Standalone {standalone!r} must not fire context-free",
                )

        # Positive mid-sentence & sentence-start (BOS) prose fixes
        for prev_ctx, prev_w, cur_w, expected in [
            (("I", "think"), "seh", "will", "she will"),
            (("I", "think"), "seh", "said", "she said"),
            (("I", "think"), "seh", "doesn't", "she doesn't"),
            (("I", "think"), "seh", "wants", "she wants"),
            (("because",), "seh", "told", "she told"),
            (("told", "me"), "seh", "wants", "she wants"),
            (("if",), "seh", "comes", "she comes"),
            ((), "seh", "said", "she said"),
            ((), "seh", "will", "she will"),
            ((), "seh", "was", "she was"),
            ((), "seh", "has", "she has"),
            ((), "seh", "can", "she can"),
            ((), "seh", "told", "she told"),
            ((), "seh", "just", "she just"),
            ((), "seh", "doesn't", "she doesn't"),
            ((), "seh", "said,", "she said,"),
            (("we", "will"), "gte", "there", "get there"),
            (("going", "to"), "gte", "better", "get better"),
            (("they",), "ahd", "already", "had already"),
            (("I",), "ddi", "not", "did not"),
            (("tell",), "hmi", "what", "him what"),
            (("give",), "ihm", "some", "him some"),
            (("we",), "aer", "going", "are going"),
        ]:
            with self.subTest(prev=prev_ctx, w1=prev_w, w2=cur_w):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(prev_w, "us"),
                    string_to_keystrokes(cur_w, "us"),
                    "us",
                    prev_context_words=prev_ctx,
                )
                self.assertIsNotNone(res, f"Expected fix for {prev_ctx} {prev_w!r} {cur_w!r}")
                assert res is not None
                self.assertTrue(res[1])
                self.assertEqual(res[0].to_text, expected)

        # Negative safety checks: Windows SEH, uppercase/Title-Case, code predecessors,
        # acronyms, names, foreign phrases, Hebrew-on-US, ambiguous rivals, and real 3-char words
        for prev_ctx, prev_w, cur_w in [
            # Uppercase / Title-Case SEH & names
            ((), "SEH", "said"),
            ((), "Seh", "said"),
            (("I", "think"), "SEH", "will"),
            (("I", "think"), "Seh", "will"),
            # Windows SEH & code contexts
            (("windows",), "seh", "handler"),
            (("windows",), "seh", "is"),
            (("windows",), "seh", "can"),
            (("use",), "seh", "for"),
            (("the",), "seh", "chain"),
            (("enable",), "seh", "in"),
            (("with",), "seh", "enabled"),
            (("exception", "handling"), "seh", "is"),
            (("exception", "handling"), "seh", "can"),
            ((), "seh", "handler"),
            ((), "seh", "chain"),
            ((), "seh", "table"),
            ((), "seh", "try"),
            (("win32",), "seh", "will"),
            (("c++",), "seh", "will"),
            (("foo_bar",), "seh", "said"),
            # Foreign & Hebrew-on-US
            (("ich",), "seh", "das"),
            (("ich",), "seh", "dich"),
            (("das",), "ist", "gut"),
            (("mit",), "ihm", "reden"),
            (("ils",), "ont", "fait"),
            (("en",), "ese", "momento"),
            (("akuo",), "seh", "ktu"),
            (("tbh",), "aer", "kt"),
            # Tech acronyms, names, idioms, ambiguous rivals
            (("use",), "aws", "for"),
            (("I", "think"), "aws", "is"),
            (("if", "x"), "gte", "5"),
            (("value",), "gte", "zero"),
            (("the",), "hse", "report"),
            (("I", "think"), "hse", "will"),
            (("the",), "wto", "ruled"),
            (("in",), "ist", "timezone"),
            (("your",), "otp", "is"),
            (("enter",), "otp", "here"),
            (("my", "friend"), "rae", "said"),
            (("my", "friend"), "mya", "said"),
            (("to", "and"), "fro", "between"),
            (("yea", "or"), "nay", "on"),
            (("went",), "nto", "the"),
            (("coming",), "fro", "home"),
            # Real 3-letter words and dev/CLI/code identifiers
            (("run",), "ssh", "now"),
            (("use",), "sed", "to"),
            (("we",), "set", "this"),
            (("the",), "seq", "is"),
            (("check",), "env", "now"),
            (("in",), "dev", "mode"),
            (("the",), "src", "file"),
            (("the",), "cli", "tool"),
            (("the",), "api", "call"),
            (("the",), "sdk", "works"),
            (("the",), "jwt", "token"),
            (("in",), "sql", "now"),
            (("the",), "xml", "file"),
            (("the",), "css", "style"),
            (("the",), "dom", "tree"),
            (("run",), "npm", "install"),
            (("run",), "git", "status"),
            (("open",), "vim", "now"),
            (("high",), "cpu", "load"),
            (("the",), "gpu", "runs"),
            (("more",), "ram", "now"),
            (("use",), "tls", "here"),
            (("use",), "ssl", "now"),
            (("check",), "dns", "now"),
            (("over",), "tcp", "now"),
            (("over",), "udp", "now"),
            (("the",), "url", "works"),
            (("the",), "uri", "works"),
            (("at",), "eof", "now"),
            (("got",), "nan", "here"),
            (("is",), "nil", "now"),
            (("it",), "was", "good"),
            (("i",), "saw", "that"),
            (("is",), "not", "good"),
            (("a",), "ton", "of"),
            (("right",), "now", "we"),
            (("my",), "own", "way"),
            (("ask",), "who", "did"),
            (("see",), "how", "it"),
        ]:
            with self.subTest(safe_prev=prev_ctx, safe_w1=prev_w, safe_w2=cur_w):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(prev_w, "us"),
                    string_to_keystrokes(cur_w, "us"),
                    "us",
                    prev_context_words=prev_ctx,
                )
                self.assertIsNone(
                    res,
                    f"False positive short-swap fix on {prev_ctx} {prev_w!r} {cur_w!r}: {res}",
                )

    def test_long_trailing_non_adjacent_extra_letter_and_safety(self) -> None:
        """Long 8+ char lowercase strictly-OOV non-adjacent stray trailing-letter typos
        ('somethinge' -> 'something', 'everythinge' -> 'everything', 'anythinge' -> 'anything',
        'differentd' -> 'different', 'importantd' -> 'important', 'probablye' -> 'probably',
        'workinge' -> 'working', 'becauset' -> 'because', 'understandt' -> 'understand') must
        be recovered cleanly, while protecting TitleCase/ALL-CAPS/filenames, Unix daemons,
        code identifiers, foreign words, ambiguous 1-edit rivals, and productive suffixes."""
        for typed, expected in [
            ("somethinge", "something"),
            ("somethinge.", "something."),
            ("(somethinge)", "(something)"),
            ("somethingd", "something"),
            ("somethingr", "something"),
            ("everythinge", "everything"),
            ("anythinge", "anything"),
            ("nothinge", "nothing"),
            ("differentd", "different"),
            ("importantd", "important"),
            ("probablye", "probably"),
            ("workinge", "working"),
            ("talkinge", "talking"),
            ("lookinge", "looking"),
            ("alreadye", "already"),
            ("becauset", "because"),
            ("understandt", "understand"),
            ("problemr", "problem"),
            ("availablet", "available"),
            ("possiblet", "possible"),
        ]:
            with self.subTest(typed=typed):
                r = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(r, f"Expected trailing extra-letter fix for {typed!r}")
                assert r is not None
                self.assertEqual(r.kind, "insert")
                self.assertEqual(r.to_text, expected)

        # Repeated trailing letters on long words continue to resolve cleanly
        for typed, expected in [
            ("differentt", "different"),
            ("importantt", "important"),
            ("probablyy", "probably"),
            ("becausee", "because"),
            ("peoplee", "people"),
            ("throughh", "through"),
        ]:
            with self.subTest(repeat=typed):
                r = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(r, f"Expected trailing repeat fix for {typed!r}")
                assert r is not None
                self.assertEqual(r.to_text, expected)

        # Zero false positives on TitleCase/UPPER/camelCase/filenames, Unix daemons,
        # code identifiers, foreign inflections, ambiguous 1-edit rivals, slang & real words
        for safe in (
            "Somethinge", "SOMETHINGE", "somethingE", "somethinge.py", "somethinge.txt",
            "Everythinge", "Differentd", "Importantd", "Workinge",
            "systemd", "securityd", "locationd", "journald", "controld",
            "currentc", "currente", "argumenti",
            "differente", "importante", "generale", "personale", "probleme", "systeme",
            "nationalt", "originalt", "privatem", "privaten", "continuez", "continuem",
            "completem", "completez", "problemu", "programu", "businessu", "supportu",
            "companya", "servicen", "questiono", "millioni", "decisioni", "versioni",
            "internetu", "interneti", "presento",
            "buildinge", "thoughte",
            "somethings", "somethinga", "somethingi",
            "systemy", "sciencey", "businessy", "computery",
            "something", "everything", "different", "important", "probably",
            "sababa", "balagan", "shakshuka",
        ):
            with self.subTest(safe=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                    f"False positive trailing extra-letter fix on {safe!r}",
                )

        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("somethinge", "us"), "us", _filename_stem=True
            ),
            "Filename stem 'somethinge' must stay untouched",
        )

    def test_anchored_swap_plus_omit_typos_and_safety(self) -> None:
        """6+ char strictly-OOV lowercase English internal swap + 1-char omission typos
        with collapsed word-ending phonotactics (e.g. 'referh' -> 'refresh',
        'agasnt' -> 'against', 'insetd' -> 'instead', 'verisn' -> 'version') must be
        corrected while leaving real English words, code identifiers, foreign words/names,
        TitleCase/filenames, and Hebrew-on-US keyboard strings untouched."""
        for typed, expected in [
            ("referh", "refresh"),
            ("referh.", "refresh."),
            ("(referh)", "(refresh)"),
            ("agasnt", "against"),
            ("insetd", "instead"),
            ("verisn", "version"),
            ("ceratn", "certain"),
            ("reletd", "related"),
            ("creetd", "created"),
            ("reahcd", "reached"),
            ("meeitg", "meeting"),
            ("waiitg", "waiting"),
            ("plaiyg", "playing"),
            ("simalr", "similar"),
        ]:
            with self.subTest(typed=typed):
                r = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(r, f"Expected swap+omit fix for {typed!r}")
                assert r is not None
                self.assertEqual(r.kind, "edit2")
                self.assertEqual(r.to_text, expected)

        # Zero false positives on real English words, neighbors, code identifiers,
        # TitleCase/ALLCAPS, filenames, foreign words/names, and Hebrew-on-US strings
        for safe in (
            # Real English words & lexical neighbors
            "refer", "refers", "referee", "href", "defer", "prefer", "prefers", "defers",
            "refresh", "against", "instead", "version", "certain", "related", "created", "reached",
            # TitleCase, ALLCAPS, and filenames/member access
            "Referh", "REFERH", "Agasnt", "Verisn",
            "referh.txt", "referh.h", "referh.py", "self.referh",
            # Foreign words and European names/places
            "ensrud", "fasett", "orgnac", "favrod", "assmus", "mamlas", "fredem",
            "desvres", "welmoed", "sentaos", "vistir", "priamy", "basenie", "simpelt", "forige",
            # Code identifiers
            "basenc", "retsig", "fprintf", "sprintf", "strncpy", "memmove", "readdir", "pthread",
            # Hebrew-on-US keyboard strings
            "akuo", "cuer", "fnv", "tbh", "njacho", "chartk", "vgcusv", "thbyrby",
        ):
            with self.subTest(safe=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                    f"False positive swap+omit on {safe!r}",
                )

        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("referh", "us"), "us", _filename_stem=True
            ),
            "Filename stem 'referh' must stay untouched",
        )

    def test_space_before_comma_typo_recovery_and_zero_fp_safety(self) -> None:
        """Misplaced space-before-comma typos ('hello ,but' -> 'hello, but',
        'שלום ,אבל' -> 'שלום, אבל') recover cleanly while protecting code, CLI,
        SQL, Lisp, Haskell, CSV, numbers, punctuation sequences, and Hebrew-on-US."""
        # Positive English prose cases (bilingual check_other_layout=True)
        for ctx, w1, w2, expected in [
            (("we", "can"), "go", ",but", "go, but"),
            ((), "hello", ",world", "hello, world"),
            ((), "Hello", ",world!", "Hello, world!"),
            (("I", "think"), "so", ",and", "so, and"),
            (("it", "works"), "well", ",though.", "well, though."),
            (("we",), "tried", ",however,", "tried, however,"),
            (("wait",), "here", ",don't", "here, don't"),
            (("sorry",), "about", ",it's", "about, it's"),
            (("yes",), "wait", ",I'm", "wait, I'm"),
            (("I", "use"), "retype", ",and", "retype, and"),
            (("back", "from"), "work", ",and", "work, and"),
            (("asked", "for"), "help", ",but", "help, but"),
            (("will", "return"), "soon", ",so", "soon, so"),
            (("the", "app", "(retype)"), "works", ",but", "works, but"),
            (("yes,", "we", "can"), "go", ",but", "go, but"),
            ((), "So", ",for", "So, for"),
            (("and,",), "hence", ",the", "hence, the"),
            ((), "I", ",however,", "I, however,"),
        ]:
            with self.subTest(en_pos=(ctx, w1, w2)):
                res = self.det.suggest_space_before_comma_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_raw_tokens=ctx,
                    check_other_layout=True,
                )
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.to_text, expected)
                self.assertEqual(res.kind, "space")

        # Positive Hebrew prose cases
        for w1, w2, expected in [
            ("שלום", ",אבל", "שלום, אבל"),
            ("כן", ",אני", "כן, אני"),
            ("טוב", ",אז", "טוב, אז"),
            ("בסדר", ",תודה.", "בסדר, תודה."),
            ("אפשר", ",אולי", "אפשר, אולי"),
            ("שלום", ",עולם", "שלום, עולם"),
        ]:
            with self.subTest(he_pos=(w1, w2)):
                res = self.det.suggest_space_before_comma_typo(
                    string_to_keystrokes(w1, "il"),
                    string_to_keystrokes(w2, "il"),
                    "il",
                    check_other_layout=True,
                )
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.to_text, expected)

        # Zero-FP negative cases: code, SQL, Haskell, Lisp, CLI, CSV, numbers, punct, Hebrew-on-US
        for lay, ctx, w1, w2 in [
            ("us", (), "f(foo", ",bar"),
            ("us", (), "(foo", ",bar"),
            ("us", (), "foo", ",bar)"),
            ("us", (), "[foo", ",bar"),
            ("us", (), "foo", ",bar]"),
            ("us", (), "{foo", ",bar"),
            ("us", (), "foo", ",bar}"),
            ("us", ("foo(a,",), "bar", ",baz"),
            ("us", ("`(foo",), "bar", ",and"),
            ("us", ("`(list",), "name", ",value"),
            ("us", ("x", "="), "foo", ",bar"),
            ("us", ("SELECT",), "name", ",email"),
            ("us", ("FROM",), "users", ",orders"),
            ("us", ("import",), "time", ",json"),
            ("us", ("echo",), "hello", ",world"),
            ("us", ("grep", "-i"), "hello", ",world"),
            ("us", ("cmd", "--flag"), "hello", ",world"),
            ("us", ("cat", "path/to/file"), "hello", ",world"),
            ("us", ("myVar",), "hello", ",world"),
            ("us", ("a_b",), "hello", ",world"),
            ("us", (), "100", ",000"),
            ("us", (), "10", ",and"),
            ("us", (), "hello", ",,but"),
            ("us", (), "hello", ","),
            ("us", (), "hello", ",1"),
            ("us", (), "hello", ",-a"),
            ("us", (), "hello", ",.a"),
            ("us", (), "hello.", ",but"),
            ("us", (), "hello,", ",but"),
            ("us", (), "hello:", ",but"),
            ("us", (), "hello;", ",but"),
            ("us", (), "hello", ",but;"),
            ("us", (), "hello", ",but:"),
            ("us", (), "a", ",but"),
            ("us", (), "hello", ",a"),
            ("us", (), "Alice", ",Bob"),
            ("us", (), "Int", ",String"),
            ("us", (), "FOO", ",and"),
            ("us", (), "camelCase", ",and"),
            ("us", (), "foo_bar", ",and"),
            ("us", (), "yg", ",zg"),
            # Hebrew-on-US words starting with 'ת' (KEY_COMMA), including trailing ','/'ת' & '.'/'ץ'
            ("us", (), "hello", ",khv"),
            ("us", (), "hello", ",uhv"),
            ("us", (), "hello", ",usv"),
            ("us", (), "hello", ",nhs"),
            ("us", (), "hello", ",he"),
            ("us", (), "hello", ",cut"),
            ("us", (), "hello", ",hat"),
            ("us", (), "hello", ",hang"),
            ("us", (), "hello", ",ear"),
            ("us", (), "hello", ",pure"),
            ("us", (), "hello", ",run,"),
            ("us", (), "hello", ",up,"),
            ("us", (), "hello", ",up."),
            # English-on-IL single-quoted word collision ('cut -> ,בוא)
            ("il", (), "שלום", ",בוא"),
            ("il", (), "שלום", ",אם"),
        ]:
            with self.subTest(neg=(lay, ctx, w1, w2)):
                k1 = string_to_keystrokes(w1, lay)
                k2 = string_to_keystrokes(w2, lay)
                if k1 and k2:
                    res = self.det.suggest_space_before_comma_typo(
                        k1, k2, lay, prev_raw_tokens=ctx, check_other_layout=True
                    )
                    self.assertIsNone(
                        res,
                        f"False positive space-before-comma fix on {ctx} {w1!r} {w2!r}: {res}",
                    )

    def test_detect_prefix_defers_for_same_layout_minor_typos(self) -> None:
        """Mid-word layout detection must not corrupt strong same-layout typos into
        unattested/rare other-layout prefixes (e.g. 'ahrd' -> 'שירג' instead of
        letting word-boundary typo correction fix 'ahrd' -> 'hard')."""
        for layout, typed in [
            ("us", "ahrd"),
            ("us", "jmup"),
            ("il", "למןע"),
        ]:
            for ctx in (0, 1):
                with self.subTest(layout=layout, typed=typed, ctx=ctx):
                    ks = string_to_keystrokes(typed, layout)
                    self.assertIsNone(
                        self.det.detect_prefix(ks, layout, ["us", "il"], context_words=ctx),
                        f"Mid-word switch must defer for typo {typed!r} (ctx={ctx})",
                    )

        for layout, typed in [
            ("us", "ufck"),
            ("us", "nrth"),
            ("il", "ביםו"),
            ("il", "ערםי"),
        ]:
            with self.subTest(layout=layout, typed=typed, ctx=1):
                ks = string_to_keystrokes(typed, layout)
                self.assertIsNone(
                    self.det.detect_prefix(ks, layout, ["us", "il"], context_words=1),
                    f"Mid-word switch must defer mid-sentence for typo {typed!r}",
                )

        # Genuine other-layout words still switch live mid-word
        ks_ulrot = string_to_keystrokes("ולראות", "il")
        dec_ulrot = self.det.detect_prefix(ks_ulrot[:5], "us", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_ulrot)
        assert dec_ulrot is not None
        self.assertEqual(dec_ulrot.to_layout, "il")

        ks_omer = string_to_keystrokes("אומר", "il")
        dec_omer = self.det.detect_prefix(ks_omer, "us", ["us", "il"], context_words=1)
        self.assertIsNotNone(dec_omer)
        assert dec_omer is not None
        self.assertEqual(dec_omer.to_text, "אומר")

    def test_detect_prefix_guards_zero_zipf_four_char_prefixes(self) -> None:
        """Path A must not switch mid-word at len=4 when the target prefix is
        unattested as a standalone word (tgt_z == 0.0); it waits for a 5th
        keystroke or Space/Enter."""
        # Zero-Zipf 4-char prefixes stay unswitched at len=4 (including foreign
        # prefix 'aufb' from German 'aufbau' -> 'שוכנ', and partial mistyped words).
        for src, typed in [
            ("us", "aufb"),  # German prefix -> 'שוכנ' (tgt_z=0.0)
            ("us", "kpgn"),  # prefix of 'לפעמים' -> 'לפעמ' (tgt_z=0.0)
            ("il", "כםבו"),  # prefix of 'focus' -> 'focu' (tgt_z=0.0)
        ]:
            for ctx in (0, 1):
                with self.subTest(src=src, typed=typed, ctx=ctx):
                    ks = string_to_keystrokes(typed, src)
                    self.assertIsNone(
                        self.det.detect_prefix(ks, src, ["us", "il"], context_words=ctx),
                        f"Expected len=4 zero-Zipf prefix {typed!r} to wait (ctx={ctx})",
                    )

        # Continuing to the 5th character still switches live mid-word.
        for src, intended in [("us", "לפעמים"), ("il", "focus")]:
            tgt = "il" if src == "us" else "us"
            ks = string_to_keystrokes(intended, tgt)[:5]
            dec = self.det.detect_prefix(ks, src, ["us", "il"], context_words=0)
            self.assertIsNotNone(dec, f"Expected 5-char prefix of {intended!r} to switch")
            assert dec is not None
            self.assertEqual(dec.to_layout, tgt)

        # Common attested 4-char mid-word prefixes still switch at len=4.
        for src, intended in [("us", "שלום"), ("us", "תודה"), ("il", "this"), ("il", "with")]:
            tgt = "il" if src == "us" else "us"
            ks = string_to_keystrokes(intended, tgt)
            dec = self.det.detect_prefix(ks, src, ["us", "il"], context_words=0)
            self.assertIsNotNone(dec, f"Expected common 4-char word {intended!r} to switch")
            assert dec is not None
            self.assertEqual(dec.to_text, intended)

    def test_short_adjacent_sub_trigram_typos_and_safety(self) -> None:
        """2-char adjacent-key substitutions of top English function words (e.g.
        'tp' -> 'to', 'ti' -> 'to', 'pf' -> 'of', 'ia' -> 'is', 'ww' -> 'we') must
        resolve in clear left+right trigram contexts while leaving abbreviations,
        slang, code, Title/UPPER, and foreign phrases untouched."""
        positives = [
            (["we"], "need", "tp", "review", "to review"),
            (["i"], "want", "tp", "check", "to check"),
            (["we"], "tried", "tp", "make", "to make"),
            (["she", "is"], "able", "tp", "find", "to find"),
            (["they", "are"], "ready", "tp", "go", "to go"),
            (["i"], "want", "ti", "go", "to go"),
            (["it", "is"], "going", "ro", "be", "to be"),
            (["he", "is"], "one", "pf", "the", "of the"),
            ([], "it", "ia", "not", "is not"),
            (["i"], "think", "ww", "can", "we can"),
        ]
        for ctx, w0, w1, w2, expected in positives:
            with self.subTest(phrase=f"{' '.join(ctx)} {w0} {w1} {w2}"):
                res = self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0, "us"),
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=ctx,
                )
                self.assertIsNotNone(res, f"Expected fix for {w0} {w1} {w2}")
                assert res is not None
                self.assertEqual(res[0].to_text, expected)
                self.assertEqual(res[1], 1)

        negatives = [
            (["we"], "need", "tp", "now"),
            (["i"], "want", "tp", "now"),
            (["we", "are", "out"], "of", "tp", "today"),
            (["check"], "the", "tp", "rate"),
            (["return"], "the", "tp", "value"),
            (["need"], "to", "TP", "review"),
            (["need"], "to", "Tp", "review"),
            (["do"], "my", "hw", "now"),
            (["he", "is"], "an", "og", "player"),
            (["we", "are"], "working", "ot", "this"),
            (["you"], "can", "od", "on"),
            (["we"], "moved", "to", "ia"),
            (["ich"], "bin", "pf", "hier"),
            (["det"], "er", "ti", "kroner"),
            (["et"], "est", "un", "ti"),
        ]
        for ctx, w0, w1, w2 in negatives:
            with self.subTest(safe=f"{' '.join(ctx)} {w0} {w1} {w2}"):
                res = self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0, "us"),
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=ctx,
                )
                self.assertIsNone(res, f"False positive on {w0} {w1} {w2}")

    def test_canonical_filename_stem_typos_and_zero_fp_safety(self) -> None:
        """Canonical repository/document/config filename stem typos recover cleanly
        across lowercase, ALL-CAPS doc files, and rare-wordfreq noise stems, while
        strictly protecting short developer filenames, real English/technical stems,
        URLs, versions, and code member access."""
        positives = [
            ("readm.md", "readme.md"),
            ("READM.md", "README.md"),
            ("raedme.md", "readme.md"),
            ("REAME.md", "README.md"),
            ("changlog.md", "changelog.md"),
            ("CHANGLOG.md", "CHANGELOG.md"),
            ("licens.txt", "license.txt"),
            ("LICENS.md", "LICENSE.md"),
            ("requirments.txt", "requirements.txt"),
            ("documen.txt", "document.txt"),
            ("packag.json", "package.json"),
            ("securty.md", "security.md"),
            ("SECURTY.md", "SECURITY.md"),
            ("secuirty.md", "security.md"),
            ("contribtuing.md", "contributing.md"),
            ("tsconfg.json", "tsconfig.json"),
            ("pyprojct.toml", "pyproject.toml"),
            ("wranglr.jsonc", "wrangler.jsonc"),
            ("calude.md", "claude.md"),
            ("CALUDE.md", "CLAUDE.md"),
            ("dockefile.md", "dockerfile.md"),
            ("makfile.md", "makefile.md"),
            ("migraton.sql", "migration.sql"),
            ("manifset.json", "manifest.json"),
            ("(readm.md)", "(readme.md)"),
            ("licens.txt.", "license.txt."),
        ]
        for typed, expected in positives:
            with self.subTest(pos=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(res, f"Expected canonical filename fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        negatives = [
            "docs.md", "deps.md", "defs.ts", "reqs.txt", "refs.md", "auth.py",
            "util.py", "utils.ts", "spec.md", "specs.md", "conf.py", "pkg.json",
            "cfg.yml", "src.js", "idx.ts", "api.py", "cli.py", "todo.md",
            "makefiles.md", "licenser.md", "contig.json", "wangler.json",
            "claure.md", "schem.md", "agent.md", "claud.md", "agents.md",
            "AGENTS.md", "README.md", "CLAUDE.md", "LICENSE.md", "CHANGELOG.md",
            "res.json", "response.json", "self.items", "v0.2.0", "retype.uriv.me",
            "github.com", "foo.bar", ".env", "a.md", "API.md", "CLI.md", "DOCS.md",
            "myAgent.md", "fooBar.ts", "READM.MD",
        ]
        for safe in negatives:
            with self.subTest(safe=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                    f"False positive filename fix on {safe!r}",
                )

    def test_il_to_us_internal_sofit_acronym_switch_and_zero_fp_safety(self) -> None:
        """Sentence-start 4+ char consonant-heavy English acronyms/words typed in Hebrew
        that produce an impossible internal final letter (sofit) should switch to US
        when both raw and medial-normalized Hebrew are strictly OOV, while protecting
        Hebrew medial-sofit typos, geresh abbreviations, and mid-Hebrew sentences."""
        for en_word in ("glhf", "iscsi", "intj", "bcoz", "lvmh", "isbns", "glhf:"):
            with self.subTest(pos=en_word):
                ks = string_to_keystrokes(en_word, "us")
                dec = self.det.detect(ks, "il", ["us", "il"], context_words=0)
                self.assertIsNotNone(dec, f"Expected IL->US switch for {en_word!r}")
                assert dec is not None
                self.assertEqual(dec.to_layout, "us")
                self.assertEqual(dec.to_text, en_word)

        # Mid-Hebrew sentence (context_words >= 1) and Hebrew medial-sofit typos / geresh stay safe
        for il_safe, ctx in (
            ("םהר", 0),   # medial typo of 'מהר'
            ("ןהר", 0),   # medial typo of 'נהר'
            ("םזו", 0),   # medial typo of 'מזו'
            ("ןקב", 0),   # medial typo of 'נקב'
            ("אם'", 0),   # Hebrew geresh abbreviation
            ("גם'", 0),   # Hebrew geresh abbreviation
            ("עךיכ", 1),  # mid-Hebrew sentence stays conservative
            ("ךהצי", 1),  # mid-Hebrew sentence stays conservative
        ):
            with self.subTest(safe=(il_safe, ctx)):
                ks = string_to_keystrokes(il_safe, "il")
                dec = self.det.detect(ks, "il", ["us", "il"], context_words=ctx)
                self.assertIsNone(dec, f"False positive IL->US switch on {il_safe!r} (ctx={ctx})")

    def test_between_graze_swap_and_lead_echo_head_swap_zero_fp(self) -> None:
        """2-edit typos combining an internal swap with a between-pair adjacent-key graze
        (e.g. 'proiuvdes' -> 'provides') or a leading-bigram echo + initial-pair swap
        (e.g. 'hiwthin' -> 'within', 'mebcome' -> 'become') recover cleanly while
        strictly protecting foreign surnames, rare English words, filenames, and code."""
        positives = [
            ("proiuvdes", "provides"),
            ("arrvuies", "arrives"),
            ("servcuies", "services"),
            ("devcuies", "devices"),
            ("survvuies", "survives"),
            ("hiwthin", "within"),
            ("mebcome", "become"),
            ("rtsart", "start"),
            ("eosmeone", "someone"),
            ("ieblieve", "believe"),
            ("cesrvice", "service"),
            ("vesveral", "several"),
        ]
        for typed, expected in positives:
            with self.subTest(pos=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(res, f"Expected 2-edit recovery for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        negatives = [
            "huttner", "haselton", "oilwell", "marinho", "dazedly",
            "figueras", "krisztina", "candeias", "delporte", "efteling", "cerastes",
            "proiuvdes.py", "hiwthin.md", "PROIUVDES", "HIWTHIN",
        ]
        for safe in negatives:
            with self.subTest(safe=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                    f"False positive 2-edit fix on {safe!r}",
                )

    def test_shorter_between_graze_swap_superlative_and_trigram_echo_zero_fp(self) -> None:
        """6-7 char between-graze swaps (e.g. 'difrve' -> 'drive'),
        OOV -st -> -est superlative omissions (e.g. 'loudst' -> 'loudest'), and
        contextual strictly non-adjacent internal-echo web-noise function words
        (e.g. 'in tehe room' -> 'the') recover cleanly while protecting real words,
        code identifiers, slang, and stretched expressive letters."""
        # 1) 6-7 char between-graze swaps
        for typed, expected in (
            ("difrve", "drive"),
            ("podrve", "prove"),
            ("srdeve", "serve"),
            ("widrte", "write"),
            ("paklce", "place"),
            ("sabhre", "share"),
            ("cabhnge", "change"),
            ("cabhrge", "charge"),
        ):
            with self.subTest(graze67=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(res, f"Expected 6-7 char between-graze fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        # 2) OOV -st -> -est superlative omissions
        for typed, expected in (
            ("loudst", "loudest"),
            ("poorst", "poorest"),
            ("highst", "highest"),
            ("greatst", "greatest"),
            ("cheapst", "cheapest"),
            ("fastst", "fastest"),
        ):
            with self.subTest(superlative=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(res, f"Expected superlative -est fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        # Safety: filenames, ALL-CAPS, TitleCase, code identifiers stay untouched
        for safe in (
            "difrve.py", "loudst.txt", "DIFRVE", "LOUDST", "Difrve", "Loudst",
            "testst", "listst", "postst", "castst", "lstat", "fstat",
        ):
            with self.subTest(safe_isolated=safe):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                    f"False positive fix on {safe!r}",
                )

        # 3) Contextual strictly non-adjacent internal-echo web-noise function words
        resolver = self.det._ctx_resolvers["us"]
        for prev, word, nxt, expected in (
            (["what", "is"], "tehe", "best", "the"),
            (["in"], "tehe", "room", "the"),
            (["at"], "tehe", "same", "the"),
            (["for"], "thte", "win", "the"),
            (["go"], "fror", "it", "for"),
        ):
            with self.subTest(tri=(prev, word, nxt)):
                sug = resolver.resolve_trigram(prev, word, nxt)
                self.assertIsNotNone(sug, f"Expected trigram echo fix for {prev} {word} {nxt}")
                assert sug is not None
                self.assertEqual(sug.target, expected)

        # Safety: expressive slang & doubled-letter stretching stay untouched
        for prev, word, nxt in (
            (["haha"], "tehe", "that"),
            (["lol"], "tehe", "sorry"),
            (["if"], "yoou", "can"),
            (["is"], "thhe", "best"),
        ):
            with self.subTest(tri_safe=(prev, word, nxt)):
                self.assertIsNone(
                    resolver.resolve_trigram(prev, word, nxt),
                    f"False positive trigram fix on {prev} {word} {nxt}",
                )

    def test_prose_subject_leading_echo_ed_verb_zero_fp(self) -> None:
        """OOV leading anticipatory-echo insertions on past-tense '-ed' verbs right after
        clear English prose subjects/auxiliaries (e.g. 'we sfinished' -> 'we finished',
        'i dstarted' -> 'i started') recover cleanly while protecting code identifiers,
        filenames, capitalized tokens, non-echo prefixes, and real words."""
        positives = [
            (["we"], "sfinished", "finished"),
            (["i"], "dstarted", "started"),
            (["they"], "cdecided", "decided"),
            (["just"], "kchecked", "checked"),
            (["she"], "eworked", "worked"),
            (["he"], "lcalled", "called"),
            (["we"], "stested", "tested"),
            (["we"], "sfinished.", "finished."),
        ]
        for prev, typed, expected in positives:
            with self.subTest(pos=(prev, typed)):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(prev[-1], "us"),
                    string_to_keystrokes(typed, "us"),
                    "us",
                    prev_context_words=prev[:-1],
                )
                self.assertIsNotNone(res, f"Expected lead-echo -ed fix for {prev} {typed!r}")
                assert res is not None
                self.assertEqual(res[0].to_text, expected)

        negatives = [
            (["def"], "sfinished"),
            (["import"], "dstarted"),
            (["we"], "sfinished.py"),
            (["we"], "Sfinished"),
            (["we"], "SFINISHED"),
            (["we"], "unfinished"),
            (["we"], "restarted"),
            (["we"], "zfinished"),
        ]
        for prev, safe in negatives:
            with self.subTest(neg=(prev, safe)):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(prev[-1], "us"),
                    string_to_keystrokes(safe, "us"),
                    "us",
                    prev_context_words=prev[:-1],
                )
                self.assertIsNone(res, f"False positive lead-echo fix on {prev} {safe!r}")

    def test_hebrew_internal_sofit_graze_medium_zipf_zero_fp(self) -> None:
        """7+ char OOV Hebrew words with a single strictly-internal impossible final-form
        letter (sofit) adjacent to a neighbor recover medium-frequency Hebrew targets
        (2.0 <= zipf < 2.8) while protecting Hebrew missing-space pairs, wrong-sofit
        medial typos, and English words typed on the Israeli layout."""
        positives = [
            ("איקרוןס", "איקרוס"),
            ("באיפךור", "באיפור"),
            ("בברכתךו", "בברכתו"),
            ("בדויוןת", "בדויות"),
            ("בהסתךרת", "בהסתרת"),
        ]
        for typed, expected in positives:
            with self.subTest(pos=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "il"), "il")
                self.assertIsNotNone(res, f"Expected Hebrew internal-sofit graze fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        negatives = [
            "שלוםלך",
            "איןבעיה",
            "םישנא",
            "ןמזה",
        ]
        for safe in negatives:
            with self.subTest(neg=safe):
                res = self.det.suggest_minor_typo(string_to_keystrokes(safe, "il"), "il")
                self.assertIsNone(res, f"False positive Hebrew sofit-graze fix on {safe!r}")

    def test_seven_char_compound_adjacent_swap_zero_fp(self) -> None:
        """7-char lowercase OOV single adjacent-swap into an attested 7-char (3+4 or 4+3)
        English compound recovers typos (including with trailing punctuation) while protecting
        unattested synthetic compounds, deep word prefixes, Title-Case names, and words with
        high-frequency 1-edit deletion/substitution rivals."""
        positives = [
            ("drywlal", "drywall"),
            ("drywlal,", "drywall,"),
            ("dryawll", "drywall"),
            ("dryawll,", "drywall,"),
            ("airdorp", "airdrop"),
            ("subtsak", "subtask"),
            ("ovrefit", "overfit"),
            ("keyohle", "keyhole"),
            ("cutoevr", "cutover"),
        ]
        for typed, expected in positives:
            with self.subTest(pos=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(res, f"Expected 7-char compound swap fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)
                self.assertEqual(res.kind, "swap")

        # Must not hijack 1-edit fat-finger typos of common words into rare compounds
        win = self.det.suggest_minor_typo(string_to_keystrokes("winrdow", "us"), "us")
        self.assertIsNotNone(win)
        assert win is not None
        self.assertEqual(win.to_text, "window")

        negatives = [
            "gnudate",
            "handcra",
            "Drywlal",
            "aslsess",
            "losisng",
            "DRYWLAL",
        ]
        for safe in negatives:
            with self.subTest(neg=safe):
                res = self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us")
                self.assertIsNone(res, f"False positive 7-char compound swap on {safe!r}")

    def test_short_two_char_swap_right_context_zero_fp(self) -> None:
        """2-char lowercase English adjacent-swap lookahead resolves high-confidence
        subject/function swaps at sentence start and mid-sentence while protecting
        interjections, slang, acronyms, uppercase/Title-Case, and code predecessors."""
        positives = [
            ([], "ew", "have", "we have"),
            ([], "ew", "are", "we are"),
            ([], "ew", "need", "we need"),
            ([], "ew", "should", "we should"),
            ([], "ew", "can", "we can"),
            ([], "ew", "will", "we will"),
            ([], "ew", "were", "we were"),
            ([], "ew", "got", "we got"),
            (["so"], "ew", "did", "we did"),
            (["and"], "ew", "are", "we are"),
            (["if"], "ew", "can", "we can"),
            (["will"], "eb", "able", "be able"),
            (["it", "will"], "eb", "a", "be a"),
            (["was", "done"], "yb", "the", "by the"),
        ]
        for prev, w1, w2, expected in positives:
            with self.subTest(pos=(prev, w1, w2)):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev,
                )
                self.assertIsNotNone(res, f"Expected 2-char swap fix for {prev} {w1!r} {w2!r}")
                assert res is not None
                self.assertTrue(res[1])
                self.assertEqual(res[0].to_text, expected)

        negatives = [
            ([], "ew", "gross"),
            ([], "ew", "no"),
            ([], "ew", "what"),
            ([], "ew", "that"),
            ([], "ew", "why"),
            ([], "ew", "stop"),
            ([], "ew", "really"),
            ([], "ew", "i"),
            (["oh"], "ew", "gross"),
            (["said"], "ew", "no"),
            ([], "Ew", "have"),
            ([], "EW", "ARE"),
            ([], "fo", "sho"),
            ([], "fo", "real"),
            (["need"], "ot", "pay"),
            (["working"], "ot", "this"),
            (["can"], "od", "on"),
            (["pure"], "ro", "water"),
            (["at"], "eb", "games"),
            (["win32"], "ew", "are"),
        ]
        for prev, w1, w2 in negatives:
            with self.subTest(neg=(prev, w1, w2)):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev,
                )
                self.assertIsNone(res, f"False positive 2-char swap on {prev} {w1!r} {w2!r}")



    def test_uneng_swap_trigram_and_numeric_right_context_zero_fp(self) -> None:
        """Un-English 4-6 char single adjacent swaps (e.g. lowercase acronym 'lsat' -> 'last')
        resolve via ContextGRU-LM trigram context before time nouns and clean 1-2 digit integers,
        while protecting real exam/acronym mentions, uppercase/Title-Case, 3-4 digit test scores,
        and numeric technical phrases."""
        positives = [
            (["in"], "the", "lsat", "48", "last 48"),
            (["in"], "the", "lsat", "48,", "last 48,"),
            (["over"], "the", "lsat", "10", "last 10"),
            (["we"], "met", "lsat", "night", "last night"),
            (["in"], "the", "lsat", "time", "last time"),
        ]
        for prev, w0, w1, w2, expected in positives:
            with self.subTest(pos=(prev, w0, w1, w2)):
                res = self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0, "us"),
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev,
                )
                self.assertIsNotNone(res, f"Expected trigram swap fix for {prev} {w0} {w1!r} {w2!r}")
                assert res is not None
                self.assertEqual(res[1], 1)
                self.assertEqual(res[0].to_text, expected)

        negatives = [
            (["taking"], "the", "lsat", "exam"),
            (["taking"], "the", "lsat", "in"),
            (["taking"], "the", "lsat", "next"),
            (["study", "for"], "the", "lsat", "test"),
            ([], "my", "lsat", "score"),
            (["a"], "good", "lsat", "score"),
            ([], "his", "lsat", "prep"),
            (["passed"], "the", "lsat", "with"),
            (["on"], "the", "lsat", "and"),
            ([], "scored", "lsat", "170"),
            ([], "my", "lsat", "165"),
            ([], "with", "lsat", "175"),
            (["got"], "an", "lsat", "170"),
            (["on"], "the", "lsat", "170"),
            (["in"], "the", "LSAT", "48"),
            (["in"], "the", "Lsat", "48"),
            (["encode"], "in", "utf", "8"),
            (["hash"], "with", "sha", "256"),
            (["in"], "the", "top", "10"),
            ([], "the", "top", "5"),
            ([], "over", "http", "2"),
            ([], "on", "port", "80"),
        ]
        for prev, w0, w1, w2 in negatives:
            with self.subTest(neg=(prev, w0, w1, w2)):
                res = self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(w0, "us"),
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev,
                )
                self.assertIsNone(res, f"False positive trigram fix on {prev} {w0} {w1!r} {w2!r}")

    def test_adjacent_semicolon_to_l_substitution_zero_fp(self) -> None:
        """Adjacent-key ';' typed in place of 'l' on US QWERTY fixes both leading
        (';ook' -> 'look', ";et's" -> "let's", ';ocal' -> 'local', ';ittle' -> 'little')
        and mid-word ('p;ease' -> 'please', 'a;ready' -> 'already', 'rea;ly' -> 'really',
        "we';l" -> "we'll") slips while protecting code, comments, emoticons, real-word
        remainders, two-word semicolon joins, and trailing/repeated semicolons."""
        positives = [
            (";et's", "let's"),
            (";et's,", "let's,"),
            ("(;et's", "(let's"),
            (";ook", "look"),
            (";ittle", "little"),
            (";ocal", "local"),
            (";ater", "later"),
            (";evel", "level"),
            (";ikely", "likely"),
            (";ooking", "looking"),
            (";imit", "limit"),
            (";aunch", "launch"),
            (";ength", "length"),
            ("p;ease", "please"),
            ("P;ease", "Please"),
            ("a;ready", "already"),
            ("A;ready", "Already"),
            ("a;ways", "always"),
            ("rea;ly", "really"),
            ("probab;y", "probably"),
            ("bui;d", "build"),
            ("cou;d", "could"),
            ("wou;d", "would"),
            ("shou;d", "should"),
            ("examp;e", "example"),
            ("resu;ts", "results"),
            ("prob;em", "problem"),
            ("we';l", "we'll"),
            ("you';l", "you'll"),
            ("they';l", "they'll"),
        ]
        for typed, expected in positives:
            with self.subTest(pos=typed):
                ks = string_to_keystrokes(typed, "us")
                res = self.det.suggest_minor_typo(ks, "us")
                self.assertIsNotNone(res, f"Expected ';->l' fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        # Existing stray-insert ';' rules continue to delete grazed ';' next to l/p/o/'
        for typed, expected in [
            ("l;ike", "like"),
            ("reall;y", "really"),
            ("let;'s", "let's"),
            ("p;ay", "pay"),
            ("fi;le", "file"),
            ("do;ne", "done"),
            ("fi;led", "filed"),
            ("sp;it", "spit"),
        ]:
            with self.subTest(stray_insert=typed):
                ks = string_to_keystrokes(typed, "us")
                res = self.det.suggest_minor_typo(ks, "us")
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.kind, "insert")
                self.assertEqual(res.to_text, expected)

        # Zero-FP negatives: comments, real-word remainders, code, emoticons, trailing/multi ';'
        negatives = [
            ";end", ";else", ";and", ";all", ";ink", ";ate", ";earn", ";east",
            ";ast", ";ord", ";oop", ";aws", ";oss", ";et", ";ib", ";og",
            ";ive", ";ist", ";ike", ";abel", ";uke", ";eft", ";comment", ";todo",
            ";let", ";loop", ";list", ";load", ";local", ";log", ";Let's",
            ";Et's", ";ET'S", ";LOCAL", ";;et's", ";et's;", ";)", ";-)", ";p",
            ";d", ":et's", "well;", "return;", "let's;", "foo;",
            "foo;bar", "out;put", "a;b", "o;d",
            "c;i", "f;y", "if;fi", "go;to", "is;and", "we;come", "know;edge",
            "re;ease", "ta;king", "wa;king", "wor;d",
            "he;lo", "co;or", "po;ice", "so;id", "be;ow", "go;den",
            "a;so", "fi;e", "wi;l", "on;y", "he;p", "we;l",
            "P;EASE", "A;READY", "p;Ease", "a;Ready", "foo;bar;baz",
        ]
        for typed in negatives:
            with self.subTest(neg=typed):
                ks = string_to_keystrokes(typed, "us")
                if ks:
                    res = self.det.suggest_minor_typo(ks, "us")
                    self.assertIsNone(res, f"False positive ';->l' fix on {typed!r}: {res}")

    def test_four_char_leading_adjacent_web_typo_zero_fp(self) -> None:
        """4-char leading adjacent-key fat-finger insertion with low-Zipf web-noise frequency
        (0 < cur_z <= 1.4, cur_lm <= -3.30, Δlm >= 1.50, z >= 6.5, no DL=1 rival >= 5.0)
        fixes 'nbut' -> 'but', 'fthe' -> 'the', 'rthe' -> 'the' while protecting 'qand',
        Title/UPPER, and real 4-letter words/names."""
        for typed, expected in [
            ("nbut", "but"),
            ("fthe", "the"),
            ("rthe", "the"),
            ("vbut", "but"),
            ("gbut", "but"),
            ("hbut", "but"),
        ]:
            with self.subTest(pos=typed):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
                self.assertIsNotNone(res, f"Expected leading adjacent fix for {typed!r}")
                self.assertEqual(res.to_text, expected)
                self.assertEqual(res.kind, "insert")

        for safe in (
            "qand",
            "Nbut",
            "NBUT",
            "Fthe",
            "Rthe",
            "kand",
            "sand",
            "band",
            "hand",
            "land",
            "wand",
            "mbut",
            "fnot",
            "tfor",
        ):
            with self.subTest(neg=safe):
                res = self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us")
                self.assertIsNone(res, f"False positive leading adjacent fix on {safe!r}: {res}")

        # Shifted-space pairs with a truncated single-letter non-word ('o fthe', 'o rthe', 'fo rthe')
        # must still advertise insert override so space-shift wins over single-word leading-insert.
        for prev_w, cur_w, expected in [
            ("o", "fthe", "of the"),
            ("o", "rthe", "or the"),
            ("fo", "rthe", "for the"),
        ]:
            with self.subTest(space_shift=f"{prev_w} {cur_w}"):
                sp = self.det.suggest_space_shift_typo(
                    string_to_keystrokes(prev_w, "us"),
                    string_to_keystrokes(cur_w, "us"),
                    "us",
                )
                self.assertIsNotNone(sp)
                self.assertEqual(sp.to_text, expected)
                self.assertIn("insert", sp.override_kinds)

    def test_modern_en_vocab_supplement_zero_fp(self) -> None:
        """Curated post-2022 modern English tech/AI vocabulary supplement fixes typos into
        modern terms (e.g. 'depesesek' -> 'deepseek', 'chatgtp' -> 'chatgpt',
        'supabse' -> 'supabase', 'vercle' -> 'vercel', 'ollmaa' -> 'ollama') with zero FPs."""
        import wordfreq
        from retype.keyboard_align import MODERN_EN_SUPPLEMENT

        # Structural invariants on the curated supplement
        self.assertGreaterEqual(len(MODERN_EN_SUPPLEMENT), 15)
        self.assertLessEqual(len(MODERN_EN_SUPPLEMENT), 30)
        for word, z in MODERN_EN_SUPPLEMENT.items():
            self.assertTrue(word.isascii() and word.isalpha() and word.islower(), word)
            self.assertGreaterEqual(len(word), 6, word)
            self.assertLessEqual(z, 4.0, word)
            self.assertLess(wordfreq.zipf_frequency(word, "en"), z, word)

        # Excluded collision-prone words must not be in the supplement
        for excluded in (
            "pydantic", "qwen", "grok", "bun", "vite",
            "mistral", "cursor", "claude", "whisper", "stable",
        ):
            self.assertNotIn(excluded, MODERN_EN_SUPPLEMENT)

        # Positive typo fixes into modern vocabulary
        for typed, expected in [
            ("depesesek", "deepseek"),
            ("chatgtp", "chatgpt"),
            ("chtagpt", "chatgpt"),
            ("supabse", "supabase"),
            ("vercle", "vercel"),
            ("ollmaa", "ollama"),
            ("midjounrey", "midjourney"),
            ("fastpai", "fastapi"),
            ("nextsj", "nextjs"),
            ("langchian", "langchain"),
            ("huggingfcace", "huggingface"),
            ("anthorpic", "anthropic"),
            ("posthgo", "posthog"),
            ("clickhosue", "clickhouse"),
            ("openruoter", "openrouter"),
            ("elevenlbass", "elevenlabs"),
        ]:
            with self.subTest(pos=typed):
                ks = string_to_keystrokes(typed, "us")
                res = self.det.suggest_minor_typo(ks, "us")
                self.assertIsNotNone(res, f"Expected modern vocab fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        # Every supplement word itself stays untouched and stays in US layout
        for word in sorted(MODERN_EN_SUPPLEMENT):
            with self.subTest(self_protect=word):
                ks = string_to_keystrokes(word, "us")
                self.assertIsNone(self.det.suggest_minor_typo(ks, "us"))
                self.assertIsNone(self.det.detect(ks, "us", ["us", "il"]))

        # Zero-FP negatives: neighbors, excluded terms, and inflected/app derivatives
        for safe in (
            "llama", "openair", "openal", "tercel", "vergel", "nexts", "anthropoid",
            "pydantic", "pedantic", "qwen", "grok", "mistral", "cursor", "claude",
            "whisper", "stable", "deepseeks", "chatgpts", "supabasedb", "vercelapp",
            "ollamapull", "nextjsapp", "fastapipy",
        ):
            with self.subTest(neg=safe):
                res = self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us")
                self.assertIsNone(res, f"False positive modern-vocab fix on {safe!r}: {res}")

    def test_multi_double_run_shifted_double_zero_fp(self) -> None:
        """Generalized multi-double-run shifted-double recovery (abb <-> aab, same dedup
        skeleton, same length, Hamming distance 1) fixes 'deppseek' -> 'deepseek',
        'frrewheel' -> 'freewheel', 'deppfreeze' -> 'deepfreeze', 'sllepless' -> 'sleepless',
        'addresedd' -> 'addressed', and 'commiitee' -> 'committee' with zero FPs."""
        for typed, expected in [
            ("deppseek", "deepseek"),
            ("frrewheel", "freewheel"),
            ("deppfreeze", "deepfreeze"),
            ("sllepless", "sleepless"),
            ("addresedd", "addressed"),
            ("commiitee", "committee"),
            # Existing single-double shifted-double and repeat non-regressions
            ("schhol", "school"),
            ("sttret", "street"),
            ("paywwal", "paywall"),
            ("beekkeeper", "beekeeper"),
        ]:
            with self.subTest(pos=typed):
                ks = string_to_keystrokes(typed, "us")
                res = self.det.suggest_minor_typo(ks, "us")
                self.assertIsNotNone(res, f"Expected shifted-double fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        for safe in (
            "Deppseek", "DEPPSEEK", "Frrewheel", "FRREWHEEL", "Deppfreeze",
            "deepseek", "freewheel", "deepfreeze", "sleepless", "addressed",
            "committee", "beekeeper", "bookkeeper", "balloon", "coffee",
            "llvmmemory", "sshmapped", "ttcpprobe", "ddockertag", "ooauthtoken",
            "kkafkatopic", "nnginxconf",
        ):
            with self.subTest(neg=safe):
                res = self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us")
                self.assertIsNone(res, f"False positive shifted-double fix on {safe!r}: {res}")

    def test_trailing_single_consonant_space_merge_zero_fp(self) -> None:
        """Accidental space right before the trailing consonant of a common English word
        (len(l1)>=4, len(l2)==1, consonant outside a/e/i/o/u/x/y/z, z1<=1.8, zm>=4.0)
        merges cleanly (e.g. 'documen t' -> 'document', 'contex t' -> 'context') while
        preserving vowels/coordinates, Latin-script conjunctions, initials, code/CLI,
        and valid English words."""
        for w1, w2, expected in [
            ("documen", "t", "document"),
            ("contex", "t", "context"),
            ("defaul", "t", "default"),
            ("correc", "t", "correct"),
            ("comman", "d", "command"),
            ("functio", "n", "function"),
            ("progres", "s", "progress"),
            ("reques", "t", "request"),
            ("submi", "t", "submit"),
            ("commi", "t", "commit"),
            ("keyboar", "d", "keyboard"),
            ("passwor", "d", "password"),
            ("testin", "g", "testing"),
            ("Documen", "t", "Document"),
            ("Contex", "t", "Context"),
            ("contex", "t.", "context."),
            ("documen", "t,", "document,"),
        ]:
            with self.subTest(pos=f"{w1} {w2}"):
                res = self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                )
                self.assertIsNotNone(res, f"Expected trailing-consonant merge for {w1!r} {w2!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)
                self.assertEqual(res.kind, "space")

        for w1, w2 in [
            # Excluded trailing vowels & math coordinates in [4.0, 4.8) (also protects ES/FR/IT/PT a/e/i/o/u/y)
            ("formul", "a"),
            ("troubl", "e"),
            ("delh", "i"),
            ("toront", "o"),
            ("burea", "u"),
            ("phoeni", "x"),
            ("legac", "y"),
            ("entr", "y"),
            ("quart", "z"),
            ("pabl", "o"),
            ("sant", "a"),
            ("fuent", "e"),
            ("matri", "x"),
            # Real English words (z1 > 1.8) + trailing consonant
            ("plan", "t"),
            ("star", "t"),
            ("char", "t"),
            ("part", "s"),
            ("mode", "l"),
            ("node", "s"),
            ("step", "s"),
            ("item", "s"),
            ("port", "s"),
            ("work", "s"),
            ("test", "s"),
            # Uppercase initials / designations / casing guards
            ("documen", "T"),
            ("Documen", "T"),
            ("John", "D"),
            ("Plan", "B"),
            ("Vitamin", "C"),
            ("Section", "D"),
            ("DOCUMEN", "t"),
            ("myDocumen", "t"),
            # Short stems (len(l1) < 4)
            ("fo", "r"),
            ("myt", "h"),
            ("fle", "w"),
            # CLI / code identifiers & flags
            ("ctrl", "c"),
            ("ctrl", "v"),
            ("ctrl", "s"),
            ("chmod", "x"),
            ("chmod", "r"),
            ("grep", "r"),
            ("rsync", "a"),
            ("pytest", "k"),
            ("--documen", "t"),
            # Below zm >= 4.0 threshold
            ("mergin", "g"),
            ("backen", "d"),
            ("revisio", "n"),
        ]:
            with self.subTest(neg=f"{w1} {w2}"):
                res = self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                )
                self.assertIsNone(
                    res,
                    f"False positive trailing-consonant merge on {w1!r} {w2!r}: {res}",
                )

    def test_single_word_apostrophe_oov_sub_split_and_hyphen_prefix_fixes_and_safety(self) -> None:
        """Unit positive & negative safety checks for 'ist's'/'sisn't'/'odens't', 'stucj',
        'singlee', 'filledwith', Hebrew 8+ char non-morph swap 'אווטמציה', IL hyphen prefix
        peeling '-ערקקמ', and 'dependebot'/'dependabot' safety."""
        for lay, typed, expected in [
            ("us", "stucj", "stuck"),
            ("us", "ist's", "it's"),
            ("us", "sisn't", "isn't"),
            ("us", "odens't", "doesn't"),
            ("us", "singlee", "single"),
            ("il", "אווטמציה", "אוטומציה"),
        ]:
            with self.subTest(minor=(lay, typed)):
                res = self.det.suggest_minor_typo(string_to_keystrokes(typed, lay), lay)
                self.assertIsNotNone(res, f"Expected minor typo fix for {typed!r}")
                assert res is not None
                self.assertEqual(res.to_text, expected)

        split_res = self.det.suggest_missing_space_typo(
            string_to_keystrokes("filledwith", "us"), "us"
        )
        self.assertIsNotNone(split_res)
        assert split_res is not None
        self.assertEqual(split_res.to_text, "filled with")

        dec_hy = self.det.detect(string_to_keystrokes("-ערקקמ", "il"), "il", ["us", "il"])
        self.assertIsNotNone(dec_hy)
        assert dec_hy is not None
        self.assertEqual(dec_hy.to_layout, "us")
        self.assertEqual(dec_hy.to_text, "-green")

        for safe_en in (
            "xkill", "xauth", "fstat", "ctime",
            "sit's", "lest's", "IST's", "list's", "first's", "want's", "shan't",
            "employee", "trainee", "tailscale", "posthog", "redport", "listgen",
            "dependabot", "dependebot",
        ):
            with self.subTest(neg_us=safe_en):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_en, "us"), "us"),
                    f"False positive suggest_minor_typo on {safe_en!r}",
                )
                self.assertIsNone(
                    self.det.suggest_missing_space_typo(string_to_keystrokes(safe_en, "us"), "us"),
                    f"False positive suggest_missing_space_typo on {safe_en!r}",
                )

        for safe_split in ("keyboard", "workstation", "download", "understand", "filled"):
            with self.subTest(neg_split=safe_split):
                self.assertIsNone(
                    self.det.suggest_missing_space_typo(string_to_keystrokes(safe_split, "us"), "us"),
                    f"False positive split on {safe_split!r}",
                )

        for safe_il in ("במכניסים", "הושלישית"):
            with self.subTest(neg_il=safe_il):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_il, "il"), "il"),
                    f"False positive Hebrew morph-protected swap on {safe_il!r}",
                )

        for lay, safe_flag in [
            ("il", "-שלום"),
            ("il", "--ערקקמ"),
            ("il", "-כן"),
            ("il", "-שפן"),
            ("us", "-rf"),
            ("us", "-la"),
            ("us", "-v"),
        ]:
            with self.subTest(neg_flag=(lay, safe_flag)):
                self.assertIsNone(
                    self.det.detect(string_to_keystrokes(safe_flag, lay), lay, ["us", "il"]),
                    f"False positive layout switch on hyphenated token {safe_flag!r}",
                )

    def test_hebrew_space_shift_and_english_1x1_context_safety(self) -> None:
        """Hebrew single-letter context space shift ('עכשיו עניתי ע לזה' -> 'על זה')
        and English 1+1 trigram merge ('take from single source o f truth' -> 'of truth'),
        with letter-index and variable/option reference protections."""
        ss_he = self.det.suggest_space_shift_typo(
            string_to_keystrokes("ע", "il"),
            string_to_keystrokes("לזה", "il"),
            "il",
            prev_context_words=("עכשיו", "עניתי"),
        )
        self.assertIsNotNone(ss_he)
        assert ss_he is not None
        self.assertEqual(ss_he.to_text, "על זה")

        for prev_he in ("סעיף", "עמוד", "בסעיף", "אות"):
            with self.subTest(neg_he_ss=prev_he):
                self.assertIsNone(
                    self.det.suggest_space_shift_typo(
                        string_to_keystrokes("ע", "il"),
                        string_to_keystrokes("לזה", "il"),
                        "il",
                        prev_context_words=(prev_he,),
                    ),
                    f"False positive Hebrew space shift after {prev_he!r}",
                )

        tri_1x1 = self.det.suggest_trigram_context_typo(
            string_to_keystrokes("o", "us"),
            string_to_keystrokes("f", "us"),
            string_to_keystrokes("truth", "us"),
            "us",
            prev_context_words=("take", "from", "single", "source"),
        )
        self.assertIsNotNone(tri_1x1)
        assert tri_1x1 is not None
        self.assertEqual(tri_1x1[0].to_text, "of truth")
        self.assertEqual(tri_1x1[1], 2)

        for prev_1x1, w0, w1, w2 in [
            (("option",), "o", "f", "is"),
            (("plan",), "b", "e", "ready"),
            (("values",), "x", "y", "are"),
            (("for",), "i", "n", "range"),
            (("letter",), "o", "f", "the"),
            (("flag",), "o", "n", "is"),
        ]:
            with self.subTest(neg_1x1=(prev_1x1, w0, w1, w2)):
                self.assertIsNone(
                    self.det.suggest_trigram_context_typo(
                        string_to_keystrokes(w0, "us"),
                        string_to_keystrokes(w1, "us"),
                        string_to_keystrokes(w2, "us"),
                        "us",
                        prev_context_words=prev_1x1,
                    ),
                    f"False positive 1+1 merge on {prev_1x1} {w0} {w1} {w2}",
                )

    def test_triaged_reports_126_to_160_detector_and_safety(self) -> None:
        """Regression + zero-FP safety checks for triaged reports #126-#160:
        - #126: US prefix detector abstains on comma-terminated slang ('jsr,', 'cpu,', 'tbh,')
          while full-word detection still switches real Hebrew words with comma ('vrn,').
        - #129/#131: 6-char rot3 ('stipre' -> 'stripe') and lower-Zipf long anagram ('epxlinaer' -> 'explainer').
        - #142: hardware-mashed 2-char stem `'s` swaps ('ti's' -> 'it's', 'eh's' -> 'he's'); unmashed/title stay None.
        - #144: spaced apostrophe contractions ('that 's' -> 'that's', 'don 't' -> 'don't', etc.) + quote safety.
        - #146: silent-e + '-ing' ('manageing' -> 'managing') while protecting exceptions ('ageing', 'dyeing', etc.).
        - #149: hardware-mashed 5-char trailing graze ('pagef' -> 'page'); unmashed/non-trailing mash stay None.
        - #152: internal '[' bracket graze ('exp[loratory,', 'dep[recated') + 'wit hteh' -> 'with the' while protecting arrays.
        - #153: Hebrew back-correction for low-Zipf/short words ('dga' -> 'געש').
        - #160: 5-char internal insertion ('whajt' -> 'what') while protecting real 5-char words."""
        # #126: prefix abstains on comma-terminated US slang, full-word switches real HE word with comma
        for us_comma in ("jsr,", "cpu,", "tbh,"):
            with self.subTest(neg_prefix_comma=us_comma):
                self.assertIsNone(
                    self.det.detect_prefix(
                        string_to_keystrokes(us_comma, "us"), "us", ["us", "il"], context_words=1
                    )
                )
        sw_he_comma = self.det.detect(
            string_to_keystrokes("vrn,", "us"), "us", ["us", "il"], context_words=1
        )
        self.assertIsNotNone(sw_he_comma)
        assert sw_he_comma is not None
        self.assertEqual(sw_he_comma.to_layout, "il")
        self.assertEqual(sw_he_comma.to_text, "הרמת")

        # #129 & #131: rot3 ('stipre' -> 'stripe') and 8+ char anagram ('epxlinaer' -> 'explainer')
        for raw, expected in [("stipre", "stripe"), ("epxlinaer", "explainer")]:
            with self.subTest(rollover=raw):
                res = self.det.suggest_minor_typo(string_to_keystrokes(raw, "us"), "us")
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.kind, "rollover")
                self.assertEqual(res.to_text, expected)
        for safe_r in ("sublet", "settop", "forbit", "preact", "strset"):
            with self.subTest(neg_rot=safe_r):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_r, "us"), "us")
                )

        # #142: hardware-mashed 2-char stem 's swaps + unmashed/title/open-quote safety
        for raw_m, exp_m in [("ti's", "it's"), ("eh's", "he's")]:
            with self.subTest(mashed_swap=raw_m):
                res = self.det.suggest_minor_typo(
                    string_to_keystrokes(raw_m, "us"), "us", mash_pairs=((0, 1),)
                )
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.to_text, exp_m)
        for safe_unmashed in ("ti's", "eh's", "TI's", "Ti's"):
            with self.subTest(neg_unmashed=safe_unmashed):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_unmashed, "us"), "us")
                )
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("ti's", "us"),
                "us",
                open_single_quote=True,
                mash_pairs=((0, 1),),
            )
        )

        # #144: spaced apostrophe contractions + safety
        for w1, w2, exp_ap in [
            ("that", "'s", "that's"),
            ("don", "'t", "don't"),
            ("you", "'re", "you're"),
            ("I", "'m", "I'm"),
        ]:
            with self.subTest(spaced_apos=(w1, w2)):
                res = self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                )
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.to_text, exp_ap)
        self.assertIsNone(
            self.det.suggest_space_shift_typo(
                string_to_keystrokes("that", "us"),
                string_to_keystrokes("'s", "us"),
                "us",
                open_single_quote=True,
            )
        )
        for w1_n, w2_n in [("that", "'s'"), ("check", "'s")]:
            with self.subTest(neg_spaced_apos=(w1_n, w2_n)):
                self.assertIsNone(
                    self.det.suggest_space_shift_typo(
                        string_to_keystrokes(w1_n, "us"), string_to_keystrokes(w2_n, "us"), "us"
                    )
                )

        # #146: silent-e + '-ing' typos + exceptions safety
        for raw_ing, exp_ing in [
            ("manageing", "managing"),
            ("createing", "creating"),
            ("changeing", "changing"),
        ]:
            with self.subTest(silent_e_ing=raw_ing):
                res = self.det.suggest_minor_typo(string_to_keystrokes(raw_ing, "us"), "us")
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.to_text, exp_ing)
        for safe_ing in ("ageing", "dyeing", "singeing", "agreeing", "canoeing", "routeing"):
            with self.subTest(neg_ing=safe_ing):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_ing, "us"), "us")
                )

        # #149: mashed 5-char trailing graze ('pagef' -> 'page') + unmashed/C-id safety
        res_pg = self.det.suggest_minor_typo(
            string_to_keystrokes("pagef", "us"), "us", mash_pairs=((2, 3), (3, 4))
        )
        self.assertIsNotNone(res_pg)
        assert res_pg is not None
        self.assertEqual(res_pg.to_text, "page")
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("pagef", "us"), "us"))
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("pagef", "us"), "us", mash_pairs=((0, 1),)
            )
        )
        for safe_5c in ("openf", "seekp"):
            with self.subTest(neg_5c=safe_5c):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_5c, "us"), "us")
                )
                self.assertIsNone(
                    self.det.suggest_minor_typo(
                        string_to_keystrokes(safe_5c, "us"), "us", mash_pairs=((3, 4),)
                    )
                )

        # #152: internal '[' bracket graze, 'wit hteh' -> 'with the', and array indexing safety
        for raw_br, exp_br in [("exp[loratory,", "exploratory,"), ("dep[recated", "deprecated")]:
            with self.subTest(bracket_graze=raw_br):
                res = self.det.suggest_minor_typo(string_to_keystrokes(raw_br, "us"), "us")
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.to_text, exp_br)
        for safe_br in ("arr[idx]", "dp[index", "exp[val"):
            with self.subTest(neg_br=safe_br):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_br, "us"), "us")
                )
        res_wh = self.det.suggest_space_shift_typo(
            string_to_keystrokes("wit", "us"), string_to_keystrokes("hteh", "us"), "us"
        )
        self.assertIsNotNone(res_wh)
        assert res_wh is not None
        self.assertEqual(res_wh.to_text, "with the")

        # #153: Hebrew back_correct_keys for 'dga' -> 'געש'
        bk_dga = self.det.back_correct_keys(string_to_keystrokes("dga", "us"), "us", "il")
        self.assertIsNotNone(bk_dga)
        assert bk_dga is not None
        self.assertEqual(render_keystrokes(bk_dga, "il"), "געש")

        # #160: 5-char internal insertion ('whajt' -> 'what') + real 5-char word safety
        res_whj = self.det.suggest_minor_typo(string_to_keystrokes("whajt", "us"), "us")
        self.assertIsNotNone(res_whj)
        assert res_whj is not None
        self.assertEqual(res_whj.to_text, "what")
        for safe_5 in ("chart", "what", "shaft"):
            with self.subTest(neg_5=safe_5):
                self.assertIsNone(
                    self.det.suggest_minor_typo(string_to_keystrokes(safe_5, "us"), "us")
                )

        # Hebrew 5-char OOV hardware-confirmed same-finger adjacent-key mash ('נשמצע' -> 'נשמע')
        res_he5m = self.det.suggest_minor_typo(
            string_to_keystrokes("נשמצע", "il"), "il", mash_pairs=((2, 3),)
        )
        self.assertIsNotNone(res_he5m)
        assert res_he5m is not None
        self.assertEqual(res_he5m.to_text, "נשמע")
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("נשמצע", "il"), "il"))
        for safe_he5 in ("מטענם", "שולחן", "מחברת", "בבניין"):
            with self.subTest(neg_he5_mash=safe_he5):
                self.assertIsNone(
                    self.det.suggest_minor_typo(
                        string_to_keystrokes(safe_he5, "il"),
                        "il",
                        mash_pairs=((0, 1), (1, 2), (2, 3), (3, 4)),
                    )
                )

        # English comma-late 1-char space-shift ('conversations,a nd' -> 'conversations, and')
        for prev_cl, cur_cl, exp_cl in [
            ("conversations,a", "nd", "conversations, and"),
            ("conversatinos,a", "nd", "conversations, and"),
            ("hello,b", "ut", "hello, but"),
            ("items,w", "ith", "items, with"),
            ("Hello,a", "nd.", "Hello, and."),
        ]:
            with self.subTest(comma_late_pos=(prev_cl, cur_cl)):
                res_cl = self.det.suggest_space_before_comma_typo(
                    string_to_keystrokes(prev_cl, "us"),
                    string_to_keystrokes(cur_cl, "us"),
                    "us",
                )
                self.assertIsNotNone(res_cl, f"Expected comma-late fix for {prev_cl!r} {cur_cl!r}")
                assert res_cl is not None
                self.assertEqual(res_cl.to_text, exp_cl)

        for prev_cln, cur_cln, raw_ctx in [
            ("a,b", "c", ()),
            ("x,a", "nd", ()),
            ("foo,a", "b", ()),
            ("a,b,a", "nd", ()),
            ("HELLO,a", "nd", ()),
            ("fooBar,a", "nd", ()),
            ("item1,a", "nd", ()),
            ("hello,a", "nd", ("SELECT", "col")),
            ("hello,a", "nd", ("def",)),
            ("hello,a", "nd", ("def", "fn(")),
            ("hello,a", "nd", ("call(arg",)),
            # Hebrew-on-US 'ת' on KEY_COMMA must stay untouched
            ("ang,h", "nd", ()),
            ("vhh,v", "nd", ()),
            ("chu,r", "nd", ()),
        ]:
            with self.subTest(comma_late_neg=(prev_cln, cur_cln, raw_ctx)):
                self.assertIsNone(
                    self.det.suggest_space_before_comma_typo(
                        string_to_keystrokes(prev_cln, "us"),
                        string_to_keystrokes(cur_cln, "us"),
                        "us",
                        prev_raw_tokens=raw_ctx,
                    )
                )

        # English contextual space-shift web-noise tier ('fix it as yo usee' -> 'you see')
        res_yo = self.det.suggest_space_shift_typo(
            string_to_keystrokes("yo", "us"),
            string_to_keystrokes("usee", "us"),
            "us",
            prev_context_words=["fix", "it", "as"],
        )
        self.assertIsNotNone(res_yo)
        assert res_yo is not None
        self.assertEqual(res_yo.to_text, "you see")

        # Ambiguous / real-word / multi-edit safety: intentionally untouched
        self.assertIsNone(
            self.det.suggest_trigram_context_typo(
                string_to_keystrokes("ah", "us"),
                string_to_keystrokes("col", "us"),
                string_to_keystrokes("thank", "us"),
                "us",
            )
        )
        self.assertIsNone(
            self.det.suggest_trigram_context_typo(
                string_to_keystrokes("when", "us"),
                string_to_keystrokes("no", "us"),
                string_to_keystrokes("usbs", "us"),
                "us",
            )
        )
        self.assertIsNone(
            self.det.suggest_trigram_context_typo(
                string_to_keystrokes("what", "us"),
                string_to_keystrokes("i", "us"),
                string_to_keystrokes("he", "us"),
                "us",
            )
        )
        self.assertIsNone(
            self.det.suggest_trigram_context_typo(
                string_to_keystrokes("gov", "us"),
                string_to_keystrokes("ver", "us"),
                string_to_keystrokes("new", "us"),
                "us",
                prev_context_words=["retype", "-"],
            )
        )

    def test_report_triage_dec18_evening_detector_and_safety(self) -> None:
        """Reports #14-#31 (Dec 18 evening): US->IL short-token margin monotonicity,
        omit vs swap-rival abstention, HE 8+ char swaps (standard + mash), EN 10+ char
        OOV swap, and lowercase leading-'i' missing-space split with 0-FP safety."""
        # 1) #19 (btho): short (<=4) low/med-zipf US->IL switch must abstain even at ctx>=1,
        #    while suggest_minor_typo fixes 'btho' -> 'both' and real Hebrew still switches.
        ks_btho = string_to_keystrokes("btho", "us")
        for ctx_n in (0, 2, 4):
            self.assertIsNone(
                self.det.detect(ks_btho, "us", ["us", "il"], context_words=ctx_n),
                f"Expected US->IL abstention for 'btho' at ctx={ctx_n}",
            )
        btho_fix = self.det.suggest_minor_typo(ks_btho, "us")
        self.assertIsNotNone(btho_fix)
        assert btho_fix is not None
        self.assertEqual(btho_fix.to_text, "both")
        for hw in ("שלום", "תודה", "בסדר"):
            dec_hw = self.det.detect(string_to_keystrokes(hw, "il"), "us", ["us", "il"], context_words=2)
            self.assertIsNotNone(dec_hw, f"Expected mid-sentence US->IL switch for {hw!r}")
            assert dec_hw is not None
            self.assertEqual(dec_hw.to_text, hw)

        # 2) #16a (sceens): cands_omit must abstain when a stronger swap/repeat rival exists
        #    ('scenes' z=4.58 vs 'screens' z=4.03), while unambiguous omissions still fix.
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("sceens", "us"), "us"))
        for om_in, om_exp in (
            ("differnce", "difference"),
            ("sesion", "session"),
            ("automtically", "automatically"),
        ):
            res_om = self.det.suggest_minor_typo(string_to_keystrokes(om_in, "us"), "us")
            self.assertIsNotNone(res_om, f"Expected omission fix for {om_in!r}")
            assert res_om is not None
            self.assertEqual(res_om.to_text, om_exp)

        # 3) #31 & #18: Hebrew 8+ char OOV non-morphological swaps (standard + hardware mash)
        he_ir = self.det.suggest_minor_typo(string_to_keystrokes("האיורניה", "il"), "il")
        self.assertIsNotNone(he_ir)
        assert he_ir is not None
        self.assertEqual(he_ir.to_text, "האירוניה")

        he_rel = self.det.suggest_minor_typo(
            string_to_keystrokes("רולונטיים", "il"),
            "il",
            mash_pairs=((1, 2), (7, 8)),
        )
        self.assertIsNotNone(he_rel)
        assert he_rel is not None
        self.assertEqual(he_rel.to_text, "רלוונטיים")
        # Negative safety: without mash_pairs 'רולונטיים' stays untouched; attested Hebrew
        # and proclitic OOV forms stay untouched even with mash_pairs.
        self.assertIsNone(self.det.suggest_minor_typo(string_to_keystrokes("רולונטיים", "il"), "il"))
        for safe_he in ("התייבשות", "מתייבשים", "החציונית", "מהכשירים", "מהאמינים"):
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_he, "il"),
                    "il",
                    mash_pairs=((0, 1), (4, 5)),
                ),
                f"False positive HE 8+ swap on {safe_he!r}",
            )

        # 4) #20a (supermacist): 10+ char lowercase strictly-OOV non-morph unique swap
        sup_res = self.det.suggest_minor_typo(string_to_keystrokes("supermacist", "us"), "us")
        self.assertIsNotNone(sup_res)
        assert sup_res is not None
        self.assertEqual(sup_res.to_text, "supremacist")
        for safe_en10 in (
            "Supermacist",
            "microkernels",
            "reimplements",
            "precomputing",
            "pseudocode",
            "supercomputers",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_en10, "us"), "us"),
                f"False positive 10+ swap on {safe_en10!r}",
            )

        # 5) #24b (ijust): general lowercase leading-'i' missing-space split + safety
        for merged_i, exp_i in (("ijust", "i just"), ("ilike", "i like"), ("iwork", "i work")):
            ms_i = self.det.suggest_missing_space_typo(string_to_keystrokes(merged_i, "us"), "us")
            self.assertIsNotNone(ms_i, f"Expected missing-space split for {merged_i!r}")
            assert ms_i is not None
            self.assertEqual(ms_i.to_text, exp_i)
        for safe_i in (
            "Ijust", "iWork", "iphone", "ipad", "icloud", "itunes",
            "iget", "iput", "iset", "ioctl", "image", "index", "input", "issue", "israel",
        ):
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(safe_i, "us"), "us"),
                f"False positive leading-'i' split on {safe_i!r}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)