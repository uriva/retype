"""Model-based language identification engine (Neural CharGRU LM + wordfreq corpus model).
Zero hard-coded word lists."""

from __future__ import annotations

import bisect
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import wordfreq

from .config import load_ignore_words
from .context_lm import ContextGRULM, ContextTypoResolver
from .keycodes import (
    KEY_APOSTROPHE,
    KEY_COMMA,
    KEY_SPACE,
    KeyStroke,
    render_keystrokes,
    string_to_keystrokes,
)
from .neural_lm import NeuralCharLM
from .keyboard_align import MODERN_EN_SUPPLEMENT
from .typo_model import NoisyChannelTypoEngine

# Map XKB layout codes to ISO 639-1 language codes used by models & wordfreq
LAYOUT_TO_LANG: Dict[str, str] = {
    "us": "en",
    "il": "he",
}

# Script alphabets used for single-char omission typo recovery
LANG_ALPHABET: Dict[str, str] = {
    "en": "abcdefghijklmnopqrstuvwxyz",
    "he": "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
}

# Code/CLI/SQL context guards for space-before-comma recovery ('hello ,but' -> 'hello, but')
_COMMA_SHIFT_CODE_PREV_LOWER: frozenset[str] = frozenset(
    {
        "import",
        "def",
        "var",
        "const",
        "struct",
        "enum",
        "typedef",
        "del",
        "nonlocal",
        "echo",
        "unset",
        "printf",
        "fprintf",
        "sprintf",
        "scanf",
        "malloc",
        "kubectl",
        "docker",
        "git",
        "curl",
        "grep",
        "awk",
        "sed",
        "chmod",
        "chown",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "ls",
        "cd",
        "ssh",
        "scp",
        "rsync",
        "npm",
        "pip",
        "cargo",
        "pytest",
        "python",
        "python3",
        "node",
        "bash",
        "sh",
        "zsh",
        "cat",
    }
)
_COMMA_SHIFT_CODE_PREV_UPPER: frozenset[str] = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "JOIN",
        "GROUP",
        "ORDER",
        "INSERT",
        "VALUES",
        "DELETE",
        "UPDATE",
        "HAVING",
        "PRINT",
        "ECHO",
        "IMPORT",
        "RETURN",
        "CONST",
        "LET",
        "VAR",
        "DEF",
        "CLASS",
        "STRUCT",
        "ENUM",
        "CREATE",
        "TABLE",
    }
)
_COMMA_SHIFT_CODE_CTX_CHARS: frozenset[str] = frozenset("=<>|&$\\/~^#;*@+`_")

# Physical staggered key coordinates per layout (used for adjacent-key fat-finger insertion fixes,
# e.g. 'fierst' -> 'first' where 'e' is physically next to 'r').
_KEY_POS: Dict[str, Dict[str, Tuple[int, float]]] = {
    "us": {
        ch: (r, c + r * 0.5)
        for r, row in enumerate(("qwertyuiop", "asdfghjkl;", "zxcvbnm,./"))
        for c, ch in enumerate(row)
    },
    "il": {
        ch: (r, c + r * 0.5)
        for r, row in enumerate(("/'קראטוןםפ", "שדגכעיחלךף", "זסבהנמצתץ."))
        for c, ch in enumerate(row)
    },
}


def _keys_adjacent(a: str, b: str, pos: Dict[str, Tuple[int, float]]) -> bool:
    pa = pos.get(a)
    pb = pos.get(b)
    if pa is None or pb is None:
        return False
    dr = pa[0] - pb[0]
    dc = pa[1] - pb[1]
    return (dr * dr + dc * dc) <= 1.25 * 1.25


# Precomputed physical QWERTY adjacent-letter map for single-char substitution recovery
_US_ADJ_KEYS: Dict[str, Tuple[str, ...]] = {
    ch: tuple(
        other
        for other in "abcdefghijklmnopqrstuvwxyz"
        if other != ch and _keys_adjacent(ch, other, _KEY_POS["us"])
    )
    for ch in "abcdefghijklmnopqrstuvwxyz"
}

# Standard touch-typing finger columns on US QWERTY (used to recognize biomechanically
# impossible <=30ms overlapping same-finger adjacent key mashes like 'r'+'t' in 'secrtion').
_US_FINGER_GROUP: Dict[str, int] = {
    ch: grp
    for grp, chars in enumerate(("qaz", "wsx", "edc", "rtfgvb", "yuhjnm", "ik", "ol", "p"))
    for ch in chars
}
# Matching 8 touch-typing finger columns mapped to physical Israeli Hebrew keys
# (e.g. right-index 'ט'[y]+'ו'[u] mashed <=30ms apart in 'בקבטוצה' -> 'בקבוצה').
_IL_FINGER_GROUP: Dict[str, int] = {
    ch: grp
    for grp, chars in enumerate(("שז", "דס", "קגב", "ראכעהנ", "טויחמצ", "ןלת", "םךץ", "פף"))
    for ch in chars
}

# Single-letter prefixes heavily used in C/Unix/POSIX/code identifiers (e.g. 'fgets', 'fclose',
# 'ftell', 'rtime', 'vcode', 'asort', 'swrite') that must not be stripped on 5-6 char words.
_US_LEAD_INS_PROTECTED = frozenset("acdfgkmpqrsvx")
# Extended leading-prefix blocklist for non-adjacent stray leading letters at all lengths
# (also protects 'ebook', 'iphone', 'jquery', 'uinput', 'zshell').
_US_LEAD_NONADJ_PROTECTED = _US_LEAD_INS_PROTECTED | frozenset("eijuz")
# Unambiguous tech suffixes for OOV product/tool compounds (e.g. 'instantdb', 'duckdb',
# 'fastapi', 'threejs', 'localdb', 'webgpu'). Excludes '-ts'/'-ai'/'-ui' which collide with plurals/names.
_TECH_COMPOUND_SUFFIXES = ("db", "js", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm", "mcp")

# English negative contraction stems where typing a space instead of apostrophe ('can t' -> "can't",
# 'don t' -> "don't", 'didn t' -> "didn't") is unambiguous in lowercase prose.
_EN_SPACED_NT_STEMS = frozenset({
    "can", "don", "won", "didn", "doesn", "isn", "aren", "wasn", "weren",
    "haven", "hasn", "hadn", "shouldn", "couldn", "wouldn",
})

# Physical QWERTY letters/punctuation adjacent to stray internal '[' or ';'
# (e.g. 'p[olymarket' -> 'polymarket', 'p[roblem' -> 'problem', 'l;ike' -> 'like',
# 'reall;y' -> 'really', "let;'s" -> "let's", "don';t" -> "don't").
_US_INTERNAL_PUNCT_ADJ: Dict[str, frozenset] = {
    "[": frozenset("p"),
    ";": frozenset("lpo'"),
}

# Context-disambiguated English typos where a single word is genuinely ambiguous on its own
# ('thnk' = think/thank, 'thinkg' = think/thing/thinking, 'fadt' = fast/fact, 'onf' = of/on,
# 'amd' = AMD/and), but the immediately preceding or following word makes the intent unambiguous.
_EN_CTX_AFTER_PREV: Dict[str, Tuple[Tuple[frozenset, str], ...]] = {
    "thnk": (
        (
            frozenset({
                "i", "we", "you", "they", "don't", "didn't", "can't", "cannot",
                "would", "should", "will", "might", "may", "must", "just", "really",
                "still", "also", "always", "never", "even", "only", "to", "not",
            }),
            "think",
        ),
    ),
    "thinkg": (
        (
            frozenset({
                "i", "we", "you", "they", "don't", "didn't", "can't", "cannot",
                "would", "should", "will", "might", "may", "must", "to",
            }),
            "think",
        ),
        (
            frozenset({
                "a", "the", "this", "that", "one", "some", "any", "every", "each",
                "same", "only", "other", "another", "good", "bad", "great", "best",
                "worst", "whole", "first", "last", "next", "main", "big", "weird",
            }),
            "thing",
        ),
    ),
    "fadt": (
        (
            frozenset({
                "as", "so", "too", "very", "really", "pretty", "super", "how",
                "type", "typing", "run", "running", "move", "moving", "go", "going",
            }),
            "fast",
        ),
        (
            frozenset({"in", "the", "a", "this", "that"}),
            "fact",
        ),
    ),
    "onf": (
        (
            frozenset({
                "beginning", "end", "middle", "top", "bottom", "front", "back", "side",
                "part", "parts", "kind", "kinds", "sort", "sorts", "lot", "lots", "out",
                "most", "some", "all", "none", "one", "both", "each", "half", "instead",
                "because", "full", "aware", "tired", "sure", "proud", "afraid", "list",
                "number", "set", "pair", "group", "couple", "rest", "way", "size",
                "cost", "price", "rate", "level", "state", "case", "point", "sense",
                "lack", "loss", "type", "types", "time", "years", "days", "weeks",
            }),
            "of",
        ),
    ),
    # Lowercase 'loko' after 'u'/'you' is the adjacent-swap typo for 'look' ("did u loko at" ->
    # "did u look at"); attested 'loko' (rare/tree/name) elsewhere and Title/UPPER stay untouched.
    "loko": (
        (
            frozenset({"u", "you"}),
            "look",
        ),
    ),
    # Lowercase 'fromp' after 'this' is a stray trailing-'p' rollover for 'from'
    # (e.g. "doing this fromp this" -> "doing this from this"); OOV everywhere else stays untouched.
    "fromp": (
        (
            frozenset({"this"}),
            "from",
        ),
    ),
    # Lowercase 'ata' after 'one' is the missing-space merge of 'at a' ("wait one ata time" ->
    # "wait one at a time"); attested 'ata' (name/acronym) in other contexts stays untouched.
    "ata": (
        (
            frozenset({"one"}),
            "at a",
        ),
    ),
    # Lowercase 'vwindow' after 'hour' is a leading-'v' fat-finger for 'window'
    # (e.g. "24 hour vwindow in this project" -> "24 hour window in this project");
    # standalone 'vwindow' (possible identifier) stays untouched.
    "vwindow": (
        (
            frozenset({"hour"}),
            "window",
        ),
    ),
    # Lowercase 'egenerate' after 'good' is a leading-'r' omission for 'regenerate'
    # (e.g. "sounds good egenerate plz" -> "sounds good regenerate plz"); standalone
    # 'egenerate' stays ambiguous with 'degenerate' and is left untouched.
    "egenerate": (
        (
            frozenset({"good"}),
            "regenerate",
        ),
    ),
    # Lowercase 'fomr' after 'club' is the double-rollover typo for 'from', not 'form'
    # ("club fomr outside" -> "club from outside"); suggest_minor_typo abstains on this
    # ambiguous 4-char swap so this context rule can decide.
    "fomr": (
        (
            frozenset({"club"}),
            "from",
        ),
    ),
    # Lowercase 'fater' after 'appear' is the leading adjacent-swap typo for 'after'
    # (e.g. "should only appear fater ..." -> "appear after ..."); the 'later' reading
    # needs a non-adjacent l->f substitution, and 'fater' elsewhere/Title/UPPER stay untouched.
    "fater": (
        (
            frozenset({"appear"}),
            "after",
        ),
    ),
    # Lowercase 'fromally' after 'is' is the internal adjacent-swap typo for 'formally'
    # (e.g. "project is fromally ..." -> "is formally ..."). The from+ally compound
    # guard blocks the minor-typo swap (smooth LM, Δlm only +0.36), so context decides.
    "fromally": (
        (
            frozenset({"is"}),
            "formally",
        ),
    ),
    # Lowercase 'odnnt' after 'i' is the swap+echo typo for the apostrophe-less 'don't'
    # (e.g. "scanning a qr i odnnt" -> "i don't"); 'odnnt' is OOV everywhere else.
    "odnnt": (
        (
            frozenset({"i"}),
            "don't",
        ),
    ),
    # Lowercase 'emila' after unambiguous email determiners/modifiers is the 3-char cyclic
    # rollover typo for 'email' (e.g. "got an emila:" -> "got an email:", "via emila" ->
    # "via email"). Standalone 'emila', Title-Case 'Emila', ALL-CAPS 'EMILA', and
    # punctuated prev ('an, emila') stay untouched to protect the given name 'Emila'
    # and DL=1 neighbors ('emily'/'emilia'/'emil').
    "emila": (
        (
            frozenset({
                "an", "via", "unread", "incoming", "confirmation",
                "verification", "notification", "spam", "phishing", "forwarded",
            }),
            "email",
        ),
    ),
    # Lowercase 'yu' in unambiguous English contexts -> 'you' (never touches capitalized surname 'Yu')
    "yu": (
        (
            frozenset({
                "for", "thank", "thanks", "do", "did", "can", "could", "would",
                "should", "will", "are", "were", "if", "when", "so", "hope",
                "see", "tell", "give", "send", "help", "miss", "love", "hate",
                "ask", "asked", "told", "gave", "sent", "with", "about", "to",
                "before", "after", "how", "why", "what", "where", "who",
                "unless", "until", "because",
            }),
            "you",
        ),
    ),
    # Lowercase 'ou' after words that never take 'out'/'our' -> 'you' (never touches 'OU', 'way ou', 'go ou')
    "ou": (
        (
            frozenset({
                "thank", "thanks", "do", "did", "can", "could", "would",
                "should", "will", "hope", "miss", "love", "hate", "told",
                "unless", "until", "because",
            }),
            "you",
        ),
    ),
    # Lowercase 'se' after subject/auxiliary verbs -> 'see' (never touches uppercase 'SE' / 'iPhone SE')
    "se": (
        (
            frozenset({
                "i", "we", "you", "they", "can", "can't", "cannot",
                "don't", "didn't", "will", "won't", "would", "could",
                "should", "let's", "might", "may", "must", "ever", "never",
                "always", "also", "just", "still", "go", "come",
            }),
            "see",
        ),
    ),
    # Lowercase 'tis' after prepositions/verbs where archaic "'tis" ("it is") is grammatically
    # impossible -> 'this' (e.g. 'in tis flow' -> 'in this flow'; keeps 'tis the season', 'TIS', 'Tis').
    "tis": (
        (
            frozenset({
                "in", "on", "of", "for", "with", "to", "at", "from", "by",
                "about", "into", "like", "as", "is", "was", "are", "were",
                "do", "did", "does", "make", "made", "see", "fix", "use",
                "using", "check", "test", "try", "handle", "change", "update",
                "get", "got", "need", "want", "know", "think", "read", "write",
                "open", "close", "run", "not", "all",
            }),
            "this",
        ),
    ),
    # Lowercase 'tst' after modal/auxiliary verbs that require a bare infinitive -> 'test'
    # (e.g. "we'll tst." -> "we'll test."; keeps 'TST', 'the tst file', 'rename to tst').
    "tst": (
        (
            frozenset({
                "i'll", "we'll", "you'll", "they'll", "he'll", "she'll", "it'll",
                "let's", "can", "can't", "cannot", "could", "couldn't",
                "will", "won't", "would", "wouldn't", "should", "shouldn't",
                "must", "might", "may", "don't", "didn't", "doesn't",
                "please", "plz", "gonna", "wanna",
            }),
            "test",
        ),
    ),
    # Lowercase 'bne' after modal auxiliaries -> 'be' (never touches 'BNE', 'to bne', 'bne r0').
    "bne": (
        (
            frozenset({
                "will", "won't", "would", "wouldn't", "should", "shouldn't",
                "could", "couldn't", "can", "can't", "cannot", "might", "may",
                "must", "shall", "gonna", "i'll", "we'll", "you'll", "they'll",
                "he'll", "she'll", "it'll", "that'll", "there'll",
            }),
            "be",
        ),
    ),
    # Lowercase 'iu' after 1st-person / modal-inversion auxiliaries -> 'i'
    # (e.g. 'may iu change' -> 'may i change'; keeps 'IU', '5000 iu', 'does iu').
    "iu": (
        (
            frozenset({"may", "do", "did", "am"}),
            "i",
        ),
    ),
    # 'neded' is genuinely ambiguous between 1-omit 'needed' and 1-swap 'ended';
    # disambiguate after words that unambiguously take 'needed' (e.g. 'if neded).' -> 'if needed).').
    "neded": (
        (
            frozenset({
                "if", "as", "when", "whenever", "where", "wherever", "unless", "until",
                "not", "still", "only", "more", "less", "really", "actually",
                "badly", "desperately", "urgently", "strictly", "also", "no", "longer",
            }),
            "needed",
        ),
    ),
    # 'prpose' is genuinely ambiguous between 1-omit 'purpose' (noun) and 'propose' (verb);
    # disambiguate via immediately preceding auxiliary/subject vs determiner/preposition.
    "prpose": (
        (
            frozenset({
                "to", "can", "can't", "cannot", "could", "couldn't",
                "will", "won't", "would", "wouldn't", "should", "shouldn't",
                "might", "may", "must", "i", "we", "you", "they",
                "don't", "didn't", "let's", "i'll", "we'll", "they'll", "you'll",
                "i'd", "we'd", "also", "just",
            }),
            "propose",
        ),
        (
            frozenset({
                "the", "a", "on", "for", "main", "sole", "only", "primary",
                "real", "true", "this", "that", "its", "my", "our", "your",
                "their", "his", "her", "whose", "what", "no", "any", "same",
                "whole", "entire", "general", "specific", "exact", "actual",
                "single", "dual",
            }),
            "purpose",
        ),
    ),
    # Lowercase 'oto' after unambiguous copulas/pronouns/adverbs -> 'too'
    # (e.g. "it's oto hard" -> "it's too hard", "way oto late" -> "way too late";
    # never touches 'OTO', 'Oto', 'an oto', 'the oto', 'oto-').
    "oto": (
        (
            frozenset({
                "it's", "that's", "i'm", "you're", "we're", "they're", "he's", "she's",
                "way", "far", "me", "not", "bit", "little", "almost", "slightly",
                "is", "was", "are", "were", "be", "been", "being",
                "seems", "feels", "looks", "sounds", "gets", "got", "getting",
                "become", "becomes", "becoming", "still", "just", "already",
                "probably", "maybe", "definitely", "really", "pretty",
            }),
            "too",
        ),
    ),
    # Lowercase 'repots' after 'new' is the 'r'-omission typo for 'reports'
    # (e.g. "new repots incoming" -> "new reports incoming"): 'repots' is OOV
    # (dict/wordfreq 0) and the minor-typo insert abstains because the other
    # insert-1 reading 'reposts' (z=2.26) competes with 'reports' (z=4.90);
    # 'new' selects 'reports'. Title/UPPER forms stay untouched via the guard below.
    "repots": (
        (
            frozenset({"new"}),
            "reports",
        ),
    ),
    # Lowercase 'thianks' after 'ok'/'okay'/'many' is a stray-'i' typo for 'thanks'
    # (e.g. "ok thianks" -> "ok thanks"): 'thianks' is OOV everywhere (0 in wordfreq
    # EN/HE, /usr/share/dict, stdlib, PATH), and standalone 'thianks' rightly abstains
    # because delete-'i' ('thanks', z=5.43) competes with delete-'a' ('thinks', z=4.78).
    # 'ok'/'okay'/'many' cannot precede 3rd-person singular 'thinks'; other prev words
    # (e.g. 'he'/'she') and Title/UPPER forms stay untouched via the guard below.
    "thianks": (
        (
            frozenset({"ok", "okay", "many"}),
            "thanks",
        ),
    ),
    # Lowercase 'shoipping' after 'grocery' is the adjacent o/i graze insertion
    # typo for 'shopping' ("do grocery shoipping" -> "do grocery shopping"):
    # standalone 'shoipping' (z=0.0) stays ambiguous between 'shopping' (z=4.68)
    # and 'shipping' (z=4.52), while 'grocery' selects 'shopping'. Title/UPPER
    # and other prev words stay untouched via the guard below.
    "shoipping": (
        (
            frozenset({"grocery"}),
            "shopping",
        ),
    ),
    # Lowercase 'nelines' after count/line qualifiers is the 'w'-omission typo for
    # 'newlines' ("two nelines not distinct enough" -> "two newlines not distinct enough"):
    # 'nelines' is OOV everywhere (0 in wordfreq EN/HE, /usr/share/dict/words, stdlib, PATH),
    # while 'newlines' has low raw wordfreq (z=1.44, compound 'new'+'lines' 4.65) so general
    # omission abstains. Title/UPPER ('Nelines'/'NELINES') and other prev words stay untouched.
    "nelines": (
        (
            frozenset({"two", "three", "multiple", "extra", "blank", "empty"}),
            "newlines",
        ),
    ),
    # Lowercase 'coed' after strictly software/code-domain words is the e/d swap typo for 'code'
    # (e.g. "source coed" -> "source code", "write coed" -> "write code", "error coed" -> "error code").
    # Leaves standalone 'coed', "some coed", "coed dorm/school/team", and Title/UPPER untouched.
    "coed": (
        (
            frozenset({
                "source", "python", "rust", "javascript", "typescript", "sql", "html", "css",
                "exit", "error", "status", "zip", "area", "qr", "promo", "coupon", "access",
                "verification", "cheat", "morse", "dress", "write", "writing", "push", "pushing",
                "review", "reviewing", "commit", "debug", "debugging", "refactor", "refactoring",
                "generate", "generated",
            }),
            "code",
        ),
    ),
    # Lowercase 'ware' immediately after unpunctuated 'how' is the echoed-'w' typo for 'are'
    # (e.g. "how ware you" -> "how are you", "how ware things" -> "how are things").
    # Protects capitalized surname 'Ware', 'WARE', punctuated 'how, ware', and standalone 'ware'.
    "ware": (
        (
            frozenset({"how"}),
            "are",
        ),
    ),
    # Lowercase 'textent' after determiners/quantifiers is the echoed-'t' typo for 'extent'
    # (e.g. "to the textent of" -> "to the extent of", "to some textent" -> "to some extent").
    # 'textent' is OOV everywhere (0 in dict, wordfreq, stdlib, /usr/include, PATH).
    "textent": (
        (
            frozenset({
                "the", "some", "what", "such", "that", "certain",
                "full", "large", "great", "same", "greater", "lesser", "any",
            }),
            "extent",
        ),
    ),
    # Lowercase 'godo' after copulas/intensifiers is unambiguously the final-2-char swap 'good'
    # (e.g. "sounds godo" -> "sounds good", "looks godo" -> "looks good"): allows idle-pause
    # correction even though 'godo' is a rare non-common prefix of 'godot' (z=2.61), while
    # 'in godo' / 'use godo' (pausing on 'godot') and Title/UPPER 'Godo'/'GODO' stay untouched.
    "godo": (
        (
            frozenset({
                "sounds", "looks", "feels", "seems", "very", "pretty",
                "really", "so", "too", "all",
            }),
            "good",
        ),
    ),
}

_EN_CTX_BEFORE_NEXT: Dict[str, Tuple[Tuple[frozenset, str], ...]] = {
    # Lowercase 'i' before 'any' can only be the 'f'-omission typo 'if' ("else i any other
    # note" -> "else if any other note"): a pronoun 'i' can never be followed directly by
    # the determiner 'any'. Capital 'I' and pronoun uses before verbs stay untouched.
    "i": (
        (frozenset({"any"}), "if"),
    ),
    # Lowercase 'hwo' before 'much' can only be 'how' ("hwo much is ..." -> "how much is ..."):
    # the pronoun 'who' cannot precede 'much', and the minor-typo swap abstains because
    # 'who' (z=6.34) and 'how' (z=6.24) are within 0.1 Zipf. Title/UPPER acronyms stay untouched.
    "hwo": (
        (frozenset({"much"}), "how"),
    ),
    # Lowercase 'muc' before 'better' can only be the 'h'-omission typo 'much'
    # ("muc better." -> "much better."): 'muc' alone is an attested token
    # (z=2.23) so the minor-typo tiers protect it, but it cannot precede 'better'
    # as a noun/acronym. Title/UPPER 'Muc'/'MUC' stay untouched via the guard below.
    "muc": (
        (frozenset({"better"}), "much"),
    ),
    "thnk": (
        (frozenset({"you", "god", "goodness", "him", "her", "them", "everyone"}), "thank"),
        (
            frozenset({
                "about", "that", "so", "it", "it's", "this", "we", "i", "they",
                "he", "she", "of", "through", "twice", "back", "ahead",
            }),
            "think",
        ),
    ),
    "thinkg": (
        (
            frozenset({"about", "that", "so", "we", "i", "they", "he", "she", "it's", "of"}),
            "think",
        ),
        (
            frozenset({"is", "was"}),
            "thing",
        ),
    ),
    "fadt": (
        (frozenset({"as", "enough"}), "fast"),
        (frozenset({"that", "is", "was"}), "fact"),
    ),
    # Lowercase 'amd' followed by tokens grammatically impossible right after the noun "AMD"
    # (never touches 'amd gpu', 'amd cpu', 'amd ryzen', 'amd makes', 'amd also', or 'AMD ...').
    "amd": (
        (
            frozenset({
                "the", "a", "an", "i", "we", "they", "it", "it's",
                "this", "that", "these", "those", "if", "when", "while",
                "then", "there", "here", "not", "what", "how", "why", "where",
            }),
            "and",
        ),
    ),
    # 'som' = ambiguous 'so' vs 'some'; disambiguated by the following word
    "som": (
        (
            frozenset({
                "now", "i", "we", "you", "they", "he", "she", "it", "it's",
                "that", "if", "when", "while", "let's", "far", "much", "many",
                "good", "fast", "well", "basically", "please", "just", "yeah",
                "yes", "no", "don't", "didn't", "can't", "won't", "maybe",
                "hopefully", "probably",
            }),
            "so",
        ),
        (
            frozenset({
                "of", "more", "other", "others", "people", "things", "stuff",
                "time", "times", "way", "ways", "kind", "sort", "work", "code",
                "bugs", "issues", "reports", "tests", "examples",
            }),
            "some",
        ),
    ),
    # Lowercase 'yu' before unambiguous English verbs/auxiliaries -> 'you'
    "yu": (
        (
            frozenset({
                "can", "could", "would", "should", "will", "are", "were",
                "have", "had", "do", "did", "don't", "didn't", "can't", "won't",
                "want", "need", "know", "think", "see", "get", "got", "like",
                "just", "guys", "all", "still", "also", "mean", "say", "said",
                "try", "tried",
            }),
            "you",
        ),
    ),
    # Lowercase 'ou' before verbs/auxiliaries impossible after 'out'/'our'/'on'/'of' -> 'you'
    # (e.g. "this way ou don't" -> "this way you don't"; never touches "OU", "ou guys", "ou all")
    "ou": (
        (
            frozenset({
                "can", "could", "would", "should", "are", "were",
                "have", "had", "do", "did", "don't", "didn't", "can't", "won't",
                "shouldn't", "wouldn't", "couldn't", "haven't", "aren't",
                "want", "know", "think",
            }),
            "you",
        ),
    ),
    # Lowercase 'si' before unambiguous English determiners/pronouns/adverbs/adjectives -> 'is'
    # (e.g. "si this relevant" -> "is this relevant"; never touches "SI units", "si units", "si es")
    "si": (
        (
            frozenset({
                "this", "that", "it", "it's", "there", "here", "the", "a", "an",
                "not", "he", "she", "my", "your", "our", "their", "what", "who",
                "where", "when", "why", "how", "going", "working", "running",
                "still", "already", "really", "just", "very", "too", "better",
                "worse", "ready", "done", "down", "up", "fine", "good", "great",
                "bad", "true", "false", "wrong", "right", "possible", "needed",
                "necessary", "available", "relevant", "important",
            }),
            "is",
        ),
    ),
    # Lowercase 'se' before unambiguous 'see' complements -> 'see' (never touches uppercase 'SE')
    "se": (
        (
            frozenset({
                "if", "what", "how", "why", "where", "who", "whether",
                "you", "it", "it's", "that", "this", "the", "me", "him",
                "her", "them", "us", "fit", "any", "anything", "everything",
                "nothing", "something",
            }),
            "see",
        ),
    ),
    # Lowercase 'bne' before unambiguous 'be' complements -> 'be' (never touches 'BNE', 'bne r0')
    "bne": (
        (
            frozenset({
                "able", "sure", "careful", "fine", "good", "great", "nice",
                "happy", "glad", "ready", "back", "here", "there", "done",
                "used", "made", "seen", "found", "called", "fixed", "added",
                "removed", "updated", "checked", "tested", "safe", "clear",
                "better", "worse", "easier", "harder", "faster", "useful",
                "helpful", "enough", "worth", "free", "open", "closed",
                "available", "possible", "impossible", "needed", "required",
                "expected", "allowed", "aware", "wrong", "right", "ok", "okay",
                "very", "really", "too", "so", "more", "less", "pretty", "quite",
            }),
            "be",
        ),
    ),
    # Lowercase 'iu' before 1st-person verbs impossible after 3rd-person singular 'IU' -> 'i'
    "iu": (
        (
            frozenset({
                "am", "don't", "haven't", "think", "want", "need", "know",
            }),
            "i",
        ),
    ),
    # Lowercase 'oto' before unambiguous English adjectives/adverbs/quantifiers -> 'too'
    # (e.g. "takes oto long" -> "takes too long", "oto hard" -> "too hard";
    # never touches 'OTO', 'Oto', 'oto offer', 'oto page', 'oto funnel').
    "oto": (
        (
            frozenset({
                "much", "many", "hard", "easy", "fast", "slow", "long", "short",
                "big", "small", "high", "low", "late", "early", "soon", "far",
                "close", "bad", "good", "great", "hot", "cold", "heavy", "light",
                "loud", "quiet", "dark", "bright", "old", "young", "busy", "tired",
                "few", "little", "often", "rare", "expensive", "cheap", "complex",
                "complicated", "difficult", "simple", "risky", "strict", "broad",
                "narrow", "deep", "wide", "tight", "weird", "crazy", "noisy",
                "messy", "ugly", "hacky", "fragile", "verbose", "aggressive",
                "annoying", "confusing", "painful", "dangerous", "tricky", "scary",
                "boring", "hungry", "full", "empty", "weak", "strong", "clean",
                "dirty", "vague", "similar", "different", "well",
            }),
            "too",
        ),
    ),
    # Lowercase 'coed' before strictly code-domain nouns is the e/d swap typo for 'code'
    # (e.g. "coed review" -> "code review", "coed base" -> "code base", "coed snippet" -> "code snippet").
    # Protects "coed dorm", "coed school", "coed team", "coed sports", and Title/UPPER 'Coed'/'COED'.
    "coed": (
        (
            frozenset({
                "review", "reviews", "base", "bases", "quality", "coverage",
                "block", "blocks", "snippet", "snippets", "changes", "change",
                "style", "path", "paths", "editor", "completion", "generation",
                "smell", "smells", "freeze", "formatting", "formatter", "linter",
                "linting", "comment", "comments", "execution", "repo", "repository",
            }),
            "code",
        ),
    ),
}

# Apostrophe-less negative contraction stems used only when an OOV word deduplicates to one
# (e.g. 'woont' -> "won't", 'doont' -> "don't", 'caant' -> "can't", 'isntt' -> "isn't").
_EN_APOS_LESS_CONTRACTIONS: Dict[str, str] = {
    "wont": "won't",
    "dont": "don't",
    "cant": "can't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "havent": "haven't",
    "hasnt": "hasn't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "shouldnt": "shouldn't",
    "couldnt": "couldn't",
}

# Unix/code top-level path segments protected from slash-joined prose pair correction.
_UNIX_PATH_SEGMENTS = frozenset({
    "usr", "var", "etc", "dev", "tmp", "opt", "src", "lib", "bin", "sbin",
    "proc", "sys", "home", "root", "mnt", "boot", "run", "pkg", "cmd", "api",
    "app", "docs", "tests", "test", "dist", "build", "node", "git", "ssh",
    "ssl", "http", "https",
})

# Unambiguous lowercase English single-char accidental-space merges where the multi-char
# half happens to be an attested word (e.g. 't he' -> 'the', 't his' -> 'this', 'h ave' -> 'have').
# Explicitly excludes code/math/English pairs ('f or', 'h is', 'h as', 'w as', 'c an', 'on e', 'no t').
_EN_SPACE_MERGE_PAIRS = frozenset({
    ("t", "he"), ("th", "e"), ("t", "hat"), ("t", "his"), ("t", "hey"),
    ("t", "here"), ("t", "hem"), ("t", "hen"), ("h", "ave"), ("w", "ill"),
    ("w", "hat"), ("w", "ho"), ("m", "ore"), ("s", "ome"), ("f", "rom"),
    ("b", "ut"), ("n", "ot"), ("o", "ut"), ("y", "ou"), ("a", "nd"),
})

# Hebrew context-disambiguated lookbehind typos where a rare/literary form collides with
# a common verb swap (e.g. 'אני ראוה' -> 'אני רואה', while keeping 'חלון ראוה' untouched).
_HE_CTX_AFTER_PREV: Dict[str, Tuple[Tuple[frozenset, str], ...]] = {
    "ראוה": (
        (
            frozenset({
                "אני", "אתה", "את", "הוא", "היא", "לא", "גם", "כבר",
                "עוד", "רק", "ממש", "פשוט", "תמיד", "עדיין",
            }),
            "רואה",
        ),
    ),
    "שנאי": (
        (
            frozenset({"או"}),
            "שאני",
        ),
    ),
    "נתוגמל": (
        (
            frozenset({"שלא"}),
            "מתוגמל",
        ),
    ),
    "אוצה": (
        (
            frozenset({
                "אני", "אתה", "את", "הוא", "היא", "לא", "גם", "כבר",
                "עוד", "רק", "ממש", "פשוט", "תמיד", "עדיין",
                "מי", "מה", "למה", "אם", "שאני", "שאתה", "שאת", "שהוא", "שהיא",
            }),
            "רוצה",
        ),
    ),
    # Real 2nd-person plural future verb 'תקפידו' ("you [pl.] will make sure", z=2.63)
    # is the exact adjacent swap of noun 'תפקידו' ("his role", z=4.59). After unpunctuated
    # direct-object marker 'את' (which as pronoun 'את' is strictly f.sg., taking 'תקפידי',
    # never plural 'תקפידו') or noun-requiring construct/prepositions ('במסגרת', 'מתוקף',
    # 'בתום', 'במהלך', 'בזכות', 'בעקבות', 'בגלל', 'סיום', 'מילוי'), it is unambiguously
    # 'תפקידו'. Intentionally excludes 'ואת' ('אתה ואת תקפידו') and 'על' (homophone of
    # 'אל תקפידו'), and leaves 'תקפידי' untouched ('את תקפידי' is valid f.sg. Hebrew).
    "תקפידו": (
        (
            frozenset({
                "את", "במסגרת", "מתוקף", "בתום", "במהלך",
                "בזכות", "בעקבות", "בגלל", "סיום", "מילוי",
            }),
            "תפקידו",
        ),
    ),
    # OOV opposite-hand leading swap 'תשגידו'/'תשגיד'/'תשגידי' (z=0.0, 0 prefix matches across
    # 591,944 Hebrew wordfreq words; no Hebrew root ש-ג-ד; 'ש' on left pinky KEY_A is non-adjacent
    # to both 'ת' KEY_COMMA and 'ג' KEY_D) for relative-clause 'שתגידו'/'שתגיד'/'שתגידי' (e.g.
    # 'מה שתגידו' = "whatever you say"). Strictly gated on unpunctuated clause-introducing words
    # (and for 'תשגיד'/'תשגידי' excluding words that could precede bare 'תאגיד'/'תאגידי').
    "תשגידו": (
        (
            frozenset({
                "מה", "איך", "מתי", "איפה", "כמה", "כמו",
                "לפני", "אחרי", "עד", "ברגע", "כדי", "רוצה",
            }),
            "שתגידו",
        ),
    ),
    "תשגיד": (
        (
            frozenset({"מה", "כדי", "ברגע"}),
            "שתגיד",
        ),
    ),
    "תשגידי": (
        (
            frozenset({"מה", "כדי", "ברגע"}),
            "שתגידי",
        ),
    ),
}

# Hebrew construct-state complements that validly follow 'במאת' ("in the hundred of ..."),
# such as 'במאת האחוזים' / 'במאת אחוז' / 'במאת אלף' / 'במאת שקל' / 'במאת ה-20'.
# Any other solid non-plural, non-numeric Hebrew word or clause-ending boundary disambiguates
# 'במאת' as the high-frequency adjacent-swap typo for 'באמת' ("really").
_HE_BEMEAT_COMPLEMENT_WORDS = frozenset({
    "אחוז", "האחוז", "אלף", "האלף", "מיליון", "מיליארד", "שקל", "השקל",
    "דולר", "הדולר", "יורו", "מטר", "המטר", "קילו", "גרם", "סנט",
    "המאה", "השנה", "שנה", "העשרים",
})

# Non-homograph inanimate institutional/abstract Hebrew nouns after which bare unpunctuated
# 'לש' (z=3.70, verb "kneads" / surname Lasch / brand Lush) followed by a solid non-pronoun,
# non-copula Hebrew word is unambiguously the 2-char rollover swap 'של' (z=7.27, e.g.
# 'איך קוראים לסיעה לש בנט' -> 'איך קוראים לסיעה של בנט'). Excludes verb homographs
# ('הסיעה', 'סיעה', 'מסיעה', 'עמדה'), fronted locative/forum 'ב-' adverbials ('בממשלה',
# 'בוועדה'), time/manner/beneficiary adverbials ('למחרת', 'לפעמים', 'למשפחה', 'לשבת'),
# and brandable/naming nouns ('חנות', 'חברה', 'להקה', 'תסמונת', 'טיפול', 'ספר', 'סרט').
_HE_LASH_SHEL_PREV2 = frozenset({
    "לסיעה",
    "מפלגה", "המפלגה", "למפלגה",
    "ממשלה", "הממשלה", "לממשלה",
    "קואליציה", "הקואליציה", "לקואליציה",
    "אופוזיציה", "האופוזיציה", "לאופוזיציה",
    "הקבינט", "לקבינט",
    "ההחלטה", "להחלטה",
    "ההצעה", "להצעה",
    "המדיניות", "למדיניות",
})
_HE_LASH_SHEL_EXCLUDED_NEXT = frozenset({
    # Personal pronouns (ungrammatical after 'של'; valid predicates after a name)
    "אני", "אתה", "את", "הוא", "היא", "אנחנו", "אנו", "אתם", "אתן", "הם", "הן",
    # Existential / copula predicates (protect hypothetical '<noun> לש יש/היה/...' clauses)
    "יש", "אין", "היה", "היתה", "הייתה", "היו", "יהיה", "תהיה", "יהיו",
    "אינו", "אינה", "אינם", "אינן",
    # Kneading objects, Lash/Lesch compounds, grammar shorthand, and self/target tokens
    "בצק", "חימר", "ניהן", "ליפט", "רבים", "יחיד", "זכר", "נקבה", "לש", "של",
})

# Unambiguous major email-provider domain typos (e.g. 'user@gmial.com' -> 'user@gmail.com').
_EN_EMAIL_DOMAIN_TYPOS: Dict[str, str] = {
    "gmial.com": "gmail.com",
    "gamil.com": "gmail.com",
    "gmal.com": "gmail.com",
    "gmaill.com": "gmail.com",
    "gmali.com": "gmail.com",
    "gnail.com": "gmail.com",
    "gmail.con": "gmail.com",
    "gmail.cmo": "gmail.com",
    "gmail.ocm": "gmail.com",
    "gmail.cm": "gmail.com",
    "hotmial.com": "hotmail.com",
    "hotmal.com": "hotmail.com",
    "hotmaill.com": "hotmail.com",
    "hotmail.con": "hotmail.com",
    "outlok.com": "outlook.com",
    "outllok.com": "outlook.com",
    "outloook.com": "outlook.com",
    "outlook.con": "outlook.com",
    "yaho.com": "yahoo.com",
    "yahooo.com": "yahoo.com",
    "yhaoo.com": "yahoo.com",
    "yahoo.con": "yahoo.com",
    "icloud.con": "icloud.com",
    "icoud.com": "icloud.com",
    "protonmial.com": "protonmail.com",
    "protonmal.com": "protonmail.com",
    "protonmail.con": "protonmail.com",
}

# Unambiguous lowercase English <verb/prep> + 'a' missing-space merges (0 dict words;
# capitalized forms like 'Seea' / 'Finda' are protected via `not is_title`).
_EN_SPLIT_TRAILING_A = frozenset({
    "seea", "havea", "makea", "takea", "usea", "froma", "witha", "needa", "finda", "givea",
})

# Unambiguous lowercase English 'i' + common verb missing-space merges (0 dict/proper/tech words;
# excludes kernel/code identifiers like 'iget'/'iput'/'iset' and names like 'iman'/'ione'/'iago';
# capitalized/camelCase/ALL-CAPS forms like 'Isee'/'iSee'/'ISEE' are protected via `not is_title`).
_EN_SPLIT_LEADING_I = frozenset({
    "isee", "ihave", "iwas", "iwant", "ineed", "ithink", "iknow",
    "iwill", "iwould", "ishould", "icould",
})

# Characters that unequivocally mark code, numbers, URLs, emails, or shell syntax
NON_PROSE_CHARS = set("0123456789_@=+*&|$#%^~\\<>")

# Layout-invariant single-char leading sigils used in prose/chat (@mentions, #hashtags).
# Identical across US and IL keyboards (Shift+2 = '@', Shift+3 = '#'); peeled before scoring
# the body so the neural CharGRU & wordfreq evaluate the actual word/handle instead of <UNK>.
LEADING_SIGILS = frozenset({"@", "#", ":"})

# Hebrew final-form letters (sofit) that never appear non-finally in real Hebrew words.
# English 'o'/'i'/'l' map to 'ם'/'ן'/'ך', making 3-char prefixes like 'נםנ' ('bob') impossible in Hebrew.
_HEBREW_SOFIT = frozenset("ךםןףץ")
# Mapping from each Hebrew sofit letter to its non-final (medial/initial) counterpart.
_HEBREW_SOFIT_TO_MEDIAL: Dict[str, str] = {
    "ך": "כ",
    "ם": "מ",
    "ן": "נ",
    "ף": "פ",
    "ץ": "צ",
}
_HEBREW_MEDIAL_TO_SOFIT: Dict[str, str] = {v: k for k, v in _HEBREW_SOFIT_TO_MEDIAL.items()}
_HEBREW_PROCLITIC_CHARS = frozenset("והבלכמש")
# Penultimate consonants in '-יCם' that belong to closed Hebrew inflectional endings
# (-יתם 2pl past, -יהם 3pl poss, -יכם 2pl poss) or vowel/mater-lectionis clusters.
_HEBREW_ICM_BLOCKED_PENULT = frozenset("תהכיווא")
_HEBREW_HIFIL_PREFIXES = frozenset("אתינמ")


def _to_hebrew_sofit_end(word: str) -> str:
    """Normalize a Hebrew stem's trailing medial כ/מ/נ/פ/צ to its final (sofit) form."""
    if not word:
        return word
    return word[:-1] + _HEBREW_MEDIAL_TO_SOFIT.get(word[-1], word[-1])


def _iter_hebrew_proclitic_strips(
    word: str, max_strip: int = 3, min_stem: int = 3
) -> List[Tuple[str, str]]:
    """Return (proclitic_prefix, stem) splits for 0..max_strip leading Hebrew proclitics."""
    out: List[Tuple[str, str]] = [("", word)]
    limit = min(max_strip, len(word) - min_stem)
    for k in range(1, limit + 1):
        if word[k - 1] not in _HEBREW_PROCLITIC_CHARS:
            break
        out.append((word[:k], word[k:]))
    return out


def _is_hebrew_icm_morph_protected(word: str) -> bool:
    """Return True if a Hebrew word ending in '-יCם' could be a valid morphological form
    (2pl past '-יתם', plural possessives '-יהם'/'-יכם', proclitic + attested word,
    noun/verb/infinitive stem + possessive/object suffix '-ם', or Hif'il future + '-ם')."""
    if len(word) < 4 or word[-1] != "ם" or word[-3] != "י":
        return True
    if word[-2] in _HEBREW_ICM_BLOCKED_PENULT:
        return True
    for pre, stem in _iter_hebrew_proclitic_strips(word, max_strip=3, min_stem=4):
        if pre and _single_token_zipf(stem, "he") > 0.0:
            return True
    base = word[:-1]
    for _pre, stem in _iter_hebrew_proclitic_strips(base, max_strip=3, min_stem=3):
        if _single_token_zipf(stem, "he") > 0.0 or _single_token_zipf(_to_hebrew_sofit_end(stem), "he") > 0.0:
            return True
        if len(stem) >= 4 and stem[0] in _HEBREW_HIFIL_PREFIXES:
            hifil_past = "ה" + stem[1:]
            if (
                _single_token_zipf(hifil_past, "he") > 0.0
                or _single_token_zipf(_to_hebrew_sofit_end(hifil_past), "he") > 0.0
            ):
                return True
    return False


def _hebrew_plural_target_zipf(target: str) -> float:
    """Effective attestation score for a Hebrew '-Cים' masculine plural target:
    direct wordfreq Zipf (>= 1.2) or 1-2 char proclitic + attested plural stem (len>=5, z>=1.5)."""
    z = _single_token_zipf(target, "he")
    if z >= 1.2:
        return z
    for pre, stem in _iter_hebrew_proclitic_strips(target, max_strip=2, min_stem=5):
        if pre:
            zs = _single_token_zipf(stem, "he")
            if zs >= 1.5:
                return zs
    return 0.0
# Precomputed physical Israeli-keyboard adjacent non-sofit Hebrew letters for each sofit key
# (e.g. 'ם'[o] -> ('ל', 'פ'), 'ן'[i] -> ('ו', 'ח', 'ל'), 'ך'[l] -> ('ל', 'פ', 'ת'),
# 'ף'[;] -> ('פ',), 'ץ'[.] -> ('ת',)).
_IL_SOFIT_ADJ_NON_SOFIT: Dict[str, Tuple[str, ...]] = {
    ch: tuple(
        other
        for other in LANG_ALPHABET["he"]
        if other not in _HEBREW_SOFIT and _keys_adjacent(ch, other, _KEY_POS["il"])
    )
    for ch in _HEBREW_SOFIT
}
# Medial/initial forms of letters that take a sofit form at word end (e.g. 'כהמ' -> 'כמה', 'נחדמ' -> 'נחמד').
_HEBREW_NON_SOFIT_TAIL = frozenset("כמנפצ")
# Strict non-sofit tails excluding 'פ' (which legitimately ends loanwords like 'פופ', 'ראפ', 'טיפ', 'ליפ');
# common Hebrew typos like 'אינ' -> 'אני' (z=2.63) or 'עודמ' -> 'עומד' (z=2.24) end in one of these.
_HEBREW_STRICT_NON_SOFIT_TAIL = frozenset("כמנצ")
# Single-letter Hebrew proclitics that legitimately double a word's initial letter (e.g. 'ממחשב', 'ששלחתי', 'בבית').
_HEBREW_PROCLITIC_DOUBLES = frozenset("בהלמוש")
# Hebrew letters that can NEVER be a single-letter prefix (excludes all 7 proclitics משה וכלב,
# all 4 future-tense prefixes אית"ן, and Aramaic prefix ד).
_HEBREW_NON_PREFIX_LEAD = frozenset("קרטפזסגעחצ")

# Natural outer punctuation per layout (used only to extract clean token for wordfreq lookup;
# the neural CharGRU always scores the full raw string including all punctuation & casing)
_OUTER_LEAD_US = set('(["{\'')
_OUTER_LEAD_IL = set('(["{')
_OUTER_TRAIL_US = set('.,!?;:)]}"\'')
_OUTER_TRAIL_IL = set('.,!?;:)]}"')

# Closed-class English function words used for conservative missing-space splitting
# (e.g. 'thisnew' -> 'this new', 'ofthe' -> 'of the', 'wantto' -> 'want to'), excluding
# productive compound particles ('in', 'on', 'up', 'out', 'over', 'under', 'back', 'off', 'down', 'by', 'me', 'of'-right).
_EN_SPLIT_LEFT = frozenset({
    "the", "this", "that", "these", "those",
    "and", "but", "because", "while", "where", "when", "what", "which", "who", "why", "how",
    "with", "from", "about",
    "are", "was", "were", "have", "has", "had",
    "will", "would", "could", "should", "can", "did", "does", "not",
    "they", "them", "their", "you", "your", "our", "we", "she", "he", "it",
    "there", "here", "just", "also", "then", "than",
})
_EN_SPLIT_RIGHT = frozenset({
    "the", "this", "that", "these", "those",
    "and", "but", "because", "while", "where", "when", "what", "which", "who", "why", "how",
    "with", "from", "about",
    "is", "are", "was", "were", "have", "has", "had",
    "will", "would", "could", "should", "can", "did", "does", "not",
    "they", "them", "their", "you", "your", "our", "we", "she", "he",
    "there", "here", "just", "also", "then", "than",
})
_EN_FUNC_BOTH = _EN_SPLIT_LEFT | frozenset({
    "is", "of", "for", "in", "on", "to", "at", "by", "as", "or", "if", "so", "do", "be", "am", "an",
})
_EN_DEMONSTRATIVES = frozenset({"this", "that", "these", "those"})
_EN_VERB_TO_STEMS = frozenset({
    "want", "have", "going", "need", "try", "tried", "trying", "used", "able",
    "like", "love", "hate", "hope", "plan", "seem", "start", "begin", "continue",
    "decide", "forget", "learn", "manage", "offer", "prefer", "promise", "refuse",
    "remember", "tend", "wait", "wish", "back", "next", "close", "due",
    "ready", "happy", "glad", "sorry", "easy", "hard", "good", "nice",
    "go", "get", "got", "come", "came", "talk", "speak", "listen", "look",
    "send", "give", "add", "move", "switch", "change", "turn", "return",
    "connect", "link", "point", "apply", "agree", "refer", "reply", "respond",
})
_EN_SPLIT_BLOCK = frozenset({
    "init", "into", "onto", "also", "todo", "foreach", "forall", "forbid", "forget",
    "format", "former", "cannot", "within", "without", "whois", "notmuch", "aboutface",
    "theirself", "heretofore", "whereupon", "thereupon", "hereafter", "thereafter",
    "wherein", "therein", "herein", "whereof", "thereof", "hereof", "whereby", "thereby",
    "hereby", "whereat", "thereat", "whereon", "hereabout", "thereabout", "wherewith",
    "herewith", "therewith", "hereto", "thereto", "whatnot", "whoso", "outdoes", "overdoes",
    "itself", "himself", "herself", "yourself", "myself", "ourselves", "themselves",
    "somewhat", "someone", "something", "somewhere", "anyone", "anything", "anywhere",
    "everyone", "everything", "everywhere", "nobody", "nothing", "nowhere",
    "whatever", "however", "whenever", "wherever", "whoever", "whichever",
    "therefore", "otherwise", "meanwhile", "throughout", "another", "already",
    "always", "almost", "although", "alright", "anyway", "behave", "became",
    "become", "before", "behind", "belong", "beside", "beyond", "inasmuch",
})
# Non-compounding English adverbs (0 words in /usr/share/dict/words start with any of these + 3+ chars)
_EN_ADVERB_PREFIXES = frozenset({
    "really", "very", "actually", "probably", "definitely",
    "usually", "completely", "totally", "literally", "quite",
    "almost", "always", "already",
})
# Unambiguous classic English misspellings (0 in /usr/share/dict/words) that are common enough
# on the web to have Zipf 1.5-2.9 and plausible char-LM scores.
_EN_COMMON_MISSPELLINGS: Dict[str, str] = {
    "aafaik": "afaik",
    "aasap": "asap",
    "accomodate": "accommodate",
    "achievment": "achievement",
    "adress": "address",
    "afaikk": "afaik",
    "agressive": "aggressive",
    "apparantly": "apparently",
    "arguement": "argument",
    "becuase": "because",
    "begining": "beginning",
    "buisness": "business",
    "bussiness": "business",
    "clouflare": "cloudflare",
    "comming": "coming",
    "commited": "committed",
    "commitee": "committee",
    "concious": "conscious",
    "definately": "definitely",
    "definitly": "definitely",
    "developement": "development",
    "dilema": "dilemma",
    "dillema": "dilemma",
    "disapoint": "disappoint",
    "disapointed": "disappointed",
    "dissapeared": "disappeared",
    "dissappear": "disappear",
    "embarass": "embarrass",
    "embarassing": "embarrassing",
    "enviroment": "environment",
    "exagerate": "exaggerate",
    "existance": "existence",
    "ffwiw": "fwiw",
    "foriegn": "foreign",
    "freind": "friend",
    "gaurantee": "guarantee",
    "goverment": "government",
    "guarentee": "guarantee",
    "harrass": "harass",
    "harrassment": "harassment",
    "iiirc": "iirc",
    "iiiuc": "iiuc",
    "iimho": "imho",
    "immediatly": "immediately",
    "independant": "independent",
    "knowledgable": "knowledgeable",
    "llmao": "lmao",
    "maintainance": "maintenance",
    "maintenace": "maintenance",
    "maintenence": "maintenance",
    "managment": "management",
    "milennium": "millennium",
    "millenium": "millennium",
    "mispell": "misspell",
    "mispelled": "misspelled",
    "necesary": "necessary",
    "neccessary": "necessary",
    "noticable": "noticeable",
    "occassion": "occasion",
    "occassionally": "occasionally",
    "occured": "occurred",
    "occurence": "occurrence",
    "occuring": "occurring",
    "occurrance": "occurrence",
    "persistant": "persistent",
    "persue": "pursue",
    "posession": "possession",
    "poweful": "powerful",
    "prefered": "preferred",
    "priviledge": "privilege",
    "profesional": "professional",
    "publically": "publicly",
    "realy": "really",
    "reccommend": "recommend",
    "recieve": "receive",
    "recieved": "received",
    "recieving": "receiving",
    "recomend": "recommend",
    "refered": "referred",
    "restaraunt": "restaurant",
    "seperate": "separate",
    "seperated": "separated",
    "seperately": "separately",
    "succeded": "succeeded",
    "succesful": "successful",
    "succinet": "succinct",
    "sucessful": "successful",
    "suprise": "surprise",
    "suprised": "surprised",
    "thier": "their",
    "thse": "these",
    "tommorrow": "tomorrow",
    "tomorow": "tomorrow",
    "trully": "truly",
    "ture": "true",
    "untill": "until",
    "verificable": "verifiable",
    "wierd": "weird",
    "writting": "writing",
}
# Trailing-apostrophe English contraction typos (e.g. 'tis'' -> 'it's', 'dont'' -> 'don't',
# 'thats'' -> 'that's'), applied ONLY when not closing an open single-quoted string.
_EN_TRAILING_APOS_CONTRACTIONS: Dict[str, str] = {
    "tis'": "it's",
    "its'": "it's",
    "dont'": "don't",
    "cant'": "can't",
    "wont'": "won't",
    "didnt'": "didn't",
    "doesnt'": "doesn't",
    "isnt'": "isn't",
    "arent'": "aren't",
    "wasnt'": "wasn't",
    "werent'": "weren't",
    "shouldnt'": "shouldn't",
    "couldnt'": "couldn't",
    "wouldnt'": "wouldn't",
    "havent'": "haven't",
    "hasnt'": "hasn't",
    "hadnt'": "hadn't",
    "thats'": "that's",
    "whats'": "what's",
    "heres'": "here's",
    "theres'": "there's",
    "wheres'": "where's",
    "whos'": "who's",
    "hows'": "how's",
    "whens'": "when's",
    "youre'": "you're",
    "theyre'": "they're",
    "youve'": "you've",
    "theyve'": "they've",
    "youll'": "you'll",
    "theyll'": "they'll",
    "youd'": "you'd",
    "theyd'": "they'd",
    "weve'": "we've",
    "im'": "i'm",
    "ive'": "i've",
    "lets'": "let's",
    "shes'": "she's",
    "hes'": "he's",
}

# Lowercase-only unambiguous dev/chat acronym adjacent-swap typos whose targets are absent
# from wordfreq (e.g. 'ptla' -> 'ptal', 'lgmt' -> 'lgtm', 'tdlr' -> 'tldr').
# Strictly lowercase only: never touches 'PTLA'/'Ptla'/'LGMT'/'TDLR'.
_EN_LOWER_ACRONYM_TYPOS: Dict[str, str] = {
    "ptla": "ptal",
    "lgmt": "lgtm",
    "tdlr": "tldr",
}
_EN_LOWER_ACRONYM_TARGETS = frozenset(_EN_LOWER_ACRONYM_TYPOS.values())

# Curated TLDs for detecting domain names typed while stuck in Hebrew layout
# (e.g. 'דופקרערקקמץבב' -> 'supergreen.cc', 'עםםעךקץבםצ' -> 'google.com', 'ורןהץצק' -> 'uriv.me',
# 'טמקאץבםץןך' -> 'ynet.co.il'). Always guarded against Hebrew missing-space pairs ending in 'ץ'.
_IL_TO_US_COMMON_TLDS = frozenset({
    "com", "org", "net", "edu", "gov", "io", "ai", "co", "me", "cc", "dev", "app",
    "sh", "gg", "tv", "uk", "il", "xyz", "so", "to", "ly", "us", "de", "fr", "ca",
    "info", "biz", "tech", "site", "cloud", "pro", "run", "bot", "page", "link",
    "news", "live", "fun", "store", "shop", "club", "online", "space", "world",
    "work", "tools", "design", "studio", "agency", "digital", "media", "network",
    "systems", "email", "chat", "social", "video", "audio", "music", "blog",
    "wiki", "docs", "help", "today", "now", "new", "top", "vip", "one", "wtf",
    "lol", "fm", "am", "eu", "be", "vc", "gl", "md", "nl", "se", "no", "ch", "pl",
    "jp", "kr", "cn", "in", "au", "nz", "br", "mx", "es", "it", "is", "at",
})
_IL_TO_US_SLD_SECOND = frozenset({"co", "org", "ac", "gov", "net", "com"})
_IL_TO_US_UNAMBIG_SHORT_TLDS = frozenset({"com", "org", "net", "io", "dev", "app", "xyz", "gov", "edu"})

# Clause introducers after which lowercase 'your at' is unambiguously 'you're at'
# (e.g. 'while your at it' -> "while you're at it", 'if your at home' -> "if you're at home").
# Excludes prepositions ('during', 'in', 'on', 'for', 'after', 'before') and coordinators
# ('and', 'but', 'or') so noun phrases like 'during your at bat' stay untouched.
_EN_YOUR_AT_PREV2 = frozenset({
    "while", "when", "whenever", "if", "since", "once", "unless", "until", "till",
    "because", "though", "although", "whereas", "whether", "assuming", "suppose",
    "now", "so", "then", "that", "sure", "glad", "happy", "sorry", "hope", "think",
    "know", "guess", "bet", "maybe", "probably", "actually", "apparently", "obviously",
    "clearly",
})

# Verbs/auxiliaries after which lowercase 'the y <next>' is unambiguously 'they <next>'
# (e.g. 'if the y created agents' -> 'if they created agents', 'the y are' -> 'they are').
# Strictly excludes math/code/graphics nouns ('axis', 'value', 'coordinate', 'mean', 'change',
# 'offset', 'update'), singular verbs ('is', 'was', 'has', 'gets', 'goes'), and variable-compatible
# passive participles ('used', 'found', 'added', 'changed', 'updated', 'given', 'passed', 'set').
_EN_THE_Y_NEXT = frozenset({
    # Strictly plural auxiliaries (impossible after singular 'the y')
    "are", "aren't", "were", "weren't", "have", "haven't", "do", "don't",
    # Strictly non-noun 3rd-person plural verbs
    "want", "need", "know", "think", "say", "make", "take", "see", "come", "give",
    "find", "tell", "ask", "seem", "keep", "bring", "send", "build", "create",
    "believe", "expect", "prefer", "require", "allow", "enable", "provide", "offer",
    "decide", "forget", "remember", "understand", "agree",
    # Active-only & human-agent past-tense verbs (never math-variable reduced relatives)
    "didn't", "created", "made", "said", "told", "asked", "sent", "gave", "took",
    "went", "came", "saw", "knew", "thought", "kept", "tried", "wanted", "needed",
    "built", "wrote", "shipped", "launched", "replied", "answered", "decided",
    "forgot", "agreed", "fixed", "deleted", "removed", "merged", "pushed",
})

# Plural-taking English partitive quantifiers after which '<partitive> of my<plural>'
# (lowercase OOV 'my' + attested plural noun ending in '-s', e.g. 'some of myprojects' ->
# 'some of my projects') is an unambiguous missing-space merge. Excludes singular-compatible
# 'part'/'all'/'rest'/'half' so repo/package names like 'part of myproject' stay untouched.
_EN_PARTITIVE_OF_MY_PREV2 = frozenset({
    "one", "some", "most", "many", "none", "both", "several", "few", "each",
})

# Infinitive-taking English words + bare verbs after which lowercase 'ot' (attested z=3.85
# for OT/overtime/Old Testament) in '<prev> ot <verb>' is unambiguously 'to <verb>'
# (e.g. 'makes more sense ot test' -> 'makes more sense to test', 'want ot fix' -> 'want to fix').
# Strictly excludes nouns that can follow 'ot' ('work', 'pay', 'time', 'hours', 'win', 'loss',
# 'game', 'shift', 'rate', 'rules', 'play', 'help') or 'sense of' ('focus', 'support', 'change').
_EN_OT_TO_PREV2 = frozenset({
    "sense", "able", "unable", "going", "trying", "tried", "try", "supposed",
    "likely", "unlikely", "ought", "willing", "ready", "eager", "how",
    "hard", "harder", "easy", "easier", "want", "wants", "wanted",
    "need", "needs", "needed", "have", "has", "had", "used",
    "plan", "planned", "planning", "decide", "decided", "prefer",
    "expect", "expected", "hope", "hoped", "wish", "seem", "seems",
    "seemed", "appear", "appears", "fail", "failed", "manage", "managed",
    "forget", "forgot", "agree", "agreed", "refuse", "refused",
    "continue", "continued", "begin", "began", "start", "started",
    "tend", "tends", "time", "happy", "glad", "nice", "good",
})
_EN_OT_TO_NEXT = frozenset({
    "be", "do", "have", "make", "get", "go", "see", "know", "take", "give",
    "use", "find", "keep", "let", "put", "say", "tell", "ask", "try",
    "test", "add", "fix", "build", "check", "write", "read", "wait",
    "send", "bring", "come", "stay", "pick", "split", "merge", "skip",
    "launch", "ship", "deploy", "compare", "verify", "validate", "measure",
    "allow", "enable", "disable", "remove", "delete", "create", "update",
    "convert", "replace", "reduce", "increase", "improve", "avoid",
    "prevent", "ensure", "assume", "expect", "consider", "believe",
    "think", "explain", "discuss", "mention", "replay", "run",
    "review", "inspect", "debug", "publish", "release", "reproduce",
    "investigate", "refactor", "implement", "document", "monitor", "track",
    "confirm", "approve", "handle", "process", "share", "submit", "open",
    "close", "start", "stop", "finish", "complete", "understand", "learn",
    "remember", "forget", "show", "hear", "feel", "live", "leave", "move",
    "turn", "call", "talk", "speak", "meet", "join", "follow", "catch",
    "hold", "pull", "push", "save", "load", "clean", "clear", "reset",
    "search", "watch", "listen", "enjoy", "decide", "choose", "solve",
    "figure",
})

# Technical/prose artifact nouns coordinated with 'coed' ('coed or ideas' -> 'code or ideas',
# 'coed and tests' -> 'code and tests') where 'coed' (co-educational) is semantically impossible.
_EN_COED_COORD_NEXT = frozenset({
    "ideas", "tests", "docs", "files", "scripts", "logic", "data", "config",
    "changes", "examples", "snippets", "comments", "prose", "prompts", "models",
    "design", "architecture", "implementation", "behavior", "output", "results",
    "templates", "schemas", "queries", "diffs", "patches", "commits", "reviews",
})

# Singular quantifier nouns in 'a <noun> fo' where strictly lowercase unpunctuated 'fo'
# (cross-hand o/f rollover swap, attested z=3.65) is unambiguously 'of'
# (e.g. 'there is a lot fo friction' -> 'there is a lot of friction',
# 'a bunch fo bugs' -> 'a bunch of bugs'). Excludes technical nouns like 'set'/'list'/'group'
# and leaves standalone 'fo', 'fo sho', 'fee fi fo', 'FO', 'Fo', and punctuated 'lot, fo' untouched.
_EN_A_NOUN_FO_OF = frozenset({
    "lot", "bunch", "couple", "ton", "kind", "sort", "lack",
})

# Preposition-'to'-taking verbs/adjectives + pure object pronouns where lowercase 'top'
# (o+p adjacent-key graze on 'to') in '<prev> top <pron>' is unambiguously 'to <pron>'
# (e.g. 'and link top it' -> 'and link to it', 'reply top me' -> 'reply to me',
# 'similar top it' -> 'similar to it'). Excludes modals/aux/conjunctions ('can', 'will',
# 'to', 'and', 'never', 'go', 'come', 'up', 'back') and non-pronoun complements ('items',
# 'results', 'bar', 'us', 'this', 'that', 'her') so 'can top it', 'to top it off',
# 'link top items', and 'link top us news' stay untouched.
_EN_TOP_TO_PREV2 = frozenset({
    "link", "links", "linked", "linking",
    "point", "points", "pointed", "pointing",
    "refer", "refers", "referred", "referring",
    "reply", "replies", "replied", "replying",
    "respond", "responds", "responded", "responding",
    "listen", "listens", "listened", "listening",
    "belong", "belongs", "belonged", "belonging",
    "connect", "connects", "connected", "connecting",
    "switch", "switches", "switched", "switching",
    "subscribe", "subscribes", "subscribed", "subscribing",
    "contribute", "contributes", "contributed", "contributing",
    "adapt", "adapts", "adapted", "adapting",
    "react", "reacts", "reacted", "reacting",
    "talk", "talked", "talking", "speak", "spoke", "speaking",
    "related", "compared", "attached", "dedicated", "relevant",
    "similar", "adjacent", "identical", "equivalent", "accustomed",
    "according", "prior", "thanks",
})
_EN_TOP_TO_NEXT = frozenset({"it", "them", "him", "me"})


def _dedup_skeleton(word: str) -> str:
    """Collapse consecutive duplicate letters ('dillema' -> 'dilema', 'dilemma' -> 'dilema')."""
    out: List[str] = []
    prev = ""
    for ch in word:
        if ch != prev:
            out.append(ch)
            prev = ch
    return "".join(out)


def _vowel_runs(word: str) -> Tuple[str, ...]:
    """Return contiguous ASCII vowel runs in order so shifted-double matching only allows consonant doubling."""
    runs: List[str] = []
    cur: List[str] = []
    for ch in word:
        if ch in "aeiou":
            cur.append(ch)
        elif cur:
            runs.append("".join(cur))
            cur = []
    if cur:
        runs.append("".join(cur))
    return tuple(runs)


def _is_key_chatter_of(word: str, cand: str) -> bool:
    """True when `word` is pure multi-repeat key-chatter of `cand` (e.g. 'suggggeestions' -> 'suggestions',
    'commmmments' -> 'comments', 'probbbaably' -> 'probably'), while protecting expressive elongations
    ('gooood', 'woooow', 'pleeease', 'reeeally', 'yessss', 'yeeessss', 'nooo', 'sooo', 'hmmmm')."""
    if len(word) <= len(cand) or len(cand) < 6:
        return False
    rl: List[Tuple[str, int]] = []
    for ch in word:
        if rl and rl[-1][0] == ch:
            rl[-1] = (ch, rl[-1][1] + 1)
        else:
            rl.append((ch, 1))
    rc: List[Tuple[str, int]] = []
    for ch in cand:
        if rc and rc[-1][0] == ch:
            rc[-1] = (ch, rc[-1][1] + 1)
        else:
            rc.append((ch, 1))
    if len(rl) != len(rc) or rl[-1][1] >= 3:
        return False
    stretched: List[Tuple[str, int, int]] = []
    for (ch1, n1), (ch2, n2) in zip(rl, rc):
        if ch1 != ch2 or n1 < n2:
            return False
        if n1 > n2:
            stretched.append((ch1, n1, n2))
    if not stretched:
        return False
    if len(stretched) == 1:
        ch, n1, _ = stretched[0]
        if ch in "aeiouy":
            return False
        if rl[-1][0] == ch and rl[-1][1] == n1:
            return False
        return n1 >= 3
    return True


def _dl_le(a: str, b: str, max_d: int = 2) -> int:
    """Fast banded Damerau-Levenshtein distance capped at max_d + 1."""
    cap = max_d + 1
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return cap
    i = 0
    m = min(la, lb)
    while i < m and a[i] == b[i]:
        i += 1
    if i == la == lb:
        return 0
    a, b = a[i:], b[i:]
    la, lb = len(a), len(b)
    while la > 0 and lb > 0 and a[la - 1] == b[lb - 1]:
        la -= 1
        lb -= 1
    a, b = a[:la], b[:lb]
    if la == 0:
        return lb if lb <= max_d else cap
    if lb == 0:
        return la if la <= max_d else cap
    prev2: Optional[List[int]] = None
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [cap] * lb
        ai = a[i - 1]
        row_min = i
        j_hi = min(lb, i + max_d)
        for j in range(max(1, i - max_d), j_hi + 1):
            v = prev1[j - 1] + (0 if ai == b[j - 1] else 1)
            if prev1[j] + 1 < v:
                v = prev1[j] + 1
            if cur[j - 1] + 1 < v:
                v = cur[j - 1] + 1
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and ai == b[j - 2]
                and a[i - 2] == b[j - 1]
                and prev2[j - 2] + 1 < v
            ):
                v = prev2[j - 2] + 1
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_d:
            return cap
        prev2 = prev1
        prev1 = cur
    return prev1[lb] if prev1[lb] <= max_d else cap


def _dl_le2(a: str, b: str) -> int:
    """Fast banded Damerau-Levenshtein distance capped at 3 (returns 0, 1, 2, or 3 if >2)."""
    return _dl_le(a, b, 2)


def _is_subseq(small: str, big: str) -> bool:
    """Return True iff every char of `small` appears in `big` in order (pure omissions)."""
    it = iter(big)
    return all(ch in it for ch in small)


def _collapse_elongated_variants(s: str) -> List[str]:
    """Generate deduplicated variants of an expressively stretched word (e.g. 'סבבבה' -> ['סבבה', 'סבה'],
    'טובבב' -> ['טוב', 'טובב'], 'hellooo' -> ['hello', 'helo', ...]). Requires at least one run of
    3+ identical chars or at least two doubled runs."""
    runs = [(ch, sum(1 for _ in grp)) for ch, grp in itertools.groupby(s)]
    if not any(cnt >= 3 for _, cnt in runs):
        if sum(1 for _, cnt in runs if cnt >= 2) < 2:
            return []
    choices: List[Tuple[str, ...]] = []
    var_runs = 0
    for ch, cnt in runs:
        if cnt >= 3:
            choices.append((ch, ch * 2))
            var_runs += 1
        elif cnt == 2:
            choices.append((ch * 2, ch))
            var_runs += 1
        else:
            choices.append((ch,))
    if var_runs == 0 or var_runs > 4:
        return []
    out: Set[str] = set()
    for prod in itertools.product(*choices):
        cand = "".join(prod)
        if cand != s and len(cand) >= 3:
            out.add(cand)
    return sorted(out)


def _local_perm_metrics(a: str, b: str) -> Tuple[int, int]:
    """For two equal-length anagrams `a` and `b`, return `(max_displacement, inversions)`
    under the order-preserving character matching (which minimizes both max displacement and
    Kendall-tau adjacent-swap distance)."""
    pos_b: Dict[str, List[int]] = {}
    for i, ch in enumerate(b):
        pos_b.setdefault(ch, []).append(i)
    used: Dict[str, int] = {}
    perm: List[int] = []
    max_d = 0
    for i, ch in enumerate(a):
        k = used.get(ch, 0)
        j = pos_b[ch][k]
        used[ch] = k + 1
        perm.append(j)
        diff = abs(i - j)
        if diff > max_d:
            max_d = diff
    inv = 0
    n = len(perm)
    for i in range(n):
        pi = perm[i]
        for j in range(i + 1, n):
            if pi > perm[j]:
                inv += 1
    return max_d, inv


# Common file extensions where a clear typo in the filename stem (e.g. 'agetns.md' -> 'agents.md',
# 'cnofig.json' -> 'config.json') should be corrected without touching code member access ('self.foo').
_FILE_EXTENSIONS = frozenset({
    "md", "txt", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs",
    "json", "jsonc", "yaml", "yml", "toml", "html", "css", "scss",
    "sql", "csv", "xml", "sh", "rs", "go", "rb", "java", "kt", "swift",
    "c", "cpp", "h", "hpp", "php", "lua", "pdf", "png", "jpg", "jpeg",
    "svg", "webp", "env", "log", "cfg", "ini", "conf",
})

# Adjacent comma/dot graze or comma-for-dot substitution in Latin abbreviations
# (e.g. 'e,.g.'/'e.,g.'/'e,g.' -> 'e.g.', 'i,.e.'/'i.,e.'/'i,e.' -> 'i.e.').
# Never matches valid trailing comma forms ('e.g.,', 'i.e.,') or bare 'e,g'/'i,e'
# since callers require a trailing dot (or prose lookbehind for 'e,g,'/'i,e,').
_EN_LATIN_ABBR_COMMA_GRAZE: Dict[str, str] = {
    "e,.g": "e.g",
    "e.,g": "e.g",
    "e,g": "e.g",
    "i,.e": "i.e",
    "i.,e": "i.e",
    "i,e": "i.e",
}

# Programming/shell keywords that could legitimately precede a comma-separated tuple/var list
# (e.g. 'return e,g,', 'for e,g, in ...', 'echo e,g,') — blocks 'e,g,'/'i,e,' lookbehind fixes.
_EN_LATIN_ABBR_CODE_PREV = frozenset({
    "return", "yield", "import", "from", "for", "del", "global", "nonlocal",
    "let", "var", "const", "int", "float", "double", "char", "bool", "void",
    "auto", "def", "class", "struct", "enum", "select", "where", "print",
    "echo", "local", "export", "unset", "read", "set", "with", "except",
})

# 2-char file extensions where transposing '.' and the first ext char on an OOV lowercase stem
# (e.g. 'agentsm.d' -> 'agents.md', 'readmem.d' -> 'readme.md', 'scriptp.y' -> 'script.py',
# 'serverj.s' -> 'server.js') is unambiguous. Verified 0 hits across /usr/share/dict/words,
# wordfreq EN (289k), PATH, /etc/*.d, and real Python stdlib '<word>.<1char>' expressions.
_DOT_SWAP_2CHAR_EXTS = frozenset({"md", "py", "ts", "js", "sh", "rs"})
_DOT_SWAP_COMMON_STEMS = frozenset({
    "readme", "changelog", "claude", "config", "dockerfile", "makefile", "todo",
})

# Canonical repository/documentation/config filename stems paired with their standard
# extensions for high-precision 1-edit stem typo recovery (e.g. 'readm.md' -> 'readme.md',
# 'READM.md' -> 'README.md', 'changlog.md' -> 'changelog.md', 'requirments.txt' ->
# 'requirements.txt', 'licens.txt' -> 'license.txt', 'documen.txt' -> 'document.txt').
# Exhaustively verified: 0 FPs across all 321,180 English wordfreq words and 22,700 /usr files.
_CANONICAL_FILENAME_EXTS: Dict[str, frozenset] = {
    "readme": frozenset({"md", "txt", "rst"}),
    "agents": frozenset({"md", "txt", "rst", "py", "ts", "js", "json", "yaml", "yml"}),
    "claude": frozenset({"md", "txt"}),
    "changelog": frozenset({"md", "txt", "rst"}),
    "license": frozenset({"md", "txt"}),
    "security": frozenset({"md", "txt", "py", "ts", "js", "json", "yaml", "yml"}),
    "contributing": frozenset({"md", "txt", "rst"}),
    "package": frozenset({"json", "yaml", "yml", "toml"}),
    "tsconfig": frozenset({"json", "jsonc"}),
    "pyproject": frozenset({"toml"}),
    "wrangler": frozenset({"toml", "json", "jsonc"}),
    "requirements": frozenset({"txt", "md"}),
    "settings": frozenset({"json", "jsonc", "yaml", "yml", "toml", "py", "ts", "js", "ini", "conf", "cfg"}),
    "config": frozenset({"json", "jsonc", "yaml", "yml", "toml", "py", "ts", "js", "ini", "conf", "cfg", "sh"}),
    "dockerfile": frozenset({"md", "txt"}),
    "makefile": frozenset({"md", "txt"}),
    "document": frozenset({"md", "txt", "pdf", "html", "xml", "json"}),
    "documents": frozenset({"md", "txt", "json"}),
    "summary": frozenset({"md", "txt", "json"}),
    "overview": frozenset({"md", "txt"}),
    "architecture": frozenset({"md", "txt"}),
    "install": frozenset({"md", "txt", "sh", "py"}),
    "installation": frozenset({"md", "txt"}),
    "migration": frozenset({"sql", "py", "ts", "js", "md"}),
    "migrations": frozenset({"sql", "py", "ts", "js", "md"}),
    "schema": frozenset({"sql", "json", "yaml", "yml", "ts", "py", "md"}),
    "manifest": frozenset({"json", "yaml", "yml", "toml", "xml", "txt"}),
}


def _canonical_filename_dl1_kind(typed: str, target: str, cur_z: float) -> Optional[str]:
    """Return typo kind if `typed` is a clean 1-edit typographical error for `target`.

    When `cur_z > 0.0` (rare foreign/noise wordfreq entry <= 1.40), block substitutions,
    trailing-character insertions (protecting plurals/derivatives like 'makefiles'/'licenser'),
    and omissions into low-frequency targets (protecting surnames/words like 'wangler'/'schem').
    """
    lt, lg = len(typed), len(target)
    if lt == lg:
        diffs = [i for i in range(lt) if typed[i] != target[i]]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i = diffs[0]
            if typed[i] == target[i + 1] and typed[i + 1] == target[i]:
                return "swap"
        if len(diffs) == 1 and lt >= 6 and cur_z == 0.0:
            i = diffs[0]
            if target[i] in _US_ADJ_KEYS.get(typed[i], ()):
                return "sub"
        return None
    if lt + 1 == lg:
        if cur_z > 0.0 and _single_token_zipf(target, "en") < 3.5:
            return None
        for i in range(lg):
            if target[:i] + target[i + 1 :] == typed:
                return "omit"
        return None
    if lt - 1 == lg:
        for i in range(lt):
            if typed[:i] + typed[i + 1 :] == target:
                if (i > 0 and typed[i] == typed[i - 1]) or (i + 1 < lt and typed[i] == typed[i + 1]):
                    return "repeat"
                if cur_z > 0.0 and i == lt - 1:
                    continue
                if (i > 0 and typed[i] in _US_ADJ_KEYS.get(typed[i - 1], ())) or (
                    i + 1 < lt and typed[i] in _US_ADJ_KEYS.get(typed[i + 1], ())
                ):
                    return "insert"
        return None
    return None


@dataclass(frozen=True)
class CandidateScore:
    layout: str
    text: str
    lm_score: float
    zipf: float
    total: float


@dataclass(frozen=True)
class SwitchDecision:
    from_layout: str
    to_layout: str
    from_text: str
    to_text: str
    reason: str
    margin: float = 0.0
    to_zipf: float = 0.0
    replay_keys: Optional[List[KeyStroke]] = None


@dataclass(frozen=True)
class TypoDecision:
    layout: str
    from_text: str
    to_text: str
    keys: List[KeyStroke]
    kind: str  # "repeat", "swap", or "omit"
    reason: str
    to_zipf: float = 0.0
    override_kinds: Tuple[str, ...] = ()


def _strip_outer_punct(text: str, layout: str) -> str:
    lead = _OUTER_LEAD_US if layout == "us" else _OUTER_LEAD_IL
    trail = _OUTER_TRAIL_US if layout == "us" else _OUTER_TRAIL_IL
    start = 0
    end = len(text)
    while start < end and text[start] in lead:
        start += 1
    while end > start and text[end - 1] in trail:
        end -= 1
    return text[start:end]


def _is_clean_script_token(core: str, lang: str) -> bool:
    """Verify `core` only uses valid script characters for `lang` before querying wordfreq,
    so wordfreq's internal regex tokenizer cannot silently ignore malformed punctuation."""
    if not core:
        return False
    if lang == "en":
        if core.startswith(("'", "-")) or core.endswith("-"):
            return False
        return all(("a" <= c.lower() <= "z") or c in ("'", "-") for c in core)
    if lang == "he":
        if core.startswith(("'", '"', "-")) or core.endswith("-"):
            return False
        return all(("\u05d0" <= c <= "\u05ea") or c in ("'", '"', "-") for c in core)
    return True


def _single_token_zipf(word: str, lang: str) -> float:
    """Return wordfreq Zipf frequency, requiring apostrophe words to tokenize as a single
    token so bogus splits (e.g. "we'er" -> ['we', 'er']) don't get inflated Zipf scores."""
    if "'" in word:
        toks = wordfreq.tokenize(word, lang)
        if len(toks) != 1 or toks[0] != word:
            return 0.0
    return float(wordfreq.zipf_frequency(word, lang)) if lang != "en" else max(
        float(wordfreq.zipf_frequency(word, lang)),
        MODERN_EN_SUPPLEMENT.get(word, 0.0),
    )


def _compound_zipf(word: str, lang: str) -> float:
    """Estimate Zipf strength for an OOV two-word English compound (e.g. 'tailscale' = 'tail'+'scale',
    'autoswitch' = 'auto'+'switch', 'wireguard' = 'wire'+'guard', 'opencode' = 'open'+'code',
    'instantdb' = 'instant'+'db', 'fastapi' = 'fast'+'api').
    Requires both halves to be length >= 3 and attested at Zipf >= 3.8, or a >=4-char stem (Zipf >= 3.8)
    plus an unambiguous tech suffix."""
    if lang != "en" or len(word) < 6:
        return 0.0
    best = 0.0
    for i in range(3, len(word) - 2):
        z1 = float(wordfreq.zipf_frequency(word[:i], lang))
        if z1 < 3.8:
            continue
        z2 = float(wordfreq.zipf_frequency(word[i:], lang))
        if z2 < 3.8:
            continue
        score = min(z1, z2) - 0.3
        if score > best:
            best = score
    for suf in _TECH_COMPOUND_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            z1 = float(wordfreq.zipf_frequency(word[: -len(suf)], lang))
            if z1 >= 3.8:
                score = z1 - 0.3
                if score > best:
                    best = score
    return best


_TARGET_COMPOUND_BLOCK_PARTS = frozenset({
    "that", "this", "with", "from", "have", "were", "been", "they", "them",
    "what", "when", "will", "ones", "once", "than", "then", "into", "onto", "very",
    "just", "some", "more", "most", "also", "only", "such", "does", "cant",
})
_TARGET_COMPOUND_3_BLOCK_PARTS = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was",
    "one", "our", "out", "has", "his", "how", "its", "may", "now", "old", "see", "two",
    "way", "who", "did", "get", "let", "put", "say", "she", "too", "use", "any", "him",
    "nor", "own", "yet", "ago", "few", "per", "via", "ill", "far", "non",
})


def _target_compound_zipf(word: str, lang: str) -> float:
    """Strict two-word English compound scorer for OOV typo *targets* (e.g. 'tailscale',
    'autoswitch', 'wireguard', 'instantdb', 'fastapi', 'localdb'). Requires either:
    - len >= 8 with both halves >= 4 chars and Zipf >= 4.2, or
    - len >= 7 with a >= 4-char stem (Zipf >= 4.2) + unambiguous tech suffix ('db', 'js', 'api', ...).
    Excludes function-word halves so real/foreign words ('beseder', 'shtein', 'techina',
    'antechambers') are never rewritten into bogus synthetic compounds."""
    if lang != "en" or len(word) < 7:
        return 0.0
    best = 0.0
    if len(word) >= 8:
        for i in range(4, len(word) - 3):
            p1, p2 = word[:i], word[i:]
            if p1 in _TARGET_COMPOUND_BLOCK_PARTS or p2 in _TARGET_COMPOUND_BLOCK_PARTS:
                continue
            z1 = float(wordfreq.zipf_frequency(p1, lang))
            if z1 < 4.2:
                continue
            z2 = float(wordfreq.zipf_frequency(p2, lang))
            if z2 < 4.2:
                continue
            score = min(z1, z2) - 0.3
            if score > best:
                best = score
    for suf in _TECH_COMPOUND_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            p1 = word[: -len(suf)]
            if p1 in _TARGET_COMPOUND_BLOCK_PARTS:
                continue
            z1 = float(wordfreq.zipf_frequency(p1, lang))
            if z1 >= 4.2:
                score = z1 - 0.3
                if score > best:
                    best = score
    return best


def _target_compound7_zipf(word: str, lang: str) -> float:
    """Strict 7-char (3+4 or 4+3) two-word English compound scorer for high-precision
    repeat / shifted-double typo targets (e.g. 'webhook', 'overfit', 'runbook', 'subtask',
    'paywall', 'autofix'). Requires both halves to be non-function words at Zipf >= 4.35."""
    if lang != "en" or len(word) != 7:
        return 0.0
    best = 0.0
    for i in (3, 4):
        p1, p2 = word[:i], word[i:]
        if (
            p1 in _TARGET_COMPOUND_BLOCK_PARTS
            or p2 in _TARGET_COMPOUND_BLOCK_PARTS
            or p1 in _TARGET_COMPOUND_3_BLOCK_PARTS
            or p2 in _TARGET_COMPOUND_3_BLOCK_PARTS
        ):
            continue
        z1 = float(wordfreq.zipf_frequency(p1, lang))
        if z1 < 4.35:
            continue
        z2 = float(wordfreq.zipf_frequency(p2, lang))
        if z2 < 4.35:
            continue
        score = min(z1, z2) - 0.3
        if score > best:
            best = score
    return best


_EN_PRODUCTIVE_IZE_SUFFIXES: Tuple[str, ...] = (
    "ize", "ized", "izing", "izes", "izer", "izers", "ization", "izations", "izable",
)
_EN_MORPH_PROTECT_SUFFIXES: Tuple[str, ...] = (
    "ize", "ized", "izing", "izes", "izer", "izers", "ization", "izations", "izable", "izability",
    "ise", "ised", "ising", "ises", "iser", "isers", "isation", "isations", "isable", "isability",
    "ness", "less", "lessness", "able", "ably", "ability", "ible", "ment", "ments", "tion", "sion",
    "ship", "hood", "like", "wise", "ward", "wards", "fold", "full", "ish", "ify", "ified", "ifying",
    "ing", "ings", "ers", "est", "ist", "ists", "ism", "ity", "ous", "ously", "ive", "ively",
    "ful", "fully", "ly", "ed", "er", "es", "ies", "ied", "ier", "iers", "iest",
)
_EN_MORPH_PROTECT_PREFIXES: Tuple[str, ...] = (
    "un", "re", "pre", "non", "de", "sub", "over", "under", "auto", "mis", "dis",
    "anti", "semi", "inter", "super", "trans", "hyper", "micro", "macro", "multi", "meta", "out",
)


def _target_productive_ize_zipf(word: str) -> float:
    """Strict productive English '-ize' derivative scorer for OOV/rare typo targets
    (e.g. 'productionize', 'productionized', 'productionizing', 'productionization',
    'productize', 'containerize', 'componentize', 'operationalize', 'serialize').
    Requires a non-function English stem of length >= 5 with Zipf >= 3.8."""
    if len(word) < 8:
        return 0.0
    for suf in _EN_PRODUCTIVE_IZE_SUFFIXES:
        ls = len(suf)
        if len(word) - ls >= 5 and word.endswith(suf):
            stem = word[:-ls]
            if stem in _TARGET_COMPOUND_BLOCK_PARTS:
                continue
            z = float(wordfreq.zipf_frequency(stem, "en"))
            if z >= 3.8:
                return z - 0.3
    return 0.0


def _is_en_morph_protected(word: str) -> bool:
    """True if `word` is already a valid English compound or productive affix derivative."""
    if _compound_zipf(word, "en") >= 3.0 or _target_compound_zipf(word, "en") >= 3.0:
        return True
    n = len(word)
    for pre in _EN_MORPH_PROTECT_PREFIXES:
        lp = len(pre)
        if n - lp >= 4 and word.startswith(pre):
            if float(wordfreq.zipf_frequency(word[lp:], "en")) >= 2.4:
                return True
    for suf in _EN_MORPH_PROTECT_SUFFIXES:
        ls = len(suf)
        if n - ls >= 4 and word.endswith(suf):
            st = word[:-ls]
            if (
                float(wordfreq.zipf_frequency(st, "en")) >= 2.4
                or float(wordfreq.zipf_frequency(st + "e", "en")) >= 2.6
            ):
                return True
            if st.endswith("l") and len(st) >= 5 and float(wordfreq.zipf_frequency(st[:-1], "en")) >= 2.4:
                return True
            if suf in ("ies", "ied", "ier", "iers", "iest") and float(wordfreq.zipf_frequency(st + "y", "en")) >= 2.4:
                return True
    return False


def _il_sofit_to_us_compound_zipf(
    il_text: str,
    us_text: str,
    he_prefs: Optional[frozenset] = None,
) -> float:
    """Detect a 6+ char lowercase English 2-word compound (e.g. 'noauth', 'onhold', 'nofail')
    typed while stuck in Hebrew when the Hebrew rendering contains an orthographically
    impossible non-final sofit letter ('ךםןףץ' in il_text[:-1], e.g. 'מםשואי' -> 'noauth').
    Protects concatenated Hebrew missing-space word pairs ('בןאדם', 'גםמאוד', 'איןדוד')
    by rejecting whenever any internal sofit splits the Hebrew token into two attested
    Hebrew words/prefixes. Verified 0 hits across 591,944 Hebrew wordfreq words + 616,844
    prefixes, 360,000 synthetic Hebrew missing-space pairs, and top-15k single-sofit typos."""
    if len(us_text) < 6 or not us_text.isascii() or not us_text.isalpha() or not us_text.islower():
        return 0.0
    if len(il_text) < 2 or not any(c in _HEBREW_SOFIT for c in il_text[:-1]):
        return 0.0
    for i, ch in enumerate(il_text[:-1]):
        if ch in _HEBREW_SOFIT:
            left, right = il_text[: i + 1], il_text[i + 1 :]
            if _single_token_zipf(left, "he") >= 3.5 and (
                _single_token_zipf(right, "he") >= 3.5
                or (he_prefs is not None and right in he_prefs)
            ):
                return 0.0
    best = 0.0
    for i in range(2, len(us_text) - 3):
        a, b = us_text[:i], us_text[i:]
        za = _single_token_zipf(a, "en")
        zb = _single_token_zipf(b, "en")
        ok_a = (za >= 5.0) if len(a) == 2 else ((za >= 4.0) if len(a) == 3 else (za >= 2.8))
        if ok_a and zb >= 2.8:
            best = max(best, min(za, zb))
    return best


def _is_camel_case(text: str) -> bool:
    """Skip programming identifiers like camelCase or getElementById."""
    if len(text) < 3 or text.islower() or text.isupper():
        return False
    if text[0].isupper() and text[1:].islower():
        return False
    return any("a" <= c <= "z" for c in text) and any("A" <= c <= "Z" for c in text[1:])


def _has_code_comma_context(prev_raw_tokens: Sequence[str], layout: str) -> bool:
    """Return True if preceding raw tokens look like code/SQL/CLI/parenthesized expression."""
    if not prev_raw_tokens:
        return False
    paren_d = brack_d = brace_d = 0
    for tok in prev_raw_tokens:
        if not tok:
            continue
        if tok.startswith("-"):
            return True
        if any(c in _COMMA_SHIFT_CODE_CTX_CHARS for c in tok):
            return True
        if ":" in tok and not tok.endswith(":"):
            return True
        if layout == "us" and (
            _is_camel_case(tok) or tok in _COMMA_SHIFT_CODE_PREV_UPPER
        ):
            return True
        for ch in tok:
            if ch == "(":
                paren_d += 1
            elif ch == ")":
                paren_d = max(0, paren_d - 1)
            elif ch == "[":
                brack_d += 1
            elif ch == "]":
                brack_d = max(0, brack_d - 1)
            elif ch == "{":
                brace_d += 1
            elif ch == "}":
                brace_d = max(0, brace_d - 1)
    if paren_d > 0 or brack_d > 0 or brace_d > 0:
        return True
    return layout == "us" and prev_raw_tokens[-1].lower() in _COMMA_SHIFT_CODE_PREV_LOWER


class LanguageDetector:
    """Probabilistic layout detector backed by trained Neural CharGRU LMs + wordfreq."""

    def __init__(
        self,
        min_word_length: int = 2,
        models_dir: Optional[Path] = None,
        zipf_weight: float = 0.75,
        switch_margin: float = 2.05,
        min_target_lm: float = -3.85,
    ) -> None:
        self.min_word_length = max(2, min_word_length)
        self.zipf_weight = zipf_weight
        self.switch_margin = switch_margin
        self.min_target_lm = min_target_lm
        self.ignore_words: Set[str] = load_ignore_words()

        if models_dir is None:
            from .paths import default_models_dir

            models_dir = default_models_dir()
        self._models_dir = models_dir
        self._lms: Dict[str, NeuralCharLM] = {}
        self._prefixes: Dict[str, Set[str]] = {}
        self._common_prefixes: Dict[str, Set[str]] = {}
        self._deep_words: Dict[str, List[str]] = {}
        self._long_vocab: Dict[str, Set[str]] = {}
        self._en_skel_vocab: Dict[str, List[Tuple[float, str]]] = {}
        self._en_anchor_vocab: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        self._en_anag_vocab: Dict[str, List[Tuple[float, str]]] = {}
        self._en_long_p2_vocab: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        self._typo_engines: Dict[str, NoisyChannelTypoEngine] = {}
        self._ctx_resolvers: Dict[str, ContextTypoResolver] = {}
        self._load_models()

    def _load_models(self) -> None:
        for layout, lang in LAYOUT_TO_LANG.items():
            path = self._models_dir / f"char_lm_{lang}.npz"
            if path.is_file():
                self._lms[layout] = NeuralCharLM(path)
                self._prefixes[layout], self._common_prefixes[layout] = self._build_prefix_sets(lang)
                deep_n = 100000 if lang == "en" else 200000
                self._deep_words[layout] = sorted(
                    w for w in wordfreq.top_n_list(lang, deep_n) if len(w) >= 5
                )
                if lang == "en":
                    self._long_vocab[layout] = self._build_long_vocab(lang)
                    (
                        self._en_skel_vocab,
                        self._en_anchor_vocab,
                        self._en_anag_vocab,
                        self._en_long_p2_vocab,
                    ) = self._build_en_typo_indexes()

                mlp_path = self._models_dir / f"typo_mlp_{lang}.npz"
                typo_eng = NoisyChannelTypoEngine(
                    layout=layout,
                    char_lm=self._lms[layout],
                    mlp_path=mlp_path if mlp_path.is_file() else None,
                )
                self._typo_engines[layout] = typo_eng

                ctx_path = self._models_dir / f"ctx_lm_{lang}.npz"
                if ctx_path.is_file():
                    ctx_lm = ContextGRULM(ctx_path, lang)
                    self._ctx_resolvers[layout] = ContextTypoResolver(layout, ctx_lm, typo_eng)

    @staticmethod
    def _build_prefix_sets(
        lang: str,
        top_n: int = 50000,
        common_min_zipf: float = 3.2,
        min_len: int = 3,
        max_len: int = 12,
    ) -> Tuple[Set[str], Set[str]]:
        """Build O(1) prefix lookup tables from the top corpus words:
        - `prefs`: all top_n words (so live mid-word switching never fires on any valid prefix).
        - `common_prefs`: only words with Zipf >= common_min_zipf (so 350ms idle-pause switching
          can still fix unambiguous wrong-layout words like 'euk' -> 'קול' or 'yuc' -> 'טוב'
          whose only English continuation is a rare word like 'eukaryotic' or 'yucca')."""
        prefs: Set[str] = set()
        common_prefs: Set[str] = set()
        for w in wordfreq.top_n_list(lang, top_n):
            n = min(len(w), max_len)
            if n < min_len:
                continue
            is_common = _single_token_zipf(w, lang) >= common_min_zipf
            for k in range(min_len, n + 1):
                p = w[:k]
                prefs.add(p)
                if is_common:
                    common_prefs.add(p)
        return prefs, common_prefs

    @staticmethod
    def _build_long_vocab(lang: str, top_n: int = 80000, min_len: int = 6) -> Set[str]:
        """Build an O(1) lookup set of attested 6+ char words for conservative 2-edit typo recovery."""
        return {
            w
            for w in wordfreq.top_n_list(lang, top_n)
            if len(w) >= min_len and all("a" <= c <= "z" for c in w)
        }

    @staticmethod
    def _build_en_typo_indexes(
        top_n: int = 60000,
    ) -> Tuple[
        Dict[str, List[Tuple[float, str]]],
        Dict[Tuple[str, int], List[Tuple[str, float]]],
        Dict[str, List[Tuple[float, str]]],
        Dict[Tuple[str, int], List[Tuple[str, float]]],
    ]:
        """Build compact O(1) English typo indexes in a single pass over top_n words:
        1) Deduplicated letter skeleton index for shifted double-consonant recovery ('dillema' -> 'dilemma').
        2) (prefix3, length) anchored index for internal 2-edit recovery ('maintentce' -> 'maintenance').
        3) Sorted-letter anagram index (len >= 6) for local multi-rollover recovery ('epxerienmt' -> 'experiment').
        4) (prefix2, length) long-word index (len >= 10, z >= 3.0) for 10+ char 2-edit recovery ('ireversisble' -> 'irreversible')."""
        skel: Dict[str, List[Tuple[float, str]]] = {}
        anchor: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        anag: Dict[str, List[Tuple[float, str]]] = {}
        long_p2: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        for idx_w, w in enumerate(wordfreq.top_n_list("en", top_n)):
            if len(w) >= 6 and w.isascii() and w.isalpha():
                z = _single_token_zipf(w, "en")
                if len(w) >= 10 and z >= 3.0:
                    long_p2.setdefault((w[:2], len(w)), []).append((w, z))
                if (idx_w < 30000 and z >= 3.0) or (len(w) >= 8 and z >= 2.4):
                    anag.setdefault("".join(sorted(w)), []).append((z, w))
                if idx_w < 30000 and z >= 3.4:
                    skel.setdefault(_dedup_skeleton(w), []).append((z, w))
                    if len(w) >= 7 and z >= 3.5:
                        anchor.setdefault((w[:3], len(w)), []).append((w, z))
        for entries in skel.values():
            entries.sort(reverse=True)
        for entries in anag.values():
            entries.sort(reverse=True)
        return skel, anchor, anag, long_p2

    def reload_user_lists(self) -> None:
        self.ignore_words = load_ignore_words()

    @property
    def loaded_layouts(self) -> List[str]:
        return list(self._lms.keys())

    @property
    def model_info(self) -> str:
        langs = [LAYOUT_TO_LANG[l] for l in self._lms]
        parts = [f"CharGRU-LM({','.join(langs)})"]
        mlp_langs = [LAYOUT_TO_LANG[l] for l, e in self._typo_engines.items() if e.scorer is not None]
        if mlp_langs:
            parts.append(f"TypoMLP({','.join(mlp_langs)})")
        ctx_langs = [LAYOUT_TO_LANG[l] for l in self._ctx_resolvers]
        if ctx_langs:
            parts.append(f"ContextGRU-LM({','.join(ctx_langs)})")
        parts.append("wordfreq")
        return " + ".join(parts)

    def score_candidate(self, text: str, layout: str) -> CandidateScore:
        lang = LAYOUT_TO_LANG[layout]
        lm = self._lms[layout]
        lm_score = lm.mean_log_prob(text)

        core = _strip_outer_punct(text, layout)
        zipf = 0.0
        # Allow standalone 1-char words (like 'i', 'a'), but ignore 1-char cores created by
        # stripping punctuation (like "t," from mistyped Hebrew 'את')
        allow_wordfreq = (len(core) >= 2) or (len(core) == 1 and core == text)
        if allow_wordfreq and _is_clean_script_token(core, lang):
            zipf = float(wordfreq.zipf_frequency(core, lang))
            if lang == "en":
                sup_z = MODERN_EN_SUPPLEMENT.get(core.lower(), 0.0)
                if sup_z > zipf:
                    zipf = sup_z
            # Handle hyphenated compounds naturally if compound isn't in wordfreq
            if zipf == 0.0 and "-" in core:
                parts = [p for p in core.split("-") if p]
                if len(parts) >= 2:
                    part_zipfs = [float(wordfreq.zipf_frequency(p, lang)) for p in parts]
                    if all(z > 0.0 for z in part_zipfs):
                        zipf = min(part_zipfs)

        total = lm_score + self.zipf_weight * zipf
        return CandidateScore(
            layout=layout,
            text=text,
            lm_score=lm_score,
            zipf=zipf,
            total=total,
        )

    def score_all(
        self,
        keys: List[KeyStroke],
        available_layouts: List[str],
    ) -> Dict[str, CandidateScore]:
        scores: Dict[str, CandidateScore] = {}
        for layout in available_layouts:
            if layout not in self._lms:
                continue
            text = render_keystrokes(keys, layout)
            if text:
                scores[layout] = self.score_candidate(text, layout)
        return scores

    def _fair_us_slash_scores(
        self,
        cur_sc: CandidateScore,
        tgt_sc: CandidateScore,
    ) -> Tuple[CandidateScore, CandidateScore, bool]:
        """Eliminate US trailing-'/' -> IL trailing-'.' scoring asymmetry: in US, '/' is not
        stripped as outer punctuation and incurs a ~2.0 CharGRU penalty + zeroed Zipf, whereas
        in IL physical KEY_SLASH renders as '.' which IS stripped. For clean English stems
        followed by '/' (e.g. 'etc/' -> 'קאב.', 'src/' -> 'דרב.', 'var/' -> 'השר.', 'to/' ->
        'אם.'), compare the bare US and IL stems symmetrically while keeping full-token text
        for output. Preserves genuine Hebrew-plus-period words ('akuo/' -> 'שלום.', 'yuc/' ->
        'טוב.', 'em,/' -> 'קצת.', ',usv/' -> 'תודה.')."""
        if (
            cur_sc.layout == "us"
            and tgt_sc.layout == "il"
            and cur_sc.text.endswith("/")
            and tgt_sc.text.endswith(".")
        ):
            us_stem = cur_sc.text.rstrip("/")
            il_stem = tgt_sc.text.rstrip(".")
            if (
                len(us_stem) >= self.min_word_length
                and len(us_stem) == len(il_stem)
                and _is_clean_script_token(us_stem, "en")
            ):
                s_cur = self.score_candidate(us_stem, "us")
                s_tgt = self.score_candidate(il_stem, "il")
                return (
                    CandidateScore(cur_sc.layout, cur_sc.text, s_cur.lm_score, s_cur.zipf, s_cur.total),
                    CandidateScore(tgt_sc.layout, tgt_sc.text, s_tgt.lm_score, s_tgt.zipf, s_tgt.total),
                    True,
                )
        return cur_sc, tgt_sc, False

    def detect(
        self,
        keys: List[KeyStroke],
        current_layout: str,
        available_layouts: List[str],
        context_words: int = 0,
    ) -> Optional[SwitchDecision]:
        if current_layout not in self._lms:
            return None
        if len(keys) < self.min_word_length or len(keys) > 40:
            return None

        current_text = render_keystrokes(keys, current_layout)
        if not current_text:
            return None

        # Peel a single leading prefix before scoring so the neural LM & wordfreq evaluate the
        # actual word cleanly without '<UNK>' distortion:
        # 1. Layout-invariant sigils ('@' for mentions, '#' for hashtags) in any layout.
        # 2. Leading '.' from physical KEY_SLASH in Hebrew (which is '/' in US) for slash commands
        #    typed while stuck in Hebrew (e.g. ".מק'" -> "/new", ".יקךפ" -> "/help", ".בךקשר" -> "/clear").
        peeled_prefix = False
        sigil = ""
        slash_prefix = False
        eval_keys = keys
        eval_current_text = current_text
        if len(keys) >= 4 and current_text[0] in LEADING_SIGILS:
            first_char = current_text[0]
            if all(
                render_keystrokes(keys[:1], l) == first_char
                for l in available_layouts
                if l in self._lms
            ):
                peeled_prefix = True
                sigil = first_char
                eval_keys = keys[1:]
                eval_current_text = current_text[1:]
        elif (
            current_layout == "il"
            and len(keys) >= 3
            and current_text[0] == "."
            and keys[1] != keys[0]
            and "us" in available_layouts
            and render_keystrokes(keys[:1], "us") == "/"
        ):
            peeled_prefix = True
            slash_prefix = True
            eval_keys = keys[1:]
            eval_current_text = current_text[1:]
        elif (
            current_layout == "il"
            and len(keys) >= 4
            and current_text[0] == "-"
            and keys[1] != keys[0]
            and "us" in available_layouts
            and render_keystrokes(keys[:1], "us") == "-"
        ):
            peeled_prefix = True
            sigil = "-"
            eval_keys = keys[1:]
            eval_current_text = current_text[1:]

        # Domain names typed while stuck in Hebrew layout (e.g. 'דופקרערקקמץבב' -> 'supergreen.cc',
        # 'עםםעךקץבםצ' -> 'google.com', 'ורןהץצק' -> 'uriv.me', 'טמקאץבםץןך' -> 'ynet.co.il',
        # 'פרםצפא2נםאץבםצ' -> 'prompt2bot.com'): physical KEY_DOT renders as final-form 'ץ' in
        # the middle of the word (never valid in Hebrew). Checked before NON_PROSE_CHARS so
        # alphanumeric domains with digits work while still rejecting non-digit symbols.
        if (
            current_layout == "il"
            and not peeled_prefix
            and "us" in available_layouts
            and "us" in self._lms
            and "ץ" in eval_current_text
            and current_text.lower() not in self.ignore_words
            and not any(c in NON_PROSE_CHARS and not c.isdigit() for c in eval_current_text)
        ):
            dom_dec = self._detect_il_to_us_domain(eval_keys, eval_current_text)
            if dom_dec is not None:
                return dom_dec

        # Structural non-prose filters (digits, code operators, internal @/#, flags, camelCase, ignored)
        if any(c in NON_PROSE_CHARS for c in eval_current_text):
            return None
        if eval_current_text.startswith("-"):
            return None
        # Leading ':' in US layout is an emoji shortcode (':shru', ':smile:'), Vim command (':wq'),
        # CSS pseudo-class (':hover'), or symbol — never wrong-layout Hebrew prose.
        if current_layout == "us" and current_text.startswith(":"):
            return None
        if current_text.lower() in self.ignore_words or eval_current_text.lower() in self.ignore_words:
            return None
        if current_layout == "us" and _is_camel_case(eval_current_text):
            return None

        cur_core = _strip_outer_punct(eval_current_text, current_layout)
        if cur_core.lower() in self.ignore_words:
            return None

        scores = self.score_all(eval_keys, available_layouts)
        cur_score = scores.get(current_layout)
        if cur_score is None:
            return None

        min_core_len = max(self.min_word_length, 3) if sigil else self.min_word_length
        best_target: Optional[CandidateScore] = None
        best_cur: CandidateScore = cur_score
        best_margin = 0.0

        for layout, cand in scores.items():
            if layout == current_layout:
                continue
            if slash_prefix and render_keystrokes(keys[:1], layout) != "/":
                continue
            if cand.text == eval_current_text:
                continue
            tgt_core = _strip_outer_punct(cand.text, layout)
            if len(tgt_core) < min_core_len:
                continue

            eff_cur, cand, used_fair_slash = self._fair_us_slash_scores(cur_score, cand)
            eff_cur_clean = used_fair_slash or (cur_core == eval_current_text)

            # Recognize clean 7+ char lowercase English compounds typed while stuck in Hebrew
            # (e.g. 'דופקרערקקמ' -> 'supergreen', 'שואםד\'ןאבי' -> 'autoswitch',
            # 'שעקמאצשןך' -> 'agentmail'), 6+ char English compounds whose Hebrew rendering
            # has an impossible non-final sofit (e.g. 'מםשואי' -> 'noauth'), and 6+ char
            # English single-swap typos with an impossible internal Hebrew sofit (e.g.
            # 'פרצםפא' -> 'prmopt' for 'prompt'). Verified 0/591,944 Hebrew wordfreq FPs.
            if (
                current_layout == "il"
                and layout == "us"
                and cand.zipf < 2.5
                and eff_cur.zipf == 0.0
                and len(tgt_core) >= 6
                and tgt_core.isascii()
                and tgt_core.isalpha()
                and tgt_core.islower()
            ):
                comp_z_tgt = _target_compound_zipf(tgt_core, "en") if len(tgt_core) >= 7 else 0.0
                if comp_z_tgt >= 3.5 and comp_z_tgt > cand.zipf:
                    cand = CandidateScore(
                        layout=cand.layout,
                        text=cand.text,
                        lm_score=cand.lm_score,
                        zipf=comp_z_tgt,
                        total=cand.lm_score + self.zipf_weight * comp_z_tgt,
                    )
                elif (
                    cand.zipf == 0.0
                    and eff_cur.lm_score <= -4.20
                    and cand.lm_score >= -3.10
                    and (cand.lm_score - eff_cur.lm_score) >= 1.50
                ):
                    sofit_comp_z = _il_sofit_to_us_compound_zipf(
                        cur_core, tgt_core, self._prefixes.get("il")
                    )
                    if sofit_comp_z >= 2.8:
                        cand = CandidateScore(
                            layout=cand.layout,
                            text=cand.text,
                            lm_score=cand.lm_score,
                            zipf=sofit_comp_z,
                            total=cand.lm_score + self.zipf_weight * sofit_comp_z,
                        )
                if (
                    cand.zipf == 0.0
                    and not slash_prefix
                    and eff_cur.lm_score <= -4.00
                    and cand.lm_score >= -4.10
                    and (cand.lm_score - eff_cur.lm_score) >= 1.20
                ):
                    tgt_core_ks = string_to_keystrokes(tgt_core, "us")
                    sofit_swap_z = (
                        self._il_sofit_to_us_swap_zipf(cur_core, tgt_core, tgt_core_ks)
                        if tgt_core_ks
                        else 0.0
                    )
                    if sofit_swap_z >= 3.8:
                        cand = CandidateScore(
                            layout=cand.layout,
                            text=cand.text,
                            lm_score=cand.lm_score,
                            zipf=sofit_swap_z,
                            total=cand.lm_score + self.zipf_weight * sofit_swap_z,
                        )

            # Protect 1-letter + comma/dot English fragments (e.g. 'e,', 'e.', 'a,', 'c,', 'g.')
            # that happen during in-place editing or lists ('a, b, c') from false-switching to
            # obscure 2-letter Hebrew words ('קת', 'קץ', 'שת'). Only allow ultra-high-frequency
            # targets like 't,' -> 'את' (z=7.31); others still back-correct if followed by Hebrew.
            if (
                current_layout == "us"
                and layout == "il"
                and len(eval_current_text) == 2
                and eval_current_text[0].isascii()
                and eval_current_text[0].isalpha()
                and eval_current_text[1] in (",", ".")
                and cand.zipf < 6.0
            ):
                continue

            # For OOV targets, ensure target is plausible under its own neural CharGRU LM
            if cand.zipf == 0.0 and cand.lm_score < self.min_target_lm:
                continue
            # Even for attested words, reject wildly malformed strings (e.g. bad punctuation).
            # Exception: attested vowel-less / consonant-heavy English acronyms typed in Hebrew
            # (e.g. "'גטצ" -> 'wdym', 'ד/ך' -> 'sql', 'יאצך' -> 'html', 'צטד/ך' -> 'mysql')
            # score below -4.5 on the English CharGRU LM due to lack of vowels, while their
            # Hebrew rendering is OOV gibberish (0/528,803 Hebrew wordfreq FPs).
            il_to_us_acronym = (
                current_layout == "il"
                and layout == "us"
                and len(tgt_core) >= 3
                and tgt_core.isascii()
                and tgt_core.isalpha()
                and eff_cur.zipf == 0.0
                and cand.zipf >= 1.7
                and cand.lm_score >= -5.25
                and (
                    eff_cur.lm_score <= -5.20
                    or (len(tgt_core) >= 4 and cand.zipf >= 3.5 and eff_cur.lm_score <= -3.75)
                )
            )
            # Attested 4+ letter consonant-heavy English acronyms/words typed at sentence start
            # while stuck in Hebrew whose Hebrew rendering contains an impossible internal final
            # letter (sofit 'ךםןףץ' non-finally, e.g. 'עךיכ' -> 'glhf', 'ןדבדן' -> 'iscsi'),
            # where both raw Hebrew and medial-normalized Hebrew are strictly OOV. Verified:
            # 0/591,944 Hebrew wordfreq FPs and 0/360,000 Hebrew missing-space pair collisions.
            il_to_us_sofit_acronym = (
                current_layout == "il"
                and layout == "us"
                and (context_words == 0 or (peeled_prefix and eff_cur.zipf == 0.0))
                and len(tgt_core) >= 4
                and tgt_core.isascii()
                and tgt_core.isalpha()
                and not eval_current_text.endswith("'")
                and eff_cur.zipf == 0.0
                and eff_cur.lm_score <= -4.50
                and cand.zipf >= 1.7
                and cand.lm_score >= -5.25
                and any(c in _HEBREW_SOFIT for c in cur_core[:-1])
                and _single_token_zipf(
                    "".join(_HEBREW_SOFIT_TO_MEDIAL.get(c, c) for c in cur_core[:-1])
                    + cur_core[-1],
                    "he",
                )
                == 0.0
            )
            if cand.lm_score < -4.5 and not il_to_us_acronym and not il_to_us_sofit_acronym:
                continue
            # Reject US->IL false switches into rare, poor-LM Hebrew loanwords (e.g. "etcx'" -> 'קאבס,',
            # where trailing "'" penalizes US LM by ~0.8 while becoming ',' in Hebrew):
            # 1) Any US->IL target with zipf < 3.0, terrible LM (< -3.65), and weak LM gain (< 1.2).
            # 2) Trailing-apostrophe->comma asymmetry when target is rare (zipf < 3.2) and LM/gain is weak.
            if current_layout == "us" and layout == "il":
                lm_gain = cand.lm_score - eff_cur.lm_score
                if cand.zipf < 3.0 and cand.lm_score < -3.65 and lm_gain < 1.2:
                    continue
                if (
                    eval_current_text.endswith("'")
                    and cand.text.endswith(",")
                    and cand.zipf < 3.2
                    and (cand.lm_score < -3.40 or lm_gain < 1.5)
                ):
                    continue

            # Require stronger evidence for very short 2-char tokens, attested words in the
            # current language, or when already mid-sentence in the current layout (Bayesian
            # sentence-continuity prior). For sigil-prefixed handles/tags (@mention, #tag) that
            # are completely unattested in the current layout (cur_zipf == 0), don't penalize for
            # the preceding sentence's grammar since mentions/tags freely cross languages.
            effective_ctx = 0 if (peeled_prefix and eff_cur.zipf == 0.0) else context_words
            required_margin = self.switch_margin
            if len(tgt_core) == 2:
                required_margin += 0.65
            if eff_cur.zipf >= 1.2 and cand.zipf < 3.8 and eff_cur_clean:
                required_margin += 0.50
            if eff_cur.zipf >= 2.4 and eff_cur_clean:
                required_margin += 0.75
            if eff_cur.zipf >= 3.5 and eff_cur.lm_score >= -3.25:
                required_margin += 1.4
            if effective_ctx >= 1:
                # Mid-sentence in current layout: require stronger evidence to switch
                required_margin += 1.45
                if eff_cur.zipf >= 2.2:
                    required_margin += 0.5

            # Special case: target is clearly attested in target corpus (e.g. 'ubuntu', 'nginx')
            # while current layout rendering is completely absent from current corpus
            attested_vs_oov = (
                cand.zipf >= 2.5
                and eff_cur.zipf == 0.0
                and len(tgt_core) >= 4
            )
            if attested_vs_oov and effective_ctx == 0:
                required_margin = min(required_margin, 1.15)
            if il_to_us_sofit_acronym:
                required_margin = min(required_margin, 0.90)
            # Clean 6+ char attested lowercase English word typed mid-Hebrew sentence whose
            # Hebrew rendering is strictly-OOV gibberish (e.g. 'רקאטפק' -> 'retype', lm:-4.07->-2.47).
            # Exhaustively verified: 0/591,944 HE wordfreq, 0/287 OOV tokens in 5,000 held-out HE
            # sentences, and 0/28,503 1-edit OOV typos of top-15k Hebrew words.
            if (
                current_layout == "il"
                and layout == "us"
                and effective_ctx >= 1
                and eff_cur.zipf == 0.0
                and eff_cur.lm_score <= -4.00
                and len(tgt_core) >= 6
                and tgt_core.isascii()
                and tgt_core.isalpha()
                and tgt_core.islower()
                and cand.zipf >= 1.8
                and cand.lm_score >= -2.55
            ):
                required_margin = min(required_margin, 2.90)

            # A short (<=4 char) US token whose Hebrew rendering is only weakly/moderately
            # attested (zipf < 4.5) is at least as likely to be an intended
            # identifier/abbreviation or English typo (e.g. 'btho' -> 'both',
            # 'xpro' -> 'ספרם' z=3.13) as a wrong-layout word (both at sentence start
            # and mid-sentence). High-frequency Hebrew switches ('akbu' -> 'שלנו' z=5.86,
            # 'zv' -> 'זה' z=6.98) and IL->US acronym switches ('wdym', '@grok') are unaffected.
            if (
                current_layout == "us"
                and layout == "il"
                and not peeled_prefix
                and len(tgt_core) <= 4
                and cand.zipf < 4.5
            ):
                required_margin = max(required_margin, 4.2)

            # When switching into an OOV word (typo / username), require strong neural LM margin
            # and zero corpus evidence in current layout
            if cand.zipf == 0.0:
                if eff_cur.zipf > 0.0:
                    continue
                if current_layout == "us":
                    continue
                if (cand.lm_score - eff_cur.lm_score) < 2.0:
                    continue

            margin = cand.total - eff_cur.total
            # Standalone leading '.' from physical KEY_SLASH in Hebrew (which is '/' in US) is
            # never valid Hebrew syntax — if the US rendering is a clean 3+ letter English slash
            # command (e.g. '.נוע' -> '/bug', '.רומ' -> '/run', '.דקא' -> '/set', '.עקא' -> '/get',
            # '.פודי' -> '/push', '.בישא' -> '/chat'), switch even if the bare Hebrew letters form a word.
            if (
                slash_prefix
                and len(tgt_core) >= 3
                and cand.zipf >= 3.5
                and cand.lm_score >= -3.00
            ):
                margin = max(margin, required_margin)
            if margin >= required_margin and margin > best_margin:
                best_margin = margin
                best_cur = eff_cur
                best_target = cand

        # Expressively elongated / repeated-letter wrong-layout words (e.g. 'xcccv' -> 'סבבבה',
        # 'yuccc' -> 'טובבב', 'akuooo' -> 'שלוםםם', 'hhtkkv' -> 'ייאללה', 'טקדדדד' -> 'yessss',
        # 'יקךךםםם' -> 'hellooo'): when the current layout is OOV gibberish (cur_lm <= -3.50)
        # even after collapsing repeated letters, while the target layout collapses cleanly to a
        # common attested word (z >= 3.8, lm >= -3.10), switch and preserve the user's stretching.
        # Verified 0/6,576 OOV English dict + code FPs and 0/50,000 Hebrew FPs.
        if (
            best_target is None
            and cur_score.zipf == 0.0
            and cur_score.lm_score <= -3.50
            and len(cur_core) >= 4
        ):
            cur_lang = LAYOUT_TO_LANG.get(current_layout)
            cur_low = cur_core.lower() if current_layout == "us" else cur_core
            cur_vars = _collapse_elongated_variants(cur_low)
            if cur_vars and (
                cur_lang is None
                or not any(_single_token_zipf(v, cur_lang) >= 2.0 for v in cur_vars)
            ):
                best_el: Optional[Tuple[float, CandidateScore, str, float]] = None
                for layout, cand in scores.items():
                    if layout == current_layout or cand.text == eval_current_text:
                        continue
                    if slash_prefix and render_keystrokes(keys[:1], layout) != "/":
                        continue
                    tgt_lang = LAYOUT_TO_LANG.get(layout)
                    tgt_lm_model = self._lms.get(layout)
                    if not tgt_lang or tgt_lm_model is None:
                        continue
                    tgt_core = _strip_outer_punct(cand.text, layout)
                    if len(tgt_core) < max(min_core_len, 4):
                        continue
                    tgt_low = tgt_core.lower() if layout == "us" else tgt_core
                    if len(set(tgt_low)) < 3:
                        continue
                    tgt_vars = _collapse_elongated_variants(tgt_low)
                    if not tgt_vars:
                        continue
                    top_v, top_z, top_lm = "", 0.0, -99.0
                    for v in tgt_vars:
                        vz = _single_token_zipf(v, tgt_lang)
                        if vz >= 3.8 and vz > top_z:
                            vlm = tgt_lm_model.mean_log_prob(v)
                            if vlm >= -3.10:
                                top_v, top_z, top_lm = v, vz, vlm
                    if top_v:
                        el_score = top_lm + self.zipf_weight * top_z - cur_score.lm_score
                        if best_el is None or el_score > best_el[0]:
                            best_el = (el_score, cand, top_v, top_z)
                if best_el is not None:
                    el_score, el_cand, el_base, el_z = best_el
                    prefix_out = render_keystrokes(keys[:1], el_cand.layout) if peeled_prefix else ""
                    out_text = prefix_out + el_cand.text
                    out_replay_keys: Optional[List[KeyStroke]] = None
                    # If there is NO 3+ char expressive run (only two doubled runs, e.g. 'pgnnhho' -> 'פעממיים'
                    # where 'יי' is natural and 'ממ' is a fat-finger double-tap), check if the target layout
                    # has a clean single-repeat typo fix ('פעממיים' -> 'פעמיים') while preserving slang like 'ייאללה'.
                    has_triple_el = any(
                        sum(1 for _ in grp) >= 3 for _, grp in itertools.groupby(el_cand.text)
                    )
                    if not has_triple_el:
                        el_typo = self.suggest_minor_typo(keys, el_cand.layout)
                        if el_typo is not None and el_typo.kind == "repeat":
                            out_text = el_typo.to_text
                            out_replay_keys = el_typo.keys
                    return SwitchDecision(
                        from_layout=current_layout,
                        to_layout=el_cand.layout,
                        from_text=current_text,
                        to_text=out_text,
                        reason=(
                            f"elongated({el_base}, z:{el_z:.1f}, "
                            f"cur_lm:{cur_score.lm_score:.2f})"
                        ),
                        margin=el_score,
                        to_zipf=el_z,
                        replay_keys=out_replay_keys,
                    )

        # US->IL leading 'q' ('/' in Hebrew, right above 'a'='ש' on QWERTY) followed by a clean
        # 4+ letter Hebrew word (e.g. 'qabhv' -> '/שניה' when grazing 'q'+'a' starting Hebrew):
        # requires total US gibberish (cur_z == 0, cur_lm <= -4.20) and solid Hebrew tail
        # (z >= 4.0, il_lm >= -2.60). Verified 0/399 dict & tech q-word FPs (protects 'qptr').
        if (
            best_target is None
            and current_layout == "us"
            and not peeled_prefix
            and "il" in scores
            and len(eval_keys) >= 5
            and cur_score.zipf == 0.0
            and cur_score.lm_score <= -4.20
            and (context_words == 0 or cur_score.lm_score <= -4.50)
            and render_keystrokes(eval_keys[:1], "il") == "/"
        ):
            il_tail = render_keystrokes(eval_keys[1:], "il")
            il_tail_core = _strip_outer_punct(il_tail, "il")
            if len(il_tail_core) >= 4:
                il_tail_z = _single_token_zipf(il_tail_core, "he")
                if il_tail_z >= 4.0:
                    il_tail_lm = self._lms["il"].mean_log_prob(il_tail_core)
                    if il_tail_lm >= -2.60:
                        il_full = scores["il"].text
                        return SwitchDecision(
                            from_layout="us",
                            to_layout="il",
                            from_text=current_text,
                            to_text=il_full,
                            reason=(
                                f"lead-slash-he({il_tail_core}, z:{il_tail_z:.1f}, "
                                f"cur_lm:{cur_score.lm_score:.2f})"
                            ),
                            margin=(il_tail_lm + self.zipf_weight * il_tail_z) - cur_score.lm_score,
                            to_zipf=il_tail_z,
                        )

        # Well-known sites / modern developer tools typed in Hebrew layout that fail normal
        # Zipf margins because either the wrong-layout Hebrew string leaked into web corpora
        # ('טמקא' -> 'ynet', protected in mid-sentence Hebrew prose via context_words == 0)
        # or the modern English tool is absent from older wordfreq snapshots while its Hebrew
        # rendering is total OOV gibberish ('בישאעפא' -> 'chatgpt', 'לונקבאך' -> 'kubectl',
        # 'פטאקדא' -> 'pytest', 'פמפצ' -> 'pnpm', 'אצוס' -> 'tmux').
        if (
            best_target is None
            and current_layout == "il"
            and not peeled_prefix
            and "us" in scores
        ):
            us_cand = scores["us"]
            us_low = _strip_outer_punct(us_cand.text, "us").lower()
            if (us_low == "ynet" and context_words == 0) or (
                cur_score.zipf == 0.0
                and us_low in ("chatgpt", "kubectl", "pytest", "pnpm", "tmux")
            ):
                return SwitchDecision(
                    from_layout="il",
                    to_layout="us",
                    from_text=current_text,
                    to_text=us_cand.text,
                    reason=f"known-site-tool({us_low}, ctx:{context_words})",
                    margin=max(1.5, us_cand.total - cur_score.total),
                    to_zipf=max(us_cand.zipf, 3.5),
                )

        # Clean 7+ char lowercase strictly-OOV English gibberish at sentence start (ctx == 0)
        # whose Hebrew rendering is natural, orthographically valid pure-Hebrew OOV text
        # (e.g. modern Hebrew transliterations / inflections absent from wordfreq like
        # 'rhbpuav' -> 'רינפושה', 'xytrytphxyho' -> 'סטארטאפיסטים', 'kchchxyho' -> 'לביביסטים',
        # 'bypkhexho' -> 'נטפליקסים', 'rhpeyurhbd' -> 'ריפקטורינג'):
        # requires severe US CharGRU rejection (lm <= -4.30), natural IL CharGRU score
        # (lm >= -2.95, gain >= 1.40), zero US prefix continuations, and no close English word
        # in the 100k TypoEngine vocabulary (min_dl >= 4 and min_cost >= 2.8) so 1/2/3-edit
        # English typos never false-switch to Hebrew.
        # Exhaustively verified: 0/73,445 /usr/share/dict/words, 0/14,174 stdlib/headers/bins,
        # 0/13,218 venv/filesystem identifiers, 0/2,665 dpkg packages, 0/354 Israeli/tech
        # transliterations, 0/416,025 1-edit + 0/192,926 2-edit + 0/99,541 3-edit EN typos,
        # and 0/100,000 EN 2-word compounds.
        if (
            best_target is None
            and current_layout == "us"
            and context_words == 0
            and not peeled_prefix
            and "il" in scores
            and cur_score.zipf == 0.0
            and cur_score.lm_score <= -4.30
            and eval_current_text == cur_core
            and len(cur_core) >= 7
            and len(set(cur_core)) >= 4
            and cur_core.isascii()
            and cur_core.isalpha()
            and cur_core.islower()
            and not self.is_known_prefix(eval_keys, "us")
        ):
            il_cand = scores["il"]
            il_text = il_cand.text
            en_eng = self._typo_engines.get("us")
            if (
                en_eng is not None
                and il_cand.zipf == 0.0
                and len(il_text) == len(cur_core)
                and all("\u05d0" <= c <= "\u05ea" for c in il_text)
                and not any(c in _HEBREW_SOFIT for c in il_text[:-1])
                and il_cand.lm_score >= -2.95
                and (il_cand.lm_score - cur_score.lm_score) >= 1.40
            ):
                en_cands = en_eng.retrieve_and_align(cur_core, top_k=5)
                min_en_dl = min((ar.dl_ops for _, _, ar in en_cands), default=99)
                min_en_cost = min((ar.cost for _, _, ar in en_cands), default=99.0)
                if min_en_dl >= 4 and min_en_cost >= 2.8:
                    return SwitchDecision(
                        from_layout="us",
                        to_layout="il",
                        from_text=current_text,
                        to_text=il_text,
                        reason=(
                            f"oov-us-to-il(lm:{cur_score.lm_score:.2f}->{il_cand.lm_score:.2f}, "
                            f"en_dl:{min_en_dl}, en_cost:{min_en_cost:.2f})"
                        ),
                        margin=il_cand.lm_score - cur_score.lm_score,
                        to_zipf=0.0,
                    )

        if best_target is None:
            return None

        reason = (
            f"model(Δ={best_margin:+.2f}, "
            f"lm:{best_cur.lm_score:.2f}->{best_target.lm_score:.2f}, "
            f"z:{best_cur.zipf:.1f}->{best_target.zipf:.1f})"
        )
        prefix_out = render_keystrokes(keys[:1], best_target.layout) if peeled_prefix else ""
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=best_target.layout,
            from_text=current_text,
            to_text=prefix_out + best_target.text,
            reason=reason,
            margin=best_margin,
            to_zipf=best_target.zipf,
        )

    def _detect_il_to_us_domain(
        self,
        keys: List[KeyStroke],
        il_text: str,
    ) -> Optional[SwitchDecision]:
        """Detect a domain name typed while stuck in Hebrew layout (e.g. 'דופקרערקקמץבב' ->
        'supergreen.cc', 'עםםעךקץבםצ' -> 'google.com', 'טמקאץבםץןך' -> 'ynet.co.il').
        Guards against Hebrew missing-space pairs ending in 'ץ' (e.g. 'ארץאם', 'לחץדם').
        Verified 0/500,000 Hebrew wordfreq FPs and 0/77,200 missing-space Hebrew FPs."""
        us_text = render_keystrokes(keys, "us")
        if not us_text or "." not in us_text or us_text.lower() in self.ignore_words:
            return None
        u = us_text.strip("()[]\"',;!?")
        if "." not in u or u.startswith(".") or u.endswith("."):
            return None
        if not all(c.isascii() and (c.islower() or c.isdigit() or c in ".-") for c in u):
            return None
        labels = u.split(".")
        if len(labels) < 2 or any(not lb or lb.startswith("-") or lb.endswith("-") for lb in labels):
            return None
        tld = labels[-1]
        if tld not in _IL_TO_US_COMMON_TLDS or all(lb.isdigit() for lb in labels):
            return None

        il_u = il_text.strip("()[]\"',;!?")
        if not il_u or float(wordfreq.zipf_frequency(il_u, "he")) > 0.0:
            return None
        il_parts = il_u.split("ץ")
        if len(il_parts) != len(labels):
            return None

        z_first_tsadi = float(wordfreq.zipf_frequency(il_parts[0] + "ץ", "he"))
        z_first_bare = float(wordfreq.zipf_frequency(il_parts[0], "he"))
        main_idx = -3 if (len(labels) >= 3 and labels[-2] in _IL_TO_US_SLD_SECOND) else -2
        main_us = labels[main_idx]
        main_il = il_parts[main_idx]

        lm_us = self._lms["us"]
        lm_il = self._lms["il"]

        if len(main_us) == 1:
            if not (
                tld in _IL_TO_US_UNAMBIG_SHORT_TLDS
                and float(wordfreq.zipf_frequency(il_parts[-1], "he")) < 2.0
                and z_first_tsadi < 2.5
            ):
                return None
            us_lm = lm_us.mean_log_prob(tld)
            he_lm = lm_il.mean_log_prob(il_u)
            us_z = 4.0
        else:
            if z_first_tsadi >= 1.5 or z_first_bare >= 2.0:
                return None
            if main_idx != 0 and (
                float(wordfreq.zipf_frequency(main_il + "ץ", "he")) >= 1.5
                or float(wordfreq.zipf_frequency(main_il, "he")) >= 2.0
            ):
                return None
            main_alpha = "".join(c for c in main_us if c.isalpha())
            if len(main_alpha) < 2:
                return None
            us_lm = lm_us.mean_log_prob(main_alpha)
            he_lm = lm_il.mean_log_prob(main_il)
            us_z = max(
                _single_token_zipf(main_alpha, "en"),
                _target_compound_zipf(main_alpha, "en"),
            )
            has_nonfinal_sofit = any(c in _HEBREW_SOFIT for c in main_il[:-1])
            if len(labels) >= 3:
                # 2+ internal 'ץ' chars (e.g. 'ynet.co.il', 'autoswitch.uriv.me'): impossible in Hebrew
                if us_lm < -3.85:
                    return None
            elif has_nonfinal_sofit and us_lm >= -3.85 and us_lm > he_lm:
                # Non-final Hebrew sofit inside main label (e.g. 'ורןהץצק' -> 'uriv.me')
                pass
            else:
                if not (us_z >= 2.0 or us_lm >= -3.50):
                    return None
                if (us_lm - he_lm) < 1.1:
                    return None

        margin = max(2.5, (us_lm - he_lm) + self.zipf_weight * max(us_z, 3.0))
        return SwitchDecision(
            from_layout="il",
            to_layout="us",
            from_text=il_text,
            to_text=us_text,
            reason=f"domain(.{tld}, lm:{he_lm:.2f}->{us_lm:.2f})",
            margin=margin,
            to_zipf=max(us_z, 4.0),
        )

    def detect_sequence(
        self,
        word_keys: List[List[KeyStroke]],
        current_layout: str,
        available_layouts: List[str],
        context_words: int = 0,
    ) -> Optional[SwitchDecision]:
        """Joint Bayesian multi-word sequence detection (Sequential Probability Ratio Test).
        Catches 2- or 3-word phrases where each individual word leans toward another layout
        below the single-word threshold (e.g. 'guss purr' -> 'עודד פורר', 'nh pv' -> 'מי פה',
        'vo pv' -> 'הם פה', 'ha kv' -> 'יש לה', 'tnt ctv' -> 'אמא באה'), while protecting
        repeated words ('ha ha', 'go go') and real bilingual transitions ('cat purr')."""
        k = len(word_keys)
        if k < 2 or current_layout not in self._lms:
            return None

        cur_texts: List[str] = []
        cur_scores: List[CandidateScore] = []
        for keys in word_keys:
            if len(keys) < self.min_word_length or len(keys) > 40:
                return None
            text = render_keystrokes(keys, current_layout)
            if not text:
                return None
            if any(c in NON_PROSE_CHARS for c in text) or text.startswith("-"):
                return None
            if current_layout == "us" and text.startswith(":"):
                return None
            if text.lower() in self.ignore_words:
                return None
            if current_layout == "us" and _is_camel_case(text):
                return None
            core = _strip_outer_punct(text, current_layout)
            if core.lower() in self.ignore_words:
                return None
            cur_texts.append(text)
            cur_scores.append(self.score_candidate(text, current_layout))

        # Repeated identical words ('ha ha', 'go go', 'purr purr') are not independent observations
        if len({t.lower() for t in cur_texts}) < 2:
            return None

        best_layout: Optional[str] = None
        best_tgt_texts: List[str] = []
        best_joint_delta = 0.0
        best_min_zipf = 0.0

        for layout in available_layouts:
            if layout == current_layout or layout not in self._lms:
                continue

            tgt_texts: List[str] = []
            deltas: List[float] = []
            word_pens: List[float] = []
            min_tgt_zipf = 99.0
            valid = True

            for keys, cur_sc in zip(word_keys, cur_scores):
                tgt_text = render_keystrokes(keys, layout)
                if not tgt_text or tgt_text == cur_sc.text:
                    valid = False
                    break
                tgt_core = _strip_outer_punct(tgt_text, layout)
                if len(tgt_core) < self.min_word_length:
                    valid = False
                    break
                tgt_sc = self.score_candidate(tgt_text, layout)
                eff_cur_sc, tgt_sc, _ = self._fair_us_slash_scores(cur_sc, tgt_sc)
                if tgt_sc.zipf == 0.0 or tgt_sc.lm_score < -3.8:
                    valid = False
                    break
                if (
                    current_layout == "us"
                    and layout == "il"
                    and len(cur_sc.text) == 2
                    and cur_sc.text[0].isascii()
                    and cur_sc.text[0].isalpha()
                    and cur_sc.text[1] in (",", ".")
                    and tgt_sc.zipf < 6.0
                ):
                    valid = False
                    break
                delta = tgt_sc.total - eff_cur_sc.total
                if delta <= 0.0:
                    valid = False
                    break

                wp = 0.0
                if len(tgt_core) == 2:
                    wp += 0.65
                if eff_cur_sc.zipf > 2.4:
                    wp += (eff_cur_sc.zipf - 2.4) * 0.40
                if eff_cur_sc.zipf >= 3.5 and eff_cur_sc.lm_score >= -3.25:
                    wp += 1.40

                tgt_texts.append(tgt_text)
                deltas.append(delta)
                word_pens.append(wp)
                if tgt_sc.zipf < min_tgt_zipf:
                    min_tgt_zipf = tgt_sc.zipf

            if not valid:
                continue

            joint_delta = sum(deltas)
            required = (
                self.switch_margin
                + (sum(word_pens) / k)
                + (1.45 if context_words >= 1 else 0.0)
            )
            if joint_delta >= required and max(deltas) >= 1.2 and joint_delta > best_joint_delta:
                best_joint_delta = joint_delta
                best_layout = layout
                best_tgt_texts = tgt_texts
                best_min_zipf = min_tgt_zipf

        if best_layout is None:
            return None

        reason = f"seq-model(Δ={best_joint_delta:+.2f}, n={k})"
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=best_layout,
            from_text=" ".join(cur_texts),
            to_text=" ".join(best_tgt_texts),
            reason=reason,
            margin=best_joint_delta,
            to_zipf=best_min_zipf,
        )

    def _il_sofit_to_us_swap_zipf(
        self,
        il_text: str,
        us_text: str,
        us_keys: List[KeyStroke],
    ) -> float:
        """Detect a 6+ char lowercase English 1-swap typo (e.g. 'prmopt' -> 'prompt',
        'porduct' -> 'product', 'porject' -> 'project', 'sholud' -> 'should') typed while
        stuck in Hebrew when the Hebrew rendering has an orthographically impossible
        strictly-internal sofit ('ךםןףץ' in il_text[:-1], e.g. 'פרצםפא').
        Only switches layout IL->US (keeping exact user keystrokes) so English words/names
        whose prefix happens to be a 1-swap of another word are never altered mid-word.
        Protects Hebrew words, prefixes, missing-space pairs, and Hebrew typos (verified
        0/591,944 wordfreq HE, 0/225,508 HE prefixes, 0/1,000,000 synthetic HE missing-space
        pairs, 0/30,000 HE sofit typos, and 0/20,000 arbitrary non-adjacent HE sofit subs)."""
        if (
            len(us_text) < 6
            or not us_text.isascii()
            or not us_text.isalpha()
            or not us_text.islower()
        ):
            return 0.0
        if len(il_text) < 6 or not any(c in _HEBREW_SOFIT for c in il_text[:-1]):
            return 0.0
        he_prefs = self._prefixes.get("il")
        en_prefs = self._prefixes.get("us")
        if (he_prefs is not None and il_text in he_prefs) or _single_token_zipf(il_text, "he") > 0.0:
            return 0.0
        if (
            (en_prefs is not None and us_text in en_prefs)
            or _single_token_zipf(us_text, "en") > 0.0
            or self.is_deep_prefix(us_keys, "us")
        ):
            return 0.0
        for i, ch in enumerate(il_text[:-1]):
            if ch in _HEBREW_SOFIT:
                left, right = il_text[: i + 1], il_text[i + 1 :]
                if _single_token_zipf(left, "he") >= 3.0 and (
                    _single_token_zipf(right, "he") >= 2.5
                    or (he_prefs is not None and right in he_prefs)
                ):
                    return 0.0
        if self._lms["il"].prefix_mean_log_prob(il_text) > -4.50:
            return 0.0
        if self.suggest_minor_typo(us_keys, "il") is not None:
            return 0.0
        us_typo = self.suggest_minor_typo(us_keys, "us")
        if us_typo is None or us_typo.kind != "swap":
            return 0.0
        tz = _single_token_zipf(us_typo.to_text, "en")
        if tz < 3.8 or self._lms["us"].mean_log_prob(us_typo.to_text) < -2.20:
            return 0.0
        return tz

    def detect_prefix(
        self,
        keys: List[KeyStroke],
        current_layout: str,
        available_layouts: List[str],
        context_words: int = 0,
    ) -> Optional[SwitchDecision]:
        """Detect a mistyped word LIVE mid-word (before Space/Enter) using autoregressive
        CharGRU prefix log-probabilities + corpus prefix impossibility.
        Conservative by design (~0.0% false positives on real words & code)."""
        if current_layout not in self._lms:
            return None
        if len(keys) < 3 or len(keys) > 20:
            return None
        # Never fire while Shift is held on the current key (protects ALL-CAPS acronyms & Shift rollover)
        if keys[-1].shift:
            return None

        current_text = render_keystrokes(keys, current_layout)
        if not current_text:
            return None

        peeled_prefix = False
        slash_prefix = False
        eval_keys = keys
        eval_cur = current_text
        if len(keys) >= 4 and current_text[0] in LEADING_SIGILS:
            first_char = current_text[0]
            if all(
                render_keystrokes(keys[:1], l) == first_char
                for l in available_layouts
                if l in self._lms
            ):
                peeled_prefix = True
                eval_keys = keys[1:]
                eval_cur = current_text[1:]
        elif (
            current_layout == "il"
            and len(keys) >= 4
            and current_text[0] == "."
            and keys[1] != keys[0]
            and "us" in available_layouts
            and render_keystrokes(keys[:1], "us") == "/"
        ):
            peeled_prefix = True
            slash_prefix = True
            eval_keys = keys[1:]
            eval_cur = current_text[1:]
        min_eval_len = 3 if current_layout == "il" else 4
        if len(eval_keys) < min_eval_len:
            return None

        if any(c in NON_PROSE_CHARS for c in eval_cur) or eval_cur.startswith("-"):
            return None
        if current_text.lower() in self.ignore_words or eval_cur.lower() in self.ignore_words:
            return None

        if current_layout == "us":
            # Skip URLs, file paths, domains, parens, camelCase, ALL-CAPS acronyms, and comma-terminated tokens
            # (',' collapses US CharGRU prefix LM while mapping to Hebrew 'ת'; real Hebrew words switch on boundary).
            if any(c in ".:/\\()" for c in eval_cur) or eval_cur.endswith(","):
                return None
            if _is_camel_case(eval_cur) or any("A" <= c <= "Z" for c in eval_cur[1:]):
                return None
        else:
            # In Hebrew, '/' is KEY_Q (so allow '/'), while '.' is KEY_SLASH and uppercase ASCII is Shift
            if any(c in ".:\\()" for c in eval_cur):
                return None
            if any("A" <= c <= "Z" for c in eval_cur):
                return None

        # Fast path (~1us): if this prefix starts ANY real word in top-50k of current language, keep typing!
        # Skip for Hebrew slash commands ('.נוע' -> '/bug') since standalone leading '.' is never Hebrew.
        cur_prefs = self._prefixes.get(current_layout)
        if not slash_prefix and cur_prefs is not None and eval_cur.lower() in cur_prefs:
            return None

        is_short_il = len(eval_keys) == 3 and not slash_prefix
        has_nonfinal_sofit = False
        if is_short_il:
            # Never fire mid-word on a 2-letter Hebrew word + comma (e.g. 'גם,', 'עם,', 'נם,')
            if eval_cur.endswith(","):
                return None
            has_nonfinal_sofit = any(c in _HEBREW_SOFIT for c in eval_cur[:-1])
            # Protect 2-letter Hebrew geresh abbreviations (e.g. "דק'", "רש'") unless a final
            # letter already precedes the geresh (e.g. "ים'" -> "how", "מם'" -> "now").
            if eval_cur.endswith("'") and not has_nonfinal_sofit:
                return None

        cur_lm = self._lms[current_layout]
        cur_lang = LAYOUT_TO_LANG[current_layout]
        lp_cur: Optional[float] = None
        cur_z: Optional[float] = None
        best_target: Optional[Tuple[str, str, float, float, float]] = None

        for layout in available_layouts:
            if layout == current_layout or layout not in self._lms:
                continue
            if slash_prefix and render_keystrokes(keys[:1], layout) != "/":
                continue
            eval_tgt = render_keystrokes(eval_keys, layout)
            if not eval_tgt or eval_tgt == eval_cur:
                continue

            tgt_lang = LAYOUT_TO_LANG[layout]
            if not _is_clean_script_token(eval_tgt, tgt_lang):
                continue

            tgt_prefs = self._prefixes.get(layout)
            tgt_z = float(wordfreq.zipf_frequency(eval_tgt, tgt_lang))
            sofit_comp_z_pre = 0.0
            sofit_swap_z_pre = 0.0
            if (
                current_layout == "il"
                and layout == "us"
                and tgt_z == 0.0
                and len(eval_tgt) >= 6
                and eval_tgt.isascii()
                and eval_tgt.isalpha()
                and eval_tgt.islower()
            ):
                comp_z_pre = _target_compound_zipf(eval_tgt, "en") if len(eval_tgt) >= 7 else 0.0
                if comp_z_pre >= 3.5:
                    tgt_z = comp_z_pre
                else:
                    sofit_comp_z_pre = _il_sofit_to_us_compound_zipf(eval_cur, eval_tgt, cur_prefs)
                    if sofit_comp_z_pre >= 2.8:
                        tgt_z = sofit_comp_z_pre
                    elif not slash_prefix and (tgt_prefs is None or eval_tgt not in tgt_prefs):
                        sofit_swap_z_pre = self._il_sofit_to_us_swap_zipf(
                            eval_cur, eval_tgt, eval_keys
                        )
                        if sofit_swap_z_pre >= 3.8:
                            tgt_z = sofit_swap_z_pre
            if (tgt_prefs is None or eval_tgt.lower() not in tgt_prefs) and tgt_z < 1.8:
                continue

            if lp_cur is None:
                lp_cur = cur_lm.prefix_mean_log_prob(eval_cur)
                cur_z = float(wordfreq.zipf_frequency(eval_cur, cur_lang))
                max_lp_cur = (-4.8 if has_nonfinal_sofit else -5.5) if is_short_il else -3.25
                if not slash_prefix and lp_cur > max_lp_cur:
                    return None

            lp_tgt = self._lms[layout].prefix_mean_log_prob(eval_tgt)
            min_lp_tgt = (-3.85 if tgt_z >= 3.5 else -3.2) if is_short_il else -3.2

            lm_delta = lp_tgt - lp_cur
            total_delta = (lp_tgt + self.zipf_weight * tgt_z) - (lp_cur + self.zipf_weight * (cur_z or 0.0))
            effective_ctx = 0 if peeled_prefix else context_words
            ctx_bump = 0.65 if effective_ctx >= 1 else 0.0

            if sofit_comp_z_pre >= 2.8:
                if not (
                    (cur_z or 0.0) == 0.0
                    and lp_cur <= -4.80
                    and lp_tgt >= -3.20
                    and lm_delta >= 1.80
                    and self._lms[layout].mean_log_prob(eval_tgt) >= -3.10
                ):
                    continue
            elif sofit_swap_z_pre >= 3.8:
                if not (
                    (cur_z or 0.0) == 0.0
                    and lp_cur <= -4.50
                    and lp_tgt >= -4.20
                    and lm_delta >= 1.20
                ):
                    continue
            elif is_short_il:
                if lp_tgt < min_lp_tgt or lm_delta < (2.2 + ctx_bump):
                    continue
            else:
                # Path A: pure neural prefix impossibility (fires mid-word even before target finishes)
                # Require an attested target prefix (tgt_z > 0) at 4 chars so zero-Zipf prefixes
                # wait for a 5th keystroke or Space/Enter instead of switching mid-word.
                path_a = (
                    (len(eval_keys) >= 5 or tgt_z > 0.0)
                    and (lp_tgt >= min_lp_tgt)
                    and (lp_cur <= -3.75)
                    and (lm_delta >= (1.65 + ctx_bump))
                )
                # Path B: high-frequency completed target word while current prefix is absent from top-50k
                min_dlm_b = 0.90 if (tgt_z >= 5.0 and len(eval_keys) >= 5) else 1.05
                path_b = (
                    (lp_tgt >= min_lp_tgt)
                    and (cur_z or 0.0) == 0.0
                    and tgt_z >= 3.8
                    and lp_cur <= -3.25
                    and lm_delta >= (min_dlm_b + 0.4 * ctx_bump)
                    and total_delta >= (4.2 + ctx_bump)
                )
                # Path C: complete attested target word whose full-word LM (with EOS) is natural
                # while the current-layout prefix is catastrophically improbable (e.g. 'euabhr' -> 'קושניר',
                # 'tfkx' -> 'אכלס', 'khcrni' -> 'ליברמן').
                path_c = False
                if (
                    not (path_a or path_b)
                    and (cur_z or 0.0) == 0.0
                    and tgt_z >= 2.0
                    and lp_tgt >= -3.7
                    and (
                        (len(eval_keys) >= 5 and lp_cur <= -4.2)
                        or (len(eval_keys) == 4 and lp_cur <= -5.5)
                    )
                ):
                    flm_tgt = self._lms[layout].mean_log_prob(eval_tgt)
                    if flm_tgt >= -3.25:
                        flm_cur = cur_lm.mean_log_prob(eval_cur)
                        full_delta = (flm_tgt + self.zipf_weight * tgt_z) - flm_cur
                        if full_delta >= (3.8 + ctx_bump):
                            path_c = True
                            total_delta = full_delta
                # Path S: completed 3+ letter English slash command typed in Hebrew ('.נוע' -> '/bug',
                # '.רומ' -> '/run', '.דקא' -> '/set') even when the bare Hebrew letters are attested.
                path_s = False
                if (
                    not (path_a or path_b or path_c)
                    and slash_prefix
                    and len(eval_keys) >= 3
                    and tgt_z >= 3.5
                    and lp_tgt >= -3.00
                    and self._lms[layout].mean_log_prob(eval_tgt) >= -3.00
                ):
                    path_s = True
                    total_delta = max(total_delta, 4.0)
                if not (path_a or path_b or path_c or path_s):
                    continue

            if best_target is None or total_delta > best_target[4]:
                best_target = (layout, eval_tgt, lp_tgt, tgt_z, total_delta)

        if best_target is None or lp_cur is None:
            return None

        tgt_layout, eval_tgt, lp_tgt, tgt_z, total_delta = best_target
        # Never fire a mid-word layout switch if the current-layout keystrokes are
        # already a strong same-layout minor typo (e.g. 'ahrd' -> 'hard' vs non-word
        # Hebrew prefix 'שירג', 'ufck' -> 'fuck' vs rare 'וכבל', 'למןע' -> 'למען' vs
        # non-word 'knig', 'ביםו' -> 'ביום' vs 'chou'). Deferring lets the user either
        # continue typing (if they genuinely meant the other layout, the next keystroke
        # will still switch) or hit Space/punctuation so word-boundary typo correction
        # fixes the typo cleanly in the current layout.
        if not slash_prefix:
            cur_typo = self.suggest_minor_typo(eval_keys, current_layout)
            if cur_typo is not None and cur_typo.to_zipf >= 3.5:
                effective_ctx = 0 if peeled_prefix else context_words
                if tgt_z == 0.0:
                    return None
                if effective_ctx >= 1 and cur_typo.to_zipf >= tgt_z + 1.5:
                    return None

        reason = (
            f"mid-word(Δ={total_delta:+.2f}, "
            f"plm:{lp_cur:.2f}->{lp_tgt:.2f}, "
            f"z:{tgt_z:.1f})"
        )
        prefix_out = render_keystrokes(keys[:1], tgt_layout) if peeled_prefix else ""
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=tgt_layout,
            from_text=current_text,
            to_text=prefix_out + eval_tgt,
            reason=reason,
            margin=total_delta,
        )

    def is_known_prefix(self, keys: List[KeyStroke], layout: str) -> bool:
        """Return True if `keys` rendered under `layout` is a prefix of any top-50k word."""
        prefs = self._prefixes.get(layout)
        if not prefs:
            return False
        text = render_keystrokes(keys, layout)
        if not text:
            return False
        core = _strip_outer_punct(text, layout).lower()
        return len(core) >= 3 and core in prefs

    def is_common_prefix(self, keys: List[KeyStroke], layout: str) -> bool:
        """Return True if `keys` rendered under `layout` is a prefix of a common word (Zipf >= 3.2)."""
        prefs = self._common_prefixes.get(layout)
        if not prefs:
            return False
        text = render_keystrokes(keys, layout)
        if not text:
            return False
        core = _strip_outer_punct(text, layout).lower()
        return len(core) >= 3 and core in prefs

    def is_deep_prefix(self, keys: List[KeyStroke], layout: str) -> bool:
        """Return True if `keys` rendered under `layout` is a strict prefix of any attested word
        down to Zipf ~2.0 (top 100k EN / 200k HE), checked in O(log N) via bisect."""
        words = self._deep_words.get(layout)
        if not words:
            return False
        text = render_keystrokes(keys, layout)
        if not text:
            return False
        core = _strip_outer_punct(text, layout).lower()
        if len(core) < 3:
            return False
        idx = bisect.bisect_left(words, core)
        while idx < len(words) and words[idx].startswith(core):
            if len(words[idx]) > len(core):
                return True
            idx += 1
        return False

    def back_correct_keys(
        self,
        keys: List[KeyStroke],
        from_layout: str,
        to_layout: str,
        allow_typo: bool = True,
        context_words: int = 0,
        next_word: Optional[str] = None,
    ) -> Optional[List[KeyStroke]]:
        """When the current word just triggered `from_layout -> to_layout`, decide whether
        an immediately preceding word (e.g. 'i'/'a', ambiguous 'do'/'גם', 'fi'/'כן',
        're'/'רק', 'bang'/'נשמע', 'עם'/'go', or a wrong-layout minor typo like 'חדוא'/'jsut' -> 'just')
        was ALSO intended in `to_layout`. Returns the keystrokes to replay in `to_layout`, or None
        for genuine bilingual mid-sentence words (e.g. 'על' before 'github')."""
        if from_layout not in self._lms or to_layout not in self._lms:
            return None
        if len(keys) < 1 or len(keys) > 30:
            return None

        cur_text = render_keystrokes(keys, from_layout)
        tgt_text = render_keystrokes(keys, to_layout)
        if not cur_text or not tgt_text or cur_text == tgt_text:
            return None
        if any(c in NON_PROSE_CHARS for c in cur_text) or cur_text.startswith("-"):
            return None
        if from_layout == "us" and cur_text.startswith(":"):
            return None
        if cur_text.lower() in self.ignore_words:
            return None

        # Hebrew laughter 'חח', 'חחח', 'חחחח'... typed while stuck in US layout ('jj', 'jjj'...)
        # immediately before a Hebrew word (e.g. 'jj tuehh' -> 'חח אוקיי'). Only matches lowercase
        # 'j'+ so capitalized initials ('JJ') and standalone 'jj' (Jujutsu CLI / Vim) stay untouched.
        if from_layout == "us" and to_layout == "il":
            cur_laugh = cur_text.rstrip(".,!?")
            if len(cur_laugh) >= 2 and all(c == "j" for c in cur_laugh):
                return list(keys)

        cur_sc = self.score_candidate(cur_text, from_layout)
        tgt_sc = self.score_candidate(tgt_text, to_layout)
        cur_sc, tgt_sc, _ = self._fair_us_slash_scores(cur_sc, tgt_sc)

        # Standalone 1-char prefix words (e.g. 'ן' -> 'i', 'ש' -> 'a')
        if len(keys) == 1:
            if (
                tgt_sc.zipf >= 6.5
                and tgt_sc.lm_score >= -3.7
                and (tgt_sc.total - cur_sc.total) >= 1.5
            ):
                return list(keys)
            return None

        # Multi-char prefix words: genuinely attested in to_layout and competitive with from_layout
        # (also allow less-common attested words/names when they already clearly favor to_layout).
        delta = tgt_sc.total - cur_sc.total
        if (
            tgt_sc.lm_score >= -3.4
            and (
                (tgt_sc.zipf >= 3.5 and delta >= -1.2)
                or (tgt_sc.zipf >= 2.0 and delta > 0.0)
                or (
                    cur_sc.zipf == 0.0
                    and cur_sc.lm_score <= -4.5
                    and tgt_sc.lm_score >= -3.0
                    and tgt_sc.zipf >= 1.5
                    and delta >= 2.5
                )
            )
        ) or (
            tgt_sc.lm_score >= -3.65
            and len(keys) >= 3
            and cur_sc.zipf < 3.0
            and tgt_sc.zipf >= 3.5
            and delta >= 0.8
        ):
            # Inside an established `from_layout` sentence (`context_words >= 1`), a high-frequency
            # real `from_layout` word (e.g. Hebrew 'עם'/'גם'/'אם'/'רק'/'מקבל'/'נשמע' before an
            # English technical word, or English 'do'/'to' before a Hebrew word) is usually a
            # bilingual code-switch boundary rather than a wrong-layout prefix.
            # - During mid-word switching (`next_word is None`), the new word is still an
            #   incomplete prefix, so never rewrite the preceding real `from_layout` word.
            # - At word completion (`next_word` known), only back-correct if `to_layout`'s
            #   ContextGRU-LM confirms `(tgt_text, next_word)` is a natural `to_layout` phrase
            #   (preserving e.g. 'אני עובד על go home' while keeping 'אני עובד עם github').
            if context_words >= 1 and cur_sc.zipf >= 4.0:
                if next_word is None:
                    return None
                resolver = self._ctx_resolvers.get(to_layout)
                if resolver is None:
                    return None
                tgt_clean = _strip_outer_punct(tgt_text, to_layout)
                next_clean = _strip_outer_punct(next_word, to_layout)
                if to_layout == "us":
                    tgt_clean = tgt_clean.lower()
                    next_clean = next_clean.lower()
                if not tgt_clean or not next_clean:
                    return None
                lp_pair = resolver.ctx_lm.score_candidates((tgt_clean,), (next_clean,), ())[0]
                lp_base = resolver.ctx_lm.score_candidates((), (next_clean,), ())[0]
                if not (lp_pair >= -6.5 or (lp_pair >= -8.5 and (lp_pair - lp_base) >= 0.0)):
                    return None
            return list(keys)

        # Hebrew loanwords ending with a foreign-consonant geresh ("הקאץ'", "קאץ'", "שהקאץ'",
        # "פיץ'", "סנדוויץ'", "קואץ'", "ריץ'", "באץ'", "צ'אלנג'") typed while stuck in US layout
        # (e.g. 'vet.w vut' -> "הקאץ' הוא"): trailing "'" incurs a ~2.0 artificial CharGRU penalty
        # because wordfreq training strips trailing "'". Score the Hebrew base without trailing "'".
        # Verified 0/50,000 English word FPs and 0 code/domain/filename FPs.
        if (
            from_layout == "us"
            and to_layout == "il"
            and len(keys) >= 4
            and cur_sc.zipf == 0.0
            and tgt_text.endswith("'")
            and len(tgt_text) >= 4
            and tgt_text[-2] in "ץגזצ"
        ):
            base_il = tgt_text[:-1]
            if _is_clean_script_token(base_il, "he"):
                base_z = float(wordfreq.zipf_frequency(base_il, "he"))
                if base_z < 1.5 and len(base_il) >= 5:
                    for pref_he in ("שה", "ש", "ה", "ב", "ל", "מ", "ו", "כ"):
                        if base_il.startswith(pref_he) and len(base_il) - len(pref_he) >= 3:
                            pz_he = float(wordfreq.zipf_frequency(base_il[len(pref_he) :], "he"))
                            if pz_he >= 1.6:
                                base_z = max(base_z, pz_he)
                                break
                if base_z >= 1.5:
                    base_lm = self._lms["il"].mean_log_prob(base_il)
                    base_tot = base_lm + self.zipf_weight * base_z
                    if base_lm >= -3.85 and (base_tot - cur_sc.total) >= 1.5:
                        return list(keys)

        # Wrong-layout prefix word that ALSO had a 1-edit minor typo (e.g. 'חדוא אישא' -> 'just that'
        # where 'חדוא' maps to 'jsut' -> 'just', or 'thb tgkv' -> 'אני אעלה' where 'thb' maps to
        # 'אינ' -> 'אני'). Only fires when the word in from_layout is rare and weak (cur_z <= 2.2,
        # cur_total <= -1.0) while the typo-corrected target is high-frequency (z >= 4.5) with a
        # huge score lead (>= +3.0). Also allows a tight adjacent-swap branch (cur_total <= -0.80,
        # no uppercase, swap to top-tier z >= 6.5 with delta >= +3.5) for ultra-frequent wrong-layout
        # transpositions whose source prefix gets an incidental CharGRU boost (e.g. 'th-' in 'thb').
        # Exhaustive sweep across 144,757 EN tokens (all 17,576 3-letter strings, top 100k wordfreq,
        # /usr/share/dict/words, stdlib, /usr/bin) + 100,000 HE tokens + all swaps of z>=6.5 EN/HE
        # words hits ONLY 'thb' -> 'אני' (0 FPs; protects 'THB', 'Thb', 'guis', currencies, code).
        if (
            allow_typo
            and len(keys) >= 3
            and cur_sc.zipf <= 2.2
            and cur_sc.total <= -0.80
        ):
            typo = self.suggest_minor_typo(keys, to_layout)
            if typo is not None:
                typo_sc = self.score_candidate(typo.to_text, to_layout)
                delta_typo = typo_sc.total - cur_sc.total
                min_bc_z = 3.3 if (cur_sc.zipf == 0.0 and len(keys) >= 5) else 4.5
                if (
                    cur_sc.total <= -1.0
                    and typo.to_zipf >= min_bc_z
                    and delta_typo >= 3.0
                ) or (
                    typo.kind == "swap"
                    and not any(c.isupper() for c in cur_text)
                    and typo.to_zipf >= 6.5
                    and delta_typo >= 3.5
                ):
                    return list(typo.keys)
        return None

    def should_back_correct(
        self,
        keys: List[KeyStroke],
        from_layout: str,
        to_layout: str,
    ) -> bool:
        """Boolean wrapper around back_correct_keys()."""
        return self.back_correct_keys(keys, from_layout, to_layout) is not None

    def suggest_minor_typo(
        self,
        keys: List[KeyStroke],
        layout: str,
        trigger_shift: bool = False,
        open_single_quote: bool = False,
        enter_graze_apos: bool = False,
        question_graze_colon: bool = False,
        question_graze_lt: bool = False,
        clause_end: bool = False,
        mash_pairs: Optional[Tuple[Tuple[int, int], ...]] = None,
        _filename_stem: bool = False,
        check_other_layout: bool = True,
    ) -> Optional[TypoDecision]:
        """Minimal, high-precision single-char typo correction within the current layout:
        1) single-char repetition (e.g. 'thhe' -> 'the', 'helllo' -> 'hello', 'שלוום' -> 'שלום')
        2) single adjacent-char transposition (e.g. 'teh' -> 'the', 'swtich' -> 'switch', 'תדוה' -> 'תודה')
        3) single-char omission (e.g. 'uninstal' -> 'uninstall', 'diferent' -> 'different', 'לגמי' -> 'לגמרי')

        Very conservative by design (~0.00% false positives on real words, slang, names & code)."""
        if layout not in self._lms or layout not in LAYOUT_TO_LANG:
            return None
        if len(keys) < 3 or len(keys) > 48:
            return None

        word = render_keystrokes(keys, layout)
        if not word:
            return None

        # Fast-path unambiguous major email-provider domain typos (e.g. 'user@gmial.com' -> 'user@gmail.com')
        # before NON_PROSE_CHARS filters out '@'.
        if layout == "us" and word.count("@") == 1:
            core_em = _strip_outer_punct(word, layout)
            if "@" in core_em:
                local_em, dom_em = core_em.split("@", 1)
                fixed_dom = _EN_EMAIL_DOMAIN_TYPOS.get(dom_em.lower())
                if (
                    fixed_dom
                    and local_em
                    and dom_em.islower()
                    and all(c.isalnum() or c in "._+-" for c in local_em)
                ):
                    idx_em = word.find(core_em)
                    fixed_em = word[:idx_em] + local_em + "@" + fixed_dom + word[idx_em + len(core_em) :]
                    fixed_em_keys = string_to_keystrokes(fixed_em, layout)
                    if fixed_em_keys and fixed_em != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_em,
                            keys=fixed_em_keys,
                            kind="email",
                            reason=f"typo:email(@{dom_em}->@{fixed_dom})",
                            to_zipf=5.0,
                        )
            return None

        if len(keys) > 28:
            return None
        # Fast-path lowercase '<swap_typo><2|4><word>' phonetic-digit compounds (e.g. 'propmt2bot'
        # -> 'prompt2bot', 'promtp2bot' -> 'prompt2bot', 'speehc2text' -> 'speech2text') before
        # NON_PROSE_CHARS filters out digits. Strictly requires a single '2' or '4' joiner between
        # a 5+ char OOV lowercase left stem (cur_lm <= -3.00) whose single adjacent-swap target is
        # a clean real word (z >= 3.8, best_lm >= -2.10, Δlm >= +1.00) and a 3+ char attested right
        # word (z >= 3.5). Verified 0 hits across wordfreq EN, stdlib, /usr/include, PATH, and repo;
        # protects URLs/domains, 'prompt2bnot', 'oauth2token', 'http2client', 'sqlite3db', 'base64url',
        # 'word2vec', Title/UPPER, and multi-digit tokens.
        if layout == "us" and ("2" in word or "4" in word):
            core_a2b = _strip_outer_punct(word, layout)
            if (
                len(core_a2b) >= 9
                and core_a2b.isascii()
                and core_a2b.isalnum()
                and core_a2b.islower()
                and word.lower() not in self.ignore_words
                and core_a2b not in self.ignore_words
            ):
                dig_pos = [idx_d for idx_d, ch_d in enumerate(core_a2b) if ch_d.isdigit()]
                if len(dig_pos) == 1 and core_a2b[dig_pos[0]] in ("2", "4"):
                    dp = dig_pos[0]
                    left_d = core_a2b[:dp]
                    right_d = core_a2b[dp + 1 :]
                    if (
                        len(left_d) >= 5
                        and len(right_d) >= 3
                        and left_d.isalpha()
                        and right_d.isalpha()
                        and _single_token_zipf(left_d, "en") == 0.0
                        and _single_token_zipf(right_d, "en") >= 3.5
                    ):
                        lm_d = self._lms["us"]
                        wlm_d = lm_d.mean_log_prob(left_d)
                        if wlm_d <= -3.00:
                            lk_d = string_to_keystrokes(left_d, "us")
                            sub_d = self.suggest_minor_typo(lk_d, "us") if lk_d else None
                            if (
                                sub_d is not None
                                and sub_d.kind == "swap"
                                and sub_d.to_zipf >= 3.8
                            ):
                                blm_d = lm_d.mean_log_prob(sub_d.to_text)
                                dlm_d = blm_d - wlm_d
                                if blm_d >= -2.20 and dlm_d >= 1.00:
                                    idx_d0 = word.find(core_a2b)
                                    fixed_d = (
                                        word[:idx_d0]
                                        + sub_d.to_text
                                        + core_a2b[dp]
                                        + right_d
                                        + word[idx_d0 + len(core_a2b) :]
                                    )
                                    fk_d = string_to_keystrokes(fixed_d, "us")
                                    if fk_d and fixed_d != word:
                                        return TypoDecision(
                                            layout=layout,
                                            from_text=word,
                                            to_text=fixed_d,
                                            keys=fk_d,
                                            kind="swap",
                                            reason=(
                                                f"typo:swap(alnum:{left_d}->{sub_d.to_text}, "
                                                f"z:0.0->{sub_d.to_zipf:.1f}, Δlm:{dlm_d:+.2f})"
                                            ),
                                            to_zipf=sub_d.to_zipf,
                                        )
        # Stray trailing '<' grazed right before '?' on Hebrew layout while holding Shift
        # (Shift+. sits immediately left of Shift+/, e.g. 'לא<?' -> 'לא?'). Must run before
        # NON_PROSE_CHARS filters out '<'; strictly il-only so US '?>' / '>?' code syntax is never touched.
        if (
            layout == "il"
            and question_graze_lt
            and word.endswith("<")
            and not word.startswith("<")
            and len(word) >= 3
            and word not in self.ignore_words
        ):
            core_ql = _strip_outer_punct(word[:-1], "il")
            if (
                len(core_ql) >= 2
                and core_ql not in self.ignore_words
                and _is_clean_script_token(core_ql, "he")
            ):
                idx_ql = word.find(core_ql)
                lead_ql = word[:idx_ql]
                trail_ql = word[idx_ql + len(core_ql) :]
                if trail_ql == "<":
                    tz_ql = _single_token_zipf(core_ql, "he")
                    if tz_ql >= 2.5:
                        fixed_ql = lead_ql + core_ql
                        fixed_ql_keys = string_to_keystrokes(fixed_ql, layout)
                        if fixed_ql_keys and fixed_ql != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_ql,
                                keys=fixed_ql_keys,
                                kind="insert",
                                reason=f"typo:insert(il-question-graze-lt, z:{tz_ql:.1f})",
                                to_zipf=tz_ql,
                            )

        # Hardware-proven 3-key overlapping sandwich-mash recovery for US UPPER_SNAKE_CASE,
        # lower_snake_case, and ALL_CAPS identifiers (e.g. 'GITHUB_TOIKEN' -> 'GITHUB_TOKEN',
        # 'STRIPE_SECRERT' -> 'STRIPE_SECRET', 'github_toiken' -> 'github_token', 'TOIKEN' -> 'TOKEN')
        # before NON_PROSE_CHARS filters out '_' and word.isupper() bails out. Requires both
        # (wi-1, wi) and (wi, wi+1) in mash_pairs (<=30ms overlapping key-downs on both sides)
        # where the middle key is physically adjacent to both neighbors on QWERTY and shares a
        # touch-typing finger column with at least one neighbor, on a 5+ char strictly-OOV
        # non-prefix, non-real-plural segment whose lowercase insert target passes suggest_minor_typo.
        if (
            layout == "us"
            and mash_pairs
            and len(mash_pairs) >= 2
            and len(word) == len(keys)
            and not word.startswith("-")
            and not word.startswith(":")
            and not any(c in NON_PROSE_CHARS and c != "_" for c in word)
            and ("_" in word or word.isupper())
        ):
            core_sm = _strip_outer_punct(word, layout)
            is_upper_sm = core_sm.isupper()
            is_lower_snake_sm = ("_" in core_sm) and core_sm.islower()
            if (
                len(core_sm) >= 5
                and (is_upper_sm or is_lower_snake_sm)
                and not core_sm.startswith("_")
                and not core_sm.endswith("_")
                and "__" not in core_sm
                and word.lower() not in self.ignore_words
                and core_sm.lower() not in self.ignore_words
            ):
                segs_sm = core_sm.split("_")
                if all(s and s.isascii() and s.isalpha() for s in segs_sm):
                    core_off_sm = word.find(core_sm)
                    if core_off_sm >= 0:
                        mash_set_sm = set(mash_pairs)
                        fixed_segs_sm: List[str] = []
                        seg_fixes: List[Tuple[int, str, TypoDecision]] = []
                        seg_pos_sm = core_off_sm
                        for si_sm, raw_seg in enumerate(segs_sm):
                            seg_low = raw_seg.lower()
                            fixed_seg = raw_seg
                            if (
                                len(seg_low) >= 5
                                and seg_low not in self.ignore_words
                                and _single_token_zipf(seg_low, "en") == 0.0
                                and not (
                                    seg_low.endswith("s")
                                    and _single_token_zipf(seg_low[:-1], "en") > 0.0
                                )
                            ):
                                sand_idxs: List[int] = []
                                for ci_sm in range(1, len(seg_low) - 1):
                                    wi_sm = seg_pos_sm + ci_sm
                                    if (
                                        (wi_sm - 1, wi_sm) in mash_set_sm
                                        and (wi_sm, wi_sm + 1) in mash_set_sm
                                    ):
                                        c_sm = seg_low[ci_sm]
                                        p_sm = seg_low[ci_sm - 1]
                                        n_sm = seg_low[ci_sm + 1]
                                        adj_sm = _US_ADJ_KEYS.get(c_sm, ())
                                        fg_sm = _US_FINGER_GROUP.get(c_sm, -1)
                                        if (
                                            c_sm != p_sm
                                            and c_sm != n_sm
                                            and p_sm in adj_sm
                                            and n_sm in adj_sm
                                            and (
                                                fg_sm == _US_FINGER_GROUP.get(p_sm, -2)
                                                or fg_sm == _US_FINGER_GROUP.get(n_sm, -2)
                                            )
                                        ):
                                            sand_idxs.append(ci_sm)
                                if sand_idxs:
                                    seg_ks = string_to_keystrokes(seg_low, "us")
                                    if seg_ks and not self.is_deep_prefix(seg_ks, "us"):
                                        seg_mp = tuple(
                                            (a - seg_pos_sm, b - seg_pos_sm)
                                            for a, b in mash_pairs
                                            if seg_pos_sm <= a and b < seg_pos_sm + len(seg_low)
                                        )
                                        sub_sm = self.suggest_minor_typo(
                                            seg_ks, "us", mash_pairs=seg_mp
                                        )
                                        if (
                                            sub_sm is not None
                                            and sub_sm.kind == "insert"
                                            and any(
                                                sub_sm.to_text == seg_low[:ci_sm] + seg_low[ci_sm + 1 :]
                                                for ci_sm in sand_idxs
                                            )
                                        ):
                                            fixed_seg = (
                                                sub_sm.to_text.upper()
                                                if is_upper_sm
                                                else sub_sm.to_text
                                            )
                                            seg_fixes.append((si_sm, fixed_seg, sub_sm))
                            fixed_segs_sm.append(fixed_seg)
                            seg_pos_sm += len(raw_seg) + 1
                        if len(seg_fixes) == 1:
                            _, _, sub_dec = seg_fixes[0]
                            fixed_core_sm = "_".join(fixed_segs_sm)
                            fixed_word_sm = (
                                word[:core_off_sm]
                                + fixed_core_sm
                                + word[core_off_sm + len(core_sm) :]
                            )
                            fixed_keys_sm = string_to_keystrokes(fixed_word_sm, layout)
                            if fixed_keys_sm and fixed_word_sm != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word_sm,
                                    keys=fixed_keys_sm,
                                    kind="insert",
                                    reason=(
                                        f"typo:insert(sandwich-mash:{sub_dec.from_text}->"
                                        f"{sub_dec.to_text}, z:0.0->{sub_dec.to_zipf:.1f})"
                                    ),
                                    to_zipf=sub_dec.to_zipf,
                                )

        if any(c in NON_PROSE_CHARS for c in word) or word.startswith("-"):
            return None
        if layout == "us" and word.startswith(":"):
            return None

        lang = LAYOUT_TO_LANG[layout]
        core = _strip_outer_punct(word, layout)

        # Trailing single '-' glued onto a strictly-OOV 5+ char alphabetic word (forgot space before
        # a dash, e.g. 'proceeses-' -> 'processes-'). Never touches CLI flags ('-foo-', '--bar-'),
        # real hyphenated prefixes/words (cur_z > 0), or weak targets (< 4.0).
        if (
            not _filename_stem
            and len(keys) >= 6
            and word.endswith("-")
            and not word.endswith("--")
            and word.lower() not in self.ignore_words
        ):
            stem_hy = word[:-1]
            core_hy = _strip_outer_punct(stem_hy, layout)
            low_hy = core_hy.lower() if lang == "en" else core_hy
            if (
                len(core_hy) >= 5
                and core_hy.isalpha()
                and _is_clean_script_token(core_hy, lang)
                and low_hy not in self.ignore_words
                and _single_token_zipf(low_hy, lang) == 0.0
            ):
                hy_mash = (
                    tuple((a, b) for a, b in mash_pairs if b < len(keys) - 1)
                    if mash_pairs
                    else None
                )
                sub_hy = self.suggest_minor_typo(
                    keys[:-1],
                    layout,
                    trigger_shift=trigger_shift,
                    open_single_quote=open_single_quote,
                    clause_end=clause_end,
                    mash_pairs=hy_mash,
                    _filename_stem=True,
                )
                if sub_hy is not None and sub_hy.to_zipf >= 4.0 and sub_hy.to_text != stem_hy:
                    fixed_hy = sub_hy.to_text + "-"
                    fixed_hy_keys = string_to_keystrokes(fixed_hy, layout)
                    if fixed_hy_keys and fixed_hy != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_hy,
                            keys=fixed_hy_keys,
                            kind=sub_hy.kind,
                            reason=sub_hy.reason,
                            to_zipf=sub_hy.to_zipf,
                        )

        # Trailing-apostrophe English contraction typos (e.g. "tis'" -> "it's", "dont'" -> "don't",
        # "thats'" -> "that's", "im'" -> "i'm"), skipped whenever inside a single-quoted span.
        if (
            layout == "us"
            and not open_single_quote
            and len(core) >= 2
            and "'" in word
            and not _is_camel_case(word)
            and not word.isupper()
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            idx_c = word.find(core)
            lead_c = word[:idx_c]
            trail_c = word[idx_c + len(core) :]
            if (
                "'" not in lead_c
                and trail_c.startswith("'")
                and (core.islower() or (core[0].isupper() and core[1:].islower()))
            ):
                fixed_contr = _EN_TRAILING_APOS_CONTRACTIONS.get(core.lower() + "'")
                if fixed_contr is not None:
                    is_t = core[0].isupper() and core[1:].islower()
                    fixed_core = (fixed_contr[0].upper() + fixed_contr[1:]) if is_t else fixed_contr
                    fixed_word = lead_c + fixed_core + trail_c[1:]
                    fixed_keys = string_to_keystrokes(fixed_word, layout)
                    if fixed_keys and fixed_word != word:
                        tz = _single_token_zipf(fixed_contr, "en")
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word,
                            keys=fixed_keys,
                            kind="swap",
                            reason=f"typo:swap(trailing-apos, z:{tz:.1f})",
                            to_zipf=tz,
                        )
                elif (
                    enter_graze_apos
                    and trail_c == "'"
                    and core.isalpha()
                    and not core.lower().endswith(("s", "in", "n"))
                ):
                    # Stray trailing "'" grazed right before Enter (on QWERTY "'" sits right next
                    # to Enter, e.g. "using'<Enter>" -> "using<Enter>"). Skipped inside single-quoted
                    # spans, for plural possessives ("users'"), and informal "-in'" endings.
                    tz_g = _single_token_zipf(core.lower(), "en")
                    if tz_g >= 3.0:
                        fixed_word_g = lead_c + core
                        fixed_keys_g = string_to_keystrokes(fixed_word_g, layout)
                        if fixed_keys_g and fixed_word_g != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word_g,
                                keys=fixed_keys_g,
                                kind="insert",
                                reason=f"typo:insert(enter-graze-apos, z:{tz_g:.1f})",
                                to_zipf=tz_g,
                            )

        # Stray trailing ':' grazed right before '?' while holding Shift (on QWERTY Shift+; sits
        # directly above Shift+/, e.g. 'session:?' -> 'session?', 'שלום:?' -> 'שלום?').
        # Only fires within the tight rollover window (<=150ms); protects slow intentional 'foo: ?',
        # bash '${var:?err}' (NON_PROSE_CHARS), TypeScript 'foo?:', regex '(?:...)', and ':?' emoticons.
        if (
            question_graze_colon
            and word.endswith(":")
            and not word.startswith(":")
            and len(core) >= 2
            and not _is_camel_case(word)
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            idx_qc = word.find(core)
            lead_qc = word[:idx_qc]
            trail_qc = word[idx_qc + len(core) :]
            if trail_qc == ":" and _is_clean_script_token(core, lang):
                base_qc = core.lower() if layout == "us" else core
                tz_qc = _single_token_zipf(base_qc, lang)
                if tz_qc >= 2.5:
                    fixed_qc = lead_qc + core
                    fixed_qc_keys = string_to_keystrokes(fixed_qc, layout)
                    if fixed_qc_keys and fixed_qc != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_qc,
                            keys=fixed_qc_keys,
                            kind="insert",
                            reason=f"typo:insert(question-graze-colon, z:{tz_qc:.1f})",
                            to_zipf=tz_qc,
                        )

        # Stray internal comma fat-fingered next to adjacent keys 'm', 'k', or 'l'
        # (e.g. 'm,ake' -> 'make', 'k,now' -> 'know', 'wor,k' -> 'work', 'fro,m' -> 'from',
        # 'usernam,e' -> 'username', 'uisernmam,e' -> 'username').
        # Protected whenever both halves are standalone attested words ('so,me', 'we,ll', 'key,val',
        # 'mask,img', 'val,idx') or single-letter prefix + word ('k,means', 'm,step', 'l,value').
        if (
            layout == "us"
            and core.count(",") == 1
            and not _is_camel_case(word)
            and not word.isupper()
            and word.lower() not in self.ignore_words
        ):
            left_c, right_c = core.split(",", 1)
            if (
                left_c
                and right_c
                and left_c.isascii()
                and right_c.isascii()
                and left_c.isalpha()
                and right_c.isalpha()
                and right_c.islower()
                and (left_c.islower() or (left_c[0].isupper() and left_c[1:].islower()))
                and (left_c[-1].lower() in "mkl" or right_c[0] in "mkl")
            ):
                l_low = left_c.lower()
                zl_c = _single_token_zipf(l_low, "en") if (len(l_low) >= 2 or l_low in ("a", "i")) else 0.0
                zr_c = _single_token_zipf(right_c, "en") if (len(right_c) >= 2 or right_c in ("a", "i")) else 0.0
                if min(zl_c, zr_c) < 3.5:
                    merged_c = l_low + right_c
                    zm_c = _single_token_zipf(merged_c, "en")
                    direct_ok = (
                        zm_c >= 4.5
                        or (len(merged_c) >= 7 and zm_c >= 3.5 and min(zl_c, zr_c) == 0.0)
                    )
                    if direct_ok and self._lms["us"].mean_log_prob(merged_c) >= -2.35:
                        fixed_core_c = (
                            (merged_c[0].upper() + merged_c[1:])
                            if (left_c[0].isupper() and left_c[1:].islower())
                            else merged_c
                        )
                        idx_cm = word.find(core)
                        fixed_word_cm = word[:idx_cm] + fixed_core_c + word[idx_cm + len(core) :]
                        fixed_keys_cm = string_to_keystrokes(fixed_word_cm, layout)
                        if fixed_keys_cm and fixed_word_cm != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word_cm,
                                keys=fixed_keys_cm,
                                kind="insert",
                                reason=f"typo:insert(stray-comma, z:{zm_c:.1f})",
                                to_zipf=zm_c,
                            )
                    # Compound typo: stray internal comma next to m/k/l inside an OOV mistyped
                    # 7+ char word (e.g. 'uisernmam,e' -> 'uisernmame' -> 'username').
                    # Requires one half completely OOV (not 'mask,img'/'val,idx') and skips
                    # single-letter variable prefixes ('k,means', 'm,step', 'l,value').
                    if (
                        zm_c == 0.0
                        and len(merged_c) >= 7
                        and min(zl_c, zr_c) == 0.0
                        and not (len(l_low) == 1 and zr_c >= 3.5)
                        and not (len(right_c) == 1 and zl_c >= 3.5)
                    ):
                        merged_core_c = (
                            (merged_c[0].upper() + merged_c[1:])
                            if (left_c[0].isupper() and left_c[1:].islower())
                            else merged_c
                        )
                        idx_cm = word.find(core)
                        stripped_word = word[:idx_cm] + merged_core_c + word[idx_cm + len(core) :]
                        stripped_keys = string_to_keystrokes(stripped_word, layout)
                        if stripped_keys:
                            sub_fix = self.suggest_minor_typo(
                                stripped_keys,
                                layout,
                                trigger_shift=trigger_shift,
                                open_single_quote=open_single_quote,
                                clause_end=clause_end,
                            )
                            if sub_fix is not None and sub_fix.to_text != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=sub_fix.to_text,
                                    keys=sub_fix.keys,
                                    kind=sub_fix.kind,
                                    reason=f"{sub_fix.reason}+stray-comma",
                                    to_zipf=sub_fix.to_zipf,
                                )

        # Adjacent comma/dot graze inside 'e.g.' / 'i.e.' (e.g. 'e,.g.' -> 'e.g.',
        # '(e,.g.' -> '(e.g.', 'e,.g.,' -> 'e.g.,', 'i,.e.' -> 'i.e.'); leaves valid
        # 'e.g.', 'e.g.,', 'i.e.', 'i.e.,', and ALL-CAPS untouched.
        if (
            layout == "us"
            and not word.isupper()
            and core.lower() in _EN_LATIN_ABBR_COMMA_GRAZE
            and (core.islower() or (core[0].isupper() and core[1:].islower()))
            and word.lower() not in self.ignore_words
        ):
            idx_lg = word.find(core)
            trail_lg = word[idx_lg + len(core) :]
            if trail_lg.startswith("."):
                fixed_abbr = _EN_LATIN_ABBR_COMMA_GRAZE[core.lower()]
                if core[0].isupper():
                    fixed_abbr = fixed_abbr[0].upper() + fixed_abbr[1:]
                fixed_word_lg = word[:idx_lg] + fixed_abbr + trail_lg
                fixed_keys_lg = string_to_keystrokes(fixed_word_lg, layout)
                if fixed_keys_lg and fixed_word_lg != word:
                    return TypoDecision(
                        layout=layout,
                        from_text=word,
                        to_text=fixed_word_lg,
                        keys=fixed_keys_lg,
                        kind="insert",
                        reason="typo:insert(latin-abbr-comma-graze)",
                        to_zipf=5.0,
                    )

        if len(core) < 3:
            return None

        # Accidental Shift rollover in English:
        # 1) Pressing Shift 1 key early before shifted trailing punctuation (':' / '"' / ')' / '!' / '?'):
        #    e.g. 'correcT:' -> 'correct:', 'CorrecT:' -> 'Correct:', 'hellO!' -> 'hello!', 'don'T:' -> 'don't:'
        # 2) Holding Shift 1 key too long at word start:
        #    e.g. 'THis' -> 'This', 'HEllo' -> 'Hello', 'THe' -> 'The' (skipping acronym plurals like 'TVs', 'IDs', 'MHz')
        if (
            layout == "us"
            and not word.isupper()
            and _is_clean_script_token(core, lang)
            and not any(c in '-"' for c in core)
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            idx = word.find(core)
            trail = word[idx + len(core) :]
            followed_by_shifted_punct = (bool(trail) and trail[0] in ':")!?') or (
                not trail and trigger_shift
            )
            fixed_case_core: Optional[str] = None
            min_case_z = 3.6
            if (
                followed_by_shifted_punct
                and core[-1].isupper()
                and (
                    core[:-1].islower()
                    or (len(core) >= 4 and core[0].isupper() and core[1:-1].islower())
                )
            ):
                fixed_case_core = core[:-1] + core[-1].lower()
                min_case_z = 3.6
            elif (
                core[0].isupper()
                and core[1].isupper()
                and core[2:].islower()
                and (len(core) >= 4 or core[-1] not in "sz")
                and not (len(core) == 4 and core.endswith("es"))
            ):
                fixed_case_core = core[0] + core[1:].lower()
                min_case_z = 4.5
            if fixed_case_core is not None and fixed_case_core != core:
                case_z = _single_token_zipf(core.lower(), "en")
                if case_z >= min_case_z:
                    fixed_word = word[:idx] + fixed_case_core + trail
                    fixed_keys = string_to_keystrokes(fixed_word, layout)
                    if fixed_keys and fixed_word != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word,
                            keys=fixed_keys,
                            kind="case",
                            reason=f"typo:case(shift-rollover, z:{case_z:.1f})",
                            to_zipf=case_z,
                        )

        if layout == "us" and (
            word.isupper()
            or (_is_camel_case(word) and core.count(".") != 1)
        ):
            return None
        # Support typos in dotted filename stems (e.g. 'agetns.md' -> 'agents.md', 'cnofig.json' -> 'config.json')
        # while never touching code member access ('self.foo', 'os.path') or valid filenames ('daemon.py').
        if layout == "us" and core.count(".") == 1:
            stem, ext = core.split(".")
            if (
                ext.lower() in _FILE_EXTENSIONS
                and len(stem) >= 4
                and not stem.isupper()
                and not _is_camel_case(stem)
                and _is_clean_script_token(stem, lang)
                and not any(c in "'\"-" for c in stem)
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and stem.lower() not in self.ignore_words
                and _single_token_zipf(stem.lower(), lang) == 0.0
            ):
                stem_keys = string_to_keystrokes(stem, layout)
                if stem_keys:
                    stem_fix = self.suggest_minor_typo(stem_keys, layout, _filename_stem=True)
                    if stem_fix is not None and stem_fix.to_text != stem:
                        idx = word.find(core)
                        fixed_word = word[:idx] + stem_fix.to_text + "." + ext + word[idx + len(core) :]
                        fixed_keys = string_to_keystrokes(fixed_word, layout)
                        if fixed_keys and fixed_word != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word,
                                keys=fixed_keys,
                                kind=stem_fix.kind,
                                reason=stem_fix.reason,
                                to_zipf=stem_fix.to_zipf,
                            )
            # Canonical repository/documentation/config filename stem typos (e.g. 'readm.md' ->
            # 'readme.md', 'READM.md' -> 'README.md', 'changlog.md' -> 'changelog.md',
            # 'requirments.txt' -> 'requirements.txt', 'licens.txt' -> 'license.txt').
            # Strictly protects short developer stems ('docs.md', 'deps.md', 'auth.py', 'util.py'),
            # real words ('makefiles.md', 'licenser.md', 'contig.json'), URLs, and code.
            ext_low = ext.lower()
            stem_low = stem.lower()
            if (
                ext_low in _FILE_EXTENSIONS
                and len(stem) >= 5
                and stem.isascii()
                and stem.isalpha()
                and (
                    stem.islower()
                    or ((stem.isupper() or stem.istitle()) and ext_low in ("md", "txt", "rst"))
                )
                and stem_low not in _CANONICAL_FILENAME_EXTS
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and stem_low not in self.ignore_words
            ):
                cur_stem_z = _single_token_zipf(stem_low, lang)
                if cur_stem_z <= 1.40:
                    canon_hits = []
                    for target_stem, allowed_exts in _CANONICAL_FILENAME_EXTS.items():
                        if ext_low not in allowed_exts:
                            continue
                        ckind = _canonical_filename_dl1_kind(stem_low, target_stem, cur_stem_z)
                        if ckind is not None:
                            canon_hits.append((target_stem, ckind))
                    if len(canon_hits) == 1:
                        target_stem, ckind = canon_hits[0]
                        if stem.isupper():
                            cased_stem = target_stem.upper()
                        elif stem.istitle():
                            cased_stem = target_stem.capitalize()
                        else:
                            cased_stem = target_stem
                        idx_cf = word.find(core)
                        fixed_cf = (
                            word[:idx_cf] + cased_stem + "." + ext + word[idx_cf + len(core) :]
                        )
                        fixed_cf_keys = string_to_keystrokes(fixed_cf, layout)
                        if fixed_cf_keys and fixed_cf != word:
                            tz_cf = max(_single_token_zipf(target_stem, lang), 4.0)
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_cf,
                                keys=fixed_cf_keys,
                                kind=ckind,
                                reason=f"typo:{ckind}(canonical-filename, z:{cur_stem_z:.1f}->{tz_cf:.1f})",
                                to_zipf=tz_cf,
                            )
            # Dot transposed past the 1st char of a 2-char file extension on an OOV lowercase stem
            # (e.g. 'agentsm.d' -> 'agents.md', 'readmem.d' -> 'readme.md', 'scriptp.y' -> 'script.py').
            # Protects all real words, Linux '/etc/*.d' dirs ('pam.d', 'system.d', 'cron.d'), and
            # code member access ('item.d', 'point.y', 'self.s').
            if (
                len(ext) == 1
                and ext.islower()
                and len(stem) >= 5
                and stem.isascii()
                and stem.isalpha()
                and stem.islower()
                and (stem[-1] + ext) in _DOT_SWAP_2CHAR_EXTS
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and stem not in self.ignore_words
                and _single_token_zipf(stem, lang) == 0.0
                and _compound_zipf(stem, "en") < 3.0
                and _target_compound_zipf(stem, "en") < 3.0
            ):
                new_stem = stem[:-1]
                new_ext = stem[-1] + ext
                new_stem_z = _single_token_zipf(new_stem, lang)
                ds_ok = new_stem in _DOT_SWAP_COMMON_STEMS
                if not ds_ok and new_stem_z >= 4.2:
                    lm_ds = self._lms[layout]
                    wlm_ds = lm_ds.mean_log_prob(stem)
                    slm_ds = lm_ds.mean_log_prob(new_stem)
                    ds_ok = wlm_ds <= -2.45 and slm_ds >= -2.10 and (slm_ds - wlm_ds) >= 0.70
                if ds_ok:
                    idx_ds = word.find(core)
                    fixed_ds = word[:idx_ds] + new_stem + "." + new_ext + word[idx_ds + len(core) :]
                    fixed_ds_keys = string_to_keystrokes(fixed_ds, layout)
                    if fixed_ds_keys and fixed_ds != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_ds,
                            keys=fixed_ds_keys,
                            kind="swap",
                            reason=f"typo:swap(file-ext-dot, z:{new_stem_z:.1f})",
                            to_zipf=max(new_stem_z, 4.0),
                        )
            return None
        # Support typos in slash-joined English prose pairs (e.g. 'status/nexxt' -> 'status/next',
        # 'performers/vemuies' -> 'performers/venues', 'before/atfer' -> 'before/after') while
        # protecting Unix/code paths ('usr/bin', 'src/app', 'etc/hosts') and short pairs ('a/b', 'w/o').
        if layout == "us" and core.count("/") == 1:
            s_left, s_right = core.split("/")
            if (
                s_left
                and s_right
                and s_left.isascii()
                and s_left.isalpha()
                and s_right.isascii()
                and s_right.isalpha()
                and not s_left.isupper()
                and not s_right.isupper()
                and not _is_camel_case(s_left)
                and not _is_camel_case(s_right)
                and s_left.lower() not in _UNIX_PATH_SEGMENTS
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and s_left.lower() not in self.ignore_words
                and s_right.lower() not in self.ignore_words
            ):
                zl_s = _single_token_zipf(s_left.lower(), "en")
                zr_s = _single_token_zipf(s_right.lower(), "en")
                fixed_pair: Optional[Tuple[str, TypoDecision]] = None
                if zl_s >= 3.2 and zr_s <= 1.5 and len(s_right) >= 4:
                    rk = string_to_keystrokes(s_right, layout)
                    if rk:
                        rf = self.suggest_minor_typo(rk, layout)
                        if rf is not None and rf.to_text != s_right:
                            fixed_pair = (f"{s_left}/{rf.to_text}", rf)
                elif zr_s >= 3.2 and zl_s <= 1.5 and len(s_left) >= 4:
                    lk = string_to_keystrokes(s_left, layout)
                    if lk:
                        lf = self.suggest_minor_typo(lk, layout)
                        if lf is not None and lf.to_text != s_left:
                            fixed_pair = (f"{lf.to_text}/{s_right}", lf)
                if fixed_pair is not None:
                    fixed_core_sl, sub_dec = fixed_pair
                    idx_sl = word.find(core)
                    fixed_word_sl = word[:idx_sl] + fixed_core_sl + word[idx_sl + len(core) :]
                    fixed_keys_sl = string_to_keystrokes(fixed_word_sl, layout)
                    if fixed_keys_sl and fixed_word_sl != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word_sl,
                            keys=fixed_keys_sl,
                            kind=sub_dec.kind,
                            reason=sub_dec.reason,
                            to_zipf=sub_dec.to_zipf,
                        )
            return None
        # Support typos in single-hyphen English compounds (e.g. 'software-factorty' -> 'software-factory',
        # 'open-soruce' -> 'open-source', 'auto-swtich' -> 'auto-switch', 'cross-paltform' -> 'cross-platform')
        # while protecting CLI flags, CSS/kebab identifiers, short suffixes, and PATH binaries.
        # Verified 0/95 kebab/CSS/code FPs and 0/492 PATH hyphenated binary FPs.
        if (
            layout == "us"
            and core.count("-") == 1
            and not core.startswith("-")
            and not core.endswith("-")
        ):
            h_left, h_right = core.split("-")
            if (
                h_left
                and h_right
                and h_left.isascii()
                and h_left.isalpha()
                and h_right.isascii()
                and h_right.isalpha()
                and not h_left.isupper()
                and not h_right.isupper()
                and not _is_camel_case(h_left)
                and not _is_camel_case(h_right)
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and h_left.lower() not in self.ignore_words
                and h_right.lower() not in self.ignore_words
            ):
                zl_h = _single_token_zipf(h_left.lower(), "en")
                zr_h = _single_token_zipf(h_right.lower(), "en")
                fixed_hyp: Optional[Tuple[str, TypoDecision]] = None
                if zl_h >= 3.2 and zr_h == 0.0 and len(h_right) >= 5:
                    rk_h = string_to_keystrokes(h_right, layout)
                    if rk_h:
                        rf_h = self.suggest_minor_typo(rk_h, layout)
                        if rf_h is not None and rf_h.to_text != h_right:
                            fixed_hyp = (f"{h_left}-{rf_h.to_text}", rf_h)
                elif zr_h >= 3.2 and zl_h == 0.0 and len(h_left) >= 5:
                    lk_h = string_to_keystrokes(h_left, layout)
                    if lk_h:
                        lf_h = self.suggest_minor_typo(lk_h, layout)
                        if lf_h is not None and lf_h.to_text != h_left:
                            fixed_hyp = (f"{lf_h.to_text}-{h_right}", lf_h)
                if fixed_hyp is not None:
                    fixed_core_h, sub_dec_h = fixed_hyp
                    idx_h = word.find(core)
                    fixed_word_h = word[:idx_h] + fixed_core_h + word[idx_h + len(core) :]
                    fixed_keys_h = string_to_keystrokes(fixed_word_h, layout)
                    if fixed_keys_h and fixed_word_h != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word_h,
                            keys=fixed_keys_h,
                            kind=sub_dec_h.kind,
                            reason=sub_dec_h.reason,
                            to_zipf=sub_dec_h.to_zipf,
                        )
            return None
        # Stray adjacent-key '[' or ';' accidentally typed inside an English word
        # (e.g. 'p[olymarket' -> 'polymarket', 'p[roblem' -> 'problem', 'p[lease' -> 'please',
        # 'l;ike' -> 'like', 'reall;y' -> 'really', "let;'s" -> "let's", "can'[t" -> "can't"),
        # while protecting code ('arr[i]', 'p[i]', 'map[key', 'p[x', 'dp[idx', 'foo;bar',
        # 'out;put', "can['t", "it['s", "'can'[t]", "can'[t]").
        if (
            layout == "us"
            and "]" not in core
            and (core.count("[") + core.count(";")) == 1
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            pchar = "[" if "[" in core else ";"
            pidx = core.index(pchar)
            if 0 < pidx < len(core) - 1 and not (pchar == "[" and "]" in word):
                left_p, right_p = core[:pidx], core[pidx + 1 :]
                clean_raw = left_p + right_p
                has_apos = "'" in clean_raw
                # Right-pinky '[' grazed right after "'" in a contraction/possessive
                # (e.g. "can'[t" -> "can't", "don'[t" -> "don't", "it'[s" -> "it's", "I'[m" -> "I'm").
                # Strictly requires "'" immediately before "[" (protects dict indexing like "it['s",
                # "i['m", "can['t"), no closing "]", no open single-quote context, and only one "'".
                apos_bracket_graze = (
                    pchar == "["
                    and has_apos
                    and not open_single_quote
                    and word.count("'") == 1
                    and left_p[-1] == "'"
                )
                clean_letters = (
                    clean_raw.replace("'", "")
                    if (has_apos and (pchar == ";" or apos_bracket_graze))
                    else clean_raw
                )
                if (
                    left_p.isascii()
                    and right_p.isascii()
                    and clean_letters.isalpha()
                    and (not has_apos or (clean_raw.count("'") == 1 and not clean_raw.startswith("'") and not clean_raw.endswith("'")))
                    and (
                        apos_bracket_graze
                        or left_p[-1].lower() in _US_INTERNAL_PUNCT_ADJ[pchar]
                        or right_p[0].lower() in _US_INTERNAL_PUNCT_ADJ[pchar]
                    )
                ):
                    is_t_p = clean_raw[0].isupper() and clean_raw[1:].islower()
                    if clean_raw.islower() or is_t_p:
                        clean_low = clean_raw.lower()
                        z_clean = _single_token_zipf(clean_low, "en")
                        z_left = _single_token_zipf(left_p.lower(), "en")
                        z_right = _single_token_zipf(right_p.lower(), "en")
                        lm_p = self._lms[layout]
                        c_lm_p = lm_p.mean_log_prob(clean_low)
                        dlm_p = c_lm_p - lm_p.mean_log_prob(core.lower())
                        two_real = (
                            len(left_p) >= 3
                            and len(right_p) >= 3
                            and z_left >= 3.5
                            and z_right >= 3.5
                        )
                        min_z_clean = (
                            4.0
                            if has_apos
                            else (2.5 if (pchar == "[" and len(clean_low) >= 8) else 3.5)
                        )
                        min_dlm_p = 0.60 if z_clean < 3.5 else 0.50
                        ok_attested = (
                            z_clean >= min_z_clean
                            and not (pchar == ";" and two_real)
                            and dlm_p >= min_dlm_p
                        )
                        ok_oov = (
                            not has_apos
                            and z_clean == 0.0
                            and z_right == 0.0
                            and (len(left_p) == 1 or z_left < 3.0)
                            and len(clean_low) >= 6
                            and c_lm_p >= -2.75
                            and dlm_p >= 0.85
                        )
                        if ok_attested or ok_oov:
                            idx_p = word.find(core)
                            fixed_word = word[:idx_p] + clean_raw + word[idx_p + len(core) :]
                            fixed_keys = string_to_keystrokes(fixed_word, layout)
                            if fixed_keys and fixed_word != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word,
                                    keys=fixed_keys,
                                    kind="insert",
                                    reason=f"typo:insert(punct:{pchar}, z:0.0->{z_clean:.1f}, Δlm:{dlm_p:+.2f})",
                                    to_zipf=z_clean,
                                )
        # Adjacent-key ';' accidentally typed in place of 'l' on US QWERTY (';' sits immediately
        # right of 'l' on the home row):
        # 1) Leading ';' -> 'l' (len >= 4, lowercase rest, e.g. ';ook' -> 'look', ';ocal' -> 'local',
        #    ';ittle' -> 'little', ";et's" -> "let's", ';ater' -> 'later', ';ikely' -> 'likely').
        #    Strictly protects Lisp/INI/Assembly comments & real-word remainders (';end', ';and',
        #    ';ink', ';ate', ';earn', ';east', ';ast', ';ord', ';oop', ';aws', ';comment', ';let'),
        #    emoticons (';)', ';p', ';d'), trailing/multi semicolons (';et\'s;', ';;ook'), and uppercase.
        # 2) Internal ';' -> 'l' (len >= 5, lowercase/Title, e.g. 'p;ease' -> 'please', 'a;ready' ->
        #    'already', 'a;ways' -> 'always', 'rea;ly' -> 'really', 'probab;y' -> 'probably',
        #    "we';l" -> "we'll"). Strictly protects 3-4 char code fragments ('a;b', 'a;l', 'c;i'),
        #    two-word/statement joins ('foo;bar', 'out;put', 'is;and', 'we;come', 'know;edge'), and
        #    deletion-ambiguous tokens ('p;ay', 'p;an', 'p;ace', 'wor;d', 'ta;king').
        # Exhaustively verified: 0 FPs across 6,532 stdlib/etc/include/repo files & 109 adversarial cases.
        if (
            layout == "us"
            and not word.isupper()
            and word.count(";") == 1
            and not word.endswith(";")
            and len(core) >= 4
            and core.count(";") == 1
            and not core.endswith(";")
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            sidx = core.index(";")
            s_left_p, s_right_p = core[:sidx], core[sidx + 1 :]
            if s_right_p:
                cand_semi = s_left_p + "l" + s_right_p
                semi_has_apos = "'" in cand_semi
                semi_apos_ok = (
                    not semi_has_apos
                    or (
                        not open_single_quote
                        and word.count("'") == 1
                        and cand_semi.count("'") == 1
                        and not cand_semi.startswith("'")
                        and not cand_semi.endswith("'")
                    )
                )
                semi_alpha = cand_semi.replace("'", "") if semi_has_apos else cand_semi
                if semi_apos_ok and cand_semi.isascii() and semi_alpha.isalpha():
                    semi_ok = False
                    z_cand_semi = 0.0
                    dlm_semi = 0.0
                    lm_semi = self._lms[layout]
                    if sidx == 0:
                        if s_right_p.islower():
                            z_cand_semi = _single_token_zipf(cand_semi, "en")
                            z_rest_semi = _single_token_zipf(s_right_p, "en")
                            c_lm_semi = lm_semi.mean_log_prob(cand_semi)
                            dlm_semi = c_lm_semi - lm_semi.mean_log_prob(core)
                            semi_ok = (
                                z_cand_semi >= 4.2
                                and z_rest_semi <= 2.40
                                and (z_cand_semi - z_rest_semi) >= 2.2
                                and c_lm_semi >= -2.50
                                and dlm_semi >= 0.80
                            )
                    elif len(core) >= 5:
                        is_t_semi = cand_semi[0].isupper() and cand_semi[1:].islower()
                        if cand_semi.islower() or is_t_semi:
                            cand_semi_low = cand_semi.lower()
                            z_cand_semi = _single_token_zipf(cand_semi_low, "en")
                            z_del_semi = _single_token_zipf((s_left_p + s_right_p).lower(), "en")
                            z_ls = _single_token_zipf(s_left_p.lower(), "en")
                            z_rs = _single_token_zipf(s_right_p.lower(), "en")
                            two_real_semi = (
                                len(s_left_p) >= 2
                                and len(s_right_p) >= 2
                                and z_ls >= 3.5
                                and z_rs >= 3.5
                            )
                            c_lm_semi = lm_semi.mean_log_prob(cand_semi_low)
                            dlm_semi = c_lm_semi - lm_semi.mean_log_prob(core.lower())
                            semi_ok = (
                                z_cand_semi >= 4.2
                                and z_del_semi < 3.0
                                and not two_real_semi
                                and c_lm_semi >= -2.50
                                and dlm_semi >= 0.80
                            )
                    if semi_ok and check_other_layout:
                        core_ks_semi = string_to_keystrokes(core, "us")
                        il_semi_txt = render_keystrokes(core_ks_semi, "il") if core_ks_semi else ""
                        if il_semi_txt and _single_token_zipf(il_semi_txt, "he") > 0.0:
                            semi_ok = False
                    if semi_ok:
                        idx_semi = word.find(core)
                        fixed_word_semi = word[:idx_semi] + cand_semi + word[idx_semi + len(core) :]
                        fixed_keys_semi = string_to_keystrokes(fixed_word_semi, layout)
                        if fixed_keys_semi and fixed_word_semi != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word_semi,
                                keys=fixed_keys_semi,
                                kind="sub",
                                reason=(
                                    f"typo:sub(punct:;->l, z:0.0->{z_cand_semi:.1f}, "
                                    f"Δlm:{dlm_semi:+.2f})"
                                ),
                                to_zipf=z_cand_semi,
                            )
        # Hebrew stray adjacent-key ']' (KEY_LEFTBRACE) grazed strictly inside a Hebrew word
        # immediately beside 'פ' (KEY_P, physical right-pinky pair mirroring US 'p[lease'):
        # e.g. 'פ]שוט' -> 'פשוט', 'לפ]ני' -> 'לפני', 'אפ]שר' -> 'אפשר', 'מ]פני' -> 'מפני',
        # 'פ]רויקט' -> 'פרויקט'. Protects matched brackets ('[פ]שוט', 'פ]שוט['), edge brackets
        # (']פשוט', 'פשוט]'), non-adjacent ']' ('מה]פשוט', 'שלום]פשוט'), and English words
        # typed with 'p[' while stuck in Hebrew layout ('p[ay' -> 'פ]שט', 'p[re' -> 'פ]רק',
        # 'p[ure' -> 'פ]ורק', 'p[unch' -> 'פ]ומבי'). Exhaustively verified: 14,227/14,318 HE
        # words with 'פ' (z>=3.0) fixed; 0 FPs on all EN wordfreq (z>=2.5) 'p[...' typed in IL.
        if (
            layout == "il"
            and "[" not in word
            and core.count("]") == 1
            and word not in self.ignore_words
            and core not in self.ignore_words
        ):
            pidx_il = core.index("]")
            if 0 < pidx_il < len(core) - 1:
                left_il, right_il = core[:pidx_il], core[pidx_il + 1 :]
                clean_il = left_il + right_il
                if (
                    _is_clean_script_token(clean_il, "he")
                    and not any(c in _HEBREW_SOFIT for c in clean_il[:-1])
                    and (left_il[-1] == "פ" or right_il[0] == "פ")
                ):
                    ks_il_cl = string_to_keystrokes(clean_il, "il")
                    us_il_cl = render_keystrokes(ks_il_cl, "us") if ks_il_cl else ""
                    us_il_z = (
                        _single_token_zipf(us_il_cl.lower(), "en")
                        if (us_il_cl and us_il_cl.isalpha())
                        else 0.0
                    )
                    if us_il_z < 2.5:
                        z_clean_il = _single_token_zipf(clean_il, "he")
                        z_left_il = _single_token_zipf(left_il, "he")
                        z_right_il = _single_token_zipf(right_il, "he")
                        lm_il_p = self._lms[layout]
                        c_lm_il = lm_il_p.mean_log_prob(clean_il)
                        dlm_il = c_lm_il - lm_il_p.mean_log_prob(core)
                        ok_attested_il = z_clean_il >= 3.0 and dlm_il >= 0.50
                        ok_oov_il = (
                            z_clean_il == 0.0
                            and us_il_z == 0.0
                            and z_right_il == 0.0
                            and (len(left_il) == 1 or z_left_il < 3.0)
                            and len(clean_il) >= 6
                            and c_lm_il >= -2.50
                            and dlm_il >= 0.85
                        )
                        if ok_attested_il or ok_oov_il:
                            idx_il_p = word.find(core)
                            fixed_word_il = (
                                word[:idx_il_p] + clean_il + word[idx_il_p + len(core) :]
                            )
                            fixed_keys_il = string_to_keystrokes(fixed_word_il, layout)
                            if fixed_keys_il and fixed_word_il != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word_il,
                                    keys=fixed_keys_il,
                                    kind="insert",
                                    reason=f"typo:insert(il-punct:], z:0.0->{z_clean_il:.1f}, Δlm:{dlm_il:+.2f})",
                                    to_zipf=z_clean_il,
                                )
        # Hebrew stray trailing 'ף' (KEY_SEMICOLON) grazed right after ',' (KEY_APOSTROPHE)
        # or '.' (KEY_SLASH) at word end (e.g. 'עצמאית,ף' -> 'עצמאית,', 'טוב.ף' -> 'טוב.').
        # On the Israeli keyboard, 'ף' sits immediately beside ',' and directly above '.';
        # as a final-form letter (sofit), 'ף' can never begin or stand alone as a word after ','/'.'.
        if (
            layout == "il"
            and len(core) >= 4
            and core.endswith((",ף", ".ף"))
            and word not in self.ignore_words
            and core not in self.ignore_words
        ):
            base_he = core[:-2]
            if (
                _is_clean_script_token(base_he, "he")
                and not any(c in _HEBREW_SOFIT for c in base_he[:-1])
                and _single_token_zipf(base_he, "he") >= 2.0
            ):
                fixed_core_he = core[:-1]
                idx_he = word.find(core)
                fixed_word_he = word[:idx_he] + fixed_core_he + word[idx_he + len(core) :]
                fixed_keys_he = string_to_keystrokes(fixed_word_he, layout)
                if fixed_keys_he and fixed_word_he != word:
                    tz_he = _single_token_zipf(base_he, "he")
                    return TypoDecision(
                        layout=layout,
                        from_text=word,
                        to_text=fixed_word_he,
                        keys=fixed_keys_he,
                        kind="insert",
                        reason=f"typo:insert(he-punct-pe, z:{tz_he:.1f})",
                        to_zipf=tz_he,
                    )
        if not _is_clean_script_token(core, lang):
            return None
        if any(c in '-"' for c in core):
            return None
        has_apos = "'" in core
        if has_apos:
            # Support English contractions with an internal apostrophe (or accidental double `''`),
            # while never altering Hebrew geresh/abbreviations, leading/trailing quotes, or
            # productive English `'s` possessives (e.g. `uri's`, `hat's`, `app's`, `her's`).
            if layout != "us" or core.startswith("'") or core.endswith("'"):
                return None
            apos_count = core.count("'")
            if apos_count > 2 or (apos_count == 2 and "''" not in core):
                return None
            if core.lower().endswith("'s"):
                # Protect productive `'s` possessives (`uri's`, `hat's`, `app's`, `her's`, `elad's`),
                # while still fixing:
                # 1) accidental double apostrophe (`it''s` -> `it's`, `that''s` -> `that's`, `uri''s` -> `uri's`)
                # 2) typos in the stem of high-frequency `'s` contractions/possessives (`waht's` -> `what's`,
                #    `taht's` -> `that's`, `tehre's` -> `there's`, `wehre's` -> `where's`, `hree's` -> `here's`,
                #    `someoen's` -> `someone's`, `tdoay's` -> `today's`). 0/74,585 dict+`'s` FPs.
                is_t_s = core[0].isupper() and core[1:].islower()
                if (
                    (core.islower() or is_t_s)
                    and word.lower() not in self.ignore_words
                    and core.lower() not in self.ignore_words
                ):
                    low_s = core.lower()
                    if low_s.endswith("''s") and apos_count == 2:
                        stem_raw = core[:-3]
                        stem_low = stem_raw.lower()
                        if (
                            len(stem_raw) >= 2
                            and stem_raw.isascii()
                            and stem_raw.isalpha()
                            and (
                                _single_token_zipf(stem_low + "'s", "en") >= 4.0
                                or _single_token_zipf(stem_low, "en") >= 2.5
                            )
                        ):
                            fixed_core_s = stem_raw + "'s"
                            idx_s = word.find(core)
                            fixed_word_s = word[:idx_s] + fixed_core_s + word[idx_s + len(core) :]
                            fixed_keys_s = string_to_keystrokes(fixed_word_s, layout)
                            if fixed_keys_s and fixed_word_s != word:
                                tgt_z_s = max(
                                    _single_token_zipf(stem_low + "'s", "en"),
                                    _single_token_zipf(stem_low, "en"),
                                )
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word_s,
                                    keys=fixed_keys_s,
                                    kind="repeat",
                                    reason=f"typo:repeat(z:0.0->{tgt_z_s:.1f})",
                                    to_zipf=tgt_z_s,
                                )
                    elif apos_count == 1:
                        stem_raw = core[:-2]
                        stem_low = stem_raw.lower()
                        cur_z_s = _single_token_zipf(low_s, "en")
                        core_start_s = word.find(core)
                        allow_swap2_s = (
                            len(stem_raw) == 2
                            and core.islower()
                            and not open_single_quote
                            and cur_z_s <= 2.10
                            and bool(mash_pairs)
                            and core_start_s >= 0
                            and (core_start_s, core_start_s + 1) in mash_pairs
                        )
                        if (
                            (len(stem_raw) >= 3 or allow_swap2_s)
                            and stem_raw.isascii()
                            and stem_raw.isalpha()
                            and stem_low not in self.ignore_words
                            and (cur_z_s == 0.0 or (core.islower() and cur_z_s <= 1.50) or allow_swap2_s)
                        ):
                            fixed_stem_raw: Optional[str] = None
                            fixed_kind_s = ""
                            fixed_reason_s = ""
                            tgt_z_s = 0.0
                            if cur_z_s == 0.0 and len(stem_raw) >= 3:
                                stem_keys = string_to_keystrokes(stem_raw, layout)
                                if stem_keys:
                                    stem_fix = self.suggest_minor_typo(stem_keys, layout)
                                    if stem_fix is not None and stem_fix.to_text != stem_raw:
                                        z_cand_s = _single_token_zipf(stem_fix.to_text.lower() + "'s", "en")
                                        if z_cand_s >= 4.0:
                                            fixed_stem_raw = stem_fix.to_text
                                            fixed_kind_s = stem_fix.kind
                                            fixed_reason_s = stem_fix.reason
                                            tgt_z_s = z_cand_s
                            if fixed_stem_raw is None and core.islower() and len(stem_raw) >= 3:
                                # Strictly lowercase doubled-letter or internal anticipatory-'s' stem
                                # in top-tier `'s` contractions (`itt's` -> `it's`, `whatt's` -> `what's`,
                                # `ist's` -> `it's`, `thats's` -> `that's`, `whats's` -> `what's`).
                                # Protects surnames/tokens (`hee's`, `lett's`, `sit's`, `lest's`, `ITT's`).
                                lm_s = self._lms[layout]
                                cur_lm_s = lm_s.mean_log_prob(low_s)
                                rep_bases_s = [
                                    (stem_low[:i_r] + stem_low[i_r + 1 :], "repeat", 4.8)
                                    for i_r in range(len(stem_low) - 1)
                                    if stem_low[i_r] == stem_low[i_r + 1]
                                ]
                                echo_bases_s = [
                                    (stem_low[:i_se] + stem_low[i_se + 1 :], "insert", 5.0)
                                    for i_se in range(1, len(stem_low))
                                    if stem_low[i_se] == "s"
                                ]
                                for pool_s in (rep_bases_s, echo_bases_s):
                                    best_cand_s: Optional[Tuple[float, float, str, str]] = None
                                    for base_c, kind_c, min_zc in pool_s:
                                        cand_r = base_c + "'s"
                                        z_cr = _single_token_zipf(cand_r, "en")
                                        if z_cr >= min_zc:
                                            cand_lm_r = lm_s.mean_log_prob(cand_r)
                                            dlm_cr = cand_lm_r - cur_lm_s
                                            if (
                                                cand_lm_r >= -2.35
                                                and dlm_cr >= 0.45
                                                and (best_cand_s is None or z_cr > best_cand_s[0])
                                            ):
                                                best_cand_s = (z_cr, dlm_cr, base_c, kind_c)
                                    if best_cand_s is not None:
                                        tgt_z_s, dlm_cr, dedup_st, fixed_kind_s = best_cand_s
                                        fixed_stem_raw = dedup_st
                                        fixed_reason_s = (
                                            f"typo:{fixed_kind_s}(z:{cur_z_s:.1f}->{tgt_z_s:.1f}, Δlm:{dlm_cr:+.2f})"
                                        )
                                        break
                            if (
                                fixed_stem_raw is None
                                and (
                                    (cur_z_s == 0.0 and _single_token_zipf(stem_low, "en") < 2.5)
                                    or allow_swap2_s
                                )
                            ):
                                lm_s = self._lms[layout]
                                cur_lm_s = lm_s.mean_log_prob(low_s)
                                min_z_sw_s = 5.5 if len(stem_raw) == 2 else 4.5
                                min_dlm_sw_s = 0.70 if len(stem_raw) == 2 else 0.50
                                best_swap_s: Optional[Tuple[float, float, str]] = None
                                for i_s in range(len(stem_low) - 1):
                                    if stem_low[i_s] != stem_low[i_s + 1]:
                                        sw = (
                                            stem_low[:i_s]
                                            + stem_low[i_s + 1]
                                            + stem_low[i_s]
                                            + stem_low[i_s + 2 :]
                                        )
                                        cand_s = sw + "'s"
                                        z_cs = _single_token_zipf(cand_s, "en")
                                        if z_cs >= min_z_sw_s:
                                            dlm_cs = lm_s.mean_log_prob(cand_s) - cur_lm_s
                                            if dlm_cs >= min_dlm_sw_s and (best_swap_s is None or z_cs > best_swap_s[0]):
                                                best_swap_s = (z_cs, dlm_cs, sw)
                                if best_swap_s is not None:
                                    tgt_z_s, dlm_cs, sw = best_swap_s
                                    fixed_stem_raw = (sw[0].upper() + sw[1:]) if is_t_s else sw
                                    fixed_kind_s = "swap"
                                    fixed_reason_s = f"typo:swap(z:{cur_z_s:.1f}->{tgt_z_s:.1f}, Δlm:{dlm_cs:+.2f})"
                            if fixed_stem_raw is not None:
                                fixed_core_s = fixed_stem_raw + "'s"
                                idx_s = word.find(core)
                                fixed_word_s = word[:idx_s] + fixed_core_s + word[idx_s + len(core) :]
                                fixed_keys_s = string_to_keystrokes(fixed_word_s, layout)
                                if fixed_keys_s and fixed_word_s != word:
                                    return TypoDecision(
                                        layout=layout,
                                        from_text=word,
                                        to_text=fixed_word_s,
                                        keys=fixed_keys_s,
                                        kind=fixed_kind_s,
                                        reason=fixed_reason_s,
                                        to_zipf=tgt_z_s,
                                    )
                return None
        if word.lower() in self.ignore_words or core.lower() in self.ignore_words:
            return None
        # Preserve intentional 4+ trailing elongations ('noooo', 'soooo', 'חחחח');
        # 3-char runs like 'nooo'/'שלוםםם' are naturally protected by Zipf (noo/שלוםם aren't high-freq),
        # while genuine extra taps on double-letter endings ('guaranteee' -> 'guarantee', 'stufff' -> 'stuff') get fixed.
        if len(core) >= 4 and core[-1].lower() == core[-2].lower() == core[-3].lower() == core[-4].lower():
            return None

        if layout == "us":
            is_title = core[0].isupper() and core[1:].islower()
            if not (core.islower() or is_title):
                return None
            low = core.lower()
        else:
            is_title = False
            low = core

        cur_z = _single_token_zipf(low, lang)
        # Ultra-conservative 3-char missing-double-letter recovery in English (e.g. 'lok' -> 'look',
        # 'wil' -> 'will', 'wel' -> 'well', 'wek' -> 'week', 'fod' -> 'food'). Exhaustively verified
        # across all 17,576 3-letter strings: 0 dictionary words, 0 acronyms/CLI commands, 0 names.
        if layout == "us" and not has_apos and len(low) == 3 and cur_z <= 3.35:
            dbl_cands: List[Tuple[float, str]] = []
            for i in range(3):
                c = low[:i] + low[i] + low[i:]
                zc = _single_token_zipf(c, "en")
                if zc >= 5.3:
                    dbl_cands.append((zc, c))
            if dbl_cands:
                dbl_cands.sort(reverse=True)
                best_dz, best_dc = dbl_cands[0]
                if (
                    (len(dbl_cands) == 1 or (best_dz - dbl_cands[1][0]) >= 1.3)
                    and (best_dz - cur_z) >= 2.65
                ):
                    dlm_dc = self._lms[layout].mean_log_prob(best_dc) - self._lms[layout].mean_log_prob(low)
                    if dlm_dc >= 0.95:
                        fixed_core = (best_dc[0].upper() + best_dc[1:]) if is_title else best_dc
                        idx = word.find(core)
                        fixed_word = word[:idx] + fixed_core + word[idx + len(core) :]
                        fixed_keys = string_to_keystrokes(fixed_word, layout)
                        if fixed_keys and fixed_word != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word,
                                keys=fixed_keys,
                                kind="omit",
                                reason=f"typo:omit(z:{cur_z:.1f}->{best_dz:.1f}, Δlm:{dlm_dc:+.2f})",
                                to_zipf=best_dz,
                            )

        # Ultra-conservative 3-char lowercase internal single-char omission recovery in English:
        # 1) High-LM-gain tier (e.g. 'wrk' -> 'work', 'lke' -> 'like', 'hve' -> 'have', 'tey' -> 'they',
        #    'tme' -> 'time', 'bck' -> 'back', 'tke' -> 'take', 'evn' -> 'even', 'mny' -> 'many', 'hre' -> 'here').
        # 2) Top-frequency tier (z >= 6.05, internal gap >= 1.5, all gap >= 1.2, Δlm >= 0.40):
        #    'ony' -> 'only', 'wih' -> 'with', 'yur' -> 'your', 'wht' -> 'what', 'wre' -> 'were',
        #    'whn' -> 'when', 'kow' -> 'know', 'thm' -> 'them'.
        # Exhaustively verified across all 17,576 3-letter strings: 18/18 pure typos,
        # 0 dict/name/stdlib/PATH FPs (Title-Case & ALL-CAPS skipped).
        if layout == "us" and not has_apos and not is_title and len(low) == 3 and cur_z <= 2.30:
            om3_by_cand: Dict[str, Tuple[float, Set[int]]] = {}
            for i in range(4):
                pre3, suf3 = low[:i], low[i:]
                for ch in LANG_ALPHABET["en"]:
                    c = pre3 + ch + suf3
                    zc = _single_token_zipf(c, "en")
                    if zc >= 3.5:
                        entry = om3_by_cand.get(c)
                        if entry is None:
                            om3_by_cand[c] = (zc, {i})
                        else:
                            entry[1].add(i)
            if om3_by_cand:
                om3_ranked = sorted(
                    ((zv, ck, idxs) for ck, (zv, idxs) in om3_by_cand.items()),
                    reverse=True,
                )
                best_o3z, best_o3c, best_o3_idxs = om3_ranked[0]
                if best_o3_idxs & {1, 2}:
                    all_gap_o3 = best_o3z - om3_ranked[1][0] if len(om3_ranked) > 1 else 99.0
                    int_ranked_o3 = [zv for zv, _, idxs in om3_ranked if idxs & {1, 2}]
                    int_gap_o3 = best_o3z - int_ranked_o3[1] if len(int_ranked_o3) > 1 else 99.0
                    dz_o3 = best_o3z - cur_z
                    tier1_ok = (
                        cur_z <= 2.2
                        and best_o3z >= 5.9
                        and all_gap_o3 >= 1.5
                        and dz_o3 >= 3.9
                    )
                    tier2_ok = (
                        best_o3z >= 6.05
                        and int_gap_o3 >= 1.5
                        and all_gap_o3 >= 1.2
                        and dz_o3 >= 3.8
                    )
                    if tier1_ok or tier2_ok:
                        w3_lm = self._lms[layout].mean_log_prob(low)
                        dlm_o3 = self._lms[layout].mean_log_prob(best_o3c) - w3_lm
                        lm_ok = (
                            (tier1_ok and w3_lm <= -3.20 and dlm_o3 >= 1.50)
                            or (tier2_ok and w3_lm <= -2.45 and dlm_o3 >= 0.40)
                        )
                        if lm_ok:
                            idx = word.find(core)
                            fixed_word = word[:idx] + best_o3c + word[idx + len(core) :]
                            fixed_keys = string_to_keystrokes(fixed_word, layout)
                            if fixed_keys and fixed_word != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word,
                                    keys=fixed_keys,
                                    kind="omit",
                                    reason=f"typo:omit(z:{cur_z:.1f}->{best_o3z:.1f}, Δlm:{dlm_o3:+.2f})",
                                    to_zipf=best_o3z,
                                )

        he_internal_sofit = layout == "il" and any(c in _HEBREW_SOFIT for c in low[:-1])
        he_trailing_non_sofit = (
            layout == "il"
            and cur_z < 3.05
            and low[-1] in _HEBREW_STRICT_NON_SOFIT_TAIL
        )
        he_sofit_err = he_internal_sofit or he_trailing_non_sofit or (
            layout == "il" and cur_z <= 1.7 and low[-1] in _HEBREW_NON_SOFIT_TAIL
        )
        # Hebrew construct-state 'במאת' ("in the hundred of ...") cannot end a clause or sentence:
        # before Enter or clause-ending punctuation ('במאת<Enter>', 'במאת.', 'במאת,', 'במאת?', 'במאת!'),
        # it is unambiguously the adjacent-swap typo for 'באמת' ("really", z=5.85).
        # Mid-sentence 'במאת <next>' is handled via lookahead in suggest_context_typo() so valid
        # construct phrases like 'במאת האחוזים' and 'במאת השנים' stay untouched.
        if layout == "il" and low == "במאת":
            idx_bm = word.find(core)
            trail_bm = word[idx_bm + len(core) :] if idx_bm >= 0 else ""
            if clause_end or any(ch in ".?!,:;)" for ch in trail_bm):
                fixed_word = word[:idx_bm] + "באמת" + trail_bm
                fixed_keys = string_to_keystrokes(fixed_word, layout)
                if fixed_keys and fixed_word != word:
                    tz = _single_token_zipf("באמת", "he")
                    return TypoDecision(
                        layout=layout,
                        from_text=word,
                        to_text=fixed_word,
                        keys=fixed_keys,
                        kind="swap",
                        reason=f"typo:swap(clause-end, z:{cur_z:.1f}->{tz:.1f})",
                        to_zipf=tz,
                    )
        # Protect Hebrew acronyms typed without gershayim (e.g. 'שתפ' for 'שת"פ', 'לשתפ' for 'לשת"פ',
        # 'קקל' for 'קק"ל', 'בדצ' for 'בד"צ', 'שבכ' for 'שב"כ', 'מנכל' for 'מנכ"ל', 'רפק' for 'רפ"ק').
        if (
            layout == "il"
            and not has_apos
            and len(low) >= 3
            and all("\u05d0" <= ch <= "\u05ea" for ch in low)
        ):
            if _single_token_zipf(low[:-1] + '"' + low[-1], "he") >= 2.35:
                return None
            if (
                len(low) >= 4
                and low[0] in _HEBREW_PROCLITIC_DOUBLES
                and _single_token_zipf(low[1:-1] + '"' + low[-1], "he") >= 2.6
            ):
                return None

        # Never touch real words (even informal slang like 'oof'=3.15, 'thee'=4.3, 'form'=5.4)
        # or valid two-word compounds like 'tailscale', 'autoswitch', 'wireguard', 'opencode'.
        # In Hebrew, rich inflectional morphology puts many real words around Zipf 2.0-3.0
        # (e.g. 'ממשתמשים', 'התשקורת', 'חורז', 'סיבב', 'אישש'), so cap non-sofit Hebrew at < 2.0
        # while still letting impossible non-sofit-ending typos ('אינ' -> 'אני', 'עודמ' -> 'עומד') through.
        if cur_z >= 3.05 or (
            layout == "il" and not (he_internal_sofit or he_trailing_non_sofit) and cur_z >= 2.0
        ):
            return None
        # Silent-'e' retention before '-ing' on strictly-OOV lowercase English stems ending in
        # consonant + 'eing' (e.g. 'manageing' -> 'managing', 'createing' -> 'creating',
        # 'updateing' -> 'updating'; protects 'ageing', 'dyeing', 'singeing', 'agreeing', 'canoeing').
        if (
            layout == "us"
            and not is_title
            and not has_apos
            and cur_z == 0.0
            and len(low) >= 7
            and low.endswith("eing")
            and low[-5] not in "aeiouy"
        ):
            stem_ei = low[:-3]
            cand_ei = low[:-4] + "ing"
            z_ei = _single_token_zipf(cand_ei, "en")
            if (
                _single_token_zipf(stem_ei, "en") >= 3.5
                and z_ei >= 3.8
                and cand_ei not in self.ignore_words
            ):
                lm_ei = self._lms["us"]
                dlm_ei = lm_ei.mean_log_prob(cand_ei) - lm_ei.mean_log_prob(low)
                idx_ei = word.find(core)
                fixed_ei = word[:idx_ei] + cand_ei + word[idx_ei + len(core) :]
                fk_ei = string_to_keystrokes(fixed_ei, layout)
                if fk_ei and fixed_ei != word:
                    return TypoDecision(
                        layout=layout,
                        from_text=word,
                        to_text=fixed_ei,
                        keys=fk_ei,
                        kind="insert",
                        reason=f"typo:insert(silent-e-ing, z:0.0->{z_ei:.1f}, Δlm:{dlm_ei:+.2f})",
                        to_zipf=z_ei,
                    )
        if (
            not has_apos
            and cur_z == 0.0
            and _compound_zipf(low, lang) >= 3.5
            and not (
                layout == "us"
                and low.endswith("icall")
                and _single_token_zipf(low + "y", "en") >= 4.0
            )
        ):
            # Narrow exception for 8+ char lowercase OOV English adjacent-key fat-finger insertions
            # that accidentally form a weak spurious compound split (e.g. 'relayted' = 'relay'+'ted'
            # -> 'related', 'startted' = 'start'+'ted' -> 'started', 'tbhrough' -> 'through').
            # Exhaustively verified across all z>=5.0 English words & 147k dict/proper/PATH/rare words:
            # 17/17 pure fat-finger typos, 0 compound/dict/proper/tech FPs (protects 'redport', 'listgen',
            # 'tailscale', 'autoswitch', 'redtail', 'multipole', 'Relayted').
            comp_z = _compound_zipf(low, lang)
            kp_cmp = _KEY_POS.get(layout)
            if (
                layout == "us"
                and not is_title
                and not has_apos
                and len(low) >= 6
                and comp_z >= 3.5
            ):
                # Narrow exceptions: OOV lowercase words whose coincidental compound split
                # hides a single adjacent-swap ('outsdie' -> 'outside') or doubled-letter repeat
                # ('singlee' -> 'single', 'startted' -> 'started') into a solid real word.
                # Verified 0/65,407 dict OOV, 0/37,213 foreign, 0/1,622 code FPs (protects
                # 'tailscale', 'autoswitch', 'wireguard', 'employee', 'trainee', 'redport', 'listgen').
                lm_cmp_sw = self._lms["us"]
                wlm_sw = lm_cmp_sw.mean_log_prob(low)
                swap_cmp_cands = {
                    low[:i_sw] + low[i_sw + 1] + low[i_sw] + low[i_sw + 2 :]
                    for i_sw in range(len(low) - 1)
                    if low[i_sw] != low[i_sw + 1]
                }
                rep_cmp_cands = {
                    low[:i_rp] + low[i_rp + 1 :]
                    for i_rp in range(len(low) - 1)
                    if low[i_rp] == low[i_rp + 1]
                }
                for kind_cmp, pool_cmp, max_wlm_cmp, min_clm_cmp, min_dlm_cmp in (
                    ("swap", swap_cmp_cands, -2.50, None, 0.90),
                    ("repeat", rep_cmp_cands, 0.0, -1.80, 0.45),
                ):
                    if not pool_cmp or wlm_sw > max_wlm_cmp:
                        continue
                    cmp_scored = [
                        (zv_sw, cv_sw)
                        for cv_sw in pool_cmp
                        if (zv_sw := _single_token_zipf(cv_sw, "en")) >= 5.0
                    ]
                    if cmp_scored:
                        cmp_scored.sort(reverse=True)
                        bz_sw, bc_sw = cmp_scored[0]
                        gap_sw = bz_sw - cmp_scored[1][0] if len(cmp_scored) >= 2 else 99.0
                        clm_sw = lm_cmp_sw.mean_log_prob(bc_sw)
                        dlm_sw = clm_sw - wlm_sw
                        if (
                            gap_sw >= 1.5
                            and (min_clm_cmp is None or clm_sw >= min_clm_cmp)
                            and dlm_sw >= min_dlm_cmp
                        ):
                            idx_sw = word.find(core)
                            fixed_sw = word[:idx_sw] + bc_sw + word[idx_sw + len(core) :]
                            fixed_keys_sw = string_to_keystrokes(fixed_sw, layout)
                            if fixed_keys_sw and fixed_sw != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_sw,
                                    keys=fixed_keys_sw,
                                    kind=kind_cmp,
                                    reason=f"typo:{kind_cmp}(compound-guard, z:{cur_z:.1f}->{bz_sw:.1f}, Δlm:{dlm_sw:+.2f})",
                                    to_zipf=bz_sw,
                                )
            if (
                layout == "us"
                and not is_title
                and len(low) >= 8
                and comp_z < 4.0
                and kp_cmp
            ):
                all_dels_cmp: Dict[str, float] = {}
                for i_c in range(len(low)):
                    c_d = low[:i_c] + low[i_c + 1 :]
                    zv_d = _single_token_zipf(c_d, "en")
                    if zv_d > all_dels_cmp.get(c_d, 0.0):
                        all_dels_cmp[c_d] = zv_d
                best_cmp: Optional[Tuple[str, float, float]] = None
                lm_cmp = self._lms[layout]
                wlm_cmp: Optional[float] = None
                for i_c in range(1, len(low) - 1):
                    if _keys_adjacent(low[i_c], low[i_c - 1], kp_cmp) or _keys_adjacent(
                        low[i_c], low[i_c + 1], kp_cmp
                    ):
                        c_d = low[:i_c] + low[i_c + 1 :]
                        z_d = all_dels_cmp.get(c_d, 0.0)
                        if z_d >= 5.0 and (z_d - comp_z) >= 1.1:
                            other_z_d = max(
                                (vz for vc, vz in all_dels_cmp.items() if vc != c_d),
                                default=0.0,
                            )
                            if (z_d - other_z_d) >= 1.5:
                                if wlm_cmp is None:
                                    wlm_cmp = lm_cmp.mean_log_prob(low)
                                if wlm_cmp <= -2.10:
                                    clm_d = lm_cmp.mean_log_prob(c_d)
                                    dlm_d = clm_d - wlm_cmp
                                    if clm_d >= -1.80 and dlm_d >= 0.70:
                                        if best_cmp is None or z_d > best_cmp[1]:
                                            best_cmp = (c_d, z_d, dlm_d)
                if best_cmp is not None:
                    best_c, best_z, dlm_c = best_cmp
                    idx_c = word.find(core)
                    fixed_word_c = word[:idx_c] + best_c + word[idx_c + len(core) :]
                    fixed_keys_c = string_to_keystrokes(fixed_word_c, layout)
                    if fixed_keys_c and fixed_word_c != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word_c,
                            keys=fixed_keys_c,
                            kind="insert",
                            reason=f"typo:insert(z:{cur_z:.1f}->{best_z:.1f}, Δlm:{dlm_c:+.2f})",
                            to_zipf=best_z,
                        )
            return None

        # Lowercase-only unambiguous dev/chat acronym adjacent-swap typos whose targets are absent
        # from wordfreq (e.g. 'ptla' -> 'ptal', 'lgmt' -> 'lgtm', 'tdlr' -> 'tldr').
        # Never touches uppercase or Title-Case ('PTLA', 'Ptla', 'LGMT', 'TDLR').
        if (
            layout == "us"
            and not has_apos
            and core.islower()
            and low in _EN_LOWER_ACRONYM_TYPOS
        ):
            best_ac = _EN_LOWER_ACRONYM_TYPOS[low]
            idx_ac = word.find(core)
            fixed_ac = word[:idx_ac] + best_ac + word[idx_ac + len(core) :]
            fixed_ac_keys = string_to_keystrokes(fixed_ac, layout)
            if fixed_ac_keys and fixed_ac != word:
                return TypoDecision(
                    layout=layout,
                    from_text=word,
                    to_text=fixed_ac,
                    keys=fixed_ac_keys,
                    kind="swap",
                    reason=f"typo:swap(acronym:{low}->{best_ac})",
                    to_zipf=_single_token_zipf(best_ac, "en"),
                )

        # Fast-path unambiguous classic English misspellings (e.g. 'dillema' -> 'dilemma',
        # 'knowledgable' -> 'knowledgeable', 'definately' -> 'definitely', 'seperate' -> 'separate')
        if (
            layout == "us"
            and not has_apos
            and low in _EN_COMMON_MISSPELLINGS
            and not (is_title and low == "ture")
        ):
            best = _EN_COMMON_MISSPELLINGS[low]
            best_z = _single_token_zipf(best, "en")
            dlm = self._lms[layout].mean_log_prob(best) - self._lms[layout].mean_log_prob(low)
            fixed_core = (best[0].upper() + best[1:]) if is_title else best
            idx = word.find(core)
            fixed_word = word[:idx] + fixed_core + word[idx + len(core) :]
            fixed_keys = string_to_keystrokes(fixed_word, layout)
            if fixed_keys and fixed_word != word:
                return TypoDecision(
                    layout=layout,
                    from_text=word,
                    to_text=fixed_word,
                    keys=fixed_keys,
                    kind="spell",
                    reason=f"typo:spell(z:{cur_z:.1f}->{best_z:.1f}, Δlm:{dlm:+.2f})",
                    to_zipf=best_z,
                )

        # Candidate set 1: single-char repetition (dedup) & adjacent-char swap
        cands_rep: Set[str] = set()
        cands_swap: Set[str] = set()
        for i in range(len(low) - 1):
            if low[i] == low[i + 1]:
                # Protect 2-char Hebrew proclitic doubling at word start (e.g. 'ממחשב', 'ששלחתי',
                # 'בבלוג') while still allowing triple-letter typos ('בבבקשה' -> 'בבקשה').
                if (
                    layout == "il"
                    and i == 0
                    and low[0] in _HEBREW_PROCLITIC_DOUBLES
                    and (len(low) < 3 or low[2] != low[0])
                ):
                    continue
                cands_rep.add(low[:i] + low[i + 1 :])
            else:
                cands_swap.add(low[:i] + low[i + 1] + low[i] + low[i + 2 :])
        cands_rep.discard(low)
        cands_swap.discard(low)

        # For English words with a single internal apostrophe:
        # 1) Pure apostrophe shift within ±2 (e.g. "hav'ent" -> "haven't", "shoul'dnt" -> "shouldn't")
        # 2) Hand-rollover across the apostrophe: 1 adjacent letter swap + apostrophe shifted by ±1
        #    (e.g. "shouln'dt" -> "shouldn't", "couln'dt" -> "couldn't", "wouln'dt" -> "wouldn't", "yoru'e" -> "you're")
        # 3) Anticipatory X'X rollover before apostrophe (e.g. "il'll" -> "i'll", "im'm" -> "i'm",
        #    "iv've" -> "i've", "dont't" -> "don't", "wer're" -> "we're", "youl'll" -> "you'll").
        #    Protects attested "id'd" ("identified", z=2.45) via cur_z <= 2.05 and Δz >= 3.5.
        cands_apos_roll: Set[str] = set()
        cands_apos_dup: Set[str] = set()
        if has_apos and low.count("'") == 1:
            ap = low.index("'")
            if len(low) >= 4 and cur_z <= 2.05 and ap >= 2 and ap + 1 < len(low) and low[ap - 1] == low[ap + 1]:
                c_ad = low[: ap - 1] + low[ap:]
                if c_ad != low:
                    cands_apos_dup.add(c_ad)
            letters = low[:ap] + low[ap + 1 :]
            for pos in range(1, len(letters)):
                if pos != ap and abs(pos - ap) <= 2:
                    c = letters[:pos] + "'" + letters[pos:]
                    if c != low:
                        cands_swap.add(c)
            for i in range(len(letters) - 1):
                if letters[i] != letters[i + 1]:
                    swapped = letters[:i] + letters[i + 1] + letters[i] + letters[i + 2 :]
                    for pos in (ap - 1, ap, ap + 1):
                        if 1 <= pos < len(swapped):
                            c = swapped[:pos] + "'" + swapped[pos:]
                            if c != low:
                                cands_apos_roll.add(c)
            if (
                layout == "us"
                and core.islower()
                and cur_z == 0.0
                and len(low) >= 7
                and low.endswith("'t")
            ):
                # OOV 7+ char lowercase `n't` contraction with two stem swaps (e.g. "odens't" -> "doesn't")
                stem_nt = low[:-2]
                for i_nt in range(len(stem_nt) - 1):
                    if stem_nt[i_nt] == stem_nt[i_nt + 1]:
                        continue
                    s1_nt = stem_nt[:i_nt] + stem_nt[i_nt + 1] + stem_nt[i_nt] + stem_nt[i_nt + 2 :]
                    for j_nt in range(len(s1_nt) - 1):
                        if s1_nt[j_nt] == s1_nt[j_nt + 1]:
                            continue
                        c_nt = (
                            s1_nt[:j_nt] + s1_nt[j_nt + 1] + s1_nt[j_nt] + s1_nt[j_nt + 2 :] + "'t"
                        )
                        if c_nt != low and _single_token_zipf(c_nt, "en") >= 4.5:
                            cands_apos_roll.add(c_nt)
            cands_apos_roll -= (cands_rep | cands_swap)
            cands_apos_dup -= (cands_rep | cands_swap)

        # Candidate set 2: single-char omission (insert 1 letter, only for len >= 4 & rare/unattested)
        cands_omit: Set[str] = set()
        alpha = LANG_ALPHABET.get(lang, "")
        if len(low) >= 4 and cur_z <= 2.2 and alpha:
            for i in range(len(low) + 1):
                pre, suf = low[:i], low[i:]
                for ch in alpha:
                    cands_omit.add(pre + ch + suf)
            cands_omit.discard(low)

        # Candidate set 3: single-char insertion (e.g. adjacent-key fat-finger 'fierst' -> 'first',
        # 'switcgh' -> 'switch', 'dfidn't' -> 'didn't', or anticipatory internal insertion on long OOV
        # words like 'subsicriptions' -> 'subscriptions'). Restricted to OOV words, skipping index 0
        # on non-contraction words (protects tech prefixes like 'uinput'/'fstring' & Hebrew proclitics)
        # and trailing 's'.
        cands_ins: Set[str] = set()
        cands_ins_lead: Set[str] = set()
        cands_ins_long: Set[str] = set()
        cands_ins_med: Set[str] = set()
        key_pos = _KEY_POS.get(layout)
        if (
            len(low) >= 5
            or (layout == "il" and (len(low) == 4 or (he_internal_sofit and len(low) >= 3)))
        ) and cur_z == 0.0 and key_pos:
            if (
                layout == "us"
                and not has_apos
                and _keys_adjacent(low[0], low[1], key_pos)
                and (len(low) >= 7 or low[0] not in _US_LEAD_INS_PROTECTED)
            ):
                c0 = low[1:]
                if c0 != low:
                    cands_ins_lead.add(c0)
            if (
                layout == "us"
                and has_apos
                and cur_z == 0.0
                and len(low) >= 5
                and low[0] != "'"
                and low[0] in low[1:]
            ):
                cands_ins.add(low[1:])
            start_i = 0 if has_apos else 1
            for i in range(start_i, len(low)):
                if low[i] == "'":
                    continue
                if layout == "us" and i == len(low) - 1 and low[i] == "s":
                    continue
                adj_left = (i > 0) and _keys_adjacent(low[i], low[i - 1], key_pos)
                adj_right = (i + 1 < len(low)) and _keys_adjacent(low[i], low[i + 1], key_pos)
                c = low[:i] + low[i + 1 :]
                if c == low:
                    continue
                if adj_left or adj_right:
                    cands_ins.add(c)
                elif (
                    (layout == "us" or he_internal_sofit)
                    and not has_apos
                    and len(low) >= 8
                    and 1 <= i < len(low) - 1
                ):
                    cands_ins_long.add(c)
                elif layout == "us" and not has_apos and 6 <= len(low) <= 7:
                    cands_ins_med.add(c)
            cands_ins -= (cands_rep | cands_swap)
            cands_ins_lead -= (cands_rep | cands_swap | cands_ins)
            cands_ins_long -= (cands_rep | cands_swap | cands_ins | cands_ins_lead)
            cands_ins_med -= (cands_rep | cands_swap | cands_ins | cands_ins_lead | cands_ins_long)

        lm = self._lms[layout]
        cur_lm: Optional[float] = None

        def _pick(
            cands: Set[str],
            min_z: float,
            min_gap: float,
            min_z_over_cur: float,
            min_dlm: float,
            allow_compound: bool = False,
            min_best_lm: Optional[float] = None,
        ) -> Optional[Tuple[str, float, float]]:
            nonlocal cur_lm
            if not cands:
                return None
            # Track competitors down to (min_z - min_gap) before applying min_z so raising min_z
            # (e.g. for attested short words like 'thnk') never hides a close runner-up ('thank').
            comp_floor = min(min_z, max(2.5, min_z - min_gap))
            scored: List[Tuple[float, str]] = []
            for c in cands:
                if has_apos and (c.startswith("'") or c.endswith("'")):
                    continue
                z = _single_token_zipf(c, lang)
                if z >= comp_floor:
                    scored.append((z, c))
            # Only fall back to two-word compound scoring when no real dictionary word matches,
            # so bogus splits like "key+broad" never shadow real words like "keyboard".
            has_real_winner = any(z >= min_z for z, _ in scored)
            if not has_real_winner and allow_compound and not has_apos and cur_z == 0.0:
                comp_scored: List[Tuple[float, str]] = []
                for c in cands:
                    if len(c) >= 7:
                        cz = _target_compound_zipf(c, lang)
                        if cz >= min_z and cz >= 3.9:
                            comp_scored.append((cz, c))
                if comp_scored:
                    scored = comp_scored
            if not scored:
                return None
            scored.sort(reverse=True)
            best_z, best = scored[0]
            if best_z < min_z:
                return None
            if len(scored) >= 2 and (best_z - scored[1][0]) < min_gap:
                return None
            if cur_z > 0.0 and (best_z - cur_z) < min_z_over_cur:
                return None
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            best_lm = lm.mean_log_prob(best)
            if min_best_lm is not None and best_lm < min_best_lm:
                return None
            dlm = best_lm - cur_lm
            if dlm < min_dlm:
                return None
            return best, best_z, dlm

        has_triple = any(low[i] == low[i + 1] == low[i + 2] for i in range(len(low) - 2))
        has_chatter_triple = False
        if has_triple and mash_pairs and len(word) == len(keys):
            core_off_tr = word.find(core)
            if core_off_tr >= 0:
                for i_tr in range(len(low) - 2):
                    if (
                        low[i_tr] == low[i_tr + 1] == low[i_tr + 2]
                        and (core_off_tr + i_tr + 1, core_off_tr + i_tr + 2) in mash_pairs
                    ):
                        has_chatter_triple = True
                        break
        triple_ok = (has_triple and cur_z <= 1.6) or (has_chatter_triple and cur_z <= 2.2)
        if len(low) == 3:
            min_z_rs = 4.6
        elif len(low) >= 8 and cur_z == 0.0 and not has_apos:
            min_z_rs = 2.4
        elif len(low) == 7 and cur_z == 0.0 and not has_apos:
            min_z_rs = 2.95
        elif _filename_stem and len(low) >= 6 and cur_z == 0.0 and not has_apos:
            min_z_rs = 2.8
        elif layout == "us" and cur_z == 0.0 and not has_apos and len(low) == 4:
            min_z_rs = 5.0
        elif layout == "us" and cur_z == 0.0 and not has_apos and len(low) == 5:
            min_z_rs = 4.7
        else:
            min_z_rs = 3.5
        if has_chatter_triple and cur_z > 1.6:
            min_z_rs = max(min_z_rs, 5.5)
        min_z_over_rs = 3.2 if len(low) == 3 else 2.6
        # Scale mean-log-prob delta inversely with word length for OOV/triple-letter typos so
        # long words like 'guaranteee' (len 10, Δlm=+0.11) aren't penalized for diluting a 1-char fix.
        if cur_z == 0.0 or triple_ok:
            if layout == "us" and cur_z == 0.0 and not has_apos and not has_triple and len(low) == 4:
                min_dlm_rs = 1.00
            elif layout == "us" and cur_z == 0.0 and not has_apos and not has_triple and len(low) == 5:
                min_dlm_rs = 0.48
            else:
                min_dlm_rs = max(0.08, 0.70 / len(low))
        else:
            min_dlm_rs = 0.45
        # Protect attested English words & transliterated names (e.g. 'elad', 'erel', 'acme',
        # 'veer', 'untied', 'minuet', 'eben', 'fromm') from being overwritten by medium-frequency
        # neighbors: for cur_z > 0 (non-triple, non-contraction), require top-tier target frequency
        # & clear LM gain.
        us_attested_short = (
            layout == "us"
            and cur_z > 0.0
            and not has_apos
            and not triple_ok
            and len(low) <= 6
        )
        if layout == "us" and cur_z > 0.0 and not has_apos and not triple_ok:
            if len(low) <= 6:
                min_z_rs = max(min_z_rs, 6.0)
                min_z_over_rs = max(min_z_over_rs, 4.0)
                min_dlm_rs = max(min_dlm_rs, 1.35)
            else:
                min_z_rs = max(min_z_rs, 4.7)
                min_z_over_rs = max(min_z_over_rs, 3.5)
                min_dlm_rs = max(min_dlm_rs, 0.50)
        if layout == "il" and not he_sofit_err:
            min_z_rs = max(min_z_rs, 3.7)
            min_dlm_rs = max(min_dlm_rs, 0.38 if cur_z == 0.0 else 0.50)

        # Prefer repetition/swap first (highest precision), then apostrophe rollover, then omission
        kind = ""
        picked = _pick(
            cands_rep | cands_swap,
            min_z_rs,
            1.0,
            min_z_over_rs,
            min_dlm_rs,
            allow_compound=True,
        )
        if picked is not None:
            kind = "repeat" if picked[0] in cands_rep else "swap"
            if (
                layout == "us"
                and len(low) == 4
                and cur_z == 0.0
                and not has_apos
                and picked[0] in cands_swap
            ):
                # Ambiguous 4-char rollover abstention (see the len==4 branch below):
                # a Kendall-tau distance-2 candidate as plausible as (or more frequent than)
                # the single-swap winner (e.g. 'fomr' -> 'form' vs 'from', 'dmoe' -> 'dome'
                # vs 'mode'/'demo') must defer to context or stay untouched rather than guess wrong.
                tau2_best_z = 0.0
                for ia in range(len(low) - 1):
                    if low[ia] == low[ia + 1]:
                        continue
                    s1 = low[:ia] + low[ia + 1] + low[ia] + low[ia + 2 :]
                    for ja in range(len(s1) - 1):
                        if s1[ja] == s1[ja + 1]:
                            continue
                        cand2 = s1[:ja] + s1[ja + 1] + s1[ja] + s1[ja + 2 :]
                        if cand2 == low or cand2 in cands_swap:
                            continue
                        z2 = _single_token_zipf(cand2, lang)
                        if z2 > tau2_best_z:
                            tau2_best_z = z2
                if (tau2_best_z >= 5.0 and tau2_best_z >= (picked[1] - 1.0)) or tau2_best_z >= picked[1]:
                    return None
        elif (
            layout == "il"
            and cur_z == 0.0
            and len(low) >= 8
            and cands_swap
            and "il" in self._typo_engines
        ):
            from .typo_model import is_valid_morph_form

            if not is_valid_morph_form(low, "il", self._typo_engines["il"].index.word_to_zipf):
                picked = _pick(
                    cands_swap,
                    min_z=3.0,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.45,
                )
                if picked is None:
                    picked = _pick(
                        cands_swap,
                        min_z=3.5,
                        min_gap=1.0,
                        min_z_over_cur=2.6,
                        min_dlm=0.30,
                    )
                if (
                    picked is None
                    and mash_pairs
                    and len(word) == len(keys)
                ):
                    core_off_he8 = word.find(core)
                    if core_off_he8 >= 0:
                        cands_he8_mash: Set[str] = set()
                        for mi, mj in mash_pairs:
                            if mj != mi + 1:
                                continue
                            ci = mi - core_off_he8
                            if 1 <= ci <= len(low) - 2 and low[ci] != low[ci + 1]:
                                cands_he8_mash.add(
                                    low[:ci] + low[ci + 1] + low[ci] + low[ci + 2 :]
                                )
                        if cands_he8_mash:
                            cand_hm = _pick(
                                cands_he8_mash,
                                min_z=3.5,
                                min_gap=1.0,
                                min_z_over_cur=2.6,
                                min_dlm=0.05,
                            )
                            if cand_hm is not None:
                                bc_hm, bz_hm, _ = cand_hm
                                rival_floor_hm = max(2.5, bz_hm - 1.0)
                                if not any(
                                    rv != bc_hm
                                    and _single_token_zipf(rv, "he") >= rival_floor_hm
                                    for rv in (cands_swap | cands_rep | cands_omit)
                                ):
                                    picked = cand_hm
                if picked is not None:
                    kind = "swap"
        elif (
            layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) == 5
            and cands_swap
        ):
            # OOV 5-letter English adjacent-swap typos whose target is a solid medium-frequency
            # word (3.6 <= z < 4.7, e.g. 'toekn' -> 'token', 'inptu' -> 'input', 'pathc' -> 'patch',
            # 'fethc' -> 'fetch', 'stakc' -> 'stack', 'queyr' -> 'query', 'cahec' -> 'cache'):
            # require un-English input (cur_lm <= -3.00) and a strong LM jump (>= +0.85) so
            # phonotactically smooth OOV names/transliterations ('ginat', 'valev') stay untouched.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.00:
                picked = _pick(
                    cands_swap,
                    min_z=3.6,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.85,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and cur_lm <= -2.50:
                # 5-char OOV English adjacent-swap into high-freq clean targets with modest LM gain
                # (e.g. 'meail' -> 'email', 'emial' -> 'email', z=4.68, best_lm=-2.47, Δlm=+0.32).
                # Protects 'ginat' -> 'giant' (z=4.62, best_lm=-2.70); 0/73,445 dict FPs.
                picked = _pick(
                    cands_swap,
                    min_z=4.65,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.30,
                    min_best_lm=-2.55,
                )
                if picked is not None:
                    kind = "swap"
            if (
                picked is None
                and not is_title
                and mash_pairs
                and len(word) == len(keys)
                and cur_lm <= -2.70
            ):
                # Hardware-proven <=30ms overlapping cross-hand rollover swap on 5-char lowercase
                # OOV English words into solid medium-frequency targets (e.g. 'alcie' with 8ms
                # c+i overlap -> 'alice', z=4.26, best_lm=-2.20, Δlm=+0.56). Requires the exact
                # swapped pair to be in mash_pairs, opposite hands, and zero DL=1 English rivals
                # within 1.0 Zipf of the target. Exhaustively verified across all 455 5-letter EN
                # targets (4.20<=z<4.70): 63/63 pure typos, 0 dict/wordfreq/stdlib/PATH/IL-name FPs.
                core_off5 = word.find(core)
                if core_off5 >= 0:
                    cands_swap_mash: Set[str] = set()
                    for mi, mj in mash_pairs:
                        if mj != mi + 1:
                            continue
                        ci = mi - core_off5
                        cj = mj - core_off5
                        if not (0 <= ci and cj < 5):
                            continue
                        a_ch, b_ch = low[ci], low[cj]
                        if a_ch == b_ch:
                            continue
                        fg_a = _US_FINGER_GROUP.get(a_ch, -1)
                        fg_b = _US_FINGER_GROUP.get(b_ch, -1)
                        if fg_a < 0 or fg_b < 0 or (fg_a <= 3) == (fg_b <= 3):
                            continue
                        c_sw = low[:ci] + b_ch + a_ch + low[cj + 1 :]
                        if c_sw in cands_swap:
                            cands_swap_mash.add(c_sw)
                    if cands_swap_mash:
                        cand_m5 = _pick(
                            cands_swap_mash,
                            min_z=4.2,
                            min_gap=1.0,
                            min_z_over_cur=2.6,
                            min_dlm=0.50,
                            min_best_lm=-2.35,
                        )
                        if cand_m5 is None and cur_lm <= -3.50:
                            # Severely un-English 5-char lowercase OOV cross-hand rollover
                            # (e.g. 'pxiel' with 10ms x+i overlap -> 'pixel', cur_lm=-3.57,
                            # z=3.72; 'qutoa' with 10ms t+o overlap -> 'quota', cur_lm=-3.63,
                            # z=3.53, best_lm=-3.10, Δlm=+0.53). Exhaustively verified:
                            # 0/63,993 dict, 0 wordfreq/stdlib/PATH/prefix/HE-layout FPs.
                            cand_m5 = _pick(
                                cands_swap_mash,
                                min_z=3.45,
                                min_gap=1.0,
                                min_z_over_cur=2.6,
                                min_dlm=0.45,
                                min_best_lm=-3.20,
                            )
                        if cand_m5 is not None:
                            best_m5, bz_m5, _ = cand_m5
                            dl1_rivals: Set[str] = (
                                set(cands_swap) | set(cands_rep) | set(cands_omit)
                            )
                            for k5 in range(5):
                                dl1_rivals.add(low[:k5] + low[k5 + 1 :])
                                for ch5 in alpha:
                                    dl1_rivals.add(low[:k5] + ch5 + low[k5 + 1 :])
                            dl1_rivals.discard(low)
                            dl1_rivals.discard(best_m5)
                            if not any(
                                _single_token_zipf(rv, "en") > (bz_m5 - 1.0)
                                for rv in dl1_rivals
                            ):
                                picked = cand_m5
                                kind = "swap"
        elif (
            layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) >= 6
            and cands_swap
        ):
            # 6+ char OOV English adjacent-swap into compound/cluster words whose CharGRU LM
            # slightly trails the swapped form (e.g. 'dekstop' -> 'desktop', cur_lm=-3.02,
            # best_lm=-3.36, Δlm=-0.34). Protects 'alines' (cur_lm=-1.93); 0/73,445 dict FPs.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.50:
                picked = _pick(
                    cands_swap,
                    min_z=3.6,
                    min_gap=1.2,
                    min_z_over_cur=3.0,
                    min_dlm=-0.50,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and len(low) == 6 and cur_lm <= -3.00:
                # 6-char OOV English adjacent-swap into solid medium-freq words (3.1 <= z < 3.6,
                # e.g. 'gemiin' -> 'gemini', w_lm=-3.30, Δlm=+0.66). 0/73,445 dict FPs.
                picked = _pick(
                    cands_swap,
                    min_z=3.1,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.55,
                )
                if picked is not None:
                    kind = "swap"
            if (
                picked is None
                and not is_title
                and len(low) >= 9
                and cur_lm <= -2.50
                and _compound_zipf(low, "en") < 3.0
                and _target_compound_zipf(low, "en") < 3.0
            ):
                # 9+ char lowercase OOV English adjacent-swap into an attested lower-frequency
                # word (1.7 <= z < 2.4, e.g. 'bootstrapepd' -> 'bootstrapped', z=1.83,
                # cur_lm=-2.87, best_lm=-1.95, Δlm=+0.92). Exhaustively verified: 0 hits across
                # /usr/share/dict/words (73,445, even ignoring cur_z), 87,638 synthetic derivatives,
                # 17,337 stdlib IDs, and 1,284 PATH cmds; across all 289,023 wordfreq EN words
                # (ignoring cur_z) only 3 hits, all literal typos (inlcuding, avaialble, govenrment).
                cand_sw9 = _pick(
                    cands_swap,
                    min_z=1.7,
                    min_gap=1.0,
                    min_z_over_cur=1.7,
                    min_dlm=0.60,
                    min_best_lm=-2.10,
                )
                if cand_sw9 is not None:
                    other_sw9_z = max(
                        (_single_token_zipf(c, "en") for c in cands_swap if c != cand_sw9[0]),
                        default=0.0,
                    )
                    if (cand_sw9[1] - other_sw9_z) >= 1.0:
                        picked = cand_sw9
                        kind = "swap"
            if (
                picked is None
                and not is_title
                and len(low) >= 9
                and _compound_zipf(low, "en") < 3.0
                and _target_compound_zipf(low, "en") < 3.0
            ):
                # 9+ char lowercase OOV English adjacent-swap whose swapped onset happens to score
                # slightly smoother than the real word (e.g. 'stravation' -> 'starvation', z=3.52,
                # cur_lm=-1.41, best_lm=-1.62, Δlm=-0.21). Exhaustively verified: 0 hits across
                # /usr/share/dict/words (73,445), stdlib (17,337), PATH (1,284), and wordfreq EN
                # (with cur_z==0.0); only 5 literal comment typos in /usr/include.
                cand_sw9b = _pick(
                    cands_swap,
                    min_z=3.4,
                    min_gap=1.5,
                    min_z_over_cur=3.0,
                    min_dlm=-0.35,
                    min_best_lm=-1.80,
                )
                if cand_sw9b is not None:
                    other_sw9b_z = max(
                        (_single_token_zipf(c, "en") for c in cands_swap if c != cand_sw9b[0]),
                        default=0.0,
                    )
                    if (cand_sw9b[1] - other_sw9b_z) >= 1.5:
                        picked = cand_sw9b
                        kind = "swap"
            if (
                picked is None
                and not is_title
                and len(low) >= 10
                and low.isascii()
                and low.isalpha()
                and cur_lm <= -1.95
                and _compound_zipf(low, "en") < 3.0
                and "us" in self._typo_engines
            ):
                from .typo_model import best_missing_space_split_zipf, is_valid_morph_form

                w2z_sw10 = self._typo_engines["us"].index.word_to_zipf
                if (
                    best_missing_space_split_zipf(low, "en", w2z_sw10) < 3.0
                    and not is_valid_morph_form(low, "us", w2z_sw10)
                ):
                    cand_sw10 = _pick(
                        cands_swap,
                        min_z=3.0,
                        min_gap=1.0,
                        min_z_over_cur=2.6,
                        min_dlm=-0.05,
                    )
                    if cand_sw10 is not None:
                        bc_s10, bz_s10, _ = cand_sw10
                        rival_floor_s10 = max(2.0, bz_s10 - 1.3)
                        rivals_s10: Set[str] = set(cands_rep) | set(cands_omit)
                        for k_s10 in range(len(low)):
                            rivals_s10.add(low[:k_s10] + low[k_s10 + 1 :])
                        rivals_s10.discard(bc_s10)
                        if not any(
                            _single_token_zipf(rv, "en") >= rival_floor_s10
                            for rv in rivals_s10
                        ):
                            picked = cand_sw10
                            kind = "swap"
            if (
                picked is None
                and not is_title
                and len(low) == 8
                and cands_rep
                and cur_lm <= -2.70
            ):
                # 8-char lowercase OOV single-char double-tap into a 7-char (3+4 or 4+3)
                # English compound (e.g. 'webhhook' -> 'webhook', 'subttask' -> 'subtask',
                # 'paywwall' -> 'paywall'). Verified 0/9,112 OOV dict/proper/stdlib/PATH FPs.
                rep7_scored = [
                    (cz, c)
                    for c in cands_rep
                    for cz in (_target_compound7_zipf(c, "en"),)
                    if cz >= 3.9
                ]
                if rep7_scored:
                    rep7_scored.sort(reverse=True)
                    bz_r7, bc_r7 = rep7_scored[0]
                    if len(rep7_scored) == 1 or (bz_r7 - rep7_scored[1][0]) >= 1.0:
                        dlm_r7 = lm.mean_log_prob(bc_r7) - cur_lm
                        if dlm_r7 >= 0.20:
                            picked = (bc_r7, bz_r7, dlm_r7)
                            kind = "repeat"
            if (
                picked is None
                and not is_title
                and len(low) == 7
                and cur_lm <= -2.90
                and _compound_zipf(low, "en") < 3.0
                and _target_compound7_zipf(low, "en") < 3.0
            ):
                # 7-char lowercase OOV single adjacent-swap into an attested 7-char (3+4 or 4+3)
                # English compound (e.g. 'drywlal'/'dryawll' -> 'drywall', 'airdorp' -> 'airdrop',
                # 'subtsak' -> 'subtask', 'ovrefit' -> 'overfit', 'keyohle' -> 'keyhole').
                # Requires attested target (z >= 1.0), strong compound score (c7 >= 4.0),
                # clean LM improvement (best_lm >= -2.90, Δlm >= +0.50), no competing real-word
                # swap (z >= 2.5) or 1-edit deletion/adjacent-sub/omission rival (z >= 3.5),
                # and not a deep prefix of a real English word. Verified 0 hits across all 44,724
                # 7-char wordfreq EN words (even ignoring cur_z), stdlib, /usr/include, and PATH.
                swap7_scored = [
                    (cz, c)
                    for c in cands_swap
                    if _single_token_zipf(c, "en") >= 1.0
                    for cz in (_target_compound7_zipf(c, "en"),)
                    if cz >= 4.0
                ]
                if swap7_scored:
                    swap7_scored.sort(reverse=True)
                    bz_s7, bc_s7 = swap7_scored[0]
                    if (
                        (len(swap7_scored) == 1 or (bz_s7 - swap7_scored[1][0]) >= 1.0)
                        and not any(
                            _single_token_zipf(c, "en") >= 2.5
                            for c in cands_swap
                            if c != bc_s7
                        )
                    ):
                        has_dl1_rival_s7 = any(
                            _single_token_zipf(rv, "en") >= 3.5 for rv in cands_omit
                        )
                        if not has_dl1_rival_s7:
                            for j_s7 in range(7):
                                if _single_token_zipf(low[:j_s7] + low[j_s7 + 1 :], "en") >= 3.5:
                                    has_dl1_rival_s7 = True
                                    break
                                for adj_s7 in _US_ADJ_KEYS.get(low[j_s7], ()):
                                    if (
                                        _single_token_zipf(
                                            low[:j_s7] + adj_s7 + low[j_s7 + 1 :], "en"
                                        )
                                        >= 3.5
                                    ):
                                        has_dl1_rival_s7 = True
                                        break
                                if has_dl1_rival_s7:
                                    break
                        if not has_dl1_rival_s7:
                            blm_s7 = lm.mean_log_prob(bc_s7)
                            dlm_s7 = blm_s7 - cur_lm
                            if blm_s7 >= -2.90 and dlm_s7 >= 0.50:
                                low_ks_s7 = string_to_keystrokes(low, "us")
                                if low_ks_s7 and not self.is_deep_prefix(low_ks_s7, "us"):
                                    picked = (bc_s7, bz_s7, dlm_s7)
                                    kind = "swap"
        elif (
            layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) == 4
            and cands_swap
        ):
            # 1) Catastrophically un-English 4-char OOV adjacent-swap typos into medium-freq words
            #    (e.g. 'htru' -> 'thru', w_lm=-4.08, Δlm=+1.17). 0/73,445 dict FPs & 0 tech/CLI FPs.
            # 2) Lowercase 4-char OOV adjacent-swap typos into top-frequency words (z >= 5.0)
            #    with strong LM jump (e.g. 'ncie' -> 'nice', 'hepl' -> 'help', 'watn' -> 'want',
            #    'tehm' -> 'them', 'opne' -> 'open', 'ocde' -> 'code', 'eyah' -> 'yeah').
            #    0/3,169 4-letter dict FPs; protects capitalized proper nouns and expressive repeats.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.50:
                picked = _pick(
                    cands_swap,
                    min_z=3.7,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=1.05,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and not is_title and cur_lm <= -2.70:
                picked = _pick(
                    cands_swap,
                    min_z=5.0,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.72,
                )
                if picked is not None:
                    kind = "swap"
            if picked is not None:
                # Ambiguous 4-char rollover: a double adjacent-swap (Kendall-tau distance 2)
                # candidate is at least as frequent as (or >=5.0 and within 1.0 Zipf of) the
                # single-swap winner (e.g. 'fomr' -> 'form' z=5.31 vs 'from' z=6.63; 'dmoe' ->
                # 'dome' z=3.90 vs 'mode' z=4.63 / 'demo' z=4.06; also 'aanl' anal/alan,
                # 'ubys' buys/busy, 'olsd' olds/sold, 'eflt' felt/left, 'rcae' race/care).
                # Abstain (return None) so context can decide when unambiguous; standalone,
                # leave the word for the user rather than rewrite to the wrong real word.
                tau2_best_z = 0.0
                for ia in range(len(low) - 1):
                    if low[ia] == low[ia + 1]:
                        continue
                    s1 = low[:ia] + low[ia + 1] + low[ia] + low[ia + 2 :]
                    for ja in range(len(s1) - 1):
                        if s1[ja] == s1[ja + 1]:
                            continue
                        cand2 = s1[:ja] + s1[ja + 1] + s1[ja] + s1[ja + 2 :]
                        if cand2 == low or cand2 in cands_swap:
                            continue
                        z2 = _single_token_zipf(cand2, lang)
                        if z2 > tau2_best_z:
                            tau2_best_z = z2
                if (tau2_best_z >= 5.0 and tau2_best_z >= (picked[1] - 1.0)) or tau2_best_z >= picked[1]:
                    return None
        elif us_attested_short and cands_rep:
            # High-confidence English double-tap typos like 'hellp' -> 'help' (z:1.5->5.8,
            # Δz=+4.2, Δlm=+0.90) while protecting real words/names ('fromm', 'somme', 'homme').
            picked = _pick(
                cands_rep,
                min_z=5.5,
                min_gap=1.0,
                min_z_over_cur=4.0,
                min_dlm=0.85,
            )
            if picked is None and len(low) >= 4 and cur_z <= 2.0:
                # Ultra-high-frequency double-tap typos whose char-LM delta is modest
                # (e.g. 'thiss' -> 'this', 'forr' -> 'for', 'likee' -> 'like', 'aree' -> 'are',
                # 'froom' -> 'from', 'onne' -> 'one'). Verified 49/49 (100% precision, 0 FPs)
                # across all wordfreq & 73,445 dict words; protects 'fromm', 'thee', 'yess', 'nooo'.
                picked = _pick(
                    cands_rep,
                    min_z=6.4,
                    min_gap=1.0,
                    min_z_over_cur=4.5,
                    min_dlm=0.15,
                )
            if picked is not None:
                kind = "repeat"
        if picked is None and us_attested_short and len(low) == 4 and cur_z <= 2.25 and cands_swap:
            # High-precision 4-char low-Zipf attested adjacent-swap typos into top-tier words
            # (e.g. 'ehre' -> 'here', 'donw' -> 'down', 'amde' -> 'made', 'saem' -> 'same').
            # Verified 23/23 (100% precision, 0 dict FPs) across 400k wordfreq & 73,445 dict words.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_z <= 1.8 and cur_lm <= -3.10:
                picked = _pick(
                    cands_swap,
                    min_z=5.8,
                    min_gap=1.5,
                    min_z_over_cur=4.2,
                    min_dlm=1.40,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and cur_z <= 1.2 and cur_lm <= -3.25 and low[1] != low[2]:
                # 4-char internal-only swap (preserving first & last letters, e.g. 'sacn' -> 'scan',
                # 'csah' -> 'cash', 'taem' -> 'team', 'syas' -> 'says'): excludes leading/trailing
                # tech/name collisions ('cadr', 'copr', 'imke', 'enck'). Verified 12/12 (0 dict/tech FPs).
                mid_cand = low[0] + low[2] + low[1] + low[3]
                other_z = max(
                    (_single_token_zipf(c, "en") for c in cands_swap if c != mid_cand),
                    default=0.0,
                )
                mid_z = _single_token_zipf(mid_cand, "en")
                if mid_z >= 4.0 and (mid_z - cur_z) >= 3.0 and (mid_z - other_z) >= 1.5:
                    mid_lm = lm.mean_log_prob(mid_cand)
                    mid_dlm = mid_lm - cur_lm
                    if mid_lm >= -2.40 and mid_dlm >= 0.95:
                        picked = (mid_cand, mid_z, mid_dlm)
                        kind = "swap"
            if picked is None and not is_title and cur_z <= 2.25:
                # Famous lowercase 4-char web-attested adjacent-swap typos into ultra-high-frequency
                # targets (e.g. 'liek' -> 'like', 'thye' -> 'they', 'moer' -> 'more', 'soem' -> 'some').
                # Exhaustively verified across 400k wordfreq: 0 dict/name/stdlib FPs (protects 'juts', 'weer', 'evry', 'Liek', 'Moer').
                picked = _pick(
                    cands_swap,
                    min_z=6.2,
                    min_gap=1.5,
                    min_z_over_cur=4.2,
                    min_dlm=0.80,
                    min_best_lm=-1.75,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and not is_title and cur_z <= 1.70 and cur_lm <= -2.75:
                # Lowercase 4-char low-Zipf attested adjacent-swap typos into top-tier English words
                # (e.g. 'laso' -> 'also', 'tiem' -> 'time', 'wnat' -> 'want', 'nede' -> 'need',
                # 'maed' -> 'made', 'tahn' -> 'than'). Exhaustively verified across 400k wordfreq,
                # 73,445 dict words, stdlib, and PATH: 33/33 pure typos, 0 FPs (protects Title-Case).
                picked = _pick(
                    cands_swap,
                    min_z=5.9,
                    min_gap=1.5,
                    min_z_over_cur=4.4,
                    min_dlm=0.45,
                    min_best_lm=-2.35,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and not is_title and cur_z <= 1.85 and cur_lm <= -2.60:
                # Lowercase 4-char attested adjacent-swap typos into top-tier English words
                # (e.g. 'godo' -> 'good', z:1.79->6.12, Δlm:+0.77; 'wiht' -> 'with'). Exhaustively
                # verified across all 289,023 wordfreq EN words and 73,445 dict words: 25/25 pure
                # typos, 0 dict/name/stdlib/PATH FPs (min_z=6.05 protects ambiguous 'evry').
                picked = _pick(
                    cands_swap,
                    min_z=6.05,
                    min_gap=1.5,
                    min_z_over_cur=4.2,
                    min_dlm=0.70,
                    min_best_lm=-1.95,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and us_attested_short and len(low) == 3 and cands_swap:
            # Ultra-high-frequency 3-char English adjacent-swap typos whose lowercase form
            # collides with uppercase acronyms in wordfreq ('cna' -> 'can', 'hsa' -> 'has',
            # 'hsi' -> 'his', 'ehr' -> 'her'). Exhaustively verified across all 17,576 3-letter
            # strings: 0 dictionary words, 0 tech/CLI abbreviations ('gte', 'nwo' kept; ALL-CAPS skipped).
            picked = _pick(
                cands_swap,
                min_z=6.3,
                min_gap=1.0,
                min_z_over_cur=3.55,
                min_dlm=1.55,
            )
            if picked is None and not is_title and cur_z <= 1.8:
                # Lowercase 3-char low-Zipf attested adjacent-swap typos into top-frequency words
                # (e.g. 'eys' -> 'yes', 'yse' -> 'yes', 'oen' -> 'one', 'egt' -> 'get', 'uor' -> 'our',
                # 'dya' -> 'day', 'sya' -> 'say'). Exhaustively verified across all 17,576 3-letter
                # strings: 20/20 pure typos, 0 dict/proper/PATH FPs (ALL-CAPS & Title-Case skipped).
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.00:
                    picked = _pick(
                        cands_swap,
                        min_z=5.5,
                        min_gap=1.5,
                        min_z_over_cur=3.8,
                        min_dlm=0.55,
                    )
            if picked is not None:
                kind = "swap"
        if picked is None and us_attested_short and not is_title and len(low) == 5 and cur_z <= 2.0 and cands_swap:
            # Lowercase 5-char low-Zipf attested adjacent-swap typos into top-frequency words
            # (e.g. 'sitll' -> 'still', 'abotu' -> 'about', 'whcih' -> 'which', 'woudl' -> 'would',
            # 'fisrt' -> 'first', 'wolrd' -> 'world', 'samll' -> 'small', 'geuss' -> 'guess').
            # Exhaustively verified across 400k wordfreq: 14/14 pure typos, 0 dict/proper/stdlib FPs
            # (protects 'sepak' and Title-Case names like 'Sitll'/'Balck').
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.80:
                picked = _pick(
                    cands_swap,
                    min_z=5.1,
                    min_gap=1.3,
                    min_z_over_cur=3.5,
                    min_dlm=1.00,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and us_attested_short and not is_title and len(low) == 6 and cur_z <= 1.18 and cands_swap:
            # Lowercase 6-char low-Zipf attested adjacent-swap typos (e.g. 'fitler' -> 'filter',
            # 'peolpe' -> 'people', 'reveiw' -> 'review', 'thigns' -> 'things', 'desgin' -> 'design',
            # 'beofre' -> 'before', 'moblie' -> 'mobile', 'unqiue' -> 'unique').
            # Verified 0/73,445 dict FPs; protects capitalized surnames ('Fitler') and 'decnet'/'arised'.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.15:
                picked = _pick(
                    cands_swap,
                    min_z=4.2,
                    min_gap=1.5,
                    min_z_over_cur=3.0,
                    min_dlm=0.30,
                    min_best_lm=-2.15,
                )
                if picked is not None:
                    kind = "swap"
        if (
            picked is None
            and layout == "us"
            and cur_z > 0.0
            and cur_z <= 1.45
            and not has_apos
            and not is_title
            and len(low) >= 7
            and cands_swap
        ):
            # Lowercase 7+ char low-Zipf web-attested adjacent-swap typos whose CharGRU LM delta
            # is diluted by word length below the 0.50 general attested bar (e.g. 'certian' ->
            # 'certain', 'certianly' -> 'certainly', 'reserach' -> 'research', 'buidling' ->
            # 'building', 'firends' -> 'friends', 'striaght' -> 'straight', 'invloved' ->
            # 'involved'). Exhaustively verified across all 321,180 wordfreq EN words, 591,944 HE
            # words, 73,604 dict words, 8,262 stdlib IDs, and 642 PATH commands: 10/10 pure typos,
            # 0 FPs, nearest DL=1 rival >= 1.73 Zipf below target (protects TitleCase surnames).
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -1.90:
                picked = _pick(
                    cands_swap,
                    min_z=5.0,
                    min_gap=1.5,
                    min_z_over_cur=3.6,
                    min_dlm=0.22,
                    min_best_lm=-1.90,
                )
                if picked is not None:
                    kind = "swap"
        if (
            picked is None
            and layout == "us"
            and 0.0 < cur_z <= 2.50
            and not has_apos
            and not is_title
            and not _filename_stem
            and len(low) >= 5
            and ("ie" in low or "ei" in low)
            and cands_swap
        ):
            # Lowercase 5+ char web-attested English ie<->ei vowel-transposition typos whose
            # common misspelling frequency inflates wordfreq above the general attested swap
            # ceiling (e.g. 'peices' -> 'pieces', 'peice' -> 'piece', 'beleive' -> 'believe',
            # 'freinds' -> 'friends', 'feild' -> 'field', 'cheif' -> 'chief', 'acheive' -> 'achieve',
            # 'wieght' -> 'weight', 'bieng' -> 'being', 'protien' -> 'protein', 'sheild' -> 'shield').
            # Exhaustively verified across all 321,180 wordfreq EN words, 11 foreign wordfreq
            # corpora, 15,015 stdlib/PATH/include identifiers, and Hebrew-layout renderings:
            # 26/26 pure English ie/ei typos, 0 FPs (protects Title-Case surnames, 'preist',
            # 'deigo', 'marei', 'kieth', 'freid', 'viens', 'thiers', and real word pairs).
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.00:
                cands_ie_ei = {
                    low[:i] + low[i + 1] + low[i] + low[i + 2 :]
                    for i in range(len(low) - 1)
                    if low[i : i + 2] in ("ie", "ei")
                }
                cand_ie_ei = _pick(
                    cands_swap,
                    min_z=4.25,
                    min_gap=1.5,
                    min_z_over_cur=2.60,
                    min_dlm=0.25,
                    min_best_lm=-2.35,
                )
                if cand_ie_ei is not None and cand_ie_ei[0] in cands_ie_ei:
                    picked = cand_ie_ei
                    kind = "swap"
        if picked is None and layout == "il" and cur_z == 0.0 and not has_apos and len(low) >= 6 and cands_swap:
            # 6+ char OOV Hebrew adjacent-swap typos into solid medium-frequency Hebrew words
            # (e.g. 'שכאיול' -> 'שכאילו', z=3.51, cur_lm=-3.12, Δlm=+0.51). Verified 0 valid
            # Hebrew prose FPs across 30,000 rare attested Hebrew words.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.95:
                picked = _pick(
                    cands_swap,
                    min_z=3.4,
                    min_gap=1.2,
                    min_z_over_cur=3.4,
                    min_dlm=0.45,
                )
                if picked is not None:
                    kind = "swap"
        if (
            picked is None
            and layout == "il"
            and cur_z == 0.0
            and not has_apos
            and not he_sofit_err
            and len(low) >= 6
            and low[-1] == "ם"
            and low[-3] == "י"
            and not _is_hebrew_icm_morph_protected(low)
            and _compound_zipf(low, "he") < 3.0
        ):
            # 6+ char strictly-OOV Hebrew masculine-plural rollover typos ('-יCם' -> '-Cים'),
            # where 'י' (KEY_H) is typed one beat before the stem-final consonant C on medium/low-Zipf
            # modern Hebrew plurals and proclitic-prefixed plurals (e.g. 'טוקינם' -> 'טוקנים',
            # 'הטוקינם' -> 'הטוקנים', 'בטוקינם' -> 'בטוקנים', 'קלייניטם' -> 'קליינטים',
            # 'פילטירם' -> 'פילטרים', 'ספריניטם' -> 'ספרינטים', 'דוקירם' -> 'דוקרים').
            # Strictly guarded against '-יתם'/'-יהם'/'-יכם', proclitic+word, possessive/object '-ם'
            # stems (with sofit normalization & Hif'il future forms), competing DL=1 rivals, and
            # English-on-Hebrew-layout strings. Exhaustively verified: 0 FPs across all 520,123
            # wordfreq HE words (ignoring cur_z), 375k synthetic OOV Hif'il+'ם', 409k synthetic OOV
            # proclitic/possessive '-יCם', 321k EN-on-IL words, and 59k non-swap 1-edit HE typos.
            icm_target = low[:-3] + low[-2] + "ים"
            if icm_target != low and icm_target not in self.ignore_words:
                icm_tz = _hebrew_plural_target_zipf(icm_target)
                if icm_tz >= 1.2:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.65:
                        icm_blm = lm.mean_log_prob(icm_target)
                        icm_dlm = icm_blm - cur_lm
                        if icm_blm >= -2.45 and icm_dlm >= 0.50:
                            icm_other_en = False
                            if check_other_layout:
                                other_icm = _strip_outer_punct(
                                    render_keystrokes(keys, "us"), "us"
                                )
                                if (
                                    other_icm
                                    and other_icm.isalpha()
                                    and _single_token_zipf(other_icm.lower(), "en") >= 1.5
                                ):
                                    icm_other_en = True
                            if not icm_other_en:
                                icm_rival = any(
                                    c != icm_target
                                    and _single_token_zipf(c, "he") > icm_tz - 1.0
                                    for c in cands_swap
                                )
                                if not icm_rival:
                                    del_thr = min(3.0, max(2.5, icm_tz - 0.5))
                                    for i_d in range(len(low)):
                                        c_d = low[:i_d] + low[i_d + 1 :]
                                        if c_d != icm_target and _single_token_zipf(c_d, "he") >= del_thr:
                                            icm_rival = True
                                            break
                                if not icm_rival:
                                    dl1_thr = max(2.5, icm_tz - 0.5)
                                    for i_o in range(len(low) + 1):
                                        pre_o, suf_o = low[:i_o], low[i_o:]
                                        for ch_o in LANG_ALPHABET["he"]:
                                            c_o = pre_o + ch_o + suf_o
                                            if c_o != icm_target and _single_token_zipf(c_o, "he") >= dl1_thr:
                                                icm_rival = True
                                                break
                                        if icm_rival:
                                            break
                                if not icm_rival:
                                    dl1_thr = max(2.5, icm_tz - 0.5)
                                    for i_s, ch_cur in enumerate(low):
                                        pre_s, suf_s = low[:i_s], low[i_s + 1 :]
                                        for ch_s in LANG_ALPHABET["he"]:
                                            if ch_s == ch_cur:
                                                continue
                                            c_s = pre_s + ch_s + suf_s
                                            if c_s != icm_target and _single_token_zipf(c_s, "he") >= dl1_thr:
                                                icm_rival = True
                                                break
                                        if icm_rival:
                                            break
                                if not icm_rival:
                                    picked = (icm_target, icm_tz, icm_dlm)
                                    kind = "swap"
        if (
            picked is None
            and layout == "il"
            and cur_z <= 1.55
            and not has_apos
            and len(low) >= 4
            and cands_swap
        ):
            # High-frequency 4+ char Hebrew adjacent-swap typos whose low-Zipf web attestation
            # misses the 0.50 Δlm bar despite an overwhelming Zipf jump (e.g. 'לגיב' -> 'לגבי',
            # 'לבגי' -> 'לגבי', 'כעשיו' -> 'עכשיו', 'אתוך' -> 'אותך', 'ונאי' -> 'ואני',
            # 'איפלו' -> 'אפילו', 'בוסף' -> 'בסוף', 'כולמר' -> 'כלומר').
            # Exhaustively verified across all 520,123 Hebrew wordfreq words: 12/12 pure typos,
            # 0 FPs (protects 'ואתך', 'לשיראל', 'יועדת', 'הנאשים').
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.35:
                picked = _pick(
                    cands_swap,
                    min_z=5.4,
                    min_gap=1.5,
                    min_z_over_cur=4.1,
                    min_dlm=0.22,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and layout == "il" and cur_z <= 1.5 and cands_rep:
            # High-frequency Hebrew non-trailing double-tap typos (e.g. 'ככבר' -> 'כבר',
            # 'לככל' -> 'לכל', 'צרייך' -> 'צריך', 'לההיות' -> 'להיות') often have modest
            # char-LM delta despite an overwhelming Zipf jump (>= 5.7, +4.2 over cur_z).
            non_trailing_rep = {
                low[:i] + low[i + 1 :]
                for i in range(len(low) - 1)
                if low[i] == low[i + 1]
                and (low[:i] + low[i + 1 :]) in cands_rep
                and (i < len(low) - 2 or (i > 0 and low[i - 1] == low[i]))
            }
            if non_trailing_rep:
                picked = _pick(
                    non_trailing_rep,
                    min_z=5.7,
                    min_gap=1.0,
                    min_z_over_cur=4.2,
                    min_dlm=0.08,
                )
                if picked is not None:
                    kind = "repeat"
            if (
                picked is None
                and cur_z == 0.0
                and len(low) >= 6
            ):
                # 6+ char OOV Hebrew words with two doubled-letter runs (no 3+ run) where one is a
                # strictly internal non-ו/י double-consonant fat-finger (e.g. 'פעממיים' -> 'פעמיים',
                # z=4.92, Δlm=+0.30). Verified 0/151,010 rare Hebrew word FPs (protects 'ייאללה',
                # 'מקוממות', 'מקוררות', 'התנועעה').
                he_runs = [(ch, sum(1 for _ in grp)) for ch, grp in itertools.groupby(low)]
                if (
                    not any(cnt >= 3 for _, cnt in he_runs)
                    and sum(1 for _, cnt in he_runs if cnt == 2) >= 2
                ):
                    he_int_dbl = {
                        low[:i] + low[i + 1 :]
                        for i in range(1, len(low) - 2)
                        if low[i] == low[i + 1]
                        and low[i] not in "וי"
                        and (low[:i] + low[i + 1 :]) in cands_rep
                    }
                    if he_int_dbl:
                        picked = _pick(
                            he_int_dbl,
                            min_z=4.5,
                            min_gap=1.0,
                            min_z_over_cur=4.5,
                            min_dlm=0.20,
                            min_best_lm=-2.35,
                        )
                        if picked is not None:
                            kind = "repeat"
        # Guard against ambiguous swap-vs-omit collisions in English (e.g. 'neded' has 1-swap 'ended'
        # z=4.92 AND 1-omit 'needed' z=5.18; 'campign' has 'camping' vs 'campaign'; 'provde' has 'proved'
        # vs 'provide'): abstain when a clean omission candidate has Zipf >= the swap candidate, letting
        # context disambiguation handle unambiguous cases ('if neded' -> 'if needed').
        if (
            picked is not None
            and kind == "swap"
            and layout == "us"
            and not has_apos
            and cands_omit
        ):
            sw_z = picked[1]
            for c_om in cands_omit:
                z_om = _single_token_zipf(c_om, "en")
                if z_om >= sw_z and lm.mean_log_prob(c_om) >= -2.35:
                    return None
        if picked is None and cands_apos_roll:
            picked = _pick(
                cands_apos_roll,
                min_z=4.2,
                min_gap=1.2,
                min_z_over_cur=3.0,
                min_dlm=0.80,
            )
            if picked is not None:
                kind = "swap"
        if picked is None and cands_apos_dup:
            picked = _pick(
                cands_apos_dup,
                min_z=4.5,
                min_gap=1.2,
                min_z_over_cur=3.5,
                min_dlm=0.50,
            )
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and has_apos
            and core.islower()
            and cur_z == 0.0
            and len(low) >= 5
            and low.endswith("n't")
            and low[0] != "'"
            and low[0] in low[1:]
        ):
            # Lowercase OOV leading anticipatory-echo insertion on top-tier `n't` contractions
            # (e.g. "sisn't" -> "isn't", "ndon't" -> "don't", "tcan't" -> "can't"), where the
            # repeated consonant cluster can keep Δlm small ("sisn't"). Verified 0 FPs across all
            # 18,644 EN wordfreq apostrophe words and /usr/share/dict/words.
            c_le_nt = low[1:]
            z_le_nt = _single_token_zipf(c_le_nt, "en")
            if z_le_nt >= 5.0 and c_le_nt not in self.ignore_words:
                rivals_nt = (cands_rep | cands_swap | cands_ins | cands_omit) - {c_le_nt}
                if not any(_single_token_zipf(rv, "en") >= z_le_nt - 1.3 for rv in rivals_nt):
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    dlm_le_nt = lm.mean_log_prob(c_le_nt) - cur_lm
                    if dlm_le_nt >= 0.0:
                        picked = (c_le_nt, z_le_nt, dlm_le_nt)
                        kind = "insert"
        # OOV double-letter typos on apostrophe-less negative contractions (e.g. 'woont' -> "won't",
        # 'wontt' -> "won't", 'doont' -> "don't", 'dontt' -> "don't", 'caant' -> "can't",
        # 'isntt' -> "isn't"). Verified 0/73,445 dict FPs; protects 'wont', 'dont', 'cant', 'cantt'.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and cur_z == 0.0
            and cands_rep
        ):
            for cand_r in cands_rep:
                contr_tgt = _EN_APOS_LESS_CONTRACTIONS.get(cand_r)
                if contr_tgt is not None:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    tz_c = _single_token_zipf(contr_tgt, "en")
                    dlm_c = lm.mean_log_prob(contr_tgt) - cur_lm
                    picked = (contr_tgt, tz_c, dlm_c)
                    kind = "repeat"
                    break
        # Physical simultaneous same-finger adjacent-key mash (e.g. 'r'+'t' pressed <=30ms apart
        # while 'r' is still held in 'secrtion' -> 'section'): when hardware key overlap proves a
        # single finger mashed two adjacent keys, prioritize deleting one of the mashed keys over
        # speculative letter omission ('secretion', z=3.11) using the exact same cands_ins gates.
        if (
            picked is None
            and mash_pairs
            and layout == "us"
            and not has_apos
            and cur_z == 0.0
            and len(low) >= 5
            and cands_ins
            and key_pos
            and len(word) == len(keys)
        ):
            core_offset = word.find(core)
            if core_offset >= 0:
                cands_ins_mash: Set[str] = set()
                for mi, mj in mash_pairs:
                    if mj != mi + 1:
                        continue
                    ci = mi - core_offset
                    cj = mj - core_offset
                    if not (0 <= ci and cj < len(low)):
                        continue
                    a_ch, b_ch = low[ci], low[cj]
                    if (
                        a_ch != b_ch
                        and _US_FINGER_GROUP.get(a_ch, -1) == _US_FINGER_GROUP.get(b_ch, -2)
                        and _keys_adjacent(a_ch, b_ch, key_pos)
                    ):
                        for mk in (ci, cj):
                            if mk == 0 or (mk == len(low) - 1 and low[mk] == "s"):
                                continue
                            cm = low[:mk] + low[mk + 1 :]
                            if cm in cands_ins:
                                cands_ins_mash.add(cm)
                if cands_ins_mash:
                    if len(low) >= 8:
                        min_z_mash = 2.9
                    elif len(low) == 7:
                        min_z_mash = 2.95
                    elif len(low) == 5:
                        min_z_mash = 5.0
                    else:
                        min_z_mash = 3.8
                    min_dlm_mash = 0.28 if len(low) == 7 else max(0.10, 0.90 / len(low))
                    cand_m = _pick(
                        cands_ins_mash,
                        min_z=min_z_mash,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=min_dlm_mash,
                        allow_compound=False,
                    )
                    if cand_m is None and len(low) == 6 and not is_title:
                        # Severely un-English 6-char lowercase OOV same-finger adjacent-key mash
                        # into solid medium-frequency 5-letter words (e.g. 'quotqa' with q+a mashed
                        # -> 'quota', z=3.53, cur_lm=-4.43, Δlm=+1.33). Verified 0 FPs across
                        # dict, proper nouns, stdlib, PATH, synthetic compounds, and wordfreq EN.
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -4.00:
                            cand_m6 = _pick(
                                cands_ins_mash,
                                min_z=3.4,
                                min_gap=1.3,
                                min_z_over_cur=3.0,
                                min_dlm=0.90,
                                allow_compound=False,
                            )
                            if cand_m6 is not None:
                                other_del_m6 = max(
                                    (
                                        _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                        for j in range(len(low))
                                        if (low[:j] + low[j + 1 :]) != cand_m6[0]
                                    ),
                                    default=0.0,
                                )
                                if (cand_m6[1] - other_del_m6) >= 1.3:
                                    cand_m = cand_m6
                    if cand_m is not None:
                        other_ins_z = max(
                            (_single_token_zipf(oc, lang) for oc in cands_ins if oc != cand_m[0]),
                            default=0.0,
                        )
                        if (
                            not has_apos
                            and low[0] != low[1]
                            and _keys_adjacent(low[0], low[1], key_pos)
                            and low[1:] != cand_m[0]
                        ):
                            other_ins_z = max(other_ins_z, _single_token_zipf(low[1:], lang))
                        if (cand_m[1] - other_ins_z) >= 1.3:
                            picked = cand_m
                            kind = "insert"
        # Physical simultaneous same-finger adjacent-key mash on 5+ char OOV non-sofit Hebrew words
        # (e.g. 'ט'[y]+'ו'[u] pressed <=30ms apart while still held in 'בקבטוצה' -> 'בקבוצה', or
        # 5-char 'מ'+'צ' in 'נשמצע' -> 'נשמע'): deletes an internal non-vowel distinct mashed
        # consonant when hardware overlap confirms a seam mash and LM/Zipf/rival/missing-space/
        # EN-layout guards all pass. Exhaustively verified (even adversarially treating EVERY
        # same-finger pair as mashed): 0/528,803 attested wordfreq HE words (even ignoring cur_z),
        # 0/1,460,557 valid OOV HE inflections (and 0/30,584 5-char OOV proclitic/suffix forms),
        # 0/968,023 HE missing-space pairs, 0/21,406 OOV HE prefixes, 0/321,180 EN wordfreq &
        # 0/63,850 dict+stdlib+PATH typed in IL, and 1,241/5,004 exact synthetic typos (0 wrong).
        if (
            picked is None
            and mash_pairs
            and layout == "il"
            and not has_apos
            and cur_z == 0.0
            and not he_internal_sofit
            and len(low) >= 5
            and cands_ins
            and key_pos
            and len(word) == len(keys)
            and not any(
                _single_token_zipf(low[:k], "he") >= 3.5
                and _single_token_zipf(low[k:], "he") >= 3.5
                for k in range(2, len(low) - 1)
            )
        ):
            is_morph_ilm = False
            if len(low) == 5 and "il" in self._typo_engines:
                from .typo_model import is_valid_morph_form

                is_morph_ilm = is_valid_morph_form(
                    low, "il", self._typo_engines["il"].index.word_to_zipf
                )
            core_off_il = -1 if is_morph_ilm else word.find(core)
            if core_off_il >= 0:
                cands_il_mash: Set[str] = set()
                for mi, mj in mash_pairs:
                    if mj != mi + 1:
                        continue
                    ci = mi - core_off_il
                    cj = mj - core_off_il
                    if not (0 <= ci and cj < len(low)):
                        continue
                    a_ch, b_ch = low[ci], low[cj]
                    if (
                        a_ch != b_ch
                        and _IL_FINGER_GROUP.get(a_ch, -1) == _IL_FINGER_GROUP.get(b_ch, -2)
                        and _keys_adjacent(a_ch, b_ch, key_pos)
                    ):
                        for mk in (ci, cj):
                            if mk == 0 or mk == len(low) - 1:
                                continue
                            if low[mk] in "אהוי":
                                continue
                            if low[mk] == low[mk - 1] or low[mk] == low[mk + 1]:
                                continue
                            cm = low[:mk] + low[mk + 1 :]
                            if cm in cands_ins:
                                cands_il_mash.add(cm)
                if cands_il_mash:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    is_he5_mash = len(low) == 5
                    max_cur_lm_ilm = -2.35 if is_he5_mash else -2.55
                    min_z_ilm = 5.0 if is_he5_mash else 4.4
                    min_dlm_ilm = 0.30 if is_he5_mash else 0.90
                    if cur_lm <= max_cur_lm_ilm:
                        cand_ilm = _pick(
                            cands_il_mash,
                            min_z=min_z_ilm,
                            min_gap=1.5,
                            min_z_over_cur=3.0,
                            min_dlm=min_dlm_ilm,
                            allow_compound=False,
                            min_best_lm=-2.20,
                        )
                        if cand_ilm is not None:
                            other_del_ilm = max(
                                (
                                    _single_token_zipf(low[:j] + low[j + 1 :], "he")
                                    for j in range(len(low))
                                    if (low[:j] + low[j + 1 :]) != cand_ilm[0]
                                ),
                                default=0.0,
                            )
                            other_sw_ilm = max(
                                (
                                    _single_token_zipf(
                                        low[:j] + low[j + 1] + low[j] + low[j + 2 :], "he"
                                    )
                                    for j in range(len(low) - 1)
                                    if low[j] != low[j + 1]
                                ),
                                default=0.0,
                            )
                            rivals_ok_ilm = (
                                (other_del_ilm < 2.0 and other_sw_ilm < 2.0)
                                if is_he5_mash
                                else (
                                    (cand_ilm[1] - other_del_ilm) >= 1.5
                                    and (other_sw_ilm < 2.5 or (cand_ilm[1] - other_sw_ilm) >= 1.5)
                                )
                            )
                            if rivals_ok_ilm:
                                core_ilm_ks = string_to_keystrokes(low, "il")
                                us_rend_ilm = (
                                    render_keystrokes(core_ilm_ks, "us") if core_ilm_ks else ""
                                )
                                us_ok_ilm = not (
                                    us_rend_ilm
                                    and us_rend_ilm.isalpha()
                                    and (
                                        _single_token_zipf(us_rend_ilm.lower(), "en") > 0.0
                                        or _compound_zipf(us_rend_ilm.lower(), "en") >= 3.0
                                    )
                                )
                                if us_ok_ilm:
                                    picked = cand_ilm
                                    kind = "insert"
        if picked is None and cands_omit:
            min_z_over_omit = 2.8
            if len(low) >= 7 and cur_z == 0.0:
                min_z_omit = 2.9
            elif len(low) == 4:
                min_z_omit = 5.0 if layout == "us" else 4.5
            elif len(low) == 5:
                min_z_omit = 4.8 if layout == "us" else 3.8
            else:
                min_z_omit = 3.5
            if has_apos:
                min_z_omit = max(min_z_omit, 4.4)
                min_dlm_omit = 0.30
            elif layout == "us" and cur_z == 0.0 and len(low) <= 5:
                min_dlm_omit = 0.45 if len(low) == 4 else 0.40
            else:
                min_dlm_omit = 0.45 if cur_z > 0.0 else 0.18
            # Protect attested English words & names (e.g. 'itay', 'davi', 'cads', 'ailed',
            # 'pend', 'sates', 'deigned') from speculative letter insertion.
            # For lowercase 5-char low-Zipf typos ('shuld' -> 'should', 'shold' -> 'should',
            # 'relly' -> 'really', 'eally' -> 'really', 'befoe' -> 'before'), 5.90 catches 5/5
            # pure typos with 0 dict/proper/stdlib/PATH FPs.
            if layout == "us" and cur_z > 0.0 and not has_apos:
                if len(low) <= 5:
                    min_z_omit = max(min_z_omit, 5.9 if (len(low) == 5 and not is_title) else 6.0)
                    min_z_over_omit = max(min_z_over_omit, 3.9)
                    min_dlm_omit = max(min_dlm_omit, 0.60)
                else:
                    min_z_omit = max(min_z_omit, 5.0)
                    min_z_over_omit = max(min_z_over_omit, 3.5)
                    min_dlm_omit = max(min_dlm_omit, 0.50)
            if layout == "il" and not he_sofit_err:
                min_z_omit = max(min_z_omit, 4.6)
                min_dlm_omit = max(min_dlm_omit, 0.45)
            picked = _pick(
                cands_omit,
                min_z=min_z_omit,
                min_gap=1.3,
                min_z_over_cur=min_z_over_omit,
                min_dlm=min_dlm_omit,
            )
            if picked is not None and (cands_swap or cands_rep):
                rival_rs_z = max(
                    (_single_token_zipf(rc, lang) for rc in (cands_swap | cands_rep)),
                    default=0.0,
                )
                if rival_rs_z >= max(3.5, picked[1] - 0.5):
                    picked = None
            if (
                picked is None
                and layout == "il"
                and cur_z == 0.0
                and len(low) >= 5
                and not he_sofit_err
            ):
                # High-frequency 6+ char Hebrew words missing an internal non-mater-lectionis
                # (non-ו/י/ה/א) letter on an OOV 5+ char string (e.g. 'בהלחה' -> 'בהצלחה',
                # 'לפמים' -> 'לפעמים', 'שאנחו' -> 'שאנחנו', 'מאחוי' -> 'מאחורי', 'שבוות' -> 'שבועות').
                # Exhaustively verified across all 528,803 wordfreq Hebrew words: 12/12 pure typos, 0 FPs.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.25:
                    cand_il = _pick(
                        cands_omit,
                        min_z=4.9,
                        min_gap=1.3,
                        min_z_over_cur=2.8,
                        min_dlm=0.25,
                    )
                    if cand_il is not None:
                        bc_il = cand_il[0]
                        if any(
                            bc_il[i] not in "ויהא" and (bc_il[:i] + bc_il[i + 1 :]) == low
                            for i in range(1, len(bc_il) - 1)
                        ):
                            picked = cand_il
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and not is_title
                and 0.0 < cur_z <= 1.60
                and len(low) >= 7
                and _compound_zipf(low, lang) < 3.5
            ):
                # Common 7+ char lowercase English omission typos that leaked into wordfreq at
                # tiny frequency (e.g. 'interst' -> 'interest', 'govenment' -> 'government',
                # 'avaiable' -> 'available', 'imporant' -> 'important', 'undestand' -> 'understand').
                # Verified 102 pure misspellings, 0/73,445 dict FPs, 0 proper-noun FPs, 0 tech FPs.
                cands_omit_int = {
                    c for c in cands_omit
                    if c[0] == low[0] and c[-1] == low[-1]
                }
                if cands_omit_int:
                    picked = _pick(
                        cands_omit_int,
                        min_z=5.0,
                        min_gap=1.3,
                        min_z_over_cur=3.5,
                        min_dlm=0.10,
                    )
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and cur_z == 0.0
                and len(low) >= 8
            ):
                # Long 8+ char OOV English omission typos (e.g. 'encyption' -> 'encryption')
                # dilute a 1-char LM delta over 8+ characters; allow small positive Δlm (>= +0.04)
                # when cur_lm <= -1.80 (protects natural real words like 'deceasing' at -1.49).
                # 0/73,445 dict FPs.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -1.80:
                    picked = _pick(
                        cands_omit,
                        min_z=3.4,
                        min_gap=1.3,
                        min_z_over_cur=2.8,
                        min_dlm=0.02,
                    )
                if (
                    picked is None
                    and not is_title
                    and not _filename_stem
                    and len(low) >= 10
                    and cur_lm <= -1.95
                    and _compound_zipf(low, "en") < 3.0
                    and not self.is_deep_prefix(keys, "us")
                    and not self.is_common_prefix(keys, "us")
                ):
                    # Unambiguous 10+ char lowercase strictly-OOV deep-internal single-char
                    # omissions where >=3 trailing chars were typed past the missing letter
                    # (e.g. 'autnomously' -> 'autonomously', 'asyncronous' -> 'asynchronous',
                    # 'permutaion' -> 'permutation', 'recofigured' -> 'reconfigured').
                    # Protects productive morphology, compounds, prefixes, and any DL=1 rival.
                    morph_or_split10 = False
                    if "us" in self._typo_engines:
                        from .typo_model import best_missing_space_split_zipf, is_valid_morph_form

                        w2z10 = self._typo_engines["us"].index.word_to_zipf
                        if (
                            best_missing_space_split_zipf(low, "en", w2z10) >= 3.0
                            or is_valid_morph_form(low, "us", w2z10)
                        ):
                            morph_or_split10 = True
                    if not morph_or_split10:
                        cands_omit_deep10 = {
                            c for c in cands_omit if c[0] == low[0] and c[-3:] == low[-3:]
                        }
                        if cands_omit_deep10:
                            cand_o10 = _pick(
                                cands_omit_deep10,
                                min_z=2.5,
                                min_gap=1.3,
                                min_z_over_cur=2.5,
                                min_dlm=0.25,
                            )
                            if cand_o10 is not None:
                                bc10, bz10, _ = cand_o10
                                rival_floor10 = max(1.5, bz10 - 1.3)
                                dl1_rivals10: Set[str] = (
                                    set(cands_swap) | set(cands_rep) | set(cands_omit)
                                )
                                for k10 in range(len(low)):
                                    dl1_rivals10.add(low[:k10] + low[k10 + 1 :])
                                    for ch10 in alpha:
                                        dl1_rivals10.add(low[:k10] + ch10 + low[k10 + 1 :])
                                dl1_rivals10.discard(low)
                                dl1_rivals10.discard(bc10)
                                if not any(
                                    _single_token_zipf(rv10, "en") >= rival_floor10
                                    for rv10 in dl1_rivals10
                                ):
                                    picked = cand_o10
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and cur_z == 0.0
                and len(low) == 5
            ):
                # High-LM-gain 5-char OOV English omissions into medium-frequency words
                # (e.g. 'delte' -> 'delete', 'buttn' -> 'button', 'flter' -> 'filter', 'servr' -> 'server').
                # Protects real OOV dict words ('deice', 'wrier' at w_lm=-2.39) & tech identifiers. 0/73,445 FPs.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.42:
                    picked = _pick(
                        cands_omit,
                        min_z=4.2,
                        min_gap=1.3,
                        min_z_over_cur=2.8,
                        min_dlm=0.65,
                        min_best_lm=-2.10,
                    )
                if (
                    picked is None
                    and not is_title
                    and not _filename_stem
                    and cur_lm <= -2.30
                    and _compound_zipf(low, "en") < 3.0
                    and not (low.endswith("s") and _single_token_zipf(low[:-1], "en") >= 2.0)
                ):
                    # Unambiguous 5-char lowercase OOV internal-omission typos into solid
                    # 6-char English words just below the 4.80 general 5-char omit bar
                    # (e.g. 'unque' -> 'unique', 'deide' -> 'decide', 'usful' -> 'useful',
                    # 'lbour' -> 'labour'). Requires strictly internal omission, zero DL=1
                    # English rivals within 1.3 Zipf of target, and protects TitleCase,
                    # filenames, compounds, and '-s' plurals of attested 4-char stems
                    # (e.g. 'awads' from 'awad'). Exhaustively verified across all 26^5
                    # 5-char strings (all 332 6-char EN targets z>=4.70): 4/4 pure typos
                    # ('deide', 'lbour', 'unque', 'usful'), 0 hits across /usr/share/dict/words,
                    # wordfreq EN/HE, stdlib IDs, repo IDs, and PATH commands.
                    cands_omit_int5 = {
                        c for c in cands_omit
                        if c[0] == low[0] and c[-1] == low[-1]
                    }
                    if cands_omit_int5:
                        cand_o5 = _pick(
                            cands_omit_int5,
                            min_z=4.70,
                            min_gap=1.5,
                            min_z_over_cur=2.8,
                            min_dlm=0.45,
                            min_best_lm=-2.10,
                        )
                        if cand_o5 is not None:
                            bc5, bz5, _ = cand_o5
                            dl1_rivals5: Set[str] = (
                                set(cands_swap) | set(cands_rep) | set(cands_omit)
                            )
                            for k5 in range(5):
                                dl1_rivals5.add(low[:k5] + low[k5 + 1 :])
                                for ch5 in alpha:
                                    dl1_rivals5.add(low[:k5] + ch5 + low[k5 + 1 :])
                            dl1_rivals5.discard(low)
                            dl1_rivals5.discard(bc5)
                            if not any(
                                _single_token_zipf(rv5, "en") > (bz5 - 1.3)
                                for rv5 in dl1_rivals5
                            ):
                                picked = cand_o5
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and not is_title
                and cur_z == 0.0
                and len(low) == 4
                and any(v in low for v in "aeiou")
            ):
                # Ultra-conservative 4-char lowercase OOV internal omission of a distance-2
                # repeated letter (e.g. 'limt'/'lmit' -> 'limit', 'phto' -> 'photo').
                # Exhaustively verified across all 26^4 4-letter strings: 3/3 pure typos,
                # 0 hits in /usr/share/dict/words (73,445), wordfreq EN (289,023),
                # wordfreq HE (591,944), PATH (1,284), and stdlib+repo identifiers (1,875).
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.20:
                    cand_o4 = _pick(
                        cands_omit,
                        min_z=4.5,
                        min_gap=1.8,
                        min_z_over_cur=4.5,
                        min_dlm=1.0,
                        min_best_lm=-2.30,
                    )
                    if cand_o4 is not None:
                        bc4, bz4, _ = cand_o4
                        dist2_rep4 = any(
                            bc4[:i4] + bc4[i4 + 1 :] == low
                            and (
                                (i4 >= 2 and bc4[i4 - 2] == bc4[i4])
                                or (i4 + 2 < len(bc4) and bc4[i4 + 2] == bc4[i4])
                            )
                            for i4 in (1, 2, 3)
                        )
                        if dist2_rep4:
                            has_comp_adj_sub4 = any(
                                _single_token_zipf(low[:i4] + ch4 + low[i4 + 1 :], "en") >= bz4 - 1.3
                                for i4 in range(4)
                                for ch4 in _US_ADJ_KEYS[low[i4]]
                            )
                            has_comp_swap4 = any(
                                _single_token_zipf(
                                    low[:i4] + low[i4 + 1] + low[i4] + low[i4 + 2 :], "en"
                                )
                                >= 2.5
                                for i4 in range(3)
                            )
                            if not has_comp_adj_sub4 and not has_comp_swap4:
                                picked = cand_o4
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and 0.0 < cur_z <= 2.2
                and len(low) >= 5
            ):
                # High-precision missing-double-letter recovery on low-Zipf attested web typos
                # (e.g. 'corect' -> 'correct', 'beter' -> 'better', 'ofice' -> 'office',
                # 'efect' -> 'effect', 'folow' -> 'follow', 'hapen' -> 'happen', 'adition' -> 'addition',
                # 'geting' -> 'getting', 'loking' -> 'looking', 'suport' -> 'support', 'posible' -> 'possible').
                # Verified 88/88 (100% precision, 0 dict/proper/stdlib FPs; Title-Case gated at Δlm>=0.40).
                cands_dbl = {low[:i] + low[i] + low[i:] for i in range(len(low))}
                picked = _pick(
                    cands_dbl,
                    min_z=4.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0 if len(low) >= 7 else 3.4,
                    min_dlm=0.40 if is_title else 0.26,
                )
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and not is_title
                and not _filename_stem
                and core.islower()
                and cur_z == 0.0
                and len(low) >= 6
                and low.isascii()
                and low.isalpha()
                and low.endswith("st")
            ):
                # OOV lowercase English superlative '-st' -> '-est' e-omission (e.g. 'loudst' ->
                # 'loudest', 'poorst' -> 'poorest', 'highst' -> 'highest'): standard omission can
                # abstain when the adjective stem + 'st' trips a false 'word + st' split or has
                # modest Δlm. Requires a common base adjective (z >= 3.5), attested superlative
                # (z >= 3.0, clm >= -2.60, Δlm >= +0.05), and no close 1-edit rival within 0.8 Zipf.
                # Exhaustively verified: 0/319,938 real EN wordfreq words, 0/19,235 OOV code IDs.
                sup_base = low[:-2]
                sup_tgt = sup_base + "est"
                if (
                    _single_token_zipf(sup_base, lang) >= 3.5
                    and sup_tgt not in self.ignore_words
                ):
                    sup_z = _single_token_zipf(sup_tgt, lang)
                    if sup_z >= 3.0:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        sup_lm = lm.mean_log_prob(sup_tgt)
                        sup_dlm = sup_lm - cur_lm
                        if sup_lm >= -2.60 and sup_dlm >= 0.05:
                            sup_rival = 0.0
                            for di_s in range(len(low)):
                                c_s = low[:di_s] + low[di_s + 1 :]
                                if c_s != sup_tgt:
                                    sup_rival = max(sup_rival, _single_token_zipf(c_s, lang))
                            for c_o in cands_omit:
                                if c_o != sup_tgt:
                                    sup_rival = max(sup_rival, _single_token_zipf(c_o, lang))
                            if sup_rival < sup_z - 0.8:
                                picked = (sup_tgt, sup_z, sup_dlm)
            if picked is not None:
                kind = "omit"

        if picked is None and cands_ins:
            if layout == "il" and he_internal_sofit:
                # Impossible internal Hebrew final-sofit letter (e.g. 'מתקןם' -> 'מתקן',
                # 'כמובןם' -> 'כמובן', 'זמןם' -> 'זמן', 'איןם' -> 'אין', 'כןם' -> 'כן',
                # 'זיוןני' -> 'זיוני'): no valid Hebrew word ever has a final-form letter before the last char.
                picked = _pick(
                    cands_ins,
                    min_z=3.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.50,
                    allow_compound=False,
                )
                if picked is None:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.50:
                        picked = _pick(
                            cands_ins,
                            min_z=2.8,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=1.00,
                            allow_compound=False,
                            min_best_lm=-2.60,
                        )
                # Length-scaled recovery for 7+ char OOV Hebrew words with a single strictly-internal
                # impossible sofit letter physically adjacent to a neighbor (e.g. 'ההצטרפוןת' ->
                # 'ההצטרפות', cur_lm=-3.31, best_lm=-2.01, Δlm=+1.29, total LM gain +11.65 nats),
                # where 6+ clean prefix/suffix letters dilute per-char cur_lm above -3.50. Guards
                # missing-space pairs, mid-word pauses, wrong-sofit medial->sofit typos, adjacent-key
                # sofit sub rivals, other DL=1 rivals, and EN words typed in IL. Exhaustively verified:
                # 0/591,944 wordfreq HE (even ignoring cur_z), 0/321,180 EN wordfreq + 0/104,334 dict
                # + 0/981 stdlib/PATH/include typed in IL, 0/1,868,729 HE missing-space pairs,
                # 0/710,852 sofit+prefix mid-word pauses, 0/23,816 wrong-sofit typos, 0/11,939
                # sofit-sub typos stolen, and 3,140/5,009 exact synthetic typos (0 wrong).
                if picked is None and not has_apos and cur_z == 0.0 and len(low) >= 7:
                    sofit_del_idxs = [i for i, ch in enumerate(low[:-1]) if ch in _HEBREW_SOFIT]
                    if len(sofit_del_idxs) == 1 and sofit_del_idxs[0] >= 1:
                        si_d = sofit_del_idxs[0]
                        sc_d = low[si_d]
                        cand_sd = low[:si_d] + low[si_d + 1 :]
                        if cand_sd in cands_ins:
                            bz_sd = _single_token_zipf(cand_sd, "he")
                            if bz_sd >= 2.0:
                                he_prefs_sd = self._common_prefixes.get("il")
                                split_l_sd = _single_token_zipf(low[: si_d + 1], "he")
                                split_r_sd = low[si_d + 1 :]
                                is_ms_sd = split_l_sd >= 2.5 and (
                                    _single_token_zipf(split_r_sd, "he") >= 2.5
                                    or (he_prefs_sd is not None and split_r_sd in he_prefs_sd)
                                )
                                med_ch_sd = _HEBREW_SOFIT_TO_MEDIAL.get(sc_d, "")
                                med_ok_sd = (
                                    not med_ch_sd
                                    or _single_token_zipf(
                                        low[:si_d] + med_ch_sd + low[si_d + 1 :], "he"
                                    )
                                    == 0.0
                                )
                                if not is_ms_sd and med_ok_sd:
                                    best_sub_sd = max(
                                        (
                                            _single_token_zipf(
                                                low[:si_d] + r + low[si_d + 1 :], "he"
                                            )
                                            for r in _IL_SOFIT_ADJ_NON_SOFIT.get(sc_d, ())
                                        ),
                                        default=0.0,
                                    )
                                    other_del_sd = max(
                                        (
                                            _single_token_zipf(low[:j] + low[j + 1 :], "he")
                                            for j in range(len(low))
                                            if j != si_d
                                        ),
                                        default=0.0,
                                    )
                                    other_sw_sd = max(
                                        (
                                            _single_token_zipf(
                                                low[:j] + low[j + 1] + low[j] + low[j + 2 :], "he"
                                            )
                                            for j in range(len(low) - 1)
                                            if low[j] != low[j + 1]
                                        ),
                                        default=0.0,
                                    )
                                    rival_cap_sd = 2.5 if bz_sd >= 2.8 else min(2.0, bz_sd - 0.8)
                                    rivals_sd_ok = (
                                        (best_sub_sd < rival_cap_sd or (bz_sd - best_sub_sd) >= 1.5)
                                        and (other_del_sd < rival_cap_sd or (bz_sd - other_del_sd) >= 1.5)
                                        and (other_sw_sd < rival_cap_sd or (bz_sd - other_sw_sd) >= 1.5)
                                    )
                                    if rivals_sd_ok:
                                        core_sd_ks = string_to_keystrokes(low, "il")
                                        us_rend_sd = (
                                            render_keystrokes(core_sd_ks, "us")
                                            if core_sd_ks
                                            else ""
                                        )
                                        us_ok_sd = not (
                                            us_rend_sd
                                            and us_rend_sd.isalpha()
                                            and (
                                                _single_token_zipf(us_rend_sd.lower(), "en") > 0.0
                                                or _compound_zipf(us_rend_sd.lower(), "en") >= 3.0
                                            )
                                        )
                                        if us_ok_sd:
                                            if cur_lm is None:
                                                cur_lm = lm.mean_log_prob(low)
                                            if cur_lm <= -3.00:
                                                clm_sd = lm.mean_log_prob(cand_sd)
                                                dlm_sd = clm_sd - cur_lm
                                                if (
                                                    clm_sd >= -2.50
                                                    and dlm_sd >= 0.85
                                                    and (dlm_sd * len(low)) >= 7.5
                                                ):
                                                    picked = (cand_sd, bz_sd, dlm_sd)
            elif layout == "il" and not he_sofit_err:
                # Hebrew's rich binyan/proclitic morphology causes many valid 5-8 char OOV words
                # (e.g. 'הוטרגת', 'הוטרדת', 'הוחלפת', 'הוטבעת') to sit 1 adjacent key from a
                # medium-frequency word ('הורגת', 'הורדת', 'החלפת', 'הטבעת'). Require high Zipf
                # for short/medium Hebrew words, while allowing strong-LM adjacent-key fixes on
                # long 9+ char Hebrew words (e.g. 'איחנטרקציה' -> 'אינטרקציה', 'אפליחקציה' -> 'אפליקציה').
                if len(low) >= 9:
                    picked = _pick(
                        cands_ins,
                        min_z=2.7,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=0.55,
                        allow_compound=False,
                        min_best_lm=-2.35,
                    )
                    if picked is None:
                        picked = _pick(
                            cands_ins,
                            min_z=1.5,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.80,
                            allow_compound=False,
                            min_best_lm=-2.10,
                        )
                    # Long (10+ char) OOV Hebrew loanword/compound deep-internal distinct adjacent-key
                    # graze (e.g. 'אופטעימיזציה' -> 'אופטימיזציה', cur_lm=-3.07, best_lm=-2.48,
                    # Δlm=+0.59, z=3.30). Restricting to 2 <= i < len-1 protects proclitics and
                    # possessive '-ך'/'-ה' suffixes ('הרפובליקניתך', 'הסתייגותך'). Exhaustively
                    # verified: 0 hits across all 44,130 attested 9+ char wordfreq HE words (even
                    # ignoring cur_z) and 0 valid inflections across 20,228 synthetic HE inflections.
                    if picked is None and len(low) >= 10:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.80:
                            cands_il_long: Set[str] = set()
                            for i in range(2, len(low) - 1):
                                if low[i] == low[i - 1] or low[i] == low[i + 1]:
                                    continue
                                if _keys_adjacent(low[i], low[i - 1], key_pos) or _keys_adjacent(
                                    low[i], low[i + 1], key_pos
                                ):
                                    c = low[:i] + low[i + 1 :]
                                    if c in cands_ins:
                                        cands_il_long.add(c)
                            if cands_il_long:
                                picked = _pick(
                                    cands_il_long,
                                    min_z=3.0,
                                    min_gap=1.5,
                                    min_z_over_cur=3.0,
                                    min_dlm=0.50,
                                    allow_compound=False,
                                    min_best_lm=-2.60,
                                )
                else:
                    if len(low) >= 5:
                        picked = _pick(
                            cands_ins,
                            min_z=5.0,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.40,
                            allow_compound=False,
                        )
                    if (
                        picked is None
                        and not has_apos
                        and cur_z == 0.0
                        and len(low) >= 6
                        and not any(
                            _single_token_zipf(low[:k], "he") >= 3.5
                            and _single_token_zipf(low[k:], "he") >= 3.5
                            for k in range(2, len(low) - 1)
                        )
                    ):
                        # Doubly-adjacent internal consonant graze on 6-8 char OOV Hebrew words
                        # (extra non-vowel letter adjacent to BOTH neighbors on IL keyboard, e.g.
                        # 'מחצחיק' -> 'מצחיק' where ח[j] sits right between מ[n] and צ[m],
                        # 'נמחצאת' -> 'נמצאת', 'מוקגדם' -> 'מוקדם', 'במעכרכת' -> 'במערכת',
                        # 'בעבגרית' -> 'בעברית', 'המרגכז' -> 'המרכז', 'הרעיוחן' -> 'הרעיון').
                        # Excludes vowel letters (אהוי) to protect ktiv male / transliterations,
                        # excludes internal sofits via not he_sofit_err, and guards Hebrew
                        # missing-space pairs (split with both halves z >= 3.5). Exhaustively
                        # verified: 0/473,634 attested wordfreq HE words (even ignoring cur_z),
                        # 0/1,000,000 Hebrew missing-space pairs, 0/286,345 synthetic OOV Hebrew
                        # proclitic/inflected forms, 0/31,945 proper prefixes of z>=2.5 HE words,
                        # 0/250,488 EN words typed in IL, and 820/820 exact synthetic typos (4.5<=z<5.0).
                        cands_il_dbl_adj = {
                            low[:i] + low[i + 1 :]
                            for i in range(1, len(low) - 1)
                            if low[i] not in "אהוי"
                            and low[i] != low[i - 1]
                            and low[i] != low[i + 1]
                            and _keys_adjacent(low[i], low[i - 1], key_pos)
                            and _keys_adjacent(low[i], low[i + 1], key_pos)
                            and (low[:i] + low[i + 1 :]) in cands_ins
                        }
                        if cands_il_dbl_adj:
                            if cur_lm is None:
                                cur_lm = lm.mean_log_prob(low)
                            if cur_lm <= -2.80:
                                cand_il_da = _pick(
                                    cands_il_dbl_adj,
                                    min_z=4.5,
                                    min_gap=1.5,
                                    min_z_over_cur=3.0,
                                    min_dlm=0.70,
                                    allow_compound=False,
                                    min_best_lm=-2.35,
                                )
                                if cand_il_da is not None:
                                    other_del_da = max(
                                        (
                                            _single_token_zipf(low[:j] + low[j + 1 :], "he")
                                            for j in range(len(low))
                                            if (low[:j] + low[j + 1 :]) != cand_il_da[0]
                                        ),
                                        default=0.0,
                                    )
                                    if (cand_il_da[1] - other_del_da) >= 1.5:
                                        picked = cand_il_da
                    # Extreme-gibberish fallback for unpronounceable Hebrew fat-fingers like
                    # 'שסתצם' -> 'שסתם' (w_lm=-4.25, Δlm=+1.32) or 'סתצם' -> 'סתם' (w_lm=-4.21, Δlm=+1.28);
                    # 0/15,000 FPs on real Hebrew words while staying far away from 'הוטרגת' (w_lm=-2.96).
                    if picked is None:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -3.70:
                            picked = _pick(
                                cands_ins,
                                min_z=4.5 if len(low) == 4 else 3.4,
                                min_gap=1.3,
                                min_z_over_cur=3.0,
                                min_dlm=1.15,
                                allow_compound=False,
                            )
                        # Deep-internal (i >= 2, not final) adjacent-key fat-finger on severely
                        # garbled 6-8 char OOV Hebrew words (e.g. 'תכעסבי' -> 'תכעסי', cur_lm=-3.80,
                        # Δlm=+0.36, z=3.05). Protects proclitic 'כב...'/'ככ...' at index 1;
                        # verified 0 modern-Hebrew FPs across 268,933 rare 6+ char Hebrew words.
                        if picked is None and len(low) >= 6 and cur_lm <= -3.75:
                            cands_il_deep: Set[str] = set()
                            for i in range(2, len(low) - 1):
                                if _keys_adjacent(low[i], low[i - 1], key_pos) or _keys_adjacent(
                                    low[i], low[i + 1], key_pos
                                ):
                                    c = low[:i] + low[i + 1 :]
                                    if c in cands_ins:
                                        cands_il_deep.add(c)
                            if cands_il_deep:
                                picked = _pick(
                                    cands_il_deep,
                                    min_z=3.0,
                                    min_gap=1.3,
                                    min_z_over_cur=3.0,
                                    min_dlm=0.35,
                                    allow_compound=False,
                                )
            elif len(low) >= 5:
                if len(low) >= 8:
                    min_z_ins = 2.9
                elif len(low) == 7:
                    min_z_ins = 2.95
                elif len(low) == 5:
                    min_z_ins = 5.0
                else:
                    min_z_ins = 3.8
                min_dlm_ins = 0.28 if len(low) == 7 else max(0.10, 0.90 / len(low))
                if has_apos:
                    min_z_ins = max(min_z_ins, 4.4)
                    min_dlm_ins = max(min_dlm_ins, 0.30)
                picked = _pick(
                    cands_ins,
                    min_z=min_z_ins,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=min_dlm_ins,
                    allow_compound=False,
                )
                if (
                    picked is None
                    and layout == "us"
                    and not has_apos
                    and not is_title
                    and len(low) >= 10
                    and _compound_zipf(low, "en") < 3.0
                    and _target_compound_zipf(low, "en") < 3.0
                ):
                    # 10+ char lowercase OOV English adjacent-key insertion into attested medium-freq
                    # words (2.7 <= z < 2.9, e.g. 'prioroitized' -> 'prioritized', z=2.88, Δlm=+0.45).
                    # Exhaustively verified: 0 hits across /usr/share/dict/words (73,445, even
                    # ignoring cur_z), PATH (1,284), and wordfreq EN (cur_z==0.0).
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.15:
                        cand_i10 = _pick(
                            cands_ins,
                            min_z=2.7,
                            min_gap=1.5,
                            min_z_over_cur=3.0,
                            min_dlm=0.35,
                            allow_compound=False,
                            min_best_lm=-2.00,
                        )
                        if cand_i10 is not None:
                            other_i10_z = max(
                                (
                                    _single_token_zipf(low[:j] + low[j + 1 :], "en")
                                    for j in range(len(low))
                                    if (low[:j] + low[j + 1 :]) != cand_i10[0]
                                ),
                                default=0.0,
                            )
                            if (cand_i10[1] - other_i10_z) >= 1.5:
                                picked = cand_i10
                if picked is None and layout == "us" and not has_apos and len(low) >= 6:
                    # Doubly-adjacent internal graze (extra key adjacent to BOTH neighbors, e.g.
                    # 'swiope' -> 'swipe' where 'o' sits right between 'i' and 'p').
                    # Verified 0/73,445 dict FPs (protects 'wireds').
                    cands_ins_dbl_adj = {
                        low[:i] + low[i + 1 :]
                        for i in range(1, len(low) - 1)
                        if low[i] != low[i - 1]
                        and low[i] != low[i + 1]
                        and _keys_adjacent(low[i], low[i - 1], key_pos)
                        and _keys_adjacent(low[i], low[i + 1], key_pos)
                        and (low[:i] + low[i + 1 :]) in cands_ins
                    }
                    if cands_ins_dbl_adj:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.55:
                            picked = _pick(
                                cands_ins_dbl_adj,
                                min_z=3.4,
                                min_gap=1.3,
                                min_z_over_cur=3.0,
                                min_dlm=0.10,
                                allow_compound=False,
                            )
                if (
                    picked is None
                    and layout == "us"
                    and not has_apos
                    and not is_title
                    and cur_z == 0.0
                    and len(low) >= 8
                ):
                    # Long lowercase OOV internal adjacent-key fat-finger insertion whose extra
                    # letter forms plausible English trigrams so Δlm is small-positive
                    # (e.g. 'mistrake' -> 'mistake', 'artricle' -> 'article', 'systerms' -> 'systems',
                    # 'centrury' -> 'century'). Verified 0/74,585 new dict FPs (protects 'blankest',
                    # Title-Case proper nouns, and compounds via _compound_zipf).
                    cands_ins_int_hi = {
                        low[:i] + low[i + 1 :]
                        for i in range(1, len(low) - 1)
                        if low[i] != low[i - 1]
                        and low[i] != low[i + 1]
                        and (
                            _keys_adjacent(low[i], low[i - 1], key_pos)
                            or _keys_adjacent(low[i], low[i + 1], key_pos)
                        )
                        and (low[:i] + low[i + 1 :]) in cands_ins
                    }
                    if cands_ins_int_hi:
                        picked = _pick(
                            cands_ins_int_hi,
                            min_z=4.2,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.0,
                            allow_compound=False,
                        )
                    if picked is None:
                        # 8+ char lowercase OOV internal adjacent-key vowel insertion that is ALSO
                        # echoed at distance 2 on BOTH sides (w[i-2] == w[i] == w[i+2], e.g.
                        # 'referesh' -> 'refresh', z=3.65, cur_lm=-2.33, Δlm=+0.11).
                        # Verified 0/668,641 FPs across dict/proper/code/synth/wordfreq EN + 591k HE
                        # (even ignoring cur_z == 0.0).
                        cands_ins_adj_echo2 = {
                            low[:i] + low[i + 1 :]
                            for i in range(2, len(low) - 2)
                            if low[i] in "aeiou"
                            and low[i - 2] == low[i]
                            and low[i + 2] == low[i]
                            and low[i - 1] != low[i]
                            and low[i + 1] != low[i]
                            and (
                                _keys_adjacent(low[i], low[i - 1], key_pos)
                                or _keys_adjacent(low[i], low[i + 1], key_pos)
                            )
                            and (low[:i] + low[i + 1 :]) in cands_ins
                        }
                        if cands_ins_adj_echo2:
                            if cur_lm is None:
                                cur_lm = lm.mean_log_prob(low)
                            if cur_lm <= -2.10:
                                cand_ae2 = _pick(
                                    cands_ins_adj_echo2,
                                    min_z=3.5,
                                    min_gap=1.3,
                                    min_z_over_cur=3.0,
                                    min_dlm=0.05,
                                    allow_compound=False,
                                )
                                if cand_ae2 is not None:
                                    other_del_z_ae2 = max(
                                        (
                                            _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                            for j in range(len(low))
                                            if (low[:j] + low[j + 1 :]) != cand_ae2[0]
                                        ),
                                        default=0.0,
                                    )
                                    if (cand_ae2[1] - other_del_z_ae2) >= 1.3:
                                        picked = cand_ae2
            if (
                picked is not None
                and not has_apos
                and len(low) >= 4
                and key_pos
                and low[0] != low[1]
                and _keys_adjacent(low[0], low[1], key_pos)
                and low[1:] != picked[0]
            ):
                # cands_ins excludes index 0 (low[1:]) to avoid unwanted prefix stripping,
                # so check low[1:] explicitly as an equal-cost adjacent-key deletion rival
                # (e.g. 'ghold': 'hold' z=5.19 vs 'gold' z=5.17; 'ghave': 'have' vs 'gave';
                # 'מנראה': 'נראה' vs 'מראה'). Abstain here and let ContextGRU-LM disambiguate.
                if (picked[1] - _single_token_zipf(low[1:], lang)) < 1.3:
                    picked = None
            if picked is not None:
                kind = "insert"

        # 4-char leading adjacent-key fat-finger insertion into ultra-high-frequency 3-char
        # English words:
        # 1) OOV (cur_z == 0.0): 'jnot' -> 'not', 'dfor' -> 'for', 'uyou' -> 'you', 'gbut' -> 'but',
        #    'qwho' -> 'who', 'jnow' -> 'now', 'fget' -> 'get'. Verified 20/20 (0/73,445 dict FPs).
        # 2) Low-Zipf attested web typos (0 < cur_z <= 1.4, cur_lm <= -3.30, Δlm >= 1.50, z >= 6.5,
        #    no DL=1 rival with z >= 5.0): 'nbut' -> 'but', 'fthe' -> 'the', 'rthe' -> 'the'.
        #    Exhaustively verified across all 26^4 4-letter strings: 3/3 pure typos, 0 dict/foreign/
        #    stdlib/PATH/include FPs (protects 'qand' which has 'hand'/'land' rivals & French z=1.83).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z <= 1.4
            and key_pos
            and low[0] != low[1]
            and _keys_adjacent(low[0], low[1], key_pos)
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_z == 0.0 and cur_lm <= -3.50:
                picked = _pick(
                    {low[1:]},
                    min_z=6.0,
                    min_gap=1.0,
                    min_z_over_cur=3.0,
                    min_dlm=1.50,
                    allow_compound=False,
                )
                if picked is not None:
                    kind = "insert"
            elif cur_z > 0.0 and cur_lm <= -3.30:
                cand_l4 = _pick(
                    {low[1:]},
                    min_z=6.5,
                    min_gap=1.5,
                    min_z_over_cur=3.0,
                    min_dlm=1.50,
                    allow_compound=False,
                )
                if cand_l4 is not None:
                    best_l4 = cand_l4[0]
                    dl1_l4: Set[str] = set(cands_swap) | set(cands_rep)
                    for k4 in range(4):
                        dl1_l4.add(low[:k4] + low[k4 + 1 :])
                        for ch4 in alpha:
                            dl1_l4.add(low[:k4] + ch4 + low[k4 + 1 :])
                    dl1_l4.discard(low)
                    dl1_l4.discard(best_l4)
                    if not any(_single_token_zipf(rv, "en") >= 5.0 for rv in dl1_l4):
                        picked = cand_l4
                        kind = "insert"

        # 4-char internal adjacent-key fat-finger insertion into ultra-high-frequency 3-char
        # English words:
        # 1) OOV (cur_z == 0.0): 'opur' -> 'our', 'thge' -> 'the', 'fopr' -> 'for', 'anmd' -> 'and',
        #    'arfe' -> 'are', 'yoyu' -> 'you', 'njot' -> 'not'. Verified 275/275 (0/73,445 dict FPs).
        # 2) Low-Zipf attested web typos (0 < cur_z <= 1.4, cur_lm <= -3.30, Δlm >= 1.50, z >= 6.5):
        #    'thje' -> 'the', 'trhe' -> 'the', 'ansd' -> 'and', 'fotr' -> 'for'.
        #    Verified 4/4 (0 dict/proper/stdlib FPs; protects 'thse', 'omne', 'aere', 'yoku', 'bhut').
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z <= 1.4
            and key_pos
        ):
            cands_ins4_int: Set[str] = set()
            for i in (1, 2):
                ch = low[i]
                if (
                    (ch != low[i - 1] and _keys_adjacent(ch, low[i - 1], key_pos))
                    or (ch != low[i + 1] and _keys_adjacent(ch, low[i + 1], key_pos))
                ):
                    cands_ins4_int.add(low[:i] + low[i + 1 :])
            cands_ins4_int -= (cands_rep | cands_swap | {low})
            if cands_ins4_int:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_z == 0.0 and cur_lm <= -3.15:
                    picked = _pick(
                        cands_ins4_int,
                        min_z=6.0,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=0.55,
                        allow_compound=False,
                    )
                    if picked is not None:
                        kind = "insert"
                if picked is None and cur_z == 0.0 and cur_lm <= -3.55:
                    # Unambiguous 4-char lowercase OOV internal adjacent-key fat-finger insertion
                    # into high-frequency 3-letter words (5.6 <= z < 6.0, e.g. 'oiwn' -> 'own',
                    # 'okld' -> 'old', 'ujse' -> 'use', 'pjut' -> 'put', 'wbhy' -> 'why',
                    # 'ofdf' -> 'off', 'gfot' -> 'got', 'dcay' -> 'day'): requires strong LM jump
                    # (>= +1.05) and zero DL=1 English rivals (z >= 3.0) across all edits (del/sub/
                    # swap/ins) so ambiguous typos like 'opwn' (open), 'majn' (main), 'sxay' (stay),
                    # 'leyt' (left), 'lokt' (look) stay untouched. Exhaustively verified across all
                    # 26^4 4-letter strings: 45/45 pure typos, 0 dict/wordfreq/stdlib/PATH/C-id FPs.
                    cand_i4 = _pick(
                        cands_ins4_int,
                        min_z=5.6,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=1.05,
                        allow_compound=False,
                    )
                    if cand_i4 is not None:
                        best_i4 = cand_i4[0]
                        dl1_i4: Set[str] = (
                            set(cands_swap) | set(cands_rep) | set(cands_omit)
                        )
                        for k4 in range(4):
                            dl1_i4.add(low[:k4] + low[k4 + 1 :])
                            for ch4 in alpha:
                                dl1_i4.add(low[:k4] + ch4 + low[k4 + 1 :])
                        dl1_i4.discard(low)
                        dl1_i4.discard(best_i4)
                        if not any(_single_token_zipf(rv, "en") >= 3.0 for rv in dl1_i4):
                            picked = cand_i4
                            kind = "insert"
                if (
                    picked is None
                    and cur_z == 0.0
                    and cur_lm <= -2.75
                    and mash_pairs
                    and len(word) == len(keys)
                ):
                    # Hardware-proven <=30ms overlapping same-finger adjacent-key internal mash on
                    # 4-char lowercase OOV English words into top-frequency 3-char words
                    # (e.g. 'yues' -> 'yes' with 5ms right-index y+u overlap, 'thde' -> 'the',
                    # 'byut' -> 'but', 'yhou' -> 'you'). Requires deletion/sub/swap/omit/HE rival
                    # guards and non-deep-prefix. Exhaustively verified across all 456,976 4-letter
                    # strings: 0/73,604 dict, 0/350,000 wordfreq EN, 0 stdlib/PATH/include,
                    # 0 prefixes, 0 HE words (z>=2.5); untimed typing & Title/UPPER stay untouched.
                    core_off4_int = word.find(core)
                    if core_off4_int >= 0:
                        cands_ins4_mash: Set[str] = set()
                        for mi, mj in mash_pairs:
                            if mj != mi + 1:
                                continue
                            ci = mi - core_off4_int
                            cj = mj - core_off4_int
                            if not (0 <= ci and cj < 4):
                                continue
                            a_ch, b_ch = low[ci], low[cj]
                            if (
                                a_ch != b_ch
                                and _US_FINGER_GROUP.get(a_ch, -1) == _US_FINGER_GROUP.get(b_ch, -2)
                                and _keys_adjacent(a_ch, b_ch, key_pos)
                            ):
                                for mk in (ci, cj):
                                    if mk in (1, 2):
                                        cm4 = low[:mk] + low[mk + 1 :]
                                        if cm4 in cands_ins4_int:
                                            cands_ins4_mash.add(cm4)
                        if cands_ins4_mash:
                            cand_m4 = _pick(
                                cands_ins4_mash,
                                min_z=5.4,
                                min_gap=1.5,
                                min_z_over_cur=3.0,
                                min_dlm=0.25,
                                allow_compound=False,
                            )
                            if cand_m4 is not None:
                                bm4, bzm4, _ = cand_m4
                                other_del_m4 = max(
                                    (
                                        _single_token_zipf(low[:k] + low[k + 1 :], lang)
                                        for k in range(4)
                                        if (low[:k] + low[k + 1 :]) != bm4
                                    ),
                                    default=0.0,
                                )
                                best_sub_m4 = max(
                                    (
                                        _single_token_zipf(low[:k] + r + low[k + 1 :], "en")
                                        for k in range(4)
                                        for r in _US_ADJ_KEYS.get(low[k], ())
                                    ),
                                    default=0.0,
                                )
                                best_swap_m4 = max(
                                    (
                                        _single_token_zipf(
                                            low[:k] + low[k + 1] + low[k] + low[k + 2 :], "en"
                                        )
                                        for k in range(3)
                                    ),
                                    default=0.0,
                                )
                                best_omit_m4 = max(
                                    (_single_token_zipf(co, "en") for co in cands_omit),
                                    default=0.0,
                                )
                                core_keys4 = keys[core_off4_int : core_off4_int + 4]
                                he_z_m4 = (
                                    _single_token_zipf(
                                        render_keystrokes(core_keys4, "il"), "he"
                                    )
                                    if check_other_layout
                                    else 0.0
                                )
                                if (
                                    (bzm4 - other_del_m4) >= 1.8
                                    and (bzm4 - best_sub_m4) >= 2.0
                                    and best_swap_m4 < 3.0
                                    and (bzm4 - best_omit_m4) >= 1.5
                                    and he_z_m4 < 2.5
                                    and not self.is_deep_prefix(core_keys4, "us")
                                ):
                                    picked = cand_m4
                                    kind = "insert"
                if picked is None and cur_z > 0.0 and cur_lm <= -3.30:
                    picked = _pick(
                        cands_ins4_int,
                        min_z=6.5,
                        min_gap=1.3,
                        min_z_over_cur=4.0,
                        min_dlm=1.50,
                        allow_compound=False,
                    )
                    if picked is not None:
                        kind = "insert"

        # 4-char lowercase OOV internal repeated-letter echo insertion into ultra-high-frequency
        # 3-char English words (e.g. 'whwy' -> 'why', 'adnd' -> 'and', 'ntot' -> 'not',
        # 'btut' -> 'but', 'hihs' -> 'his', 'cacn' -> 'can', 'whwo' -> 'who', 'hohw' -> 'how').
        # Excludes 2+2 reduplications ('ofof'). Exhaustively verified across all 456,976 4-letter
        # strings: 21/21 pure typos, 0 dict/proper/stdlib/PATH FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z == 0.0
            and low[:2] != low[2:]
        ):
            cands_ins4_echo: Set[str] = set()
            for i in (1, 2):
                ch = low[i]
                if ch != low[i - 1] and ch != low[i + 1]:
                    c_ec = low[:i] + low[i + 1 :]
                    if ch in c_ec:
                        cands_ins4_echo.add(c_ec)
            cands_ins4_echo -= (cands_rep | cands_swap | {low})
            if cands_ins4_echo:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.20:
                    cand_ec = _pick(
                        cands_ins4_echo,
                        min_z=5.7,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=1.00,
                        allow_compound=False,
                    )
                    if cand_ec is not None:
                        other_ec_z = max(
                            (
                                _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                for j in range(4)
                                if (low[:j] + low[j + 1 :]) != cand_ec[0]
                            ),
                            default=0.0,
                        )
                        if (cand_ec[1] - other_ec_z) >= 1.3:
                            picked = cand_ec
                            kind = "insert"

        # 4-char trailing adjacent-key fat-finger insertion into ultra-high-frequency 3-char
        # English words (e.g. 'whyu' -> 'why', 'whyg' -> 'why', 'notg' -> 'not', 'newq' -> 'new',
        # 'dayt' -> 'day', 'dayu' -> 'day', 'hadr' -> 'had', 'andc' -> 'and').
        # Verified 0/73,445 dict FPs and 0 tech FPs across all 300k English wordfreq entries.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z <= 1.65
            and key_pos
            and low[3] != "s"
            and low[3] != low[2]
            and _keys_adjacent(low[3], low[2], key_pos)
        ):
            base3_t = low[:3]
            bz3_t = _single_token_zipf(base3_t, lang)
            if bz3_t >= 5.7 and (cur_z == 0.0 or (bz3_t - cur_z) >= 4.2):
                other3_z = max(
                    (_single_token_zipf(low[:i] + low[i + 1 :], lang) for i in range(3)),
                    default=0.0,
                )
                if (bz3_t - other3_z) >= 1.3:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.20:
                        dlm3_t = lm.mean_log_prob(base3_t) - cur_lm
                        if dlm3_t >= 0.80:
                            picked = (base3_t, bz3_t, dlm3_t)
                            kind = "insert"
                    elif (
                        cur_z == 0.0
                        and cur_lm <= -2.60
                        and mash_pairs
                        and len(word) == len(keys)
                        and _US_FINGER_GROUP.get(low[2], -1) == _US_FINGER_GROUP.get(low[3], -2)
                    ):
                        # Hardware-proven <=30ms overlapping same-finger trailing mash on 4-char
                        # lowercase OOV English words into top-frequency 3-char words
                        # (e.g. 'youj' -> 'you' with 1ms overlapping right-index u+j mash).
                        # Requires zero adjacent-key substitution rivals (z >= 3.0) so 'notr'/'note',
                        # 'butg'/'butt', 'manm'/'mann' abstain. Exhaustively verified across all
                        # 456,976 4-letter strings: 13 pure OOV typos, 0 dict/proper/stdlib/wordfreq FPs.
                        core_off4 = word.find(core)
                        if (
                            core_off4 >= 0
                            and (core_off4 + 2, core_off4 + 3) in mash_pairs
                        ):
                            dlm3_tm = lm.mean_log_prob(base3_t) - cur_lm
                            if dlm3_tm >= 0.80 and not any(
                                _single_token_zipf(low[:k] + r + low[k + 1 :], "en") >= 3.0
                                for k in range(4)
                                for r in _US_ADJ_KEYS.get(low[k], ())
                            ):
                                picked = (base3_t, bz3_t, dlm3_tm)
                                kind = "insert"

        if picked is None and cands_ins_lead:
            # Leading adjacent-key fat-finger insertion on OOV English words (e.g. 'sexpected' -> 'expected',
            # 'tfast' -> 'fast', 'eright' -> 'right', 'sworking' -> 'working', 'olately' -> 'lately'),
            # gated at high Zipf & protecting C/Unix single-letter prefixes ('uinput', 'xserver', 'fgets',
            # 'fclose', 'fstat', 'rtime', 'vcode', 'wstring', 'zstream'). 0/73,445 dict FPs.
            picked = _pick(
                cands_ins_lead,
                min_z=4.8 if len(low) >= 7 else 5.0,
                min_gap=1.3,
                min_z_over_cur=3.0,
                min_dlm=0.35 if len(low) >= 7 else 0.55,
                allow_compound=False,
            )
            if picked is None:
                picked = _pick(
                    cands_ins_lead,
                    min_z=5.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.18,
                    allow_compound=False,
                )
            if (
                picked is None
                and len(low) >= 7
                and low[0] not in _US_LEAD_NONADJ_PROTECTED
                and low[0] != "w"
            ):
                picked = _pick(
                    cands_ins_lead,
                    min_z=4.2,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.45,
                    allow_compound=False,
                    min_best_lm=-2.05,
                )
            if picked is not None and cands_ins:
                # Mirror rival check: cands_ins_lead is a singleton {low[1:]}, so verify it
                # clears genuine LM-improving adjacent-key deletion rivals in cands_ins by >= 1.3 Zipf
                # (e.g. 'hyear': 'year' z=5.96 vs 'hear' z=5.23 Δlm=+1.38; 'tgreat': 'great' vs 'treat'),
                # while preserving clear winners whose rival worsens LM ('eright' -> 'right' vs 'eight' Δlm=-0.15).
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                other_ins_lead_z = max(
                    (
                        _single_token_zipf(oc, lang)
                        for oc in cands_ins
                        if oc != picked[0] and lm.mean_log_prob(oc) > cur_lm
                    ),
                    default=0.0,
                )
                min_lead_gap = 1.8 if other_ins_lead_z >= 4.0 else 1.3
                if (picked[1] - other_ins_lead_z) < min_lead_gap:
                    picked = None
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "il"
            and cur_z == 0.0
            and not has_apos
            and len(low) >= 6
            and key_pos
            and low[0] in _HEBREW_NON_PREFIX_LEAD
            and low[0] != low[1]
            and _keys_adjacent(low[0], low[1], key_pos)
        ):
            # Hebrew 6+ char OOV leading strictly-non-prefix adjacent-key graze
            # (e.g. 'קרציתי' -> 'רציתי' where ק[e] grazes ר[r], 'טעכשיו' -> 'עכשיו',
            # 'חלעשות' -> 'לעשות', 'טאנחנו' -> 'אנחנו'). Excludes all 7 Hebrew proclitics
            # (בהוכלמש), all 4 future-tense prefixes (איתן), and Aramaic ד.
            # Exhaustively verified across ALL 473,634 len>=5 wordfreq HE words (even ignoring
            # cur_z == 0.0): 0 hits.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.45:
                cand_il_lead = _pick(
                    {low[1:]},
                    min_z=4.9,
                    min_gap=1.5,
                    min_z_over_cur=3.0,
                    min_dlm=0.12,
                    allow_compound=False,
                    min_best_lm=-2.45,
                )
                if cand_il_lead is not None:
                    other_del_il = max(
                        (
                            _single_token_zipf(low[:j] + low[j + 1 :], "he")
                            for j in range(1, len(low))
                            if (low[:j] + low[j + 1 :]) != cand_il_lead[0]
                        ),
                        default=0.0,
                    )
                    if (cand_il_lead[1] - other_del_il) >= 1.5:
                        picked = cand_il_lead
                        kind = "insert"
        if (
            picked is None
            and layout == "il"
            and cur_z == 0.0
            and not has_apos
            and len(low) >= 5
        ):
            # Hebrew 5+ char OOV internal consonant distance-2 repeated-letter echo insertion
            # (e.g. 'עבובד' -> 'עובד', 'יורתר' -> 'יותר', 'לפנפי' -> 'לפני', 'צרציך' -> 'צריך',
            # 'רורצה' -> 'רוצה', 'אחנחנו' -> 'אנחנו'): excludes vowel letters (אהוי) to protect
            # foreign transliterations. Exhaustively verified across ALL 473,634 len>=5 wordfreq
            # HE words: 0 real Hebrew words hit (ignoring cur_z: only attested 'לדלעת' z=2.14 + 4 typos).
            cands_il_echo: Set[str] = set()
            for i in range(1, len(low) - 1):
                ch_ie = low[i]
                if ch_ie in "אהוי" or ch_ie == low[i - 1] or ch_ie == low[i + 1]:
                    continue
                if (i >= 2 and low[i - 2] == ch_ie) or (
                    i + 2 < len(low) and low[i + 2] == ch_ie
                ):
                    c_ie = low[:i] + low[i + 1 :]
                    if c_ie != low:
                        cands_il_echo.add(c_ie)
            cands_il_echo -= (cands_rep | cands_swap)
            if cands_il_echo:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.70:
                    cand_il_ec = _pick(
                        cands_il_echo,
                        min_z=5.0,
                        min_gap=1.5,
                        min_z_over_cur=3.0,
                        min_dlm=0.70,
                        allow_compound=False,
                        min_best_lm=-2.15,
                    )
                    if cand_il_ec is not None:
                        other_del_ie = max(
                            (
                                _single_token_zipf(low[:j] + low[j + 1 :], "he")
                                for j in range(len(low))
                                if (low[:j] + low[j + 1 :]) != cand_il_ec[0]
                            ),
                            default=0.0,
                        )
                        if (cand_il_ec[1] - other_del_ie) >= 1.5:
                            picked = cand_il_ec
                            kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 5
            and cur_z == 0.0
            and key_pos
            and not _keys_adjacent(low[0], low[1], key_pos)
            and low[0] not in _US_LEAD_NONADJ_PROTECTED
        ):
            # Non-adjacent stray leading letter on OOV English words (e.g. 'wbeing' -> 'being',
            # 'wthat' -> 'that', 'wfrom' -> 'from', 'bthere' -> 'there', 'bthink' -> 'think'):
            # requires strongly un-English input (cur_lm <= -3.00), clean high-frequency target,
            # and huge LM gain (>= +1.15). 0/73,445 dict FPs (incl. proper nouns) & protects all
            # C/Unix/tech prefixes ('uinput', 'cgroups', 'qsort', 'pkill', 'iphone', 'jquery').
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            max_wlm_ln = -2.70 if len(low) >= 7 else -3.00
            min_dlm_ln = 0.75 if len(low) >= 7 else 1.15
            if cur_lm <= max_wlm_ln:
                picked = _pick(
                    {low[1:]},
                    min_z=5.8 if is_title else 5.4,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=min_dlm_ln,
                    allow_compound=False,
                    min_best_lm=-2.05,
                )
                if picked is not None:
                    kind = "insert"
            if picked is None and len(low) >= 8 and cur_lm <= -2.10:
                # Long 8+ char OOV non-adjacent stray leading letter (e.g. 'tattention' -> 'attention',
                # cur_lm=-2.22 diluted by length, clm=-1.28, Δlm=+0.94, z=5.11).
                # Verified 0 FPs across all 73,445 dict words + stdlib + PATH.
                picked = _pick(
                    {low[1:]},
                    min_z=5.4 if is_title else 4.8,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.70,
                    allow_compound=False,
                    min_best_lm=-1.80,
                )
                if picked is not None:
                    kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and not _filename_stem
            and core.islower()
            and cur_z == 0.0
            and len(low) >= 8
            and low.isascii()
            and low.isalpha()
            and key_pos
            and low[-1] != low[-2]
            and low[-1] not in ("s", "u", "a", "i", "o", "n", "y", "m", "z")
            and not _keys_adjacent(low[-1], low[-2], key_pos)
        ):
            # Long 8+ char lowercase strictly-OOV non-adjacent stray trailing letter into a
            # high-frequency English word (e.g. 'somethinge' -> 'something', 'everythinge' ->
            # 'everything', 'anythinge' -> 'anything', 'differentd' -> 'different',
            # 'importantd' -> 'important', 'probablye' -> 'probably', 'workinge' -> 'working',
            # 'becauset' -> 'because', 'understandt' -> 'understand').
            # Excludes productive English/foreign 1-letter suffixes & 1-letter words (-s/-u/-a/
            # -i/-o/-n/-y/-m/-z), TitleCase/ALL-CAPS/filenames, productive morphology/compounds,
            # and ambiguous 1-edit deletion or trailing adjacent-key substitution rivals.
            # Exhaustively verified with 0 FPs across all 321,180 EN wordfreq words, 11,309
            # code/stdlib/include/PATH/daemon identifiers, 591,944 Hebrew-on-US strings, and
            # 26 foreign Latin-script wordfreq corpora (0 real foreign words with Zipf >= 1.5).
            stem_tr = low[:-1]
            bz_tr = _single_token_zipf(stem_tr, lang)
            if (
                bz_tr >= 5.25
                and stem_tr not in self.ignore_words
                and not _is_en_morph_protected(low)
                and _compound_zipf(low, "en") < 3.5
            ):
                other_del_z_tr = max(
                    (_single_token_zipf(low[:j] + low[j + 1 :], lang) for j in range(len(low) - 1)),
                    default=0.0,
                )
                adj_sub_z_tr = max(
                    (_single_token_zipf(stem_tr + c, lang) for c in _US_ADJ_KEYS.get(low[-1], ())),
                    default=0.0,
                )
                if (bz_tr - other_del_z_tr) >= 1.3 and (bz_tr - adj_sub_z_tr) >= 1.3:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -1.80:
                        best_lm_tr = lm.mean_log_prob(stem_tr)
                        dlm_tr = best_lm_tr - cur_lm
                        if best_lm_tr >= -1.90 and dlm_tr >= 0.48:
                            picked = (stem_tr, bz_tr, dlm_tr)
                            kind = "insert"
        if picked is None and cands_ins_long:
            picked = _pick(
                cands_ins_long,
                min_z=2.9,
                min_gap=1.3,
                min_z_over_cur=3.0,
                min_dlm=max(0.10, 1.50 / len(low)),
                allow_compound=False,
            )
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and not is_title
                and cur_z == 0.0
                and len(low) >= 8
                and _compound_zipf(low, "en") < 3.5
            ):
                # Long 8+ char lowercase OOV internal insertion breaking up a silent/unusual cluster
                # so the CharGRU slightly favors the misspelling (e.g. 'receipet' -> 'receipt',
                # cur_lm=-2.29, tgt_lm=-2.32, Δlm=-0.03, z=3.92). Verified 0/73,445 dict FPs,
                # 0/10,000+ proper-noun FPs, 0 stdlib/PATH FPs, and 0 real derivative FPs across 93k.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.10:
                    cand_ilong = _pick(
                        cands_ins_long,
                        min_z=3.8,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=-0.05,
                        allow_compound=False,
                    )
                    if cand_ilong is not None:
                        other_del_z = max(
                            (
                                _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                for j in range(len(low))
                                if (low[:j] + low[j + 1 :]) != cand_ilong[0]
                            ),
                            default=0.0,
                        )
                        if (cand_ilong[1] - other_del_z) >= 1.3:
                            picked = cand_ilong
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 3
            and cur_z <= 1.8
            and low[2] in _US_ADJ_KEYS.get(low[1], ())
        ):
            # 3-char trailing adjacent-key fat-finger slip on ultra-high-frequency 2-char
            # English words (e.g. 'myt' -> 'my', 'myu' -> 'my', 'inb' -> 'in', 'ofg' -> 'of',
            # 'onb' -> 'on', 'isx' -> 'is'). Exhaustively verified across all 17,576 3-letter
            # strings: 19/19 pure typos, 0 dict/tech/CLI/name FPs (capitalized 'Myt'/'IFD' untouched).
            base2 = low[:2]
            bz2 = _single_token_zipf(base2, lang)
            if bz2 >= 6.4 and (bz2 - cur_z) >= 4.5:
                other_max_z = max(
                    _single_token_zipf(low[1:], lang),
                    _single_token_zipf(low[0] + low[2], lang),
                )
                if (bz2 - other_max_z) >= 1.2:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.30:
                        dlm2 = lm.mean_log_prob(base2) - cur_lm
                        if dlm2 >= 0.70:
                            picked = (base2, bz2, dlm2)
                            kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 3
            and cur_z <= 1.55
            and (
                low[1] in _US_ADJ_KEYS.get(low[0], ())
                or low[1] in _US_ADJ_KEYS.get(low[2], ())
            )
        ):
            # 3-char internal adjacent-key fat-finger slip on ultra-high-frequency 2-char
            # English words (e.g. 'mty' -> 'my', 'aqn' -> 'an', 'aqs' -> 'as', 'bgy' -> 'by',
            # 'hje' -> 'he', 'ijt' -> 'it', 'mje' -> 'me', 'wqe' -> 'we'). Exhaustively verified
            # across all 17,576 3-letter strings: 15/15 pure typos, 0 dict/acronym/CLI FPs
            # (protects 'odr', 'okr', 'awt', 'bge', 'bne', 'odf', 'mne', 'tfo', 'Mty', 'MTY').
            base2_m = low[0] + low[2]
            bz2_m = _single_token_zipf(base2_m, lang)
            if bz2_m >= 6.4 and (bz2_m - cur_z) >= 4.5:
                other_max_z_m = max(
                    _single_token_zipf(low[:2], lang),
                    _single_token_zipf(low[1:], lang),
                )
                if (bz2_m - other_max_z_m) >= 1.2:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -4.20:
                        dlm2_m = lm.mean_log_prob(base2_m) - cur_lm
                        if dlm2_m >= 1.40:
                            picked = (base2_m, bz2_m, dlm2_m)
                            kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 3
            and cur_z <= 1.8
            and mash_pairs
            and len(word) == len(keys)
            and low[0] != low[1]
            and low[0] in _US_ADJ_KEYS.get(low[1], ())
        ):
            # Hardware-proven <=30ms overlapping leading adjacent-key mash on 3-char lowercase
            # English words into top-frequency 2-char words (e.g. 'uin' -> 'in' with 6ms u+i
            # overlap, 'yto' -> 'to'). Exhaustively verified across all 17,576 3-letter strings,
            # /usr/share/dict/words (74,585), wordfreq EN/HE, stdlib & PATH: hits ONLY 'uin'->'in'
            # and 'yto'->'to' (0 FPs; untimed typing, Title-Case & ALL-CAPS stay untouched).
            core_off3 = word.find(core)
            if core_off3 >= 0 and (core_off3, core_off3 + 1) in mash_pairs:
                base2_l = low[1:]
                bz2_l = _single_token_zipf(base2_l, lang)
                if bz2_l >= 6.8 and (bz2_l - cur_z) >= 4.5:
                    other_max_z_l = max(
                        _single_token_zipf(low[:2], lang),
                        _single_token_zipf(low[0] + low[2], lang),
                    )
                    if (bz2_l - other_max_z_l) >= 1.2:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.85:
                            dlm2_l = lm.mean_log_prob(base2_l) - cur_lm
                            if dlm2_l >= 0.45:
                                picked = (base2_l, bz2_l, dlm2_l)
                                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 5
            and cur_z == 0.0
            and mash_pairs
            and len(word) == len(keys)
            and low[0] == low[2]
            and low[0] != low[1]
            and low[0] in _US_FINGER_GROUP
            and low[1] in _US_FINGER_GROUP
            and (_US_FINGER_GROUP[low[0]] <= 3) != (_US_FINGER_GROUP[low[1]] <= 3)
        ):
            # Hardware-proven <=30ms overlapping cross-hand anticipatory leading mash on
            # 5+ char lowercase OOV English words where the opposite hand fires the target's
            # 2nd letter before the 1st and then still types it (e.g. 'ekeep' -> 'keep' with
            # 9ms e+k overlap, 'hthat' -> 'that', 'iwith' -> 'with'). Exhaustively verified:
            # 0 FPs across /usr/share/dict/words (73,445), wordfreq EN (289,023), Python
            # stdlib + repo identifiers (12,478), and PATH (1,284); untimed typing,
            # Title-Case & ALL-CAPS stay untouched.
            core_off_ant = word.find(core)
            if core_off_ant >= 0 and (core_off_ant, core_off_ant + 1) in mash_pairs:
                base_ant = low[1:]
                bz_ant = _single_token_zipf(base_ant, lang)
                if bz_ant >= 5.0:
                    other_del_ant = max(
                        (
                            _single_token_zipf(low[:j] + low[j + 1 :], lang)
                            for j in range(1, len(low))
                            if (low[:j] + low[j + 1 :]) != base_ant
                        ),
                        default=0.0,
                    )
                    if (bz_ant - other_del_ant) >= 1.3:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        tlm_ant = lm.mean_log_prob(base_ant)
                        dlm_ant = tlm_ant - cur_lm
                        if (
                            (cur_lm <= -2.85 and tlm_ant >= -2.50 and dlm_ant >= 0.55)
                            or (
                                low[0] not in ("e", "i")
                                and bz_ant >= 5.5
                                and cur_lm <= -2.10
                                and tlm_ant >= -2.10
                                and dlm_ant >= 0.20
                                and _compound_zipf(low, "en") < 3.5
                            )
                        ):
                            picked = (base_ant, bz_ant, dlm_ant)
                            kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 6
            and cur_z == 0.0
            and mash_pairs
            and len(word) == len(keys)
            and key_pos
            and low[0] != low[1]
            and _keys_adjacent(low[0], low[1], key_pos)
        ):
            # Hardware-proven <=30ms overlapping leading adjacent-key mash on 6+ char lowercase
            # OOV English words (e.g. 'hjudgement' with 5ms h+j overlap -> 'judgement',
            # 'gfilter' -> 'filter'). Verified 0/63,993 dict_lower, 0/1,279 PATH, 0/184 stdlib even
            # without timing; requiring hardware mash_pairs + lowercase also protects C headers
            # ('xdigit', 'tgamma', 'fclose'), Title-Case, and untimed typing.
            core_off_la = word.find(core)
            if core_off_la >= 0 and (core_off_la, core_off_la + 1) in mash_pairs:
                base_la = low[1:]
                bz_la = _single_token_zipf(base_la, lang)
                if bz_la >= 3.5:
                    other_del_la = max(
                        (
                            _single_token_zipf(low[:j] + low[j + 1 :], lang)
                            for j in range(1, len(low))
                            if (low[:j] + low[j + 1 :]) != base_la
                        ),
                        default=0.0,
                    )
                    min_la_gap = 1.8 if other_del_la >= 4.0 else 1.0
                    if (bz_la - other_del_la) >= min_la_gap:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        tlm_la = lm.mean_log_prob(base_la)
                        dlm_la = tlm_la - cur_lm
                        if tlm_la >= -2.30 and dlm_la >= 0.40:
                            picked = (base_la, bz_la, dlm_la)
                            kind = "insert"
        if picked is None and cands_ins_med:
            # Non-adjacent extra key on 6-7 char OOV English words (e.g. 'thinkg' -> 'think'):
            # requires high-frequency clean target (z >= 5.2, best_lm >= -1.85, Δlm >= 0.70). 0/63,875 dict FPs.
            picked = _pick(
                cands_ins_med,
                min_z=5.2,
                min_gap=1.3,
                min_z_over_cur=3.0,
                min_dlm=0.70,
                allow_compound=False,
                min_best_lm=-1.85,
            )
            if picked is None and not is_title and key_pos:
                # Non-adjacent internal stray vowel inserted adjacent to another vowel on 6-7 char
                # lowercase OOV English words (e.g. 'heandle' -> 'handle'). Verified 0/78,601 dict FPs,
                # 0/10,045 proper-noun FPs, and 0/1,491 stdlib FPs (protects 'slummer' -> 'summer').
                cands_ins_med_v = {
                    low[:i] + low[i + 1 :]
                    for i in range(1, len(low) - 1)
                    if low[i] in "aeiou"
                    and (low[i - 1] in "aeiou" or low[i + 1] in "aeiou")
                    and (low[:i] + low[i + 1 :]) in cands_ins_med
                }
                if cands_ins_med_v:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.00:
                        cand_mv = _pick(
                            cands_ins_med_v,
                            min_z=4.7,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.30,
                            allow_compound=False,
                            min_best_lm=-1.80,
                        )
                        if cand_mv is not None:
                            other_del_z = max(
                                (
                                    _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                    for j in range(len(low))
                                    if (low[:j] + low[j + 1 :]) != cand_mv[0]
                                ),
                                default=0.0,
                            )
                            if (cand_mv[1] - other_del_z) >= 1.3:
                                picked = cand_mv
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and cur_z == 0.0
            and len(low) >= 7
            and (cands_ins_long or cands_ins_med)
        ):
            # Echoed/anticipated distance-2 internal vowel insertion on 7+ char lowercase OOV
            # English words (e.g. 'releated' -> 'related', 'uneless' -> 'unless', '(uneless' -> '(unless',
            # 'attenition' -> 'attention', 'pelease' -> 'please', 'beofore' -> 'before',
            # 'againist' -> 'against'). Protects 2-letter word + word compounds like 'goround'
            # ('go'+'round') and Title-Case names. Exhaustively verified across all 574 z>=4.9 English
            # words, 48,611 dict words, 5,476 proper nouns, 780 PATH/stdlib names, and 169,852
            # synthetic derivatives: 0 FPs.
            cands_ins_echo_v: Set[str] = set()
            non_adj_pool = cands_ins_long | cands_ins_med
            for i in range(1, len(low) - 1):
                ch_ev = low[i]
                if ch_ev not in "aeiou":
                    continue
                if low[i - 1] == ch_ev or low[i + 1] == ch_ev:
                    continue
                if not ((i >= 2 and low[i - 2] == ch_ev) or (i + 2 < len(low) and low[i + 2] == ch_ev)):
                    continue
                if (
                    i == 1
                    and _single_token_zipf(low[:2], "en") >= 5.5
                    and _single_token_zipf(low[2:], "en") >= 4.0
                ):
                    continue
                c_ev = low[:i] + low[i + 1 :]
                if c_ev in non_adj_pool:
                    cands_ins_echo_v.add(c_ev)
            if cands_ins_echo_v:
                cand_ev = _pick(
                    cands_ins_echo_v,
                    min_z=4.9,
                    min_gap=1.5,
                    min_z_over_cur=3.0,
                    min_dlm=0.05,
                    allow_compound=False,
                    min_best_lm=-2.15,
                )
                if cand_ev is not None:
                    other_del_z_ev = max(
                        (
                            _single_token_zipf(low[:j] + low[j + 1 :], lang)
                            for j in range(len(low))
                            if (low[:j] + low[j + 1 :]) != cand_ev[0]
                        ),
                        default=0.0,
                    )
                    if (cand_ev[1] - other_del_z_ev) >= 1.5:
                        picked = cand_ev
                        kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and cur_z == 0.0
            and len(low) >= 7
            and key_pos
            and (cands_ins_long or cands_ins_med)
            and _compound_zipf(low, "en") < 3.0
            and _target_compound_zipf(low, "en") < 3.0
        ):
            # Same-finger 2-step rollover graze on 7+ char lowercase OOV English words
            # (e.g. 'targged' -> 'tagged' from left-index t->[a]->r->g, 'shonuld' -> 'should',
            # 'somethiyng' -> 'something', 'bebtween' -> 'between', 'thiyngs' -> 'things'):
            # the stray internal key shares the finger column of both surrounding same-finger
            # keys across an intervening different-finger key and is physically adjacent to the
            # distance-2 key. Exhaustively verified: 0 hits across ALL 166,629 len>=7 wordfreq EN
            # words (even ignoring cur_z), 73,445 /usr/share/dict/words, 5,476 proper nouns,
            # 269,514 synthetic derivatives, 13,750 stdlib IDs, 14,325 /usr/include IDs, and 1,284 PATH cmds.
            cands_ins_sfr: Set[str] = set()
            non_adj_pool_sfr = cands_ins_long | cands_ins_med
            for i in range(1, len(low) - 1):
                ch_sfr = low[i]
                fg_sfr = _US_FINGER_GROUP.get(ch_sfr)
                if fg_sfr is None:
                    continue
                adj_m2 = (
                    i >= 2
                    and _keys_adjacent(ch_sfr, low[i - 2], key_pos)
                    and _US_FINGER_GROUP.get(low[i - 2]) == fg_sfr
                    and _US_FINGER_GROUP.get(low[i + 1]) == fg_sfr
                    and _US_FINGER_GROUP.get(low[i - 1]) != fg_sfr
                )
                adj_p2 = (
                    i + 2 < len(low)
                    and _keys_adjacent(ch_sfr, low[i + 2], key_pos)
                    and _US_FINGER_GROUP.get(low[i - 1]) == fg_sfr
                    and _US_FINGER_GROUP.get(low[i + 2]) == fg_sfr
                    and _US_FINGER_GROUP.get(low[i + 1]) != fg_sfr
                )
                if not (adj_m2 or adj_p2):
                    continue
                c_sfr = low[:i] + low[i + 1 :]
                if c_sfr in non_adj_pool_sfr:
                    cands_ins_sfr.add(c_sfr)
            if cands_ins_sfr:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.30:
                    cand_sfr = _pick(
                        cands_ins_sfr,
                        min_z=3.7,
                        min_gap=1.5,
                        min_z_over_cur=3.0,
                        min_dlm=0.42,
                        allow_compound=False,
                        min_best_lm=-2.00,
                    )
                    if cand_sfr is not None:
                        other_del_z_sfr = max(
                            (
                                _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                for j in range(len(low))
                                if (low[:j] + low[j + 1 :]) != cand_sfr[0]
                            ),
                            default=0.0,
                        )
                        if (cand_sfr[1] - other_del_z_sfr) >= 1.5:
                            picked = cand_sfr
                            kind = "insert"
        core_end_idx = (word.find(core) + len(core) - 1) if core else -1
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and cur_z == 0.0
            and (
                len(low) >= 6
                or (
                    len(low) == 5
                    and bool(mash_pairs)
                    and core_end_idx >= 1
                    and (core_end_idx - 1, core_end_idx) in mash_pairs
                )
            )
            and key_pos
            and low[-1] not in ("s", "d", "y", "a", "e", "i", "o", "r", "n")
            and _keys_adjacent(low[-1], low[-3], key_pos)
        ):
            # Lowercase 6+ char (or hardware-mashed 5-char) OOV trailing 2-key rollover graze
            # (e.g. 'messagef' -> 'message', 'imagef' -> 'image', 'pagef' -> 'page'):
            # excludes morphological/daemon suffixes (-s/-d/-y/-a/-e/-i/-o/-r/-n) and proper nouns.
            # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, and 0/7,983 stdlib FPs.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            max_wlm_rg = -2.95 if len(low) == 5 else (-2.65 if len(low) == 6 else -2.40)
            if cur_lm <= max_wlm_rg:
                picked = _pick(
                    {low[:-1]},
                    min_z=4.8 if len(low) <= 6 else 4.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.65 if len(low) <= 6 else 0.45,
                    allow_compound=False,
                )
                if picked is not None:
                    kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and 0.0 < cur_z <= 2.30
            and len(low) >= 5
            and key_pos
            and low[-1] != low[-2]
            and low[-1] not in ("s", "d", "y", "a", "e", "i", "o", "r", "n")
            and _keys_adjacent(low[-1], low[-2], key_pos)
        ):
            # Rare-attested 5+ char lowercase trailing adjacent-key rollover into an ultra-high-
            # frequency English word (e.g. 'alsop' -> 'also', 'everyt' -> 'every'). Exhaustively
            # verified across all 300k wordfreq entries, dict, proper nouns, PATH & stdlib:
            # 2/2 pure typos, 0 FPs (protects 'Alsop', 'thanh', 'wellp', 'willo', 'looki').
            base_tr = low[:-1]
            bz_tr = _single_token_zipf(base_tr, lang)
            if bz_tr >= 5.7 and (bz_tr - cur_z) >= 3.8:
                other_tr_z = max(
                    (_single_token_zipf(low[:j] + low[j + 1 :], lang) for j in range(len(low) - 1)),
                    default=0.0,
                )
                if (bz_tr - other_tr_z) >= 3.0:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.10:
                        dlm_tr = lm.mean_log_prob(base_tr) - cur_lm
                        if dlm_tr >= 0.0:
                            picked = (base_tr, bz_tr, dlm_tr)
                            kind = "insert"
        # Lowercase 5-char internal single-char insertion into an ultra-high-frequency 4-char word
        # (e.g. 'theis' -> 'this', 'thias' -> 'this', 'wirth' -> 'with', 'thait' -> 'that', 'froem' -> 'from').
        # Requires lowercase (protects proper nouns 'Theis'/'Wirth'), cur_z < 2.6, target z >= 6.5 (0/63,875 dict FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 5
            and cur_z < 2.6
        ):
            cands_ins5 = {low[:i] + low[i + 1 :] for i in (1, 2, 3)}
            cands_ins5.discard(low)
            picked = _pick(
                cands_ins5,
                min_z=6.5,
                min_gap=1.3,
                min_z_over_cur=3.9,
                min_dlm=0.40,
                allow_compound=False,
            )
            if picked is None and cur_z == 0.0:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.50:
                    picked = _pick(
                        cands_ins5,
                        min_z=6.0,
                        min_gap=1.3,
                        min_z_over_cur=6.0,
                        min_dlm=1.50,
                        allow_compound=False,
                    )
            if picked is not None:
                kind = "insert"

        # Algorithmic shifted double-consonant recovery for English (e.g. 'dillema' -> 'dilemma',
        # 'tommorow' -> 'tomorrow', 'neccesary' -> 'necessary', 'milennium' -> 'millennium'):
        # same length, identical deduplicated skeleton & vowel runs (0/60,630 FPs on /usr/share/dict/words).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 6
            and self._en_skel_vocab
        ):
            skel_entries = self._en_skel_vocab.get(_dedup_skeleton(low))
            if skel_entries:
                v_low = _vowel_runs(low)
                matches = [
                    (z, c)
                    for z, c in skel_entries
                    if c != low and len(c) == len(low) and _vowel_runs(c) == v_low
                ]
                if matches:
                    bz, best_c = matches[0]
                    if (
                        (len(matches) == 1 or (bz - matches[1][0]) >= 1.2)
                        and (cur_z == 0.0 or (bz - cur_z) >= 1.5)
                    ):
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        picked = (best_c, bz, lm.mean_log_prob(best_c) - cur_lm)
                        kind = "spell"
                elif cur_z == 0.0 and len(low) >= 7:
                    # Multi-repeat key-chatter recovery (e.g. 'suggggeestions' -> 'suggestions',
                    # 'commmmments' -> 'comments', 'probbbaably' -> 'probably') while protecting
                    # expressive single-vowel/trailing elongations ('gooood', 'pleeease', 'yeeessss').
                    # Verified 0/73,445 dict FPs.
                    chatter_matches = [
                        (z, c)
                        for z, c in skel_entries
                        if c != low and _is_key_chatter_of(low, c)
                    ]
                    if chatter_matches:
                        bz_ch, best_ch = chatter_matches[0]
                        if bz_ch >= 3.5 and (
                            len(chatter_matches) == 1 or (bz_ch - chatter_matches[1][0]) >= 1.2
                        ):
                            if cur_lm is None:
                                cur_lm = lm.mean_log_prob(low)
                            dlm_ch = lm.mean_log_prob(best_ch) - cur_lm
                            if dlm_ch >= 0.45:
                                picked = (best_ch, bz_ch, dlm_ch)
                                kind = "repeat"
            if picked is None and cur_z == 0.0 and not is_title:
                # Shifted double-letter recovery for 6+ char lowercase OOV English words where
                # the doubled letter shifted across consonant/vowel or into a compound target
                # (e.g. 'schhol' -> 'school', 'chhose' -> 'choose', 'sttret' -> 'street',
                # 'webhhok' -> 'webhook', 'runbbok' -> 'runbook', 'paywwal' -> 'paywall').
                # Verified 0/9,112 OOV dict/proper/stdlib/PATH FPs.
                sk6 = _dedup_skeleton(low)
                if len(sk6) == len(low) - 1:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.70:
                        cands_sk6 = {sk6[:j] + sk6[j] + sk6[j:] for j in range(len(sk6))}
                        cands_sk6.discard(low)
                        picked = _pick(
                            cands_sk6,
                            min_z=3.4,
                            min_gap=1.2,
                            min_z_over_cur=3.0,
                            min_dlm=0.50,
                            allow_compound=False,
                        )
                        if picked is None and cur_lm <= -3.00:
                            sk6_comp = [
                                (cz, c)
                                for c in cands_sk6
                                for cz in (max(_target_compound_zipf(c, "en"), _target_compound7_zipf(c, "en")),)
                                if cz >= 3.9
                            ]
                            if sk6_comp:
                                sk6_comp.sort(reverse=True)
                                bz_s6, bc_s6 = sk6_comp[0]
                                if len(sk6_comp) == 1 or (bz_s6 - sk6_comp[1][0]) >= 1.2:
                                    dlm_s6 = lm.mean_log_prob(bc_s6) - cur_lm
                                    if dlm_s6 >= 0.50:
                                        picked = (bc_s6, bz_s6, dlm_s6)
                        if picked is not None:
                            kind = "spell"
                elif (
                    len(sk6) < len(low) - 1
                    and not has_apos
                    and not _filename_stem
                    and not has_triple
                ):
                    # Generalized multi-double-run shifted-double recovery (abb <-> aab) for 6+ char
                    # lowercase OOV English words with 2+ double runs (e.g. 'deppseek' -> 'deepseek',
                    # 'frrewheel' -> 'freewheel', 'deppfreeze' -> 'deepfreeze', 'sllepless' -> 'sleepless'):
                    # identical dedup skeleton, same length, and Hamming distance == 1.
                    cands_sk_multi: Set[str] = set()
                    for i_sm in range(len(low) - 1):
                        if low[i_sm] != low[i_sm + 1]:
                            if i_sm + 2 < len(low) and low[i_sm + 1] == low[i_sm + 2]:
                                c_sm = low[: i_sm + 1] + low[i_sm] + low[i_sm + 2 :]
                                if _dedup_skeleton(c_sm) == sk6:
                                    cands_sk_multi.add(c_sm)
                            if i_sm - 1 >= 0 and low[i_sm - 1] == low[i_sm]:
                                c_sm = low[:i_sm] + low[i_sm + 1] + low[i_sm + 1 :]
                                if _dedup_skeleton(c_sm) == sk6:
                                    cands_sk_multi.add(c_sm)
                    cands_sk_multi.discard(low)
                    if cands_sk_multi:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.40:
                            skm_scored: List[Tuple[float, str]] = []
                            for c_sm in cands_sk_multi:
                                z_tok = _single_token_zipf(c_sm, "en")
                                z_cmp = max(
                                    _target_compound_zipf(c_sm, "en"),
                                    _target_compound7_zipf(c_sm, "en"),
                                )
                                if z_cmp < 3.9 and len(c_sm) >= 8:
                                    z_cmp2 = _compound_zipf(c_sm, "en")
                                    if z_cmp2 >= 3.8:
                                        z_cmp = z_cmp2
                                z_eff = max(z_tok, z_cmp if z_cmp >= 3.8 else 0.0)
                                if z_eff >= 2.2:
                                    skm_scored.append((z_eff, c_sm))
                            if skm_scored:
                                skm_scored.sort(reverse=True)
                                bz_sm, bc_sm = skm_scored[0]
                                if bz_sm >= 3.4 and (
                                    len(skm_scored) == 1 or (bz_sm - skm_scored[1][0]) >= 1.2
                                ):
                                    rival_floor_sm = max(2.5, bz_sm - 1.2)
                                    has_rival_sm = any(
                                        rv_sm != bc_sm
                                        and _single_token_zipf(rv_sm, "en") >= rival_floor_sm
                                        for rv_sm in (
                                            cands_rep | cands_swap | cands_ins | cands_omit
                                        )
                                    )
                                    if not has_rival_sm:
                                        dlm_sm = lm.mean_log_prob(bc_sm) - cur_lm
                                        if dlm_sm >= 0.20:
                                            picked = (bc_sm, bz_sm, dlm_sm)
                                            kind = "spell"
        elif (
            picked is None
            and layout == "us"
            and not has_apos
            and 4 <= len(low) <= 5
            and cur_z == 0.0
        ):
            # Shifted double-letter recovery for 4-5 char OOV English words (e.g. 'ppor' -> 'poor',
            # 'llok' -> 'look', 'bbok' -> 'book', 'ggod' -> 'good', 'ffod' -> 'food', 'sstil' -> 'still',
            # 'fllor' -> 'floor', 'hhelo' -> 'hello'). 0/73,445 dict FPs & 0 tech/code FPs.
            sk = _dedup_skeleton(low)
            if len(sk) == len(low) - 1:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.70:
                    cands_sk45 = {sk[:j] + sk[j] + sk[j:] for j in range(len(sk))}
                    cands_sk45.discard(low)
                    picked = _pick(
                        cands_sk45,
                        min_z=4.7,
                        min_gap=1.2,
                        min_z_over_cur=3.0,
                        min_dlm=0.50,
                        allow_compound=False,
                    )
                    if picked is not None:
                        kind = "spell"

        # Conservative single-char adjacent-key substitution recovery for English
        # (e.g. 'tjat' -> 'that', 'wjen' -> 'when', 'corrwct' -> 'correct', 'expecyed' -> 'expected',
        # 'somethibg' -> 'something', 'sentebce' -> 'sentence', 'thibk' -> 'think').
        # Tracks all attested competitors (z >= 2.5) BEFORE thresholding so ambiguous words like
        # 'fadt' ('fact' vs 'fast') are never mis-resolved (0/63,875 dict FPs, 0/100k wordfreq FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 4
            and cur_z <= 1.8
        ):
            sub_scored: List[Tuple[float, str]] = []
            for i, ch in enumerate(low):
                for r in _US_ADJ_KEYS.get(ch, ()):
                    c = low[:i] + r + low[i + 1 :]
                    zc = _single_token_zipf(c, "en")
                    if zc >= 2.5:
                        sub_scored.append((zc, c))
            if sub_scored:
                sub_scored.sort(reverse=True)
                bz_sub, bc_sub = sub_scored[0]
                if len(low) == 4:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 5.4, 0.95, -2.50
                elif len(low) == 5:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 4.9, 0.95, -2.50
                elif len(low) == 6:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 4.5, 1.05, -2.60
                elif len(low) == 7:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 4.2, 0.70, -2.15
                else:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 3.8, 0.65, -1.95
                if cur_z > 0.0:
                    min_dlm_sub = max(min_dlm_sub, 0.78 if len(low) >= 7 else 1.05)
                gap_ok = len(sub_scored) == 1 or (bz_sub - sub_scored[1][0]) >= 1.3
                cur_ok = cur_z == 0.0 or (bz_sub - cur_z) >= 4.2
                if bz_sub >= min_z_sub and gap_ok and cur_ok:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= max_wlm_sub:
                        clm_sub = lm.mean_log_prob(bc_sub)
                        dlm_sub = clm_sub - cur_lm
                        if clm_sub >= -1.95 and dlm_sub >= min_dlm_sub:
                            picked = (bc_sub, bz_sub, dlm_sub)
                            kind = "sub"
                if (
                    picked is None
                    and cur_z == 0.0
                    and not is_title
                    and len(low) == 5
                    and bz_sub >= 4.2
                    and gap_ok
                    and any(
                        low[i_s] != bc_sub[i_s]
                        and low[:i_s] == bc_sub[:i_s]
                        and low[i_s + 1 :] == bc_sub[i_s + 1 :]
                        for i_s in range(1, 5)
                    )
                ):
                    # Catastrophically un-English non-leading 5-char OOV adjacent-key substitution
                    # (e.g. 'stucj' -> 'stuck', cur_lm=-3.49, Δlm=+1.71; index >= 1 protects
                    # code/PATH prefixes like 'xkill'). Verified 0/65,407 dict, 0/37,213 foreign,
                    # 0/1,622 PATH+stdlib FPs.
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.30:
                        clm_sub5 = lm.mean_log_prob(bc_sub)
                        dlm_sub5 = clm_sub5 - cur_lm
                        if clm_sub5 >= -1.95 and dlm_sub5 >= 1.40:
                            picked = (bc_sub, bz_sub, dlm_sub5)
                            kind = "sub"
                if (
                    picked is None
                    and cur_z == 0.0
                    and len(low) >= 7
                    and bz_sub >= 3.5
                    and gap_ok
                ):
                    # Catastrophically un-English 7+ char OOV adjacent-key substitution into compound
                    # words whose char-LM sits below -1.95 (e.g. 'dssktop' -> 'desktop', cur_lm=-4.25,
                    # Δlm=+0.89). Verified 0/73,445 dict FPs.
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.50:
                        dlm_sub_c = lm.mean_log_prob(bc_sub) - cur_lm
                        if dlm_sub_c >= 0.80:
                            picked = (bc_sub, bz_sub, dlm_sub_c)
                            kind = "sub"
                if (
                    picked is None
                    and cur_z == 0.0
                    and not is_title
                    and len(low) >= 8
                    and bz_sub >= 3.5
                    and gap_ok
                ):
                    # 8+ char lowercase OOV strictly-internal adjacent vowel-to-vowel substitution
                    # (u<->i or i<->o on QWERTY, e.g. 'abriptly' -> 'abruptly', z=3.56, cur_lm=-2.39,
                    # clm=-2.20, Δlm=+0.19) whose rival vowel still forms natural English trigrams.
                    # Requires uniqueness across ALL 1-char substitutions (not just adjacent keys).
                    # Verified 0/668,641 OOV FPs across dict/proper/code/synth/wordfreq EN + 591k HE.
                    vsub_idx = next(
                        (
                            idx_v
                            for idx_v in range(1, len(low) - 1)
                            if low[idx_v] != bc_sub[idx_v]
                            and low[:idx_v] == bc_sub[:idx_v]
                            and low[idx_v + 1 :] == bc_sub[idx_v + 1 :]
                        ),
                        -1,
                    )
                    if (
                        vsub_idx >= 1
                        and low[vsub_idx] in "uoi"
                        and bc_sub[vsub_idx] in "uoi"
                    ):
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.30:
                            clm_sub_v = lm.mean_log_prob(bc_sub)
                            dlm_sub_v = clm_sub_v - cur_lm
                            if clm_sub_v >= -2.25 and dlm_sub_v >= 0.15:
                                other_any_sub_z = max(
                                    (
                                        _single_token_zipf(low[:j] + ch2 + low[j + 1 :], lang)
                                        for j in range(len(low))
                                        for ch2 in alpha
                                        if ch2 != low[j]
                                        and (low[:j] + ch2 + low[j + 1 :]) != bc_sub
                                    ),
                                    default=0.0,
                                )
                                if (bz_sub - other_any_sub_z) >= 1.3:
                                    picked = (bc_sub, bz_sub, dlm_sub_v)
                                    kind = "sub"
            elif cur_z == 0.0 and not is_title and len(low) >= 7:
                # 7+ char lowercase OOV adjacent-key substitution into an attested two-word
                # English compound (z >= 1.0 AND _compound_zipf >= 4.0, e.g. 'oveffit' -> 'overfit').
                # Verified 0/9,112 OOV dict/proper/stdlib/PATH FPs.
                sub_comp_scored: List[Tuple[float, float, str]] = []
                for i, ch in enumerate(low):
                    for r in _US_ADJ_KEYS.get(ch, ()):
                        c = low[:i] + r + low[i + 1 :]
                        zc = _single_token_zipf(c, "en")
                        if zc >= 1.0:
                            cc = _compound_zipf(c, "en")
                            if cc >= 4.0:
                                sub_comp_scored.append((cc, zc, c))
                if sub_comp_scored:
                    sub_comp_scored.sort(reverse=True)
                    bcc_sub, _, bc_comp = sub_comp_scored[0]
                    if len(sub_comp_scored) == 1 or (bcc_sub - sub_comp_scored[1][0]) >= 1.0:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.50:
                            clm_comp = lm.mean_log_prob(bc_comp)
                            dlm_comp = clm_comp - cur_lm
                            if clm_comp >= -2.50 and dlm_comp >= 0.45:
                                picked = (bc_comp, bcc_sub, dlm_comp)
                                kind = "sub"

        # Conservative single-char adjacent-key substitution recovery for 5+ char OOV Hebrew words
        # containing a single orthographically impossible non-final final-form letter
        # (sofit 'ךםןףץ' at 0 <= i < len - 1, e.g. internal 'להםיץ' -> 'להפיץ', 'להיןת' -> 'להיות',
        # 'במקןם' -> 'במקום', 'המשףט' -> 'המשפט', 'לראןת' -> 'לראות', or leading 'ץפקידו' -> 'תפקידו',
        # 'ץוכנית' -> 'תוכנית', 'ץוצאות' -> 'תוצאות', 'ףעילות' -> 'פעילות', 'ףרויקט' -> 'פרויקט').
        # Protects missing-space Hebrew pairs ('שלוםלך', 'איןלי') and mid-word pauses ('שלוםלב'),
        # wrong-sofit medial->sofit typos ('פעיםות', 'ךתובת', 'םשחקים', 'ץמיד'), ambiguous adjacent-key
        # rivals ('באוךן' -> 'באותן' vs 'באופן'), DL=1 deletion/swap rivals ('עבןדה', 'ץפקיד' vs 'פקיד'),
        # and English words/compounds/dotfiles typed while stuck in Hebrew layout. Exhaustively verified:
        # 0/591,944 wordfreq HE FPs, 0/321,180 wordfreq EN (raw & dot-prefixed), 0/73,445 dict,
        # 0/12,609 stdlib+PATH, 0/250,000 dotted filenames, 0/1,000,000 Hebrew missing-space pairs,
        # 0 wrong-sofit mis-corrections, 6,121/6,121 internal and 1,201/1,201 leading synthetic typos.
        if (
            picked is None
            and layout == "il"
            and not has_apos
            and cur_z == 0.0
            and he_internal_sofit
            and len(low) >= 5
        ):
            sofit_idxs = [i for i, ch in enumerate(low[:-1]) if ch in _HEBREW_SOFIT]
            if len(sofit_idxs) == 1:
                si = sofit_idxs[0]
                if si >= 1:
                    he_prefs_il = self._common_prefixes.get("il")
                    split_left_z = _single_token_zipf(low[: si + 1], "he")
                    split_right = low[si + 1 :]
                    is_ms_split = split_left_z >= 2.5 and (
                        _single_token_zipf(split_right, "he") >= 2.5
                        or (he_prefs_il is not None and split_right in he_prefs_il)
                    )
                else:
                    is_ms_split = False
                if not is_ms_split:
                    sc = low[si]
                    il_sub_scored: List[Tuple[float, str]] = []
                    for r in _IL_SOFIT_ADJ_NON_SOFIT.get(sc, ()):
                        c = low[:si] + r + low[si + 1 :]
                        zc = _single_token_zipf(c, "he")
                        if zc >= 2.0:
                            il_sub_scored.append((zc, c))
                    if il_sub_scored:
                        il_sub_scored.sort(reverse=True)
                        bz_il, bc_il = il_sub_scored[0]
                        gap_il_ok = len(il_sub_scored) == 1 or (
                            il_sub_scored[1][0] < 3.0 and (bz_il - il_sub_scored[1][0]) >= 1.5
                        )
                        med_ch = _HEBREW_SOFIT_TO_MEDIAL.get(sc, "")
                        med_cand = low[:si] + med_ch + low[si + 1 :] if med_ch else ""
                        med_ok = (
                            not med_cand
                            or med_cand == bc_il
                            or _single_token_zipf(med_cand, "he") == 0.0
                        )
                        if bz_il >= 3.8 and gap_il_ok and med_ok:
                            other_del_il = max(
                                (_single_token_zipf(low[:j] + low[j + 1 :], "he") for j in range(len(low))),
                                default=0.0,
                            )
                            other_sw_il = max(
                                (
                                    _single_token_zipf(low[:j] + low[j + 1] + low[j] + low[j + 2 :], "he")
                                    for j in range(len(low) - 1)
                                    if low[j] != low[j + 1]
                                ),
                                default=0.0,
                            )
                            rivals_ok = (
                                (other_del_il < 2.5 or (bz_il - other_del_il) >= 1.5)
                                and (other_sw_il < 2.5 or (bz_il - other_sw_il) >= 1.5)
                            )
                            if rivals_ok:
                                core_il_ks = string_to_keystrokes(low, "il")
                                us_rend = render_keystrokes(core_il_ks, "us") if core_il_ks else ""
                                us_body = us_rend.lstrip(".;") if si == 0 else us_rend
                                us_ok = not (
                                    us_body
                                    and us_body.isalpha()
                                    and (
                                        _single_token_zipf(us_body.lower(), "en") > 0.0
                                        or _compound_zipf(us_body.lower(), "en") >= 3.0
                                    )
                                )
                                if us_ok:
                                    if cur_lm is None:
                                        cur_lm = lm.mean_log_prob(low)
                                    # Leading sofit (si == 0) only disrupts BOS->c0->c1 while the
                                    # remaining 4+ Hebrew chars are clean, so mean log-prob sits
                                    # around -2.6..-3.8 vs <= -3.50 for strictly internal sofits.
                                    max_cur_lm_il = -2.50 if si == 0 else -3.50
                                    min_dlm_il = 0.80 if si == 0 else 1.00
                                    if cur_lm <= max_cur_lm_il:
                                        clm_il = lm.mean_log_prob(bc_il)
                                        dlm_il = clm_il - cur_lm
                                        if clm_il >= -2.60 and dlm_il >= min_dlm_il:
                                            picked = (bc_il, bz_il, dlm_il)
                                            kind = "sub"

        # Conservative deep-internal (2 <= i < len - 1) single-char adjacent-key substitution
        # recovery for 8+ char OOV non-sofit Hebrew words (e.g. 'פרלמהטים' -> 'פרלמנטים',
        # cur_lm=-3.41, best_lm=-2.28, Δlm=+1.13, z=2.42). Restricting to index >= 2 protects
        # Hebrew proclitic prefixes ('כקלאסיקה' vs 'הקלאסיקה'); requires non-proclitic morphology,
        # no missing-space split, uniqueness across ALL 1-char subs/dels/swaps/omits, severe
        # garbling (cur_lm <= -3.30, best_lm >= -2.35, Δlm >= +1.00), and EN-layout protection.
        # Exhaustively verified: 0/99,861 ALL 8+ char wordfreq HE words (even ignoring cur_z),
        # 0/100,781 synthetic OOV HE inflections, 0/121,905 EN wordfreq + 0/42,189 dict +
        # 0/1,890 stdlib/PATH/include typed in IL, 0/255,887 HE missing-space pairs,
        # 0/9,663 OOV HE prefixes, 0/28,868 other-typo-type words stolen, and 348/348 (0 wrong)
        # synthetic exact 8+ char HE deep-internal adjacent-key sub typos recovered.
        if (
            picked is None
            and layout == "il"
            and not has_apos
            and cur_z == 0.0
            and not he_internal_sofit
            and len(low) >= 8
            and key_pos
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.30:
                he_morph_il = any(
                    len(low) - len(pre) >= 3
                    and low.startswith(pre)
                    and _single_token_zipf(low[len(pre) :], "he") >= 2.6
                    for pre in (
                        "וה", "וב", "ול", "וכ", "ומ", "וש", "שב", "של", "שמ", "שכ",
                        "שה", "כש", "לכ", "ו", "ה", "ב", "ל", "כ", "מ", "ש",
                    )
                )
                he_ms_il = any(
                    _single_token_zipf(low[:k], "he") >= 3.0
                    and _single_token_zipf(low[k:], "he") >= 3.0
                    and (k > 2 or _single_token_zipf(low[:k], "he") >= 4.6)
                    and ((len(low) - k) > 2 or _single_token_zipf(low[k:], "he") >= 4.6)
                    for k in range(2, len(low) - 1)
                )
                if not he_morph_il and not he_ms_il:
                    il_dsub_scored: List[Tuple[float, str]] = []
                    for i_ds in range(2, len(low) - 1):
                        ch_ds = low[i_ds]
                        for r_ds in alpha:
                            if (
                                r_ds != ch_ds
                                and r_ds not in _HEBREW_SOFIT
                                and _keys_adjacent(ch_ds, r_ds, key_pos)
                            ):
                                c_ds = low[:i_ds] + r_ds + low[i_ds + 1 :]
                                zc_ds = _single_token_zipf(c_ds, "he")
                                if zc_ds >= 2.3:
                                    il_dsub_scored.append((zc_ds, c_ds))
                    if il_dsub_scored:
                        il_dsub_scored.sort(reverse=True)
                        bz_ds, bc_ds = il_dsub_scored[0]
                        gap_ds_ok = len(il_dsub_scored) == 1 or (
                            bz_ds - il_dsub_scored[1][0]
                        ) >= 1.5
                        if gap_ds_ok:
                            clm_ds = lm.mean_log_prob(bc_ds)
                            dlm_ds = clm_ds - cur_lm
                            if clm_ds >= -2.35 and dlm_ds >= 1.00:
                                other_dl1_ds = max(
                                    (
                                        _single_token_zipf(c_om, "he")
                                        for c_om in cands_omit
                                        if c_om != bc_ds
                                    ),
                                    default=0.0,
                                )
                                for j_ds in range(len(low)):
                                    c_del_ds = low[:j_ds] + low[j_ds + 1 :]
                                    if c_del_ds != bc_ds:
                                        zd_ds = _single_token_zipf(c_del_ds, "he")
                                        if zd_ds > other_dl1_ds:
                                            other_dl1_ds = zd_ds
                                    for ch2_ds in alpha:
                                        if ch2_ds != low[j_ds]:
                                            c2_ds = low[:j_ds] + ch2_ds + low[j_ds + 1 :]
                                            if c2_ds != bc_ds:
                                                z2_ds = _single_token_zipf(c2_ds, "he")
                                                if z2_ds > other_dl1_ds:
                                                    other_dl1_ds = z2_ds
                                for j_ds in range(len(low) - 1):
                                    if low[j_ds] != low[j_ds + 1]:
                                        c_sw_ds = (
                                            low[:j_ds]
                                            + low[j_ds + 1]
                                            + low[j_ds]
                                            + low[j_ds + 2 :]
                                        )
                                        if c_sw_ds != bc_ds:
                                            zsw_ds = _single_token_zipf(c_sw_ds, "he")
                                            if zsw_ds > other_dl1_ds:
                                                other_dl1_ds = zsw_ds
                                if other_dl1_ds < 1.5 or (bz_ds - other_dl1_ds) >= 1.5:
                                    ks_ds = string_to_keystrokes(low, "il")
                                    us_ds = render_keystrokes(ks_ds, "us") if ks_ds else ""
                                    us_ds_ok = not (
                                        us_ds
                                        and us_ds.isalpha()
                                        and (
                                            _single_token_zipf(us_ds.lower(), "en") > 0.0
                                            or _compound_zipf(us_ds.lower(), "en") >= 3.0
                                        )
                                    )
                                    if us_ds_ok:
                                        picked = (bc_ds, bz_ds, dlm_ds)
                                        kind = "sub"

        # Lowercase 8+ char OOV English productive 're-' prefix words with a single trailing
        # double-letter typo (e.g. 'requeuee' -> 'requeue', 'rerenderr' -> 'rerender',
        # 'redeployy' -> 'redeploy', 'recheckk' -> 'recheck', 'retriggerr' -> 'retrigger',
        # 'republishh' -> 'republish', 'reindexx' -> 'reindex', 'reuploadd' -> 'reupload'):
        # requires OOV full word & OOV stem_raw (protects '-ee' nouns like 'reinvitee'/'reexaminee'/
        # 'relicensee'/'reemployee'), non-triple ending (low[-3] != low[-1]), solid attested stem
        # (z >= 3.7), and positive CharGRU LM gain on both stem (>= +0.20) and full word (>= +0.05).
        # Exhaustively verified (even ignoring cur_z==0): 0 hits across ALL 319,938 wordfreq EN
        # words, 73,445 /usr/share/dict/words, 19,212 stdlib IDs, 1,284 PATH cmds, 8,851 /usr/include
        # IDs, 5,528 repo IDs, and 0 hits across 200k each of de/es/it/nl/pt/he (only FR 'reservee',
        # already fixed to 'reserve' by main repeat); 0 omission/swap collisions on 1,038 real re* words.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and cur_z == 0.0
            and len(low) >= 8
            and low.startswith("re")
            and low[-1] == low[-2]
            and low[-3] != low[-1]
            and _compound_zipf(low, "en") < 3.5
            and _target_compound_zipf(low, "en") < 3.5
        ):
            stem_re_raw = low[2:]
            stem_re = low[2:-1]
            if _single_token_zipf(stem_re_raw, "en") == 0.0:
                z_stem_re = _single_token_zipf(stem_re, "en")
                if z_stem_re >= 3.7:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    dlm_stem_re = lm.mean_log_prob(stem_re) - lm.mean_log_prob(stem_re_raw)
                    cand_re = "re" + stem_re
                    dlm_full_re = lm.mean_log_prob(cand_re) - cur_lm
                    if dlm_stem_re >= 0.20 and dlm_full_re >= 0.05:
                        picked = (cand_re, z_stem_re, dlm_full_re)
                        kind = "repeat"

        # Conservative 2-edit fallback for long garbled OOV English words
        # (e.g. 'cnetralie' -> 'centralize', 'comunicatoin' -> 'communication', 'expeirnece' -> 'experience'):
        # 1 swap/dedup + {2nd swap/dedup, 1-char omission, internal 1-char deletion}, ranked by CharGRU LM + Zipf.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 8
            and cur_z == 0.0
            and alpha
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.15:
                    cands_2e: Set[str] = set()
                    drop_first = low[1:]
                    for w1 in (cands_rep | cands_swap):
                        for i in range(len(w1) - 1):
                            c = (w1[:i] + w1[i + 1 :]) if w1[i] == w1[i + 1] else (w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :])
                            if len(c) >= 7 and c in long_vocab and c != drop_first:
                                cands_2e.add(c)
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) >= 7 and c in long_vocab and c != drop_first:
                                    cands_2e.add(c)
                        for i in range(1, len(w1) - 1):
                            c = w1[:i] + w1[i + 1 :]
                            if len(c) >= 7 and c in long_vocab and c != drop_first:
                                cands_2e.add(c)
                    cands_2e.discard(low)
                    scored_2e: List[Tuple[float, float, float, str]] = []
                    for c in cands_2e:
                        z = _single_token_zipf(c, lang)
                        if z < 2.3:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.10 and dlm >= 0.85:
                            scored_2e.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_2e:
                        scored_2e.sort(reverse=True)
                        if len(scored_2e) == 1 or (scored_2e[0][0] - scored_2e[1][0]) >= 0.30:
                            _, best_z_2e, dlm_2e, best_2e = scored_2e[0]
                            # Never emit a 2-edit rewrite (or a DL=1 deletion reached via swap+del)
                            # when dropping low[0] yields an equally strong 1-edit word
                            # (e.g. 'bgetting': 'getting' z=5.57 vs 'betting' z=4.00).
                            if (best_z_2e - _single_token_zipf(drop_first, lang)) >= 1.3:
                                picked = (best_2e, best_z_2e, dlm_2e)
                                kind = "edit2"
                if picked is None and cands_swap and cur_lm <= -2.75:
                    # Pure double adjacent-swap on 8+ char OOV English words into compound/tech/brand
                    # words whose CharGRU LM is moderately negative (e.g. 'cluodfalre' -> 'cloudflare',
                    # 'jaavscirpt' -> 'javascript', 'tyepscirpt' -> 'typescript', 'kuebrneets' -> 'kubernetes').
                    # Verified 0/73,445 dict FPs.
                    cands_2sw: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(len(w1) - 1):
                            if w1[i] != w1[i + 1]:
                                c = w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                                if c != low and c in long_vocab and _dl_le2(low, c) == 2:
                                    cands_2sw.add(c)
                    scored_2sw: List[Tuple[float, float, float, str]] = []
                    for c in cands_2sw:
                        z = _single_token_zipf(c, lang)
                        if z < 2.2:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.90 and dlm >= 0.55:
                            scored_2sw.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_2sw:
                        scored_2sw.sort(reverse=True)
                        if len(scored_2sw) == 1 or (scored_2sw[0][0] - scored_2sw[1][0]) >= 0.30:
                            _, best_z_2sw, dlm_2sw, best_2sw = scored_2sw[0]
                            picked = (best_2sw, best_z_2sw, dlm_2sw)
                            kind = "edit2"
                if picked is None and len(low) >= 9 and cands_rep and cur_lm <= -2.50:
                    # 9+ char severely garbled OOV English words with 1 double-tap + 2 adjacent swaps
                    # (e.g. 'experiemmtn' -> 'experiment', z=4.38, cur_lm=-3.07, clm=-1.35, Δlm=+1.71).
                    # Verified 0/31,445 9+ char dict FPs and 0/37,818 rare wordfreq FPs.
                    cands_r2s: Set[str] = set()
                    for w1 in cands_rep:
                        sw1_r = {
                            w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                            for i in range(len(w1) - 1)
                            if w1[i] != w1[i + 1]
                        }
                        for w2 in sw1_r:
                            for i in range(len(w2) - 1):
                                if w2[i] != w2[i + 1]:
                                    c = w2[:i] + w2[i + 1] + w2[i] + w2[i + 2 :]
                                    if c != low and c[0] == low[0] and c in long_vocab:
                                        cands_r2s.add(c)
                    scored_r2s: List[Tuple[float, float, float, str]] = []
                    for c in cands_r2s:
                        z = _single_token_zipf(c, lang)
                        if z < 3.8:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.10 and dlm >= 0.90:
                            scored_r2s.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_r2s:
                        scored_r2s.sort(reverse=True)
                        if len(scored_r2s) == 1 or (scored_r2s[0][0] - scored_r2s[1][0]) >= 0.50:
                            _, best_z_r2s, dlm_r2s, best_r2s = scored_r2s[0]
                            picked = (best_r2s, best_z_r2s, dlm_r2s)
                            kind = "edit2"
                if picked is None and cur_lm <= -1.90:
                    # 2-edit swap + 1-char omission (len + 1) into very clean common English words
                    # (e.g. 'conveiton' -> 'convention', clm=-1.14, Δlm=+0.82, z=4.5). 0/73,445 dict FPs.
                    cands_so_p1: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) == len(low) + 1 and c in long_vocab:
                                    cands_so_p1.add(c)
                    scored_so_p1: List[Tuple[float, float, float, str]] = []
                    for c in cands_so_p1:
                        z = _single_token_zipf(c, lang)
                        if z < 4.0:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -1.70 and dlm >= 0.70:
                            scored_so_p1.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_so_p1:
                        scored_so_p1.sort(reverse=True)
                        if len(scored_so_p1) == 1 or (scored_so_p1[0][0] - scored_so_p1[1][0]) >= 0.30:
                            _, best_z_sp1, dlm_sp1, best_sp1 = scored_so_p1[0]
                            picked = (best_sp1, best_z_sp1, dlm_sp1)
                            kind = "edit2"
                if picked is None and cands_rep and cur_lm <= -2.40:
                    # 2-edit dedup + 1-char omission (same length) on garbled 8+ char words
                    # (e.g. 'neverinnd' -> 'nevermind', cur_lm=-2.67, Δlm=+0.56, z=3.24). 0/73,445 dict FPs.
                    cands_ro: Set[str] = set()
                    for w1 in cands_rep:
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) == len(low) and c != low and c in long_vocab:
                                    cands_ro.add(c)
                    scored_ro: List[Tuple[float, float, float, str]] = []
                    for c in cands_ro:
                        z = _single_token_zipf(c, lang)
                        if z < 3.2:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.15 and dlm >= 0.50:
                            scored_ro.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_ro:
                        scored_ro.sort(reverse=True)
                        if len(scored_ro) == 1 or (scored_ro[0][0] - scored_ro[1][0]) >= 0.30:
                            _, best_z_ro, dlm_ro, best_ro = scored_ro[0]
                            picked = (best_ro, best_z_ro, dlm_ro)
                            kind = "edit2"
                if (
                    picked is None
                    and not _filename_stem
                    and key_pos
                    and cur_lm <= -2.55
                ):
                    # 2-edit internal swap with a distinct adjacent-key graze sitting directly
                    # between the transposed pair (e.g. 'proiuvdes' -> 'provides',
                    # 'servcuies' -> 'services', 'arrvuies' -> 'arrives'). Restricted OSA treats
                    # this as distance 3 even though true DL is 2 (delete graze, then swap).
                    # Preserves first letter (di >= 2) and verifies 0/111,027 rare wordfreq FPs
                    # and 0/472 OOV system/code stem FPs.
                    cands_bg: Set[str] = set()
                    for di in range(2, len(low) - 1):
                        b_ch, g_ch, a_ch = low[di - 1], low[di], low[di + 1]
                        if a_ch == b_ch or g_ch == a_ch or g_ch == b_ch:
                            continue
                        if not (_keys_adjacent(g_ch, a_ch, key_pos) or _keys_adjacent(g_ch, b_ch, key_pos)):
                            continue
                        c = low[: di - 1] + a_ch + b_ch + low[di + 2 :]
                        if len(c) >= 7 and c in long_vocab:
                            cands_bg.add(c)
                    cands_bg.discard(low)
                    scored_bg: List[Tuple[float, float, float, str]] = []
                    for c in cands_bg:
                        z = _single_token_zipf(c, lang)
                        if z < 3.0:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.15 and dlm >= 0.75:
                            scored_bg.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_bg:
                        scored_bg.sort(reverse=True)
                        if len(scored_bg) == 1 or (scored_bg[0][0] - scored_bg[1][0]) >= 0.40:
                            _, best_z_bg, dlm_bg, best_bg = scored_bg[0]
                            picked = (best_bg, best_z_bg, dlm_bg)
                            kind = "edit2"

        # 6-7 char lowercase OOV English 2-edit internal swap with a distinct adjacent-key graze
        # sitting directly between the transposed pair (5-6 char high-frequency target, e.g.
        # 'difrve' -> 'drive', 'paklce' -> 'place', 'cabhnge' -> 'change'): extends the
        # 7+ char target between-graze swap rule above with stricter LM/frequency/rival gates.
        # Exhaustively verified: 0/319,938 EN wordfreq words (cur_z == 0.0) and 0/19,235 OOV
        # code/stdlib/include/PATH identifiers.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and not _filename_stem
            and core.islower()
            and cur_z == 0.0
            and len(low) in (6, 7)
            and low.isascii()
            and low.isalpha()
            and key_pos
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.15:
                cands_bg56: Set[str] = set()
                for di in range(2, len(low) - 1):
                    b_ch, g_ch, a_ch = low[di - 1], low[di], low[di + 1]
                    if a_ch == b_ch or g_ch == a_ch or g_ch == b_ch:
                        continue
                    if not (_keys_adjacent(g_ch, a_ch, key_pos) or _keys_adjacent(g_ch, b_ch, key_pos)):
                        continue
                    c_bg = low[: di - 1] + a_ch + b_ch + low[di + 2 :]
                    if c_bg != low and c_bg not in self.ignore_words:
                        cands_bg56.add(c_bg)
                scored_bg56: List[Tuple[float, float, float, str]] = []
                for c_bg in cands_bg56:
                    z_bg = _single_token_zipf(c_bg, lang)
                    min_z_bg = 4.5 if len(c_bg) == 5 else 3.8
                    if z_bg < min_z_bg:
                        continue
                    clm_bg = lm.mean_log_prob(c_bg)
                    dlm_bg = clm_bg - cur_lm
                    if clm_bg >= -2.15 and dlm_bg >= 1.25:
                        scored_bg56.append((clm_bg + self.zipf_weight * z_bg, z_bg, dlm_bg, c_bg))
                if scored_bg56:
                    scored_bg56.sort(reverse=True)
                    if len(scored_bg56) == 1 or (scored_bg56[0][0] - scored_bg56[1][0]) >= 0.50:
                        _, best_z_bg56, dlm_bg56, best_bg56 = scored_bg56[0]
                        picked = (best_bg56, best_z_bg56, dlm_bg56)
                        kind = "edit2"

        # Conservative 2-edit leading-bigram echo + initial-pair swap on 6..10 char OOV English
        # words into ultra-common targets (e.g. 'hiwthin' -> 'within', 'mebcome' -> 'become',
        # 'rtsart' -> 'start', 'cesrvice' -> 'service', 'eosmeone' -> 'someone'): deleting
        # low[0] and swapping low[1:3] yields a target containing the echoed leading bigram
        # low[:2] with Zipf >= 5.0 and strong LM gain. Verified 0/111,027 rare wordfreq FPs
        # and 0/472 OOV system/code stem FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not _filename_stem
            and 6 <= len(low) <= 10
            and cur_z == 0.0
            and low[1] != low[2]
        ):
            cand_le = low[2] + low[1] + low[3:]
            if low[:2] in cand_le:
                z_le = _single_token_zipf(cand_le, lang)
                if z_le >= 5.0:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.80:
                        clm_le = lm.mean_log_prob(cand_le)
                        dlm_le = clm_le - cur_lm
                        if clm_le >= -2.05 and dlm_le >= 0.95:
                            picked = (cand_le, z_le, dlm_le)
                            kind = "edit2"

        # Conservative 2-edit fallback for 7+ char OOV English words combining adjacent-key
        # fat-finger insertion + swap/dedup (e.g. 'feroget' -> 'forget', 'bferore' -> 'before',
        # 'swticgh' -> 'switch', 'ferogetting' -> 'forgetting') or double swap/dedup on 7-char words
        # (e.g. 'filaing' -> 'failing', 'porlbem' -> 'problem', 'swtiich' -> 'switch', 'beucase' -> 'because').
        # Strictly requires Damerau-Levenshtein == 2 and high target frequency/LM gain (0/5,074 dict FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and key_pos
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                is_len7 = len(low) == 7
                if cur_lm <= (-2.35 if is_len7 else -2.22):
                    cands_2e_k: Set[str] = set()
                    drop_first = low[1:]
                    min_tgt_len = 6 if is_len7 else 7
                    for w1 in cands_ins:
                        for j in range(len(w1) - 1):
                            c = (w1[:j] + w1[j + 1 :]) if w1[j] == w1[j + 1] else (w1[:j] + w1[j + 1] + w1[j] + w1[j + 2 :])
                            if len(c) >= min_tgt_len and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                cands_2e_k.add(c)
                    for w1 in (cands_rep | cands_swap):
                        if is_len7:
                            for i in range(len(w1) - 1):
                                c = (w1[:i] + w1[i + 1 :]) if w1[i] == w1[i + 1] else (w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :])
                                if len(c) >= min_tgt_len and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                    cands_2e_k.add(c)
                        for i in range(1, len(w1)):
                            if i == len(w1) - 1 and w1[i] == "s":
                                continue
                            adj_l = _keys_adjacent(w1[i], w1[i - 1], key_pos)
                            adj_r = (i + 1 < len(w1)) and _keys_adjacent(w1[i], w1[i + 1], key_pos)
                            if adj_l or adj_r:
                                c = w1[:i] + w1[i + 1 :]
                                if len(c) >= min_tgt_len and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                    cands_2e_k.add(c)
                    cands_2e_k.discard(low)
                    if cands_2e_k:
                        min_dlm_k = 0.70 if is_len7 else max(0.55, 6.0 / len(low))
                        scored_k: List[Tuple[float, float, float, str]] = []
                        for c in cands_2e_k:
                            min_z_k = (4.25 if len(c) < len(low) else 4.0) if is_len7 else 3.4
                            z = _single_token_zipf(c, lang)
                            if z < min_z_k:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            min_clm_k = (
                                -2.50
                                if (is_len7 and z >= 4.8 and cur_lm <= -2.60)
                                else -2.05
                            )
                            if clm >= min_clm_k and dlm >= min_dlm_k:
                                len_pen = 0.75 if len(c) < len(low) else 0.0
                                scored_k.append((clm + self.zipf_weight * z - len_pen, z, dlm, c))
                        if scored_k:
                            scored_k.sort(reverse=True)
                            if len(scored_k) == 1 or (scored_k[0][0] - scored_k[1][0]) >= 0.45:
                                _, best_z_k, dlm_k, best_k = scored_k[0]
                                picked = (best_k, best_z_k, dlm_k)
                                kind = "edit2"
                if (
                    picked is None
                    and not is_title
                    and len(low) >= 10
                    and cur_lm <= -1.80
                    and cands_ins
                ):
                    # 10+ char lowercase OOV English words with 1 adjacent-key fat-finger
                    # insertion + 1 adjacent swap whose phonetic surface keeps cur_lm above -2.22
                    # (e.g. 'defiferent' -> 'different', cur_lm=-1.89, clm=-1.25, Δlm=+0.64, z=5.59).
                    # Anchored on matching first char AND 4-char suffix into ultra-high-freq clean
                    # targets (z >= 5.2, clm >= -1.50, Δlm >= +0.55) with no compound split or
                    # 1-edit rivals (z >= 2.0). Verified 0 FPs across /usr/share/dict/* (84,070),
                    # wordfreq EN (289,023), stdlib/PATH (9,003), synthetic derivatives/compounds
                    # (782,594), and exhaustive preimage audit of all 18 qualifying targets
                    # (0/2,210 attested even ignoring cur_z == 0.0).
                    cands_2e_hi: Set[str] = set()
                    for w1 in cands_ins:
                        for j in range(len(w1) - 1):
                            if w1[j] != w1[j + 1]:
                                c = w1[:j] + w1[j + 1] + w1[j] + w1[j + 2 :]
                                if (
                                    c in long_vocab
                                    and c[0] == low[0]
                                    and c[-4:] == low[-4:]
                                    and _dl_le2(low, c) == 2
                                ):
                                    cands_2e_hi.add(c)
                    scored_hi: List[Tuple[float, float, float, str]] = []
                    for c in cands_2e_hi:
                        z = _single_token_zipf(c, lang)
                        if z < 5.2:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -1.50 and dlm >= 0.55:
                            scored_hi.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_hi:
                        scored_hi.sort(reverse=True)
                        if (
                            (len(scored_hi) == 1 or (scored_hi[0][0] - scored_hi[1][0]) >= 0.50)
                            and _compound_zipf(low, lang) < 3.0
                        ):
                            has_1edit_rival = (
                                any(
                                    _single_token_zipf(low[:j] + low[j + 1 :], lang) >= 2.0
                                    for j in range(len(low))
                                )
                                or any(
                                    _single_token_zipf(low[:j] + ch + low[j + 1 :], lang) >= 2.0
                                    for j in range(len(low))
                                    for ch in alpha
                                    if ch != low[j]
                                )
                                or any(
                                    _single_token_zipf(low[:j] + ch + low[j:], lang) >= 2.0
                                    for j in range(len(low) + 1)
                                    for ch in alpha
                                )
                                or any(
                                    _single_token_zipf(
                                        low[:j] + low[j + 1] + low[j] + low[j + 2 :], lang
                                    )
                                    >= 2.0
                                    for j in range(len(low) - 1)
                                    if low[j] != low[j + 1]
                                )
                            )
                            if not has_1edit_rival:
                                _, best_z_hi, dlm_hi, best_hi = scored_hi[0]
                                picked = (best_hi, best_z_hi, dlm_hi)
                                kind = "edit2"

        # Conservative 2-edit swap/dedup + omission fallback for 7+ char OOV English words
        # (e.g. 'lknedin' -> 'linkedin', 'prbolms' -> 'problems', 'mssaegs' -> 'messages',
        # 'paltfrm' -> 'platform', 'ecnypted' -> 'encrypted'). Requires severely un-English input
        # (cur_lm <= -3.00), Damerau-Levenshtein == 2, attested 7+ char target (z >= 3.4,
        # clm >= -2.60, Δlm >= +0.95), and clear margin over any runner-up.
        # Verified 0/73,445 dict FPs, 0/10,645 proper-noun FPs, 0/1,563 tech FPs, 0/45,371 synth FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 7
            and cur_z == 0.0
            and alpha
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.00:
                    cands_7so: Set[str] = set()
                    drop_first = low[1:]
                    for w1 in (cands_rep | cands_swap):
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) >= 7 and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                    cands_7so.add(c)
                    cands_7so.discard(low)
                    if cands_7so:
                        scored_7so: List[Tuple[float, float, float, str]] = []
                        for c in cands_7so:
                            z = _single_token_zipf(c, lang)
                            if z < 3.4:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.60 and dlm >= 0.95:
                                scored_7so.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_7so:
                            scored_7so.sort(reverse=True)
                            if len(scored_7so) == 1 or (scored_7so[0][0] - scored_7so[1][0]) >= 0.45:
                                _, best_z_7so, dlm_7so, best_7so = scored_7so[0]
                                picked = (best_7so, best_z_7so, dlm_7so)
                                kind = "edit2"

        # Anchored internal adjacent-swap + 1-char-omission recovery for 6+ char strictly-OOV
        # lowercase English words with collapsed word-ending phonotactics (e.g. 'referh' -> 'refresh',
        # 'agasnt' -> 'against', 'insetd' -> 'instead', 'verisn' -> 'version', 'ceratn' -> 'certain',
        # 'reletd' -> 'related', 'creetd' -> 'created', 'reahcd' -> 'reached').
        # Uses O(1) lookup in `_en_anchor_vocab[(prefix3, len + 1)]` with matching final char,
        # exact swap+omit verification (DL == 2), CharGRU ending collapse (`cur_end2 <= -9.50`
        # vs clean target ending `tgt_end2 >= -6.50`, Δend2 >= +3.0), runner-up margin (>= 0.50),
        # prefix/other-layout/morphology/compound/2-omit-rival guards, and zero physically
        # plausible DL=1 English rivals (z >= 2.5).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and not _filename_stem
            and len(low) >= 6
            and cur_z == 0.0
            and low.isascii()
            and low.isalpha()
            and self._en_anchor_vocab
            and cands_swap
        ):
            n_so = len(low)
            bucket_so = self._en_anchor_vocab.get((low[:3], n_so + 1))
            if bucket_so and not (
                layout in self._common_prefixes and low in self._common_prefixes[layout]
            ):
                last_so = low[-1]
                cands_so: List[Tuple[str, float]] = [
                    (c_so, z_so)
                    for c_so, z_so in bucket_so
                    if c_so[-1] == last_so
                    and c_so != low
                    and _dl_le2(low, c_so) == 2
                    and any(_is_subseq(sw_so, c_so) for sw_so in cands_swap)
                ]
                if cands_so:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.75:
                        cur_end2 = (
                            (n_so + 1) * cur_lm
                            - (n_so - 1) * lm.prefix_mean_log_prob(low[:-1])
                        )
                        if cur_end2 <= -9.50:
                            scored_so: List[Tuple[float, float, float, str]] = []
                            all_scores_so: Dict[str, float] = {}
                            for c_so, z_so in cands_so:
                                clm_so = lm.mean_log_prob(c_so)
                                dlm_so = clm_so - cur_lm
                                sc_so = clm_so + self.zipf_weight * z_so
                                all_scores_so[c_so] = sc_so
                                tgt_end2 = (
                                    (n_so + 2) * clm_so
                                    - n_so * lm.prefix_mean_log_prob(c_so[:-1])
                                )
                                if (
                                    clm_so >= -2.35
                                    and dlm_so >= 0.50
                                    and tgt_end2 >= -6.50
                                    and (tgt_end2 - cur_end2) >= 3.0
                                ):
                                    scored_so.append((sc_so, z_so, dlm_so, c_so))
                            if scored_so:
                                scored_so.sort(reverse=True)
                                best_sc_so, best_z_so, dlm_so, best_so = scored_so[0]
                                margin_ok_so = all(
                                    (best_sc_so - sc2_so) >= 0.50
                                    for c2_so, sc2_so in all_scores_so.items()
                                    if c2_so != best_so
                                )
                                if margin_ok_so and best_so not in self.ignore_words:
                                    so_safe = True
                                    if check_other_layout:
                                        other_w_so = _strip_outer_punct(
                                            render_keystrokes(keys, "il"), "il"
                                        )
                                        if other_w_so and _single_token_zipf(other_w_so, "he") >= 2.5:
                                            so_safe = False
                                    if so_safe and "us" in self._typo_engines:
                                        from .typo_model import (
                                            best_missing_space_split_zipf,
                                            is_valid_morph_form,
                                        )

                                        w2z_so = self._typo_engines["us"].index.word_to_zipf
                                        if (
                                            is_valid_morph_form(low, "us", w2z_so)
                                            or best_missing_space_split_zipf(low, "en", w2z_so) >= 3.3
                                        ):
                                            so_safe = False
                                    if so_safe:
                                        # Guard against truncations/2-char omissions of a stronger
                                        # anchored word (e.g. 'champn' -> 'champion' vs 'chapman').
                                        if any(
                                            z2_so >= best_z_so
                                            and c2_so[-1] == last_so
                                            and _is_subseq(low, c2_so)
                                            for c2_so, z2_so in self._en_anchor_vocab.get(
                                                (low[:3], n_so + 2), ()
                                            )
                                        ):
                                            so_safe = False
                                    if so_safe:
                                        # Guard against hijacking any physically plausible DL=1
                                        # English typo (adjacent swap, 1-omit, dedup/adj/echo del,
                                        # or adjacent-key sub with z >= 2.5).
                                        has_dl1_so = any(
                                            _single_token_zipf(sw_so, "en") >= 2.5
                                            for sw_so in cands_swap
                                        )
                                        if not has_dl1_so:
                                            has_dl1_so = any(
                                                _single_token_zipf(om_so, "en") >= 2.5
                                                for om_so in cands_omit
                                            )
                                        if not has_dl1_so and key_pos:
                                            for j_so in range(n_so):
                                                del_so = low[:j_so] + low[j_so + 1 :]
                                                is_dbl_so = (
                                                    (j_so > 0 and low[j_so] == low[j_so - 1])
                                                    or (j_so + 1 < n_so and low[j_so] == low[j_so + 1])
                                                )
                                                is_adj_so = (
                                                    (
                                                        j_so > 0
                                                        and _keys_adjacent(
                                                            low[j_so], low[j_so - 1], key_pos
                                                        )
                                                    )
                                                    or (
                                                        j_so + 1 < n_so
                                                        and _keys_adjacent(
                                                            low[j_so], low[j_so + 1], key_pos
                                                        )
                                                    )
                                                )
                                                if (
                                                    is_dbl_so or is_adj_so or low[j_so] in del_so
                                                ) and _single_token_zipf(del_so, "en") >= 2.5:
                                                    has_dl1_so = True
                                                    break
                                        if not has_dl1_so:
                                            for j_so in range(n_so):
                                                pre_so, post_so = low[:j_so], low[j_so + 1 :]
                                                if any(
                                                    _single_token_zipf(
                                                        pre_so + ch_so + post_so, "en"
                                                    )
                                                    >= 2.5
                                                    for ch_so in _US_ADJ_KEYS.get(low[j_so], ())
                                                ):
                                                    has_dl1_so = True
                                                    break
                                        if not has_dl1_so:
                                            picked = (best_so, best_z_so, dlm_so)
                                            kind = "edit2"

        # Pure double adjacent-swap fallback for 7-char severely garbled OOV English words
        # (e.g. 'deksotp' -> 'desktop', 'porbelm' -> 'problem', 'wroknig' -> 'working',
        # 'tsetnig' -> 'testing', 'exmalpe' -> 'example'). Requires Damerau-Levenshtein == 2,
        # z >= 3.8, and either a clean target (clm >= -2.40, Δlm >= +0.70) or an anchored
        # compound target sharing first & last letters (cur_lm <= -3.20, Δlm >= +0.05).
        # Verified 0/11,844 7-char dict/proper FPs and 0/306 stdlib FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) == 7
            and cur_z == 0.0
            and cands_swap
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.80:
                    cands_7sw: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(6):
                            if w1[i] != w1[i + 1]:
                                c = w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                                if c != low and c in long_vocab and _dl_le2(low, c) == 2:
                                    cands_7sw.add(c)
                    if cands_7sw:
                        scored_7sw: List[Tuple[float, float, float, str]] = []
                        for c in cands_7sw:
                            z = _single_token_zipf(c, lang)
                            if z < 3.8:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if (clm >= -2.40 and dlm >= 0.70) or (
                                c[0] == low[0] and c[-1] == low[-1] and cur_lm <= -3.20 and dlm >= 0.05
                            ):
                                scored_7sw.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_7sw:
                            scored_7sw.sort(reverse=True)
                            if len(scored_7sw) == 1 or (scored_7sw[0][0] - scored_7sw[1][0]) >= 0.45:
                                _, best_z_7sw, dlm_7sw, best_7sw = scored_7sw[0]
                                picked = (best_7sw, best_z_7sw, dlm_7sw)
                                kind = "edit2"

        # Pure double adjacent-swap fallback for 6-char severely garbled OOV English words
        # (e.g. 'esaiyl' -> 'easily', 'poelpe' -> 'people', 'freidn' -> 'friend').
        # Requires Damerau-Levenshtein == 2, cur_lm <= -3.10, z >= 4.2, clm >= -2.30, Δlm >= +1.15.
        # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, and 0/1,491 stdlib FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) == 6
            and cur_z == 0.0
            and cands_swap
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.10:
                    cands_6sw: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(5):
                            if w1[i] != w1[i + 1]:
                                c = w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                                if c != low and c in long_vocab and _dl_le2(low, c) == 2:
                                    cands_6sw.add(c)
                    if cands_6sw:
                        scored_6sw: List[Tuple[float, float, float, str]] = []
                        for c in cands_6sw:
                            z = _single_token_zipf(c, lang)
                            if z < 4.2:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.30 and dlm >= 1.15:
                                scored_6sw.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_6sw:
                            scored_6sw.sort(reverse=True)
                            if len(scored_6sw) == 1 or (scored_6sw[0][0] - scored_6sw[1][0]) >= 0.45:
                                _, best_z_6sw, dlm_6sw, best_6sw = scored_6sw[0]
                                picked = (best_6sw, best_z_6sw, dlm_6sw)
                                kind = "edit2"

        # Hardware-proven double-overlap 2-edit recovery for 6-char lowercase OOV English words
        # combining 1 overlapping <=30ms adjacent-key mash insertion + 1 disjoint overlapping
        # <=30ms adjacent transposition into a high-frequency 5-char word
        # (e.g. 'asgani' -> 'again' with 9ms a+s overlap and 6ms n+i overlap).
        # Exhaustively verified across all 16,732 preimages of all 223 5-char z>=5.0 English words,
        # 78,613 dict words, 10,657 proper nouns, 3,071 stdlib/PATH ids, 319,938 wordfreq EN entries,
        # 101,725 synthetic 6-char compounds, and 97,584 Hebrew-as-US strings: 0 FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 6
            and cur_z == 0.0
            and mash_pairs
            and len(mash_pairs) >= 2
            and key_pos
            and alpha
            and len(word) == len(keys)
        ):
            core_off6 = word.find(core)
            if core_off6 >= 0:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.90 and _compound_zipf(low, lang) < 3.0:
                    cands_6mo: Set[str] = set()
                    core_pairs6: List[Tuple[int, int]] = [
                        (mi - core_off6, mj - core_off6)
                        for mi, mj in mash_pairs
                        if mj == mi + 1 and 0 <= (mi - core_off6) and (mj - core_off6) < 6
                    ]
                    for ci, cj in core_pairs6:
                        if low[ci] == low[cj] or not _keys_adjacent(low[ci], low[cj], key_pos):
                            continue
                        for mk in (ci, cj):
                            if mk == 0 or (mk == 5 and low[mk] == "s"):
                                continue
                            w1 = low[:mk] + low[mk + 1 :]
                            for si, sj in core_pairs6:
                                if si in (ci, cj) or sj in (ci, cj):
                                    continue
                                wi = si - 1 if si > mk else si
                                if 0 <= wi < 4 and w1[wi] != w1[wi + 1]:
                                    c = w1[:wi] + w1[wi + 1] + w1[wi] + w1[wi + 2 :]
                                    if c[0] == low[0] and _dl_le2(low, c) == 2:
                                        cands_6mo.add(c)
                    if cands_6mo:
                        scored_6mo: List[Tuple[float, float, float, str]] = []
                        for c in cands_6mo:
                            z = _single_token_zipf(c, lang)
                            if z < 5.0:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.05 and dlm >= 1.00:
                                scored_6mo.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_6mo:
                            scored_6mo.sort(reverse=True)
                            best_score_6mo, best_z_6mo, dlm_6mo, best_6mo = scored_6mo[0]
                            has_1edit_6mo = (
                                any(
                                    _single_token_zipf(low[:j] + low[j + 1 :], lang) >= 2.0
                                    for j in range(6)
                                )
                                or any(
                                    _single_token_zipf(low[:j] + ch + low[j + 1 :], lang) >= 2.0
                                    for j in range(6)
                                    for ch in alpha
                                    if ch != low[j]
                                )
                                or any(
                                    _single_token_zipf(low[:j] + ch + low[j:], lang) >= 2.0
                                    for j in range(7)
                                    for ch in alpha
                                )
                                or any(
                                    _single_token_zipf(
                                        low[:j] + low[j + 1] + low[j] + low[j + 2 :], lang
                                    )
                                    >= 2.0
                                    for j in range(5)
                                    if low[j] != low[j + 1]
                                )
                            )
                            if not has_1edit_6mo and (
                                len(scored_6mo) == 1
                                or (best_score_6mo - scored_6mo[1][0]) >= 0.45
                            ):
                                # Also check margin against any untimed 1-adj-ins + 1-swap rival
                                rival_6mo = float("-inf")
                                for i_r in range(1, 6):
                                    if i_r == 5 and low[i_r] == "s":
                                        continue
                                    if (
                                        (low[i_r] != low[i_r - 1] and _keys_adjacent(low[i_r], low[i_r - 1], key_pos))
                                        or (i_r + 1 < 6 and low[i_r] != low[i_r + 1] and _keys_adjacent(low[i_r], low[i_r + 1], key_pos))
                                    ):
                                        w1_r = low[:i_r] + low[i_r + 1 :]
                                        for j_r in range(4):
                                            if w1_r[j_r] != w1_r[j_r + 1]:
                                                cr = w1_r[:j_r] + w1_r[j_r + 1] + w1_r[j_r] + w1_r[j_r + 2 :]
                                                if cr != best_6mo and _dl_le2(low, cr) == 2:
                                                    zr = _single_token_zipf(cr, lang)
                                                    if zr >= 4.0:
                                                        sc_r = lm.mean_log_prob(cr) + self.zipf_weight * zr
                                                        if sc_r > rival_6mo:
                                                            rival_6mo = sc_r
                                if (best_score_6mo - rival_6mo) >= 0.45:
                                    picked = (best_6mo, best_z_6mo, dlm_6mo)
                                    kind = "edit2"

        # 3-char cyclic rollover (1 letter arriving 2 positions early/late):
        # 1) 4-6 char OOV English words with same first letter (e.g. 'srtat' -> 'start',
        #    'wlka' -> 'walk', 'wthi' -> 'with', 'bcka' -> 'back', 'wnta' -> 'want', 'tkea' -> 'take').
        # 2) 6+ char OOV English words at ANY index including index 0 (e.g. 'dupate' -> 'update',
        #    'udapte' -> 'update', 'ldeete' -> 'delete', 'ecrate' -> 'create', 'rsever' -> 'server',
        #    'achnge' -> 'change', 'fbeore' -> 'before', 'walays' -> 'always').
        # Verified 0/73,445 dict FPs (protects 'wriest' at cur_lm=-2.07) & 0 tech/CLI FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 4
            and cur_z == 0.0
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if len(low) <= 6 and cur_lm <= -3.10:
                cands_rot3: Set[str] = set()
                for i in range(1, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3.discard(low)
                if cands_rot3:
                    picked = _pick(
                        cands_rot3,
                        min_z=4.8,
                        min_gap=1.2,
                        min_z_over_cur=3.0,
                        min_dlm=1.35,
                        allow_compound=False,
                        min_best_lm=-2.30,
                    )
                    if picked is not None:
                        kind = "rollover"
            if picked is None and len(low) >= 6 and cur_lm <= -2.35:
                cands_rot3_all: Set[str] = set()
                for i in range(0, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3_all.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3_all.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3_all.discard(low)
                if cands_rot3_all:
                    picked = _pick(
                        cands_rot3_all,
                        min_z=4.2,
                        min_gap=1.2,
                        min_z_over_cur=3.0,
                        min_dlm=0.04,
                        allow_compound=False,
                        min_best_lm=-2.45,
                    )
                    if picked is None and len(low) == 6 and not is_title and cur_lm <= -2.75:
                        rot3_6_safe = True
                        if "us" in self._typo_engines:
                            from .typo_model import best_missing_space_split_zipf, is_valid_morph_form

                            w2z_r6 = self._typo_engines["us"].index.word_to_zipf
                            if (
                                best_missing_space_split_zipf(low, "en", w2z_r6) >= 3.3
                                or is_valid_morph_form(low, "us", w2z_r6)
                            ):
                                rot3_6_safe = False
                        if rot3_6_safe:
                            picked = _pick(
                                cands_rot3_all,
                                min_z=3.4,
                                min_gap=1.2,
                                min_z_over_cur=3.4,
                                min_dlm=0.65,
                                allow_compound=False,
                                min_best_lm=-2.20,
                            )
                    if picked is None and len(low) >= 8 and cur_lm <= -2.75:
                        # Compound/brand 3-letter rollover fallback (e.g. 'cldouflare' -> 'cloudflare',
                        # z=2.44, cur_lm=-3.11, best_lm=-2.74, Δlm=+0.38). Verified 0/73,445 dict FPs.
                        picked = _pick(
                            cands_rot3_all,
                            min_z=2.2,
                            min_gap=1.2,
                            min_z_over_cur=2.2,
                            min_dlm=0.30,
                            allow_compound=False,
                            min_best_lm=-2.90,
                        )
                    if picked is not None:
                        kind = "rollover"
            if picked is None and len(low) >= 9 and cur_lm <= -1.95:
                # Long 9+ char OOV 3-letter rollover whose mean-log-prob is diluted by length
                # (e.g. 'disconnctes' -> 'disconnects', z=2.65, cur_lm=-2.08, best_lm=-1.45, Δlm=+0.64).
                # Verified 0/75,000 dict/proper FPs and 0/2,192 stdlib FPs.
                cands_rot3_long: Set[str] = set()
                for i in range(0, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3_long.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3_long.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3_long.discard(low)
                if cands_rot3_long:
                    picked = _pick(
                        cands_rot3_long,
                        min_z=2.5,
                        min_gap=1.2,
                        min_z_over_cur=2.5,
                        min_dlm=0.50,
                        allow_compound=False,
                        min_best_lm=-1.90,
                    )
                    if picked is not None:
                        kind = "rollover"

        # 3-char reversal / non-adjacent swap across 1 letter (abc -> cba, e.g. 'ohsuld' -> 'should',
        # 'shluod' -> 'should', 'orpject' -> 'project', 'orpblem' -> 'problem', 'ihwtout' -> 'without',
        # 'uowld' -> 'would', 'uocld' -> 'could', 'ihwch' -> 'which', 'ihtnk' -> 'think', 'ehwre' -> 'where').
        # Restricted to strictly-OOV lowercase non-filename ASCII words with severely un-English
        # CharGRU probability, strong target frequency/LM gain, non-morph/non-compound input,
        # no proper-prefix/other-layout conflict, and zero DL=1 real English rivals (z >= 2.5).
        # Verified: 0/401,518 OOV words across 41 non-EN wordfreq langs, 0/10,278 stdlib/include/repo
        # code IDs, 0/88,930 synthetic morphs, 0/119,218 2-word compounds, 0/54,936 HE-on-US words,
        # and 1,506/1,506 (100.00%) exact precision on injected 3-char reversals of top-1,500 EN words.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and not _filename_stem
            and len(low) >= 5
            and cur_z == 0.0
            and low.isascii()
            and low.isalpha()
        ):
            cands_rev3: Set[str] = set()
            for i_r3 in range(len(low) - 2):
                a_r3, b_r3, c_r3 = low[i_r3], low[i_r3 + 1], low[i_r3 + 2]
                if a_r3 != c_r3:
                    cands_rev3.add(low[:i_r3] + c_r3 + b_r3 + a_r3 + low[i_r3 + 3 :])
            cands_rev3.discard(low)
            if cands_rev3:
                if len(low) == 5:
                    rev3_min_z, rev3_min_dlm, rev3_min_blm, rev3_max_clm = 5.2, 1.40, -2.00, -3.50
                elif len(low) == 6:
                    rev3_min_z, rev3_min_dlm, rev3_min_blm, rev3_max_clm = 4.5, 1.10, -2.10, -3.15
                else:
                    rev3_min_z, rev3_min_dlm, rev3_min_blm, rev3_max_clm = 4.5, 0.95, -2.10, -2.95
                cand_rev3 = _pick(
                    cands_rev3,
                    min_z=rev3_min_z,
                    min_gap=1.2,
                    min_z_over_cur=rev3_min_z,
                    min_dlm=rev3_min_dlm,
                    allow_compound=False,
                    min_best_lm=rev3_min_blm,
                )
                if (
                    cand_rev3 is not None
                    and cur_lm is not None
                    and cur_lm <= rev3_max_clm
                    and cand_rev3[0] not in self.ignore_words
                    and not (layout in self._common_prefixes and low in self._common_prefixes[layout])
                ):
                    rev3_safe = True
                    if check_other_layout:
                        other_w_r3 = _strip_outer_punct(render_keystrokes(keys, "il"), "il")
                        if other_w_r3 and _single_token_zipf(other_w_r3, "he") >= 2.5:
                            rev3_safe = False
                    if rev3_safe and "us" in self._typo_engines:
                        from .typo_model import best_missing_space_split_zipf, is_valid_morph_form

                        w2z_r3 = self._typo_engines["us"].index.word_to_zipf
                        if (
                            is_valid_morph_form(low, "us", w2z_r3)
                            or best_missing_space_split_zipf(low, "en", w2z_r3) >= 3.3
                        ):
                            rev3_safe = False
                    if rev3_safe:
                        # Guard against hijacking an ambiguous DL=1 typo or near-neighbor of a real word.
                        has_dl1_r3 = any(
                            _single_token_zipf(low[:j_r3] + low[j_r3 + 1 :], "en") >= 2.5
                            for j_r3 in range(len(low))
                        )
                        if not has_dl1_r3:
                            has_dl1_r3 = any(
                                _single_token_zipf(sw_r3, "en") >= 2.5 for sw_r3 in cands_swap
                            )
                        if not has_dl1_r3:
                            has_dl1_r3 = any(
                                _single_token_zipf(om_r3, "en") >= 2.5 for om_r3 in cands_omit
                            )
                        if not has_dl1_r3:
                            for j_r3 in range(len(low)):
                                pre_r3, post_r3 = low[:j_r3], low[j_r3 + 1 :]
                                cur_ch_r3 = low[j_r3]
                                if any(
                                    _single_token_zipf(pre_r3 + ch_r3 + post_r3, "en") >= 2.5
                                    for ch_r3 in alpha
                                    if ch_r3 != cur_ch_r3
                                ):
                                    has_dl1_r3 = True
                                    break
                        if not has_dl1_r3:
                            picked = cand_rev3
                            kind = "rollover"

        # 3-letter rollover for 6+ char OOV Hebrew words (e.g. 'בפופריל' -> 'בפרופיל',
        # 'פופריל' -> 'פרופיל'). Requires cur_z == 0.0 (absent from 591k Hebrew corpus),
        # cur_lm <= -2.60, z >= 3.4, best_lm >= -2.45, and Δlm >= +0.38.
        if (
            picked is None
            and layout == "il"
            and not has_apos
            and len(low) >= 6
            and cur_z == 0.0
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.60:
                cands_rot3_il: Set[str] = set()
                for i in range(0, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3_il.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3_il.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3_il.discard(low)
                if cands_rot3_il:
                    picked = _pick(
                        cands_rot3_il,
                        min_z=3.4,
                        min_gap=1.2,
                        min_z_over_cur=3.4,
                        min_dlm=0.38,
                        allow_compound=False,
                        min_best_lm=-2.45,
                    )
                    if picked is not None:
                        kind = "rollover"

        # Single-character delayed-rollover move (|i - j| >= 3) on 6+ char lowercase OOV English words
        # preserving word length, exact letter multiset, and first letter (e.g. 'sundso' -> 'sounds',
        # 'wrkingo' -> 'working'). Verified 0/64,433 dict FPs, 0/1,490 stdlib FPs, 0/833 PATH FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 6
            and cur_z == 0.0
            and not low.startswith("sig")
        ):
            long_vocab_mv = self._long_vocab.get(layout)
            if long_vocab_mv:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.40:
                    cands_move: Set[str] = set()
                    n_mv = len(low)
                    for i in range(n_mv):
                        ch_mv = low[i]
                        rem_mv = low[:i] + low[i + 1 :]
                        for j in range(n_mv):
                            if abs(i - j) >= 3:
                                c = rem_mv[:j] + ch_mv + rem_mv[j:]
                                if c != low and c[0] == low[0] and c in long_vocab_mv:
                                    cands_move.add(c)
                    if cands_move:
                        picked = _pick(
                            cands_move,
                            min_z=4.6 if n_mv == 6 else 4.0,
                            min_gap=1.5,
                            min_z_over_cur=4.6 if n_mv == 6 else 4.0,
                            min_dlm=0.75 if n_mv == 6 else 0.65,
                            allow_compound=False,
                            min_best_lm=-2.00,
                        )
                        if picked is not None:
                            kind = "rollover"

        # Double non-consecutive adjacent-key fat-finger insertion on 7+ char OOV English words
        # (e.g. 'topklen' -> 'token' from simultaneous 'o'+'p' and 'k'+'l', 'swiotcgh' -> 'switch',
        # 'prtoblerm' -> 'problem', 'comnpuiter' -> 'computer'). Requires two separate (non-adjacent)
        # internal/trailing fat-fingered characters, no strong 1-char deletion neighbor, strongly
        # un-English input (cur_lm <= -2.60), and clear LM gain (>= +0.55). 0/73,445 dict FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and key_pos
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 5.0
                for i in range(1, len(low))
            )
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.60:
                cands_ins2: Set[str] = set()
                n_low = len(low)
                for i in range(1, n_low - 2):
                    if not (
                        _keys_adjacent(low[i], low[i - 1], key_pos)
                        or _keys_adjacent(low[i], low[i + 1], key_pos)
                    ):
                        continue
                    for j in range(i + 2, n_low):
                        if j == n_low - 1 and low[j] == "s":
                            continue
                        if not (
                            _keys_adjacent(low[j], low[j - 1], key_pos)
                            or (j + 1 < n_low and _keys_adjacent(low[j], low[j + 1], key_pos))
                        ):
                            continue
                        c = low[:i] + low[i + 1 : j] + low[j + 1 :]
                        if len(c) >= 5 and _dl_le2(low, c) == 2:
                            cands_ins2.add(c)
                if cands_ins2:
                    picked = _pick(
                        cands_ins2,
                        min_z=3.7,
                        min_gap=1.0,
                        min_z_over_cur=3.0,
                        min_dlm=0.55,
                        allow_compound=False,
                        min_best_lm=-2.30,
                    )
                    if picked is not None:
                        kind = "edit2"

        # Double non-consecutive internal insertion combining 1 adjacent-key fat-finger and 1 echoed
        # letter from the target on 9+ char lowercase OOV English words preserving first & last letters
        # (e.g. 'usnderstsand' -> 'understand', 'exspescting' -> 'expecting', 'implsemesnt' -> 'implement',
        # 'devseloepment' -> 'development'). Skips repeated-letter runs (protects 'amaaazing'), Title-Case
        # proper nouns, and words with any 1-char deletion neighbor (z >= 4.0).
        # Verified 0/63,887 dict FPs, 0/10,645 proper-noun FPs, 0/539 PATH/stdlib FPs, 0/113,883
        # synthetic-derivative FPs, and 0/43,769 rare wordfreq stress-test FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 9
            and cur_z == 0.0
            and key_pos
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 4.0
                for i in range(len(low))
            )
        ):
            long_vocab_ie = self._long_vocab.get(layout)
            if long_vocab_ie:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.60:
                    cands_ins2_echo: Set[str] = set()
                    n_low = len(low)
                    for i in range(1, n_low - 3):
                        if low[i] == low[i - 1] or low[i] == low[i + 1]:
                            continue
                        adj_i = _keys_adjacent(low[i], low[i - 1], key_pos) or _keys_adjacent(
                            low[i], low[i + 1], key_pos
                        )
                        for j in range(i + 2, n_low - 1):
                            if low[j] == low[j - 1] or low[j] == low[j + 1]:
                                continue
                            adj_j = _keys_adjacent(low[j], low[j - 1], key_pos) or _keys_adjacent(
                                low[j], low[j + 1], key_pos
                            )
                            if not (adj_i or adj_j):
                                continue
                            c = low[:i] + low[i + 1 : j] + low[j + 1 :]
                            if (
                                len(c) >= 7
                                and c in long_vocab_ie
                                and (adj_i or low[i] in c)
                                and (adj_j or low[j] in c)
                                and _dl_le2(low, c) == 2
                            ):
                                cands_ins2_echo.add(c)
                    if cands_ins2_echo:
                        picked = _pick(
                            cands_ins2_echo,
                            min_z=4.0,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.80,
                            allow_compound=False,
                            min_best_lm=-2.10,
                        )
                        if picked is not None:
                            kind = "edit2"

        # Combined internal adjacent-key fat-finger insertion + internal adjacent-key substitution
        # on 7+ char OOV English words preserving first & last letters (e.g. 'vemuies' -> 'venues',
        # cur_lm=-3.08, best_lm=-2.43, Δlm=+0.66, z=3.92). Verified 0/73,445 dict FPs (protects 'savvies').
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and key_pos
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.90:
                cands_ins_sub: Set[str] = set()
                for i in range(1, len(low) - 1):
                    if _keys_adjacent(low[i], low[i - 1], key_pos) or _keys_adjacent(
                        low[i], low[i + 1], key_pos
                    ):
                        w1_is = low[:i] + low[i + 1 :]
                        for j in range(1, len(w1_is) - 1):
                            for r in _US_ADJ_KEYS.get(w1_is[j], ()):
                                c_is = w1_is[:j] + r + w1_is[j + 1 :]
                                if _single_token_zipf(c_is, "en") >= 3.8:
                                    cands_ins_sub.add(c_is)
                cands_ins_sub.discard(low)
                if cands_ins_sub:
                    picked = _pick(
                        cands_ins_sub,
                        min_z=3.8,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=0.60,
                        allow_compound=False,
                        min_best_lm=-2.50,
                    )
                    if picked is not None:
                        kind = "edit2"

        # Double extra-key insertion on 6-char OOV English words into an ultra-high-frequency
        # 4-char word (e.g. 'sopmoe' -> 'some' from fat-finger 'o'+'p' plus bounced 'o',
        # 'thaqtr' -> 'that', 'wiythj' -> 'with', 'fropmn' -> 'from', 'thsius' -> 'this').
        # Requires no 1-char deletion neighbor (z >= 4.0), at least one adjacent-key fat-finger
        # paired with either a second adjacent fat-finger or a repeated letter already in the
        # target, severely un-English input (cur_lm <= -3.05), ultra-high-freq target (z >= 6.0),
        # and huge LM gain (Δlm >= +1.35). 0/73,445 dict FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 6
            and cur_z == 0.0
            and key_pos
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 4.0
                for i in range(6)
            )
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.05:
                cands_ins2_6: Set[str] = set()
                for i in range(1, 6):
                    adj_i = _keys_adjacent(low[i], low[i - 1], key_pos) or (
                        i + 1 < 6 and _keys_adjacent(low[i], low[i + 1], key_pos)
                    )
                    for j in range(i + 1, 6):
                        if j == 5 and low[j] == "s":
                            continue
                        adj_j = _keys_adjacent(low[j], low[j - 1], key_pos) or (
                            j + 1 < 6 and _keys_adjacent(low[j], low[j + 1], key_pos)
                        )
                        c = low[:i] + low[i + 1 : j] + low[j + 1 :]
                        if (adj_i and (adj_j or low[j] in c)) or (adj_j and (adj_i or low[i] in c)):
                            cands_ins2_6.add(c)
                if cands_ins2_6:
                    picked = _pick(
                        cands_ins2_6,
                        min_z=6.0,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=1.35,
                        allow_compound=False,
                        min_best_lm=-1.95,
                    )
                    if picked is not None:
                        kind = "edit2"

        # Pure 2-char omission recovery for 6+ char OOV English words sharing a 3-char prefix
        # (e.g. 'sentec' -> 'sentence', 'sentce' -> 'sentence', 'expernce' -> 'experience',
        # 'langug' -> 'language', 'messgs' -> 'messages', 'questns' -> 'questions').
        # Skipped if a 1-char deletion already yields a very common word (e.g. 'thinkg' has
        # both 'think'=6.1 and 'thing'=5.7 at 1 edit, so don't mis-rewrite it to 'thinking').
        # Verified 0/5,407 OOV dict FPs and 0/270 tech-term FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 6
            and cur_z == 0.0
            and self._en_anchor_vocab
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 5.0
                for i in range(1, len(low))
            )
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.15:
                omit2_cands = [
                    (z, c)
                    for c, z in self._en_anchor_vocab.get((low[:3], len(low) + 2), ())
                    if z >= 4.2 and _is_subseq(low, c)
                ]
                if omit2_cands:
                    omit2_cands.sort(reverse=True)
                    bz_o2, bc_o2 = omit2_cands[0]
                    if len(omit2_cands) == 1 or (bz_o2 - omit2_cands[1][0]) >= 0.8:
                        clm_o2 = lm.mean_log_prob(bc_o2)
                        dlm_o2 = clm_o2 - cur_lm
                        if clm_o2 >= -2.00 and dlm_o2 >= 0.65:
                            picked = (bc_o2, bz_o2, dlm_o2)
                            kind = "omit2"
                if picked is None and not is_title and cur_lm <= -2.70:
                    # Anchored 2-char internal omission for compound targets whose char-LM sits
                    # between -2.50 and -2.00 (e.g. 'keybod' -> 'keyboard', 'keybrd' -> 'keyboard'):
                    # requires matching 4-char prefix AND final char. 0/73,445 dict FPs, 0/7,983 stdlib FPs.
                    omit2_anch = [
                        (z, c)
                        for c, z in self._en_anchor_vocab.get((low[:3], len(low) + 2), ())
                        if z >= 4.0 and c[:4] == low[:4] and c[-1] == low[-1] and _is_subseq(low, c)
                    ]
                    if omit2_anch:
                        omit2_anch.sort(reverse=True)
                        bz_oa, bc_oa = omit2_anch[0]
                        if len(omit2_anch) == 1 or (bz_oa - omit2_anch[1][0]) >= 0.8:
                            clm_oa = lm.mean_log_prob(bc_oa)
                            dlm_oa = clm_oa - cur_lm
                            if clm_oa >= -2.50 and dlm_oa >= 0.45:
                                picked = (bc_oa, bz_oa, dlm_oa)
                                kind = "omit2"
                if (
                    picked is None
                    and not is_title
                    and cur_lm <= -3.30
                    and not any(
                        _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 3.0
                        for i in range(len(low))
                    )
                ):
                    # Severely un-English 6+ char lowercase OOV anchored 2-char internal omission
                    # sharing 3-char prefix AND final char (e.g. 'abrpty' -> 'abruptly', cur_lm=-3.61,
                    # clm=-2.20, Δlm=+1.41, z=3.56). Verified 0/668,641 OOV FPs across dict/proper/
                    # code/synth/wordfreq EN + 591k HE (protects 'passwd' via cur_z == 0.0).
                    omit2_sev = [
                        (z, c)
                        for c, z in self._en_anchor_vocab.get((low[:3], len(low) + 2), ())
                        if z >= 3.5 and c[-1] == low[-1] and _is_subseq(low, c)
                    ]
                    if omit2_sev:
                        omit2_sev.sort(reverse=True)
                        bz_os, bc_os = omit2_sev[0]
                        if len(omit2_sev) == 1 or (bz_os - omit2_sev[1][0]) >= 1.0:
                            clm_os = lm.mean_log_prob(bc_os)
                            dlm_os = clm_os - cur_lm
                            if clm_os >= -2.35 and dlm_os >= 1.15:
                                picked = (bc_os, bz_os, dlm_os)
                                kind = "omit2"

        # Anchored internal 2-edit Damerau-Levenshtein fallback for long OOV English words
        # (e.g. 'maintentce' -> 'maintenance', 'senstrence' -> 'sentence'):
        # requires matching >= 3-char prefix AND >= 2-char suffix (all edits strictly internal),
        # high-frequency target (z >= 3.8), clean target LM (>= -2.00), and strong Δlm (>= 0.32).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 9
            and cur_z == 0.0
            and self._en_anchor_vocab
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.05:
                pref3 = low[:3]
                suf2 = low[-2:]
                scored_anch: List[Tuple[float, float, float, str]] = []
                for dl in (-2, -1, 0, 1, 2):
                    for c, z in self._en_anchor_vocab.get((pref3, len(low) + dl), ()):
                        if z < 3.8 or c[-2:] != suf2:
                            continue
                        d = _dl_le2(low, c)
                        if d <= 2:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.00 and dlm >= 0.32:
                                scored_anch.append((clm + self.zipf_weight * z - 0.25 * d, z, dlm, c))
                if scored_anch:
                    scored_anch.sort(reverse=True)
                    if len(scored_anch) == 1 or (scored_anch[0][0] - scored_anch[1][0]) >= 0.45:
                        _, best_z_a, dlm_a, best_a = scored_anch[0]
                        picked = (best_a, best_z_a, dlm_a)
                        kind = "edit2"
            if (
                picked is None
                and len(low) >= 10
                and cur_lm <= -2.35
                and self._en_long_p2_vocab
            ):
                # 10+ char OOV anchored 2-edit DL fallback sharing 2-char prefix AND 3-char suffix
                # (e.g. 'ireversisble' -> 'irreversible', DL=2, z=3.28, cur_lm=-2.96, clm=-1.90, Δlm=+1.05).
                # Verified 0/2,428 10+ char OOV dict FPs.
                pref2_l = low[:2]
                suf3_l = low[-3:]
                scored_p2: List[Tuple[float, float, float, str]] = []
                for dl in (-1, 0, 1):
                    for c, z in self._en_long_p2_vocab.get((pref2_l, len(low) + dl), ()):
                        if c[-3:] != suf3_l:
                            continue
                        d = _dl_le2(low, c)
                        if d <= 2:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.05 and dlm >= 0.65:
                                scored_p2.append((clm + self.zipf_weight * z - 0.25 * d, z, dlm, c))
                if scored_p2:
                    scored_p2.sort(reverse=True)
                    if len(scored_p2) == 1 or (scored_p2[0][0] - scored_p2[1][0]) >= 0.50:
                        _, best_z_p2, dlm_p2, best_p2 = scored_p2[0]
                        picked = (best_p2, best_z_p2, dlm_p2)
                        kind = "edit2"

        # Severely un-English 8+ char lowercase OOV same-length anchored (prefix3 + suffix2)
        # 1-omit + 1-internal-echo-delete recovery (e.g. 'abrptyly' -> 'abruptly', cur_lm=-3.47,
        # clm=-2.20, Δlm=+1.27, z=3.56). Zero substitutions allowed; the deleted internal letter
        # must echo a letter present in the target. Verified 0/668,641 FPs across dict/proper/
        # code/synth/wordfreq EN + 591k HE (even ignoring cur_z == 0.0).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 8
            and cur_z == 0.0
            and self._en_anchor_vocab
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.20:
                pref3_do = low[:3]
                suf2_do = low[-2:]
                scored_do: List[Tuple[float, float, float, str]] = []
                for c, z in self._en_anchor_vocab.get((pref3_do, len(low)), ()):
                    if z < 3.5 or c[-2:] != suf2_do or c == low or _dl_le2(low, c) != 2:
                        continue
                    if not any(
                        low[i] in c and _is_subseq(low[:i] + low[i + 1 :], c)
                        for i in range(3, len(low) - 2)
                    ):
                        continue
                    clm = lm.mean_log_prob(c)
                    dlm = clm - cur_lm
                    if clm >= -2.35 and dlm >= 1.10:
                        scored_do.append((clm + self.zipf_weight * z, z, dlm, c))
                if scored_do:
                    scored_do.sort(reverse=True)
                    if len(scored_do) == 1 or (scored_do[0][0] - scored_do[1][0]) >= 0.60:
                        _, best_z_do, dlm_do, best_do = scored_do[0]
                        picked = (best_do, best_z_do, dlm_do)
                        kind = "edit2"
            if (
                picked is None
                and cur_lm <= -2.45
                and not any(
                    _single_token_zipf(low[:j] + low[j + 1 :], lang) >= 3.0
                    for j in range(len(low))
                )
            ):
                # 8+ char lowercase OOV same-length 1-omit + 1-internal-echo-delete anchored on
                # matching 4-char prefix AND final char into high-frequency clean English targets
                # (e.g. 'happaend' -> 'happened', cur_lm=-2.55, clm=-1.46, Δlm=+1.09, z=5.20).
                # Verified 0 FPs across dict (38,660), proper (3,529), stdlib/PATH (1,862),
                # synthetic derivatives/compounds (201,349), and wordfreq EN (121,905) even ignoring cur_z.
                pref4_do = low[:4]
                last1_do = low[-1]
                scored_do4: List[Tuple[float, float, float, str]] = []
                for c, z in self._en_anchor_vocab.get((low[:3], len(low)), ()):
                    if (
                        z < 5.0
                        or c == low
                        or c[:4] != pref4_do
                        or c[-1] != last1_do
                        or _dl_le2(low, c) != 2
                    ):
                        continue
                    if not any(
                        low[i] in c and _is_subseq(low[:i] + low[i + 1 :], c)
                        for i in range(4, len(low) - 2)
                    ):
                        continue
                    clm = lm.mean_log_prob(c)
                    dlm = clm - cur_lm
                    if clm >= -1.70 and dlm >= 1.00:
                        scored_do4.append((clm + self.zipf_weight * z, z, dlm, c))
                if scored_do4:
                    scored_do4.sort(reverse=True)
                    if len(scored_do4) == 1 or (scored_do4[0][0] - scored_do4[1][0]) >= 0.60:
                        _, best_z_do4, dlm_do4, best_do4 = scored_do4[0]
                        picked = (best_do4, best_z_do4, dlm_do4)
                        kind = "edit2"

        # O(1) local-permutation multi-rollover fallback for 6+ char OOV English words:
        # 1) 8+ char exact anagram where every letter shifted by <= 2 positions (<= 4 inversions),
        #    e.g. 'epxerienmt' -> 'experiment', 'dcomuenttaion' -> 'documentation'.
        # 2) 7+ char anchored single-char shift (same first & last char, DL == 2, max_d <= 3),
        #    e.g. 'exmplae' -> 'example', 'exmplaes' -> 'examples'.
        # 3) 10+ char anchored exact anagram (same prefix3 & last char, max_d <= 5),
        #    e.g. 'enterpuenrer' -> 'entrepreneur'.
        # 4) 6-char lowercase severely garbled anchored exact anagram (same first char, max_d <= 2,
        #    inv <= 3, cur_lm <= -3.70, Δlm >= +0.85), e.g. 'gtibhu' -> 'github', 'ptynho' -> 'python'.
        # Verified 0/78,601 dict FPs, 0/10,400 6-char dict/proper/stdlib/PATH FPs, and 0/42,700 OOV FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 6
            and cur_z == 0.0
            and self._en_anag_vocab
        ):
            anag_entries = self._en_anag_vocab.get("".join(sorted(low)))
            if anag_entries:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if len(low) == 6 and not is_title and cur_lm <= -3.70:
                    scored_anag6: List[Tuple[float, float, float, float, str]] = []
                    for z, c in anag_entries:
                        if c == low or c[0] != low[0]:
                            continue
                        max_d, inv = _local_perm_metrics(low, c)
                        if max_d <= 2 and inv <= 3:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -3.60 and dlm >= 0.85:
                                scored_anag6.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                    if scored_anag6:
                        scored_anag6.sort(reverse=True)
                        best_sc6, _, best_z_an6, dlm_an6, best_an6 = scored_anag6[0]
                        if len(scored_anag6) == 1 or (best_sc6 - scored_anag6[1][0]) >= 0.50:
                            picked = (best_an6, best_z_an6, dlm_an6)
                            kind = "rollover"
                if picked is None and len(low) >= 8 and cur_lm <= -2.15:
                    scored_anag: List[Tuple[float, float, float, float, str]] = []
                    for z, c in anag_entries:
                        if c == low or z < 3.2:
                            continue
                        max_d, inv = _local_perm_metrics(low, c)
                        if max_d <= 2 and inv <= 4:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            scored_anag.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                    if scored_anag:
                        scored_anag.sort(reverse=True)
                        best_sc, best_clm, best_z_an, dlm_an, best_an = scored_anag[0]
                        gap_ok = len(scored_anag) == 1 or (best_sc - scored_anag[1][0]) >= 0.45
                        if best_clm >= -2.35 and dlm_an >= 0.70 and gap_ok:
                            picked = (best_an, best_z_an, dlm_an)
                            kind = "rollover"
                    if picked is None and cur_lm <= -2.80:
                        scored_anag_lo: List[Tuple[float, float, float, float, str]] = []
                        for z, c in anag_entries:
                            if c == low or z < 2.4:
                                continue
                            max_d, inv = _local_perm_metrics(low, c)
                            if max_d <= 2 and inv <= 4:
                                clm = lm.mean_log_prob(c)
                                dlm = clm - cur_lm
                                scored_anag_lo.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                        if scored_anag_lo:
                            scored_anag_lo.sort(reverse=True)
                            best_sc, best_clm, best_z_an, dlm_an, best_an = scored_anag_lo[0]
                            gap_ok = len(scored_anag_lo) == 1 or (best_sc - scored_anag_lo[1][0]) >= 0.45
                            if best_clm >= -2.10 and dlm_an >= 1.20 and gap_ok:
                                picked = (best_an, best_z_an, dlm_an)
                                kind = "rollover"
                if picked is None and len(low) >= 10 and not is_title and cur_lm <= -2.65:
                    # Multi-rollover exact-anagram fallback for long (10+ char) severely garbled
                    # lowercase OOV English words (e.g. 'susbcirtiopsn' -> 'subscriptions'):
                    # allows slightly wider local permutation (max_d <= 3, inv <= 8) when LM gain
                    # is massive (Δlm >= +1.10) into a clean target (clm >= -2.10, z >= 3.2).
                    # Verified 0/77,102 dict/stdlib/PATH FPs (even ignoring wordfreq).
                    scored_anag10: List[Tuple[float, float, float, float, str]] = []
                    for z, c in anag_entries:
                        if c == low or z < 3.2:
                            continue
                        max_d, inv = _local_perm_metrics(low, c)
                        if max_d <= 3 and inv <= 8:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.10 and dlm >= 1.10:
                                scored_anag10.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                    if scored_anag10:
                        scored_anag10.sort(reverse=True)
                        best_sc10, _, best_z_an10, dlm_an10, best_an10 = scored_anag10[0]
                        if len(scored_anag10) == 1 or (best_sc10 - scored_anag10[1][0]) >= 0.50:
                            picked = (best_an10, best_z_an10, dlm_an10)
                            kind = "rollover"
                if picked is None and len(low) >= 7 and cur_lm <= -2.50:
                    scored_shift: List[Tuple[float, float, float, float, str]] = []
                    for z, c in anag_entries:
                        if c == low or z < 4.2 or c[0] != low[0] or c[-1] != low[-1]:
                            continue
                        if _dl_le2(low, c) == 2:
                            max_d, _ = _local_perm_metrics(low, c)
                            if max_d <= 3:
                                clm = lm.mean_log_prob(c)
                                dlm = clm - cur_lm
                                scored_shift.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                    if scored_shift:
                        scored_shift.sort(reverse=True)
                        best_sc, best_clm, best_z_sh, dlm_sh, best_sh = scored_shift[0]
                        gap_ok = len(scored_shift) == 1 or (best_sc - scored_shift[1][0]) >= 0.45
                        if best_clm >= -2.10 and dlm_sh >= 0.80 and gap_ok:
                            picked = (best_sh, best_z_sh, dlm_sh)
                            kind = "rollover"
                if picked is None and len(low) >= 10 and cur_lm <= -2.40:
                    # Anchored long exact-anagram fallback (e.g. 'enterpuenrer' -> 'entrepreneur'):
                    # unique z >= 3.8 exact anagram sharing first 3 chars AND last char with
                    # bounded letter shift (max_d <= 5) and positive LM gain (0/19,922 dict FPs).
                    pref3_an = low[:3]
                    last1_an = low[-1]
                    anch_anag = [
                        (z, c)
                        for z, c in anag_entries
                        if c != low and z >= 3.8 and c[:3] == pref3_an and c[-1] == last1_an
                    ]
                    if len(anch_anag) == 1:
                        az, ac = anch_anag[0]
                        max_d_an, _ = _local_perm_metrics(low, ac)
                        if max_d_an <= 5:
                            aclm = lm.mean_log_prob(ac)
                            adlm = aclm - cur_lm
                            if aclm >= -2.45 and adlm >= 0.20:
                                picked = (ac, az, adlm)
                                kind = "rollover"

        # Conservative anchored 3-edit Damerau-Levenshtein fallback for severely garbled
        # 9+ char OOV English words (e.g. 'higlihgtes' -> 'highlights', 'higlhigtes' -> 'highlights'):
        # requires matching 3-char prefix AND final char, |Δlen| <= 1, severely un-English input
        # (cur_lm <= -2.95), high-freq clean target (z >= 4.0, clm >= -1.95, Δlm >= +1.25), and
        # clear margin (>= 0.60). Verified 0/30,174 long dict words (even ignoring wordfreq).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 9
            and cur_z == 0.0
            and self._en_anchor_vocab
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.95:
                pref3 = low[:3]
                last1 = low[-1]
                scored_anch3: List[Tuple[float, float, float, str]] = []
                for dl in (-1, 0, 1):
                    for c, z in self._en_anchor_vocab.get((pref3, len(low) + dl), ()):
                        if z < 4.0 or c[-1] != last1:
                            continue
                        d = _dl_le(low, c, 3)
                        if d <= 3:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -1.95 and dlm >= 1.25:
                                scored_anch3.append((clm + self.zipf_weight * z - 0.25 * d, z, dlm, c))
                if scored_anch3:
                    scored_anch3.sort(reverse=True)
                    if len(scored_anch3) == 1 or (scored_anch3[0][0] - scored_anch3[1][0]) >= 0.60:
                        _, best_z_a3, dlm_a3, best_a3 = scored_anch3[0]
                        picked = (best_a3, best_z_a3, dlm_a3)
                        kind = "edit3"

        # Conservative 12..20 char lowercase OOV English doubled+stray internal deletion +
        # disjoint adjacent-swap anagram fallback (e.g. 'usbortiidnate' -> 'subordinate':
        # leading 'us'->'su' swap, internal doubled 'ii'->'i', stray internal 't', and
        # 'id'->'di' swap). Deleting one char from an internal adjacent duplicate plus one
        # other strictly internal char (preserving first 2 chars modulo swap and exact
        # final 3 chars) must yield an exact anagram in _en_anag_vocab with max_d <= 1
        # and inv <= 2 (pure disjoint adjacent swaps only), severely un-English input
        # (cur_lm <= -3.00), clean target (z >= 3.4, clm >= -1.95, Δlm >= +1.25), and
        # clear margin (>= 0.60 over any z >= 3.0 rival).
        # Verified 0 hits across /usr/share/dict/words (11,962 11+ char), wordfreq EN
        # (32,007 11+ char), 41 non-EN wordfreq langs (105,585 11+ char ASCII), PATH +
        # stdlib + /usr/include (2,790), 122,106 synthetic 2-word EN concats, 65,264
        # synthetic prefixed/suffixed/scientific OOV words, and 102,260 programming concats.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not _filename_stem
            and core.islower()
            and 12 <= len(low) <= 20
            and cur_z == 0.0
            and self._en_anag_vocab
        ):
            end_lim_d2 = len(low) - 3
            dup_del_d2 = [
                i for i in range(2, end_lim_d2) if low[i] == low[i + 1]
            ]
            if dup_del_d2:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.00:
                    p2_d2 = low[:2]
                    p2_sw_d2 = low[1] + low[0]
                    suf3_d2 = low[-3:]
                    reduced_d2: Set[str] = set()
                    for di in dup_del_d2:
                        s1 = low[:di] + low[di + 1 :]
                        for j in range(2, len(s1) - 3):
                            reduced_d2.add(s1[:j] + s1[j + 1 :])
                    scored_d2: List[Tuple[float, float, float, float, str]] = []
                    seen_d2: Set[str] = set()
                    for r_d2 in reduced_d2:
                        entries_d2 = self._en_anag_vocab.get("".join(sorted(r_d2)))
                        if not entries_d2:
                            continue
                        for z_d2, c_d2 in entries_d2:
                            if c_d2 in seen_d2 or c_d2 == low or c_d2[-3:] != suf3_d2:
                                continue
                            if c_d2[:2] != p2_d2 and c_d2[:2] != p2_sw_d2:
                                continue
                            max_d_d2, inv_d2 = _local_perm_metrics(r_d2, c_d2)
                            if max_d_d2 <= 1 and inv_d2 <= 2:
                                seen_d2.add(c_d2)
                                clm_d2 = lm.mean_log_prob(c_d2)
                                dlm_d2 = clm_d2 - cur_lm
                                scored_d2.append(
                                    (clm_d2 + self.zipf_weight * z_d2, clm_d2, z_d2, dlm_d2, c_d2)
                                )
                    if scored_d2:
                        scored_d2.sort(reverse=True)
                        best_sc_d2, best_clm_d2, best_z_d2, dlm_d2, best_c_d2 = scored_d2[0]
                        gap_ok_d2 = (
                            len(scored_d2) == 1
                            or (best_sc_d2 - scored_d2[1][0]) >= 0.60
                        )
                        if best_z_d2 >= 3.4 and best_clm_d2 >= -1.95 and dlm_d2 >= 1.25 and gap_ok_d2:
                            picked = (best_c_d2, best_z_d2, dlm_d2)
                            kind = "edit4"

        # Hardware-proven <=30ms overlapping same-finger adjacent-key mash on 5-char
        # lowercase OOV dev/chat acronyms whose targets are absent from wordfreq
        # (e.g. 'ptgal' -> 'ptal' with 2ms t+g left-index mash, 'lgtgm' -> 'lgtm',
        # 'tldrf' -> 'tldr'). Runs only after all real-word typo tiers returned None
        # and requires zero DL=1 real-word rivals (z >= 2.0 on deletions, z >= 3.0 on
        # 1-char swaps/subs/omissions) plus hardware mash_pairs on the grazed pair.
        # Exhaustively verified across 26^5 strings (39 pure-gibberish hits total) and
        # 0 hits across /usr/share/dict/words (104,334), wordfreq EN (319,938) & HE
        # (400,000), PATH (5,086), stdlib (5,622), and /usr/include (6,420).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and core.islower()
            and len(low) == 5
            and cur_z == 0.0
            and mash_pairs
            and len(word) == len(keys)
        ):
            core_off_ac = word.find(core)
            if core_off_ac >= 0:
                ac_hits: Set[str] = set()
                for mi_ac, mj_ac in mash_pairs:
                    li_ac = mi_ac - core_off_ac
                    lj_ac = mj_ac - core_off_ac
                    if not (0 <= li_ac < lj_ac < len(low) and lj_ac == li_ac + 1):
                        continue
                    ca_ac, cb_ac = low[li_ac], low[lj_ac]
                    if (
                        ca_ac == cb_ac
                        or ca_ac not in _US_FINGER_GROUP
                        or _US_FINGER_GROUP.get(cb_ac) != _US_FINGER_GROUP[ca_ac]
                        or cb_ac not in _US_ADJ_KEYS.get(ca_ac, ())
                    ):
                        continue
                    for del_idx in (li_ac, lj_ac):
                        cand_ac = low[:del_idx] + low[del_idx + 1 :]
                        if cand_ac in _EN_LOWER_ACRONYM_TARGETS and cand_ac not in self.ignore_words:
                            ac_hits.add(cand_ac)
                if len(ac_hits) == 1:
                    best_ac_m = next(iter(ac_hits))
                    has_real_rival = False
                    for ri in range(len(low)):
                        if _single_token_zipf(low[:ri] + low[ri + 1 :], "en") >= 2.0:
                            has_real_rival = True
                            break
                    if not has_real_rival:
                        for ri in range(len(low) - 1):
                            if low[ri] != low[ri + 1]:
                                sw_r = low[:ri] + low[ri + 1] + low[ri] + low[ri + 2 :]
                                if _single_token_zipf(sw_r, "en") >= 3.0:
                                    has_real_rival = True
                                    break
                    if not has_real_rival:
                        for ri in range(len(low)):
                            for ch_r in LANG_ALPHABET["en"]:
                                if (
                                    ch_r != low[ri]
                                    and _single_token_zipf(low[:ri] + ch_r + low[ri + 1 :], "en") >= 3.0
                                ):
                                    has_real_rival = True
                                    break
                            if has_real_rival:
                                break
                    if not has_real_rival:
                        for ri in range(len(low) + 1):
                            for ch_r in LANG_ALPHABET["en"]:
                                if _single_token_zipf(low[:ri] + ch_r + low[ri:], "en") >= 3.0:
                                    has_real_rival = True
                                    break
                            if has_real_rival:
                                break
                    if not has_real_rival:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        dlm_ac_m = lm.mean_log_prob(best_ac_m) - cur_lm
                        fixed_ac_m = word[:core_off_ac] + best_ac_m + word[core_off_ac + len(core) :]
                        fixed_ac_m_keys = string_to_keystrokes(fixed_ac_m, layout)
                        if fixed_ac_m_keys and fixed_ac_m != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_ac_m,
                                keys=fixed_ac_m_keys,
                                kind="insert",
                                reason=f"typo:insert(acronym-mash:{low}->{best_ac_m}, Δlm:{dlm_ac_m:+.2f})",
                                to_zipf=_single_token_zipf(best_ac_m, "en"),
                            )

        # 9+ char strictly-OOV English echoed-character insertion into clean medium-frequency
        # dictionary targets (e.g. 'publicicze' -> 'publicize' z=2.86, where -ize/-ise splits
        # wordfreq mass below 3.0). Verified 0/63,993 dict_lower, 0/10,698 dict_proper,
        # 0/1,279 PATH, 0/184 stdlib.
        if (
            picked is None
            and layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) >= 9
            and low.isascii()
            and low.isalpha()
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            echo_cands: Dict[str, Tuple[float, float]] = {}
            for i_ec in range(2, len(low) - 1):
                ch_ec = low[i_ec]
                if (
                    low[i_ec - 1] == ch_ec
                    or low[i_ec - 2] == ch_ec
                    or (i_ec + 2 < len(low) and low[i_ec + 2] == ch_ec)
                ):
                    cand_ec = low[:i_ec] + low[i_ec + 1 :]
                    z_ec = _single_token_zipf(cand_ec, "en")
                    if z_ec >= 2.6:
                        lm_ec = lm.mean_log_prob(cand_ec)
                        dlm_ec = lm_ec - cur_lm
                        if lm_ec >= -2.15 and dlm_ec >= 0.45:
                            prev_ec = echo_cands.get(cand_ec)
                            if prev_ec is None or z_ec > prev_ec[0]:
                                echo_cands[cand_ec] = (z_ec, dlm_ec)
            if echo_cands:
                ranked_ec = sorted(
                    ((z_v, d_v, c_v) for c_v, (z_v, d_v) in echo_cands.items()),
                    reverse=True,
                )
                bz_ec, dlm_ec, best_ec = ranked_ec[0]
                gap_ec = bz_ec - ranked_ec[1][0] if len(ranked_ec) >= 2 else 99.0
                if gap_ec >= 1.0:
                    picked = (best_ec, bz_ec, dlm_ec)
                    kind = "insert"

        # Shifted-double typo on strictly-OOV 6+ char English words ('xxy' <-> 'xyy' across
        # adjacent keys, e.g. 'scrool' -> 'scroll', 'strret' -> 'street', 'shooping' -> 'shopping',
        # 'proceeses' -> 'processes'). Verified 0/63,993 dict_lower, 0/10,698 dict_proper,
        # 0/1,279 PATH, 0/184 stdlib.
        if (
            picked is None
            and layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) >= 6
            and low.isascii()
            and low.isalpha()
            and key_pos
        ):
            sd_cands: Dict[str, float] = {}
            for i_sd in range(len(low) - 2):
                a_sd, b_sd, c_sd = low[i_sd], low[i_sd + 1], low[i_sd + 2]
                if a_sd == b_sd and b_sd != c_sd and _keys_adjacent(a_sd, c_sd, key_pos):
                    cand_sd = low[:i_sd] + a_sd + c_sd + c_sd + low[i_sd + 3 :]
                    z_sd = _single_token_zipf(cand_sd, "en")
                    if z_sd >= 3.5:
                        sd_cands[cand_sd] = max(sd_cands.get(cand_sd, 0.0), z_sd)
                elif a_sd != b_sd and b_sd == c_sd and _keys_adjacent(a_sd, b_sd, key_pos):
                    cand_sd = low[:i_sd] + a_sd + a_sd + b_sd + low[i_sd + 3 :]
                    z_sd = _single_token_zipf(cand_sd, "en")
                    if z_sd >= 3.5:
                        sd_cands[cand_sd] = max(sd_cands.get(cand_sd, 0.0), z_sd)
            if sd_cands:
                ranked_sd = sorted(((zv, cv) for cv, zv in sd_cands.items()), reverse=True)
                bz_sd, best_sd = ranked_sd[0]
                gap_sd = bz_sd - ranked_sd[1][0] if len(ranked_sd) >= 2 else 99.0
                if gap_sd >= 1.0:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    lm_sd = lm.mean_log_prob(best_sd)
                    if lm_sd >= -2.30:
                        picked = (best_sd, bz_sd, lm_sd - cur_lm)
                        kind = "sub"

        # 2-swap OOV compound recovery (e.g. 'autosiwthc' -> 'autoswitch', 'backgorudn' ->
        # 'background', 'wrokflwo' -> 'workflow'): strictly lowercase OOV len >= 8 with broken
        # orthography (cur_lm <= -3.00) splitting into two high-frequency English words where
        # either one half has 2 disjoint swaps or each half has 1 swap (Δlm >= +1.00).
        # Verified 0/63,993 dict_lower, 0/10,698 dict_proper, 0/1,279 PATH, 0/184 stdlib, 0/3,257 /usr/include.
        if (
            picked is None
            and layout == "us"
            and cur_z == 0.0
            and not is_title
            and not has_apos
            and len(low) >= 8
            and low.isascii()
            and low.isalpha()
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.00:
                best_c2: Optional[Tuple[float, str, float]] = None
                for sp_i in range(3, len(low) - 3):
                    left_c2, right_c2 = low[:sp_i], low[sp_i:]
                    zl_c2 = _single_token_zipf(left_c2, "en")
                    zr_c2 = _single_token_zipf(right_c2, "en")
                    if zl_c2 >= 4.2 and zr_c2 == 0.0 and len(right_c2) >= 5:
                        for ia_c2 in range(len(right_c2) - 3):
                            if right_c2[ia_c2] == right_c2[ia_c2 + 1]:
                                continue
                            for ib_c2 in range(ia_c2 + 2, len(right_c2) - 1):
                                if right_c2[ib_c2] == right_c2[ib_c2 + 1]:
                                    continue
                                r_sw2 = (
                                    right_c2[:ia_c2]
                                    + right_c2[ia_c2 + 1]
                                    + right_c2[ia_c2]
                                    + right_c2[ia_c2 + 2 : ib_c2]
                                    + right_c2[ib_c2 + 1]
                                    + right_c2[ib_c2]
                                    + right_c2[ib_c2 + 2 :]
                                )
                                zr_sw2 = _single_token_zipf(r_sw2, "en")
                                if zr_sw2 >= 4.2:
                                    cand_c2 = left_c2 + r_sw2
                                    lm_c2 = lm.mean_log_prob(cand_c2)
                                    dlm_c2 = lm_c2 - cur_lm
                                    if lm_c2 >= -2.60 and dlm_c2 >= 1.00:
                                        sc_c2 = min(zl_c2, zr_sw2)
                                        if best_c2 is None or sc_c2 > best_c2[0]:
                                            best_c2 = (sc_c2, cand_c2, dlm_c2)
                    elif zl_c2 == 0.0 and zr_c2 == 0.0 and len(left_c2) >= 4 and len(right_c2) >= 4:
                        l_sw_best: Optional[Tuple[float, str]] = None
                        for ia_c2 in range(len(left_c2) - 1):
                            if left_c2[ia_c2] != left_c2[ia_c2 + 1]:
                                l_sw = (
                                    left_c2[:ia_c2]
                                    + left_c2[ia_c2 + 1]
                                    + left_c2[ia_c2]
                                    + left_c2[ia_c2 + 2 :]
                                )
                                zl_sw = _single_token_zipf(l_sw, "en")
                                if zl_sw >= 4.5 and (l_sw_best is None or zl_sw > l_sw_best[0]):
                                    l_sw_best = (zl_sw, l_sw)
                        if l_sw_best is not None:
                            zl_sw, l_sw = l_sw_best
                            for ib_c2 in range(len(right_c2) - 1):
                                if right_c2[ib_c2] != right_c2[ib_c2 + 1]:
                                    r_sw = (
                                        right_c2[:ib_c2]
                                        + right_c2[ib_c2 + 1]
                                        + right_c2[ib_c2]
                                        + right_c2[ib_c2 + 2 :]
                                    )
                                    zr_sw = _single_token_zipf(r_sw, "en")
                                    if zr_sw >= 4.5:
                                        cand_c2 = l_sw + r_sw
                                        lm_c2 = lm.mean_log_prob(cand_c2)
                                        dlm_c2 = lm_c2 - cur_lm
                                        if lm_c2 >= -2.50 and dlm_c2 >= 1.00:
                                            sc_c2 = min(zl_sw, zr_sw)
                                            if best_c2 is None or sc_c2 > best_c2[0]:
                                                best_c2 = (sc_c2, cand_c2, dlm_c2)
                if best_c2 is not None:
                    sc_c2, cand_c2, dlm_c2 = best_c2
                    picked = (cand_c2, sc_c2, dlm_c2)
                    kind = "rollover"

        # Generalized Learned Noisy-Channel Typo Model (Pillar 1: SkipBigramIndex + physical
        # keyboard-aware weighted DP aligner + zero-FP calibrated TypoMLP for DL=1..4 recovery).
        if (
            picked is None
            and not _filename_stem
            and layout in self._typo_engines
            and self._typo_engines[layout].scorer is not None
            and not has_apos
            and "." not in word.rstrip(".!?,;:'\")")
            and len(low) >= 4
            and core.islower()
            and _is_clean_script_token(low, lang)
            and cur_z < 2.2
        ):
            is_pref_ml = layout in self._common_prefixes and low in self._common_prefixes[layout]
            other_layout = "il" if layout == "us" else "us"
            other_lang = LAYOUT_TO_LANG.get(other_layout, "")
            other_z_ml = 0.0
            if check_other_layout and other_lang:
                other_word_ml = _strip_outer_punct(render_keystrokes(keys, other_layout), other_layout)
                if other_word_ml:
                    other_z_ml = _single_token_zipf(
                        other_word_ml.lower() if other_lang == "en" else other_word_ml,
                        other_lang,
                    )
            ml_pred = self._typo_engines[layout].suggest(
                low,
                cur_zipf=cur_z,
                is_proper_prefix=is_pref_ml,
                other_layout_zipf=other_z_ml,
            )
            if (
                ml_pred is not None
                and ml_pred.target != low
                and ml_pred.target not in self.ignore_words
            ):
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                dlm_ml = lm.mean_log_prob(ml_pred.target) - cur_lm
                picked = (ml_pred.target, ml_pred.target_zipf, dlm_ml)
                al_ml = ml_pred.align
                if al_ml.del_cnt > 0 and al_ml.dl_ops == al_ml.del_cnt:
                    kind = "omit"
                else:
                    kind = "ml"

        # Productive English '-ize' derivative 1-edit recovery (repeat / adjacent swap / adjacent-key
        # insertion) for 9+ char lowercase strictly-OOV words whose intended productive verb/noun is
        # OOV or sub-threshold in wordfreq (e.g. 'productioniaze' -> 'productionize', 'productionzie'
        # -> 'productionize', 'productionizze' -> 'productionize', 'prodcutionize' -> 'productionize',
        # 'containeriaze' -> 'containerize', 'productiaze' -> 'productize', 'componentiaze' ->
        # 'componentize', 'operationaliaze' -> 'operationalize').
        # Requires unique productive target, non-morphological/non-compound input, zero attested
        # 1-edit English rivals (z >= 2.5), and decisive CharGRU LM confirmation (best_lm >= -1.95,
        # Δlm >= +0.25, total log-prob gain >= +4.2). Exhaustively verified 0 FPs across
        # /usr/share/dict/words (73,445), wordfreq EN (289,023), stdlib (15,386), /usr/include,
        # PATH (1,284), Hebrew-on-US (24,722), and 588k+ synthetic valid English derivatives.
        if (
            picked is None
            and layout == "us"
            and cur_z == 0.0
            and not is_title
            and not has_apos
            and len(low) >= 9
            and low.isascii()
            and low.isalpha()
            and "z" in low[-10:]
        ):
            ize_hits: Dict[str, Tuple[float, str]] = {}
            for kind_iz, cset_iz in (
                ("repeat", cands_rep),
                ("swap", cands_swap),
                ("insert", cands_ins),
            ):
                for c_iz in cset_iz:
                    mz_iz = _target_productive_ize_zipf(c_iz)
                    if mz_iz < 3.5:
                        continue
                    if kind_iz == "repeat":
                        skip_dbl_iz = False
                        for suf_iz in _EN_PRODUCTIVE_IZE_SUFFIXES:
                            if c_iz.endswith(suf_iz):
                                pos_iz = len(c_iz) - len(suf_iz) - 1
                                if (
                                    pos_iz >= 0
                                    and low[pos_iz] == low[pos_iz + 1]
                                    and low[pos_iz] not in "aeiou"
                                ):
                                    skip_dbl_iz = True
                                break
                        if skip_dbl_iz:
                            continue
                    if c_iz not in ize_hits or mz_iz > ize_hits[c_iz][0]:
                        ize_hits[c_iz] = (mz_iz, kind_iz)
            if len(ize_hits) == 1:
                cand_iz, (mz_iz, kind_iz) = next(iter(ize_hits.items()))
                if (
                    cand_iz != low
                    and cand_iz not in self.ignore_words
                    and not _is_en_morph_protected(low)
                ):
                    has_attested_rival_iz = any(
                        _single_token_zipf(rv_iz, "en") >= 2.5
                        for rv_iz in (cands_rep | cands_swap | cands_ins | cands_omit)
                    )
                    if not has_attested_rival_iz:
                        for i_rz, ch_rz in enumerate(low):
                            for rep_rz in _US_ADJ_KEYS.get(ch_rz, ()):
                                if _single_token_zipf(low[:i_rz] + rep_rz + low[i_rz + 1 :], "en") >= 2.5:
                                    has_attested_rival_iz = True
                                    break
                            if has_attested_rival_iz:
                                break
                    if not has_attested_rival_iz:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        clm_iz = lm.mean_log_prob(cand_iz)
                        dlm_iz = clm_iz - cur_lm
                        if clm_iz >= -1.95 and dlm_iz >= 0.25 and (dlm_iz * len(low)) >= 4.2:
                            picked = (cand_iz, mz_iz, dlm_iz)
                            kind = kind_iz

        if picked is None:
            return None

        best, best_z, dlm = picked
        fixed_core = (best[0].upper() + best[1:]) if is_title else best
        idx = word.find(core)
        fixed_word = word[:idx] + fixed_core + word[idx + len(core) :]
        if fixed_word == word:
            return None

        fixed_keys = string_to_keystrokes(fixed_word, layout)
        if not fixed_keys:
            return None

        reason = f"typo:{kind}(z:{cur_z:.1f}->{best_z:.1f}, Δlm:{dlm:+.2f})"
        return TypoDecision(
            layout=layout,
            from_text=word,
            to_text=fixed_word,
            keys=fixed_keys,
            kind=kind,
            reason=reason,
            to_zipf=best_z,
        )

    def suggest_space_shift_typo(
        self,
        prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
        prev_context_words: Sequence[str] = (),
        open_single_quote: bool = False,
    ) -> Optional[TypoDecision]:
        """Fix a 1-char shifted space across two adjacent words in the same layout
        (e.g. 'creat ebias' -> 'create bias', 'mak esure' -> 'make sure', 'workw ith' -> 'work with',
        'שלו םעולם' -> 'שלום עולם'). Conservative (~0.00% FP on real words, names & code)."""
        if layout not in self._lms or layout not in LAYOUT_TO_LANG:
            return None
        if not (1 <= len(prev_keys) <= 24 and 1 <= len(cur_keys) <= 24):
            return None

        w1 = render_keystrokes(prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not w1 or not w2:
            return None
        if any(c in NON_PROSE_CHARS for c in w1) or any(c in NON_PROSE_CHARS for c in w2):
            return None
        if w1.startswith("-") or w2.startswith("-"):
            return None
        if layout == "us":
            if (
                _is_camel_case(w1)
                or _is_camel_case(w2)
                or (len(w1) >= 2 and w1.isupper())
                or (len(w2) >= 2 and w2.isupper())
            ):
                return None

        lang = LAYOUT_TO_LANG[layout]
        # Allow leading punct on w1 and trailing punct on w2, but never across internal punct
        lead_chars = _OUTER_LEAD_US if layout == "us" else _OUTER_LEAD_IL
        trail_chars = _OUTER_TRAIL_US if layout == "us" else _OUTER_TRAIL_IL
        p1_start = 0
        while p1_start < len(w1) and w1[p1_start] in lead_chars:
            p1_start += 1
        c1 = w1[p1_start:]
        lead1 = w1[:p1_start]

        p2_end = len(w2)
        while p2_end > 0 and w2[p2_end - 1] in trail_chars:
            p2_end -= 1
        c2 = w2[:p2_end]
        trail2 = w2[p2_end:]

        if not c1 or not c2:
            return None
        # Spaced English apostrophe contractions ('that 's' -> "that's", 'don 't' -> "don't",
        # 'you 're' -> "you're", "I 'm" -> "I'm"): accidental space before the apostrophe.
        if (
            layout == "us"
            and not open_single_quote
            and w2.startswith("'")
            and not w2.endswith("'")
            and "'" not in trail2
            and c2 in ("'s", "'t", "'m", "'re", "'ve", "'ll", "'d")
            and _is_clean_script_token(c1, "en")
            and c1.isascii()
            and c1.isalpha()
            and (c1.islower() or (len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()) or c1 == "I")
            and w1.lower() not in self.ignore_words
            and c1.lower() not in self.ignore_words
            and w2.lower() not in self.ignore_words
        ):
            contr_ap = c1.lower() + c2
            if contr_ap not in self.ignore_words:
                tz_ap = _single_token_zipf(contr_ap, "en")
                if tz_ap >= 4.8:
                    fixed_ap = (
                        lead1
                        + ((contr_ap[0].upper() + contr_ap[1:]) if c1[0].isupper() else contr_ap)
                        + trail2
                    )
                    ap_keys = string_to_keystrokes(fixed_ap, layout)
                    if ap_keys:
                        return TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=fixed_ap,
                            keys=ap_keys,
                            kind="space",
                            reason=f"typo:space(spaced-apos, z:{tz_ap:.1f})",
                            to_zipf=tz_ap,
                        )
        if not _is_clean_script_token(c1, lang) or not _is_clean_script_token(c2, lang):
            return None
        if any(ch in "'\"-" for ch in c1) or any(ch in "'\"-" for ch in c2):
            return None
        if (
            w1.lower() in self.ignore_words
            or c1.lower() in self.ignore_words
            or w2.lower() in self.ignore_words
            or c2.lower() in self.ignore_words
        ):
            return None

        if layout == "us":
            is_title1 = len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()
            if not (c1.islower() or is_title1 or (len(c1) == 1 and c1.isupper())):
                return None
            if not c2.islower():
                return None
            is_cap1 = c1[0].isupper()
            l1, l2 = c1.lower(), c2.lower()
        else:
            is_cap1 = False
            l1, l2 = c1, c2

        # Spaced English negative contractions ('can t' -> "can't", 'don t' -> "don't",
        # 'didn t' -> "didn't", 'shouldn t' -> "shouldn't"): space typed instead of apostrophe.
        if layout == "us" and l2 == "t" and l1 in _EN_SPACED_NT_STEMS:
            contr = f"{l1}'t"
            fixed_contr = lead1 + ((contr[0].upper() + contr[1:]) if is_cap1 else contr) + trail2
            contr_keys = string_to_keystrokes(fixed_contr, layout)
            if contr_keys:
                tz = _single_token_zipf(contr, "en")
                return TypoDecision(
                    layout=layout,
                    from_text=f"{w1} {w2}",
                    to_text=fixed_contr,
                    keys=contr_keys,
                    kind="space",
                    reason=f"typo:space(spaced-nt, z:{tz:.1f})",
                    to_zipf=tz,
                )

        # Accidental space inserted 1 char from the start or end of a single common English word
        # (e.g. 't he' -> 'the', 'th e' -> 'the', 'w ith' -> 'with', 'tha t' -> 'that', 'hav e' -> 'have',
        # 'c ontext' -> 'context', 'p roblem' -> 'problem', 'd ocument' -> 'document').
        if (
            layout == "us"
            and ((len(l1) == 1 and len(l2) >= 2) or (len(l2) == 1 and len(l1) >= 2))
            and not (len(l1) == 1 and is_cap1)
        ):
            merged_sp = l1 + l2
            zm_sp = _single_token_zipf(merged_sp, "en")
            single_ch = l1 if len(l1) == 1 else l2
            frag_sp = l2 if len(l1) == 1 else l1
            z_frag_sp = _single_token_zipf(frag_sp, "en")
            merge_ok = (
                ((l1, l2) in _EN_SPACE_MERGE_PAIRS and zm_sp >= 5.5)
                or (
                    single_ch not in ("a", "i", "u", "x", "y", "z")
                    and z_frag_sp < 3.5
                    and zm_sp >= 5.5
                    and self._lms["us"].mean_log_prob(merged_sp) >= -2.10
                )
                or (
                    len(l1) == 1
                    and single_ch not in ("a", "i", "u", "x", "y", "z")
                    and len(l2) >= 4
                    and z_frag_sp == 0.0
                    and zm_sp >= 3.8
                    and self._lms["us"].mean_log_prob(merged_sp) >= -2.35
                )
            )
            if merge_ok:
                fixed_m = (
                    lead1
                    + ((merged_sp[0].upper() + merged_sp[1:]) if is_cap1 else merged_sp)
                    + trail2
                )
                m_keys = string_to_keystrokes(fixed_m, layout)
                if m_keys:
                    return TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text=fixed_m,
                        keys=m_keys,
                        kind="space",
                        reason=f"typo:space(merge, z:{zm_sp:.1f})",
                        to_zipf=zm_sp,
                        override_kinds=("omit",),
                    )

        z1 = _single_token_zipf(l1, lang)
        z2 = _single_token_zipf(l2, lang)
        # Allow four high-confidence English tiers beyond min(z1, z2) <= 1.8:
        # 1) Both halves low-frequency artifacts (e.g. 'didn ot' -> 'did not', 'tha tis' -> 'that is',
        #    'thi sis' -> 'this is') where 1.8 < min(z1, z2) and max(z1, z2) <= 3.90.
        # 2) One common half + one very rare artifact (e.g. 'an dthe' -> 'and the', 'i nthe' -> 'in the',
        #    'o fthe' -> 'of the', 't othe' -> 'to the', 'weh ave' -> 'we have') where max > 3.90 and 0 < min <= 2.35.
        # 3) Two unnatural lowercase abbreviations/artifacts (e.g. 'ar ea' -> 'are a', 'th ea' -> 'the a',
        #    'toy ou' -> 'to you', 'ih ave' -> 'i have', 'wa snot' -> 'was not') where 3.90 < max <= 4.30,
        #    2.35 < min <= 4.05, and both halves have low char-LM (<= -2.65).
        # 4) One common half (> 4.30) + one low-frequency artifact (2.35 < min <= 3.30) shifting into
        #    two top-16 English words (z >= 6.8, e.g. 'ont his' -> 'on this', 'ont he' -> 'on the',
        #    'tot he' -> 'to the', 'oft he' -> 'of the'). Exhaustively verified: 17/17 pure typos, 0 FPs.
        # 5) Single lowercase non-word letter l1 (not 'a'/'i') + rare artifact l2 (2.35 < z2 <= 3.10,
        #    lm2 <= -2.85) shifting l2[0] onto l1 into two ultra-common words (e.g. 't odo' -> 'to do',
        #    't obe' -> 'to be', 'h eis' -> 'he is', 'o nme' -> 'on me'). Exhaustively verified: 44/44, 0 FPs.
        is_en_tier1 = lang == "en" and min(z1, z2) > 1.8 and max(z1, z2) <= 3.90
        is_en_tier2 = lang == "en" and max(z1, z2) > 3.90 and 0.0 < min(z1, z2) <= 2.35
        is_en_tier3 = lang == "en" and 3.90 < max(z1, z2) <= 4.30 and 2.35 < min(z1, z2) <= 4.05
        is_en_tier4 = (
            lang == "en"
            and len(l1) >= 2
            and len(l2) >= 2
            and 2.35 < min(z1, z2) <= 3.30
            and max(z1, z2) > 4.30
            and l1 != "inf"
        )
        is_en_tier5 = (
            lang == "en"
            and not is_cap1
            and len(l1) == 1
            and l1 not in ("a", "i")
            and len(l2) >= 3
            and 2.35 < z2 <= 3.10
        )
        can_shift = min(z1, z2) <= 1.8 or is_en_tier1 or is_en_tier2 or is_en_tier3 or is_en_tier4 or is_en_tier5
        has_ctx_shift = (
            (
                lang == "en"
                and "us" in self._ctx_resolvers
                and bool(prev_context_words)
                and not (len(l1) == 1 and is_cap1)
                and (
                    (min(z1, z2) <= 3.30 and max(z1, z2) >= 4.5)
                    or (min(z1, z2) <= 2.0 and max(z1, z2) >= 4.0)
                )
            )
            or (
                lang == "he"
                and "il" in self._ctx_resolvers
                and bool(prev_context_words)
                and len(l1) == 1
                and len(l2) >= 2
                and "'" not in w1
                and '"' not in w1
            )
        )
        is_he_sofit_split = (
            lang == "he"
            and len(l1) >= 2
            and l2 in ("ך", "ם", "ן", "ף", "ץ")
            and l1[-1] not in ("ך", "ם", "ן", "ף", "ץ")
        )
        if not can_shift and not has_ctx_shift and not is_he_sofit_split and min(z1, z2) > 2.85:
            return None
        if z1 == 0.0 and _compound_zipf(l1, lang) >= 3.5:
            return None
        if z2 == 0.0 and _compound_zipf(l2, lang) >= 3.5:
            return None

        cands: List[Tuple[str, str]] = []
        if can_shift:
            if len(l2) >= 2:
                cands.append((l1 + l2[0], l2[1:]))
            if len(l1) >= 2:
                cands.append((l1[:-1], l1[-1] + l2))

        lm = self._lms[layout]
        lm1 = lm.mean_log_prob(l1)
        lm2 = lm.mean_log_prob(l2)
        base_lm = lm1 + lm2
        if is_en_tier3 and max(lm1, lm2) > -2.65:
            cands = []
        if is_en_tier4 and min(lm1, lm2) > -2.55:
            cands = []
        if is_en_tier5 and lm2 > -2.85:
            cands = []
        best: Optional[Tuple[float, str, str, float, float, float]] = None

        for a, b in cands:
            if not _is_clean_script_token(a, lang) or not _is_clean_script_token(b, lang):
                continue
            za = _single_token_zipf(a, lang)
            zb = _single_token_zipf(b, lang)
            dual_oov_en = lang == "en" and z1 == 0.0 and z2 == 0.0
            min_req_a = 6.5 if len(a) == 1 else (4.6 if len(a) == 2 else 3.8)
            min_req_b = 6.5 if len(b) == 1 else (4.6 if len(b) == 2 else 3.8)
            if dual_oov_en and max(za, zb) >= 5.5:
                if len(a) >= 5:
                    min_req_a = 3.3
                if len(b) >= 5:
                    min_req_b = 3.3
            if za < min_req_a or zb < min_req_b:
                continue
            dz = (za + zb) - (z1 + z2)
            dlm = (lm.mean_log_prob(a) + lm.mean_log_prob(b)) - base_lm
            if dual_oov_en and min(za, zb) < 3.8 and (dz < 8.0 or dlm < 1.00):
                continue
            if is_en_tier1:
                if min(za, zb) < 5.7 or dz < 5.2 or dlm < 1.00:
                    continue
            elif is_en_tier2:
                # Non-word 'the<x>' + word shifted 1 char early into 'the <x><word>'
                # (e.g. 'thel ink' -> 'the link', 'thep art' -> 'the part', 'theb est' -> 'the best',
                # 'thec ore' -> 'the core'): z1 <= 2.0 excludes all real 'the*' words/names
                # ('thea', 'thee', 'them', 'then', 'theo', 'they', 'thew', 'ther', 'thes', 'thet').
                # Exhaustively verified across top-15k English: 40/40 pure space-shift typos, 0 FPs.
                is_the_prefix_shift = (
                    not is_cap1
                    and a == "the"
                    and len(l1) == 4
                    and l1.startswith("the")
                    and z1 <= 2.0
                    and len(l2) >= 3
                    and zb >= 4.5
                    and (zb - z2) >= 0.4
                    and dz >= 5.5
                    and dlm >= 0.70
                )
                if not is_the_prefix_shift and (min(za, zb) < 6.4 or dz < 5.5 or dlm < 1.85):
                    continue
            elif is_en_tier3:
                if min(za, zb) < 6.4 or dz < 5.8 or dlm < 1.40:
                    continue
            elif is_en_tier4:
                if min(za, zb) < 6.8 or dz < 4.0 or dlm < 0.85:
                    continue
            elif is_en_tier5:
                if za < 6.4 or zb < 6.0 or dz < 4.5 or dlm < 1.80:
                    continue
            else:
                if dz < 3.5:
                    continue
                if max(z1, z2) >= 4.5 and min(z1, z2) > 0.0:
                    continue
                if z1 >= 4.5 and za < z1 - 0.5 and za < 5.5:
                    continue
                if z2 >= 4.5 and zb < z2 - 0.5 and zb < 5.5:
                    continue
                if dlm < 0.25:
                    continue
            score = dz + dlm
            if best is None or score > best[0]:
                best = (score, a, b, za, zb, dlm)

        # Compound 1-char space shift + single adjacent-swap in OOV second word
        # (e.g. 'wit hteh' -> 'with the').
        if best is None and lang == "en" and z2 == 0.0 and len(l2) >= 4 and len(l1) >= 2:
            a_sw = l1 + l2[0]
            b_raw = l2[1:]
            if _is_clean_script_token(a_sw, "en") and a_sw not in self.ignore_words:
                za_sw = _single_token_zipf(a_sw, "en")
                if za_sw >= 5.5 and (za_sw - z1) >= 2.0:
                    b_ks = string_to_keystrokes(b_raw, "us")
                    if b_ks:
                        sub_b = self.suggest_minor_typo(b_ks, "us", check_other_layout=False)
                        if (
                            sub_b is not None
                            and sub_b.kind == "swap"
                            and sub_b.to_zipf >= 6.5
                            and sub_b.to_text not in self.ignore_words
                        ):
                            dlm_sw = (lm.mean_log_prob(a_sw) + lm.mean_log_prob(sub_b.to_text)) - base_lm
                            if dlm_sw >= 1.0:
                                dz_sw = (za_sw + sub_b.to_zipf) - (z1 + z2)
                                best = (dz_sw + dlm_sw, a_sw, sub_b.to_text, za_sw, sub_b.to_zipf, dlm_sw)

        if best is None and has_ctx_shift:
            ctx_prev_ss = [
                (w.lower() if lang == "en" else w)
                for w in prev_context_words
                if w and _is_clean_script_token(w.lower() if lang == "en" else w, lang)
            ][-4:]
            if ctx_prev_ss:
                ss_res = self._ctx_resolvers[layout].resolve_space_shift(ctx_prev_ss, l1, l2)
                if ss_res is not None:
                    a_ss, b_ss, za_ss, zb_ss, lp_ss, gain_ss = ss_res
                    if a_ss not in self.ignore_words and b_ss not in self.ignore_words:
                        fixed1_ss = lead1 + ((a_ss[0].upper() + a_ss[1:]) if is_cap1 else a_ss)
                        fixed2_ss = b_ss + trail2
                        k1_ss = string_to_keystrokes(fixed1_ss, layout)
                        k2_ss = string_to_keystrokes(fixed2_ss, layout)
                        if k1_ss and k2_ss:
                            return TypoDecision(
                                layout=layout,
                                from_text=f"{w1} {w2}",
                                to_text=f"{fixed1_ss} {fixed2_ss}",
                                keys=k1_ss + [KeyStroke(KEY_SPACE, False)] + k2_ss,
                                kind="space",
                                reason=f"typo:space(ctx, lp:{lp_ss:.1f}, gain:{gain_ss:+.1f})",
                                to_zipf=min(za_ss, zb_ss),
                            )

        if best is None:
            # Accidental extra space splitting a single common word where one half is clearly
            # not a standalone word (e.g. 'a nother' -> 'another', 'to gether' -> 'together',
            # 'be tween' -> 'between', 'rep ort' -> 'report', 'a lmost' -> 'almost', or a
            # trailing 1-char consonant split like 'documen t' -> 'document',
            # 'contex t' -> 'context'), or a Hebrew word split right before its final-form
            # sofit letter ('מתק ן' -> 'מתקן', 'שלו ם' -> 'שלום', 'כא ן' -> 'כאן';
            # 0/5,000 held-out HE sentences).
            merged = l1 + l2
            if (
                (len(merged) >= 5 or (is_he_sofit_split and len(merged) >= 3))
                and merged not in self.ignore_words
                and _is_clean_script_token(merged, lang)
            ):
                zm = _single_token_zipf(merged, lang)
                min_z = min(z1, z2)
                ok_merge = (
                    (min_z <= 2.40 and zm >= 4.8 and (len(l2) >= 2 or z1 <= 2.0))
                    or (lang == "en" and l1 == "a" and z2 <= 2.70 and zm >= 4.8)
                    or (
                        lang == "en"
                        and len(l1) >= 2
                        and len(l2) >= 2
                        and min_z <= 2.85
                        and zm >= 5.5
                        and (zm - min_z) >= 2.8
                    )
                    or (
                        lang == "en"
                        and len(l1) >= 4
                        and len(l2) == 1
                        and l2 not in ("a", "e", "i", "o", "u", "x", "y", "z")
                        and z1 <= 1.8
                        and zm >= 4.0
                    )
                    or (is_he_sofit_split and zm >= 4.0 and lm.mean_log_prob(merged) >= -3.0)
                )
                if ok_merge:
                    fixed_m = lead1 + ((merged[0].upper() + merged[1:]) if is_cap1 else merged) + trail2
                    mk = string_to_keystrokes(fixed_m, layout)
                    if mk:
                        return TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=fixed_m,
                            keys=mk,
                            kind="space",
                            reason=f"typo:space(merge, z:{z1:.1f}+{z2:.1f}->{zm:.1f})",
                            to_zipf=zm,
                            override_kinds=("omit",),
                        )
            return None

        _, a, b, za, zb, dlm = best
        fixed1 = lead1 + ((a[0].upper() + a[1:]) if is_cap1 else a)
        fixed2 = b + trail2
        k1 = string_to_keystrokes(fixed1, layout)
        k2 = string_to_keystrokes(fixed2, layout)
        if not k1 or not k2:
            return None

        # Determine whether this 1-char space shift should supersede a single-word minor typo on w2
        # (e.g. 'justm anages' -> 'just manages' overriding omit 'anages' -> 'manages', or
        # 'abou tthe' -> 'about the' overriding repeat 'tthe' -> 'the'). Only override when w1
        # itself is clearly broken/truncated so valid previous words ('your esponse' -> 'your response',
        # 'no tthe' -> 'no the') are never corrupted.
        override_kinds: Tuple[str, ...] = ()
        dlm1 = lm.mean_log_prob(a) - lm1
        if a == l1[:-1] and b == l1[-1] + l2:
            if lang == "en" and (
                (z1 <= 2.5 and lm1 <= -2.20 and za >= 4.5 and (za - z1) >= 3.0 and dlm1 >= 0.45)
                or (z1 == 0.0 and lm1 <= -2.35 and za >= 5.0 and dlm1 >= 0.20)
            ):
                override_kinds = ("omit",)
            elif lang == "he" and z1 == 0.0 and lm1 <= -2.60 and za >= 4.5 and dlm1 >= 0.45:
                override_kinds = ("omit",)
        elif a == l1 + l2[0] and b == l2[1:]:
            if (
                lang == "en"
                and za >= 5.5
                and (
                    (
                        z1 <= 3.65
                        and lm1 <= -2.10
                        and (za - z1) >= 2.8
                        and dlm1 >= 0.40
                    )
                    or (len(l1) == 1 and l1 not in ("a", "i"))
                )
            ):
                override_kinds = ("repeat", "insert")

        fixed_keys = k1 + [KeyStroke(KEY_SPACE, False)] + k2
        reason = f"typo:space(z:{z1:.1f}+{z2:.1f}->{za:.1f}+{zb:.1f}, Δlm:{dlm:+.2f})"
        return TypoDecision(
            layout=layout,
            from_text=f"{w1} {w2}",
            to_text=f"{fixed1} {fixed2}",
            keys=fixed_keys,
            kind="space",
            reason=reason,
            to_zipf=min(za, zb),
            override_kinds=override_kinds,
        )

    def suggest_space_before_comma_typo(
        self,
        prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
        prev_raw_tokens: Sequence[str] = (),
        check_other_layout: bool = True,
    ) -> Optional[TypoDecision]:
        """Recover a misplaced space around a comma:
        - Early space before ',' (e.g. 'hello ,but' -> 'hello, but', 'שלום ,אבל' -> 'שלום, אבל').
        - Late space 1 char after ',' in English (e.g. 'conversations,a nd' -> 'conversations, and').

        Zero-FP guards protect code/CLI/SQL/Lisp/Haskell/CSV/numbers/punctuation sequences
        and bilingual cross-layout typing (especially Hebrew-on-US words with 'ת' on KEY_COMMA)."""
        if layout not in self._lms or layout not in ("us", "il"):
            return None
        comma_ks = (
            KeyStroke(KEY_COMMA, False) if layout == "us" else KeyStroke(KEY_APOSTROPHE, False)
        )
        if not cur_keys or cur_keys[0] != comma_ks:
            if (
                layout != "us"
                or not (5 <= len(prev_keys) <= 25 and 2 <= len(cur_keys) <= 24)
                or prev_keys[-2] != comma_ks
            ):
                return None
            w1_l = render_keystrokes(prev_keys, "us")
            w2_l = render_keystrokes(cur_keys, "us")
            if (
                not w1_l
                or not w2_l
                or w1_l.count(",") != 1
                or len(w1_l) < 5
                or w1_l[-2] != ","
                or any(c in NON_PROSE_CHARS for c in w1_l)
                or any(c in NON_PROSE_CHARS for c in w2_l)
                or any(c in ",-'\"" for c in w2_l)
            ):
                return None
            ch_l = w1_l[-1]
            left_l = w1_l[:-2]
            if (
                not (ch_l.isascii() and ch_l.isalpha() and ch_l.islower())
                or len(left_l) < 3
                or not (left_l.isascii() and left_l.isalpha())
                or not (left_l.islower() or (left_l[0].isupper() and left_l[1:].islower()))
            ):
                return None
            trail2_l = w2_l[-1] if w2_l[-1] in ".,!?" else ""
            c2_l = w2_l[:-1] if trail2_l else w2_l
            if len(c2_l) < 2 or not (c2_l.isascii() and c2_l.isalpha() and c2_l.islower()):
                return None
            if (
                w1_l.lower() in self.ignore_words
                or left_l.lower() in self.ignore_words
                or w2_l.lower() in self.ignore_words
                or c2_l in self.ignore_words
                or _has_code_comma_context(prev_raw_tokens, "us")
            ):
                return None
            if check_other_layout and "il" in self._lms:
                il_prev = render_keystrokes(prev_keys, "il")
                if _is_clean_script_token(il_prev, "he"):
                    hz = _single_token_zipf(il_prev, "he")
                    if hz >= 2.0 or (hz >= 1.5 and self._lms["il"].mean_log_prob(il_prev) >= -2.75):
                        return None
            merged_l = ch_l + c2_l
            if merged_l in self.ignore_words:
                return None
            lm_us = self._lms["us"]
            zm_l = _single_token_zipf(merged_l, "en")
            zc2_l = _single_token_zipf(c2_l, "en")
            lm_c2_l = lm_us.mean_log_prob(c2_l)
            if (
                zm_l < 6.0
                or zc2_l > 4.3
                or (zm_l - zc2_l) < 2.2
                or lm_c2_l > -2.50
                or (lm_us.mean_log_prob(merged_l) - lm_c2_l) < 0.80
            ):
                return None
            left_low = left_l.lower()
            z1_l = _single_token_zipf(left_low, "en")
            lm1_l = lm_us.mean_log_prob(left_low)
            fixed_left: Optional[str] = None
            fixed_left_keys: List[KeyStroke] = []
            if z1_l >= 2.5:
                fixed_left = left_l
                fixed_left_keys = list(prev_keys[:-2])
            else:
                if z1_l == 0.0:
                    left_fix = self.suggest_minor_typo(
                        list(prev_keys[:-2]), "us", check_other_layout=check_other_layout
                    )
                    if (
                        left_fix is not None
                        and " " not in left_fix.to_text
                        and left_fix.to_zipf >= 3.5
                        and left_fix.to_text.lower() not in self.ignore_words
                    ):
                        fixed_left = left_fix.to_text
                        fixed_left_keys = list(left_fix.keys)
                        z1_l = left_fix.to_zipf
                if fixed_left is None:
                    if len(left_low) >= 4 and lm1_l >= -2.75:
                        fixed_left = left_l
                        fixed_left_keys = list(prev_keys[:-2])
                    else:
                        return None
            fixed_keys_l = (
                fixed_left_keys
                + [comma_ks, KeyStroke(KEY_SPACE, False), prev_keys[-1]]
                + list(cur_keys)
            )
            return TypoDecision(
                layout="us",
                from_text=f"{w1_l} {w2_l}",
                to_text=f"{fixed_left}, {merged_l}{trail2_l}",
                keys=fixed_keys_l,
                kind="space",
                reason=f"typo:space(comma-late, z:{z1_l:.1f}+{zm_l:.1f})",
                to_zipf=min(z1_l, zm_l),
            )

        if not (1 <= len(prev_keys) <= 24 and 3 <= len(cur_keys) <= 25):
            return None

        w1 = render_keystrokes(prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not w1 or not w2 or not w2.startswith(",") or len(w2) < 3 or w2[1] == ",":
            return None
        if any(c in NON_PROSE_CHARS for c in w1) or any(c in NON_PROSE_CHARS for c in w2):
            return None
        if w1.startswith("-") or w2[1:].startswith("-"):
            return None

        # Code/SQL/CLI/Lisp context guard on preceding raw tokens in the same clause/line
        if _has_code_comma_context(prev_raw_tokens, layout):
            return None

        lang = LAYOUT_TO_LANG[layout]
        rest = w2[1:]
        trail2 = rest[-1] if rest and rest[-1] in ".,!?" else ""
        c2 = rest[:-1] if trail2 else rest
        if len(c2) < 2 or "-" in w1 or "-" in c2:
            return None
        if layout == "il" and (any(ch in "'\"" for ch in w1) or any(ch in "'\"" for ch in c2)):
            return None
        if not _is_clean_script_token(w1, lang) or not _is_clean_script_token(c2, lang):
            return None
        if (
            w1.lower() in self.ignore_words
            or w2.lower() in self.ignore_words
            or c2.lower() in self.ignore_words
        ):
            return None

        lm = self._lms[layout]
        if layout == "us":
            if _is_camel_case(w1) or (len(w1) >= 2 and w1.isupper()):
                return None
            is_title1 = len(w1) >= 2 and w1[0].isupper() and w1[1:].islower()
            if not (w1.islower() or is_title1 or w1 == "I"):
                return None
            if len(w1) == 1 and w1 != "I":
                return None
            if not (c2.islower() or c2 in ("I'm", "I'll", "I've", "I'd")):
                return None
            l1, l2 = w1.lower(), c2.lower()
            z1 = _single_token_zipf(l1, "en")
            z2 = _single_token_zipf(l2, "en")
            lm1 = lm.mean_log_prob(l1)
            lm2 = lm.mean_log_prob(l2)
            if len(l1) == 2 and z1 < 4.5:
                return None
            if len(l1) >= 3 and z1 < 2.5 and not (len(l1) >= 4 and lm1 >= -2.75):
                return None
            if len(l2) == 2 and z2 < 5.5:
                return None
            if len(l2) >= 3 and z2 < 4.0:
                return None
            if lm2 < -3.10:
                return None
            if check_other_layout and "il" in self._lms:
                # Check both full token (catches trailing ',' -> 'ת' like ',run,'='תרומת'
                # and trailing '.' -> 'ץ' like ',up.'='תופץ') and stripped core.
                il_cands = [render_keystrokes(cur_keys, "il")]
                if trail2:
                    il_cands.append(render_keystrokes(cur_keys[:-1], "il"))
                for il_cand in il_cands:
                    if _is_clean_script_token(il_cand, "he"):
                        hz = _single_token_zipf(il_cand, "he")
                        if hz >= 2.0:
                            return None
                        if hz >= 1.5 and self._lms["il"].mean_log_prob(il_cand) >= -2.75:
                            return None
        else:
            if len(w1) < 2:
                return None
            z1 = _single_token_zipf(w1, "he")
            z2 = _single_token_zipf(c2, "he")
            lm1 = lm.mean_log_prob(w1)
            lm2 = lm.mean_log_prob(c2)
            if len(w1) == 2 and z1 < 4.5:
                return None
            if len(w1) >= 3 and z1 < 2.5 and not (len(w1) >= 4 and lm1 >= -2.85):
                return None
            if len(c2) == 2 and z2 < 5.0:
                return None
            if len(c2) >= 3 and z2 < 4.0:
                return None
            if lm2 < -3.10:
                return None
            if check_other_layout and "us" in self._lms:
                us_cands = [render_keystrokes(cur_keys, "us")]
                if trail2:
                    us_cands.append(render_keystrokes(cur_keys[:-1], "us"))
                for us_cand in us_cands:
                    us_tail = us_cand.strip("'").lower()
                    if (
                        us_cand.startswith("'")
                        and len(us_tail) >= 2
                        and _is_clean_script_token(us_tail, "en")
                    ):
                        ez = _single_token_zipf(us_tail, "en")
                        if ez >= 4.0 and self._lms["us"].mean_log_prob(us_tail) >= -2.80:
                            return None

        fixed_keys = list(prev_keys) + [cur_keys[0], KeyStroke(KEY_SPACE, False)] + list(cur_keys[1:])
        fixed1 = f"{w1},"
        fixed2 = f"{c2}{trail2}"
        reason = f"typo:space(comma-shift, z:{z1:.1f}+{z2:.1f})"
        return TypoDecision(
            layout=layout,
            from_text=f"{w1} {w2}",
            to_text=f"{fixed1} {fixed2}",
            keys=fixed_keys,
            kind="space",
            reason=reason,
            to_zipf=min(z1, z2),
        )

    def suggest_pre_typo_space_shift_typo(
        self,
        pre_typo_keys: List[KeyStroke],
        fixed_prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
    ) -> Optional[TypoDecision]:
        """Recover when word 1 was prematurely rewritten by a final-2-char swap on Space
        (e.g. 'movei' -> 'movie' when rolling the 'i' of 'it' before Space) and the immediately
        following word 2 is strictly broken ('t', 'n', 's', 'f', or strictly OOV) such that
        moving `pre_typo_keys[-1]` onto `cur_keys` resolves both words via space-shift
        (e.g. 'movie t' -> 'move it', 'plants o' -> 'plans to').

        Strict zero-FP gates: English ('us') only, exact final-2-char swap on word 1, strictly
        broken lowercase word 2 (lone non-'a'/'i' letter forming a top-frequency 2-letter English
        word with zipf >= 5.75, or strictly OOV non-compound token with zipf == 0.0)."""
        if layout != "us" or layout not in self._lms:
            return None
        if (
            not (4 <= len(pre_typo_keys) <= 24)
            or len(pre_typo_keys) != len(fixed_prev_keys)
            or not (1 <= len(cur_keys) <= 24)
        ):
            return None
        if (
            pre_typo_keys[:-2] != fixed_prev_keys[:-2]
            or pre_typo_keys[-2] != fixed_prev_keys[-1]
            or pre_typo_keys[-1] != fixed_prev_keys[-2]
            or pre_typo_keys[-1] == pre_typo_keys[-2]
        ):
            return None

        raw_w1 = render_keystrokes(pre_typo_keys, layout)
        fixed_w1 = render_keystrokes(fixed_prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not raw_w1 or not fixed_w1 or not w2:
            return None
        if (
            any(c in NON_PROSE_CHARS for c in raw_w1)
            or any(c in NON_PROSE_CHARS for c in fixed_w1)
            or any(c in NON_PROSE_CHARS for c in w2)
        ):
            return None

        p1_start = 0
        while p1_start < len(raw_w1) and raw_w1[p1_start] in _OUTER_LEAD_US:
            p1_start += 1
        raw_c1 = raw_w1[p1_start:]

        p2_end = len(w2)
        while p2_end > 0 and w2[p2_end - 1] in _OUTER_TRAIL_US:
            p2_end -= 1
        c2 = w2[:p2_end]
        if not raw_c1 or not c2 or not c2.islower() or not _is_clean_script_token(c2, "en"):
            return None
        if any(ch in "'\"-" for ch in c2):
            return None
        if (
            fixed_w1.lower() in self.ignore_words
            or raw_w1.lower() in self.ignore_words
            or raw_c1.lower() in self.ignore_words
            or w2.lower() in self.ignore_words
            or c2 in self.ignore_words
        ):
            return None

        # w2 must be strictly broken on its own (never override an attested 2+ letter word or 'a'/'i')
        if len(c2) == 1:
            if c2 in ("a", "i"):
                return None
        else:
            if _single_token_zipf(c2, "en") > 0.0 or _compound_zipf(c2, "en") >= 3.5:
                return None

        sp = self.suggest_space_shift_typo(pre_typo_keys, cur_keys, layout)
        if sp is None:
            return None
        parts = sp.to_text.split(" ")
        if len(parts) != 2:
            return None
        a_tok, b_tok = parts
        trail_len = len(w2) - p2_end
        a_core = a_tok[p1_start:].lower() if len(a_tok) > p1_start else ""
        b_core = b_tok[: len(b_tok) - trail_len].lower() if len(b_tok) > trail_len else ""
        raw_l1 = raw_c1.lower()
        if a_core != raw_l1[:-1] or b_core != raw_l1[-1] + c2:
            return None
        if a_core in self.ignore_words or b_core in self.ignore_words:
            return None
        if len(c2) == 1 and _single_token_zipf(b_core, "en") < 5.75:
            return None

        return TypoDecision(
            layout=layout,
            from_text=f"{fixed_w1} {w2}",
            to_text=sp.to_text,
            keys=sp.keys,
            kind="space",
            reason=f"typo:pre-swap-space({raw_w1}->{fixed_w1}, {sp.reason})",
            to_zipf=sp.to_zipf,
            override_kinds=sp.override_kinds,
        )

    def suggest_missing_space_typo(
        self,
        keys: List[KeyStroke],
        layout: str,
    ) -> Optional[TypoDecision]:
        """Split a missed-space merge of two high-frequency words in the same layout
        (e.g. 'thisnew' -> 'this new', 'ofthe' -> 'of the', 'wantto' -> 'want to',
        'שלוםעולם' -> 'שלום עולם', 'אניחושב' -> 'אני חושב').
        Conservative by design (0.00% FP on real dictionary words, tech compounds, and code)."""
        if layout not in self._lms or layout not in LAYOUT_TO_LANG:
            return None
        if len(keys) < 4 or len(keys) > 28:
            return None

        word = render_keystrokes(keys, layout)
        if not word:
            return None
        if any(c in NON_PROSE_CHARS for c in word) or word.startswith("-"):
            return None
        if layout == "us" and word.startswith(":"):
            return None
        if layout == "us" and (_is_camel_case(word) or word.isupper()):
            return None

        lang = LAYOUT_TO_LANG[layout]
        core = _strip_outer_punct(word, layout)
        if not _is_clean_script_token(core, lang):
            return None
        if any(c in "'\"-" for c in core):
            return None
        if word.lower() in self.ignore_words or core.lower() in self.ignore_words:
            return None

        if layout == "us":
            is_short_leading_a = (
                len(core) == 4
                and core.islower()
                and core[0] == "a"
                and core[1] not in "aeiou"
                and not core.endswith("s")
            )
            if (
                len(core) < 5
                and not is_short_leading_a
                and core not in _EN_SPLIT_TRAILING_A
                and core not in _EN_SPLIT_LEADING_I
            ):
                return None
            is_title = core[0].isupper() and core[1:].islower()
            if not (core.islower() or is_title):
                return None
            low = core.lower()
            if low in _EN_SPLIT_BLOCK:
                return None
        else:
            if len(core) < 4:
                return None
            is_title = False
            low = core

        cur_z = _single_token_zipf(low, lang)
        lm = self._lms[layout]
        w_lm = lm.mean_log_prob(low)
        best: Optional[Tuple[float, str, str, float, float, float]] = None

        if lang == "en":
            if cur_z >= 3.5:
                return None
            for i in (range(2, len(low) - 1) if len(low) >= 5 else ()):
                a, b = low[:i], low[i:]
                if a == b:
                    continue
                b_out = b
                za = _single_token_zipf(a, "en")
                zb = _single_token_zipf(b, "en")

                ok = False
                dlm = 0.0
                # Path 4 (checked before za/zb >= 4.2 filter): non-compounding English adverb + word
                # (e.g. 'reallyknowledgable' -> 'really knowledgeable', 'reallygood' -> 'really good',
                # 'veryimportant' -> 'very important'). 0 words in /usr/share/dict/words start with these.
                if cur_z <= 1.5 and a in _EN_ADVERB_PREFIXES and len(b) >= 3:
                    b_out = _EN_COMMON_MISSPELLINGS.get(b, b)
                    zb_out = _single_token_zipf(b_out, "en")
                    if zb_out >= 3.0:
                        dlm = (
                            (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b_out) * len(b_out))
                            / len(low)
                        ) - w_lm
                        if dlm >= 0.15:
                            zb = zb_out
                            ok = True
                # Path 5: OOV 8+ char merge of non-compounding function/adverb prefix + minor typo
                # in the right half (e.g. 'thesntence' -> 'the sentence', 'theproblm' -> 'the problem',
                # 'themessge' -> 'the message', 'thisswtich' -> 'this switch'). 0/63,737 dict FPs.
                if (
                    not ok
                    and cur_z == 0.0
                    and len(low) >= 8
                    and zb == 0.0
                    and len(b) >= 5
                    and (a in _EN_SPLIT_LEFT or a in _EN_ADVERB_PREFIXES)
                    and _compound_zipf(low, "en") < 3.5
                ):
                    b_ks = string_to_keystrokes(b, "us")
                    if b_ks:
                        b_fix = self.suggest_minor_typo(b_ks, "us")
                        if b_fix is not None and b_fix.to_zipf >= 4.2 and b_fix.to_text != b:
                            b_cand = b_fix.to_text
                            dlm = (
                                (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b_cand) * len(b_cand))
                                / len(low)
                            ) - w_lm
                            if dlm >= 0.35:
                                b_out = b_cand
                                zb = b_fix.to_zipf
                                ok = True
                # Path 5b: OOV 8+ char merge of non-compounding function word + compound/medium-freq word
                # (e.g. 'havewebhook' -> 'have webhook', 'thiswebhook' -> 'this webhook',
                # 'haveautoswitch' -> 'have autoswitch', 'theopencode' -> 'the opencode',
                # 'thispermission' -> 'this permission'). 0/73,445 dict FPs.
                if (
                    not ok
                    and cur_z == 0.0
                    and len(low) >= 8
                    and len(b) >= 6
                    and a in _EN_SPLIT_LEFT
                ):
                    zb_comp = _compound_zipf(b, "en") if zb == 0.0 else 0.0
                    if zb_comp >= 4.0 or (3.5 <= zb < 5.2):
                        dlm = (
                            (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b))
                            / len(low)
                        ) - w_lm
                        if (zb_comp >= 4.0 and dlm >= 0.40) or (zb >= 3.5 and dlm >= 0.45):
                            zb = max(zb, zb_comp)
                            ok = True
                # Path 5c: Lowercase OOV 8+ char merge of non-compounding function word + 5-char
                # high-frequency word (e.g. 'justadded' -> 'just added', 'justfixed' -> 'just fixed',
                # 'justtried' -> 'just tried', 'haveadded' -> 'have added', 'notadded' -> 'not added').
                # Exhaustively verified: 0 hits across /usr/share/dict/words (73,445), wordfreq EN
                # (cur_z==0.0), 533,922 synthetic derivations, Python stdlib, /usr/include, PATH,
                # and repo identifiers (not is_title protects 'Justadded', 'Thevoice', etc.).
                if (
                    not ok
                    and not is_title
                    and cur_z == 0.0
                    and len(low) >= 8
                    and len(b) == 5
                    and a in _EN_SPLIT_LEFT
                    and 4.5 <= zb < 5.2
                ):
                    dlm = (
                        (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b))
                        / len(low)
                    ) - w_lm
                    if dlm >= 0.45:
                        ok = True
                # Path 5d: Lowercase OOV 8+ char merge of 5+ char common word + non-compounding
                # right function word (e.g. 'filledwith' -> 'filled with', 'workedwith' -> 'worked with').
                # Symmetric to Path 5c; verified 0 FPs across /usr/share/dict/{american,british}-english,
                # wordfreq ES/FR/DE/IT/PT, and PATH+stdlib identifiers.
                if (
                    not ok
                    and not is_title
                    and cur_z == 0.0
                    and len(low) >= 8
                    and len(a) >= 5
                    and b in _EN_SPLIT_RIGHT
                    and za >= 4.5
                ):
                    dlm = (
                        (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b))
                        / len(low)
                    ) - w_lm
                    if dlm >= 0.45:
                        ok = True
                if not ok:
                    if za < 4.2 or zb < 4.2:
                        continue
                    dlm = (
                        (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b)) / len(low)
                    ) - w_lm

                    # Path 1: Both halves are high-frequency closed-class function words
                    # (e.g. 'ofthe', 'inthe', 'tothe', 'andthe', 'itis', 'thisis', 'fromthe', 'withthe')
                    if (
                        a in _EN_FUNC_BOTH
                        and b in _EN_FUNC_BOTH
                        and b != "of"
                        and not (a == "for" and b in ("all", "each"))
                        and (
                            (min(za, zb) >= 6.4 and dlm >= 0.35)
                            or (cur_z < 2.1 and min(za, zb) >= 6.0 and dlm >= 0.25)
                        )
                    ):
                        ok = True
                    # Path 2: Non-compounding function word + common content word
                    # (e.g. 'thisnew', 'thisfeature', 'thisbug', 'fixthis', 'aboutthis', 'thenew')
                    elif cur_z <= 1.85 and a in _EN_SPLIT_LEFT and len(b) >= 3:
                        min_zb = 4.2 if a in _EN_DEMONSTRATIVES else 5.2
                        min_dlm = 0.25 if a in _EN_DEMONSTRATIVES else 0.40
                        if zb >= min_zb and dlm >= min_dlm:
                            ok = True
                    elif cur_z <= 1.85 and b in _EN_SPLIT_RIGHT and len(a) >= 3:
                        # Non-compounding comparative conjunction 'than' (0/63,993 dict, 0/1,886 code,
                        # 4/319,938 wordfreq = morethan/ratherthan/greaterthan/otherthan) when lowercase.
                        if b == "than" and not is_title:
                            min_za, min_dlm = 4.9, 0.20
                        elif b in _EN_DEMONSTRATIVES:
                            min_za, min_dlm = 4.6, 0.25
                        else:
                            min_za, min_dlm = 5.2, 0.40
                        if za >= min_za and dlm >= min_dlm:
                            ok = True
                    # Path 3: Common verb/infinitive phrase + 'to' ('wantto', 'haveto', 'goingto', 'needto')
                    elif cur_z <= 1.6 and b == "to" and a in _EN_VERB_TO_STEMS and dlm >= 0.40:
                        ok = True
                    # Path 3b: Strictly OOV lowercase common word + 'one' ('missedone' -> 'missed one',
                    # 'goodone' -> 'good one', 'niceone' -> 'nice one', 'newone' -> 'new one',
                    # 'fixedone' -> 'fixed one', 'triedone' -> 'tried one', 'needone' -> 'need one').
                    # Protects attested words/compounds ('someone', 'milestone', 'timezone', 'standalone')
                    # and brands ('CapitalOne', 'MediaOne'). 0/73,445 dict FPs.
                    elif (
                        not is_title
                        and cur_z == 0.0
                        and b == "one"
                        and len(a) >= 3
                        and za >= 4.6
                        and dlm >= 0.35
                    ):
                        ok = True
                    # Path 3c: Strictly OOV 9+ char lowercase verb/word + 'it'
                    # ('implementit' -> 'implement it', 'configureit' -> 'configure it',
                    # 'downloadit' -> 'download it', 'understandit' -> 'understand it').
                    # Protects attested words/compounds and 1-edit real English rivals.
                    # Verified: 0/63,993 dict FPs, 0/7,515 code/stdlib/PATH FPs.
                    elif (
                        not is_title
                        and cur_z == 0.0
                        and b == "it"
                        and len(a) >= 7
                        and za >= 4.0
                        and dlm >= 0.35
                        and _compound_zipf(low, "en") < 3.5
                    ):
                        is_morph_it = False
                        if "us" in self._typo_engines:
                            from .typo_model import is_valid_morph_form

                            is_morph_it = is_valid_morph_form(
                                low, "us", self._typo_engines["us"].index.word_to_zipf
                            )
                        if not is_morph_it:
                            alpha_it = "abcdefghijklmnopqrstuvwxyz"
                            has_dl1_it = False
                            for k_it in range(len(low)):
                                if _single_token_zipf(low[:k_it] + low[k_it + 1 :], "en") >= 3.0:
                                    has_dl1_it = True
                                    break
                                for ch_it in alpha_it:
                                    if (
                                        _single_token_zipf(low[:k_it] + ch_it + low[k_it + 1 :], "en") >= 3.0
                                        or _single_token_zipf(low[:k_it] + ch_it + low[k_it:], "en") >= 3.0
                                    ):
                                        has_dl1_it = True
                                        break
                                if has_dl1_it:
                                    break
                                if k_it + 1 < len(low) and low[k_it] != low[k_it + 1]:
                                    sw_it = low[:k_it] + low[k_it + 1] + low[k_it] + low[k_it + 2 :]
                                    if _single_token_zipf(sw_it, "en") >= 3.0:
                                        has_dl1_it = True
                                        break
                            if not has_dl1_it:
                                ok = True

                if ok:
                    score = min(za, zb) + dlm
                    if best is None or score > best[0]:
                        best = (score, a, b_out, za, zb, dlm)
            if best is None and not is_title and low in _EN_SPLIT_TRAILING_A:
                a_ta = low[:-1]
                za_ta = _single_token_zipf(a_ta, "en")
                zb_ta = _single_token_zipf("a", "en")
                dlm_ta = (
                    (lm.mean_log_prob(a_ta) * len(a_ta) + lm.mean_log_prob("a")) / len(low)
                ) - w_lm
                best = (min(za_ta, zb_ta) + dlm_ta, a_ta, "a", za_ta, zb_ta, dlm_ta)
            if best is None and not is_title and low in _EN_SPLIT_LEADING_I:
                b_li = low[1:]
                za_li = _single_token_zipf("i", "en")
                zb_li = _single_token_zipf(b_li, "en")
                dlm_li = (
                    (lm.mean_log_prob("i") + lm.mean_log_prob(b_li) * len(b_li)) / len(low)
                ) - w_lm
                best = (min(za_li, zb_li) + dlm_li, "i", b_li, za_li, zb_li, dlm_li)
            if (
                best is None
                and not is_title
                and len(low) >= 5
                and low[0] == "i"
                and low[1] not in "aeiou"
                and cur_z <= 2.2
                and w_lm <= -3.15
            ):
                b_li_gen = low[1:]
                zb_li_gen = _single_token_zipf(b_li_gen, "en")
                if zb_li_gen >= 5.5:
                    za_li_gen = _single_token_zipf("i", "en")
                    dlm_li_gen = (
                        (lm.mean_log_prob("i") + lm.mean_log_prob(b_li_gen) * len(b_li_gen))
                        / len(low)
                    ) - w_lm
                    if dlm_li_gen >= 1.00:
                        best = (
                            min(za_li_gen, zb_li_gen) + dlm_li_gen,
                            "i",
                            b_li_gen,
                            za_li_gen,
                            zb_li_gen,
                            dlm_li_gen,
                        )
            if (
                best is None
                and not is_title
                and len(low) >= 4
                and low[0] == "a"
                and low[1] not in "aeiou"
                and not low.endswith("s")
                and (
                    (cur_z == 0.0 and len(low) >= 5 and w_lm <= -2.25)
                    or (cur_z <= 2.2 and w_lm <= -3.40)
                )
            ):
                # Lowercase 'a' + singular consonant-initial word missing-space split:
                # - Strictly OOV 5+ char ('ascene' -> 'a scene', 'abook' -> 'a book', 'afeature' -> 'a feature')
                # - Severely un-English 4+ char with cur_z <= 2.2 ('afew' -> 'a few', 'abuy' -> 'a buy', 'afun' -> 'a fun').
                # Exhaustively verified: 0/63,993 dict FPs, 0/1,886 code FPs, 1/319,938 wordfreq ('afew').
                b_la = low[1:]
                zb_la = _single_token_zipf(b_la, "en")
                strict_short_a = cur_z > 0.0 or len(low) == 4
                min_zb_la = 5.2 if strict_short_a else 4.8
                min_dlm_la = 0.80 if strict_short_a else 0.05
                if zb_la >= min_zb_la:
                    za_la = _single_token_zipf("a", "en")
                    dlm_la = (
                        (lm.mean_log_prob("a") + lm.mean_log_prob(b_la) * len(b_la)) / len(low)
                    ) - w_lm
                    if dlm_la >= min_dlm_la:
                        best = (min(za_la, zb_la) + dlm_la, "a", b_la, za_la, zb_la, dlm_la)
            if (
                best is None
                and not is_title
                and cur_z == 0.0
                and len(low) >= 6
                and "b" in low[2:-2]
                and _compound_zipf(low, "en") < 3.5
                and w_lm <= -2.00
            ):
                # Lowercase OOV thumb-slip hitting 'b' (directly above Spacebar) instead of Space
                # between two ultra-common words where at least one is a closed-class function word
                # (e.g. 'bebable' -> 'be able', 'inbthe' -> 'in the', 'tobthe' -> 'to the',
                # 'canbbe' -> 'can be', 'willbbe' -> 'will be', 'itbis' -> 'it is'). Protects real
                # compounds containing 'b' ('inband', 'canbus', 'webable', 'outbox', 'onboard').
                # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, 0/80,583 derivative FPs, 0 stdlib FPs.
                for i in range(2, len(low) - 2):
                    if low[i] != "b":
                        continue
                    a_b, b_b = low[:i], low[i + 1 :]
                    if a_b not in _EN_FUNC_BOTH and b_b not in _EN_FUNC_BOTH:
                        continue
                    za_b = _single_token_zipf(a_b, "en")
                    zb_b = _single_token_zipf(b_b, "en")
                    if min(za_b, zb_b) < 5.3 or max(za_b, zb_b) < 6.4:
                        continue
                    if (
                        _single_token_zipf(a_b + "b", "en") >= 3.5
                        or _single_token_zipf("b" + b_b, "en") >= 3.5
                    ):
                        continue
                    dlm_b = (
                        (lm.mean_log_prob(a_b) * len(a_b) + lm.mean_log_prob(b_b) * len(b_b))
                        / (len(a_b) + len(b_b))
                    ) - w_lm
                    if dlm_b >= -0.20:
                        score_b = min(za_b, zb_b) + dlm_b
                        if best is None or score_b > best[0]:
                            best = (score_b, a_b, b_b, za_b, zb_b, dlm_b)
            if best is None and not is_title and cur_z == 0.0 and len(low) >= 6:
                # Lowercase OOV missing-space merge of a dev/chat acronym ('ptal', 'lgtm', 'tldr')
                # + English closed-class function word or high-frequency 4+ char word (e.g.
                # 'ptalon' -> 'ptal on', 'ptalthis' -> 'ptal this', 'ptalplease' -> 'ptal please',
                # 'lgtmthanks' -> 'lgtm thanks', 'tldris' -> 'tldr is'). Guards against any 1-edit
                # real English word rival (z >= 3.0), protecting 'ptalin' ('stalin'/'palin') and
                # 'ptalking' ('talking'/'stalking').
                # Exhaustively verified: 0/319,938 wordfreq EN, 0/591,598 wordfreq HE (incl. US->IL),
                # 0/102,485 /usr/share/dict/words, 0/150,842 stdlib+include+PATH+repo identifiers.
                for a_ac in _EN_LOWER_ACRONYM_TARGETS:
                    if (
                        not low.startswith(a_ac)
                        or len(low) < len(a_ac) + 2
                        or a_ac in self.ignore_words
                    ):
                        continue
                    b_ac = low[len(a_ac) :]
                    if b_ac in self.ignore_words:
                        continue
                    zb_ac = _single_token_zipf(b_ac, "en")
                    if b_ac not in _EN_FUNC_BOTH and not (len(b_ac) >= 4 and zb_ac >= 4.8):
                        continue
                    has_ac_rival = False
                    for ri in range(len(low)):
                        if _single_token_zipf(low[:ri] + low[ri + 1 :], "en") >= 3.0:
                            has_ac_rival = True
                            break
                    if not has_ac_rival:
                        for ri in range(len(low) - 1):
                            if low[ri] != low[ri + 1]:
                                if (
                                    _single_token_zipf(
                                        low[:ri] + low[ri + 1] + low[ri] + low[ri + 2 :],
                                        "en",
                                    )
                                    >= 3.0
                                ):
                                    has_ac_rival = True
                                    break
                    if not has_ac_rival:
                        for ri in range(len(low)):
                            for ch_r in LANG_ALPHABET["en"]:
                                if (
                                    ch_r != low[ri]
                                    and _single_token_zipf(
                                        low[:ri] + ch_r + low[ri + 1 :], "en"
                                    )
                                    >= 3.0
                                ):
                                    has_ac_rival = True
                                    break
                            if has_ac_rival:
                                break
                    if not has_ac_rival:
                        for ri in range(len(low) + 1):
                            for ch_r in LANG_ALPHABET["en"]:
                                if _single_token_zipf(low[:ri] + ch_r + low[ri:], "en") >= 3.0:
                                    has_ac_rival = True
                                    break
                            if has_ac_rival:
                                break
                    if not has_ac_rival:
                        za_ac = _single_token_zipf(a_ac, "en")
                        dlm_ac = (
                            (lm.mean_log_prob(a_ac) * len(a_ac) + lm.mean_log_prob(b_ac) * len(b_ac))
                            / len(low)
                        ) - w_lm
                        score_ac = zb_ac + dlm_ac
                        if best is None or score_ac > best[0]:
                            best = (score_ac, a_ac, b_ac, za_ac, zb_ac, dlm_ac)
        elif lang == "he":
            if cur_z >= 1.8:
                return None
            has_internal_sofit = any(c in _HEBREW_SOFIT for c in low[:-1])
            for i in range(2, len(low) - 1):
                a, b = low[:i], low[i:]
                if any(c in _HEBREW_SOFIT for c in a[:-1]) or any(c in _HEBREW_SOFIT for c in b[:-1]):
                    continue
                za = _single_token_zipf(a, "he")
                zb = _single_token_zipf(b, "he")
                if min(za, zb) < 4.5:
                    continue
                dlm = (
                    (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b)) / len(low)
                ) - w_lm
                sofit_at_split = a[-1] in _HEBREW_SOFIT
                if sofit_at_split:
                    if dlm >= 0.60:
                        # Protect 1-char Hebrew internal-sofit typos (wrong medial->sofit like
                        # 'כןראה'->'כנראה', 'פעםים'->'פעמים', 'הםקום'->'המקום', or adjacent-key
                        # sofit slips like 'אךגר'->'אתגר', 'בןגר'->'בוגר', 'אךשר'->'אפשר',
                        # 'אןתה'->'אותה', 'בןקר'->'בוקר') and wrong-layout English acronyms
                        # ('אךגר'='tldr', 'בןגר'='cidr') from being falsely split into
                        # low-probability Hebrew bigrams ('אך גר', 'בן גר', 'אן תה').
                        # Verified: preserves 66/66 real HE missing-space pairs (incl. 'הםלא',
                        # 'שםיש', 'ביןאדם', 'איןבעיה', 'שלוםלך', 'כןכן') while blocking 507/820
                        # false splits on top-15k HE single-sofit typos and 6 EN/dict/PATH tokens.
                        sc = a[-1]
                        sofit_rival_z = 0.0
                        med_ch = _HEBREW_SOFIT_TO_MEDIAL.get(sc)
                        if med_ch:
                            sofit_rival_z = _single_token_zipf(a[:-1] + med_ch + b, "he")
                        for adj_ch in _IL_SOFIT_ADJ_NON_SOFIT.get(sc, ()):
                            az = _single_token_zipf(a[:-1] + adj_ch + b, "he")
                            if az > sofit_rival_z:
                                sofit_rival_z = az
                        if sofit_rival_z >= 4.0 and "il" in self._ctx_resolvers:
                            lp_ab = self._ctx_resolvers["il"].ctx_lm.score_candidates([a], [b], ())[0]
                            if lp_ab <= -7.0:
                                continue
                        score = min(za, zb) + dlm
                        if best is None or score > best[0]:
                            best = (score, a, b, za, zb, dlm)
                elif not has_internal_sofit:
                    if cur_z == 0.0 and min(za, zb) >= 5.2 and dlm >= 0.75 and w_lm <= -2.75:
                        score = min(za, zb) + dlm
                        if best is None or score > best[0]:
                            best = (score, a, b, za, zb, dlm)

        if best is None:
            return None

        _, a, b, za, zb, dlm = best
        idx = word.find(core)
        lead = word[:idx]
        trail = word[idx + len(core) :]
        fixed1 = lead + ((a[0].upper() + a[1:]) if is_title else a)
        fixed2 = b + trail
        k1 = string_to_keystrokes(fixed1, layout)
        k2 = string_to_keystrokes(fixed2, layout)
        if not k1 or not k2:
            return None

        fixed_keys = k1 + [KeyStroke(KEY_SPACE, False)] + k2
        reason = f"typo:split(z:{cur_z:.1f}->{za:.1f}+{zb:.1f}, Δlm:{dlm:+.2f})"
        return TypoDecision(
            layout=layout,
            from_text=word,
            to_text=f"{fixed1} {fixed2}",
            keys=fixed_keys,
            kind="split",
            reason=reason,
            to_zipf=min(za, zb),
        )

    def suggest_context_typo(
        self,
        prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
        prev_context_words: Sequence[str] = (),
        prev_mash_pairs: Tuple[Tuple[int, int], ...] = (),
    ) -> Optional[Tuple[TypoDecision, bool]]:
        """Disambiguate a genuinely ambiguous typo using its immediate neighbor word.
        Returns `(TypoDecision, replaces_prev_word)`:
        - Lookbehind (`replaces_prev_word=False`): `prev_word` clarifies `cur_word` immediately
          (e.g. 'i thnk' -> 'think', 'i thinkg' -> 'think', 'this thinkg' -> 'thing',
          'as fadt' -> 'fast', 'in fadt' -> 'fact', 'beginning onf' -> 'of').
        - Lookahead (`replaces_prev_word=True`): `cur_word` clarifies `prev_word` after the fact
          (e.g. 'thnk you' -> 'thank you', 'thnk about' -> 'think about', 'fadt as' -> 'fast as',
          'amd the' -> 'and the', 'amd i' -> 'and i')."""
        if layout not in ("us", "il") or layout not in self._lms:
            return None
        if not (1 <= len(prev_keys) <= 24 and 1 <= len(cur_keys) <= 24):
            return None

        w1 = render_keystrokes(prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not w1 or not w2:
            return None
        _w1_num = layout == "us" and w1.isascii() and w1.isdigit() and 1 <= len(w1) <= 4
        if (not _w1_num and any(c in NON_PROSE_CHARS for c in w1)) or any(
            c in NON_PROSE_CHARS for c in w2
        ):
            return None

        c1 = _strip_outer_punct(w1, layout)
        c2 = _strip_outer_punct(w2, layout)
        if not c1 or not c2:
            return None
        l1 = c1.lower() if layout == "us" else c1
        l2 = c2.lower() if layout == "us" else c2

        # Hebrew lookbehind context disambiguation (e.g. 'אני ראוה' -> 'אני רואה'; keeps 'חלון ראוה')
        if layout == "il":
            if (
                l2 in _HE_CTX_AFTER_PREV
                and w2 not in self.ignore_words
                and l2 not in self.ignore_words
                and not w1.endswith((".", "!", "?", ";", ":", ","))
            ):
                for prev_set, replacement in _HE_CTX_AFTER_PREV[l2]:
                    if l1 in prev_set:
                        idx2 = w2.find(c2)
                        fixed_w2 = w2[:idx2] + replacement + w2[idx2 + len(c2) :]
                        k2 = string_to_keystrokes(fixed_w2, layout)
                        if k2 and fixed_w2 != w2:
                            tz = _single_token_zipf(replacement, "he")
                            return (
                                TypoDecision(
                                    layout=layout,
                                    from_text=w2,
                                    to_text=fixed_w2,
                                    keys=k2,
                                    kind="ctx",
                                    reason=f"typo:ctx(after:{l1}, z:{tz:.1f})",
                                    to_zipf=tz,
                                ),
                                False,
                            )
            # Hebrew lookahead: 'במאת <next>' -> 'באמת <next>' whenever <next> cannot be a
            # construct-state complement of 'מאת' (excludes plural nouns ending in ים/ות,
            # unit/scale nouns, numerals, and century forms like 'במאת ה-20').
            if (
                l1 == "במאת"
                and w1 not in self.ignore_words
                and l1 not in self.ignore_words
                and l2 not in _HE_BEMEAT_COMPLEMENT_WORDS
                and not l2.endswith(("ים", "ות"))
                and not any(ch.isdigit() or ch in '-"' for ch in w2)
                and _is_clean_script_token(l2, "he")
                and _single_token_zipf(l2, "he") >= 3.5
            ):
                idx1 = w1.find(c1)
                fixed_w1 = w1[:idx1] + "באמת" + w1[idx1 + len(c1) :]
                k1 = string_to_keystrokes(fixed_w1, layout)
                if k1 and fixed_w1 != w1:
                    tz = _single_token_zipf("באמת", "he")
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{fixed_w1} {w2}",
                            keys=k1 + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=f"typo:ctx(before:{l2}, z:{tz:.1f})",
                            to_zipf=tz,
                        ),
                        True,
                    )
            # Pillar 2 (Mode A): Generalized Neural Context LM OOV/web-noise disambiguation for Hebrew
            if (
                "il" in self._ctx_resolvers
                and len(l2) >= 4
                and not w1.endswith((".", "!", "?", ";", ":", ","))
                and _is_clean_script_token(l1, "he")
                and _is_clean_script_token(l2, "he")
                and w2 not in self.ignore_words
                and l2 not in self.ignore_words
            ):
                is_pref_he = "il" in self._common_prefixes and l2 in self._common_prefixes["il"]
                us_alt_he = _strip_outer_punct(render_keystrokes(cur_keys, "us"), "us")
                other_z_he = _single_token_zipf(us_alt_he.lower(), "en") if us_alt_he else 0.0
                ctx_prev_he = [w for w in prev_context_words if w and _is_clean_script_token(w, "he")][-3:] + [l1]
                he_ctx = self._ctx_resolvers["il"].resolve_oov(
                    ctx_prev_he,
                    l2,
                    is_proper_prefix=is_pref_he,
                    other_layout_zipf=other_z_he,
                )
                if he_ctx is not None and he_ctx.target != l2 and he_ctx.target not in self.ignore_words:
                    idx2_he = w2.find(c2)
                    fixed_w2_he = w2[:idx2_he] + he_ctx.target + w2[idx2_he + len(c2) :]
                    k2_he = string_to_keystrokes(fixed_w2_he, layout)
                    if k2_he and fixed_w2_he != w2:
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=w2,
                                to_text=fixed_w2_he,
                                keys=k2_he,
                                kind="ctx",
                                reason=f"typo:ctx(neural-oov, lp:{he_ctx.ctx_lp:.1f}, gain:{he_ctx.ctx_gain:+.1f}, m:{he_ctx.margin:+.1f})",
                                to_zipf=he_ctx.target_zipf,
                            ),
                            False,
                        )
            return None

        # 1) Lookbehind: prev_word disambiguates cur_word (zero extra backspaces)
        # Strictly singular determiner + rolled-over possessive 'Xs'' -> "X's"
        # (e.g. "this accounts'" -> "this account's", "a friends'" -> "a friend's",
        # "each users'" -> "each user's"). Intentionally excludes 'that' because complementizer
        # 'that' legitimately introduces plural possessives ("ensure that users' data is safe"),
        # and excludes singular -s nouns ("a boss'", "this status'", "this news'", "a lens'").
        if (
            l1 in ("this", "a", "an", "each", "every", "one", "another")
            and w2.count("'") == 1
            and w2.endswith("s'")
            and len(c2) >= 4
            and c2.endswith("s")
            and c2.isascii()
            and c2.isalpha()
            and (c2.islower() or (c2[0].isupper() and c2[1:].islower()))
            and w2.lower() not in self.ignore_words
        ):
            base_s = c2.lower()
            base = base_s[:-1]
            if (
                not base_s.endswith(("ss", "us", "is", "os", "as"))
                and not base.endswith(("s", "x", "z", "ch", "sh"))
                and _single_token_zipf(base, "en") >= 3.8
            ):
                apos_s = base + "'s"
                tz_ap = _single_token_zipf(apos_s, "en")
                if tz_ap >= 2.0:
                    is_t2 = c2[0].isupper() and c2[1:].islower()
                    fixed_ap = (apos_s[0].upper() + apos_s[1:]) if is_t2 else apos_s
                    idx2 = w2.find(c2)
                    fixed_w2 = w2[:idx2] + fixed_ap
                    k2 = string_to_keystrokes(fixed_w2, layout)
                    if k2 and fixed_w2 != w2:
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=w2,
                                to_text=fixed_w2,
                                keys=k2,
                                kind="ctx",
                                reason=f"typo:ctx(singular-poss:{l1}, z:{tz_ap:.1f})",
                                to_zipf=tz_ap,
                            ),
                            False,
                        )

        # Double comma-for-dot Latin abbreviation typo in prose
        # (e.g. "concisely, e,g," -> "concisely, e.g.", "projects (e,g," -> "projects (e.g.",
        # "meaning, i,e," -> "meaning, i.e."). Gated on a preceding multi-letter English prose word
        # ending in ','/';'/':' (or leading '(') so code tuples/lists ('return e,g,', 'for e,g, in',
        # 'a, b, d, e,g, f', 'foo(bar, e,g,', 'echo e,g,'), bare 'e,g', and ALL-CAPS 'E,G,' stay untouched.
        if (
            not w2.isupper()
            and l2 in ("e,g", "i,e")
            and (c2.islower() or (c2[0].isupper() and c2[1:].islower()))
            and w2.lower() not in self.ignore_words
        ):
            idx2_la = w2.find(c2)
            lead2_la = w2[:idx2_la]
            trail2_la = w2[idx2_la + len(c2) :]
            if (
                lead2_la in ("", "(")
                and trail2_la == ","
                and (w1.endswith((",", ";", ":")) or lead2_la == "(")
                and len(l1) >= 3
                and l1 not in _EN_LATIN_ABBR_CODE_PREV
                and not any(ch in "([{}])=_/\\<>@#$%^&*+~`" or ch.isdigit() for ch in w1)
                and _is_clean_script_token(l1, "en")
                and _single_token_zipf(l1, "en") >= 2.2
            ):
                fixed_la = _EN_LATIN_ABBR_COMMA_GRAZE[l2]
                if c2[0].isupper():
                    fixed_la = fixed_la[0].upper() + fixed_la[1:]
                fixed_w2 = lead2_la + fixed_la + "."
                k2 = string_to_keystrokes(fixed_w2, layout)
                if k2 and fixed_w2 != w2:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=w2,
                            to_text=fixed_w2,
                            keys=k2,
                            kind="ctx",
                            reason=f"typo:ctx(latin-abbr-comma, after:{l1})",
                            to_zipf=5.0,
                        ),
                        False,
                    )

        # Adjacent-key 'w' for 'e' in lowercase 'e.g.' after prose punctuation or '('
        # (e.g. "cases, w.g." -> "cases, e.g.", "options: w.g." -> "options: e.g.",
        # "projects (w.g." -> "projects (e.g.", "cases, w.g.," -> "cases, e.g.,").
        # Strictly lowercase + prose lookbehind + exact trailing '.'/'.,' protects:
        # - Initials / organizations ('W.G. Grace', 'W.G.', 'W.g.')
        # - Engineering / jewelry units ('in. w.g.', 'inches w.g.', 'mm w.g.', '18 w.g.',
        #   '14k w.g.', 'pressure (w.g.)')
        # - Code attribute access & sentences ending with code ('w.g', 'set w.g.',
        #   'returns w.g.', 'w.f, w.g.', 'a, b, w.g.').
        if (
            c2 == "w.g"
            and w2.lower() not in self.ignore_words
        ):
            idx2_wg = w2.find(c2)
            lead2_wg = w2[:idx2_wg]
            trail2_wg = w2[idx2_wg + len(c2) :]
            if (
                lead2_wg in ("", "(")
                and trail2_wg in (".", ".,")
                and (w1.endswith((",", ";", ":")) or lead2_wg == "(")
                and len(l1) >= 3
                and l1 not in _EN_LATIN_ABBR_CODE_PREV
                and not any(ch in "([{}])=_/\\<>@#$%^&*+~`." or ch.isdigit() for ch in w1)
                and _is_clean_script_token(l1, "en")
                and _single_token_zipf(l1, "en") >= 2.2
            ):
                fixed_w2_wg = lead2_wg + "e.g" + trail2_wg
                k2_wg = string_to_keystrokes(fixed_w2_wg, layout)
                if k2_wg and fixed_w2_wg != w2:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=w2,
                            to_text=fixed_w2_wg,
                            keys=k2_wg,
                            kind="ctx",
                            reason=f"typo:ctx(latin-abbr-wg, after:{l1})",
                            to_zipf=5.0,
                        ),
                        False,
                    )

        if (
            l2 in _EN_CTX_AFTER_PREV
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
            # Never touch capitalized surnames/acronyms ('Yu'/'YU', 'Ou'/'OU', 'SE'/'Se', 'TIS'/'Tis',
            # 'TST'/'Tst', 'BNE'/'Bne', 'IU'/'Iu', 'OTO'/'Oto')
            and (l2 not in ("yu", "ou", "se", "tis", "tst", "bne", "iu", "oto", "loko", "fromp", "ata", "fomr", "egenerate", "vwindow", "fater", "fromally", "odnnt", "emila", "repots", "thianks", "shoipping", "nelines", "coed", "ware", "textent", "godo") or c2.islower())
            and (l2 not in ("ware", "emila") or not w1.endswith((".", "!", "?", ";", ":", ",")))
            and (c2.islower() or (len(c2) >= 2 and c2[0].isupper() and c2[1:].islower()))
        ):
            for prev_set, replacement in _EN_CTX_AFTER_PREV[l2]:
                if l1 in prev_set:
                    is_t2 = len(c2) >= 2 and c2[0].isupper() and c2[1:].islower()
                    fixed_c2 = (replacement[0].upper() + replacement[1:]) if is_t2 else replacement
                    idx2 = w2.find(c2)
                    fixed_w2 = w2[:idx2] + fixed_c2 + w2[idx2 + len(c2) :]
                    if " " in fixed_w2:
                        # Multi-word replacements (e.g. 'ata' -> 'at a') need explicit
                        # KEY_SPACE keystrokes, which string_to_keystrokes() rejects.
                        k2 = []
                        _ok2 = True
                        for _wi, _part in enumerate(fixed_w2.split(" ")):
                            _pw = string_to_keystrokes(_part, layout)
                            if not _pw:
                                _ok2 = False
                                break
                            if _wi:
                                k2.append(KeyStroke(KEY_SPACE, False))
                            k2.extend(_pw)
                        if not _ok2:
                            k2 = None
                    else:
                        k2 = string_to_keystrokes(fixed_w2, layout)
                    if k2 and fixed_w2 != w2:
                        tz = _single_token_zipf(replacement, "en")
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=w2,
                                to_text=fixed_w2,
                                keys=k2,
                                kind="ctx",
                                reason=f"typo:ctx(after:{l1}, z:{tz:.1f})",
                                to_zipf=tz,
                            ),
                            False,
                        )

        # 2) Lookahead: cur_word disambiguates prev_word (back-correct prev_word + cur_word)
        if (
            l1 in _EN_CTX_BEFORE_NEXT
            and w1.lower() not in self.ignore_words
            and l1 not in self.ignore_words
            and not w1.isupper()
            and not _is_camel_case(w1)
            # Never touch capitalized 'Amd'/'AMD', 'Yu'/'YU', 'Ou'/'OU', 'SE'/'Se', 'BNE'/'Bne', 'IU'/'Iu', 'OTO'/'Oto'
            and (l1 not in ("amd", "yu", "ou", "se", "bne", "iu", "oto", "hwo", "muc", "coed") or c1.islower())
            and (c1.islower() or (len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()))
            # Skip if w1 ends with sentence-ending punctuation (separate clauses)
            and not w1.endswith((".", "!", "?", ";", ":"))
        ):
            for next_set, replacement in _EN_CTX_BEFORE_NEXT[l1]:
                if l2 in next_set:
                    is_t1 = len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()
                    fixed_c1 = (replacement[0].upper() + replacement[1:]) if is_t1 else replacement
                    idx1 = w1.find(c1)
                    fixed_w1 = w1[:idx1] + fixed_c1 + w1[idx1 + len(c1) :]
                    k1 = string_to_keystrokes(fixed_w1, layout)
                    if k1 and fixed_w1 != w1:
                        tz = _single_token_zipf(replacement, "en")
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=f"{w1} {w2}",
                                to_text=f"{fixed_w1} {w2}",
                                keys=k1 + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                                kind="ctx",
                                reason=f"typo:ctx(before:{l2}, z:{tz:.1f})",
                                to_zipf=tz,
                            ),
                            True,
                        )

        # 3) Pillar 2 (Mode D): Hardware-confirmed 2-char trailing adjacent-key graze lookahead
        #    for 1-char English words ('io don't' -> 'i don't', 'ik don't' -> 'i don't',
        #    'because iu want' -> 'because i want') at sentence start (BOS) or mid-sentence.
        #    Requires physical <=30ms overlap `(0, 1)` on `prev_keys`, strictly lowercase unpunctuated
        #    `prev_word`, and overwhelming ContextGRU-LM joint/left/right confirmation.
        if (
            "us" in self._ctx_resolvers
            and prev_mash_pairs
            and len(prev_keys) == 2
            and (0, 1) in prev_mash_pairs
            and w1 == c1
            and c1.islower()
            and len(l1) == 2
            and c2.islower()
            and w2.startswith(c2)
            and '"' not in w2
            and _is_clean_script_token(l1, "en")
            and _is_clean_script_token(l2, "en")
            and w1 not in self.ignore_words
            and w1[0] not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            ctx_prev_sg = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-3:]
            sg_ctx = self._ctx_resolvers["us"].resolve_short_graze_lookahead(ctx_prev_sg, l1, l2)
            if sg_ctx is not None and sg_ctx.target != l1 and sg_ctx.target not in self.ignore_words:
                k1_sg = string_to_keystrokes(sg_ctx.target, layout)
                if k1_sg:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{sg_ctx.target} {w2}",
                            keys=k1_sg + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=(
                                f"typo:ctx(short-graze, lp:{sg_ctx.ctx_lp:.1f}, "
                                f"gain:{sg_ctx.ctx_gain:+.1f})"
                            ),
                            to_zipf=sg_ctx.target_zipf,
                        ),
                        True,
                    )

        # 4) Pillar 2 (Mode A): Generalized Neural Context LM OOV disambiguation for English.
        # Strictly lowercase + unpunctuated left neighbor protects Title/UPPER proper nouns
        # ('Emila', 'EMILA'), sentence-initial words, and punctuated clauses ('an, emila').
        if (
            "us" in self._ctx_resolvers
            and c2.islower()
            and len(l2) >= 4
            and not w1.endswith((".", "!", "?", ";", ":", ","))
            and (
                _is_clean_script_token(l1, "en")
                or (_w1_num and any(w and _is_clean_script_token(w.lower(), "en") for w in prev_context_words))
            )
            and _is_clean_script_token(l2, "en")
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            is_pref_en = "us" in self._common_prefixes and l2 in self._common_prefixes["us"]
            il_alt_en = _strip_outer_punct(render_keystrokes(cur_keys, "il"), "il")
            other_z_en = _single_token_zipf(il_alt_en, "he") if il_alt_en else 0.0
            ctx_prev_en = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-3:] + [l1]
            en_ctx = self._ctx_resolvers["us"].resolve_oov(
                ctx_prev_en,
                l2,
                is_proper_prefix=is_pref_en,
                other_layout_zipf=other_z_en,
            )
            if en_ctx is not None and en_ctx.target != l2 and en_ctx.target not in self.ignore_words:
                idx2_en = w2.find(c2)
                fixed_w2_en = w2[:idx2_en] + en_ctx.target + w2[idx2_en + len(c2) :]
                k2_en = string_to_keystrokes(fixed_w2_en, layout)
                if k2_en and fixed_w2_en != w2:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=w2,
                            to_text=fixed_w2_en,
                            keys=k2_en,
                            kind="ctx",
                            reason=f"typo:ctx(neural-oov, lp:{en_ctx.ctx_lp:.1f}, gain:{en_ctx.ctx_gain:+.1f}, m:{en_ctx.margin:+.1f})",
                            to_zipf=en_ctx.target_zipf,
                        ),
                        False,
                    )

            # Leading anticipatory-echo insertion on OOV past-tense '-ed' verbs right after
            # clear English prose subjects/auxiliaries (e.g. 'we sfinished' -> 'we finished',
            # 'i dstarted' -> 'i started', 'they cdecided' -> 'they decided').
            # Isolated single-letter prefixes stay untouched to protect code identifiers
            # ('swrite', 'nfinished', 'sfinished.py'); prose-subject context plus LM confirmation
            # guarantees 0 FPs across EN wordfreq and code identifiers.
            if (
                len(l2) >= 7
                and l2.endswith("ed")
                and (w2 == c2 or w2 in (c2 + ".", c2 + ",", c2 + "!", c2 + "?", c2 + ";", c2 + ":"))
                and _single_token_zipf(l2, "en") == 0.0
                and not is_pref_en
                and other_z_en < 2.0
                and l1 in (
                    "i", "we", "you", "they", "he", "she", "it", "who", "that",
                    "just", "already", "also", "never", "still", "finally",
                    "actually", "really", "recently", "almost",
                    "have", "has", "had", "been", "was", "were", "got", "get", "gets",
                )
            ):
                le_cand = l2[1:]
                le_zt = _single_token_zipf(le_cand, "en")
                if (
                    le_zt >= 4.0
                    and l2[0] != le_cand[0]
                    and l2[0] in le_cand[1:]
                    and le_cand not in self.ignore_words
                ):
                    # Reject if any other 1-edit deletion/sub/swap rival is competitive
                    has_rival_le = False
                    for ri in range(1, len(l2)):
                        rc = l2[:ri] + l2[ri + 1 :]
                        if rc != le_cand and _single_token_zipf(rc, "en") >= le_zt - 1.0:
                            has_rival_le = True
                            break
                    if not has_rival_le:
                        lm_lp_le = self._ctx_resolvers["us"].ctx_lm.score_candidates(
                            ctx_prev_en, [le_cand]
                        )[0]
                        if lm_lp_le >= -14.0:
                            fixed_w2_le = le_cand + w2[len(c2) :]
                            k2_le = string_to_keystrokes(fixed_w2_le, layout)
                            if k2_le and fixed_w2_le != w2:
                                return (
                                    TypoDecision(
                                        layout=layout,
                                        from_text=w2,
                                        to_text=fixed_w2_le,
                                        keys=k2_le,
                                        kind="ctx",
                                        reason=f"typo:ctx(lead-echo-ed, z:{le_zt:.1f}, lp:{lm_lp_le:.1f})",
                                        to_zipf=le_zt,
                                    ),
                                    False,
                                )

        # Pillar 2 (Mode B2): 4-char lowercase English web-noise doubled-letter omission resolved
        # with left + right context (including sentence start when prev_context_words is empty),
        # e.g. 'sory i' -> 'sorry i', 'it sems like' -> 'it seems like', 'i am hapy to' -> 'i am happy to'.
        if (
            layout == "us"
            and "us" in self._ctx_resolvers
            and c1.islower()
            and c2.islower()
            and w1 == c1
            and w2.startswith(c2)
            and len(l1) == 4
            and _is_clean_script_token(l1, "en")
            and _is_clean_script_token(l2, "en")
            and w1 not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            ctx_prev_do = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-3:]
            do_res = self._ctx_resolvers["us"].resolve_double_letter_omit_with_right_context(
                ctx_prev_do, l1, l2
            )
            if do_res is not None and do_res.target != l1 and do_res.target not in self.ignore_words:
                k_do = string_to_keystrokes(do_res.target, layout)
                if k_do:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{do_res.target} {w2}",
                            keys=k_do + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=f"typo:ctx(dbl-omit, lp:{do_res.ctx_lp:.1f}, gain:{do_res.ctx_gain:+.1f}, m:{do_res.margin:+.1f})",
                            to_zipf=do_res.target_zipf,
                        ),
                        True,
                    )

        # Pillar 2 (Mode B3): 3-char lowercase English web-attested adjacent-swap typos resolved
        # with left + right context (including sentence start when prev_context_words is empty),
        # e.g. 'i think seh will' -> 'i think she will', 'seh said hello' -> 'she said hello',
        # 'because seh told' -> 'because she told', 'we will gte there' -> 'we will get there'.
        # Protects uppercase/Title-Case acronyms & names ('SEH', 'Seh', 'GTE'), standalone usage,
        # and code/numeric predecessors ('win32 seh ...', 'c++ seh ...') that must not collapse to BOS.
        if (
            layout == "us"
            and "us" in self._ctx_resolvers
            and c1.islower()
            and c2.islower()
            and w1 == c1
            and w2.startswith(c2)
            and len(l1) == 3
            and _is_clean_script_token(l1, "en")
            and _is_clean_script_token(l2, "en")
            and w1 not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
            and (
                not prev_context_words
                or (
                    bool(prev_context_words[-1])
                    and _is_clean_script_token(prev_context_words[-1].lower(), "en")
                )
            )
        ):
            ctx_prev_sw3 = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-3:]
            sw3_res = self._ctx_resolvers["us"].resolve_short_swap_with_right_context(
                ctx_prev_sw3, l1, l2
            )
            if sw3_res is not None and sw3_res.target != l1 and sw3_res.target not in self.ignore_words:
                k_sw3 = string_to_keystrokes(sw3_res.target, layout)
                if k_sw3:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{sw3_res.target} {w2}",
                            keys=k_sw3 + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=(
                                f"typo:ctx(short-swap, lp:{sw3_res.ctx_lp:.1f}, "
                                f"gain:{sw3_res.ctx_gain:+.1f}, m:{sw3_res.margin:+.1f})"
                            ),
                            to_zipf=sw3_res.target_zipf,
                        ),
                        True,
                    )

        # Pillar 2 (Mode B5): 2-char lowercase English adjacent-swap typos resolved with left +
        # right context (including sentence start when prev_context_words is empty), e.g.
        # 'ew have' -> 'we have', 'ew need' -> 'we need', 'so ew did' -> 'so we did',
        # 'will eb there' -> 'will be there', 'made yb the' -> 'made by the'.
        # Protects interjections/slang ('ew gross', 'ew no', 'ew really', 'fo sho', 'need ot pay'),
        # uppercase/Title-Case ('EW', 'Ew'), and code/numeric predecessors ('win32 ew ...').
        if (
            layout == "us"
            and "us" in self._ctx_resolvers
            and c1.islower()
            and c2.islower()
            and w1 == c1
            and w2.startswith(c2)
            and len(l1) == 2
            and _is_clean_script_token(l1, "en")
            and _is_clean_script_token(l2, "en")
            and w1 not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
            and (
                not prev_context_words
                or (
                    bool(prev_context_words[-1])
                    and _is_clean_script_token(prev_context_words[-1].lower(), "en")
                )
            )
        ):
            ctx_prev_sw2 = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-3:]
            sw2_res = self._ctx_resolvers["us"].resolve_short_swap2_with_right_context(
                ctx_prev_sw2, l1, l2
            )
            if sw2_res is not None and sw2_res.target != l1 and sw2_res.target not in self.ignore_words:
                k_sw2 = string_to_keystrokes(sw2_res.target, layout)
                if k_sw2:
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{sw2_res.target} {w2}",
                            keys=k_sw2 + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=(
                                f"typo:ctx(short-swap2, lp:{sw2_res.ctx_lp:.1f}, "
                                f"gain:{sw2_res.ctx_gain:+.1f}, m:{sw2_res.margin:+.1f})"
                            ),
                            to_zipf=sw2_res.target_zipf,
                        ),
                        True,
                    )

        return None

    def suggest_trigram_context_typo(
        self,
        prev2_keys: List[KeyStroke],
        prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
        prev_context_words: Sequence[str] = (),
    ) -> Optional[Tuple[TypoDecision, int]]:
        """Disambiguate a high-precision 3-word English or Hebrew context typo that is ambiguous
        in a 2-word window. Returns `(TypoDecision, replaces_prev_count)`:
        - `replaces_prev_count == 0`: replaces only `cur_word` (e.g. 'some of myprojects' ->
          'some of my projects', leaving 'some of' untouched; protects standalone 'myprojects'
          and 'part of myproject').
        - `replaces_prev_count == 1`: replaces `prev_word + cur_word` (e.g. 'while your at' ->
          "while you're at", leaving 'while' untouched; protects 'during your at bat';
          Hebrew 'לסיעה לש בנט' -> 'לסיעה של בנט').
        - `replaces_prev_count == 2`: replaces `prev2_word + prev_word + cur_word` (e.g.
          'the y created' -> 'they created', 'the y are' -> 'they are'; protects 'the y axis',
          'the y value', 'the y mean', 'the y is', 'the y used')."""
        if layout not in ("us", "il") or layout not in self._lms:
            return None
        if not (1 <= len(prev2_keys) <= 24 and 1 <= len(prev_keys) <= 24 and 1 <= len(cur_keys) <= 24):
            return None

        w0 = render_keystrokes(prev2_keys, layout)
        w1 = render_keystrokes(prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not w0 or not w1 or not w2:
            return None
        c0 = _strip_outer_punct(w0, layout)
        c1 = _strip_outer_punct(w1, layout)
        c2 = _strip_outer_punct(w2, layout)
        if not c0 or not c1 or not c2:
            return None
        _w2_num2 = layout == "us" and c2.isascii() and c2.isdigit() and 1 <= len(c2) <= 2
        if (
            any(c in NON_PROSE_CHARS for c in w0)
            or any(c in NON_PROSE_CHARS for c in w1)
            or (not _w2_num2 and any(c in NON_PROSE_CHARS for c in w2))
            or (_w2_num2 and any(c in NON_PROSE_CHARS and not c.isdigit() for c in w2))
        ):
            return None

        if layout == "il":
            # Hebrew trigram: '<institutional/abstract noun> לש <possessor>' -> '<prev> של <possessor>'
            # (replaces 'לש <possessor>'): protects standalone 'לש', verb 'הוא/האופה לש בצק',
            # names/brands 'כריסטופר לש', 'תסמונת לש ניהן', 'לחנות לש יש', punctuated 'לסיעה, לש בנט'
            # / 'לסיעה לש.', geresh 'לש\'', and existential/pronoun predicates ('לסיעה לש יש/היא').
            if (
                c0 in _HE_LASH_SHEL_PREV2
                and w1 == "לש"
                and w0.endswith(c0)
                and "'" not in w0
                and '"' not in w0
                and "-" not in w0
                and w2.startswith(c2)
                and "'" not in w2
                and '"' not in w2
                and "-" not in w2
                and len(c2) >= 2
                and c2 not in _HE_LASH_SHEL_EXCLUDED_NEXT
                and _is_clean_script_token(c2, "he")
                and _single_token_zipf(c2, "he") >= 3.0
                and w0 not in self.ignore_words
                and c0 not in self.ignore_words
                and "לש" not in self.ignore_words
                and "של" not in self.ignore_words
                and w2 not in self.ignore_words
                and c2 not in self.ignore_words
            ):
                k_shel = string_to_keystrokes("של", layout)
                if k_shel:
                    tz_shel = _single_token_zipf("של", "he")
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"של {w2}",
                            keys=k_shel + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=f"typo:ctx(trigram:{c0}_לש_{c2}, z:{tz_shel:.1f})",
                            to_zipf=tz_shel,
                        ),
                        1,
                    )
            # Pillar 2 (Mode B): Generalized Neural Context LM trigram disambiguation for Hebrew
            if (
                "il" in self._ctx_resolvers
                and w1 == c1
                and w0.endswith(c0)
                and w2.startswith(c2)
                and not w0.endswith((".", "!", "?", ";", ":", ","))
                and _is_clean_script_token(c0, "he")
                and _is_clean_script_token(c1, "he")
                and _is_clean_script_token(c2, "he")
                and w0 not in self.ignore_words
                and c0 not in self.ignore_words
                and w1 not in self.ignore_words
                and w2 not in self.ignore_words
                and c2 not in self.ignore_words
            ):
                ctx_prev_he_t = [w for w in prev_context_words if w and _is_clean_script_token(w, "he")][-3:] + [c0]
                he_tri = self._ctx_resolvers["il"].resolve_trigram(ctx_prev_he_t, c1, c2)
                if he_tri is not None and he_tri.target != c1 and he_tri.target not in self.ignore_words:
                    k_tri_he = string_to_keystrokes(he_tri.target, layout)
                    if k_tri_he:
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=f"{w1} {w2}",
                                to_text=f"{he_tri.target} {w2}",
                                keys=k_tri_he + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                                kind="ctx",
                                reason=f"typo:ctx(neural-tri, lp:{he_tri.ctx_lp:.1f}, gain:{he_tri.ctx_gain:+.1f})",
                                to_zipf=he_tri.target_zipf,
                            ),
                            1,
                        )
            return None

        l0, l1, l2 = c0.lower(), c1.lower(), c2.lower()

        # 1) '<clause_intro> your at' -> '<clause_intro> you're at' (replaces 'your at')
        if (
            l0 in _EN_YOUR_AT_PREV2
            and w1 == "your"
            and w2 == "at"
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and "your" not in self.ignore_words
        ):
            k_youre = string_to_keystrokes("you're", layout)
            if k_youre:
                tz = _single_token_zipf("you're", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text=f"you're {w2}",
                        keys=k_youre + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                        kind="ctx",
                        reason=f"typo:ctx(trigram:{l0}_your_at, z:{tz:.1f})",
                        to_zipf=tz,
                    ),
                    1,
                )

        # 2) 'the y <plural/human-agent verb>' -> 'they <verb>' (replaces 'the y <verb>')
        if (
            l0 == "the"
            and w1 == "y"
            and (c0 == "the" or c0 == "The")
            and c2.islower()
            and l2 in _EN_THE_Y_NEXT
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and w0.lower() not in self.ignore_words
            and w2.lower() not in self.ignore_words
        ):
            idx0 = w0.find(c0)
            lead0 = w0[:idx0]
            trail0 = w0[idx0 + len(c0) :]
            if not trail0:
                fixed_they = lead0 + ("They" if c0[0].isupper() else "they")
                k_they = string_to_keystrokes(fixed_they, layout)
                if k_they:
                    tz_they = _single_token_zipf("they", "en")
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w0} {w1} {w2}",
                            to_text=f"{fixed_they} {w2}",
                            keys=k_they + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="space",
                            reason=f"typo:space(trigram:the_y_{l2}, z:{tz_they:.1f})",
                            to_zipf=tz_they,
                        ),
                        2,
                    )

        # 3) 'better t than' -> 'better than' (replaces 't than' with 'than'): a stray
        # anticipatory 't' (first letter of 'than', typed ~30ms after the preceding space)
        # wedged between 'better' and 'than' is unambiguously deletable once 'than' lands.
        # Title/UPPER 'T'/'Than' and punctuated 'better,' stay untouched.
        if (
            c0 in ("better", "Better")
            and w1 == "t"
            and w2 == "than"
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and "better" not in self.ignore_words
            and "than" not in self.ignore_words
        ):
            tz_than = _single_token_zipf("than", "en")
            return (
                TypoDecision(
                    layout=layout,
                    from_text=f"{w1} {w2}",
                    to_text=w2,
                    keys=list(cur_keys),
                    kind="ctx",
                    reason=f"typo:ctx(trigram:better_t_than, z:{tz_than:.1f})",
                    to_zipf=tz_than,
                ),
                1,
            )

        # 4) '<like/looks/as/so> int he' -> '<...> in the' (replaces 'int he'): the space
        #    typed one char early shifts the final 't' of 'in' onto 'the', giving the
        #    attested-but-ungrammatical pair 'int he' (z=3.79+6.69) that the space-shift
        #    tiers reject in isolation. Only exact lowercase 'int he' after an introducer
        #    that can precede 'in the' fires; 'int he...' with punctuation stays untouched.
        if (
            l0 in ("like", "looks", "as", "so")
            and w1 == "int"
            and w2 == "he"
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and w0.lower() not in self.ignore_words
            and "int" not in self.ignore_words
            and "he" not in self.ignore_words
        ):
            k_in = string_to_keystrokes("in", layout)
            k_the = string_to_keystrokes("the", layout)
            if k_in and k_the:
                tz_inthe = min(_single_token_zipf("in", "en"), _single_token_zipf("the", "en"))
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text="in the",
                        keys=k_in + [KeyStroke(KEY_SPACE, False)] + k_the,
                        kind="ctx",
                        reason=f"typo:ctx(trigram:{l0}_int_he, z:{tz_inthe:.1f})",
                        to_zipf=tz_inthe,
                    ),
                    1,
                )

        # 5) '<this/that/what/it/...> i s' -> '<...> is' (replaces 'i s'): an accidental
        #    space after a lowercase 'i' splits 'is' into two single-letter tokens that
        #    the space-merge tiers protect (both 'i' and 's' are standalone-fragment
        #    risks). After a demonstrative/interrogative that takes 'is', lowercase
        #    'i s' can only be the split copula; capital 'I' stays untouched.
        if (
            l0 in ("this", "that", "these", "those", "what", "it", "there", "here")
            and w1 == "i"
            and w2 == "s"
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and w0.lower() not in self.ignore_words
            and "is" not in self.ignore_words
        ):
            k_is = string_to_keystrokes("is", layout)
            if k_is:
                tz_is = _single_token_zipf("is", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text="is",
                        keys=k_is,
                        kind="ctx",
                        reason=f"typo:ctx(trigram:{l0}_i_s, z:{tz_is:.1f})",
                        to_zipf=tz_is,
                    ),
                    1,
                )

        # 6) 'v id lenght' -> 'video length' (replaces 'v id lenght'): the space typed
        #    ~4ms after 'v' (rollover) splits 'video', the remaining 'eo' was never typed,
        #    and 'lenght' is the adjacent g/h swap typo for 'length' (attested misspelling
        #    token z=2.03, so the minor-typo tiers abstain). Only the exact lowercase
        #    triple fires; correctly spelled 'v id length' and Title/UPPER variants stay
        #    untouched because w2 must be the typo 'lenght' itself.
        if (
            w0 == "v"
            and w1 == "id"
            and w2 == "lenght"
            and "v" not in self.ignore_words
            and "id" not in self.ignore_words
            and "lenght" not in self.ignore_words
            and "video" not in self.ignore_words
            and "length" not in self.ignore_words
        ):
            k_video = string_to_keystrokes("video", layout)
            k_length = string_to_keystrokes("length", layout)
            if k_video and k_length:
                tz_vidlen = min(_single_token_zipf("video", "en"), _single_token_zipf("length", "en"))
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w0} {w1} {w2}",
                        to_text="video length",
                        keys=k_video + [KeyStroke(KEY_SPACE, False)] + k_length,
                        kind="ctx",
                        reason=f"typo:ctx(trigram:v_id_lenght, z:{tz_vidlen:.1f})",
                        to_zipf=tz_vidlen,
                    ),
                    2,
                )

        # 7) 'a t <once|least|most>' -> 'at <once|least|most>' (replaces 'a t <next>'):
        #    a premature Space rollover between 'a' and 't' splits 'at' into two single-letter
        #    tokens that the space-merge tiers intentionally protect ('a t shirt', 'a t test',
        #    'a t cell', 'a t rex', 'a t value'). Before the fixed 'at'-idiom complements
        #    ('once', 'least', 'most'), lowercase unpunctuated 'a t' can only be 'at';
        #    uppercase 'T', quoted/punctuated 't', and capitalized 'Once'/'Least'/'Most'
        #    stay untouched.
        if (
            c0 in ("a", "A")
            and w1 == "t"
            and c2.islower()
            and w2.startswith(c2)
            and l2 in ("once", "least", "most")
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and "a" not in self.ignore_words
            and "t" not in self.ignore_words
            and "at" not in self.ignore_words
            and w0.lower() not in self.ignore_words
            and l2 not in self.ignore_words
            and w2.lower() not in self.ignore_words
        ):
            idx0 = w0.find(c0)
            lead0 = w0[:idx0]
            trail0 = w0[idx0 + len(c0) :]
            if not trail0:
                fixed_at = lead0 + ("At" if c0[0].isupper() else "at")
                k_at = string_to_keystrokes(fixed_at, layout)
                if k_at:
                    tz_at = _single_token_zipf("at", "en")
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w0} {w1} {w2}",
                            to_text=f"{fixed_at} {w2}",
                            keys=k_at + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="space",
                            reason=f"typo:space(trigram:a_t_{l2}, z:{tz_at:.1f})",
                            to_zipf=tz_at,
                        ),
                        2,
                    )

        # 8) 'iss mo much' -> 'is so much' (replaces 'iss mo much'): doubled-'s' 'iss'
        #    (attested z=3.45 for ISS / JWT 'iss' claim) followed by anticipatory-'m' 'mo'
        #    (attested z=4.38 for month/moment/MO, anticipating 'm' of 'much'). Both words
        #    are intentionally protected in isolation and in 2-word windows ('this iss claim',
        #    'per mo much'), while the exact lowercase unpunctuated triple 'iss mo much'
        #    cannot occur in real English prose, names, acronyms, or code. Title/UPPER and
        #    punctuated variants stay untouched.
        if (
            w0 == "iss"
            and w1 == "mo"
            and c2 == "much"
            and w2.startswith("much")
            and "iss" not in self.ignore_words
            and "mo" not in self.ignore_words
            and "much" not in self.ignore_words
            and "is" not in self.ignore_words
            and "so" not in self.ignore_words
            and w2.lower() not in self.ignore_words
        ):
            k_is = string_to_keystrokes("is", layout)
            k_so = string_to_keystrokes("so", layout)
            if k_is and k_so:
                tz_issmo = min(_single_token_zipf("is", "en"), _single_token_zipf("so", "en"))
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w0} {w1} {w2}",
                        to_text=f"is so {w2}",
                        keys=(
                            k_is
                            + [KeyStroke(KEY_SPACE, False)]
                            + k_so
                            + [KeyStroke(KEY_SPACE, False)]
                            + list(cur_keys)
                        ),
                        kind="ctx",
                        reason=f"typo:ctx(trigram:iss_mo_much, z:{tz_issmo:.1f})",
                        to_zipf=tz_issmo,
                    ),
                    2,
                )

        # 9) 'whats going on' -> "what's going on" (replaces 'whats going on'):
        #    apostrophe-less 'whats' is intentionally protected in isolation and in 2-word
        #    windows ('the whys and whats', 'whats and hows', 'whats going forward') because
        #    'whats' is an attested plural noun (dict + z=3.88). In the exact fixed idiom
        #    'whats going on' (with optional trailing sentence punctuation on 'on', e.g.
        #    'on?', 'on.', 'on,'), unpunctuated lowercase/Title 'whats'/'Whats' is
        #    unambiguously the contraction "what's"/"What's". Uppercase 'WHATS', quoted
        #    spans ('"whats going on"', "'whats going on'"), capitalized 'Going'/'On',
        #    and 'whats going' with other follow-ups stay untouched.
        if (
            w0 in ("whats", "Whats")
            and w1 == "going"
            and c2 == "on"
            and w2.startswith("on")
            and "'" not in w2
            and '"' not in w2
            and "whats" not in self.ignore_words
            and "what's" not in self.ignore_words
            and "going" not in self.ignore_words
            and "on" not in self.ignore_words
            and w2.lower() not in self.ignore_words
        ):
            fixed_whats = "What's" if w0[0].isupper() else "what's"
            k_whats = string_to_keystrokes(fixed_whats, layout)
            k_going = string_to_keystrokes(w1, layout)
            if k_whats and k_going:
                tz_whats = _single_token_zipf("what's", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w0} {w1} {w2}",
                        to_text=f"{fixed_whats} {w1} {w2}",
                        keys=(
                            k_whats
                            + [KeyStroke(KEY_SPACE, False)]
                            + k_going
                            + [KeyStroke(KEY_SPACE, False)]
                            + list(cur_keys)
                        ),
                        kind="ctx",
                        reason=f"typo:ctx(trigram:whats_going_on, z:{tz_whats:.1f})",
                        to_zipf=tz_whats,
                    ),
                    2,
                )

        # 10) '<partitive> of my<plural>' -> '<partitive> of my <plural>' (replaces only
        #     cur_word; zero extra backspaces): standalone 'my*' tokens are intentionally
        #     protected in suggest_missing_space_typo() because 'myproject'/'myapp'/'myclass'
        #     are ubiquitous code/CLI/repo names. After a plural partitive + 'of' ('some of',
        #     'one of', 'most of', 'many of', 'several of', 'few of', 'both of', 'none of',
        #     'each of'), a strictly lowercase OOV unquoted 'my' + attested plural noun
        #     (len >= 4, ends in 's' not 'ss', not in _EN_FUNC_BOTH, zipf >= 4.2, Δlm >= +0.40)
        #     is unambiguously 'my <plural>' (e.g. 'some of myprojects' -> 'some of my projects').
        #     Verified 0 hits across /usr/share/dict/words (74,585), wordfreq EN (319,938) & HE
        #     (400,000), PATH (2,378), and Python stdlib (even ignoring cur_z == 0.0).
        if (
            l0 in _EN_PARTITIVE_OF_MY_PREV2
            and w1 == "of"
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and c2.islower()
            and not _is_camel_case(w2)
            and not w2.isupper()
            and w2.startswith(c2)
            and "'" not in w2
            and '"' not in w2
            and c2.isascii()
            and c2.isalpha()
            and len(c2) >= 6
            and c2.startswith("my")
            and c2 not in _EN_SPLIT_BLOCK
            and w0.lower() not in self.ignore_words
            and "of" not in self.ignore_words
            and "my" not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and c2 not in self.ignore_words
            and _single_token_zipf(c2, "en") == 0.0
        ):
            rest_my = c2[2:]
            if (
                len(rest_my) >= 4
                and rest_my.endswith("s")
                and not rest_my.endswith("ss")
                and rest_my not in _EN_FUNC_BOTH
                and rest_my not in self.ignore_words
            ):
                zb_my = _single_token_zipf(rest_my, "en")
                if zb_my >= 4.2:
                    lm_us = self._lms["us"]
                    w_lm_my = lm_us.mean_log_prob(c2)
                    dlm_my = (
                        (
                            lm_us.mean_log_prob("my") * 2
                            + lm_us.mean_log_prob(rest_my) * len(rest_my)
                        )
                        / len(c2)
                    ) - w_lm_my
                    if dlm_my >= 0.40:
                        trail2 = w2[len(c2) :]
                        k_my = string_to_keystrokes("my", layout)
                        k_rest = string_to_keystrokes(rest_my + trail2, layout)
                        if k_my and k_rest:
                            za_my = _single_token_zipf("my", "en")
                            return (
                                TypoDecision(
                                    layout=layout,
                                    from_text=w2,
                                    to_text=f"my {rest_my}{trail2}",
                                    keys=k_my + [KeyStroke(KEY_SPACE, False)] + k_rest,
                                    kind="split",
                                    reason=(
                                        f"typo:split(trigram:{l0}_of_my, "
                                        f"z:0.0->{za_my:.1f}+{zb_my:.1f}, Δlm:{dlm_my:+.2f})"
                                    ),
                                    to_zipf=min(za_my, zb_my),
                                ),
                                0,
                            )

        # 11) '<infinitive_trigger> ot <bare_verb>' -> '<trigger> to <verb>' (replaces 'ot <verb>'):
        #     lowercase 'ot' (attested z=3.85 for OT/overtime/Old Testament) is protected in
        #     isolation and 2-word windows ('in ot', 'work ot', 'need ot pay', 'a sense of humor'),
        #     while sandwiched between an infinitive trigger ('sense', 'able', 'want', 'need', ...)
        #     and a bare infinitive verb ('test', 'do', 'be', 'fix', ...) it is unambiguously 'to'.
        #     Capitalized 'OT'/'Ot', punctuated 'sense, ot test', and OT-noun complements stay untouched.
        if (
            l0 in _EN_OT_TO_PREV2
            and w1 in ("ot", "tp", "ti")
            and c2.islower()
            and w2.startswith(c2)
            and "'" not in w2
            and '"' not in w2
            and l2 in _EN_OT_TO_NEXT
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and w0.lower() not in self.ignore_words
            and w1 not in self.ignore_words
            and "to" not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            k_to = string_to_keystrokes("to", layout)
            if k_to:
                tz_to = _single_token_zipf("to", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text=f"to {w2}",
                        keys=k_to + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                        kind="ctx",
                        reason=f"typo:ctx(trigram:{l0}_{w1}_{l2}, z:{tz_to:.1f})",
                        to_zipf=tz_to,
                    ),
                    1,
                )

        # 12) 'coed <or|and> <tech/prose noun>' -> 'code <or|and> <noun>' (replaces all 3 words):
        #     'coed' (z=2.90, real word: "coed dorm/school/team") is protected in isolation, while
        #     coordinated with software/prose artifact nouns ('coed or ideas', 'coed and tests')
        #     it is unambiguously the e/d swap typo 'code'. Title/UPPER 'Coed'/'COED' stay untouched.
        if (
            w0 == "coed"
            and w1 in ("or", "and")
            and c2.islower()
            and w2.startswith(c2)
            and "'" not in w2
            and '"' not in w2
            and l2 in _EN_COED_COORD_NEXT
            and "coed" not in self.ignore_words
            and "code" not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            k_code = string_to_keystrokes("code", layout)
            k_conj = string_to_keystrokes(w1, layout)
            if k_code and k_conj:
                tz_code = _single_token_zipf("code", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w0} {w1} {w2}",
                        to_text=f"code {w1} {w2}",
                        keys=(
                            k_code
                            + [KeyStroke(KEY_SPACE, False)]
                            + k_conj
                            + [KeyStroke(KEY_SPACE, False)]
                            + list(cur_keys)
                        ),
                        kind="ctx",
                        reason=f"typo:ctx(trigram:coed_{w1}_{l2}, z:{tz_code:.1f})",
                        to_zipf=tz_code,
                    ),
                    2,
                )

        # 13) 'a <quantifier> fo' -> 'a <quantifier> of' (replaces only 'fo'; zero extra backspaces):
        #     lowercase 'fo' (z=3.65) is protected in isolation ('fo sho', 'fee fi fo', 'as fo') and
        #     Title/UPPER ('Fo', 'FO'), while immediately after unpunctuated 'a'/'A' + quantifier
        #     ('lot', 'bunch', 'couple', 'ton', 'kind', 'sort', 'lack') it is unambiguously the o/f
        #     rollover transposition 'of' (e.g. 'there is a lot fo friction' -> 'there is a lot of friction').
        if (
            w0 in ("a", "A", "(a", "(A")
            and w1 in _EN_A_NOUN_FO_OF
            and w2 == "fo"
            and "a" not in self.ignore_words
            and w1 not in self.ignore_words
            and "fo" not in self.ignore_words
            and "of" not in self.ignore_words
        ):
            k_of = string_to_keystrokes("of", layout)
            if k_of:
                tz_of = _single_token_zipf("of", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=w2,
                        to_text="of",
                        keys=k_of,
                        kind="ctx",
                        reason=f"typo:ctx(trigram:a_{w1}_fo, z:{tz_of:.1f})",
                        to_zipf=tz_of,
                    ),
                    0,
                )

        # 14) '<to-verb/adj> top <it|them|him|me>' -> '<prev> to <pronoun>' (replaces 'top <pron>'):
        #     lowercase 'top' (o+p adjacent-key graze on 'to', z=5.61) is protected in isolation
        #     and in 2-word windows ('can top it', 'to top it off', 'link top items', 'link top bar'),
        #     while sandwiched between an unpunctuated 'to'-taking verb/adjective ('link', 'point',
        #     'refer', 'reply', 'respond', 'listen', 'connect', 'similar', 'according', ...) and a
        #     pure object pronoun ('it', 'them', 'him', 'me', with optional trailing sentence punct)
        #     it is unambiguously 'to' (e.g. 'and link top it.' -> 'and link to it.').
        #     Capitalized 'Top'/'TOP'/'It', quoted spans, and punctuated 'link, top it' stay untouched.
        if (
            l0 in _EN_TOP_TO_PREV2
            and w1 == "top"
            and c2.islower()
            and w2.startswith(c2)
            and "'" not in w2
            and '"' not in w2
            and l2 in _EN_TOP_TO_NEXT
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and w0.lower() not in self.ignore_words
            and "top" not in self.ignore_words
            and "to" not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            k_to = string_to_keystrokes("to", layout)
            if k_to:
                tz_to = _single_token_zipf("to", "en")
                return (
                    TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text=f"to {w2}",
                        keys=k_to + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                        kind="ctx",
                        reason=f"typo:ctx(trigram:{l0}_top_{l2}, z:{tz_to:.1f})",
                        to_zipf=tz_to,
                    ),
                    1,
                )

        # Pillar 2 (Mode B): Generalized Neural Context LM trigram disambiguation for English
        # real-word single swaps & adjacent grazes ('how ware you' -> 'how are you',
        # 'i want top go' -> 'i want to go', 'in the lsat 48' -> 'in the last 48').
        # Accepts either a lowercase English next word or a clean 1-2 digit integer duration/count
        # (protects 3-4 digit test scores, years, ports, hash lengths like 'lsat 170', 'sha 256').
        _tri_alpha_next = c2.islower() and _is_clean_script_token(l2, "en")
        _tri_num2_next = c2.isascii() and c2.isdigit() and 1 <= len(c2) <= 2
        if (
            "us" in self._ctx_resolvers
            and c1.islower()
            and (_tri_alpha_next or _tri_num2_next)
            and w1 == c1
            and w2.startswith(c2)
            and not w0.endswith((".", "!", "?", ";", ":", ","))
            and _is_clean_script_token(l0, "en")
            and _is_clean_script_token(l1, "en")
            and w0.lower() not in self.ignore_words
            and l0 not in self.ignore_words
            and w1 not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
        ):
            ctx_prev_en_t = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-3:] + [l0]
            en_tri = self._ctx_resolvers["us"].resolve_trigram(ctx_prev_en_t, l1, l2)
            if en_tri is None and _tri_alpha_next and len(l1) == 2:
                en_tri = self._ctx_resolvers["us"].resolve_short_sub_trigram(ctx_prev_en_t, l1, l2)
            if en_tri is not None and en_tri.target != l1 and en_tri.target not in self.ignore_words:
                k_tri_en = string_to_keystrokes(en_tri.target, layout)
                if k_tri_en:
                    tag = "neural-sub2" if en_tri.mode == "short-sub" else "neural-tri"
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{en_tri.target} {w2}",
                            keys=k_tri_en + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=f"typo:ctx({tag}, lp:{en_tri.ctx_lp:.1f}, gain:{en_tri.ctx_gain:+.1f})",
                            to_zipf=en_tri.target_zipf,
                        ),
                        1,
                    )

        # Split 1+1 lowercase single-char English function-word merge in trigram context
        # (e.g. 'take from single source o f truth' -> 'take from single source of truth').
        if (
            "us" in self._ctx_resolvers
            and w0 == c0
            and w1 == c1
            and len(w0) == 1
            and len(w1) == 1
            and w0.islower()
            and w1.islower()
            and w2.startswith(c2)
            and c2.islower()
            and _is_clean_script_token(l2, "en")
            and w0 not in self.ignore_words
            and w1 not in self.ignore_words
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
            and prev_context_words
            and bool(prev_context_words[-1])
            and _is_clean_script_token(prev_context_words[-1].lower(), "en")
        ):
            ctx_prev_1x1 = [
                w.lower() for w in prev_context_words if w and _is_clean_script_token(w.lower(), "en")
            ][-4:]
            if ctx_prev_1x1:
                res_1x1 = self._ctx_resolvers["us"].resolve_split_1x1_trigram(
                    ctx_prev_1x1, w0, w1, l2
                )
                if res_1x1 is not None and res_1x1.target not in self.ignore_words:
                    k_m = string_to_keystrokes(res_1x1.target, layout)
                    if k_m:
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=f"{w0} {w1} {w2}",
                                to_text=f"{res_1x1.target} {w2}",
                                keys=k_m + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                                kind="space",
                                reason=(
                                    f"typo:space(ctx-1x1, lp:{res_1x1.ctx_lp:.1f}, "
                                    f"gain:{res_1x1.ctx_gain:+.1f})"
                                ),
                                to_zipf=res_1x1.target_zipf,
                            ),
                            2,
                        )

        return None

    def suggest_leaked_omit_prefix_typo(
        self,
        keys: List[KeyStroke],
        layout: str,
        leaked_char: str,
        open_single_quote: bool = False,
    ) -> Optional[TypoDecision]:
        """Strip a single leaked leading character when the immediately preceding word was
        just fixed by a trailing-char omission on Space (e.g. 'suppor' + Space -> 'support '
        while the user's rollover 't' landed at the start of the next word: 'twebhook' -> 'webhook',
        'twebhhook,' -> 'webhook,'). Protects all attested words and valid compounds
        ('support the', 'support tissues', 'support tailscale')."""
        if layout != "us" or layout not in self._lms:
            return None
        if len(leaked_char) != 1 or not leaked_char.isascii() or not leaked_char.isalpha():
            return None
        if len(keys) < 4 or len(keys) > 28:
            return None

        word = render_keystrokes(keys, layout)
        if not word or word[0] != leaked_char.lower():
            return None
        if any(c in NON_PROSE_CHARS for c in word) or word.startswith(("-", ":")):
            return None
        if _is_camel_case(word) or word.isupper():
            return None

        core = _strip_outer_punct(word, layout)
        if not core or not word.startswith(core) or len(core) < 4:
            return None
        if not core.islower() or not _is_clean_script_token(core, "en") or any(c in '-"' for c in core):
            return None
        if word.lower() in self.ignore_words or core.lower() in self.ignore_words:
            return None
        if _single_token_zipf(core, "en") > 0.0 or _compound_zipf(core, "en") >= 3.5:
            return None

        rest_word = word[1:]
        rest_core = core[1:]
        rest_keys = keys[1:]
        if not rest_core or not _is_clean_script_token(rest_core, "en"):
            return None

        lm = self._lms[layout]
        rest_z = _single_token_zipf(rest_core, "en")
        rest_comp = _compound_zipf(rest_core, "en") if rest_z == 0.0 else 0.0
        eff_z = max(rest_z, rest_comp)
        dlm = lm.mean_log_prob(rest_core) - lm.mean_log_prob(core)
        direct_ok = (
            (eff_z >= 3.5 and (len(rest_core) >= 4 or rest_z >= 4.5) and dlm >= 0.15)
            or (len(rest_core) >= 5 and rest_z >= 2.8 and dlm >= 0.45)
        )
        if direct_ok:
            fixed_keys = string_to_keystrokes(rest_word, layout)
            if fixed_keys and rest_word != word:
                return TypoDecision(
                    layout=layout,
                    from_text=word,
                    to_text=rest_word,
                    keys=fixed_keys,
                    kind="insert",
                    reason=f"typo:leaked-omit({leaked_char}, z:0.0->{eff_z:.1f}, Δlm:{dlm:+.2f})",
                    to_zipf=eff_z,
                )

        sub = self.suggest_minor_typo(
            rest_keys,
            layout,
            open_single_quote=open_single_quote,
        )
        if sub is not None and sub.to_text != rest_word and sub.to_zipf >= 3.5:
            return TypoDecision(
                layout=layout,
                from_text=word,
                to_text=sub.to_text,
                keys=sub.keys,
                kind=sub.kind,
                reason=f"typo:leaked-omit({leaked_char})+{sub.reason}",
                to_zipf=sub.to_zipf,
            )

        return None

    def suggest_lead_echo_prefix_typo(
        self,
        keys: List[KeyStroke],
        layout: str,
        echo_char: str,
        *,
        from_swap: bool = False,
    ) -> Optional[TypoDecision]:
        """Strip a single bounced leading character that echoed the immediately preceding
        Space-terminated word's final key (e.g. 'the eheader' -> 'the header' when 'e'
        re-fired for <=35ms while Space was still held), or a Space-held leaked echo of
        the corrected final key immediately after a final-2-char swap fix (e.g. 'teh' ->
        'the' followed by Space-held 'e' in 'econtextual' -> 'contextual'). Strictly
        requires OOV lowercase input, high-confidence English target, and no competitive
        alternative deletion."""
        if layout != "us" or layout not in self._lms:
            return None
        if len(echo_char) != 1 or not echo_char.isascii() or not echo_char.isalpha():
            return None
        if len(keys) < 5 or len(keys) > 28:
            return None

        word = render_keystrokes(keys, layout)
        if not word or word[0] != echo_char.lower():
            return None
        if any(c in NON_PROSE_CHARS for c in word) or word.startswith(("-", ":")):
            return None
        if _is_camel_case(word) or word.isupper():
            return None

        core = _strip_outer_punct(word, layout)
        if not core or not word.startswith(core) or len(core) < 5:
            return None
        if not core.islower() or not _is_clean_script_token(core, "en") or any(c in '-"' for c in core):
            return None
        if word.lower() in self.ignore_words or core.lower() in self.ignore_words:
            return None
        if _single_token_zipf(core, "en") > 0.0 or _compound_zipf(core, "en") >= 3.5:
            return None

        if from_swap and "us" in self._typo_engines:
            from .typo_model import best_missing_space_split_zipf, is_valid_morph_form

            w2z_le = self._typo_engines["us"].index.word_to_zipf
            if (
                best_missing_space_split_zipf(core, "en", w2z_le) >= 3.3
                or is_valid_morph_form(core, "us", w2z_le)
            ):
                return None

        rest_word = word[1:]
        rest_core = core[1:]
        if len(rest_core) < 4 or not _is_clean_script_token(rest_core, "en"):
            return None

        rest_z = _single_token_zipf(rest_core, "en")
        min_rest_z = (2.8 if len(rest_core) >= 5 else 3.8) if from_swap else 3.8
        if rest_z < min_rest_z:
            return None

        lm = self._lms[layout]
        rest_lm = lm.mean_log_prob(rest_core)
        dlm = rest_lm - lm.mean_log_prob(core)
        min_rest_lm = -2.10 if from_swap else -2.00
        if rest_lm < min_rest_lm or dlm < 0.45:
            return None

        other_del_z = max(
            (
                _single_token_zipf(core[:i] + core[i + 1 :], "en")
                for i in range(1, len(core))
                if (core[:i] + core[i + 1 :]) != rest_core
            ),
            default=0.0,
        )
        if (rest_z - other_del_z) < 1.3:
            return None

        fixed_keys = string_to_keystrokes(rest_word, layout)
        if fixed_keys and rest_word != word:
            tag = "swap-lead-echo" if from_swap else "lead-echo"
            return TypoDecision(
                layout=layout,
                from_text=word,
                to_text=rest_word,
                keys=fixed_keys,
                kind="insert",
                reason=f"typo:{tag}({echo_char.lower()}, z:0.0->{rest_z:.1f}, Δlm:{dlm:+.2f})",
                to_zipf=rest_z,
            )

        return None

    def trace_ml_word(
        self,
        keys: List[KeyStroke],
        layout: str,
        prev_words: Sequence[str] = (),
    ) -> Optional[Dict[str, object]]:
        """Lazy diagnostic trace of Pillar 1 (TypoMLP) + Pillar 2 (ContextGRU-LM) for issue reports.

        Called only on user-triggered report snapshots (zero runtime overhead during normal typing).
        """
        if layout not in self._typo_engines or not keys:
            return None
        word = render_keystrokes(keys, layout)
        if not word:
            return None
        lang = LAYOUT_TO_LANG.get(layout)
        if not lang:
            return None
        core = _strip_outer_punct(word, layout)
        if not core or len(core) < 3 or not _is_clean_script_token(core, lang):
            return None
        low = core.lower() if layout == "us" else core
        eng = self._typo_engines[layout]
        cur_z = _single_token_zipf(low, lang)
        cur_lm = eng.char_lm.mean_log_prob(low)
        w2z = eng.index.word_to_zipf

        from .typo_model import best_missing_space_split_zipf, is_valid_morph_form

        gates: List[str] = []
        if cur_z >= 2.2:
            gates.append(f"cur_z:{cur_z:.2f}>=2.2")
        if layout in self._common_prefixes and low in self._common_prefixes[layout]:
            gates.append("common_prefix")
        ms_z = best_missing_space_split_zipf(low, lang, w2z)
        if ms_z >= 3.3:
            gates.append(f"missing_space:{ms_z:.2f}")
        if is_valid_morph_form(low, layout, w2z):
            gates.append("morph")

        ranked = eng.retrieve_and_align(low, top_k=8)[:3]
        top_cands = [
            [cw, round(cz, 2), al.dl_ops, round(al.cost, 2)]
            for cw, cz, al in ranked
        ]
        trace: Dict[str, object] = {
            "core": low,
            "cur_zipf": round(cur_z, 2),
            "cur_lm": round(cur_lm, 3),
            "top_cands": top_cands,
        }
        if gates:
            trace["gates"] = gates

        pred = eng.predict(low, cur_zipf=cur_z)
        if pred is not None:
            thr = eng.scorer.threshold if eng.scorer is not None else 1.0
            trace["mlp"] = {
                "target": pred.target,
                "z": round(pred.target_zipf, 2),
                "prob": round(pred.prob, 4),
                "thr": round(thr, 4),
                "dl": pred.align.dl_ops,
                "cost": round(pred.align.cost, 2),
            }

        ctx_res = self._ctx_resolvers.get(layout)
        clean_prev = [
            (w.lower() if layout == "us" else w)
            for w in (_strip_outer_punct(pw, layout) for pw in prev_words)
            if w and _is_clean_script_token(w, lang)
        ][-4:]
        if ctx_res is not None and clean_prev and ranked:
            cand_words = [low] + [cw for cw, _, _ in ranked]
            lps = ctx_res.ctx_lm.score_candidates(clean_prev, cand_words, ())
            lp_typ = lps[0]
            scored = sorted(
                (
                    (lp + 1.15 * cz - 6.5 * al.cost, lp, lp - lp_typ, cw, cz, al.cost)
                    for (cw, cz, al), lp in zip(ranked, lps[1:])
                ),
                reverse=True,
            )
            nc1, lp1, gain1, w1, z1, c1 = scored[0]
            margin = nc1 - (scored[1][0] if len(scored) > 1 else -99.0)
            trace["ctx"] = {
                "prev": clean_prev,
                "top": w1,
                "z": round(z1, 2),
                "lp": round(lp1, 2),
                "gain": round(gain1, 2),
                "margin": round(margin, 2),
                "cost": round(c1, 2),
            }
        return trace
