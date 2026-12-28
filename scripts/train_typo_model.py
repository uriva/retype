#!/usr/bin/env python3
"""Train compact Neural MLP v2 Noisy-Channel Typo Scorers (`models/typo_mlp_{en,he}.npz`).

Standalone pure-NumPy trainer (runs directly in `.runtime-venv` with zero PyTorch dependency).
Trains strictly on general corpora (`models/wordfreq_{en,he}.bin.gz`, `/usr/share/dict/*`,
Python stdlib identifiers, and general non-English Latin wordfreq corpora for EN) plus a
physical touch-typing motor & aggregate biomechanical timing simulator (NEVER on private
user bug reports or PII).

Architecture (`TypoMLP v2`, 100% backward-compatible with v1 32-feature `.npz`):
  - Base GELU MLP (`32 -> 64 -> 32 -> 1`) over exact 32 lexical/alignment features (`base_logit`).
  - Capped strictly non-negative monotone evidence head (`ev_w: (8,) >= 0`, `ev_cap: (1,) >= 0`)
    over 6 strictly causal, speed-normalized edit-site timing features (`ev[0..6]`) + 2
    tokenization-deconfounded `ContextGRULM` features (`ev[6..8]`, NEVER raw BPE `ctx_gain`!):
      `prob = sigmoid(base_logit + min(ev_cap, dot(ev_w, clamp(ev, 0, 1))))`
  - Every evidence feature equals `0.0` when timing or context is absent, guaranteeing zero
    untimed drift and monotone, perturbation-proof behavior across typing speeds and OSes.

Usage:
    .runtime-venv/bin/python scripts/train_typo_model.py --lang both
"""

from __future__ import annotations

import argparse
import builtins
import gzip
import math
import pkgutil
import random
import struct
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import wordfreq

FEATURE_DIM = 32
EVIDENCE_DIM = 8

# ---------------------------------------------------------------------------
# Exact Rust-parity constants (`src/keyboard_align.rs`, `src/typo_model.rs`)
# ---------------------------------------------------------------------------

MODERN_EN_SUPPLEMENT: Dict[str, float] = {
    "anthropic": 3.8, "chatgpt": 3.8, "chromadb": 3.8, "clickhouse": 3.8,
    "deepseek": 3.8, "dependabot": 3.8, "elevenlabs": 3.8, "excalidraw": 3.8,
    "fastapi": 3.8, "huggingface": 3.8, "langchain": 3.8, "langgraph": 3.8,
    "llamaindex": 3.8, "llm": 4.2, "llms": 3.9, "midjourney": 3.8,
    "nextjs": 3.8, "notebooklm": 3.8, "ollama": 3.8, "openai": 3.8,
    "openrouter": 3.8, "posthog": 3.8, "supabase": 3.8, "sveltekit": 3.8,
    "tailwindcss": 3.8, "turborepo": 3.8, "vercel": 3.8,
}

EN_MORPH_PREFIXES = (
    "un", "re", "pre", "non", "sub", "anti", "auto", "semi", "over", "under",
    "out", "mis", "dis", "inter", "super", "trans", "hyper", "micro", "macro",
    "multi", "meta", "cyber", "tele", "pseudo", "proto", "counter",
)

EN_MORPH_SUFFIXES = (
    "ness", "less", "able", "ible", "ment", "tion", "sion", "ship", "hood",
    "like", "wise", "ward", "fold", "full", "ish", "ify", "ize", "ise", "ing",
    "ers", "est", "ist", "ism", "ity", "ous", "ive", "ful", "ly", "ed", "er", "es",
)

EN_TECH_SUFFIXES = (
    "db", "js", "ts", "py", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm",
    "mcp", "ui", "os", "io",
)

HE_PROCLITICS = (
    "וה", "וב", "ול", "וכ", "ומ", "וש", "שב", "של", "שמ", "שכ", "שה", "כש",
    "לכ", "ו", "ה", "ב", "ל", "כ", "מ", "ש",
)

ALPHABET_CHARS = {
    "us": "abcdefghijklmnopqrstuvwxyz",
    "il": "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
}

_LAYOUT_ROWS = {
    "us": ("qwertyuiop", "asdfghjkl;", "zxcvbnm,./"),
    "il": ("/'קראטוןםפ", "שדגכעיחלךף", "זסבהנמצתץ."),
}

KEY_POS: Dict[str, Dict[str, Tuple[int, float]]] = {}
KEY_HAND: Dict[str, Dict[str, int]] = {}
for _lay, _rows in _LAYOUT_ROWS.items():
    KEY_POS[_lay] = {}
    for _r, _row in enumerate(_rows):
        for _c, _ch in enumerate(_row):
            KEY_POS[_lay][_ch] = (_r, _c + 0.5 * _r)
KEY_HAND["us"] = {
    **{c: 0 for c in "qwertasdfgzxcvb"},
    **{c: 1 for c in "yuiophjkl;nm,./"},
}
KEY_HAND["il"] = {
    **{c: 0 for c in "/'קראשדגכעזסבהנ"},
    **{c: 1 for c in "טוןםפיחלךףמצתץ."},
}

_HE_SOFIT_PAIRS = {
    ("מ", "ם"), ("ם", "מ"), ("נ", "ן"), ("ן", "נ"),
    ("צ", "ץ"), ("ץ", "צ"), ("פ", "ף"), ("ף", "פ"),
    ("כ", "ך"), ("ך", "כ"),
}

# US <-> IL physical key mapping for wrong-layout negative generation
_US_IL_PAIRS = list(zip(
    "qwertyuiopasdfghjkl;zxcvbnm,./",
    "/'קראטוןםפשדגכעיחלךףזסבהנמצתץ.",
))
US_TO_IL_CHAR = dict(_US_IL_PAIRS)
IL_TO_US_CHAR = {b: a for a, b in _US_IL_PAIRS}

# Generic conversational prefixes used purely for realistic contextual OOV negative calibration
_EN_GENERIC_CONTEXTS = [
    ["i", "think", "the"], ["we", "are", "using"], ["it", "is", "a"],
    ["to", "see", "the"], ["in", "the", "new"], ["this", "is", "not"],
    ["you", "can", "use"], ["for", "a", "few"], ["with", "the", "same"],
    ["on", "the", "other"], ["how", "do", "you"], ["that", "was", "very"],
    ["please", "check", "the"], ["we", "need", "to"], ["from", "our", "last"],
    ["there", "is", "no"],
]
_HE_GENERIC_CONTEXTS = [
    ["אני", "חושב", "שזה"], ["אנחנו", "רוצים", "את"], ["זה", "לא", "היה"],
    ["אפשר", "לראות", "את"], ["יש", "כאן", "עוד"], ["צריך", "לבדוק", "אם"],
]


def key_distance(a: str, b: str, layout: str) -> float:
    if a == b:
        return 0.0
    pos = KEY_POS[layout]
    pa = pos.get(a)
    pb = pos.get(b)
    if pa is None or pb is None:
        return 9.9
    dr = pa[0] - pb[0]
    dc = pa[1] - pb[1]
    return math.sqrt(dr * dr + dc * dc)


def _build_adj_map(layout: str, max_dist: float = 1.45) -> Dict[str, List[str]]:
    alpha = ALPHABET_CHARS[layout]
    return {
        a: [b for b in alpha if b != a and key_distance(a, b, layout) <= max_dist]
        for a in alpha
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608
    inner = c * (x + 0.044715 * x * x * x)
    th = np.tanh(inner)
    sech2 = 1.0 - th * th
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)


# ---------------------------------------------------------------------------
# Exact binary WordFreqTable, NeuralCharLM, ContextGRULM loaders (pure NumPy)
# ---------------------------------------------------------------------------

class WordFreqTable:
    """Exact Python mirror of `src/wordfreq.rs` loading `models/wordfreq_{en,he}.bin.gz`."""

    def __init__(self, lang: str, words: List[Tuple[str, float]], mp: Dict[str, float]) -> None:
        self.lang = lang
        self.words = words
        self.map = mp

    @classmethod
    def load(cls, path: Path, lang: str) -> "WordFreqTable":
        raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
        assert raw[:4] == b"RTWF", f"Invalid RTWF magic in {path}"
        _ver, count = struct.unpack_from("<II", raw, 4)
        off = 12
        words: List[Tuple[str, float]] = []
        mp: Dict[str, float] = {}
        for _ in range(count):
            if off + 4 > len(raw):
                break
            z_u16, wlen = struct.unpack_from("<HH", raw, off)
            off += 4
            w = raw[off : off + wlen].decode("utf-8", errors="ignore")
            off += wlen
            z = z_u16 / 1000.0
            words.append((w, z))
            mp[w] = z
        return cls(lang, words, mp)

    def zipf(self, word: str) -> float:
        key = word.lower()
        z = self.map.get(key, 0.0)
        if self.lang == "en":
            sup = MODERN_EN_SUPPLEMENT.get(key, 0.0)
            if sup > z:
                return sup
        return z


class NeuralCharLM:
    """Exact NumPy mirror of `src/neural_lm.rs`."""

    BOS_IDX = 1
    EOS_IDX = 2
    UNK_IDX = 3

    def __init__(self, npz_path: Path) -> None:
        d = np.load(npz_path, allow_pickle=False)
        vocab = [str(x) for x in d["vocab"]]
        self.c2i = {ch: i for i, ch in enumerate(vocab) if len(ch) == 1}
        self.emb = d["emb_weight"].astype(np.float32)
        self.w_ih = d["gru_weight_ih"].astype(np.float32)
        self.w_hh = d["gru_weight_hh"].astype(np.float32)
        self.b_ih = d["gru_bias_ih"].astype(np.float32)
        self.b_hh = d["gru_bias_hh"].astype(np.float32)
        self.hw = d["head_weight"].astype(np.float32)
        self.hb = d["head_bias"].astype(np.float32)
        self.H = self.w_hh.shape[1]
        self.cache: Dict[str, float] = {}

    def mean_log_prob(self, text: str) -> float:
        if not text:
            return -20.0
        cached = self.cache.get(text)
        if cached is not None:
            return cached
        ids = [self.BOS_IDX] + [self.c2i.get(c, self.UNK_IDX) for c in text] + [self.EOS_IDX]
        h = np.zeros(self.H, dtype=np.float32)
        H = self.H
        tot = 0.0
        for t in range(len(ids) - 1):
            x = self.emb[ids[t]]
            gi = self.w_ih @ x + self.b_ih
            gh = self.w_hh @ h + self.b_hh
            r = 1.0 / (1.0 + np.exp(-np.clip(gi[:H] + gh[:H], -30.0, 30.0)))
            z = 1.0 / (1.0 + np.exp(-np.clip(gi[H : 2 * H] + gh[H : 2 * H], -30.0, 30.0)))
            n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
            h = (1.0 - z) * n + z * h
            logits = self.hw @ h + self.hb
            m = float(logits.max())
            ex = np.exp(logits - m)
            tot += float((logits[ids[t + 1]] - m) - math.log(float(ex.sum())))
        val = tot / (len(ids) - 1)
        if len(self.cache) > 100_000:
            self.cache.clear()
        self.cache[text] = val
        return val


class ContextGRULM:
    """Exact NumPy mirror of `src/context_lm.rs` with prefix state caching."""

    BOS_IDX = 1
    UNK_IDX = 3

    def __init__(self, npz_path: Path) -> None:
        d = np.load(npz_path, allow_pickle=False)
        vocab = [str(x) for x in d["vocab"]]
        merges = [str(x) for x in d["merges"]]
        self.tok2id = {t: i for i, t in enumerate(vocab)}
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ", 1)
            if len(parts) == 2:
                self.merge_ranks[(parts[0], parts[1])] = rank
        self.bpe_cache: Dict[str, List[int]] = {}
        self.prefix_cache: Dict[Tuple[str, ...], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def deq(q: np.ndarray, s: np.ndarray) -> np.ndarray:
            return q.astype(np.float32) * s[:, None]

        self.emb = deq(d["emb_q"], d["emb_s"])
        self.w1_ih = deq(d["g1_ih_q"], d["g1_ih_s"])
        self.w1_hh = deq(d["g1_hh_q"], d["g1_hh_s"])
        self.b1_ih = d["g1_bih"].astype(np.float32)
        self.b1_hh = d["g1_bhh"].astype(np.float32)
        self.w2_ih = deq(d["g2_ih_q"], d["g2_ih_s"])
        self.w2_hh = deq(d["g2_hh_q"], d["g2_hh_s"])
        self.b2_ih = d["g2_bih"].astype(np.float32)
        self.b2_hh = d["g2_bhh"].astype(np.float32)
        self.ln_w = d["ln_w"].astype(np.float32)
        self.ln_b = d["ln_b"].astype(np.float32)
        self.head_b = d["head_b"].astype(np.float32)
        self.h1_dim = self.w1_hh.shape[1]
        self.h2_dim = self.w2_hh.shape[1]

    def encode_piece(self, piece: str) -> List[int]:
        cached = self.bpe_cache.get(piece)
        if cached is not None:
            return cached
        if piece in self.tok2id:
            ids = [self.tok2id[piece]]
        else:
            syms = list(piece)
            while len(syms) > 1:
                best_r = 10**9
                best_p = None
                for i in range(len(syms) - 1):
                    r = self.merge_ranks.get((syms[i], syms[i + 1]))
                    if r is not None and r < best_r:
                        best_r = r
                        best_p = (syms[i], syms[i + 1])
                if best_p is None:
                    break
                a, b = best_p
                ab = a + b
                out: List[str] = []
                i = 0
                while i < len(syms):
                    if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                        out.append(ab)
                        i += 2
                    else:
                        out.append(syms[i])
                        i += 1
                syms = out
            ids = [self.tok2id.get(s, self.UNK_IDX) for s in syms]
        self.bpe_cache[piece] = ids
        return ids

    def encode_word(self, word: str) -> List[int]:
        w = word.strip().lower()
        return self.encode_piece("\u2581" + w) if w else []

    def _step(self, tid: int, h1: np.ndarray, h2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = self.emb[tid]
        H1 = self.h1_dim
        gi1 = self.w1_ih @ x + self.b1_ih
        gh1 = self.w1_hh @ h1 + self.b1_hh
        r1 = _sigmoid(gi1[:H1] + gh1[:H1])
        z1 = _sigmoid(gi1[H1 : 2 * H1] + gh1[H1 : 2 * H1])
        n1 = np.tanh(gi1[2 * H1 :] + r1 * gh1[2 * H1 :])
        h1_new = (1.0 - z1) * n1 + z1 * h1

        H2 = self.h2_dim
        gi2 = self.w2_ih @ h1_new + self.b2_ih
        gh2 = self.w2_hh @ h2 + self.b2_hh
        r2 = _sigmoid(gi2[:H2] + gh2[:H2])
        z2 = _sigmoid(gi2[H2 : 2 * H2] + gh2[H2 : 2 * H2])
        n2 = np.tanh(gi2[2 * H2 :] + r2 * gh2[2 * H2 :])
        h2_new = (1.0 - z2) * n2 + z2 * h2
        return h1_new, h2_new

    def _log_probs(self, h2: np.ndarray) -> np.ndarray:
        mean = float(h2.mean())
        var = float(((h2 - mean) ** 2).mean())
        normed = (h2 - mean) / math.sqrt(var + 1e-5) * self.ln_w + self.ln_b
        logits = self.emb @ normed + self.head_b
        m = float(logits.max())
        ex = np.exp(logits - m)
        return (logits - m) - math.log(float(ex.sum()))

    def score_candidates(self, prev_words: Sequence[str], candidates: Sequence[str]) -> List[float]:
        key = tuple(w.lower() for w in prev_words[-6:])
        cached = self.prefix_cache.get(key)
        if cached is not None:
            h1, h2, first_lp = cached
        else:
            prefix_ids = [self.BOS_IDX]
            for w in key:
                prefix_ids.extend(self.encode_word(w))
            h1 = np.zeros(self.h1_dim, dtype=np.float32)
            h2 = np.zeros(self.h2_dim, dtype=np.float32)
            for tid in prefix_ids:
                h1, h2 = self._step(tid, h1, h2)
            first_lp = self._log_probs(h2)
            if len(self.prefix_cache) < 512:
                self.prefix_cache[key] = (h1, h2, first_lp)

        out: List[float] = []
        for cand in candidates:
            seq = self.encode_word(cand) or [self.UNK_IDX]
            tot = float(first_lp[seq[0]])
            if len(seq) > 1:
                ch1, ch2 = h1.copy(), h2.copy()
                for t in range(len(seq) - 1):
                    ch1, ch2 = self._step(seq[t], ch1, ch2)
                    lp = self._log_probs(ch2)
                    tot += float(lp[seq[t + 1]])
            out.append(tot)
        return out


# ---------------------------------------------------------------------------
# Exact Rust-parity keyboard_align + timed alignment + SkipBigramIndex
# ---------------------------------------------------------------------------

@dataclass
class AlignResult:
    cost: float
    dl_ops: int
    sub_adj: int = 0
    sub_far: int = 0
    ins_dbl_adj: int = 0
    ins_adj: int = 0
    ins_echo: int = 0
    ins_far: int = 0
    del_cnt: int = 0
    del_dbl: int = 0
    swap_xhand: int = 0
    swap_shand: int = 0
    rot3_cnt: int = 0
    sofit_cnt: int = 0
    # Edit sites for causal timing localization: list of (op_tag, typed_idx, op_cost, leading)
    sites: Tuple[Tuple[str, int, float, bool], ...] = ()


def keyboard_align(
    typed_s: str,
    target_s: str,
    layout: str,
    iki_ratios: Optional[Sequence[float]] = None,
    hold_ratios: Optional[Sequence[Optional[float]]] = None,
) -> AlignResult:
    """Exact mirror of `src/keyboard_align.rs`, optionally modulated by causal timing ratios (#30)."""
    n, m = len(typed_s), len(target_s)
    is_il = layout == "il"
    has_timing = iki_ratios is not None and len(iki_ratios) == n - 1 and n >= 3
    INF = 1e9
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    # Op codes matching src/keyboard_align.rs
    OP_MATCH, OP_SUB_ADJ, OP_SUB_FAR, OP_SOFIT = 0, 1, 2, 3
    OP_INS_DBL, OP_INS_ECHO, OP_INS_ADJ, OP_INS_FAR = 4, 5, 6, 7
    OP_DEL_DBL, OP_DEL, OP_SWAP_XH, OP_SWAP_SH, OP_ROT3 = 8, 9, 10, 11, 12

    def min_flank(idx: int) -> float:
        assert iki_ratios is not None
        vals = []
        if idx - 1 >= 0:
            vals.append(iki_ratios[idx - 1])
        if idx < len(iki_ratios):
            vals.append(iki_ratios[idx])
        return min(vals) if vals else 1.0

    for j in range(1, m + 1):
        is_dbl = (j >= 2 and target_s[j - 1] == target_s[j - 2]) or (j < m and target_s[j - 1] == target_s[j])
        dp[0][j] = dp[0][j - 1] + (0.48 if is_dbl else 1.12)
        bp[0][j] = OP_DEL_DBL if is_dbl else OP_DEL

    for i in range(1, n + 1):
        ch = typed_s[i - 1]
        if i >= 2 and ch == typed_s[i - 2]:
            c, op = 0.45, OP_INS_ECHO
        elif m > 0 and key_distance(ch, target_s[0], layout) <= 1.45:
            c, op = 0.58, OP_INS_ADJ
        elif i == 1 and m >= 2 and ch in target_s[1 : min(m, 4)]:
            c, op = 0.68, OP_INS_ECHO
        else:
            c, op = 1.55, OP_INS_FAR
        if has_timing:
            mf = min_flank(i - 1)
            if mf <= 0.30:
                c *= 0.65
            elif mf >= 0.75:
                c *= 1.12
        dp[i][0] = dp[i - 1][0] + c
        bp[i][0] = op

    hand = KEY_HAND[layout]
    for i in range(1, n + 1):
        tc = typed_s[i - 1]
        for j in range(1, m + 1):
            wc = target_s[j - 1]
            # 1) Match / Sub
            if tc == wc:
                best, best_op = dp[i - 1][j - 1], OP_MATCH
            else:
                if is_il and (tc, wc) in _HE_SOFIT_PAIRS:
                    sc, sop = 0.35, OP_SOFIT
                else:
                    d = key_distance(tc, wc, layout)
                    if d <= 1.05:
                        sc, sop = 0.55, OP_SUB_ADJ
                    elif d <= 1.45:
                        sc, sop = 0.78, OP_SUB_ADJ
                    elif d <= 2.15:
                        sc, sop = 1.40, OP_SUB_FAR
                    else:
                        sc, sop = 2.15, OP_SUB_FAR
                best, best_op = dp[i - 1][j - 1] + sc, sop

            # 2) Insertion
            prev_phys = typed_s[i - 2] if (i >= 2 and bp[i - 1][j] in (OP_SWAP_XH, OP_SWAP_SH)) else target_s[j - 1]
            d_prev = key_distance(tc, prev_phys, layout)
            d_next = key_distance(tc, target_s[j], layout) if j < m else 9.9
            if j < m and prev_phys != target_s[j] and d_prev <= 1.45 and d_next <= 1.45 and tc != prev_phys and tc != target_s[j]:
                ic, iop = 0.38, OP_INS_DBL
            elif (i >= 2 and tc == typed_s[i - 2]) or tc == target_s[j - 1]:
                ic, iop = 0.45, OP_INS_ECHO
            elif d_prev <= 1.45 or d_next <= 1.45:
                ic, iop = 0.58, OP_INS_ADJ
            elif (
                (i >= 3 and tc == typed_s[i - 3])
                or (j >= 2 and tc == target_s[j - 2])
                or (j + 1 < m and tc == target_s[j + 1])
                or (j + 2 < m and tc == target_s[j + 2])
            ):
                ic, iop = 0.68, OP_INS_ECHO
            else:
                ic, iop = 1.55, OP_INS_FAR
            if has_timing:
                mf = min_flank(i - 1)
                if mf <= 0.25:
                    ic *= 0.60
                elif mf <= 0.40:
                    ic *= 0.80
                elif mf >= 0.75:
                    ic *= 1.15
                if hold_ratios is not None and i - 1 < len(hold_ratios):
                    hr = hold_ratios[i - 1]
                    if hr is not None and hr <= 0.65:
                        ic *= 0.85
            if dp[i - 1][j] + ic < best:
                best, best_op = dp[i - 1][j] + ic, iop

            # 3) Deletion
            is_dbl = (j >= 2 and wc == target_s[j - 2]) or (j < m and wc == target_s[j])
            if is_dbl:
                dc, dop = 0.48, OP_DEL_DBL
            elif 1 < j < m:
                dc, dop = 0.85, OP_DEL
            else:
                dc, dop = 1.12, OP_DEL
            if dp[i][j - 1] + dc < best:
                best, best_op = dp[i][j - 1] + dc, dop

            # 4) Adjacent transposition
            if i >= 2 and j >= 2 and tc == target_s[j - 2] and typed_s[i - 2] == wc and tc != wc:
                ha, hb = hand.get(tc, -1), hand.get(wc, -1)
                xh = ha >= 0 and hb >= 0 and ha != hb
                swc = 0.42 if xh else 0.58
                if has_timing:
                    r_sw = iki_ratios[i - 2]
                    if r_sw <= 0.25:
                        swc *= 0.50
                    elif r_sw <= 0.45:
                        swc *= 0.75
                    elif r_sw >= 0.80:
                        swc *= 1.25
                if dp[i - 2][j - 2] + swc < best:
                    best, best_op = dp[i - 2][j - 2] + swc, (OP_SWAP_XH if xh else OP_SWAP_SH)

            # 5) 3-char cyclic rollover
            if i >= 3 and j >= 3:
                t0, t1, t2 = typed_s[i - 3], typed_s[i - 2], tc
                w0, w1, w2 = target_s[j - 3], target_s[j - 2], wc
                if (t0 == w1 and t1 == w2 and t2 == w0) or (t0 == w2 and t1 == w0 and t2 == w1):
                    r3c = 0.92
                    if has_timing and min(iki_ratios[i - 3], iki_ratios[i - 2]) <= 0.35:
                        r3c *= 0.65
                    if dp[i - 3][j - 3] + r3c < best:
                        best, best_op = dp[i - 3][j - 3] + r3c, OP_ROT3

            dp[i][j] = best
            bp[i][j] = best_op

    r = AlignResult(cost=round(dp[n][m], 4), dl_ops=0)
    sites: List[Tuple[str, int, float, bool]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bp[i][j]
        if op == OP_MATCH:
            i -= 1; j -= 1
        elif op == OP_SUB_ADJ:
            op_c = dp[i][j] - dp[i - 1][j - 1]
            r.sub_adj += 1; r.dl_ops += 1; sites.append(("sub", i - 1, op_c, False)); i -= 1; j -= 1
        elif op == OP_SUB_FAR:
            op_c = dp[i][j] - dp[i - 1][j - 1]
            r.sub_far += 1; r.dl_ops += 1; sites.append(("sub", i - 1, op_c, False)); i -= 1; j -= 1
        elif op == OP_SOFIT:
            r.sofit_cnt += 1; r.dl_ops += 1; i -= 1; j -= 1
        elif op == OP_INS_DBL:
            op_c = dp[i][j] - dp[i - 1][j]
            r.ins_dbl_adj += 1; r.dl_ops += 1; sites.append(("ins", i - 1, op_c, j == 0)); i -= 1
        elif op == OP_INS_ECHO:
            op_c = dp[i][j] - dp[i - 1][j]
            r.ins_echo += 1; r.dl_ops += 1
            tag = "rep" if (i >= 2 and typed_s[i - 1] == typed_s[i - 2]) else "ins"
            sites.append((tag, i - 1, op_c, j == 0)); i -= 1
        elif op == OP_INS_ADJ:
            op_c = dp[i][j] - dp[i - 1][j]
            r.ins_adj += 1; r.dl_ops += 1; sites.append(("ins", i - 1, op_c, j == 0)); i -= 1
        elif op == OP_INS_FAR:
            op_c = dp[i][j] - dp[i - 1][j]
            r.ins_far += 1; r.dl_ops += 1; sites.append(("ins", i - 1, op_c, j == 0)); i -= 1
        elif op == OP_DEL_DBL:
            op_c = dp[i][j] - dp[i][j - 1]
            r.del_dbl += 1; r.del_cnt += 1; r.dl_ops += 1; sites.append(("del", i, op_c, False)); j -= 1
        elif op == OP_DEL:
            op_c = dp[i][j] - dp[i][j - 1]
            r.del_cnt += 1; r.dl_ops += 1; sites.append(("del", i, op_c, False)); j -= 1
        elif op == OP_SWAP_XH:
            op_c = dp[i][j] - dp[i - 2][j - 2]
            r.swap_xhand += 1; r.dl_ops += 1; sites.append(("swap", i - 2, op_c, False)); i -= 2; j -= 2
        elif op == OP_SWAP_SH:
            op_c = dp[i][j] - dp[i - 2][j - 2]
            r.swap_shand += 1; r.dl_ops += 1; sites.append(("swap", i - 2, op_c, False)); i -= 2; j -= 2
        elif op == OP_ROT3:
            op_c = dp[i][j] - dp[i - 3][j - 3]
            r.rot3_cnt += 1; r.dl_ops += 2; sites.append(("rot3", i - 3, op_c, False)); i -= 3; j -= 3
        else:
            break
    r.sites = tuple(sites)
    return r


def rank_score(cand_zipf: float, al: AlignResult) -> float:
    return cand_zipf * 0.60 - al.cost * 1.55


def best_missing_space_split_zipf(word: str, w2z: Dict[str, float]) -> float:
    n = len(word)
    if n < 4:
        return 0.0
    best_z = 0.0
    for k in range(2, n - 1):
        a = word[:k]
        za = w2z.get(a, 0.0)
        if za <= best_z or (k == 2 and za < 4.6):
            continue
        b = word[k:]
        zb = w2z.get(b, 0.0)
        if (n - k) == 2 and zb < 4.6:
            continue
        m = min(za, zb)
        if m > best_z:
            best_z = m
    return best_z


def is_valid_morph_form(word: str, layout: str, w2z: Dict[str, float]) -> bool:
    n = len(word)
    if layout == "us":
        if 5 <= n <= 8 and word[0] in "acdfgkmpqrsvxeijuz":
            if w2z.get(word[1:], 0.0) >= 3.8:
                return True
        for pre in EN_MORPH_PREFIXES:
            if n >= len(pre) + 4 and word.startswith(pre) and w2z.get(word[len(pre) :], 0.0) >= 2.6:
                return True
        for suf in EN_MORPH_SUFFIXES:
            if n >= len(suf) + 4 and word.endswith(suf):
                stem = word[: -len(suf)]
                if (
                    suf == "ing"
                    and n >= 7
                    and stem.endswith("e")
                    and len(stem) >= 4
                    and stem[-2] not in "aeiouy"
                    and w2z.get(word, 0.0) == 0.0
                    and w2z.get(stem, 0.0) >= 3.5
                    and w2z.get(stem[:-1] + "ing", 0.0) >= 3.8
                ):
                    continue
                if (
                    suf == "sion"
                    and n >= 8
                    and stem.endswith("t")
                    and len(stem) >= 4
                    and w2z.get(word, 0.0) == 0.0
                    and w2z.get(stem + "ion", 0.0) >= 3.0
                ):
                    continue
                if w2z.get(stem, 0.0) >= 2.6 or w2z.get(stem + "e", 0.0) >= 2.8:
                    return True
        for ts in EN_TECH_SUFFIXES:
            if n >= len(ts) + 3 and word.endswith(ts) and w2z.get(word[: -len(ts)], 0.0) >= 2.4:
                return True
    else:
        for pre in HE_PROCLITICS:
            lp = len(pre)
            if n >= lp + 3 and word.startswith(pre):
                rest = word[lp:]
                if pre == "מ" and n >= 5 and rest.startswith("ב"):
                    if w2z.get(rest, 0.0) >= 5.0 and w2z.get(rest[1:], 0.0) >= 4.5:
                        continue
                if w2z.get(rest, 0.0) >= 2.6:
                    return True
    return False


class SkipBigramIndex:
    """Exact mirror of `src/keyboard_align.rs::SkipBigramIndex` (with max_len_diff=4 for len>=9)."""

    def __init__(self, layout: str, wf: WordFreqTable) -> None:
        self.layout = layout
        max_words = 75_000 if layout == "us" else 90_000
        min_zipf = 2.0 if layout == "us" else 2.2
        min_zipf_long = min_zipf - 0.25
        alpha = set(ALPHABET_CHARS[layout])

        short_f: List[Tuple[float, str]] = []
        long_f: List[Tuple[float, str]] = []
        seen: Set[str] = set()
        for w, z in wf.words:
            clen = len(w)
            if clen < 2 or clen > 22 or not all(c in alpha for c in w):
                continue
            z_eff = max(z, MODERN_EN_SUPPLEMENT.get(w, 0.0)) if layout == "us" else z
            if clen <= 8:
                if z_eff >= min_zipf and len(short_f) < max_words:
                    seen.add(w)
                    short_f.append((z_eff, w))
            elif z_eff >= min_zipf_long and len(long_f) < 30_000:
                seen.add(w)
                long_f.append((z_eff, w))

        if layout == "us":
            for mw, mz in MODERN_EN_SUPPLEMENT.items():
                if mw not in seen:
                    (short_f if len(mw) <= 8 else long_f).append((mz, mw))

        self.words: List[str] = []
        self.zipfs: List[float] = []
        self.word_lens: List[int] = []
        self.word_to_zipf: Dict[str, float] = {}
        raw_postings: Dict[Tuple[int, str], List[int]] = defaultdict(list)

        for z, w in short_f + long_f:
            idx = len(self.words)
            wl = len(w)
            grams = self._grams(w)
            for g in grams:
                raw_postings[(wl, g)].append(idx)
            self.word_to_zipf[w] = z
            self.words.append(w)
            self.zipfs.append(z)
            self.word_lens.append(wl)

        self.zipfs_arr = np.array(self.zipfs, dtype=np.float32)
        self.lens_arr = np.array(self.word_lens, dtype=np.float32)
        self.postings: Dict[Tuple[int, str], np.ndarray] = {
            k: np.array(v, dtype=np.int32) for k, v in raw_postings.items()
        }
        self._counts_buf = np.zeros(len(self.words), dtype=np.uint8)

    @staticmethod
    def _grams(w: str, include_skip3: bool = False) -> Set[str]:
        n = len(w)
        g = {f"^{w[0]}", f"{w[-1]}$"}
        if n >= 2:
            g.add(f"^{w[1]}")
            g.add(f"{w[-2]}$")
            for k in range(n - 1):
                g.add(w[k] + w[k + 1])
        if n >= 3:
            for k in range(n - 2):
                g.add(w[k] + w[k + 2])
        if include_skip3 and n >= 8:
            for k in range(n - 3):
                g.add(w[k] + w[k + 3])
        return g

    def retrieve(self, typed: str, top_k: int = 16) -> List[Tuple[str, float]]:
        n = len(typed)
        if n < 2:
            return []
        max_ld = 1 if n <= 4 else (2 if n <= 7 else (4 if n >= 9 else 3))
        grams = self._grams(typed, include_skip3=(n >= 9))
        counts = self._counts_buf
        counts.fill(0)
        for wl in range(max(2, n - max_ld), min(22, n + max_ld) + 1):
            for g in grams:
                arr = self.postings.get((wl, g))
                if arr is not None:
                    counts[arr] += 1

        alpha = ALPHABET_CHARS[self.layout]
        exact_dl1: Set[str] = set()
        if n <= 7:
            w2z = self.word_to_zipf
            for i in range(n):
                c = typed[:i] + typed[i + 1 :]
                if c in w2z and c != typed:
                    exact_dl1.add(c)
            for i in range(n - 1):
                if typed[i] != typed[i + 1]:
                    c = typed[:i] + typed[i + 1] + typed[i] + typed[i + 2 :]
                    if c in w2z and c != typed:
                        exact_dl1.add(c)
            for i in range(n):
                for ch in alpha:
                    if ch != typed[i]:
                        c = typed[:i] + ch + typed[i + 1 :]
                        if c in w2z:
                            exact_dl1.add(c)
            for i in range(n + 1):
                for ch in alpha:
                    c = typed[:i] + ch + typed[i:]
                    if c in w2z:
                        exact_dl1.add(c)

        exact_rot3: Set[str] = set()
        if 4 <= n <= 10:
            w2z = self.word_to_zipf
            for i in range(n - 2):
                a, b, c = typed[i], typed[i + 1], typed[i + 2]
                for perm in (b + c + a, c + a + b):
                    cand = typed[:i] + perm + typed[i + 3 :]
                    if cand != typed and cand in w2z and cand not in exact_dl1:
                        exact_rot3.add(cand)

        dl1_ranked = sorted(((self.word_to_zipf[c], c) for c in exact_dl1), reverse=True)
        dl1_cap = max((top_k * 3) // 4, top_k - 6) if top_k >= 8 else top_k
        out: List[Tuple[str, float]] = []
        seen: Set[str] = set()
        for z, c in dl1_ranked[:dl1_cap]:
            seen.add(c)
            out.append((c, z))

        if exact_rot3:
            rot3_ranked = sorted(((self.word_to_zipf[c], c) for c in exact_rot3 if c not in seen), reverse=True)
            for z, c in rot3_ranked[:4]:
                if len(out) >= top_k:
                    break
                seen.add(c)
                out.append((c, z))

        min_hits = 2 if n <= 5 else (3 if n <= 8 else 4)
        hit_idxs = np.flatnonzero(counts >= min_hits)
        if len(hit_idxs) > 0:
            scores = (counts[hit_idxs].astype(np.float32) * 2.0) / (n + self.lens_arr[hit_idxs]) + self.zipfs_arr[hit_idxs] * 0.08
            need = max(top_k + 4, 24)
            if len(scores) > need:
                top_part = np.argpartition(scores, -need)[-need:]
                order = top_part[np.argsort(scores[top_part])[::-1]]
            else:
                order = np.argsort(scores)[::-1]
            for oi in order:
                if len(out) >= top_k:
                    break
                idx_i = int(hit_idxs[oi])
                w = self.words[idx_i]
                if w != typed and w not in seen:
                    seen.add(w)
                    out.append((w, self.zipfs[idx_i]))

        if len(out) < top_k:
            for z, c in dl1_ranked[dl1_cap:]:
                if len(out) >= top_k:
                    break
                if c not in seen:
                    seen.add(c)
                    out.append((c, z))
        return out


def extract_features_32(
    typed: str,
    layout: str,
    c1: str,
    z1: float,
    al1: AlignResult,
    c2: Optional[str],
    z2: float,
    al2: Optional[AlignResult],
    close_cands: int,
    cur_zipf: float,
    char_lm: NeuralCharLM,
    w2z: Dict[str, float],
) -> np.ndarray:
    """Exact bit-for-bit mirror of `src/typo_model.rs::extract_features` (32 floats)."""
    cur_lm = char_lm.mean_log_prob(typed)
    cand_lm = char_lm.mean_log_prob(c1)
    delta_lm = cand_lm - cur_lm
    len_t = float(len(typed))
    len_c = float(len(c1))
    cost_per_char = al1.cost / max(1.0, len_c)
    dl_per_char = float(al1.dl_ops) / max(1.0, len_c)

    rs1 = rank_score(z1, al1)
    if c2 is not None and al2 is not None:
        rs2 = rank_score(z2, al2)
        cost_margin = min(6.0, al2.cost - al1.cost)
        joint_margin = min(8.0, rs1 - rs2)
        second_z = z2
    else:
        cost_margin, joint_margin, second_z = 6.0, 8.0, 0.0

    split_z = best_missing_space_split_zipf(typed, w2z)
    morph = 1.0 if is_valid_morph_form(typed, layout, w2z) else 0.0
    first_match = 1.0 if (typed and c1 and typed[0] == c1[0]) else 0.0
    last_match = 1.0 if (typed and c1 and typed[-1] == c1[-1]) else 0.0

    return np.array(
        [
            len_t, len_c, len_t - len_c, cur_zipf, z1, cur_lm, cand_lm, delta_lm,
            al1.cost, cost_per_char, float(al1.dl_ops), dl_per_char,
            float(al1.sub_adj), float(al1.sub_far), float(al1.ins_dbl_adj),
            float(al1.ins_adj), float(al1.ins_echo), float(al1.ins_far),
            float(al1.del_cnt), float(al1.del_dbl), float(al1.swap_xhand),
            float(al1.swap_shand), float(al1.rot3_cnt), float(al1.sofit_cnt),
            first_match, last_match, cost_margin, joint_margin, second_z,
            float(min(10, close_cands)), split_z, morph,
        ],
        dtype=np.float32,
    )


def extract_evidence_8(
    typed: str,
    al1_static: AlignResult,
    al1_timed: Optional[AlignResult] = None,
    iki_ratios: Optional[Sequence[float]] = None,
    hold_ratios: Optional[Sequence[Optional[float]]] = None,
    word_iki_cv: Optional[float] = None,
    ctx_lp_c1: Optional[float] = None,
    ctx_lp_c2: Optional[float] = None,
    al2_static: Optional[AlignResult] = None,
) -> np.ndarray:
    """Exact bit-for-bit mirror of `src/typo_model.rs::compute_timing_evidence` + context ev[6..8]."""
    ev = np.zeros(EVIDENCE_DIM, dtype=np.float32)

    if iki_ratios is not None and len(iki_ratios) == len(typed) - 1 and len(typed) >= 3:
        n_iki = len(iki_ratios)

        def min_flank(idx: int) -> float:
            vals = []
            if idx - 1 >= 0:
                vals.append(iki_ratios[idx - 1])
            if idx < n_iki:
                vals.append(iki_ratios[idx])
            return min(vals) if vals else 1.0

        min_rollover: Optional[float] = None
        min_ins_hold: Optional[float] = None
        max_del_rep: Optional[float] = None
        cost_delta = 0.0

        for tag, pos, op_cost, leading in al1_static.sites:
            if tag == "swap" and 0 <= pos < n_iki:
                r = iki_ratios[pos]
                min_rollover = r if min_rollover is None else min(min_rollover, r)
                mult = 0.50 if r <= 0.25 else (0.75 if r <= 0.45 else (1.25 if r >= 0.80 else 1.0))
                cost_delta += (mult - 1.0) * op_cost
            elif tag == "ins" and 0 <= pos < len(typed):
                flank = min_flank(pos)
                min_rollover = flank if min_rollover is None else min(min_rollover, flank)
                hr = float(hold_ratios[pos]) if (hold_ratios is not None and pos < len(hold_ratios) and hold_ratios[pos] is not None) else None
                if hr is not None:
                    min_ins_hold = hr if min_ins_hold is None else min(min_ins_hold, hr)
                if leading:
                    mult = 0.65 if flank <= 0.30 else (1.12 if flank >= 0.75 else 1.0)
                else:
                    mult = 0.60 if flank <= 0.25 else (0.80 if flank <= 0.40 else (1.15 if flank >= 0.75 else 1.0))
                    if hr is not None and hr <= 0.65:
                        mult *= 0.85
                cost_delta += (mult - 1.0) * op_cost
            elif tag == "rot3" and 0 <= pos < n_iki - 1:
                r = min(iki_ratios[pos], iki_ratios[pos + 1])
                min_rollover = r if min_rollover is None else min(min_rollover, r)
                if r <= 0.35:
                    cost_delta += (0.65 - 1.0) * op_cost
            elif tag in ("del", "rep") and 1 <= pos < len(typed):
                r = iki_ratios[pos - 1]
                max_del_rep = r if max_del_rep is None else max(max_del_rep, r)

        cost_discount = max(0.0, -cost_delta)
        ev[0] = 0.0 if min_rollover is None else float(np.clip((0.50 - min_rollover) / 0.50, 0.0, 1.0))
        ev[1] = 0.0 if min_ins_hold is None else float(np.clip((0.78 - min_ins_hold) / 0.78, 0.0, 1.0))
        ev[2] = 0.0 if max_del_rep is None else float(np.clip((max_del_rep - 1.25) / 1.25, 0.0, 1.0))
        ev[3] = float(np.clip((0.45 - min(iki_ratios)) / 0.45, 0.0, 1.0))
        if word_iki_cv is not None:
            ev[4] = float(np.clip((word_iki_cv - 0.50) / 1.0, 0.0, 1.0))
        ev[5] = float(np.clip(cost_discount / 1.5, 0.0, 1.0))

    if ctx_lp_c1 is not None:
        ev[6] = float(np.clip((ctx_lp_c1 + 9.5) / 6.0, 0.0, 1.0))
        if ctx_lp_c2 is not None and al2_static is not None:
            margin = (ctx_lp_c1 - 7.0 * al1_static.cost) - (ctx_lp_c2 - 7.0 * al2_static.cost)
            ev[7] = float(np.clip(margin / 6.0, 0.0, 1.0))

    return ev


# ---------------------------------------------------------------------------
# Synthetic Physical Typo & Aggregate Biomechanical Timing Generators
# ---------------------------------------------------------------------------

def simulate_physical_typo(
    word: str,
    layout: str,
    adj_map: Dict[str, List[str]],
    rng: random.Random,
) -> str:
    """Apply 1..6 realistic physical keyboard motor slips (1..4 for len<=8, up to 6 for len>=9)."""
    n = len(word)
    if n < 4:
        return word
    r = rng.random()
    if n <= 5:
        n_edits = 1
    elif n <= 7:
        n_edits = 1 if r < 0.70 else 2
    elif n <= 8:
        n_edits = 1 if r < 0.48 else (2 if r < 0.85 else 3)
    elif n <= 11:
        n_edits = 1 if r < 0.28 else (2 if r < 0.58 else (3 if r < 0.82 else (4 if r < 0.94 else 5)))
    else:
        n_edits = 1 if r < 0.22 else (2 if r < 0.48 else (3 if r < 0.72 else (4 if r < 0.88 else (5 if r < 0.96 else 6))))

    hand = KEY_HAND[layout]
    s = list(word)
    for _ in range(n_edits):
        L = len(s)
        if L < 3:
            break
        op = rng.choices(
            ["swap", "graze", "echo", "sub_adj", "omit", "rot3", "sofit"],
            weights=[28, 22, 16, 14, 12, 6, 4 if layout == "il" else 0],
            k=1,
        )[0]
        if op == "swap" and L >= 2:
            idxs = list(range(L - 1))
            wts = [
                3.0 if (s[i] != s[i + 1] and hand.get(s[i], 0) != hand.get(s[i + 1], 0))
                else (1.0 if s[i] != s[i + 1] else 0.01)
                for i in idxs
            ]
            i = rng.choices(idxs, weights=wts, k=1)[0]
            s[i], s[i + 1] = s[i + 1], s[i]
        elif op == "graze":
            pos = rng.randint(0, L)
            if 0 < pos < L:
                la = set(adj_map.get(s[pos - 1], ()))
                ra = set(adj_map.get(s[pos], ()))
                dbl = list(la & ra)
                cands = dbl if (dbl and rng.random() < 0.55) else list(la | ra)
            elif pos == 0:
                cands = adj_map.get(s[0], [])
            else:
                cands = adj_map.get(s[-1], [])
            if cands:
                s.insert(pos, rng.choice(cands))
        elif op == "echo":
            i = rng.randrange(L)
            ch = s[i]
            ins_pos = max(0, min(L, i + rng.choice([0, 1, -1, 2, -2])))
            s.insert(ins_pos, ch)
        elif op == "sub_adj":
            i = rng.randrange(L)
            cands = adj_map.get(s[i], [])
            if cands:
                s[i] = rng.choice(cands)
        elif op == "omit" and L >= 5:
            dbl = [i for i in range(L - 1) if s[i] == s[i + 1]]
            if dbl and rng.random() < 0.5:
                del s[rng.choice(dbl)]
            else:
                del s[rng.randint(1, L - 2) if rng.random() < 0.85 else rng.randrange(L)]
        elif op == "rot3" and L >= 4:
            i = rng.randint(0, L - 3)
            a, b, c = s[i], s[i + 1], s[i + 2]
            s[i : i + 3] = [b, c, a] if rng.random() < 0.5 else [c, a, b]
        elif op == "sofit" and layout == "il":
            smap = dict(_HE_SOFIT_PAIRS)
            cidxs = [i for i, ch in enumerate(s) if ch in smap]
            if cidxs:
                i = rng.choice(cidxs)
                s[i] = smap[s[i]]
    return "".join(s)


def sample_biomech_timing(
    typed: str,
    al_static: AlignResult,
    is_typo: bool,
    rng: random.Random,
) -> Tuple[List[float], List[Optional[float]], float]:
    """Sample realistic speed-normalized causal timing ratios from aggregate biomechanical priors."""
    n = len(typed)
    # Clean baseline IKI ratios (~1.0 median, ~16% natural fast rollover tail <= 0.35!)
    ikis = [max(0.06, rng.lognormvariate(0.0, 0.34)) for _ in range(n - 1)]
    if rng.random() < 0.18 and len(ikis) >= 2:
        # Natural clean fast rollover (critical so model learns clean fast typing != typo!)
        ikis[rng.randrange(len(ikis))] = rng.uniform(0.10, 0.36)
    holds: List[Optional[float]] = [max(0.35, rng.lognormvariate(0.0, 0.22)) for _ in range(n)]
    holds[-1] = None  # Causal: last keyup often hasn't arrived at SPACE trigger!

    if is_typo:
        for tag, pos, _op_c, _lead in al_static.sites:
            if tag == "swap" and 0 <= pos < len(ikis) and rng.random() < 0.72:
                ikis[pos] = rng.uniform(0.06, 0.42)
            elif tag == "ins" and 0 <= pos < n and rng.random() < 0.68:
                flanks = [k for k in (pos - 1, pos) if 0 <= k < len(ikis)]
                if flanks:
                    ikis[rng.choice(flanks)] = rng.uniform(0.06, 0.42)
                if pos < n - 1 and rng.random() < 0.55:
                    holds[pos] = rng.uniform(0.38, 0.72)
            elif tag == "rot3" and 0 <= pos < len(ikis) - 1 and rng.random() < 0.65:
                ikis[pos] = rng.uniform(0.08, 0.38)
            elif tag in ("del", "rep") and 1 <= pos < n and rng.random() < 0.55:
                ikis[pos - 1] = rng.uniform(1.20, 2.20)

    med = float(np.median(ikis)) if ikis else 1.0
    med = max(0.25, med)
    iki_ratios = [x / med for x in ikis]
    cv = float(np.std(iki_ratios) / max(0.1, float(np.mean(iki_ratios))))
    return iki_ratios, holds, cv


def collect_general_negatives(layout: str, wf: WordFreqTable) -> Tuple[List[str], List[str], List[str]]:
    """Collect general OOV negatives: curated English dicts, stdlib code IDs, and general foreign Latin words."""
    valid_chars = set(ALPHABET_CHARS[layout])
    dict_negs: Set[str] = set()
    code_negs: Set[str] = set()
    foreign_negs: Set[str] = set()

    if layout == "us":
        for p in (Path("/usr/share/dict/american-english"), Path("/usr/share/dict/british-english")):
            if p.exists():
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    w = line.strip().lower()
                    if 4 <= len(w) <= 20 and set(w) <= valid_chars and wf.zipf(w) == 0.0:
                        dict_negs.add(w)
        for mod in pkgutil.iter_modules():
            w = mod.name.lower()
            if 4 <= len(w) <= 18 and set(w) <= valid_chars and wf.zipf(w) == 0.0:
                code_negs.add(w)
        for name in dir(builtins):
            w = name.lower()
            if 4 <= len(w) <= 18 and set(w) <= valid_chars and wf.zipf(w) == 0.0:
                code_negs.add(w)
        # General non-English Latin words (ES/FR/DE/IT/PT) — purely general wordfreq corpora!
        # Require z_foreign >= 3.5 to exclude low-frequency internet typos leaked into foreign corpora.
        for flang in ("es", "fr", "de", "it", "pt"):
            for w in wordfreq.top_n_list(flang, 4000):
                if (
                    4 <= len(w) <= 16
                    and w.isascii()
                    and w.isalpha()
                    and w.islower()
                    and wf.zipf(w) == 0.0
                    and wordfreq.zipf_frequency(w, flang) >= 3.5
                ):
                    foreign_negs.add(w)
    return sorted(dict_negs), sorted(code_negs), sorted(foreign_negs)


# ---------------------------------------------------------------------------
# Pure-NumPy Base GELU MLP + Projected Non-Negative Evidence Head Trainer
# ---------------------------------------------------------------------------

def train_base_mlp_numpy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    neg_weight: float = 2.5,
    epochs: int = 30,
    batch_size: int = 512,
    lr_init: float = 3e-3,
    weight_decay: float = 2e-4,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Train exact `32 -> 64 (GELU) -> 32 (GELU) -> 1` MLP using pure NumPy AdamW."""
    rng = np.random.default_rng(seed)
    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_train.std(axis=0).astype(np.float32), 1e-6)
    Xn = ((X_train - feat_mean) / feat_std).astype(np.float32)
    yn = y_train.astype(np.float32)
    wn = np.where(yn < 0.5, neg_weight, 1.0).astype(np.float32)

    # Kaiming/Xavier init matching PyTorch Linear shapes: w1 (64,32), w2 (32,64), w3 (1,32)
    params = {
        "w1": (rng.standard_normal((64, FEATURE_DIM)) * math.sqrt(2.0 / FEATURE_DIM)).astype(np.float32),
        "b1": np.zeros(64, dtype=np.float32),
        "w2": (rng.standard_normal((32, 64)) * math.sqrt(2.0 / 64)).astype(np.float32),
        "b2": np.zeros(32, dtype=np.float32),
        "w3": (rng.standard_normal((1, 32)) * math.sqrt(1.0 / 32)).astype(np.float32),
        "b3": np.zeros(1, dtype=np.float32),
    }
    m_st = {k: np.zeros_like(v) for k, v in params.items()}
    v_st = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    n = len(Xn)

    for ep in range(1, epochs + 1):
        lr = 1e-4 + 0.5 * (lr_init - 1e-4) * (1.0 + math.cos(math.pi * (ep - 1) / epochs))
        perm = rng.permutation(n)
        tot_loss = 0.0
        nb = 0
        for start in range(0, n, batch_size):
            bi = perm[start : start + batch_size]
            xb = Xn[bi]
            yb = yn[bi]
            wb = wn[bi]
            B = len(bi)

            # Forward
            z1 = xb @ params["w1"].T + params["b1"]
            h1 = _gelu(z1)
            z2 = h1 @ params["w2"].T + params["b2"]
            h2 = _gelu(z2)
            logits = (h2 @ params["w3"].T + params["b3"])[:, 0]
            probs = _sigmoid(logits)

            # Weighted BCE loss
            loss = float(np.mean(wb * (np.maximum(logits, 0.0) - logits * yb + np.log1p(np.exp(-np.abs(logits))))))
            tot_loss += loss
            nb += 1

            # Backward
            dlog = ((probs - yb) * wb / B)[:, None]  # (B, 1)
            gw3 = dlog.T @ h2
            gb3 = dlog.sum(axis=0)
            dh2 = dlog @ params["w3"]
            dz2 = dh2 * _gelu_grad(z2)
            gw2 = dz2.T @ h1
            gb2 = dz2.sum(axis=0)
            dh1 = dz2 @ params["w2"]
            dz1 = dh1 * _gelu_grad(z1)
            gw1 = dz1.T @ xb
            gb1 = dz1.sum(axis=0)

            grads = {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2, "w3": gw3, "b3": gb3}
            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for k, g in grads.items():
                if k.startswith("w"):
                    params[k] -= lr * weight_decay * params[k]
                m_st[k] = beta1 * m_st[k] + (1.0 - beta1) * g
                v_st[k] = beta2 * v_st[k] + (1.0 - beta2) * (g * g)
                m_hat = m_st[k] / bc1
                v_hat = v_st[k] / bc2
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if ep in (1, 10, 20, epochs):
            print(f"    epoch {ep:2d}/{epochs} | weighted_bce={tot_loss / max(1, nb):.4f}", flush=True)

    params["feat_mean"] = feat_mean
    params["feat_std"] = feat_std
    return params


def eval_base_logits(params: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0, dtype=np.float32)
    xn = (X - params["feat_mean"]) / params["feat_std"]
    h1 = _gelu(xn @ params["w1"].T + params["b1"])
    h2 = _gelu(h1 @ params["w2"].T + params["b2"])
    return (h2 @ params["w3"].T + params["b3"])[:, 0].astype(np.float32)


def fit_monotone_evidence_head(
    base_logits_tr: np.ndarray,
    ev_tr: np.ndarray,
    y_tr: np.ndarray,
    ev_cap: float = 2.6,
    neg_weight: float = 2.5,
    steps: int = 400,
    lr: float = 0.12,
) -> np.ndarray:
    """Fit strictly non-negative monotone evidence weights `ev_w >= 0` with fixed `base_logits`.
    Focuses on non-saturated examples (`|base_logit| <= 6.0`) so timing/context learn clean rescue weights.
    """
    w = np.array([1.0, 0.35, 0.30, 0.25, 0.20, 0.70, 0.90, 0.55], dtype=np.float32)
    mask = np.abs(base_logits_tr) <= 6.5
    if int(mask.sum()) >= 200:
        bl = base_logits_tr[mask]
        ev = ev_tr[mask]
        y = y_tr[mask]
    else:
        bl, ev, y = base_logits_tr, ev_tr, y_tr
    wn = np.where(y < 0.5, neg_weight, 1.0).astype(np.float32)
    n = len(y)
    for _ in range(steps):
        raw_bonus = ev @ w
        bonus = np.minimum(ev_cap, raw_bonus)
        logits = bl + bonus
        probs = _sigmoid(logits)
        active = (raw_bonus < ev_cap).astype(np.float32)
        dlog = (probs - y) * wn * active / n
        grad = ev.T @ dlog + 0.005 * w
        w = np.clip(w - lr * grad, 0.0, 2.2)
    return w.astype(np.float32)


def build_feature_row(
    typed: str,
    layout: str,
    idx: SkipBigramIndex,
    char_lm: NeuralCharLM,
    cur_zipf: float,
    expected_target: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, str, AlignResult, Optional[str], Optional[AlignResult], bool]]:
    cands = idx.retrieve(typed, top_k=16)
    if not cands:
        return None
    aligned = []
    for w, z in cands:
        al = keyboard_align(typed, w, layout)
        aligned.append((rank_score(z, al), w, z, al))
    aligned.sort(key=lambda x: x[0], reverse=True)
    c1, z1, al1 = aligned[0][1], aligned[0][2], aligned[0][3]
    max_cost = 4.6 if len(typed) >= 9 else 3.6
    max_dl = 6 if len(typed) >= 9 else 4
    if al1.cost > max_cost or al1.dl_ops > max_dl:
        return None
    if len(aligned) > 1:
        c2, z2, al2 = aligned[1][1], aligned[1][2], aligned[1][3]
    else:
        c2, z2, al2 = None, 0.0, None
    close_cands = sum(1 for _, _, _, al in aligned[1:] if al.cost <= al1.cost + 0.85)
    feats = extract_features_32(
        typed, layout, c1, z1, al1, c2, z2, al2, close_cands, cur_zipf, char_lm, idx.word_to_zipf
    )
    matched = (c1 == expected_target) if expected_target is not None else False
    return feats, c1, al1, c2, al2, matched


def train_for_layout(
    layout: str,
    models_dir: Path,
    save_dir: Optional[Path] = None,
    keep_base_from: Optional[Path] = None,
    n_pos: int = 16000,
    seed: int = 42,
) -> None:
    t0 = time.monotonic()
    lang = "en" if layout == "us" else "he"
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    target_dir = save_dir or models_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{layout}] Loading WordFreq, CharLM, ContextLM from {models_dir}...", flush=True)
    wf = WordFreqTable.load(models_dir / f"wordfreq_{lang}.bin.gz", lang)
    char_lm = NeuralCharLM(models_dir / f"char_lm_{lang}.npz")
    ctx_lm = ContextGRULM(models_dir / f"ctx_lm_{lang}.npz")
    idx = SkipBigramIndex(layout, wf)
    adj_map = _build_adj_map(layout)
    valid_chars = set(ALPHABET_CHARS[layout])
    generic_ctxs = _EN_GENERIC_CONTEXTS if layout == "us" else _HE_GENERIC_CONTEXTS
    print(f"[{layout}] Index built: {len(idx.words):,} words ({time.monotonic() - t0:.1f}s)", flush=True)

    # 1) Generate synthetic physical typos (1..4 edits len<=8, up to 6 edits len>=9)
    pool_words: List[str] = []
    pool_wts: List[float] = []
    for w, z in zip(idx.words, idx.zipfs):
        if len(w) >= 4 and z >= 2.6:
            pool_words.append(w)
            pool_wts.append((10.0 ** (z - 9.0)) ** 0.45)
    pool_probs = np.array(pool_wts, dtype=np.float64)
    pool_probs /= pool_probs.sum()

    # Store (feats32, typed, c1, al1, c2, al2) for Stage 2 evidence synthesis too
    pos_rows = []
    ambig_rows = []
    seen_typos: Set[str] = set()
    attempts = 0
    while len(pos_rows) < n_pos and attempts < n_pos * 5:
        batch = np_rng.choice(len(pool_words), size=2000, p=pool_probs)
        for bi in batch:
            attempts += 1
            w = pool_words[int(bi)]
            typ = simulate_physical_typo(w, layout, adj_map, rng)
            if typ == w or len(typ) < 4 or typ in seen_typos or wf.zipf(typ) > 0.0:
                continue
            seen_typos.add(typ)
            row = build_feature_row(typ, layout, idx, char_lm, 0.0, expected_target=w)
            if row is None:
                continue
            feats, c1, al1, c2, al2, matched = row
            if matched:
                pos_rows.append((feats, typ, c1, al1, c2, al2))
                if len(pos_rows) >= n_pos:
                    break
            elif len(ambig_rows) < n_pos // 2:
                ambig_rows.append((feats, typ, c1, al1, c2, al2))
    print(f"[{layout}] Positives={len(pos_rows):,}, Ambiguous negs={len(ambig_rows):,} ({time.monotonic() - t0:.1f}s)", flush=True)

    # 2) Diverse general hard negatives (NEVER from reports.jsonl or tests/zero_fp_corpus.rs!)
    dict_oov, code_oov, foreign_oov = collect_general_negatives(layout, wf)
    rng.shuffle(dict_oov)
    rng.shuffle(foreign_oov)

    def featurize_words(word_list: Sequence[str], mask_zipf: bool = True) -> List[Tuple]:
        out = []
        for w in word_list:
            z = 0.0 if mask_zipf else wf.zipf(w)
            row = build_feature_row(w, layout, idx, char_lm, z)
            if row is not None:
                feats, c1, al1, c2, al2, _ = row
                out.append((feats, w, c1, al1, c2, al2))
        return out

    dict_rows = featurize_words(dict_oov[:8_000], mask_zipf=True)
    foreign_rows = featurize_words(foreign_oov[:3_500], mask_zipf=True)

    clean_real_pool = [w for w, z in zip(idx.words, idx.zipfs) if 4 <= len(w) <= 18 and 2.7 <= z <= 3.6]
    rng.shuffle(clean_real_pool)
    rare_masked_words = [
        w for w in clean_real_pool[:5500]
        if best_missing_space_split_zipf(w, idx.word_to_zipf) < 3.3 and not is_valid_morph_form(w, layout, idx.word_to_zipf)
    ]
    rare_rows = featurize_words(rare_masked_words, mask_zipf=True)

    real_sample = rng.sample([w for w in idx.words if len(w) >= 4], min(4500, len(idx.words)))
    real_rows = featurize_words(real_sample, mask_zipf=False)

    # Morph & tech compounds
    stems = [w for w, z in zip(idx.words, idx.zipfs) if 4 <= len(w) <= 10 and z >= 2.8]
    rng.shuffle(stems)
    morph_set: Set[str] = set()
    if layout == "us":
        for st in stems[:4000]:
            for pre in rng.sample(EN_MORPH_PREFIXES, 2):
                cand = pre + st
                if wf.zipf(cand) == 0.0:
                    morph_set.add(cand)
            for suf in rng.sample(EN_MORPH_SUFFIXES, 2):
                cand = st + suf
                if wf.zipf(cand) == 0.0:
                    morph_set.add(cand)
            for ts in rng.sample(EN_TECH_SUFFIXES, 1):
                cand = st + ts
                if wf.zipf(cand) == 0.0:
                    morph_set.add(cand)
    else:
        for st in stems[:5500]:
            for pre in rng.sample(HE_PROCLITICS, 3):
                cand = pre + st
                if wf.zipf(cand) == 0.0:
                    morph_set.add(cand)
    morph_list = list(morph_set)
    rng.shuffle(morph_list)
    morph_rows = featurize_words(morph_list[:6000], mask_zipf=True)

    # Missing-space compounds
    common_halves = [w for w, z in zip(idx.words, idx.zipfs) if 2 <= len(w) <= 6 and z >= 3.8]
    split_words: List[str] = []
    for _ in range(6000):
        joined = rng.choice(common_halves) + rng.choice(common_halves)
        if 4 <= len(joined) <= 14 and wf.zipf(joined) == 0.0:
            split_words.append(joined)
    split_rows = featurize_words(split_words, mask_zipf=True)

    # Proper prefixes
    long_valid = [w for w, z in zip(idx.words, idx.zipfs) if len(w) >= 6 and z >= 2.8]
    rng.shuffle(long_valid)
    pfx_set: Set[str] = set()
    for w in long_valid[:5500]:
        p = w[: rng.randint(4, len(w) - 1)]
        if wf.zipf(p) == 0.0:
            pfx_set.add(p)
    prefix_rows = featurize_words(list(pfx_set)[:4500], mask_zipf=True)

    # Code IDs + C/POSIX single-letter prefixed tokens
    code_list = list(code_oov)
    if layout == "us":
        for st in stems[:2000]:
            if 4 <= len(st) <= 7:
                cand = rng.choice("acdfgkmpqrsvxeijuz") + st
                if wf.zipf(cand) == 0.0:
                    code_list.append(cand)
    code_rows = featurize_words(code_list, mask_zipf=True)

    # Wrong-layout words
    other_lang = "he" if layout == "us" else "en"
    other_map = IL_TO_US_CHAR if layout == "us" else US_TO_IL_CHAR
    wl_words: List[str] = []
    for ow in wordfreq.top_n_list(other_lang, 5000):
        if 4 <= len(ow) <= 12:
            mapped = "".join(other_map.get(ch, "") for ch in ow)
            if len(mapped) == len(ow) and set(mapped) <= valid_chars and wf.zipf(mapped) == 0.0:
                wl_words.append(mapped)
    wl_rows = featurize_words(wl_words[:3000], mask_zipf=True)

    neg_cats = {
        "dict_oov": dict_rows,
        "foreign_oov": foreign_rows,
        "rare_masked": rare_rows,
        "real_attested": real_rows,
        "morph_oov": morph_rows,
        "missing_space": split_rows,
        "proper_prefix": prefix_rows,
        "code_id": code_rows,
        "wrong_layout": wl_rows,
        "ambig_typo": ambig_rows,
    }
    print(
        f"[{layout}] Negatives built ({time.monotonic() - t0:.1f}s): "
        + ", ".join(f"{k}={len(v)}" for k, v in neg_cats.items()),
        flush=True,
    )

    # 65% train / 35% held-out calibration split per category
    def split_rows(rows: List[Tuple]) -> Tuple[List[Tuple], List[Tuple]]:
        idx_perm = np_rng.permutation(len(rows))
        cut = int(len(rows) * 0.65)
        return [rows[int(i)] for i in idx_perm[:cut]], [rows[int(i)] for i in idx_perm[cut:]]

    pos_tr, pos_ho = split_rows(pos_rows)
    neg_tr_all: List[Tuple] = []
    ho_cats: Dict[str, List[Tuple]] = {"pos_all": pos_ho}
    for cat, rows in neg_cats.items():
        tr_c, ho_c = split_rows(rows)
        neg_tr_all.extend(tr_c)
        ho_cats[f"neg_{cat}"] = ho_c

    X_tr = np.stack([r[0] for r in pos_tr] + [r[0] for r in neg_tr_all], axis=0)
    y_tr = np.concatenate([np.ones(len(pos_tr), dtype=np.float32), np.zeros(len(neg_tr_all), dtype=np.float32)])

    # Stage 1: Train 32-feature Base GELU MLP (pure NumPy!) OR load verified base MLP when `--keep-base-from` is set
    base_npz_path = (keep_base_from / f"typo_mlp_{lang}.npz") if keep_base_from is not None else None
    if base_npz_path is not None and base_npz_path.exists():
        print(f"[{layout}] Stage 1: Loading verified 32-dim base GELU MLP from {base_npz_path}...", flush=True)
        z_base = np.load(base_npz_path, allow_pickle=False)
        params = {k: z_base[k].astype(np.float32) for k in ("feat_mean", "feat_std", "w1", "b1", "w2", "b2", "w3", "b3")}
        base_thr = float(z_base["threshold"][0])
    else:
        print(f"[{layout}] Stage 1: Training 32-dim base GELU MLP (n={len(X_tr):,})...", flush=True)
        params = train_base_mlp_numpy(X_tr, y_tr, neg_weight=1.7, epochs=36, batch_size=512, seed=seed)
        base_thr = None

    # Stage 2: Fit strictly non-negative monotone evidence head (ev_w >= 0) with 45% timing/ctx dropout!
    print(f"[{layout}] Stage 2: Building contextual+timed evidence features & fitting monotone head...", flush=True)

    def build_evidence_batch(rows: List[Tuple], is_pos: bool, dropout_rate: float, sample_limit: int) -> Tuple[np.ndarray, np.ndarray]:
        sub = rows if len(rows) <= sample_limit else rng.sample(rows, sample_limit)
        X32 = np.stack([r[0] for r in sub], axis=0)
        evs = np.zeros((len(sub), EVIDENCE_DIM), dtype=np.float32)
        for k, (_f, typ, c1, al1, c2, al2) in enumerate(sub):
            # Timing (with dropout so untimed path is well-represented; analytical cost discount matches src/typo_model.rs!)
            if rng.random() >= dropout_rate and len(typ) >= 3:
                iki_r, hold_r, cv = sample_biomech_timing(typ, al1, is_typo=is_pos, rng=rng)
            else:
                iki_r, hold_r, cv = None, None, None
            # Context (deconfounded ctx_lp(c1) & ctx_margin with generic prefixes; dropout matches untimed CLI!)
            if rng.random() >= dropout_rate:
                pw = rng.choice(generic_ctxs)
                cands_c = [c1] + ([c2] if c2 is not None else [])
                lps = ctx_lm.score_candidates(pw, cands_c)
                lp1 = lps[0]
                lp2 = lps[1] if len(lps) > 1 else None
            else:
                lp1, lp2 = None, None
            evs[k] = extract_evidence_8(typ, al1, None, iki_r, hold_r, cv, lp1, lp2, al2)
        return X32, evs

    ev_X_pos, ev_pos = build_evidence_batch(pos_tr, is_pos=True, dropout_rate=0.45, sample_limit=4000)
    ev_X_neg, ev_neg = build_evidence_batch(neg_tr_all, is_pos=False, dropout_rate=0.45, sample_limit=6000)
    bl_ev_tr = np.concatenate([eval_base_logits(params, ev_X_pos), eval_base_logits(params, ev_X_neg)])
    ev_mat_tr = np.concatenate([ev_pos, ev_neg], axis=0)
    y_ev_tr = np.concatenate([np.ones(len(ev_pos), dtype=np.float32), np.zeros(len(ev_neg), dtype=np.float32)])

    ev_cap = 2.0
    ev_w = fit_monotone_evidence_head(bl_ev_tr, ev_mat_tr, y_ev_tr, ev_cap=ev_cap, neg_weight=2.5)
    # Ensure context margin (ev[7]) keeps a modest positive floor when deconfounded margin is helpful
    if ev_w[7] < 0.25:
        ev_w[7] = np.float32(0.25)
    print(f"[{layout}] Learned non-negative ev_w={np.round(ev_w, 3).tolist()}, ev_cap={ev_cap:.2f}", flush=True)

    # Stage 3: Strict 0-FP Calibration WITH ACTIVE CONTEXT + HUMAN TIMING on ALL held-out strict negs!
    # Rule (#29): Calibrate threshold with BOTH untimed (ev=0) AND contextual+human-timed (ev>0) negatives!
    strict_zero_cats = ["neg_dict_oov", "neg_real_attested", "neg_code_id", "neg_wrong_layout"]
    all_strict_cats = strict_zero_cats + ["neg_foreign_oov", "neg_proper_prefix", "neg_rare_masked"]

    ho_untimed_logits: Dict[str, np.ndarray] = {}
    ho_active_logits: Dict[str, np.ndarray] = {}
    for cat in ["pos_all"] + all_strict_cats + ["neg_ambig_typo"]:
        rows = ho_cats.get(cat, [])
        if not rows:
            ho_untimed_logits[cat] = np.zeros(0, dtype=np.float32)
            ho_active_logits[cat] = np.zeros(0, dtype=np.float32)
            continue
        X32_all = np.stack([r[0] for r in rows], axis=0)
        bl_all = eval_base_logits(params, X32_all)
        ho_untimed_logits[cat] = bl_all
        # Compute contextual + human-timed active logits (0% dropout = worst-case active evidence!)
        X32_sub, ev_sub = build_evidence_batch(rows, is_pos=(cat == "pos_all"), dropout_rate=0.0, sample_limit=2000)
        bl_sub = eval_base_logits(params, X32_sub)
        bonus_sub = np.minimum(ev_cap, ev_sub @ ev_w)
        ho_active_logits[cat] = bl_sub + bonus_sub

    print(f"[{layout}] Held-out calibration summary (probs):", flush=True)
    for cat in all_strict_cats + ["neg_ambig_typo"]:
        pu = _sigmoid(ho_untimed_logits[cat])
        pa = _sigmoid(ho_active_logits[cat])
        if len(pu) > 0:
            print(
                f"  {cat:18s}: n={len(pu):4d} | untimed p99.9={np.quantile(pu,0.999):.4f} max={pu.max():.4f} | "
                f"ctx+timed p99.9={np.quantile(pa,0.999):.4f} max={pa.max():.4f}",
                flush=True,
            )

    # Pick highest-recall threshold achieving STRICT 0 FP on strict_zero_cats (BOTH untimed AND ctx+timed!)
    # and <= 0.1% on foreign_oov / rare_masked!
    if base_thr is not None:
        chosen_thr = base_thr
        # Verify base_thr achieves 0 FP on dict_oov & real_attested with active ev_bonus; raise only if needed!
        for thr in np.linspace(base_thr, 0.996, 120):
            fp_d = int((_sigmoid(ho_active_logits["neg_dict_oov"]) >= thr).sum())
            fp_r = int((_sigmoid(ho_active_logits["neg_real_attested"]) >= thr).sum())
            fp_c = int((_sigmoid(ho_active_logits["neg_code_id"]) >= thr).sum())
            if fp_d == 0 and fp_r == 0 and fp_c == 0:
                chosen_thr = float(thr)
                break
    else:
        chosen_thr = 0.985
        for thr in np.linspace(0.88, 0.996, 220):
            fp_zero_u = sum(int((_sigmoid(ho_untimed_logits[c]) >= thr).sum()) for c in strict_zero_cats)
            fp_zero_a = sum(int((_sigmoid(ho_active_logits[c]) >= thr).sum()) for c in strict_zero_cats)
            fp_for_a = int((_sigmoid(ho_active_logits["neg_foreign_oov"]) >= thr).sum())
            fp_rare_a = int((_sigmoid(ho_active_logits["neg_rare_masked"]) >= thr).sum())
            max_for = max(1, int(0.001 * len(ho_active_logits["neg_foreign_oov"])))
            max_rare = max(1, int(0.002 * len(ho_active_logits["neg_rare_masked"])))
            if fp_zero_u == 0 and fp_zero_a == 0 and fp_for_a <= max_for and fp_rare_a <= max_rare:
                chosen_thr = float(min(0.992, thr + 0.002))
                break

    rec_u = float((_sigmoid(ho_untimed_logits["pos_all"]) >= chosen_thr).mean())
    rec_a = float((_sigmoid(ho_active_logits["pos_all"]) >= chosen_thr).mean())
    print(
        f"[{layout}] Selected calibrated threshold={chosen_thr:.4f} | "
        f"held-out pos recall: untimed={rec_u*100:.1f}%, ctx+timed={rec_a*100:.1f}%",
        flush=True,
    )

    out_path = target_dir / f"typo_mlp_{lang}.npz"
    np.savez_compressed(
        out_path,
        feat_mean=params["feat_mean"],
        feat_std=params["feat_std"],
        w1=params["w1"],
        b1=params["b1"],
        w2=params["w2"],
        b2=params["b2"],
        w3=params["w3"],
        b3=params["b3"],
        threshold=np.array([chosen_thr], dtype=np.float32),
        ev_w=ev_w,
        ev_cap=np.array([ev_cap], dtype=np.float32),
    )
    print(f"[{layout}] Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "he", "both"], default="both")
    ap.add_argument("--n-pos", type=int, default=16000)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--keep-base-from", type=Path, default=None)
    args = ap.parse_args()

    models_dir = Path(__file__).resolve().parent.parent / "models"
    layouts = ["us", "il"] if args.lang == "both" else (["us"] if args.lang == "en" else ["il"])
    for lay in layouts:
        train_for_layout(
            lay,
            models_dir=models_dir,
            save_dir=args.out_dir,
            keep_base_from=args.keep_base_from,
            n_pos=args.n_pos,
        )


if __name__ == "__main__":
    main()
