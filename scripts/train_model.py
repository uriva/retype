"""Train lightweight PyTorch Character-level GRU Language Models for English, Hebrew, and Russian
from real multilingual corpus distributions (wordfreq), and export to compact NumPy .npz files
for sub-millisecond CPU inference without PyTorch runtime overhead."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wordfreq

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

US_CHARS = (
    "`~1!2@3#4$5%6^7&8*9(0)-_=+"
    "qwertyuiopQWERTYUIOP[{]}"
    "asdfghjklASDFGHJKL;:'\"\\|"
    "zxcvbnmZXCVBNM,<.>/? "
)
HE_CHARS = "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
RU_CHARS = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ№"


def build_vocab(lang: str) -> Tuple[List[str], Dict[str, int]]:
    chars = set(US_CHARS)
    if lang == "ru":
        chars.update(RU_CHARS)
    else:
        chars.update(HE_CHARS)
    chars.discard(" ")
    vocab = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + sorted(chars)
    char_to_idx = {ch: i for i, ch in enumerate(vocab)}
    return vocab, char_to_idx


class CharGRULM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 48, hidden_dim: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(x))
        return self.head(h)


def load_corpus_distribution(lang: str, max_words: int = 90000) -> Tuple[List[str], np.ndarray]:
    """Load real corpus words & sampling probabilities from wordfreq."""
    raw_words = wordfreq.top_n_list(lang, max_words)
    words: List[str] = []
    weights: List[float] = []

    for w in raw_words:
        if len(w) < 1 or len(w) > 24:
            continue
        # Keep words whose characters match the target language's script (plus normal apostrophe/hyphen)
        if lang == "en":
            if not all(("a" <= c <= "z") or c in ("'", "-") for c in w):
                continue
        elif lang == "he":
            if not all(("\u05d0" <= c <= "\u05ea") or c in ("'", '"', "-") for c in w):
                continue
        elif lang == "ru":
            if not all(("\u0430" <= c <= "\u044f") or c in ("\u0451", "-") for c in w):
                continue
        freq = wordfreq.word_frequency(w, lang)
        if freq <= 0:
            continue
        words.append(w)
        # Power-law smoothing (0.55) balances high-frequency words with broad morphological coverage
        weights.append(freq ** 0.55)

    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()
    return words, probs


def sample_batch(
    words: List[str],
    probs: np.ndarray,
    char_to_idx: Dict[str, int],
    lang: str,
    batch_size: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    indices = rng.choice(len(words), size=batch_size, p=probs)
    seqs: List[List[int]] = []
    max_len = 0

    for idx in indices:
        w = words[idx]
        r = random.random()
        # Natural capitalization in English and Russian (Hebrew has no uppercase)
        if lang in ("en", "ru") and r < 0.14 and len(w) >= 1 and w[0].isalpha():
            w = w[0].upper() + w[1:]
        # Natural trailing punctuation
        r2 = random.random()
        if r2 < 0.08:
            w = w + random.choice([".", ",", "!", "?", ":", ";"])
        elif r2 < 0.10:
            w = '"' + w + '"'
        elif r2 < 0.115:
            w = "(" + w + ")"

        ids = [BOS_IDX] + [char_to_idx.get(c, UNK_IDX) for c in w] + [EOS_IDX]
        seqs.append(ids)
        if len(ids) > max_len:
            max_len = len(ids)

    x = torch.full((batch_size, max_len - 1), PAD_IDX, dtype=torch.long)
    y = torch.full((batch_size, max_len - 1), PAD_IDX, dtype=torch.long)
    for i, ids in enumerate(seqs):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1], dtype=torch.long)
        y[i, :n] = torch.tensor(ids[1:], dtype=torch.long)
    return x, y


def export_npz(model: CharGRULM, vocab: List[str], out_path: Path) -> None:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez_compressed(
        out_path,
        vocab=np.array(vocab),
        emb_weight=sd["emb.weight"],
        gru_weight_ih=sd["gru.weight_ih_l0"],
        gru_weight_hh=sd["gru.weight_hh_l0"],
        gru_bias_ih=sd["gru.bias_ih_l0"],
        gru_bias_hh=sd["gru.bias_hh_l0"],
        head_weight=sd["head.weight"],
        head_bias=sd["head.bias"],
    )


def train_language(
    lang: str,
    out_dir: Path,
    steps: int = 1800,
    batch_size: int = 256,
    emb_dim: int = 48,
    hidden_dim: int = 128,
) -> None:
    t0 = time.monotonic()
    vocab, char_to_idx = build_vocab(lang)
    max_words = 120_000 if lang == "ru" else 90_000
    words, probs = load_corpus_distribution(lang, max_words=max_words)
    print(f"[{lang}] Loaded {len(words)} corpus words (vocab={len(vocab)})", flush=True)

    # Single-threaded CPU avoids OpenMP synchronization overhead on small (128-dim) GRUs.
    torch.set_num_threads(1)
    seed = {"en": 42, "he": 43, "ru": 44}.get(lang, 45)
    torch.manual_seed(seed)
    random.seed(seed)
    model = CharGRULM(len(vocab), emb_dim=emb_dim, hidden_dim=hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    rng = np.random.default_rng(seed)

    model.train()
    running_loss = 0.0
    for step in range(1, steps + 1):
        x, y = sample_batch(words, probs, char_to_idx, lang, batch_size, rng)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=PAD_IDX)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        running_loss += float(loss.item())

        if step % 300 == 0 or step == steps:
            avg = running_loss / 300 if step % 300 == 0 else running_loss / (step % 300)
            running_loss = 0.0
            print(f"[{lang}] step {step:4d}/{steps} | loss={avg:.4f} | elapsed={time.monotonic()-t0:.1f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"char_lm_{lang}.npz"
    export_npz(model, vocab, out_path)
    size_kb = out_path.stat().st_size / 1024
    print(f"[{lang}] Exported {out_path} ({size_kb:.1f} KB) in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    models_dir = Path(__file__).resolve().parent.parent / "models"
    langs = sys.argv[1:] or ["en", "he", "ru"]
    for lang in langs:
        train_language(lang, models_dir, steps=1800)


if __name__ == "__main__":
    main()
