"""Deterministic hashing, tokenization, text normalization, and logging helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

WORD_RE = re.compile(r"[a-z0-9]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a concise timestamped format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def stable_hash(text: str, mod: int) -> int:
    """Return a deterministic non-negative integer hash in ``[0, mod)``.

    Python's built-in ``hash`` is salted per process; BLAKE2b guarantees that feature
    hashing is identical across processes and machines.
    """
    if mod <= 0:
        raise ValueError("mod must be positive")
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % mod


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation/symbols, and collapse whitespace.

    Keep Unicode combining marks (category ``M`` such as Thai vowel/tone marks and
    Arabic harakat) attached to their base letters instead of replacing them with
    spaces, which would otherwise split words apart and corrupt BM25/F1/factcheck.
    """
    text = unicodedata.normalize("NFKC", text or "").lower()
    chars = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "N", "M")) or ch.isspace():
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def word_tokens(text: str) -> list[str]:
    """Unicode-aware tokenization: alphanumeric runs plus CJK characters.

    Combining marks stay attached to their preceding base character.
    """
    norm = normalize_text(text)
    tokens: list[str] = []
    buf: list[str] = []
    for ch in norm:
        if "\u4e00" <= ch <= "\u9fff":
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        elif ch.isalnum() or unicodedata.category(ch).startswith("M"):
            buf.append(ch)
        else:
            if buf:
                tokens.append("".join(buf))
                buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    """Extract whitespace-stripped character n-grams across scripts (incl. Thai/I"""
    cleaned = re.sub(r"\s+", " ", normalize_text(text)).strip()
    compact = cleaned.replace(" ", "")
    grams: list[str] = []
    for n in range(n_min, n_max + 1):
        if len(compact) < n:
            continue
        grams.extend(compact[i : i + n] for i in range(len(compact) - n + 1))
    return grams


def char_bigram_dice(a: str, b: str) -> float:
    """Compute character bigram Dice similarity between two strings."""
    sa = re.sub(r"\s+", "", normalize_text(a))
    sb = re.sub(r"\s+", "", normalize_text(b))
    if not sa or not sb:
        return 0.0
    if sa == sb or (len(sa) >= 3 and sa in sb) or (len(sb) >= 3 and sb in sa):
        return 1.0
    ba = {sa[i : i + 2] for i in range(max(1, len(sa) - 1))}
    bb = {sb[i : i + 2] for i in range(max(1, len(sb) - 1))}
    if len(sa) == 1:
        ba = {sa}
    if len(sb) == 1:
        bb = {sb}
    inter = len(ba & bb)
    return 2.0 * inter / (len(ba) + len(bb))


def read_json(path: Path | str) -> Any:
    """Read UTF-8 JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path | str, data: Any, indent: int = 2) -> None:
    """Write UTF-8 JSON to disk, creating parent directories as needed."""

    def _default(obj: Any) -> Any:
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if hasattr(obj, "item"):
            return obj.item()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=indent, default=_default)
