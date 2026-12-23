"""Lexical BM25 and vector retrieval indices for multilingual passage pools."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.utils import word_tokens


def index_tokens(text: str) -> list[str]:
    """Tokenize for BM25 with character trigrams for spaceless scripts (Thai, etc.)."""
    toks = word_tokens(text)
    out: list[str] = []
    for t in toks:
        out.append(t)
        is_non_ascii = any(ord(c) > 127 for c in t)
        if (
            is_non_ascii
            and len(t) >= 4
            and not all("\u4e00" <= c <= "\u9fff" for c in t)
        ):
            out.extend(t[i : i + 3] for i in range(len(t) - 2))
    return out


@dataclass
class Passage:
    """A retrievable passage with stable identifier and language tag."""

    doc_id: str
    text: str
    title: str = ""
    lang: str = "en"
    meta: dict = field(default_factory=dict)


class BM25Index:
    """Standard BM25 probabilistic lexical retrieval index (pure Python/NumPy)."""

    def __init__(
        self, passages: Sequence[Passage], k1: float = 1.5, b: float = 0.75
    ) -> None:
        if not passages:
            raise ValueError("BM25Index requires non-empty passages")
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self.n_docs = len(passages)
        self.doc_tokens: list[Counter] = []
        self.doc_len: list[int] = []
        df: Counter = Counter()
        for p in self.passages:
            c = Counter(index_tokens(p.title + " " + p.text))
            self.doc_tokens.append(c)
            self.doc_len.append(sum(c.values()))
            for tok in c:
                df[tok] += 1
        self.avgdl = sum(self.doc_len) / max(1, self.n_docs)
        self.idf: dict[str, float] = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_query(self, query: str) -> np.ndarray:
        """Return BM25 score vector over all documents."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        q_toks = set(index_tokens(query))
        for i, c in enumerate(self.doc_tokens):
            dl = max(1, self.doc_len[i])
            s = 0.0
            for t in q_toks:
                f = c.get(t, 0)
                if f > 0:
                    idf = self.idf.get(t, 0.0)
                    s += (
                        idf
                        * (f * (self.k1 + 1.0))
                        / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
                    )
            scores[i] = s
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return list of ``(doc_index, score)`` in descending BM25 score order."""
        scores = self.score_query(query)
        order = np.argsort(-scores)[: max(top_k * 4, top_k)]
        out = [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]
        return out[:top_k]


class BaseVectorIndex:
    """Untrained hashed-vector cosine index (lexical semantic baseline without tr"""

    def __init__(
        self, passages: Sequence[Passage], hasher: TextHasher | None = None
    ) -> None:
        self.passages = list(passages)
        self.hasher = hasher or TextHasher(256)
        self.doc_mat = self.hasher.encode_batch([p.text for p in self.passages]).astype(
            np.float64
        )

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return top-K documents by base vector cosine similarity."""
        qv = self.hasher.encode(query).astype(np.float64)
        scores = self.doc_mat @ qv
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order]


class ContrastivePassageIndex:
    """Contrastive semantic index over precomputed document embeddings."""

    def __init__(
        self, passages: Sequence[Passage], encoder: ContrastiveEncoder
    ) -> None:
        self.passages = list(passages)
        self.encoder = encoder
        self.doc_embs: np.ndarray | None = None

    def build(self) -> None:
        """Compute and store normalized document embeddings."""
        self.doc_embs = self.encoder.encode_docs(
            [p.text for p in self.passages]
        ).astype(np.float64)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return top-K documents by contrastive cosine similarity."""
        if self.doc_embs is None:
            self.build()
        assert self.doc_embs is not None
        qv = self.encoder.encode_queries([query])[0].astype(np.float64)
        scores = self.doc_embs @ qv
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order]
