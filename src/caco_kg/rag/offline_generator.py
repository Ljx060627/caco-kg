"""Offline controlled simulator of an LLM text generator for reproducible RAG studies.

This client implements the exact ``complete_raw`` interface of
``OpenAICompatibleClient``
so ``RAGPipeline`` runs its real retrieval, re-ranking, fact-consistency verification,
hallucination-warning revision, and abstention logic without any paid network API.

The simulator models two failure modes documented in classroom Report 5:
1. Parametric-memory intrusion (unfaithful fabrication): the draft mixes in a phrase
   recalled from pretraining-like memory (training split only) that is *absent* from the
   retrieved evidence. A fact-consistency checker can catch this because the phrase is
   unsupported by the evidence.
2. Faithful extraction from wrong or noisy passages: the draft copies a span that *is*
   present in retrieved passages. This is faithful to the evidence (passes lexical
   support checks) yet factually wrong if retrieval surfaced the wrong document; only
   better retrieval/re-ranking (or selective abstention) can reduce this layer.

All parameters are explicit constructor arguments and all random draws are deterministic
per ``(seed, question)`` so comparisons across methods are paired and reproducible.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Sequence
from typing import Any

from caco_kg.utils import char_bigram_dice, normalize_text

# Default stopwords/interrogatives excluded from answer-span candidates (not answers).
STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "by",
        "for",
        "with",
        "as",
        "it",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "his",
        "her",
        "its",
        "they",
        "their",
        "from",
        "which",
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "there",
        "also",
        "first",
        "one",
    }
)

QUESTION_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "who",
        "where",
        "when",
        "which",
        "why",
        "how",
        "many",
        "much",
        "name",
        "give",
        "list",
        "does",
        "did",
        "do",
        "is",
        "are",
        "was",
        "were",
        "the",
        "of",
        "in",
    }
)

_CJK_SPLIT_RE = re.compile(
    r"[^一-鿿]+|[的了是在于和与为对从到及或都被把让向给比但而并其]"
)
_LATIN_PHRASE_RE = re.compile(
    r"[A-Za-zÀ-ỹ][\wÀ-ỹ.'’\-]{1,30}(?:\s+[A-Za-zÀ-ỹ][\wÀ-ỹ.'’\-]{1,30}){0,4}"
)
_ARABIC_RE = re.compile(r"[؀-ۿ]{2,}(?:\s+[؀-ۿ]{2,}){0,3}")
_THAI_RE = re.compile(r"[฀-๿]{3,20}")
_NUM_RE = re.compile(
    r"\d{1,4}(?:[.,/-]\d{1,2}){0,2}(?:\s*(?:%|million|billion|percent))?"
)
_QUOTED_RE = re.compile(r"《[^》]{1,30}》|“[^”]{1,30}”|\"[^\"]{1,40}\"|«[^»]{1,40}»")
_SENT_SPLIT_RE = re.compile(r"[。！？!?.\n]+")


def _norm_short(s: str) -> str:
    return normalize_text(s).strip()


def extract_candidate_spans(passage: str) -> list[str]:
    """Extract plausible short answer phrase candidates from a reference passage."""
    cands: list[str] = []
    for m in _QUOTED_RE.finditer(passage):
        raw = m.group(0).strip('《》“”"«» ')
        if len(raw) >= 1:
            cands.append(raw)
    for pat in (_NUM_RE, _ARABIC_RE, _THAI_RE, _LATIN_PHRASE_RE):
        for m in pat.finditer(passage):
            s = m.group(0).strip(" ,.;:()[]")
            if s and s.lower() not in STOPWORDS:
                cands.append(s)
    # CJK chunks split on grammatical particles (yields concise noun phrases)
    for sent in _SENT_SPLIT_RE.split(passage):
        for chunk in _CJK_SPLIT_RE.split(sent):
            ch = chunk.strip()
            if 2 <= len(ch) <= 10:
                cands.append(ch)
            elif len(ch) > 10:
                # Add windowed shorter noun-phrase candidates for long CJK runs
                cands.append(ch[:6])
                cands.append(ch[-6:])
                for k in range(0, len(ch) - 2, 4):
                    cands.append(ch[k : k + 4])
    # Deduplicate preserving order; drop pure stopwords and over-long strings
    seen: set[str] = set()
    out: list[str] = []
    for c in cands:
        key = _norm_short(c)
        if not key or key in seen:
            continue
        if key.lower() in STOPWORDS:
            continue
        if len(key) > 40:
            continue
        seen.add(key)
        out.append(c.strip())
    return out


class OfflineSimulatedLLMClient:
    """Deterministic offline stand-in for an LLM chat-completions client.

    Args:
        memory_pairs: ``(question, answer)`` pairs from the *training* split used to
            simulate parametric memory. Never pass test answers here.
        distractor_pool: Candidate strings from *training* passages used to simulate
            parametric hallucinations. Never pass test gold answers here.
        draft_fabrication_prob: Probability that an evidence-grounded draft injects an
            unfaithful parametric-memory phrase absent from the evidence (default 0.32).
        closedbook_guess_prob: Probability that closed-book mode guesses from memory or
            distractors instead of abstaining when memory similarity is low (default
            0.65).
        closedbook_slip_prob: Probability that a confident-looking memory match is
            mis-associated (returns a competing memory entry instead, default 0.35).
        rev_distractor_prob: Residual probability during strict revision that the second
            candidate span is chosen instead of the best grounded span (default 0.10).
        seed: Base random seed; per-query RNG is derived via SHA-256 of ``(seed,
        question)``.
    """

    def __init__(
        self,
        memory_pairs: Sequence[tuple[str, str]] = (),
        distractor_pool: Sequence[str] = (),
        draft_fabrication_prob: float = 0.32,
        closedbook_guess_prob: float = 0.65,
        closedbook_slip_prob: float = 0.35,
        rev_distractor_prob: float = 0.10,
        seed: int = 2026,
    ) -> None:
        for name, val in (
            ("draft_fabrication_prob", draft_fabrication_prob),
            ("closedbook_guess_prob", closedbook_guess_prob),
            ("closedbook_slip_prob", closedbook_slip_prob),
            ("rev_distractor_prob", rev_distractor_prob),
        ):
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")
        self.memory_pairs = list(memory_pairs)
        self.distractor_pool = [d for d in distractor_pool if d.strip()]
        self.draft_fabrication_prob = float(draft_fabrication_prob)
        self.closedbook_guess_prob = float(closedbook_guess_prob)
        self.closedbook_slip_prob = float(closedbook_slip_prob)
        self.rev_distractor_prob = float(rev_distractor_prob)
        self.seed = int(seed)

    def _rng_for(self, question: str, salt: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}|{salt}|{question}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def config_dict(self) -> dict[str, Any]:
        """Return public parameters for experiment metadata and reproducibility."""
        return {
            "backend": "OfflineSimulatedLLMClient (no network API calls)",
            "n_memory_pairs": len(self.memory_pairs),
            "n_distractor_pool": len(self.distractor_pool),
            "draft_fabrication_prob": self.draft_fabrication_prob,
            "closedbook_guess_prob": self.closedbook_guess_prob,
            "closedbook_slip_prob": self.closedbook_slip_prob,
            "rev_distractor_prob": self.rev_distractor_prob,
            "seed": self.seed,
        }

    def _closed_book_answer(self, question: str) -> str:
        rng = self._rng_for(question, "closed_book")
        scored: list[tuple[float, str]] = []
        for mq, ma in self.memory_pairs:
            sim = char_bigram_dice(question, mq)
            if sim > 0.1:
                scored.append((sim, ma))
        scored.sort(key=lambda x: -x[0])
        if scored and scored[0][0] >= 0.45:
            if rng.random() < self.closedbook_slip_prob and len(scored) >= 2:
                alt = scored[rng.randint(1, min(len(scored) - 1, 5))][1]
                return alt
            return scored[0][1]
        if rng.random() < self.closedbook_guess_prob and self.distractor_pool:
            return rng.choice(self.distractor_pool)
        return "UNKNOWN"

    @staticmethod
    def _score_spans_in_passages(
        question: str, passages: Sequence[str], exclude_norm: set[str] | None = None
    ) -> list[tuple[float, str]]:
        q_norm = _norm_short(question)
        # Non-interrogative content words/characters of the question
        q_chars = {ch for ch in q_norm if ch.strip() and ch.isalnum()}
        q_words = {
            w
            for w in re.findall(r"[a-zA-Z]{3,}", q_norm.lower())
            if w not in QUESTION_WORDS
        }
        exclude_norm = exclude_norm or set()
        best_for_span: dict[str, tuple[float, str]] = {}

        for p_idx, ptext in enumerate(passages):
            sents = [s.strip() for s in _SENT_SPLIT_RE.split(ptext) if s.strip()]
            if not sents:
                sents = [ptext]
            sent_overlaps: list[tuple[int, float]] = []
            for si, s in enumerate(sents):
                s_low = s.lower()
                s_norm = _norm_short(s)
                w_hit = sum(1 for w in q_words if w in s_low)
                c_hit = sum(1 for ch in q_chars if ch in s_norm) / max(1, len(q_chars))
                sent_overlaps.append((si, w_hit + 2.0 * c_hit))
            sent_overlaps.sort(key=lambda x: -x[1])
            top_sent_ids = {si for si, ov in sent_overlaps[:3] if ov > 0}
            if not top_sent_ids:
                top_sent_ids = {0}

            for sent_id in top_sent_ids:
                stext = sents[sent_id]
                ov = dict(sent_overlaps)[sent_id]
                for span in extract_candidate_spans(stext):
                    snorm = _norm_short(span)
                    if not snorm or len(snorm) < 1:
                        continue
                    score = 0.6 * ov
                    # Answers are usually not already stated verbatim inside the
                    # question
                    if snorm in q_norm and len(snorm) >= 2:
                        score -= 3.5
                    else:
                        score += 2.4
                    # Proper-noun / quoted / numeric cues
                    if (
                        span[0].isupper()
                        or span[0].isdigit()
                        or any("\u4e00" <= c <= "\u9fff" for c in span)
                    ):
                        score += 0.8
                    # Concise span preference
                    score -= 0.06 * len(span)
                    # Passage priority (earlier passages scored higher by
                    # retriever/reranker)
                    score /= 1.0 + 0.12 * p_idx
                    if snorm in exclude_norm:
                        score *= 0.05
                    prev = best_for_span.get(snorm)
                    if prev is None or score > prev[0]:
                        best_for_span[snorm] = (score, span)

        ranked = sorted(best_for_span.values(), key=lambda x: (-x[0], x[1]))
        return ranked

    def _evidence_answer(self, question: str, user_prompt: str) -> str:
        passages = re.findall(
            r"\[Passage \d+\]\n(.*?)(?=\n\n\[Passage|\Z)", user_prompt, flags=re.S
        )
        if not passages:
            return "UNKNOWN"
        is_rev = "HALLUCINATION WARNING" in user_prompt
        prev_draft = ""
        if is_rev:
            m = re.search(r'previous draft answer\s+"([^"]*)"', user_prompt)
            if m:
                prev_draft = m.group(1)

        exclude = {_norm_short(prev_draft)} if prev_draft else set()
        cands = self._score_spans_in_passages(question, passages, exclude)
        if not cands:
            return "UNKNOWN"

        if is_rev:
            # Grounded revision under explicit instruction: pick top verbatim span,
            # abstain when all candidate spans score weakly relative to question
            # anchors.
            rng = self._rng_for(question, "rev")
            if cands[0][0] < 1.2:
                return "UNKNOWN"
            if len(cands) >= 2 and rng.random() < self.rev_distractor_prob:
                return cands[1][1]
            return cands[0][1]

        # Initial draft: mix of evidence-grounded span and parametric fabrication slip
        rng = self._rng_for(question, "draft")
        if rng.random() < self.draft_fabrication_prob and self.distractor_pool:
            ref_norm = _norm_short(" ".join(passages))
            # Pick a training-memory distractor NOT already present verbatim in evidence
            for _ in range(12):
                fab = rng.choice(self.distractor_pool)
                if _norm_short(fab) not in ref_norm:
                    return fab
        return cands[0][1]

    def complete_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        force_no_cache: bool = False,
    ) -> tuple[str, bool]:
        """Return ``(json_answer_string, from_cache_flag)`` like the HTTP client."""
        _ = (max_tokens, force_no_cache)
        m = re.search(r"Question:\s*(.+)", user_prompt)
        question = m.group(1).strip() if m else user_prompt.strip()
        if "Evidence passages:" not in user_prompt:
            ans = self._closed_book_answer(question)
        else:
            ans = self._evidence_answer(question, user_prompt)
        return json.dumps({"answer": ans}, ensure_ascii=False), False

    def stats(self) -> dict[str, Any]:
        """Match stats() shape expected by callers inspecting LLM usage."""
        return {"backend": "offline_simulated", "network_calls": 0}
