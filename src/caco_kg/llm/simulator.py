"""Pluggable semantic guidance providers (controllable simulator and real LLM)."""

from __future__ import annotations

import logging
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from caco_kg.llm.client import LLMError, OpenAICompatibleClient
from caco_kg.llm.guard import GuardStats, validate_scores_payload
from caco_kg.qa.schema import RELATION_TEXT
from caco_kg.utils import char_bigram_dice

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GuidanceCandidate:
    """One candidate action presented to the guidance module."""

    cid: str
    relation: str
    target_id: str
    target_name: str
    target_type: str


class BaseGuidance(ABC):
    """Interface for node/edge guidance evaluators.

    Implementations only return numeric evaluation scores in ``[0, 1]`` for candidate
    action IDs; they never return a final answer entity directly.
    """

    def __init__(self) -> None:
        self.guard_stats = GuardStats()
        self.query_calls: dict[str, int] = {}
        self._score_cache: dict[tuple[str, str, str, str, int], float] = {}

    @abstractmethod
    def score_batch(
        self,
        qid: str,
        question_text: str,
        answer_type: str,
        depth: int,
        max_hop: int,
        candidates: list[GuidanceCandidate],
        seed: int = 0,
    ) -> dict[str, float]:
        """Score a list of candidates in ``[0, 1]``."""

    def score_one(
        self,
        qid: str,
        question_text: str,
        answer_type: str,
        depth: int,
        max_hop: int,
        current_node_id: str,
        relation: str,
        target_id: str,
        target_name: str,
        target_type: str,
        seed: int = 0,
    ) -> float:
        """Score one candidate with consistent caching per (query, hop-edge, depth)."""
        key = (qid, current_node_id, relation, target_id, depth)
        if key in self._score_cache:
            return self._score_cache[key]
        vals = self.score_batch(
            qid,
            question_text,
            answer_type,
            depth,
            max_hop,
            [GuidanceCandidate("c0", relation, target_id, target_name, target_type)],
            seed=seed,
        )
        val = vals.get("c0", 0.5)
        self._score_cache[key] = val
        return val

    max_calls_per_query: int = 24


def semantic_base_score(
    question_text: str,
    relation: str,
    target_name: str,
    target_type: str,
    answer_type: str,
    remaining_hops: int,
) -> float:
    """Deterministic lexical/structural prior in ``[0, 1]`` used by the simulator."""
    rel_text = RELATION_TEXT.get(relation, relation)
    rel_sim = char_bigram_dice(question_text, rel_text)
    name_sim = char_bigram_dice(question_text, target_name)
    type_bonus = 1.0 if target_type == answer_type and remaining_hops == 1 else 0.0
    raw = 1.8 * rel_sim + 0.8 * name_sim + 0.6 * type_bonus
    return min(1.0, max(0.0, raw / 2.2))


class SimulatedGuidance(BaseGuidance):
    """Controllable hallucination simulator for reproducible multi-level stress tests.

    With probability ``hallucination_rate`` a candidate's semantic score is flipped to
    ``1 - s`` ("confidently pointing in the opposite direction"), matching the failure
    mode documented in prior classroom experiments; Gaussian jitter adds natural noise.
    All random draws use a seeded generator local to ``(qid, edge, depth)``.
    """

    def __init__(
        self,
        hallucination_rate: float = 0.0,
        noise_std: float = 0.15,
        max_calls_per_query: int = 24,
    ) -> None:
        super().__init__()
        if not 0.0 <= hallucination_rate <= 1.0:
            raise ValueError("hallucination_rate must be in [0, 1]")
        self.hallucination_rate = hallucination_rate
        self.noise_std = noise_std
        self.max_calls_per_query = max_calls_per_query
        self.flip_count = 0
        self.sample_count = 0

    def score_batch(
        self,
        qid: str,
        question_text: str,
        answer_type: str,
        depth: int,
        max_hop: int,
        candidates: list[GuidanceCandidate],
        seed: int = 0,
    ) -> dict[str, float]:
        self.guard_stats.requests += len(candidates)
        out: dict[str, float] = {}
        for c in candidates:
            local_seed = (
                seed * 1_000_003
                + (hash_stable_int(qid)) * 97
                + depth * 7919
                + hash_stable_int(c.relation + "|" + c.target_id)
            ) % (2**31 - 1)
            rng = random.Random(local_seed)
            s0 = semantic_base_score(
                question_text,
                c.relation,
                c.target_name,
                c.target_type,
                answer_type,
                max(0, max_hop - depth),
            )
            self.sample_count += 1
            if rng.random() < self.hallucination_rate:
                s0 = 1.0 - s0
                self.flip_count += 1
            noisy = s0 + rng.gauss(0.0, self.noise_std)
            out[c.cid] = min(1.0, max(0.0, noisy))
        return out


def hash_stable_int(text: str) -> int:
    """Small deterministic integer hash."""
    from caco_kg.utils import stable_hash

    return stable_hash(text, 1_000_000_007)


class RealLLMGuidance(BaseGuidance):
    """Real OpenAI-compatible LLM node-scoring guidance with strict guardrails.

    To keep calls and costs bounded, candidates in each batch are capped by
    ``max_candidates_per_call`` (candidates beyond the cap are scored by the caller or
    receive neutral score 0.5) and per-query call count is capped by
    ``max_calls_per_query``.
    """

    def __init__(
        self,
        client: OpenAICompatibleClient,
        max_candidates_per_call: int = 8,
        max_calls_per_query: int = 4,
        language: str = "en",
    ) -> None:
        super().__init__()
        self.client = client
        self.max_candidates_per_call = max_candidates_per_call
        self.max_calls_per_query = max_calls_per_query
        self.language = language

    def score_batch(
        self,
        qid: str,
        question_text: str,
        answer_type: str,
        depth: int,
        max_hop: int,
        candidates: list[GuidanceCandidate],
        seed: int = 0,
    ) -> dict[str, float]:
        if not candidates:
            return {}
        sliced = candidates[: self.max_candidates_per_call]
        cids = [c.cid for c in sliced]
        lines = [
            f"- {c.cid}: relation={c.relation} ({RELATION_TEXT.get(c.relation, '')}), "
            f"target_type={c.target_type}, target_label={c.target_name}"
            for c in sliced
        ]
        system_prompt = (
            "You are a heuristic evaluator inside a knowledge-graph search tree. "
            "Assign a usefulness score in [0,1] to each candidate next step. "
            "Never output a final answer entity, explanation, or reasoning. "
            "Return ONLY a strict JSON object of the exact form "
            '{"scores":{"c0":0.5,"c1":0.7}} with numeric values between 0 and 1.'
        )
        user_prompt = (
            f"Question: {question_text}\n"
            f"Target answer entity type: {answer_type}\n"
            f"Current hop depth: {depth}, max allowed hops: {max_hop}, "
            f"remaining hops after this step: {max(0, max_hop - depth - 1)}\n"
            "Candidate next steps:\n" + "\n".join(lines)
        )
        try:
            raw, _ = self.client.complete_raw(
                system_prompt, user_prompt, max_tokens=160
            )
        except LLMError as exc:
            logger.warning("LLM guidance HTTP/budget failure: %s", exc)
            self.guard_stats.requests += 1
            self.guard_stats.http_failures += 1
            return {cid: 0.5 for cid in cids}

        parsed = validate_scores_payload(raw, cids, self.guard_stats)
        if parsed is None:
            return {cid: 0.5 for cid in cids}
        for cid in cids:
            if cid not in parsed:
                parsed[cid] = 0.5
        return {cid: parsed[cid] for cid in cids}


def guidance_stats_dict(provider: BaseGuidance) -> dict[str, Any]:
    """Summarize guidance guard statistics."""
    d = provider.guard_stats.to_dict()
    d["cache_entries"] = len(provider._score_cache)
    if isinstance(provider, SimulatedGuidance):
        d["sim_flip_rate_observed"] = (
            provider.flip_count / provider.sample_count
            if provider.sample_count
            else 0.0
        )
    return d


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid helper."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    e = math.exp(max(x, -60.0))
    return e / (1.0 + e)
