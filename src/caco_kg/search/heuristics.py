"""Parameterized heuristic features, scoring, and genetic algorithm optimization."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.llm.simulator import BaseGuidance
from caco_kg.qa.schema import (
    RELATION_END_TYPE,
    RELATION_START_TYPE,
    RELATION_TEXT,
    TRAVERSABLE_RELATIONS,
)
from caco_kg.utils import char_bigram_dice

FEATURE_NAMES: tuple[str, ...] = (
    "f0_type_match",
    "f1_anchor_mask",
    "f2_type_dist",
    "f3_log_degree",
    "f4_surface_anchor",
    "f5_con_intent",
    "f6_lex_rel",
    "f7_llm_score",
    "f8_progress",
)

FEATURE_DIM = len(FEATURE_NAMES)

# Manual heuristic weights (domain-intuition prior: strong anchor-mask and type priors).
MANUAL_WEIGHTS = np.array(
    [0.25, 0.6, 1.4, -0.8, -0.3, 0.5, 0.5, 0.3, 0.4, 0.2],
    dtype=np.float64,
)


class ValuePredictor(Protocol):
    """Protocol for calibrated value models exposing ``predict_proba``."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities in ``[0, 1]``."""


@dataclass
class SearchContext:
    """Per-query context visible to search methods (never exposes gold answers)."""

    kg: KnowledgeGraph
    qid: str
    question_text: str
    start_id: str
    answer_type: str
    max_hop: int
    bridge_text: str | None = None
    linked_bridge_id: str | None = None
    guidance: BaseGuidance | None = None
    guidance_seed: int = 0
    value_predictor: ValuePredictor | None = None
    value_blend_weight: float = 0.4
    con_rel_vectors: dict[str, np.ndarray] = field(default_factory=dict)
    con_query_vec: np.ndarray | None = None
    use_contrastive: bool = True
    use_llm_guidance: bool = True
    gate_llm: bool = False
    gate_beta: float = 6.0
    fixed_llm_lambda: float = 0.0
    heuristic_weights: np.ndarray = field(default_factory=lambda: MANUAL_WEIGHTS.copy())
    max_expansions: int = 120
    max_llm_calls_per_query: int = 24
    llm_calls_made: int = 0
    random_seed: int = 0
    llm_batch_cache: dict[tuple, float] = field(default_factory=dict)
    # Feature cache keyed by (rel, v, depth, mask) — valid as long as query semantics,
    # contrastive/gating flags stay fixed; weights are never read inside feature
    # builder.
    _feat_cache: dict[tuple[str, str, int, int], np.ndarray] = field(
        default_factory=dict,
        repr=False,
    )
    _node_static: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict,
        repr=False,
    )
    _lex_rel_cache: dict[tuple[str, str], float] = field(
        default_factory=dict,
        repr=False,
    )

    def clear_feature_cache(self) -> None:
        """Clear cached features (call if query/gating flags are modified)."""
        self._feat_cache.clear()

    def get_llm_score(
        self,
        rel: str,
        target_id: str,
        target_name: str,
        target_type: str,
        depth: int,
    ) -> float:
        """Fetch (or compute and cache) an LLM score for a candidate action."""
        if not self.use_llm_guidance or self.guidance is None:
            return 0.5
        key = (self.qid, depth, rel, target_id)
        if key in self.llm_batch_cache:
            return self.llm_batch_cache[key]
        if self.llm_calls_made >= self.max_llm_calls_per_query:
            self.llm_batch_cache[key] = 0.5
            return 0.5
        self.llm_calls_made += 1
        val = self.guidance.score_one(
            qid=self.qid,
            question_text=self.question_text,
            answer_type=self.answer_type,
            depth=depth,
            max_hop=self.max_hop,
            current_node_id=self.qid,
            relation=rel,
            target_id=target_id,
            target_name=target_name,
            target_type=target_type,
            seed=self.guidance_seed,
        )
        self.llm_batch_cache[key] = val
        return val


def legal_actions(
    ctx: SearchContext,
    u: str,
    path_nodes: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Legal actions under ontology domain/range constraints and simple-path rule."""
    u_type = ctx.kg.node_type(u)
    out: list[tuple[str, str]] = []
    used = set(path_nodes)
    for rel, v in ctx.kg.out_edges(u):
        if rel not in TRAVERSABLE_RELATIONS or v in used:
            continue
        expected_src = RELATION_START_TYPE.get(rel)
        expected_dst = RELATION_END_TYPE.get(rel)
        if expected_src is not None and u_type != expected_src:
            continue
        if expected_dst is not None and ctx.kg.node_type(v) != expected_dst:
            continue
        out.append((rel, v))
    out.sort(key=lambda rv: (rv[0], rv[1]))
    return out


def build_feature_vector(
    ctx: SearchContext,
    u: str,
    rel: str,
    v: str,
    depth: int,
    mask: int,
) -> np.ndarray:
    """Compute cached 9-dimensional feature vector for action ``(u, rel, v)``."""
    key = (rel, v, depth, 1 if mask else 0)
    cached = ctx._feat_cache.get(key)
    if cached is not None:
        return cached

    kg = ctx.kg
    st = ctx._node_static.get(v)
    if st is None:
        f0 = 1.0 if kg.node_type(v) == ctx.answer_type else 0.0
        dist_map = kg.shortest_dist_to_type(ctx.answer_type, max_depth=ctx.max_hop + 2)
        d_to_type = dist_map.get(v, ctx.max_hop + 2)
        f2 = min(2.0, float(d_to_type) / max(1, ctx.max_hop))
        f3 = math.log1p(kg.out_degree(v)) / 5.0
        f4 = (
            char_bigram_dice(ctx.bridge_text or "", kg.name(v))
            if ctx.bridge_text
            else 0.0
        )
        st = (f0, f2, f3, f4)
        ctx._node_static[v] = st

    f0, f2, f3, f4 = st
    f1 = float(mask) if ctx.bridge_text else 0.0

    if (
        ctx.use_contrastive
        and ctx.con_query_vec is not None
        and rel in ctx.con_rel_vectors
    ):
        cos_sim = float(np.dot(ctx.con_query_vec, ctx.con_rel_vectors[rel]))
        f5 = max(0.0, min(1.0, (cos_sim + 1.0) * 0.5))
    else:
        f5 = 0.5

    lk = (rel, v)
    f6 = ctx._lex_rel_cache.get(lk)
    if f6 is None:
        f6 = char_bigram_dice(
            ctx.question_text,
            RELATION_TEXT.get(rel, rel) + " " + kg.name(v),
        )
        ctx._lex_rel_cache[lk] = f6

    f7_raw = (
        ctx.get_llm_score(rel, v, kg.name(v), kg.node_type(v), depth)
        if ctx.use_llm_guidance
        else 0.5
    )
    f7 = f7_raw
    if ctx.use_llm_guidance and ctx.gate_llm:
        # Disagreement-aware gate: exponential trust decay when LLM score contradicts
        # contrastive and lexical relation evidence beyond a tolerance margin of 0.25.
        e = 0.5 * f5 + 0.5 * f6
        diff = abs(f7_raw - e)
        omega = math.exp(-ctx.gate_beta * max(0.0, diff - 0.25))
        f7 = omega * f7_raw + (1.0 - omega) * e
    f8 = float(depth) / max(1, ctx.max_hop)

    vec = np.array([f0, f1, f2, f3, f4, f5, f6, f7, f8], dtype=np.float64)
    ctx._feat_cache[key] = vec
    return vec


@dataclass
class HeuristicFunction:
    """Parameterized heuristic ``s(n) -> [0,1]`` and remaining-cost estimate ``h("""

    weights: np.ndarray = field(default_factory=lambda: MANUAL_WEIGHTS.copy())
    value_predictor: ValuePredictor | None = None
    value_blend_weight: float = 0.4

    def score_s(self, ctx: SearchContext, feats: np.ndarray) -> float:
        """Compute path desirability score ``s in [0, 1]`` for a candidate state."""
        w = ctx.heuristic_weights
        s_lin = float(w[0] + np.dot(w[1:], feats))
        s_lin = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, s_lin))))
        if ctx.fixed_llm_lambda > 0.0:
            # Naive fixed-ratio soft fusion: (1-lam)*s_base + lam*LLM (no gating)
            llm_s = float(feats[7]) if ctx.use_llm_guidance else 0.5
            lam = ctx.fixed_llm_lambda
            s = (1.0 - lam) * s_lin + lam * llm_s
        elif self.value_predictor is not None and ctx.value_blend_weight > 0:
            p_val = float(self.value_predictor.predict_proba(feats.reshape(1, -1))[0])
            alpha = ctx.value_blend_weight
            s = (1.0 - alpha) * s_lin + alpha * p_val
        else:
            s = s_lin
        return min(1.0, max(0.0, s))

    def h_cost(self, ctx: SearchContext, d: int, feats: np.ndarray) -> float:
        """Remaining-cost heuristic estimate ``h = (L - d) * (1 - s)`` in ``[0, L"""
        s = self.score_s(ctx, feats)
        return (ctx.max_hop - d) * (1.0 - s)


@dataclass
class GeneticHeuristicOptimizer:
    """Genetic algorithm optimizing heuristic weights on validation queries only."""

    pop_size: int = 24
    generations: int = 14
    mutation_prob: float = 0.2
    mutation_scale: float = 0.25
    crossover_prob: float = 0.85
    bound: float = 2.5
    l2_reg: float = 0.01
    tournament_k: int = 3

    def evolve(
        self,
        fitness_fn,
        seed: int = 2026,
        initial: np.ndarray | None = None,
        log_callback=None,
    ) -> tuple[np.ndarray, list[float]]:
        """Run elitist GA and return ``(best_weights, history_best_fitness)``."""
        rng = random.Random(seed)
        dim = FEATURE_DIM + 1
        base = initial if initial is not None else MANUAL_WEIGHTS

        pop: list[np.ndarray] = [np.array(base, dtype=np.float64)]
        for _ in range(self.pop_size - 1):
            noise = np.array([rng.gauss(0.0, 0.35) for _ in range(dim)])
            pop.append(np.clip(base + noise, -self.bound, self.bound))

        best_w = pop[0].copy()
        best_fit = -1e18
        history: list[float] = []
        mut_scale = self.mutation_scale

        for gen in range(self.generations):
            fits = [float(fitness_fn(ind)) for ind in pop]
            order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
            if fits[order[0]] > best_fit:
                best_fit = fits[order[0]]
                best_w = pop[order[0]].copy()
            history.append(best_fit)
            if log_callback is not None:
                log_callback(gen, best_fit, float(np.mean(fits)))

            elite_count = max(2, self.pop_size // 8)
            elites = [pop[i].copy() for i in order[:elite_count]]
            next_pop = list(elites)

            def pick_parent(pop_cur=pop, fits_cur=fits, rng_cur=rng) -> np.ndarray:
                cand_idx = [
                    rng_cur.randrange(len(pop_cur)) for _ in range(self.tournament_k)
                ]
                best_idx = max(cand_idx, key=lambda idx, fc=fits_cur: fc[idx])
                return pop_cur[best_idx]

            while len(next_pop) < self.pop_size:
                p1 = pick_parent()
                p2 = pick_parent()
                if rng.random() < self.crossover_prob:
                    alpha = rng.random()
                    child = alpha * p1 + (1.0 - alpha) * p2
                else:
                    child = p1.copy()
                for j in range(dim):
                    if rng.random() < self.mutation_prob:
                        child[j] += rng.gauss(0.0, mut_scale)
                next_pop.append(np.clip(child, -self.bound, self.bound))

            pop = next_pop
            mut_scale = max(0.08, mut_scale * 0.96)

        return best_w, history
