"""End-to-end CaCoKG pipeline integrating KG, rules, search, calibration and veri"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from caco_kg.calib.fewshot import CalibParams, CalibratedValueAdapter
from caco_kg.calib.value_model import LogisticValueModel
from caco_kg.contrastive.encoder import (
    ContrastiveEncoder,
    ContrastiveHistory,
    TextHasher,
)
from caco_kg.contrastive.factcheck import check_kg_path
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.kg.linking import EntityLinker
from caco_kg.llm.simulator import BaseGuidance, SimulatedGuidance
from caco_kg.qa.benchmark import QueryItem, compose_answer_set
from caco_kg.qa.schema import (
    PATTERNS,
    RELATION_TEXT,
    TRAVERSABLE_RELATIONS,
)
from caco_kg.qa.verbalizer import verbalize_path
from caco_kg.search.heuristics import (
    MANUAL_WEIGHTS,
    GeneticHeuristicOptimizer,
    SearchContext,
    build_feature_vector,
    legal_actions,
)
from caco_kg.search.kernels import CandidatePath, run_astar, run_bfs, run_mcts
from caco_kg.utils import stable_hash

logger = logging.getLogger(__name__)

# Explicit positive prior weight on f7 (LLM score) for CaCoKG search (chosen a priori).
CACO_LLM_WEIGHT = 0.8


@dataclass
class CaCoKGConfig:
    """Runtime configuration of CaCoKG pipeline (JSON/YAML friendly)."""

    seed: int = 2026
    max_expansions: int = 120
    candidate_pool: int = 5
    mcts_simulations: int = 60
    mcts_c_puct: float = 1.2
    value_blend_weight: float = 0.45
    gate_beta: float = 6.0
    link_drop_prob_ratio: float = 0.2
    min_intent_sim: float = -0.15
    min_anchor_overlap: float = 0.3
    enable_self_correction: bool = True
    contrastive_base_dim: int = 256
    contrastive_dim: int = 128
    contrastive_temperature: float = 0.08
    contrastive_lr: float = 0.05
    contrastive_epochs: int = 60
    query_lang: str = "en"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CaCoKGConfig:
        """Construct from (possibly nested) configuration dictionary."""
        budget = d.get("budget", {})
        calib = d.get("calibration", {})
        con = d.get("contrastive", {})
        fc = d.get("factcheck", {})
        return cls(
            seed=int(d.get("seed", 2026)),
            max_expansions=int(
                budget.get("max_expansions", d.get("max_expansions", 120))
            ),
            candidate_pool=int(
                budget.get("candidate_pool", d.get("candidate_pool", 5))
            ),
            mcts_simulations=int(
                budget.get("mcts_simulations", d.get("mcts_simulations", 60))
            ),
            mcts_c_puct=float(budget.get("mcts_c_puct", d.get("mcts_c_puct", 1.2))),
            value_blend_weight=float(calib.get("fusion_weight_calib", 0.45)),
            gate_beta=float(calib.get("gate_beta", 6.0)),
            link_drop_prob_ratio=float(d.get("link_drop_prob_ratio", 0.2)),
            min_intent_sim=float(fc.get("min_intent_sim", -0.15)),
            min_anchor_overlap=float(fc.get("min_anchor_overlap", 0.3)),
            enable_self_correction=bool(d.get("enable_self_correction", True)),
            contrastive_base_dim=int(con.get("base_dim", 256)),
            contrastive_dim=int(con.get("proj_dim", 128)),
            contrastive_temperature=float(con.get("temperature", 0.08)),
            contrastive_lr=float(con.get("lr", 0.05)),
            contrastive_epochs=int(con.get("epochs", 60)),
            query_lang=str(d.get("query_lang", "en")),
        )


def external_path_valid(
    kg: KnowledgeGraph,
    path: tuple[str, ...] | list[str],
    hop: int,
    answer_type: str,
) -> bool:
    """Objective evidence-chain check used in evaluation metrics for ALL methods.

    Verifies: exact hop count, every traversed edge exists in KG, and terminal node
    entity type equals ``answer_type``. Never accesses gold answer sets.
    """
    if not path or len(path) != hop + 1:
        return False
    if kg.node_type(path[-1]) != answer_type:
        return False
    for u, v in zip(path[:-1], path[1:], strict=False):
        if not any(w == v for _, w in kg.adj.get(u, [])):
            return False
    return True


class CaCoKGPipeline:
    """Modular CaCoKG multi-hop reasoning pipeline over a typed knowledge graph."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        config: CaCoKGConfig | dict[str, Any] | None = None,
        guidance: BaseGuidance | None = None,
    ) -> None:
        if isinstance(config, dict):
            self.cfg = CaCoKGConfig.from_dict(config)
        else:
            self.cfg = config or CaCoKGConfig()
        self.kg = kg
        self.linker = EntityLinker(kg)
        self.guidance = guidance or SimulatedGuidance(hallucination_rate=0.0)

        self.encoder = ContrastiveEncoder(
            hasher=TextHasher(self.cfg.contrastive_base_dim),
            proj_dim=self.cfg.contrastive_dim,
            temperature=self.cfg.contrastive_temperature,
            seed=self.cfg.seed,
        )
        self.con_rel_vectors: dict[str, np.ndarray] = {}
        self._refresh_relation_vectors()
        self._qv_cache: dict[str, np.ndarray] = {}
        self._link_cache: dict[
            tuple[str, float, int], tuple[str | None, float | None]
        ] = {}
        # Memoization of suffix relation composition during label generation (KG is
        # static)
        self._comp_cache: dict[tuple[str, tuple[str, ...]], set[str]] = {}

        self.base_value_model: LogisticValueModel | None = None
        self.src_pos_proto: np.ndarray | None = None
        self.src_neg_proto: np.ndarray | None = None
        self.val_adapter_caco: CalibratedValueAdapter | None = None
        self.val_adapter_uncalib: CalibratedValueAdapter | None = None
        self.ga_weights: np.ndarray = MANUAL_WEIGHTS.copy()
        self.robust_ga_weights: np.ndarray = self._default_robust_weights()
        self.ga_info: dict[str, Any] = {}
        self.robust_ga_info: dict[str, Any] = {}
        self.con_history: ContrastiveHistory | None = None
        self.calib_val_ece: dict[str, float] = {}

    def _default_robust_weights(self) -> np.ndarray:
        w = MANUAL_WEIGHTS.copy()
        # Less single-anchor dependence than unregularized prior
        w[2] = 0.75  # f1_anchor_mask coefficient index (w0 + 2 -> f1)
        w[5] = 0.75  # f4_surface_anchor
        w[6] = 0.8  # f5_con_intent
        w[8] = CACO_LLM_WEIGHT  # f7_llm_score
        return w

    def _refresh_relation_vectors(self) -> None:
        rels = sorted(TRAVERSABLE_RELATIONS)
        vecs = self.encoder.encode_docs([RELATION_TEXT[r] for r in rels])
        self.con_rel_vectors = {r: v for r, v in zip(rels, vecs, strict=False)}

    def _query_vec(self, text: str) -> np.ndarray:
        v = self._qv_cache.get(text)
        if v is None:
            v = self.encoder.encode_queries([text])[0]
            self._qv_cache[text] = v
        return v

    def _q_text(self, item: QueryItem, lang: str | None = None) -> str:
        lg = lang or self.cfg.query_lang
        return item.q_zh if lg == "zh" else item.q_en

    def link_bridge_for_item(
        self,
        item: QueryItem,
        link_noise_rate: float,
        seed: int | None = None,
    ) -> tuple[str | None, float | None]:
        """Link bridge mention with deterministic noise shared across all methods."""
        if not item.bridge_text:
            return None, None
        s = self.cfg.seed if seed is None else seed
        ck = (item.qid, round(float(link_noise_rate), 4), s)
        if ck in self._link_cache:
            return self._link_cache[ck]
        rng = random.Random(
            s * 100003
            + stable_hash(item.qid, 1000003)
            + int(link_noise_rate * 1000) * 17
        )
        res = self.linker.link_mention(
            item.bridge_text,
            expected_type=None,
            rng=rng,
            noise_rate=link_noise_rate,
            drop_prob_ratio=self.cfg.link_drop_prob_ratio,
        )
        lid = res.node_id if res else None
        score = res.score if res else None
        self._link_cache[ck] = (lid, score)
        return lid, score

    # ------------------------------------------------------------------
    # Training & adaptation (strictly on train/validation splits)
    # ------------------------------------------------------------------

    def fit_contrastive(
        self,
        train_items: list[QueryItem],
        epochs: int | None = None,
        lr: float | None = None,
        seed: int | None = None,
    ) -> ContrastiveHistory:
        """Train contrastive relation-intent encoder on train items (bilingual pa"""
        pattern_map = {p.pattern_id: p for p in PATTERNS}
        queries: list[str] = []
        positives: list[str] = []
        hard_negs: list[list[str]] = []

        rel_pool = sorted(TRAVERSABLE_RELATIONS)
        for it in train_items:
            if it.pattern_id not in pattern_map:
                continue
            pat = pattern_map[it.pattern_id]
            for step_rel in pat.relations:
                pos_txt = RELATION_TEXT[step_rel]
                # Hard negatives: relation phrases sharing the same source node type
                # plus other traversable relations (semantic confusion set)
                negs = [
                    RELATION_TEXT[r]
                    for r in rel_pool
                    if r != step_rel and (RELATION_TEXT[r] != pos_txt)
                ][:6]
                for qstr in (it.q_en, it.q_zh):
                    queries.append(qstr)
                    positives.append(pos_txt)
                    hard_negs.append(negs)

        if not queries:
            raise ValueError("No training items available for contrastive learning")
        # Cap dataset size deterministically to bound training time
        max_pairs = 8000
        if len(queries) > max_pairs:
            idx = np.linspace(0, len(queries) - 1, max_pairs).astype(int)
            queries = [queries[i] for i in idx]
            positives = [positives[i] for i in idx]
            hard_negs = [hard_negs[i] for i in idx]

        self.con_history = self.encoder.train(
            queries,
            positives,
            hard_negatives=hard_negs,
            epochs=epochs or self.cfg.contrastive_epochs,
            batch_size=64,
            lr=lr or self.cfg.contrastive_lr,
            seed=seed or self.cfg.seed,
        )
        self._qv_cache.clear()
        self._refresh_relation_vectors()
        return self.con_history

    def _collect_transitions(
        self,
        items: list[QueryItem],
        link_noise_rate: float = 0.0,
        use_contrastive: bool = True,
        max_states_per_depth: int = 14,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Collect labeled transition features with exact suffix-reachability labels.

        An action at depth d is labeled positive iff it matches the intended relation at
        step d AND at least one valid completion reaches the item's answer set. Used
        ONLY on train/validation/support splits for model fitting — never on test items.
        """
        pattern_map = {p.pattern_id: p for p in PATTERNS}
        rng = random.Random(seed)
        X_rows: list[np.ndarray] = []
        y_vals: list[float] = []

        for it in items:
            if it.pattern_id not in pattern_map:
                continue
            pat = pattern_map[it.pattern_id]
            answers = compose_answer_set(self.kg, it.start_id, pat.relations)
            if not answers:
                continue
            lid, _ = self.link_bridge_for_item(it, link_noise_rate, seed=seed)
            ctx = SearchContext(
                kg=self.kg,
                qid=it.qid,
                question_text=self._q_text(it),
                start_id=it.start_id,
                answer_type=it.answer_type,
                max_hop=it.hop,
                bridge_text=it.bridge_text,
                linked_bridge_id=lid,
                use_contrastive=use_contrastive,
                use_llm_guidance=False,
                con_rel_vectors=self.con_rel_vectors,
                con_query_vec=self._query_vec(self._q_text(it))
                if use_contrastive
                else None,
            )

            # BFS exploration of state space (bounded breadth for tractability)
            frontier: list[tuple[str, int, int, tuple[str, ...]]] = [
                (it.start_id, 0, 0, (it.start_id,))
            ]
            for d in range(pat.hop):
                if not frontier:
                    break
                sample_frontier = (
                    frontier
                    if len(frontier) <= max_states_per_depth
                    else rng.sample(frontier, max_states_per_depth)
                )
                next_frontier: list[tuple[str, int, int, tuple[str, ...]]] = []
                rel_needed = pat.relations[d]
                suffix_rels = pat.relations[d + 1 :]
                for u, _, mask, path in sample_frontier:
                    acts = legal_actions(ctx, u, path)
                    pos_acts: list[tuple[str, str, int, bool]] = []
                    for rel, v in acts:
                        new_mask = 1 if (lid is not None and v == lid) else mask
                        if rel == rel_needed:
                            ckey = (v, suffix_rels)
                            comp = self._comp_cache.get(ckey)
                            if comp is None:
                                comp = compose_answer_set(self.kg, v, suffix_rels)
                                self._comp_cache[ckey] = comp
                            y = 1.0 if (comp & answers) else 0.0
                        else:
                            y = 0.0
                        pos_acts.append((rel, v, new_mask, y >= 0.5))
                    n_pos = sum(1 for a in pos_acts if a[3])
                    negs = [a for a in pos_acts if not a[3]]
                    poss = [a for a in pos_acts if a[3]]
                    max_neg = max(4, 2 * max(1, n_pos))
                    chosen = poss + rng.sample(negs, min(len(negs), max_neg))
                    for rel, v, new_mask, is_pos in chosen:
                        feats = build_feature_vector(ctx, u, rel, v, d + 1, new_mask)
                        X_rows.append(feats)
                        y_vals.append(1.0 if is_pos else 0.0)
                        if d + 1 < pat.hop:
                            next_frontier.append((v, d + 1, new_mask, path + (v,)))
                frontier = next_frontier
                # Deduplicate frontier states by (node, mask, depth)
                seen_f: set[tuple[str, int]] = set()
                dedup_f = []
                for st in frontier:
                    key = (st[0], st[2])
                    if key not in seen_f:
                        seen_f.add(key)
                        dedup_f.append(st)
                frontier = dedup_f

        if not X_rows:
            raise ValueError("No transition samples collected")
        return np.vstack(X_rows), np.asarray(y_vals, dtype=np.float64)

    def fit_value_model(
        self,
        train_items: list[QueryItem],
        l2: float = 0.05,
        epochs: int = 220,
    ) -> dict[str, Any]:
        """Fit L2 logistic path-value model on source-domain train transitions."""
        X, y = self._collect_transitions(
            train_items, link_noise_rate=0.0, seed=self.cfg.seed
        )
        self.base_value_model = LogisticValueModel(l2=l2, epochs=epochs).fit(X, y)
        Z = (X - self.base_value_model.src_mu) / self.base_value_model.src_sigma
        self.src_pos_proto = (
            Z[y >= 0.5].mean(axis=0) if (y >= 0.5).any() else Z.mean(axis=0)
        )
        self.src_neg_proto = (
            Z[y < 0.5].mean(axis=0) if (y < 0.5).any() else Z.mean(axis=0)
        )
        probs = self.base_value_model.proba_raw(X)
        train_acc = float(np.mean((probs >= 0.5) == (y >= 0.5)))
        return {
            "n_transition_samples": int(len(X)),
            "positive_ratio": round(float(y.mean()), 4),
            "train_transition_acc": round(train_acc, 4),
        }

    def make_value_adapter(
        self,
        X_sup: np.ndarray,
        y_sup: np.ndarray,
        strategy: str = "caco_full",
        params: CalibParams | None = None,
    ) -> CalibratedValueAdapter:
        """Build a calibrated value adapter fitted on support ``(X_sup, y_sup)``."""
        if self.base_value_model is None:
            raise RuntimeError("fit_value_model must be called first")
        adapter = CalibratedValueAdapter(
            self.base_value_model, params=params or CalibParams()
        )
        adapter.set_source_prototypes(self.src_pos_proto, self.src_neg_proto)
        adapter.fit_on_support(X_sup, y_sup, strategy=strategy)
        return adapter

    def fit_calibration_on_validation(
        self,
        val_items: list[QueryItem],
        link_noise_rate: float = 0.0,
    ) -> dict[str, Any]:
        """Fit validation-calibrated adapters and cross-fitted ECE diagnostics."""
        from caco_kg.eval.metrics import expected_calibration_error

        X_val, y_val = self._collect_transitions(
            val_items, link_noise_rate=link_noise_rate, seed=self.cfg.seed + 11
        )
        self.val_adapter_caco = self.make_value_adapter(
            X_val, y_val, strategy="caco_full"
        )
        self.val_adapter_uncalib = self.make_value_adapter(
            X_val, y_val, strategy="none"
        )

        # Cross-fitted (out-of-fold) predictions for unbiased ECE estimation on val
        n = len(X_val)
        half = n // 2
        oof_uncal = np.zeros(n, dtype=np.float64)
        oof_caco = np.zeros(n, dtype=np.float64)
        for tr_idx, va_idx in (
            (np.arange(0, half), np.arange(half, n)),
            (np.arange(half, n), np.arange(0, half)),
        ):
            a_u = self.make_value_adapter(X_val[tr_idx], y_val[tr_idx], strategy="none")
            a_c = self.make_value_adapter(
                X_val[tr_idx], y_val[tr_idx], strategy="caco_full"
            )
            oof_uncal[va_idx] = a_u.predict_proba(X_val[va_idx])
            oof_caco[va_idx] = a_c.predict_proba(X_val[va_idx])

        ece_before, _ = expected_calibration_error(oof_uncal, y_val)
        ece_after, _ = expected_calibration_error(oof_caco, y_val)
        self.calib_val_ece = {
            "val_oof_ece_uncalibrated": round(ece_before, 4),
            "val_oof_ece_calibrated": round(ece_after, 4),
            "val_temperature_caco": round(self.val_adapter_caco.temperature, 4),
            "val_selected_mode": self.val_adapter_caco.selected_mode,
            "n_val_support_transitions": int(n),
        }
        return self.calib_val_ece

    def fit_ga(
        self,
        val_items: list[QueryItem],
        robust: bool = False,
        link_noise_rate: float = 0.0,
        sim_hallucination_rate: float = 0.0,
        pop_size: int = 24,
        generations: int = 14,
        n_val_queries: int = 36,
        budget: int | None = None,
        seed: int | None = None,
        guidance: BaseGuidance | None = None,
    ) -> dict[str, Any]:
        """Evolve GA heuristic weights using ONLY validation queries.

        ``robust=False`` reproduces Report 3's clean-validation GA fitness (prone to
        betting heavily on anchor mask feature). ``robust=True`` averages fitness across
        clean and noisy-link validation conditions with stronger L2 and anti-
        concentration
        penalties (directly implementing Report 3 §9.2's regularization recommendation).
        """
        rng = random.Random(seed or self.cfg.seed)
        by_pat: dict[str, list[QueryItem]] = {}
        for it in val_items:
            by_pat.setdefault(it.pattern_id, []).append(it)
        subset: list[QueryItem] = []
        pids = sorted(by_pat)
        per_pid = max(1, n_val_queries // max(1, len(pids)))
        for pid in pids:
            pool = by_pat[pid]
            k = min(per_pid, len(pool))
            subset.extend(rng.sample(pool, k))

        eval_budget = budget or self.cfg.max_expansions
        shared_llm_cache: dict = {}

        def build_ctx_list(noise: float) -> list[tuple[SearchContext, set[str]]]:
            g = guidance or SimulatedGuidance(
                hallucination_rate=sim_hallucination_rate, noise_std=0.15
            )
            g.max_calls_per_query = 10**9
            out: list[tuple[SearchContext, set[str]]] = []
            for it in subset:
                q_text = self._q_text(it)
                lid, _ = self.link_bridge_for_item(
                    it, noise, seed=seed or self.cfg.seed
                )
                ctx = SearchContext(
                    kg=self.kg,
                    qid=it.qid,
                    question_text=q_text,
                    start_id=it.start_id,
                    answer_type=it.answer_type,
                    max_hop=it.hop,
                    bridge_text=it.bridge_text,
                    linked_bridge_id=lid,
                    guidance=g,
                    guidance_seed=seed or self.cfg.seed,
                    use_contrastive=False,
                    use_llm_guidance=False,
                    max_expansions=eval_budget,
                    max_llm_calls_per_query=0,
                    llm_batch_cache=shared_llm_cache,
                    random_seed=(seed or self.cfg.seed) + stable_hash(it.qid, 99991),
                )
                # Gold sets live ONLY inside fitness closure; never passed to kernels.
                out.append((ctx, set(it.gold_answers)))
            return out

        clean_ctxs = build_ctx_list(0.0)
        noisy_ctxs = (
            build_ctx_list(link_noise_rate if robust and link_noise_rate > 0 else 0.35)
            if robust
            else []
        )

        def eval_group(
            pairs: list[tuple[SearchContext, set[str]]], w: np.ndarray
        ) -> tuple[float, float, float, float]:
            hits = 0
            ext_list: list[float] = []
            steps_list: list[float] = []
            red_list: list[float] = []
            for ctx, gold in pairs:
                ctx.heuristic_weights = w
                res = run_astar(ctx, pool_size=1)
                ext = max(1, res.expansions)
                ext_list.append(res.expansions)
                if res.candidates and res.candidates[0].nodes[-1] in gold:
                    hits += 1
                    steps = len(res.candidates[0].nodes) - 1
                    steps_list.append(steps)
                    red_list.append(max(0.0, 1.0 - steps / ext))
                else:
                    steps_list.append(float(ctx.max_hop))
                    red_list.append(1.0)
            n = max(1, len(pairs))
            return (
                hits / n,
                float(np.mean(ext_list)) / max(1, eval_budget),
                float(np.mean(steps_list)) / max(1, 3),
                float(np.mean(red_list)),
            )

        def fitness(w: np.ndarray) -> float:
            l2 = 0.035 if robust else 0.0015
            reg = l2 * float(np.sum((w - MANUAL_WEIGHTS) ** 2))
            if robust:
                acc_c, ext_c, st_c, red_c = eval_group(clean_ctxs, w)
                acc_n, ext_n, st_n, red_n = eval_group(noisy_ctxs, w)
                acc = 0.5 * (acc_c + acc_n)
                ext_term = 1.0 - 0.5 * (ext_c + ext_n)
                step_term = 1.0 - 0.5 * (st_c + st_n)
                red = 0.5 * (red_c + red_n)
                # Anti-concentration penalty on bridge-anchor weight w[2] (index f1)
                conc = 0.12 * max(0.0, abs(w[2]) - 1.2) ** 2
                return (
                    acc + 0.25 * ext_term + 0.10 * step_term - 0.20 * red - reg - conc
                )
            acc, ext_t, st_t, red = eval_group(clean_ctxs, w)
            return acc + 0.35 * (1.0 - ext_t) + 0.15 * (1.0 - st_t) - 0.2 * red - reg

        optimizer = GeneticHeuristicOptimizer(
            pop_size=pop_size,
            generations=generations,
            l2_reg=0.035 if robust else 0.0015,
        )
        best_w, history = optimizer.evolve(fitness, seed=seed or self.cfg.seed)

        if robust:
            self.robust_ga_weights = best_w
            self.robust_ga_info = {
                "mode": "robust_multi_condition",
                "best_fitness": round(float(max(history)), 4),
                "history": [round(h, 4) for h in history],
                "weights": [round(float(x), 4) for x in best_w],
                "val_clean": eval_group(clean_ctxs, best_w),
                "val_noisy": eval_group(noisy_ctxs, best_w),
            }
            return self.robust_ga_info

        self.ga_weights = best_w
        self.ga_info = {
            "mode": "standard_clean_val",
            "best_fitness": round(float(max(history)), 4),
            "history": [round(h, 4) for h in history],
            "weights": [round(float(x), 4) for x in best_w],
            "val_clean": eval_group(clean_ctxs, best_w),
        }
        return self.ga_info

    # ------------------------------------------------------------------
    # Single-query inference
    # ------------------------------------------------------------------

    def _base_ctx(
        self,
        item: QueryItem,
        q_text: str,
        linked_id: str | None,
        budget: int,
        seed: int,
        guidance: BaseGuidance,
    ) -> SearchContext:
        return SearchContext(
            kg=self.kg,
            qid=item.qid,
            question_text=q_text,
            start_id=item.start_id,
            answer_type=item.answer_type,
            max_hop=item.hop,
            bridge_text=item.bridge_text,
            linked_bridge_id=linked_id,
            guidance=guidance,
            guidance_seed=self.cfg.seed,
            con_rel_vectors=self.con_rel_vectors,
            con_query_vec=self._query_vec(q_text),
            max_expansions=budget,
            max_llm_calls_per_query=24,
            random_seed=seed + stable_hash(item.qid, 99991),
        )

    def _check_candidates(
        self,
        candidates: list[CandidatePath],
        q_text: str,
        item: QueryItem,
        use_contrastive: bool,
    ) -> tuple[CandidatePath | None, Any, list[dict[str, Any]]]:
        ordered = sorted(candidates, key=lambda c: (-c.score, c.nodes))
        checks: list[dict[str, Any]] = []
        chosen: CandidatePath | None = None
        chosen_fc: Any = None
        for c in ordered:
            fc = check_kg_path(
                self.kg,
                q_text,
                c.nodes,
                item.answer_type,
                item.hop,
                encoder=self.encoder if use_contrastive else None,
                bridge_text=item.bridge_text,
                inferred_rel_seq=c.relations,
                min_intent_sim=self.cfg.min_intent_sim,
                min_anchor_overlap=self.cfg.min_anchor_overlap,
            )
            checks.append(
                {
                    "path_names": [self.kg.name(n) for n in c.nodes],
                    "relations": list(c.relations),
                    "score": round(c.score, 4),
                    "factcheck": fc.to_dict(),
                    "answer_name": self.kg.name(c.nodes[-1]),
                }
            )
            if chosen is None and fc.passed:
                chosen = c
                chosen_fc = fc
        return chosen, chosen_fc, checks

    def run_method(
        self,
        method: str,
        item: QueryItem,
        link_noise_rate: float = 0.0,
        sim_hallucination_rate: float = 0.0,
        budget: int | None = None,
        candidate_pool: int | None = None,
        guidance: BaseGuidance | None = None,
        query_lang: str | None = None,
        value_adapter_override: CalibratedValueAdapter | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one named method on one query and return predictions + search trace."""
        t0 = time.perf_counter()
        eff_budget = int(budget or self.cfg.max_expansions)
        eff_pool = int(candidate_pool or self.cfg.candidate_pool)
        run_seed = self.cfg.seed if seed is None else seed
        q_text = self._q_text(item, query_lang)
        lid, link_score = self.link_bridge_for_item(
            item, link_noise_rate, seed=run_seed
        )
        g = guidance or SimulatedGuidance(hallucination_rate=sim_hallucination_rate)
        g.max_calls_per_query = 10**9

        ctx = self._base_ctx(item, q_text, lid, eff_budget, run_seed, g)
        chosen: CandidatePath | None = None
        extra_expansions = 0
        self_corrected = False
        feedback_issues: list[str] = []
        pool_report: list[dict[str, Any]] = []
        internal_check_passed = False
        tree_expansions: int | None = None
        use_contrastive_flag = True

        if method == "bfs":
            ctx.use_contrastive = False
            ctx.use_llm_guidance = False
            use_contrastive_flag = False
            res = run_bfs(ctx, pool_size=1)
            if res.candidates:
                chosen = res.candidates[0]
        elif method == "mcts":
            ctx.use_contrastive = False
            ctx.use_llm_guidance = False
            ctx.heuristic_weights = MANUAL_WEIGHTS.copy()
            use_contrastive_flag = False
            res = run_mcts(
                ctx,
                simulations=self.cfg.mcts_simulations,
                c_uct=self.cfg.mcts_c_puct,
                pool_size=1,
            )
            # Count all simulated/evaluated states for MCTS so simulation cost is
            # transparent
            tree_expansions = res.expansions
            if res.candidates:
                chosen = res.candidates[0]
        elif method == "hand_astar":
            ctx.use_contrastive = False
            ctx.use_llm_guidance = False
            ctx.heuristic_weights = MANUAL_WEIGHTS.copy()
            use_contrastive_flag = False
            res = run_astar(ctx, pool_size=1)
            if res.candidates:
                chosen = res.candidates[0]
        elif method == "ga_astar":
            ctx.use_contrastive = False
            ctx.use_llm_guidance = False
            ctx.heuristic_weights = self.ga_weights.copy()
            use_contrastive_flag = False
            res = run_astar(ctx, pool_size=1)
            if res.candidates:
                chosen = res.candidates[0]
        elif method == "ga_astar_pool":
            # Pool-size fairness control: same pool size, GA score ranking, no
            # verification
            ctx.use_contrastive = False
            ctx.use_llm_guidance = False
            ctx.heuristic_weights = self.ga_weights.copy()
            use_contrastive_flag = False
            res = run_astar(ctx, pool_size=eff_pool)
            if res.candidates:
                chosen = max(res.candidates, key=lambda c: c.score)
        elif method == "ml_astar_pool":
            # Pool-size + value-model score control, no fact check (supports adapter
            # override)
            ctx.use_contrastive = True
            ctx.use_llm_guidance = False
            ctx.heuristic_weights = self.ga_weights.copy()
            ctx.value_predictor = value_adapter_override or self.val_adapter_uncalib
            ctx.value_blend_weight = self.cfg.value_blend_weight
            use_contrastive_flag = False
            res = run_astar(ctx, pool_size=eff_pool)
            if res.candidates:
                chosen = max(res.candidates, key=lambda c: c.score)
        elif method == "ga_astar_soft":
            # GA-A* with fixed-ratio soft LLM guidance (Report 3's soft-guided curve)
            ctx.use_contrastive = False
            ctx.use_llm_guidance = True
            ctx.gate_llm = False
            ctx.fixed_llm_lambda = 0.3
            ctx.heuristic_weights = self.ga_weights.copy()
            use_contrastive_flag = False
            res = run_astar(ctx, pool_size=1)
            if res.candidates:
                chosen = res.candidates[0]
        elif method == "naive_fusion_astar":
            # Report 3 naive fixed-weight soft fusion (lam=0.5), no gate, no
            # verification
            ctx.use_contrastive = False
            ctx.use_llm_guidance = True
            ctx.gate_llm = False
            ctx.fixed_llm_lambda = 0.5
            ctx.heuristic_weights = self.ga_weights.copy()
            use_contrastive_flag = False
            res = run_astar(ctx, pool_size=1)
            if res.candidates:
                chosen = res.candidates[0]
        elif method in (
            "caco_full",
            "caco_ablation_no_calib",
            "caco_ablation_no_contrastive",
            "caco_ablation_no_factcheck",
        ):
            is_no_calib = method == "caco_ablation_no_calib"
            is_no_con = method == "caco_ablation_no_contrastive"
            is_no_fc = method == "caco_ablation_no_factcheck"
            use_contrastive_flag = not is_no_con

            w = self.robust_ga_weights.copy()
            w[8] = CACO_LLM_WEIGHT  # weight index for f7_llm_score (w[0] is bias)
            ctx.use_contrastive = use_contrastive_flag
            ctx.use_llm_guidance = True
            ctx.gate_llm = not is_no_calib
            ctx.gate_beta = self.cfg.gate_beta
            ctx.heuristic_weights = w
            if is_no_calib:
                ctx.value_predictor = self.val_adapter_uncalib
            else:
                ctx.value_predictor = value_adapter_override or self.val_adapter_caco
            ctx.value_blend_weight = self.cfg.value_blend_weight
            ctx.clear_feature_cache()

            res1 = run_astar(ctx, pool_size=eff_pool)
            res = res1
            if is_no_fc:
                if res1.candidates:
                    chosen = max(res1.candidates, key=lambda c: c.score)
            else:
                chosen, _, checks1 = self._check_candidates(
                    res1.candidates, q_text, item, use_contrastive_flag
                )
                pool_report.extend(checks1)
                internal_check_passed = chosen is not None
                if chosen is None and self.cfg.enable_self_correction:
                    # Self-correction pass: extract hallucination/verification feedback
                    self_corrected = True
                    for cinfo in checks1:
                        feedback_issues.extend(cinfo["factcheck"]["issues"])
                    if not feedback_issues:
                        feedback_issues.append("candidate_pool_exhausted_or_budget")

                    # 1) Distrust & drop noisy bridge anchor on grounding
                    # failure/budget miss
                    ctx.linked_bridge_id = None
                    # 2) Down-weight untrusted LLM prior, strengthen contrastive intent
                    w2 = w.copy()
                    w2[8] = CACO_LLM_WEIGHT * 0.5
                    w2[6] = w2[6] * 1.35 + 0.2  # f5 contrastive intent index
                    ctx.heuristic_weights = w2
                    ctx.gate_beta = self.cfg.gate_beta * 1.5
                    ctx.clear_feature_cache()

                    # 3) Bounded second search pass with STRICT unchanged verifier
                    ctx.max_expansions = max(20, eff_budget // 2)
                    res2 = run_astar(ctx, pool_size=eff_pool)
                    extra_expansions = res2.expansions
                    chosen2, _, checks2 = self._check_candidates(
                        res2.candidates, q_text, item, use_contrastive_flag
                    )
                    pool_report.extend(checks2)
                    chosen = chosen2
                    internal_check_passed = chosen2 is not None
                    if res2.expanded_states:
                        res1.expanded_states.extend(res2.expanded_states[:40])
        else:
            raise ValueError(f"Unknown method: {method}")

        total_expansions = (
            (res.state_evaluations if tree_expansions is not None else res.expansions)
            + extra_expansions
            if res is not None
            else 0
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pred_answer: str | None = None
        path_nodes: tuple[str, ...] = ()
        rels: list[str] = []
        ext_ok = False

        if chosen is not None and chosen.nodes:
            cand_ans = chosen.nodes[-1]
            # Guard against non-abstention only when structurally valid evidence chain
            if external_path_valid(self.kg, chosen.nodes, item.hop, item.answer_type):
                pred_answer = cand_ans
                path_nodes = chosen.nodes
                rels = list(chosen.relations)
                ext_ok = True

        path_names = [self.kg.name(n) for n in path_nodes]
        prov_flags = (
            [
                self.kg.get_provenance(u, r, v)
                for u, r, v in zip(path_nodes[:-1], rels, path_nodes[1:], strict=False)
            ]
            if path_nodes and rels and len(rels) == len(path_nodes) - 1
            else []
        )
        verb = (
            verbalize_path(self.kg, path_nodes, prov_flags)
            if path_nodes
            else {
                "zh": "未形成可靠证据链，系统选择拒答。",
                "en": "Abstained: no verified evidence path.",
            }
        )

        visited_ids: list[str] = []
        if res is not None:
            visited_ids = list(dict.fromkeys(res.visited_node_ids))[:40]

        hl_nodes = set(path_nodes)
        hl_edges = {
            (u, v) for u, v in zip(path_nodes[:-1], path_nodes[1:], strict=False)
        }
        sub_nodes = list(dict.fromkeys(list(path_nodes) + visited_ids))[:40]
        subgraph = self.kg.subgraph_payload(sub_nodes, hl_nodes, hl_edges)

        return {
            "qid": item.qid,
            "method": method,
            "pattern_id": item.pattern_id,
            "max_hop": item.hop,
            "question": q_text,
            "pred_answer": pred_answer,
            "pred_answer_name": self.kg.name(pred_answer)
            if pred_answer in self.kg.nodes
            else None,
            "pred_answers": [pred_answer] if pred_answer else [],
            "abstained": pred_answer is None,
            "path_verified": ext_ok,
            "internal_factcheck_passed": internal_check_passed,
            "self_corrected": self_corrected,
            "feedback_issues": sorted(set(feedback_issues))[:8],
            "best_path": list(path_nodes),
            "best_path_names": path_names,
            "best_relations": rels,
            "verbalization": verb,
            "expansions": total_expansions,
            "tree_expansions": tree_expansions,
            "state_evaluations": res.state_evaluations if res is not None else 0,
            "budget_exhausted": bool(res.budget_exhausted)
            if res is not None
            else False,
            "pruned_count": res.pruned_count if res is not None else 0,
            "llm_logical_calls": ctx.llm_calls_made,
            "linked_bridge_id": lid,
            "link_score": round(link_score, 4) if link_score is not None else None,
            "elapsed_ms": round(elapsed_ms, 3),
            "steps": len(path_nodes) - 1 if path_nodes else 0,
            "candidate_checks": pool_report[:6],
            "expanded_trace": (res.expanded_states[:40] if res is not None else []),
            "subgraph": subgraph,
        }

    # ------------------------------------------------------------------
    # Interactive arbitrary-question interface for REST API and CLI
    # ------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        start_entity: str,
        answer_type: str,
        max_hop: int = 3,
        methods: list[str] | None = None,
        link_noise_rate: float = 0.0,
        sim_hallucination_rate: float = 0.0,
        guidance: BaseGuidance | None = None,
        bridge_text: str | None = None,
    ) -> dict[str, Any]:
        """Answer an ad-hoc user question by resolving start entity and bridge me"""
        start_id = self._resolve_entity_id(start_entity)
        if start_id is None:
            raise ValueError(f"Cannot resolve start entity: {start_entity}")

        # Infer bridge mention from quoted or book-title slots if not given
        inferred_bridge = bridge_text
        if inferred_bridge is None:
            quoted = re.findall(r"《([^》]+)》", question)
            if len(quoted) >= 2:
                inferred_bridge = quoted[1]
            else:
                qts = re.findall(r'"([^"]+)"', question)
                if len(qts) >= 2:
                    inferred_bridge = qts[1]

        # Default expected_hop: user provided max_hop (2..4)
        hop = int(max(2, min(4, max_hop)))
        item = QueryItem(
            qid="adhoc_" + str(stable_hash(question + start_id, 10**8)),
            pattern_id="CUSTOM",
            hop=hop,
            q_zh=question,
            q_en=question,
            start_id=start_id,
            answer_type=answer_type,
            gold_answers=(),
            bridge_id=None,
            bridge_text=inferred_bridge,
            gold_path=(),
        )
        m_list = methods or ["ga_astar", "naive_fusion_astar", "caco_full"]
        results = [
            self.run_method(
                m,
                item,
                link_noise_rate=link_noise_rate,
                sim_hallucination_rate=sim_hallucination_rate,
                guidance=guidance,
                query_lang="zh",
            )
            for m in m_list
        ]
        for r in results:
            r.pop("gold_answers", None)
        return {
            "question": question,
            "start_entity": {
                "id": start_id,
                "name": self.kg.name(start_id),
                "type": self.kg.node_type(start_id),
            },
            "bridge_text": inferred_bridge,
            "answer_type": answer_type,
            "max_hop": hop,
            "link_noise_rate": link_noise_rate,
            "sim_hallucination_rate": sim_hallucination_rate,
            "results": results,
        }

    def _resolve_entity_id(self, text_or_id: str) -> str | None:
        if text_or_id in self.kg.nodes:
            return text_or_id
        norm = text_or_id.strip().lower()
        for nid, n in self.kg.nodes.items():
            if n.name.lower() == norm:
                return nid
        cands = self.linker.candidates_for_text(text_or_id, top_k=1)
        return cands[0].node_id if cands else None

    # ------------------------------------------------------------------
    # Model artifact persistence (for zero-training server startup & reproducibility)
    # ------------------------------------------------------------------

    @staticmethod
    def _adapter_to_dict(
        adapter: CalibratedValueAdapter | None,
    ) -> dict[str, Any] | None:
        if adapter is None:
            return None
        return {
            "strategy": adapter.strategy,
            "selected_mode": adapter.selected_mode,
            "temperature": adapter.temperature,
            "dar_alpha": adapter.dar_alpha,
            "use_prototype": adapter.use_prototype,
            "mu_eff": None if adapter.mu_eff is None else adapter.mu_eff.tolist(),
            "sig_eff": None if adapter.sig_eff is None else adapter.sig_eff.tolist(),
            "pos_proto_z": None
            if adapter.pos_proto_z is None
            else adapter.pos_proto_z.tolist(),
            "neg_proto_z": None
            if adapter.neg_proto_z is None
            else adapter.neg_proto_z.tolist(),
            "cov_matrix": None
            if adapter.cov_matrix is None
            else adapter.cov_matrix.tolist(),
        }

    @staticmethod
    def _adapter_from_dict(
        base_model: LogisticValueModel, d: dict[str, Any] | None
    ) -> CalibratedValueAdapter | None:
        if not d:
            return None
        ad = CalibratedValueAdapter(base_model)
        ad.strategy = d["strategy"]
        ad.selected_mode = d["selected_mode"]
        ad.temperature = d["temperature"]
        ad.dar_alpha = d["dar_alpha"]
        ad.use_prototype = d["use_prototype"]
        ad.mu_eff = (
            np.array(d["mu_eff"], dtype=np.float64)
            if d.get("mu_eff") is not None
            else None
        )
        ad.sig_eff = (
            np.array(d["sig_eff"], dtype=np.float64)
            if d.get("sig_eff") is not None
            else None
        )
        ad.pos_proto_z = (
            np.array(d["pos_proto_z"], dtype=np.float64)
            if d.get("pos_proto_z") is not None
            else None
        )
        ad.neg_proto_z = (
            np.array(d["neg_proto_z"], dtype=np.float64)
            if d.get("neg_proto_z") is not None
            else None
        )
        ad.cov_matrix = (
            np.array(d["cov_matrix"], dtype=np.float64)
            if d.get("cov_matrix") is not None
            else None
        )
        return ad

    def save_artifacts(self, npz_path: str, meta_path: str) -> None:
        """Persist trained encoder, value model, GA weights and calibrated adapters."""
        from caco_kg.utils import write_json

        if self.base_value_model is None:
            raise RuntimeError("Fit value model before saving artifacts")
        arrays: dict[str, Any] = {
            "W_q": self.encoder.W_q,
            "W_d": self.encoder.W_d,
            "ga_weights": self.ga_weights,
            "robust_ga_weights": self.robust_ga_weights,
            "value_w": self.base_value_model.w,
            "value_b": np.array([self.base_value_model.b], dtype=np.float64),
            "value_mu": self.base_value_model.src_mu,
            "value_sig": self.base_value_model.src_sigma,
        }
        if self.src_pos_proto is not None:
            arrays["src_pos_proto"] = self.src_pos_proto
        if self.src_neg_proto is not None:
            arrays["src_neg_proto"] = self.src_neg_proto
        import numpy as _np

        _np.savez_compressed(npz_path, **arrays)
        meta = {
            "config": self.cfg.__dict__,
            "encoder_base_dim": self.cfg.contrastive_base_dim,
            "val_adapter_caco": self._adapter_to_dict(self.val_adapter_caco),
            "val_adapter_uncalib": self._adapter_to_dict(self.val_adapter_uncalib),
            "ga_info": self.ga_info,
            "robust_ga_info": self.robust_ga_info,
            "calib_val_ece": self.calib_val_ece,
            "contrastive_losses": self.con_history.losses if self.con_history else None,
        }
        write_json(meta_path, meta)

    def load_artifacts(self, npz_path: str, meta_path: str) -> bool:
        """Load artifacts saved by ``save_artifacts``; return True on success."""
        from pathlib import Path as _Path

        from caco_kg.utils import read_json

        if not (_Path(npz_path).exists() and _Path(meta_path).exists()):
            return False
        z = np.load(npz_path, allow_pickle=False)
        meta = read_json(meta_path)
        self.encoder.W_q = z["W_q"].astype(np.float64)
        self.encoder.W_d = z["W_d"].astype(np.float64)
        self._qv_cache.clear()
        self._refresh_relation_vectors()
        self.ga_weights = z["ga_weights"].astype(np.float64)
        self.robust_ga_weights = z["robust_ga_weights"].astype(np.float64)

        bm = LogisticValueModel()
        bm.w = z["value_w"].astype(np.float64)
        bm.b = float(z["value_b"][0])
        bm.src_mu = z["value_mu"].astype(np.float64)
        bm.src_sigma = z["value_sig"].astype(np.float64)
        self.base_value_model = bm
        self.src_pos_proto = (
            z["src_pos_proto"].astype(np.float64) if "src_pos_proto" in z else None
        )
        self.src_neg_proto = (
            z["src_neg_proto"].astype(np.float64) if "src_neg_proto" in z else None
        )
        self.val_adapter_caco = self._adapter_from_dict(
            bm, meta.get("val_adapter_caco")
        )
        self.val_adapter_uncalib = self._adapter_from_dict(
            bm, meta.get("val_adapter_uncalib")
        )
        if self.val_adapter_caco is not None:
            self.val_adapter_caco.use_prototype = bool(
                meta["val_adapter_caco"]["use_prototype"]
            )
        if self.val_adapter_uncalib is not None:
            self.val_adapter_uncalib.use_prototype = False
        self.ga_info = meta.get("ga_info") or {}
        self.robust_ga_info = meta.get("robust_ga_info") or {}
        self.calib_val_ece = meta.get("calib_val_ece") or {}
        return True
