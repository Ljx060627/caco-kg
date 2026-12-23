"""Evaluation runners for multi-seed paired KG reasoning and few-shot calibration.

Design guarantees:
1. Test queries are evaluated after model and hyper-parameter fitting is complete.
2. Gold answers are attached to records ONLY after ``pipe.run_method`` returns.
3. Paired comparisons evaluate all methods on identical ``(qid, noise, hall, seed)``
tuples.
4. Non-parametric paired bootstrap is used for confidence intervals on metric
differences.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from caco_kg.calib.fewshot import STRATEGY_NAMES
from caco_kg.eval.metrics import (
    auc_score,
    expected_calibration_error,
    summarize_kg_records,
)
from caco_kg.llm.simulator import SimulatedGuidance
from caco_kg.pipeline import CaCoKGPipeline
from caco_kg.qa.benchmark import QueryItem


def stratified_sample(
    items: Sequence[QueryItem], per_pattern: int, rng: random.Random
) -> list[QueryItem]:
    """Sample at most ``per_pattern`` queries per pattern ID, deterministically."""
    by_pat: dict[str, list[QueryItem]] = defaultdict(list)
    for it in items:
        by_pat[it.pattern_id].append(it)
    out: list[QueryItem] = []
    for pid in sorted(by_pat):
        pool = by_pat[pid]
        k = min(per_pattern, len(pool))
        out.extend(rng.sample(pool, k))
    return out


def aggregate_seeds(
    per_seed_summaries: Sequence[dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Aggregate per-method metric dictionaries across seeds into mean + std."""
    methods: set[str] = set()
    for s in per_seed_summaries:
        methods.update(s.keys())
    out: dict[str, Any] = {}
    for m in sorted(methods):
        vals = [s[m] for s in per_seed_summaries if m in s]
        agg: dict[str, Any] = {}
        keys = vals[0].keys()
        for k in keys:
            arr = [float(v[k]) for v in vals]
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=0))
            agg[k] = round(mean_v, 4)
            if k in ("Acc", "HR", "AbstainRate", "Ext", "SelectiveAcc", "Redundancy"):
                agg[k + "_std"] = round(std_v, 4)
        out[m] = agg
    return out


def paired_bootstrap_acc_diff(
    paired_hits_a: Sequence[int],
    paired_hits_b: Sequence[int],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap for accuracy difference (A minus B) on identical query st"""
    a = np.asarray(paired_hits_a, dtype=np.float64)
    b = np.asarray(paired_hits_b, dtype=np.float64)
    n = len(a)
    if n == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n": 0}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(a[idx].mean() - b[idx].mean())
    obs = float(a.mean() - b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value for bootstrap distribution straddling zero (basic bootstrap p)
    p_lo = float(np.mean(diffs <= 0.0))
    p_hi = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        "diff": round(obs, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(p_val, 4),
        "n": n,
    }


def run_kg_methods(
    pipe: CaCoKGPipeline,
    items: Sequence[QueryItem],
    methods: Sequence[str],
    link_noise_rate: float = 0.0,
    sim_hallucination_rate: float = 0.0,
    budget: int | None = None,
    candidate_pool: int | None = None,
    value_adapter_override: Any = None,
    seed: int | None = None,
    collect_by_pattern: bool = True,
    per_pattern_pids: Sequence[str] = tuple(f"T{i}" for i in range(1, 9)),
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
    list[dict[str, Any]],
]:
    """Evaluate methods on identical queries and return summary, per-pattern, and"""
    shared_guidance = SimulatedGuidance(hallucination_rate=sim_hallucination_rate)
    shared_guidance.max_calls_per_query = 10**9

    summary: dict[str, dict[str, Any]] = {}
    by_pattern: dict[str, dict[str, dict[str, Any]]] = {
        pid: {} for pid in per_pattern_pids
    }
    all_records: list[dict[str, Any]] = []

    for m in methods:
        recs: list[dict[str, Any]] = []
        for it in items:
            r = pipe.run_method(
                m,
                it,
                link_noise_rate=link_noise_rate,
                sim_hallucination_rate=sim_hallucination_rate,
                budget=budget,
                candidate_pool=candidate_pool,
                guidance=shared_guidance,
                value_adapter_override=value_adapter_override,
                seed=seed,
            )
            # Gold labels attached strictly after inference completes
            gold = list(it.gold_answers)
            r["gold_answers"] = gold
            recs.append(r)
            hit = 0 if r["pred_answer"] is None else int(r["pred_answer"] in set(gold))
            all_records.append(
                {
                    "qid": it.qid,
                    "pattern_id": it.pattern_id,
                    "method": m,
                    "pred_answer": r["pred_answer"],
                    "hit": hit,
                    "abstained": int(r["abstained"]),
                    "self_corrected": int(r["self_corrected"]),
                    "expansions": r["expansions"],
                    "noise": link_noise_rate,
                    "hall": sim_hallucination_rate,
                    "seed": seed if seed is not None else pipe.cfg.seed,
                }
            )
        summary[m] = summarize_kg_records(recs)
        summary[m]["SelfCorrectRate"] = round(
            sum(int(x.get("self_corrected", False)) for x in recs) / max(1, len(recs)),
            4,
        )
        if collect_by_pattern:
            qid_to_gold = {it.qid: set(it.gold_answers) for it in items}
            for pid in per_pattern_pids:
                sub = [r for r in recs if r.get("pattern_id") == pid]
                if sub:
                    by_pattern[pid][m] = {
                        "Acc": round(
                            sum(
                                1
                                for r in sub
                                if not r["abstained"]
                                and r["pred_answer"] in qid_to_gold[r["qid"]]
                            )
                            / len(sub),
                            4,
                        ),
                        "n": len(sub),
                    }
    return summary, by_pattern, all_records


def build_hits_matrix(records: Sequence[dict[str, Any]], method: str) -> list[int]:
    """Extract ordered per-query hit vector for a given method from ``records``."""
    return [int(r["hit"]) for r in records if r["method"] == method]


def run_fewshot_calibration_experiment(
    pipe: CaCoKGPipeline,
    target_val_items: Sequence[QueryItem],
    target_test_items: Sequence[QueryItem],
    shots: Sequence[int] = (2, 4, 8, 16),
    seeds: Sequence[int] = (2026, 2027, 2028),
    strategies: Sequence[str] = STRATEGY_NAMES,
    n_search_test: int = 64,
) -> dict[str, Any]:
    """Evaluate few-shot calibration on held-out target relation patterns (T9, T10).

    Support examples are drawn strictly from target pattern *validation* queries, and
    test ECE/AUC and downstream search accuracy are measured on disjoint target pattern
    *test* queries (whose start entities never appear in train or val).
    """
    X_sup_pool, y_sup_pool = pipe._collect_transitions(
        list(target_val_items), link_noise_rate=0.0, use_contrastive=True, seed=777
    )
    X_te, y_te = pipe._collect_transitions(
        list(target_test_items), link_noise_rate=0.0, use_contrastive=True, seed=778
    )

    rng_q = random.Random(2026)
    search_items = stratified_sample(
        target_test_items, max(1, n_search_test // 2), rng_q
    )

    ece_grid: dict[str, dict[str, float]] = {}
    details: dict[str, Any] = {}

    for k in shots:
        ks = str(k)
        ece_grid[ks] = {}
        details[ks] = {}
        per_strat_ece: dict[str, list[float]] = {s: [] for s in strategies}
        per_strat_auc: dict[str, list[float]] = {s: [] for s in strategies}
        per_strat_search_acc: dict[str, list[float]] = {s: [] for s in strategies}
        per_strat_search_hr: dict[str, list[float]] = {s: [] for s in strategies}
        chosen_modes: list[str] = []

        for sd in seeds:
            rng = np.random.default_rng(sd + k * 101)
            pos_idx = np.where(y_sup_pool >= 0.5)[0]
            neg_idx = np.where(y_sup_pool < 0.5)[0]
            pick_pos = rng.choice(
                pos_idx, size=min(k, len(pos_idx)), replace=len(pos_idx) < k
            )
            pick_neg = rng.choice(
                neg_idx, size=min(k, len(neg_idx)), replace=len(neg_idx) < k
            )
            sup_idx = np.concatenate([pick_pos, pick_neg])
            rng.shuffle(sup_idx)
            X_sup, y_sup = X_sup_pool[sup_idx], y_sup_pool[sup_idx]

            for st in strategies:
                ad = pipe.make_value_adapter(X_sup, y_sup, strategy=st)
                p_te = ad.predict_proba(X_te)
                ece, _ = expected_calibration_error(p_te, y_te)
                auc = auc_score(y_te, p_te)
                per_strat_ece[st].append(ece)
                per_strat_auc[st].append(auc)

                s_sum, _, _ = run_kg_methods(
                    pipe,
                    search_items,
                    ["ml_astar_pool"],
                    link_noise_rate=0.2,
                    sim_hallucination_rate=0.2,
                    value_adapter_override=ad,
                    seed=sd,
                    collect_by_pattern=False,
                    per_pattern_pids=(),
                )
                per_strat_search_acc[st].append(float(s_sum["ml_astar_pool"]["Acc"]))
                per_strat_search_hr[st].append(float(s_sum["ml_astar_pool"]["HR"]))
                if st == "caco_full" and sd == seeds[0]:
                    chosen_modes = [ad.selected_mode]

        for st in strategies:
            ece_grid[ks][st] = round(float(np.mean(per_strat_ece[st])), 4)
            details[ks][st] = {
                "ECE_mean": round(float(np.mean(per_strat_ece[st])), 4),
                "ECE_std": round(float(np.std(per_strat_ece[st])), 4),
                "AUC_mean": round(float(np.mean(per_strat_auc[st])), 4),
                "SearchAcc_mean": round(float(np.mean(per_strat_search_acc[st])), 4),
                "SearchHR_mean": round(float(np.mean(per_strat_search_hr[st])), 4),
            }
        details[ks]["caco_selected_mode_example"] = (
            chosen_modes[0] if chosen_modes else ""
        )

    return {
        "ece_grid": ece_grid,
        "details": details,
        "n_test_transitions": int(len(X_te)),
        "n_search_items": len(search_items),
    }
