"""Metric implementations (pure NumPy / Python, documented formulas)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from caco_kg.contrastive.factcheck import is_abstention
from caco_kg.utils import normalize_text, word_tokens


def expected_calibration_error(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute equal-width binned Expected Calibration Error (ECE).

    ``ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|``.
    Also returns per-bin statistics for reliability diagrams.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(p) == 0 or len(p) != len(y):
        raise ValueError("probs and labels must be non-empty and same length")
    p = np.clip(p, 0.0, 1.0)
    total = len(p)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            ece += (cnt / total) * abs(acc - conf)
            bins_info.append(
                {
                    "bin": i,
                    "count": cnt,
                    "mean_conf": conf,
                    "empirical_acc": acc,
                    "gap": abs(acc - conf),
                }
            )
        else:
            bins_info.append(
                {
                    "bin": i,
                    "count": 0,
                    "mean_conf": (lo + hi) / 2,
                    "empirical_acc": 0.0,
                    "gap": 0.0,
                }
            )
    return float(ece), bins_info


def auc_score(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Rank-based Mann-Whitney AUC with average ranks for ties (handles 0/1 classes)."""
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)


def summarize_kg_records(records: list[dict[str, Any]]) -> dict[str, float]:
    """Summarize per-query KG search outcomes.

    Per-query record keys:
    - ``pred_answer``: chosen answer node ID or None (None / abstain counts as
    abstention)
    - ``pred_answers``: list of predicted answer IDs for F1 computation (defaults to
    [pred])
    - ``gold_answers``: set/list of gold answer IDs (only accessed during evaluation!)
    - ``path_verified``: bool whether returned evidence chain passed fact consistency
    - ``expansions``, ``steps``, ``effective_steps``, ``elapsed_ms``,
    ``budget_exhausted``

    Metrics:
    - ``Acc``: fraction of queries with non-abstained predicted answer in gold set.
    - ``F1``: mean answer-set F1.
    - ``AbstainRate``: fraction of queries returning no answer / abstaining.
    - ``SelectiveAcc``: Acc / (1 - AbstainRate) — accuracy conditional on answering.
    - ``HR`` (hallucination rate): fraction of queries that assert a non-abstained
    answer
      which is either wrong OR lacks a fact-verified evidence chain.
    - ``WrongAnswerRate``: fraction of non-abstained answers not in gold set (all
    queries denom).
    - ``Ext``: mean expanded states; ``Steps``: mean path length (0 if none);
      ``Redundancy``: mean of ``max(0, 1 - effective_steps / max(1, expansions))`` with
      failures (no correct verified answer) recorded as 1, matching classroom
      convention.
    - ``b_star``: mean ``Ext^(1/L)`` effective branching factor.
    """
    n = len(records)
    if n == 0:
        raise ValueError("records must not be empty")

    acc_hits = 0
    f1_sum = 0.0
    abstain = 0
    hr = 0
    ext_sum = 0.0
    steps_sum = 0.0
    red_sum = 0.0
    bstar_sum = 0.0
    eval_ms_sum = 0.0
    fail_or_budget = 0

    for r in records:
        pred = r.get("pred_answer")
        is_abs = pred is None or (isinstance(pred, str) and is_abstention(pred))
        gold = set(r.get("gold_answers", []))
        preds = set(r.get("pred_answers") or ([] if pred is None else [pred]))
        verified = bool(r.get("path_verified", True))
        L = max(1, int(r.get("max_hop", 4)))

        ext = float(r.get("expansions", 0))
        path_obj = r.get("path") or r.get("best_path") or []
        steps = float(r.get("steps", max(0, len(path_obj) - 1) if path_obj else 0))
        ext_sum += ext
        steps_sum += steps
        eval_ms_sum += float(r.get("elapsed_ms", 0.0))
        bstar_sum += max(1.0, ext) ** (1.0 / L) if ext > 0 else 1.0
        if r.get("budget_exhausted", False):
            fail_or_budget += 1

        if is_abs:
            abstain += 1
            red_sum += 1.0
            continue

        hit = 1 if (pred in gold) else 0
        acc_hits += hit
        tp = len(preds & gold)
        prec = tp / len(preds) if preds else 0.0
        rec = tp / len(gold) if gold else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_sum += f1

        # Hallucination (wrong assertion) over all queries; unverified evidence counts
        # too
        if not hit or not verified:
            hr += 1
            red_sum += 1.0
        else:
            red_sum += max(0.0, min(1.0, 1.0 - steps / max(1.0, ext)))

    non_abs = max(1, n - abstain)
    return {
        "n": n,
        "Acc": round(acc_hits / n, 4),
        "F1": round(f1_sum / n, 4),
        "AbstainRate": round(abstain / n, 4),
        "Coverage": round((n - abstain) / n, 4),
        "SelectiveAcc": round(acc_hits / non_abs, 4),
        "HR": round(hr / n, 4),
        "HR_cond": round((hr / n) / (non_abs / n), 4),
        "Ext": round(ext_sum / n, 3),
        "Steps": round(steps_sum / n, 3),
        "Redundancy": round(red_sum / n, 4),
        "b_star": round(bstar_sum / n, 3),
        "BudgetExhaustedRate": round(fail_or_budget / n, 4),
        "AvgQueryMs": round(eval_ms_sum / n, 3),
    }


def text_f1_em(
    prediction: str,
    gold_answers: Sequence[str],
) -> tuple[float, float, bool]:
    """Compute SQuAD-style normalized token F1 and exact match against any gold answer.

    For scripts without whitespace tokenization (Thai, Chinese, etc.), tokens include
    character bigrams of normalized text so partial overlap is measured meaningfully.
    """
    p_norm = normalize_text(prediction)

    def counters(s: str) -> tuple[Counter, Counter]:
        toks = word_tokens(s)
        wc = Counter(toks)
        compact = s.replace(" ", "")
        if len(compact) >= 2:
            cc = Counter(compact[i : i + 2] for i in range(len(compact) - 1))
        else:
            cc = Counter([compact] if compact else [])
        return wc, cc

    best_f1 = 0.0
    best_em = 0.0
    abstained = is_abstention(prediction)
    for g in gold_answers:
        g_norm = normalize_text(g)
        em = 1.0 if (p_norm == g_norm and p_norm != "") else 0.0
        pw, pc = counters(p_norm)
        gw, gc = counters(g_norm)

        def f1_of(a_c: Counter, b_c: Counter) -> float:
            if not a_c or not b_c:
                return 0.0
            common = sum((a_c & b_c).values())
            sa, sb = sum(a_c.values()), sum(b_c.values())
            prec = common / sa if sa else 0.0
            rec = common / sb if sb else 0.0
            return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        # Multilingual F1: average of word-level and character-bigram F1
        f1 = 0.5 * f1_of(pw, gw) + 0.5 * f1_of(pc, gc)
        if f1 > best_f1:
            best_f1 = f1
        best_em = max(best_em, em)

    # If model abstained, it must not get accidental F1 credit for an empty guess
    if abstained:
        return 0.0, 0.0, True
    return float(best_f1), float(best_em), False


def retrieval_metrics(
    ranked_doc_ids: Sequence[Sequence[str]],
    relevant_doc_sets: Sequence[set[str]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute Recall@K, MRR, and nDCG@5 for ranked retrieval results."""
    if not ranked_doc_ids:
        raise ValueError("Empty retrieval batch")
    out: dict[str, float] = {}
    for k in ks:
        recs = []
        for ranked, rel in zip(ranked_doc_ids, relevant_doc_sets, strict=False):
            if not rel:
                continue
            hits = len(set(ranked[:k]) & rel)
            recs.append(hits / len(rel))
        out[f"Recall@{k}"] = float(np.mean(recs)) if recs else 0.0

    rr_sum = 0.0
    ndcg_sum = 0.0
    valid = 0
    for ranked, rel in zip(ranked_doc_ids, relevant_doc_sets, strict=False):
        if not rel:
            continue
        valid += 1
        rr = 0.0
        for idx, doc_id in enumerate(ranked):
            if doc_id in rel:
                rr = 1.0 / (idx + 1)
                break
        rr_sum += rr

        dcg = 0.0
        for idx, doc_id in enumerate(ranked[:5]):
            if doc_id in rel:
                dcg += 1.0 / np.log2(idx + 2)
        ideal_hits = min(5, len(rel))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0

    out["MRR"] = rr_sum / max(1, valid)
    out["nDCG@5"] = ndcg_sum / max(1, valid)
    out["n_queries"] = valid
    return out
