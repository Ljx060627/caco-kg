"""Offline low-resource RAG benchmark following Report 5's B0/B1/B3/M1/M2/M3 matrix.

Uses real XQuAD parallel questions and passages in four typologically diverse languages
(Chinese, Thai, Vietnamese, Arabic) plus their parallel English passages.

- Retrieval metrics (Recall@5/20, HitRate@5, MRR@10, cross-lingual P-hit@5, Noise@5) are
  measured directly on real retrieval outputs.
- Text generation uses ``OfflineSimulatedLLMClient`` (explicit parameters, deterministic
  per question, zero paid API calls). ``RAGPipeline`` itself is unmodified: contrastive
  encoder training, re-ranking/margin filtering, ``check_text_support`` verification,
  hallucination-warning revision, and abstention are all real code execution.
- Article split by context: indices 0..21 train (encoder, span reader, memory,
  distractors), 22..27 fit-validation for hyperparameter/threshold calibration,
  28..47 frozen test (evaluated once, never used for tuning).
- ``factcheck_min_overlap`` is calibrated ONLY on 0..21 spans; span reader L2,
  lexical weight, margin filter and Chow reject threshold use 22..27 only.
"""

from __future__ import annotations

import json
import logging
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from caco_kg.config import load_yaml
from caco_kg.eval.metrics import text_f1_em
from caco_kg.rag.offline_generator import (
    SPAN_FEATURE_NAMES,
    OfflineSimulatedLLMClient,
    candidate_feature_rows,
    extract_candidate_spans,
    fit_span_ranker,
)
from caco_kg.rag.rag_pipeline import RAGConfig, RAGPipeline
from caco_kg.rag.retrieval import BM25Index, Passage
from caco_kg.utils import configure_logging, normalize_text, read_json, write_json

logger = logging.getLogger("offline_rag")

LANGS = ("zh", "th", "vi", "ar")
LANG_ZH = {"zh": "中文", "th": "泰语", "vi": "越南语", "ar": "阿拉伯语"}
NATIVE_TAG = "native_llm"


def _answers_of(qa: dict[str, Any]) -> list[str]:
    ans = qa.get("answers", [])
    if isinstance(ans, dict):
        return [str(t) for t in ans.get("text", []) if str(t).strip()]
    out = []
    for a in ans:
        if isinstance(a, dict):
            out.append(str(a.get("text", "")))
        else:
            out.append(str(a))
    return [t for t in out if t.strip()]


def load_xquad_structure(
    raw_dir: Path, lang: str
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return per-article paragraph list and qid -> question metadata map."""
    doc = read_json(raw_dir / f"xquad.{lang}.json")
    articles: list[dict[str, Any]] = []
    qmap: dict[str, dict[str, Any]] = {}
    for a_idx, art in enumerate(doc["data"]):
        paras = []
        for p_idx, para in enumerate(art["paragraphs"]):
            ctx = para["context"]
            qids = []
            for qa in para["qas"]:
                qid = qa["id"]
                qids.append(qid)
                qmap[qid] = {
                    "qid": qid,
                    "article_idx": a_idx,
                    "para_idx": p_idx,
                    "question": qa["question"],
                    "answers": _answers_of(qa),
                    "context": ctx,
                    "title": art.get("title", ""),
                }
            paras.append({"context": ctx, "qids": qids})
        articles.append({"title": art.get("title", ""), "paragraphs": paras})
    return articles, qmap


def _overlap_of_span(span: str, ref_text: str) -> float:
    from caco_kg.contrastive.factcheck import content_overlap_ratio

    return content_overlap_ratio(span, ref_text)


def calibrate_min_overlap(
    fit_articles: list[dict[str, Any]], seed: int = 2026
) -> dict[str, Any]:
    """Choose factcheck_min_overlap on training articles only via Youden's J."""
    rng = random.Random(seed)
    fit_texts = [p["context"] for art in fit_articles for p in art["paragraphs"]]
    pos_overlaps: list[float] = []
    neg_overlaps: list[float] = []
    for _ in range(400):
        t1 = rng.choice(fit_texts)
        t2 = rng.choice(fit_texts)
        if t1 == t2:
            continue
        sp = extract_candidate_spans(t1)
        if sp:
            pos_overlaps.append(_overlap_of_span(rng.choice(sp), t1))
        # Fabricate from another article's spans: not sourced from t1
        sp2 = extract_candidate_spans(t2)
        if sp2:
            cand = rng.choice(sp2)
            if normalize_text(cand) not in normalize_text(t1):
                neg_overlaps.append(_overlap_of_span(cand, t1))

    best_t, best_j = 0.35, -1.0
    table = []
    for i in range(1, 20):
        thr = round(i * 0.05, 2)
        tpr = sum(1 for v in pos_overlaps if v >= thr) / max(1, len(pos_overlaps))
        fpr = sum(1 for v in neg_overlaps if v >= thr) / max(1, len(neg_overlaps))
        j_val = tpr - fpr
        table.append({"thr": thr, "TPR": round(tpr, 4), "FPR": round(fpr, 4)})
        if j_val > best_j + 1e-9:
            best_j = j_val
            best_t = thr
    return {
        "selected_factcheck_min_overlap": best_t,
        "criterion": "Youden's J = TPR - FPR on training-split spans (never test)",
        "n_positive_pairs": len(pos_overlaps),
        "n_negative_pairs": len(neg_overlaps),
        "pos_mean_overlap": round(float(np.mean(pos_overlaps)), 4)
        if pos_overlaps
        else 0.0,
        "neg_mean_overlap": round(float(np.mean(neg_overlaps)), 4)
        if neg_overlaps
        else 0.0,
        "grid": table,
    }


def summarize_gen_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    f1s = [r["f1"] for r in rows]
    ems = [r["em"] for r in rows]
    abs_flags = [r["abstained"] for r in rows]
    non_abs = [r for r in rows if not r["abstained"]]
    hr_flags = [(not r["abstained"]) and (r["f1"] < 0.5) for r in rows]
    retr_rows = [r for r in rows if "retr" in r]
    out = {
        "n": n,
        "F1": round(float(np.mean(f1s)), 4),
        "EM": round(float(np.mean(ems)), 4),
        "HR": round(float(np.mean(hr_flags)), 4),
        "AbstainRate": round(float(np.mean(abs_flags)), 4),
        "Coverage": round(1.0 - float(np.mean(abs_flags)), 4),
        "SelectiveF1": round(
            float(np.mean([r["f1"] for r in non_abs])) if non_abs else 0.0, 4
        ),
        "SelectiveEM": round(
            float(np.mean([r["em"] for r in non_abs])) if non_abs else 0.0, 4
        ),
        "Recall@5": round(
            float(np.mean([r["retr"]["HitRate@5"] for r in retr_rows]))
            if retr_rows
            else 0.0,
            4,
        ),
        "Recall@5_set": round(
            float(np.mean([r["retr"]["Recall@5_set"] for r in retr_rows]))
            if retr_rows
            else 0.0,
            4,
        ),
        "MRR@10": round(
            float(np.mean([r["retr"]["MRR@10"] for r in retr_rows]))
            if retr_rows
            else 0.0,
            4,
        ),
        "P_hit@5": round(
            float(np.mean([r["retr"]["P_hit@5"] for r in retr_rows]))
            if retr_rows
            else 0.0,
            4,
        ),
        "Noise@5": round(
            float(np.mean([r["retr"]["Noise@5"] for r in retr_rows]))
            if retr_rows
            else 0.0,
            4,
        ),
        "RevisionTriggerRate": round(
            float(np.mean([1.0 if r.get("revised") else 0.0 for r in rows])), 4
        ),
        "RevisedBetterCount": sum(1 for r in rows if r.get("f1_gain", 0.0) > 0.02),
        "OverCorrectedWorseCount": sum(
            1 for r in rows if r.get("f1_gain", 0.0) < -0.02
        ),
    }
    return out


def _retrieval_stats(
    ranked_ids: list[str], gold_set: set[str], en_gold: set[str]
) -> dict[str, float]:
    top5 = ranked_ids[:5]
    top10 = ranked_ids[:10]
    top20 = ranked_ids[:20]
    rr10 = 0.0
    for idx, d in enumerate(top10):
        if d in gold_set:
            rr10 = 1.0 / (idx + 1)
            break
    return {
        "HitRate@5": 1.0 if (set(top5) & gold_set) else 0.0,
        "Recall@5_set": len(set(top5) & gold_set) / max(1, len(gold_set)),
        "Recall@20_set": len(set(top20) & gold_set) / max(1, len(gold_set)),
        "MRR@10": rr10,
        "P_hit@5": 1.0 if (set(top5) & en_gold) else 0.0,
        "Noise@5": 1.0 - len(set(top5) & gold_set) / max(1, len(top5)),
    }


def paired_bootstrap_diff(
    f1_a: list[float], f1_b: list[float], n_boot: int = 2000, seed: int = 2026
) -> dict[str, float]:
    a = np.asarray(f1_a, dtype=np.float64)
    b = np.asarray(f1_b, dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(a[idx].mean() - b[idx].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return {
        "diff": round(float(a.mean() - b.mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(p, 4),
        "n": n,
    }


TRAIN_IDS = set(range(22))
VAL_IDS = set(range(22, 28))
TEST_IDS = set(range(28, 48))
LW_GRID = (0.0, 0.25, 0.5, 0.75)
L2_GRID = (0.002, 0.01, 0.05)


def _stratified_idx(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})


def _en_ctx_for(
    en_articles: list[dict[str, Any]],
    en_qmap: dict[str, dict[str, Any]],
    qd: dict[str, Any],
) -> str:
    qid = qd["qid"]
    if qid in en_qmap and en_qmap[qid]["context"]:
        return str(en_qmap[qid]["context"])
    a_en = en_articles[qd["article_idx"]]
    return str(
        a_en["paragraphs"][min(qd["para_idx"], len(a_en["paragraphs"]) - 1)]["context"]
    )


def _build_eval_pools(
    arts: list[dict[str, Any]],
    en_articles: list[dict[str, Any]],
    qmap: dict[str, dict[str, Any]],
    article_ids: set[int],
    fit_l_texts: list[str],
    fit_en_texts: list[str],
    lang: str,
    pool_seed: int,
    separate_noise_streams: bool = True,
) -> tuple[list[Passage], list[Passage], list[dict[str, Any]], dict[str, Any]]:
    """Build L-only and bilingual test/val pools with 35% fit-only noise."""
    l_test: list[Passage] = []
    en_test: list[Passage] = []
    q_records: list[dict[str, Any]] = []
    for a_idx in sorted(article_ids):
        art_l = arts[a_idx]
        art_en = en_articles[a_idx]
        for p_idx, p_l in enumerate(art_l["paragraphs"]):
            dl = f"{lang}_c{a_idx}_{p_idx}"
            de = f"en_c{a_idx}_{p_idx}"
            l_test.append(Passage(dl, p_l["context"], art_l["title"], lang, {}))
            en_ctx = (
                art_en["paragraphs"][p_idx]["context"]
                if p_idx < len(art_en["paragraphs"])
                else ""
            )
            en_test.append(Passage(de, en_ctx, art_en["title"], "en", {}))
            for qid in p_l["qids"]:
                qd = qmap.get(qid)
                if qd and qd["answers"]:
                    q_records.append(
                        {
                            "qid": qid,
                            "question": qd["question"],
                            "gold_answers": qd["answers"],
                            "doc_l_id": dl,
                            "doc_en_id": de,
                        }
                    )
    n_gold_pool = len(l_test) + len(en_test)
    noise_ratio = 0.35
    n_noise_total = int(round(n_gold_pool * noise_ratio / (1.0 - noise_ratio)))
    pool_r = random.Random(pool_seed)
    noise_l: list[Passage] = []
    noise_en: list[Passage] = []
    for k in range(n_noise_total):
        if k % 2 == 0:
            noise_l.append(
                Passage(
                    f"noise_{lang}_{k}",
                    pool_r.choice(fit_l_texts),
                    "noise",
                    lang,
                    {"is_noise": True},
                )
            )
        else:
            noise_en.append(
                Passage(
                    f"noise_en_{k}",
                    pool_r.choice(fit_en_texts),
                    "noise",
                    "en",
                    {"is_noise": True},
                )
            )
    pool_bilingual = l_test + en_test + noise_l + noise_en
    pool_r.shuffle(pool_bilingual)
    noise_l_extra: list[Passage] = []
    while len(l_test) + len(noise_l_extra) < len(pool_bilingual):
        noise_l_extra.append(
            Passage(
                f"noiseL2_{len(noise_l_extra)}",
                pool_r.choice(fit_l_texts),
                "noise",
                lang,
                {"is_noise": True},
            )
        )
    pool_l_only = list(l_test) + noise_l_extra
    pool_r.shuffle(pool_l_only)
    info = {
        "n_questions": len(q_records),
        "pool_bilingual_size": len(pool_bilingual),
        "pool_bilingual_noise_ratio": round(
            (len(noise_l) + len(noise_en)) / max(1, len(pool_bilingual)), 4
        ),
        "pool_l_only_size": len(pool_l_only),
    }
    return pool_bilingual, pool_l_only, q_records, info


def _reader_f1_on_cache(
    cache: list[tuple[np.ndarray, np.ndarray]], w: np.ndarray
) -> float:
    vals = [
        float(f1s[int(np.argmax(fmat @ w))]) if len(f1s) else 0.0 for fmat, f1s in cache
    ]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def _retr_stats_for_pool(
    pipe_obj: RAGPipeline,
    qtext: str,
    mode: str,
    gold_bi: set[str],
    en_gold: set[str],
) -> dict[str, float]:
    ids = [r["doc_id"] for r in pipe_obj.retrieve(qtext, mode=mode, top_k=20)]
    return _retrieval_stats(ids, gold_bi, en_gold)


def _selective_rows_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        f1 = r["f1"]
        out.append(
            {
                "f1": f1,
                "em": r["em"],
                "abstained": bool(r["abstained"]),
                "revised": bool(r.get("revised")),
            }
        )
    return out


def _eval_threshold_utility(rows: list[dict[str, Any]], thr: float) -> dict[str, float]:
    """Exact counterfactual selective metrics for revision abstention threshold.

    In ``_evidence_answer`` revision branch, ``rev_min_score`` is used only in
    ``cands[0][0] < self.rev_min_score`` and random draws are seeded per question,
    so rows with ``rev_score >= thr`` produce bit-identical outputs to the base run.
    Utility follows Chow's reject rule: correct (+1), wrong non-abstain (-0.5),
    abstain (0).
    """
    f1s, ems, abs_flags, hrs = [], [], [], []
    for r in rows:
        if r.get("revised") and r.get("rev_score", 0.0) < thr:
            f1s.append(0.0)
            ems.append(0.0)
            abs_flags.append(True)
            hrs.append(False)
        else:
            f1 = float(r["f1"])
            ab = bool(r["abstained"])
            f1s.append(f1)
            ems.append(float(r["em"]))
            abs_flags.append(ab)
            hrs.append((not ab) and f1 < 0.5)
    n = max(1, len(rows))
    non_abs_f1 = [f1 for f1, ab in zip(f1s, abs_flags, strict=False) if not ab]
    util = (
        sum(
            (1.0 if (not ab and f1 >= 0.5) else (-0.5 if not ab else 0.0))
            for f1, ab in zip(f1s, abs_flags, strict=False)
        )
        / n
    )
    return {
        "utility": round(util, 6),
        "F1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
        "EM": round(float(np.mean(ems)), 4) if ems else 0.0,
        "HR": round(sum(hrs) / n, 4),
        "AbstainRate": round(sum(abs_flags) / n, 4),
        "SelectiveF1": round(float(np.mean(non_abs_f1)) if non_abs_f1 else 0.0, 4),
    }


def main() -> None:
    from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher

    configure_logging()
    repo = Path(__file__).resolve().parents[1]
    raw_dir = repo / "data/raw/xquad"
    out_dir = repo / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = load_yaml(repo / "configs/experiments.yaml")
    base_cfg_dict = dict(exp_cfg.get("rag", {}))
    t_start = time.perf_counter()

    # 1. Factcheck lexical-overlap threshold on 0..21 training articles only
    zh_articles_all, _ = load_xquad_structure(raw_dir, "zh")
    thr_info = calibrate_min_overlap(
        [zh_articles_all[i] for i in sorted(TRAIN_IDS)], seed=2026
    )
    min_overlap = float(thr_info["selected_factcheck_min_overlap"])
    write_json(out_dir / "offline_rag_threshold.json", thr_info)
    logger.info("Calibrated factcheck_min_overlap=%s on articles 0..21", min_overlap)

    en_articles, en_qmap = load_xquad_structure(raw_dir, "en")
    system_order = ["B0", "B1", "B3", "M1", "M2", "M3"]
    lang_cal: dict[str, dict[str, Any]] = {}
    val_m3_pool_rows: list[dict[str, Any]] = []

    logger.info("=== Pass A: fit-only calibration (train 0..21, val 22..27) ===")
    for lang in LANGS:
        t0 = time.perf_counter()
        arts, qmap = load_xquad_structure(raw_dir, lang)
        fit_arts = [arts[i] for i in sorted(TRAIN_IDS)]
        val_arts = [arts[i] for i in sorted(VAL_IDS)]
        test_arts = [arts[i] for i in sorted(TEST_IDS)]
        tr_ctx = {
            normalize_text(p["context"]) for a in fit_arts for p in a["paragraphs"]
        }
        va_ctx = {
            normalize_text(p["context"]) for a in val_arts for p in a["paragraphs"]
        }
        te_ctx = {
            normalize_text(p["context"]) for a in test_arts for p in a["paragraphs"]
        }
        if (tr_ctx & va_ctx) or (tr_ctx & te_ctx) or (va_ctx & te_ctx):
            raise RuntimeError(f"Context overlap across splits for {lang}!")

        fit_l_texts = [
            p["context"] for i in sorted(TRAIN_IDS) for p in arts[i]["paragraphs"]
        ]
        fit_en_texts = [
            p["context"]
            for i in sorted(TRAIN_IDS)
            for p in en_articles[i]["paragraphs"]
        ]

        train_pairs: list[tuple[str, str, str]] = []
        memory_pairs: list[tuple[str, str]] = []
        distractor_pool: list[str] = []
        fit_hn: list[list[str]] = []
        tr_bm_ps = [
            Passage(f"tr_{lang}_{a_idx}_{pi}", p["context"], "fit", lang, {})
            for a_idx in sorted(TRAIN_IDS)
            for pi, p in enumerate(arts[a_idx]["paragraphs"])
        ]
        tr_bm = BM25Index(tr_bm_ps)
        for _qid, qd in qmap.items():
            if qd["article_idx"] not in TRAIN_IDS:
                continue
            en_c = _en_ctx_for(en_articles, en_qmap, qd)
            train_pairs.append((qd["question"], qd["context"], en_c))
            if qd["answers"]:
                memory_pairs.append((qd["question"], qd["answers"][0]))
            for sp in extract_candidate_spans(qd["context"]):
                if 2 <= len(sp) <= 20:
                    distractor_pool.append(sp)
            hits = tr_bm.search(qd["question"], top_k=16)
            hns = [
                tr_bm_ps[i].text for i, _ in hits if tr_bm_ps[i].text != qd["context"]
            ][:5]
            if len(hns) < 3:
                hns += [t for t in fit_l_texts[:8] if t != qd["context"]][
                    : 3 - len(hns)
                ]
            fit_hn.append(hns[:5])
        distractor_pool = list(dict.fromkeys(distractor_pool))[:600]
        random.Random(2026 + len(lang)).shuffle(distractor_pool)

        # Fit-val pools (22..27) from fit-train noise only
        pool_v_bi, pool_v_l, v_q_records, _v_info = _build_eval_pools(
            arts,
            en_articles,
            qmap,
            VAL_IDS,
            fit_l_texts,
            fit_en_texts,
            lang,
            pool_seed=777 + len(lang),
        )

        # (a) Span ranker on fit-train 0..21 real BM25 top-5 contexts (no gold injected)
        reader_tr_pool = list(tr_bm_ps) + [
            Passage(
                f"trn_{k}",
                fit_l_texts[(7 * k + 3) % len(fit_l_texts)],
                "noise",
                lang,
                {"is_noise": True},
            )
            for k in range(int(round(len(tr_bm_ps) * 0.35 / 0.65)))
        ]
        reader_tr_bm = BM25Index(reader_tr_pool)
        qpool_tr = [
            qd
            for qd in qmap.values()
            if qd["article_idx"] in TRAIN_IDS and qd["answers"]
        ]
        rng_np = np.random.default_rng(2026)
        sel = rng_np.choice(len(qpool_tr), size=min(360, len(qpool_tr)), replace=False)
        x_parts, y_parts, g_parts = [], [], []
        gi = 0
        for si in sel:
            qd = qpool_tr[int(si)]
            ctx = [
                reader_tr_pool[i].text
                for i, _ in reader_tr_bm.search(qd["question"], top_k=5)
            ]
            rows = candidate_feature_rows(qd["question"], ctx)
            by_s: dict[str, tuple[str, np.ndarray]] = {}
            for sn, sp, fv in rows:
                if sn not in by_s:
                    by_s[sn] = (sp, fv)
            items = list(by_s.values())
            if not items:
                continue
            y = np.array(
                [
                    1.0 if text_f1_em(sp, qd["answers"])[0] >= 0.5 else 0.0
                    for sp, _ in items
                ]
            )
            if y.sum() == 0:
                continue
            x_parts.append(np.array([fv for _, fv in items]))
            y_parts.append(y)
            g_parts.append(np.full(len(items), gi, dtype=np.int64))
            gi += 1
        xtr = np.vstack(x_parts)
        ytr = np.concatenate(y_parts)
        gtr = np.concatenate(g_parts)

        # Fit-val pure reader evaluation on stratified 200-question subset
        bmv = BM25Index(pool_v_bi)
        val_sub_idx = _stratified_idx(len(v_q_records), 200)
        val_cand_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for vi in val_sub_idx:
            rec = v_q_records[vi]
            ctx = [pool_v_bi[i].text for i, _ in bmv.search(rec["question"], top_k=5)]
            crows = candidate_feature_rows(rec["question"], ctx)
            by_s2: dict[str, tuple[str, np.ndarray]] = {}
            for sn, sp, fv in crows:
                if sn not in by_s2:
                    by_s2[sn] = (sp, fv)
            sps = [sp for sp, _ in by_s2.values()]
            fmat = (
                np.array([fv for _, fv in by_s2.values()])
                if by_s2
                else np.zeros((0, len(SPAN_FEATURE_NAMES)))
            )
            f1s = (
                np.array([text_f1_em(sp, rec["gold_answers"])[0] for sp in sps])
                if sps
                else np.zeros(0)
            )
            val_cand_cache.append((fmat, f1s))

        l2_table = []
        best_l2, best_w, best_reader_f1 = 0.01, None, -1.0
        for l2 in L2_GRID:
            w, loss = fit_span_ranker(xtr, ytr, l2=l2, epochs=400, lr=0.04, groups=gtr)
            rf1 = _reader_f1_on_cache(val_cand_cache, w)
            l2_table.append(
                {
                    "l2": l2,
                    "train_loss": loss,
                    "fit_val_pure_reader_f1": rf1,
                    "n_train_groups": len(x_parts),
                }
            )
            if rf1 > best_reader_f1 + 1e-9:
                best_reader_f1, best_l2, best_w = rf1, l2, w

        gen_client = OfflineSimulatedLLMClient(
            memory_pairs=memory_pairs,
            distractor_pool=distractor_pool,
            draft_fabrication_prob=0.32,
            closedbook_guess_prob=0.65,
            closedbook_slip_prob=0.35,
            rev_distractor_prob=0.10,
            span_ranker_weights=best_w,
            rev_min_score=-1e9,
            seed=2026,
        )

        # (b) M1 bilingual contrastive encoder trained on 0..21 with real parallel EN
        # and multi-positive false-negative suppression
        enc_m1 = ContrastiveEncoder(
            hasher=TextHasher(512), proj_dim=512, temperature=0.07, seed=2026
        )
        enc_b3 = ContrastiveEncoder(
            hasher=TextHasher(512), proj_dim=512, temperature=0.07, seed=999
        )

        def mk_cfg(lw: float, fm: float) -> RAGConfig:
            return RAGConfig(
                top_k=int(base_cfg_dict.get("rag_top_k", 5)),
                candidate_k=30,
                rerank_topn=30,
                lexical_weight=lw,
                filter_margin=fm,
                factcheck_min_overlap=min_overlap,
                factcheck_min_sim=float(base_cfg_dict.get("factcheck_min_sim", 0.02)),
                max_context_chars=2000,
            )

        p_m1_cal = RAGPipeline(
            pool_v_bi, mk_cfg(0.25, 999.0), encoder=enc_m1, llm_client=gen_client
        )
        con_stats = p_m1_cal.fit_contrastive(
            train_pairs,
            epochs=8,
            lr=0.01,
            temperature=0.07,
            seed=2026,
            hard_negative_texts=fit_hn,
            cross_lingual=True,
            mask_duplicate_positives=True,
        )

        retr_sub = [v_q_records[i] for i in _stratified_idx(len(v_q_records), 200)]
        lw_tables: dict[str, list[dict[str, Any]]] = {"B3": [], "M1": []}
        best_lw_b3, best_lw_m1 = 0.25, 0.25
        best_key_b3, best_key_m1 = (-1.0, -1.0), (-1.0, -1.0)
        for lw in LW_GRID:
            p_m1_cal.cfg.lexical_weight = lw
            p_b3_cal = RAGPipeline(
                pool_v_bi, mk_cfg(lw, 999.0), encoder=enc_b3, llm_client=gen_client
            )
            p_m1_cal.cfg.lexical_weight = lw
            st_b3 = _eval_retr_summary(p_b3_cal, retr_sub, "contrastive", False)
            st_m1 = _eval_retr_summary(p_m1_cal, retr_sub, "contrastive", False)
            lw_tables["B3"].append({"lw": lw, **st_b3})
            lw_tables["M1"].append({"lw": lw, **st_m1})
            kb = (st_b3["Recall@5_set"], st_b3["P_hit@5"])
            km = (st_m1["Recall@5_set"], st_m1["P_hit@5"])
            if kb > best_key_b3:
                best_key_b3, best_lw_b3 = kb, lw
            if km > best_key_m1:
                best_key_m1, best_lw_m1 = km, lw
            del p_b3_cal

        # (c) M2 filter_margin calibrated on fit-val over quantiles of con-score gaps
        p_m1_cal.cfg.lexical_weight = best_lw_m1
        p_m1_cal.cfg.filter_margin = 999.0
        fm_sub = [v_q_records[i] for i in _stratified_idx(len(v_q_records), 120)]
        all_gaps: list[float] = []
        for rec in fm_sub:
            rr = p_m1_cal.retrieve(rec["question"], mode="contrastive", top_k=5)
            if rr:
                t1 = float(rr[0]["con_score"])
                all_gaps.extend(max(0.0, t1 - float(x["con_score"])) for x in rr[1:])
        qs_gap = [0.05, 0.25, 0.5, 0.75, 0.9] if all_gaps else []
        fm_candidates = [float(np.quantile(all_gaps, qg)) for qg in qs_gap] + [999.0]
        fm_candidates = sorted(set(round(x, 6) for x in fm_candidates))
        fm_table = []
        best_fm, best_m2_key = 999.0, (-1.0, -1.0)
        p_m2_cal = RAGPipeline(
            pool_v_bi,
            mk_cfg(best_lw_m1, 999.0),
            encoder=enc_m1,
            llm_client=gen_client,
        )
        for fm in fm_candidates:
            p_m2_cal.cfg.filter_margin = fm
            f1s, hit5, ret_n = [], [], []
            for rec in fm_sub:
                ans = p_m2_cal.answer(rec["question"], method="contrastive")
                f1s.append(
                    text_f1_em(ans["final_answer"] or "", rec["gold_answers"])[0]
                )
                rr = p_m2_cal.retrieve(rec["question"], mode="contrastive", top_k=5)
                ids = [x["doc_id"] for x in rr]
                st = _retrieval_stats(
                    ids, {rec["doc_l_id"], rec["doc_en_id"]}, {rec["doc_en_id"]}
                )
                hit5.append(st["HitRate@5"])
                ret_n.append(len(ids))
            mf1 = float(np.mean(f1s))
            mhit = float(np.mean(hit5))
            fm_table.append(
                {
                    "filter_margin": round(fm, 4),
                    "M2_fit_val_F1": round(mf1, 4),
                    "HitRate@5_after_filter": round(mhit, 4),
                    "mean_retained@5": round(float(np.mean(ret_n)), 2),
                }
            )
            if mf1 > best_m2_key[0] + 1e-9 or (
                abs(mf1 - best_m2_key[0]) <= 1e-9 and mhit > best_m2_key[1]
            ):
                best_m2_key = (mf1, mhit)
                best_fm = fm

        # (d) Revision abstention threshold pre-pass on fit-val (base t = -1e9)
        p_m23_cal = RAGPipeline(
            pool_v_bi,
            mk_cfg(best_lw_m1, best_fm),
            encoder=enc_m1,
            llm_client=gen_client,
        )
        gen_client.rev_min_score = -1e9
        rev_sub = [v_q_records[i] for i in _stratified_idx(len(v_q_records), 240)]
        for rec in rev_sub:
            r = p_m23_cal.answer(rec["question"], method="caco_full")
            f1, em, ab = text_f1_em(r["final_answer"] or "", rec["gold_answers"])
            val_m3_pool_rows.append(
                {
                    "lang": lang,
                    "f1": f1,
                    "em": em,
                    "abstained": ab,
                    "revised": bool(r.get("revised")),
                    "rev_score": float(gen_client.last_top_span_score),
                }
            )

        lang_cal[lang] = {
            "best_w": best_w,
            "best_l2": best_l2,
            "l2_table": l2_table,
            "lw_b3": best_lw_b3,
            "lw_m1": best_lw_m1,
            "lw_tables": lw_tables,
            "fm_m2": best_fm,
            "fm_table": fm_table,
            "enc_b3": enc_b3,
            "enc_m1": enc_m1,
            "con_stats": con_stats,
            "n_train_pairs": len(train_pairs),
            "n_memory_pairs": len(memory_pairs),
            "memory_pairs": memory_pairs,
            "distractor_pool": distractor_pool,
        }
        logger.info(
            "Fit-cal %s done in %.1fs | l2=%s readerF1=%.4f lwB3=%s lwM1=%s fmM2=%s",
            lang,
            time.perf_counter() - t0,
            best_l2,
            best_reader_f1,
            best_lw_b3,
            best_lw_m1,
            best_fm,
        )

    # Global Chow reject threshold on pooled fit-val M3 revision rows
    rev_scores = [r["rev_score"] for r in val_m3_pool_rows if r["revised"]]
    thr_grid = [-1e9]
    if rev_scores:
        thr_grid += sorted(
            {
                round(float(np.quantile(rev_scores, q)), 4)
                for q in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
            }
        )
    rev_thr_table = [
        {"rev_min_score": t, **_eval_threshold_utility(val_m3_pool_rows, t)}
        for t in thr_grid
    ]
    best_rev_row = max(
        rev_thr_table, key=lambda r: (r["utility"], r["F1"], -r["rev_min_score"])
    )
    chosen_rev_min_score = float(best_rev_row["rev_min_score"])
    logger.info(
        "Calibrated rev_min_score=%s on fit-val "
        "(utility=%.4f F1=%.4f Abstain=%.4f HR=%.4f)",
        chosen_rev_min_score,
        best_rev_row["utility"],
        best_rev_row["F1"],
        best_rev_row["AbstainRate"],
        best_rev_row["HR"],
    )
    # Save fit-calibration summary (no test data) for audit
    write_json(
        out_dir / "offline_rag_fit_calibration.json",
        {
            "split": {
                "train_articles": "0..21",
                "validation_articles": "22..27",
                "test_articles": "28..47",
            },
            "factcheck_min_overlap": min_overlap,
            "rev_min_score_global": chosen_rev_min_score,
            "rev_threshold_table": rev_thr_table,
            "per_language": {
                lang: {
                    "best_l2": c["best_l2"],
                    "l2_table": c["l2_table"],
                    "lw_b3": c["lw_b3"],
                    "lw_m1": c["lw_m1"],
                    "lw_tables": c["lw_tables"],
                    "fm_m2": c["fm_m2"],
                    "fm_table": c["fm_table"],
                    "contrastive": c["con_stats"],
                }
                for lang, c in lang_cal.items()
            },
        },
    )

    # 2. Pass B: ONE frozen-test evaluation on articles 28..47
    logger.info("=== Pass B: frozen test evaluation (28..47, one pass) ===")
    gen_cfg_dict_for_meta: dict[str, Any] = {}
    by_lang_metrics: dict[str, dict[str, dict[str, float]]] = {}
    all_rows_by_sys: dict[str, list[dict[str, Any]]] = {s: [] for s in system_order}
    cases_store: list[dict[str, Any]] = []
    fit_info: dict[str, Any] = {}
    pools_info: dict[str, Any] = {}
    verifier_stats: dict[str, dict[str, float]] = {}

    for lang in LANGS:
        t0 = time.perf_counter()
        c = lang_cal[lang]
        arts, qmap = load_xquad_structure(raw_dir, lang)
        fit_arts = [arts[i] for i in sorted(TRAIN_IDS)]
        fit_l_texts = [p["context"] for a in fit_arts for p in a["paragraphs"]]
        fit_en_texts = [
            p["context"]
            for i in sorted(TRAIN_IDS)
            for p in en_articles[i]["paragraphs"]
        ]
        pool_bilingual, pool_l_only, test_q_records, pool_info = _build_eval_pools(
            arts,
            en_articles,
            qmap,
            TEST_IDS,
            fit_l_texts,
            fit_en_texts,
            lang,
            pool_seed=777,
        )
        test_ctx_norm = {
            normalize_text(p["context"])
            for a in [arts[i] for i in sorted(TEST_IDS)]
            for p in a["paragraphs"]
        }
        overlap_fit_test = len(test_ctx_norm & {normalize_text(t) for t in fit_l_texts})
        pool_info["fit_test_context_overlap"] = overlap_fit_test
        pool_info["test_questions"] = len(test_q_records)
        pool_info["n_train_pairs_from_0_21"] = c["n_train_pairs"]
        pools_info[lang] = pool_info

        gen_client = OfflineSimulatedLLMClient(
            memory_pairs=c["memory_pairs"],
            distractor_pool=c["distractor_pool"],
            draft_fabrication_prob=0.32,
            closedbook_guess_prob=0.65,
            closedbook_slip_prob=0.35,
            rev_distractor_prob=0.10,
            span_ranker_weights=c["best_w"],
            rev_min_score=chosen_rev_min_score,
            seed=2026,
        )

        def mk_cfg_t(lw: float, fm: float) -> RAGConfig:
            return RAGConfig(
                top_k=int(base_cfg_dict.get("rag_top_k", 5)),
                candidate_k=30,
                rerank_topn=30,
                lexical_weight=lw,
                filter_margin=fm,
                factcheck_min_overlap=min_overlap,
                factcheck_min_sim=float(base_cfg_dict.get("factcheck_min_sim", 0.02)),
                max_context_chars=2000,
            )

        rag_b1 = RAGPipeline(pool_l_only, mk_cfg_t(0.25, 999.0), llm_client=gen_client)
        rag_b3 = RAGPipeline(
            pool_bilingual,
            mk_cfg_t(c["lw_b3"], 999.0),
            encoder=c["enc_b3"],
            llm_client=gen_client,
        )
        rag_m1 = RAGPipeline(
            pool_bilingual,
            mk_cfg_t(c["lw_m1"], 999.0),
            encoder=c["enc_m1"],
            llm_client=gen_client,
        )
        rag_m23 = RAGPipeline(
            pool_bilingual,
            mk_cfg_t(c["lw_m1"], c["fm_m2"]),
            encoder=c["enc_m1"],
            llm_client=gen_client,
        )
        fit_info[lang] = {
            "contrastive": c["con_stats"],
            "reader_l2": c["best_l2"],
            "lw_b3": c["lw_b3"],
            "lw_m1": c["lw_m1"],
            "filter_margin_m2": c["fm_m2"],
        }

        nonfaith_caught = nonfaith_total = 0
        faithful_right_wrongly_blocked = faithful_right_total = 0
        nonfaith_drafts_total = 0

        for qrec in test_q_records:
            qid = qrec["qid"]
            qtext = qrec["question"]
            golds = qrec["gold_answers"]
            gold_set_bi = {qrec["doc_l_id"], qrec["doc_en_id"]}
            gold_set_l = {qrec["doc_l_id"]}
            en_gold = {qrec["doc_en_id"]}

            r_b0 = rag_m1.answer(qtext, method=NATIVE_TAG)
            f1, em, ab = text_f1_em(r_b0["final_answer"] or "", golds)
            per_q: dict[str, dict[str, Any]] = {
                "B0": {
                    "qid": qid,
                    "lang": lang,
                    "system": "B0",
                    "question": qtext,
                    "gold": golds[0],
                    "pred": r_b0["final_answer"],
                    "draft": r_b0["draft_answer"],
                    "f1": f1,
                    "em": em,
                    "abstained": ab,
                    "revised": False,
                    "f1_gain": 0.0,
                }
            }

            # Evaluate each distinct retrieval pipeline once per question
            r_b1 = rag_b1.answer(qtext, method="base_vec")
            r_b3 = rag_b3.answer(qtext, method="contrastive")
            r_m1 = rag_m1.answer(qtext, method="contrastive")
            r_m2 = rag_m23.answer(qtext, method="contrastive")
            r_m3 = rag_m23.answer(qtext, method="caco_full")

            retr_cache = {
                "B1": _retr_stats_for_pool(
                    rag_b1, qtext, "base_vec", gold_set_l, en_gold
                ),
                "B3": _retr_stats_for_pool(
                    rag_b3, qtext, "contrastive", gold_set_bi, en_gold
                ),
                "M1": _retr_stats_for_pool(
                    rag_m1, qtext, "contrastive", gold_set_bi, en_gold
                ),
                "M2": _retr_stats_for_pool(
                    rag_m23, qtext, "contrastive", gold_set_bi, en_gold
                ),
            }

            for sys_id, rec in (
                ("B1", r_b1),
                ("B3", r_b3),
                ("M1", r_m1),
                ("M2", r_m2),
                ("M3", r_m3),
            ):
                f1, em, ab = text_f1_em(rec["final_answer"] or "", golds)
                df1, _, _ = text_f1_em(rec.get("draft_answer") or "", golds)
                rstats = retr_cache[sys_id] if sys_id != "M3" else retr_cache["M2"]
                per_q[sys_id] = {
                    "qid": qid,
                    "lang": lang,
                    "system": sys_id,
                    "question": qtext,
                    "gold": golds[0],
                    "pred": rec["final_answer"],
                    "draft": rec["draft_answer"],
                    "revised_answer": rec.get("revised_answer"),
                    "revised": bool(rec.get("revised")),
                    "abstained": ab,
                    "abstain_reason": rec.get("abstain_reason", ""),
                    "f1": f1,
                    "em": em,
                    "draft_f1": df1,
                    "f1_gain": (f1 - df1) if sys_id == "M3" else 0.0,
                    "draft_passed_check": (
                        rec["draft_check"]["passed"] if rec.get("draft_check") else None
                    ),
                    "draft_check_issues": (
                        rec["draft_check"]["issues"] if rec.get("draft_check") else []
                    ),
                    "final_check": rec.get("final_check"),
                    "retrieved_titles_or_ids": [
                        r["doc_id"] for r in rec.get("retrieved", [])
                    ],
                    "retr": rstats,
                }

            for s in system_order:
                all_rows_by_sys[s].append(per_q[s])

            # Verifier counters on M3 (faithfulness relative to retrieved evidence)
            rec3 = r_m3
            draft_ans_norm = normalize_text(rec3.get("draft_answer") or "")
            top_used = list(rec3.get("retrieved", []))[: int(rag_m23.cfg.top_k)]
            texts_used = [
                p.text
                for p in rag_m23.passages
                if p.doc_id in {d["doc_id"] for d in top_used}
            ]
            joined_used = normalize_text(" ".join(texts_used))
            draft_in_evidence = bool(draft_ans_norm and draft_ans_norm in joined_used)
            df1_3 = text_f1_em(rec3.get("draft_answer") or "", golds)[0]
            if not draft_in_evidence:
                nonfaith_total += 1
                nonfaith_drafts_total += 1
                if rec3["draft_check"] and not rec3["draft_check"]["passed"]:
                    nonfaith_caught += 1
            elif df1_3 >= 0.5:
                faithful_right_total += 1
                if rec3["draft_check"] and not rec3["draft_check"]["passed"]:
                    faithful_right_wrongly_blocked += 1

            if (
                lang == "zh"
                and per_q["M3"]["f1"] > max(per_q["M2"]["f1"], per_q["B0"]["f1"]) + 0.2
                and sum(1 for cs in cases_store if not cs.get("case_type")) < 5
            ):
                cases_store.append(
                    {
                        "lang": lang,
                        "qid": qid,
                        "question": qtext,
                        "gold": golds[0],
                        "B0_native": per_q["B0"]["pred"],
                        "B1_l_only": per_q["B1"]["pred"],
                        "M2_no_check": per_q["M2"]["pred"],
                        "M3_draft": per_q["M3"]["draft"],
                        "M3_final": per_q["M3"]["pred"],
                        "M3_revised": per_q["M3"]["revised"],
                        "M3_draft_check_passed": per_q["M3"]["draft_passed_check"],
                        "M3_check_issues": per_q["M3"]["draft_check_issues"],
                        "M3_abstained": per_q["M3"]["abstained"],
                    }
                )
            elif (
                lang == "zh"
                and per_q["M3"]["abstained"]
                and sum(
                    1
                    for cs in cases_store
                    if cs.get("case_type") == "abstention_example"
                )
                < 3
            ):
                cases_store.append(
                    {
                        "lang": lang,
                        "qid": qid,
                        "question": qtext,
                        "gold": golds[0],
                        "B0_native": per_q["B0"]["pred"],
                        "B1_l_only": per_q["B1"]["pred"],
                        "M2_no_check": per_q["M2"]["pred"],
                        "M3_draft": per_q["M3"]["draft"],
                        "M3_final": per_q["M3"]["pred"],
                        "M3_revised": per_q["M3"]["revised"],
                        "M3_draft_check_passed": per_q["M3"]["draft_passed_check"],
                        "M3_check_issues": per_q["M3"]["draft_check_issues"],
                        "M3_abstained": per_q["M3"]["abstained"],
                        "case_type": "abstention_example",
                    }
                )

        # Verifier precision/false-alarm metric (blocked drafts that passed gold F1>=0.5
        # regardless of substring or not is also reported in meta for transparency)
        verifier_stats[lang] = {
            "M3_nonfaithful_drafts_total": nonfaith_total,
            "M3_nonfaithful_caught_by_checker": nonfaith_caught,
            "M3_nonfaithful_detection_recall": round(
                nonfaith_caught / max(1, nonfaith_total), 4
            ),
            "M3_faithful_correct_drafts_total": faithful_right_total,
            "M3_faithful_correct_wrongly_blocked": faithful_right_wrongly_blocked,
            "M3_false_rejection_rate_on_correct_drafts": round(
                faithful_right_wrongly_blocked / max(1, faithful_right_total), 4
            ),
            "M3_all_f1_ge_half_drafts_total": sum(
                1
                for r in all_rows_by_sys["M3"]
                if r["lang"] == lang and r["draft_f1"] >= 0.5
            ),
            "M3_all_f1_ge_half_drafts_blocked": sum(
                1
                for r in all_rows_by_sys["M3"]
                if r["lang"] == lang
                and r["draft_f1"] >= 0.5
                and r["draft_passed_check"] is False
            ),
        }
        gen_cfg_dict_for_meta = mk_cfg_t(c["lw_m1"], c["fm_m2"]).__dict__

        by_lang_metrics[lang] = {}
        for s in system_order:
            rows_l = [r for r in all_rows_by_sys[s] if r["lang"] == lang]
            by_lang_metrics[lang][s] = summarize_gen_rows(rows_l)
        logger.info(
            "Test language %s done in %.1fs | M2 F1=%.3f -> M3 F1=%.3f, "
            "M3 HR=%.3f (M2 HR=%.3f) M3 Abstain=%.3f",
            lang,
            time.perf_counter() - t0,
            by_lang_metrics[lang]["M2"]["F1"],
            by_lang_metrics[lang]["M3"]["F1"],
            by_lang_metrics[lang]["M3"]["HR"],
            by_lang_metrics[lang]["M2"]["HR"],
            by_lang_metrics[lang]["M3"]["AbstainRate"],
        )

    overall = {s: summarize_gen_rows(all_rows_by_sys[s]) for s in system_order}
    m3_f1 = [r["f1"] for r in all_rows_by_sys["M3"]]
    sig = {}
    for ref in system_order:
        if ref == "M3":
            continue
        sig[f"M3_vs_{ref}_F1"] = paired_bootstrap_diff(
            m3_f1, [r["f1"] for r in all_rows_by_sys[ref]]
        )
    # Also M2 vs M1 paired bootstrap on F1 (clean ablation of margin filtering)
    sig["M2_vs_M1_F1"] = paired_bootstrap_diff(
        [r["f1"] for r in all_rows_by_sys["M2"]],
        [r["f1"] for r in all_rows_by_sys["M1"]],
    )
    sig["M1_vs_B3_F1"] = paired_bootstrap_diff(
        [r["f1"] for r in all_rows_by_sys["M1"]],
        [r["f1"] for r in all_rows_by_sys["B3"]],
    )

    retrieval_table: dict[str, dict[str, float]] = {}
    for s in ("B1", "B3", "M1", "M2"):
        rows = all_rows_by_sys[s]
        retrieval_table[s] = {
            "HitRate@5": round(
                float(np.mean([r["retr"]["HitRate@5"] for r in rows])), 4
            ),
            "Recall@5_set": round(
                float(np.mean([r["retr"]["Recall@5_set"] for r in rows])), 4
            ),
            "Recall@20_set": round(
                float(np.mean([r["retr"]["Recall@20_set"] for r in rows])), 4
            ),
            "MRR@10": round(float(np.mean([r["retr"]["MRR@10"] for r in rows])), 4),
            "P_hit@5": round(float(np.mean([r["retr"]["P_hit@5"] for r in rows])), 4),
            "Noise@5": round(float(np.mean([r["retr"]["Noise@5"] for r in rows])), 4),
        }

    system_labels = {
        "B0": "原生 LLM（闭卷受控模拟器）",
        "B1": "普通单语基础向量 RAG (L-only)",
        "B3": "冻结编码器双语 RAG",
        "M1": "微调双语对比编码器 RAG",
        "M2": "M1 + 对比式重排与质量过滤",
        "M3": "M2 + 事实一致性校验与一轮定向修正 (M3)",
    }
    sample_cfg_client = OfflineSimulatedLLMClient(
        memory_pairs=lang_cal["zh"]["memory_pairs"][:2],
        distractor_pool=lang_cal["zh"]["distractor_pool"][:2],
        span_ranker_weights=lang_cal["zh"]["best_w"],
        rev_min_score=chosen_rev_min_score,
        seed=2026,
    ).config_dict()

    result = {
        "meta": {
            "benchmark": (
                "XQuAD parallel test subset "
                "(zh, th, vi, ar) + parallel "
                "English evidence"
            ),
            "data_path": (
                "data/raw/xquad (XQuAD, CC BY-SA 4.0; parallel SQuAD dev translations)"
            ),
            "fit_articles": (
                "0..21 training only (contrastive encoder, span reader, "
                "parametric memory "
                "and distractor pool); 22..27 fit-validation calibration only "
                "(l2, lexical weight, filter margin, Chow reject threshold)"
            ),
            "train_articles": "indices 0..21",
            "val_articles": "indices 22..27",
            "test_articles": (
                "indices 28..47 (frozen evaluation once, after all tuning)"
            ),
            "split_by_article_no_context_overlap": True,
            "generator": sample_cfg_client,
            "generator_parameters": {
                "draft_fabrication_prob": 0.32,
                "closedbook_guess_prob": 0.65,
                "closedbook_slip_prob": 0.35,
                "rev_distractor_prob": 0.10,
                "rev_min_score_calibrated": chosen_rev_min_score,
                "max_context_chars": 2000,
                "span_feature_names": list(SPAN_FEATURE_NAMES),
                "span_ranker_weights_note": (
                    "20-dim linear listwise span ranker fitted on 0..21 "
                    "real BM25 top-5 contexts (no gold injection); "
                    "weights per language in fit_calibration"
                ),
            },
            "note_on_generator": (
                "Offline controlled simulator client injected into RAGPipeline. "
                "Retrieval metrics are exact measurements. Fabrication probability "
                "is fixed a priori (0.32); gold answers are never given to the "
                "generator or used by check_text_support. No external LLM API is "
                "called and API cost is CNY 0."
            ),
            "rag_config": gen_cfg_dict_for_meta,
            "factcheck_min_overlap": min_overlap,
            "rev_threshold_table_fit_val": rev_thr_table,
            "system_labels": system_labels,
            "metrics_definitions": {
                "HR": "非拒答且 F1 < 0.5 的比例（幻觉/事实误答占全部测试题比例）",
                "AbstainRate": "输出 UNKNOWN/证据不足 的比例；与 HR 联合报告防刷指标",
                "Coverage": "1 - AbstainRate",
                "SelectiveF1": "非拒答样本上的平均 F1",
                "F1": "SQuAD 式归一化词元/字 bigram F1（多金标取最优）",
                "Recall@5 (gen table)": "前5篇至少命中1个金标文档的问题比例",
                "HitRate@5 (retrieval table)": "前5篇至少命中1个金标文档的问题比例",
                "Recall@5_set": (
                    "前5篇命中的金标文档数占金标集大小的比例"
                    "（B1金标集={doc_L}，B3/M1/M2金标集={doc_L,doc_en}）"
                ),
                "P_hit@5": "前5篇中包含平行英文金标证据段落的问题比例",
                "Noise@5": "前5篇中非金标文档的占比（M2为过滤后剩余列表的前5）",
                "retrieval_table_basis": (
                    "B1 在等长 L-only 池检索，B3/M1/M2 在双语池检索，"
                    "均取检索器 top-20（M2 含 filter_margin 过滤）后计算各截断指标；"
                    "M3 与 M2 共享检索器"
                ),
            },
            "pools_by_language": pools_info,
            "fit_info": fit_info,
            "python_version": platform.python_version(),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "retrieval_overall": retrieval_table,
        "overall": overall,
        "by_language": by_lang_metrics,
        "verifier_operating_stats": verifier_stats,
        "significance_bootstrap_F1": sig,
    }
    write_json(out_dir / "offline_rag_results.json", result)
    write_json(
        out_dir / "offline_rag_cases.json",
        {
            "illustrative_cases": cases_store,
            "verifier_stats_overall": {
                "n_m3_total": overall["M3"]["n"],
                "M3_nonfaithful_drafts_total": sum(
                    v["M3_nonfaithful_drafts_total"] for v in verifier_stats.values()
                ),
                "M3_nonfaithful_caught_by_checker": sum(
                    v["M3_nonfaithful_caught_by_checker"]
                    for v in verifier_stats.values()
                ),
                "M3_faithful_correct_drafts_total": sum(
                    v["M3_faithful_correct_drafts_total"]
                    for v in verifier_stats.values()
                ),
                "M3_faithful_correct_wrongly_blocked": sum(
                    v["M3_faithful_correct_wrongly_blocked"]
                    for v in verifier_stats.values()
                ),
            },
        },
    )
    print(
        json.dumps(
            {"overall": overall, "retrieval": retrieval_table},
            ensure_ascii=False,
            indent=2,
        )
    )


def _eval_retr_summary(
    pipe_obj: RAGPipeline, recs: list[dict[str, Any]], mode: str, is_b1: bool
) -> dict[str, float]:
    hs, r5s, ph5 = [], [], []
    for rec in recs:
        gold = {rec["doc_l_id"]} if is_b1 else {rec["doc_l_id"], rec["doc_en_id"]}
        ids = [
            r["doc_id"] for r in pipe_obj.retrieve(rec["question"], mode=mode, top_k=5)
        ]
        st = _retrieval_stats(ids, gold, {rec["doc_en_id"]})
        hs.append(st["HitRate@5"])
        r5s.append(st["Recall@5_set"])
        ph5.append(st["P_hit@5"])
    return {
        "HitRate@5": round(float(np.mean(hs)), 4),
        "Recall@5_set": round(float(np.mean(r5s)), 4),
        "P_hit@5": round(float(np.mean(ph5)), 4),
    }


if __name__ == "__main__":
    main()
