"""Offline low-resource RAG benchmark following Report 5's B0/B1/B3/M1/M2/M3 matrix.

Uses real XQuAD parallel questions and passages in four typologically diverse languages
(Chinese, Thai, Vietnamese, Arabic) plus their parallel English passages.

- Retrieval metrics (Recall@5/20, HitRate@5, MRR@10, cross-lingual P-hit@5, Noise@5) are
  measured directly on real retrieval outputs.
- Text generation uses ``OfflineSimulatedLLMClient`` (explicit parameters, deterministic
  per question, zero paid API calls). ``RAGPipeline`` itself is unmodified: contrastive
  encoder training, re-ranking/margin filtering, ``check_text_support`` verification,
  hallucination-warning revision, and abstention are all real code execution.
- ``factcheck_min_overlap`` is calibrated ONLY on training-split positive/negative
pairs.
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
    OfflineSimulatedLLMClient,
    extract_candidate_spans,
)
from caco_kg.rag.rag_pipeline import RAGConfig, RAGPipeline
from caco_kg.rag.retrieval import Passage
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


def main() -> None:
    from caco_kg.utils import configure_logging as _cfg_log

    _cfg_log()
    configure_logging()
    repo = Path(__file__).resolve().parents[1]
    raw_dir = repo / "data/raw/xquad"
    out_dir = repo / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = load_yaml(repo / "configs/experiments.yaml")
    t_start = time.perf_counter()

    # Calibrate factcheck_min_overlap once on zh training-split spans (conservative
    # text check)
    zh_articles_all, _ = load_xquad_structure(raw_dir, "zh")
    fit_zh = zh_articles_all[:28]
    thr_info = calibrate_min_overlap(fit_zh, seed=2026)
    min_overlap = float(thr_info["selected_factcheck_min_overlap"])
    write_json(out_dir / "offline_rag_threshold.json", thr_info)
    logger.info(
        "Calibrated factcheck_min_overlap=%s on train split (%s)",
        min_overlap,
        thr_info["criterion"],
    )

    base_cfg_dict = dict(exp_cfg.get("rag", {}))
    # Explicit RAGConfig fields: rag_top_k=5, candidate_k=30, filter_margin=0.22
    gen_cfg = RAGConfig(
        top_k=int(base_cfg_dict.get("rag_top_k", 5)),
        candidate_k=30,
        rerank_topn=30,
        lexical_weight=float(base_cfg_dict.get("lexical_weight", 0.25)),
        filter_margin=float(base_cfg_dict.get("filter_margin", 0.22)),
        factcheck_min_overlap=min_overlap,
        factcheck_min_sim=float(base_cfg_dict.get("factcheck_min_sim", 0.02)),
    )

    system_order = ["B0", "B1", "B3", "M1", "M2", "M3"]
    by_lang_metrics: dict[str, dict[str, dict[str, float]]] = {}
    all_rows_by_sys: dict[str, list[dict[str, Any]]] = {s: [] for s in system_order}
    cases_store: list[dict[str, Any]] = []
    fit_info: dict[str, Any] = {}
    pools_info: dict[str, Any] = {}
    verifier_stats: dict[str, dict[str, float]] = {}

    # Preload English parallel articles
    en_articles, en_qmap = load_xquad_structure(raw_dir, "en")
    fit_article_ids = set(range(28))
    test_article_ids = set(range(28, 48))

    for lang in LANGS:
        t0 = time.perf_counter()
        arts, qmap = load_xquad_structure(raw_dir, lang)
        fit_arts = [arts[i] for i in sorted(fit_article_ids)]
        test_arts = [arts[i] for i in sorted(test_article_ids)]
        # Verify article context non-overlap between fit and test (no leakage)
        fit_ctx_norm = {
            normalize_text(p["context"]) for a in fit_arts for p in a["paragraphs"]
        }
        test_ctx_norm = {
            normalize_text(p["context"]) for a in test_arts for p in a["paragraphs"]
        }
        overlap_ctx = fit_ctx_norm & test_ctx_norm
        if overlap_ctx:
            raise RuntimeError(
                f"Data leakage: {len(overlap_ctx)} contexts shared across fit/test!"
            )

        # Build contrastive training triplets (q_L, passage_L, parallel passage_en) on
        # FIT articles only
        train_pairs: list[tuple[str, str, str]] = []
        memory_pairs: list[tuple[str, str]] = []
        distractor_pool: list[str] = []
        for qid, qd in qmap.items():
            if qd["article_idx"] not in fit_article_ids:
                continue
            q_en_info = en_qmap.get(qid)
            en_ctx = q_en_info["context"] if q_en_info else ""
            if not en_ctx:
                # Fallback: locate paragraph by article/paragraph index in English
                # article
                a_en = en_articles[qd["article_idx"]]
                p_en = a_en["paragraphs"][
                    min(qd["para_idx"], len(a_en["paragraphs"]) - 1)
                ]
                en_ctx = p_en["context"]
            train_pairs.append((qd["question"], qd["context"], en_ctx))
            if qd["answers"]:
                memory_pairs.append((qd["question"], qd["answers"][0]))
            for sp in extract_candidate_spans(qd["context"]):
                if 2 <= len(sp) <= 20:
                    distractor_pool.append(sp)
        distractor_pool = list(dict.fromkeys(distractor_pool))[:600]
        lang_offsets = {"zh": 1, "th": 2, "vi": 3, "ar": 4}
        rng = random.Random(2026 + lang_offsets.get(lang, 0))
        rng.shuffle(distractor_pool)

        gen_client = OfflineSimulatedLLMClient(
            memory_pairs=memory_pairs,
            distractor_pool=distractor_pool,
            draft_fabrication_prob=0.32,
            closedbook_guess_prob=0.65,
            closedbook_slip_prob=0.35,
            rev_distractor_prob=0.10,
            seed=2026,
        )

        # Build bilingual (L/P) and L-only retrieval pools from TEST articles + fit-
        # noise
        l_test_passages: list[Passage] = []
        en_test_passages: list[Passage] = []
        test_q_records: list[dict[str, Any]] = []
        for a_idx in sorted(test_article_ids):
            art_l = arts[a_idx]
            art_en = en_articles[a_idx]
            for p_idx, p_l in enumerate(art_l["paragraphs"]):
                doc_l_id = f"{lang}_c{a_idx}_{p_idx}"
                doc_en_id = f"en_c{a_idx}_{p_idx}"
                l_test_passages.append(
                    Passage(doc_l_id, p_l["context"], art_l["title"], lang, {})
                )
                en_ctx = (
                    art_en["paragraphs"][p_idx]["context"]
                    if p_idx < len(art_en["paragraphs"])
                    else ""
                )
                en_test_passages.append(
                    Passage(doc_en_id, en_ctx, art_en["title"], "en", {})
                )
                for qid in p_l["qids"]:
                    if qid not in qmap or not qmap[qid]["answers"]:
                        continue
                    qd = qmap[qid]
                    test_q_records.append(
                        {
                            "qid": qid,
                            "question": qd["question"],
                            "gold_answers": qd["answers"],
                            "doc_l_id": doc_l_id,
                            "doc_en_id": doc_en_id,
                            "gold_en_context": en_ctx,
                        }
                    )

        n_gold_pool = len(l_test_passages) + len(en_test_passages)
        noise_ratio = 0.35
        n_noise_total = int(round(n_gold_pool * noise_ratio / (1.0 - noise_ratio)))
        noise_l: list[Passage] = []
        noise_en: list[Passage] = []
        pool_r = random.Random(777)
        fit_l_texts = [p["context"] for a in fit_arts for p in a["paragraphs"]]
        fit_en_texts = [
            p["context"]
            for i in sorted(fit_article_ids)
            for p in en_articles[i]["paragraphs"]
        ]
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

        pool_bilingual = l_test_passages + en_test_passages + noise_l + noise_en
        pool_r.shuffle(pool_bilingual)
        # L-only pool of equal total size (same size, L-language only)
        noise_l_extra: list[Passage] = []
        while len(l_test_passages) + len(noise_l_extra) < len(pool_bilingual):
            noise_l_extra.append(
                Passage(
                    f"noiseL2_{len(noise_l_extra)}",
                    pool_r.choice(fit_l_texts),
                    "noise",
                    lang,
                    {"is_noise": True},
                )
            )
        pool_l_only = list(l_test_passages) + noise_l_extra
        pool_r.shuffle(pool_l_only)

        pools_info[lang] = {
            "n_test_questions": len(test_q_records),
            "n_train_pairs": len(train_pairs),
            "pool_bilingual_size": len(pool_bilingual),
            "pool_bilingual_noise_ratio": round(
                (len(noise_l) + len(noise_en)) / len(pool_bilingual), 4
            ),
            "pool_l_only_size": len(pool_l_only),
            "fit_test_context_overlap": len(overlap_ctx),
        }

        # Pipelines:
        # B0: native (uses rag_m2m3 with native_llm)
        # B1: L-only pool, base_vec (untrained hashed vectors), no rerank filter, no
        # check
        # B3: bilingual pool, FROZEN (untrained) contrastive encoder, no margin filter
        # (top-5)
        # M1: bilingual pool, TRAINED contrastive encoder, no margin filter (top-5)
        # M2: M1 + contrastive score rerank & margin filter (filter_margin from config)
        # M3: M2 + fact-consistency check + 1-round hallucination-warning revision +
        # abstention
        from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher

        trained_encoder = ContrastiveEncoder(
            hasher=TextHasher(256), proj_dim=128, temperature=0.07, seed=2026
        )
        cfg_m1 = RAGConfig(**{**gen_cfg.__dict__, "filter_margin": 999.0})
        rag_m1 = RAGPipeline(
            pool_bilingual, cfg_m1, encoder=trained_encoder, llm_client=gen_client
        )
        con_stats = rag_m1.fit_contrastive(
            train_pairs, epochs=30, lr=0.06, temperature=0.07, seed=2026
        )
        frozen_encoder = ContrastiveEncoder(
            hasher=TextHasher(256), proj_dim=128, temperature=0.07, seed=999
        )
        rag_b3 = RAGPipeline(
            pool_bilingual, cfg_m1, encoder=frozen_encoder, llm_client=gen_client
        )
        rag_m2m3 = RAGPipeline(
            pool_bilingual, gen_cfg, encoder=trained_encoder, llm_client=gen_client
        )
        rag_b1 = RAGPipeline(pool_l_only, gen_cfg, llm_client=gen_client)

        fit_info[lang] = {"contrastive": con_stats}

        mode_by_sys = {
            "B1": (rag_b1, "base_vec", False),
            "B3": (rag_b3, "contrastive", True),
            "M1": (rag_m1, "contrastive", True),
            "M2": (rag_m2m3, "contrastive", False),
            "M3": (rag_m2m3, "contrastive", True),
        }

        # Verifier ground-truth counters for M3 (non-faithful = draft not substring of
        # evidence)
        m3_rows: list[dict[str, Any]] = []
        nonfaith_caught = 0
        nonfaith_total = 0
        faithful_right_wrongly_blocked = 0
        faithful_right_total = 0

        for qrec in test_q_records:
            qid = qrec["qid"]
            qtext = qrec["question"]
            golds = qrec["gold_answers"]
            gold_set_bi = {qrec["doc_l_id"], qrec["doc_en_id"]}
            en_gold = {qrec["doc_en_id"]}
            per_q: dict[str, dict[str, Any]] = {}

            # B0 native closed-book (uses rag_m1 llm client)
            r_b0 = rag_m1.answer(qtext, method=NATIVE_TAG)
            f1, em, ab = text_f1_em(r_b0["final_answer"] or "", golds)
            row_b0 = {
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
            per_q["B0"] = row_b0

            for sys_id, (pipe_obj, mode, _is_full) in mode_by_sys.items():
                meth_name = (
                    "caco_full"
                    if sys_id == "M3"
                    else ("contrastive" if mode == "contrastive" else "base_vec")
                )
                rec = pipe_obj.answer(qtext, method=meth_name)
                f1, em, ab = text_f1_em(rec["final_answer"] or "", golds)
                retr_top20 = [
                    r["doc_id"] for r in pipe_obj.retrieve(qtext, mode=mode, top_k=20)
                ]
                rel_set = gold_set_bi if sys_id != "B1" else {qrec["doc_l_id"]}
                rstats = _retrieval_stats(retr_top20, rel_set, en_gold)
                df1, _, _ = (
                    text_f1_em(rec.get("draft_answer") or "", golds)
                    if rec.get("draft_answer") is not None
                    else (0.0, 0.0, False)
                )
                row = {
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
                per_q[sys_id] = row

                if sys_id == "M3":
                    m3_rows.append(row)
                    draft_ans = normalize_text(rec.get("draft_answer") or "")
                    top_used = list(rec.get("retrieved", []))[: gen_cfg.top_k]
                    texts_used = [
                        pipe_obj.passages[pipe_obj.passage_by_id[d["doc_id"]]].text
                        for d in top_used
                        if d["doc_id"] in pipe_obj.passage_by_id
                    ]
                    joined_used = normalize_text(" ".join(texts_used))
                    draft_in_evidence = bool(draft_ans and draft_ans in joined_used)
                    if not draft_in_evidence:
                        nonfaith_total += 1
                        if rec["draft_check"] and not rec["draft_check"]["passed"]:
                            nonfaith_caught += 1
                    elif df1 >= 0.5:
                        faithful_right_total += 1
                        if rec["draft_check"] and not rec["draft_check"]["passed"]:
                            faithful_right_wrongly_blocked += 1

            for s in system_order:
                all_rows_by_sys[s].append(per_q[s])

            # Collect illustrative contrastive cases (B0 or M2 wrong, M3
            # better/corrected)
            if (
                lang == "zh"
                and per_q["M3"]["f1"] > max(per_q["M2"]["f1"], per_q["B0"]["f1"]) + 0.2
                and len(cases_store) < 8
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
            # Also keep a couple of honest non-improved cases to avoid cherry-picking
            # narrative
            if (
                lang == "zh"
                and per_q["M3"]["abstained"]
                and len(cases_store) < 10
                and len(cases_store) >= 5
                and sum(1 for c in cases_store if c.get("M3_abstained")) < 2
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
        }

        by_lang_metrics[lang] = {}
        for s in system_order:
            rows_l = [r for r in all_rows_by_sys[s] if r["lang"] == lang]
            by_lang_metrics[lang][s] = summarize_gen_rows(rows_l)
        logger.info(
            (
                "Language %s done in %.1fs | "
                "M2 F1=%.3f -> M3 F1=%.3f, M3 "
                "HR=%.3f (M2 HR=%.3f)"
            ),
            lang,
            time.perf_counter() - t0,
            by_lang_metrics[lang]["M2"]["F1"],
            by_lang_metrics[lang]["M3"]["F1"],
            by_lang_metrics[lang]["M3"]["HR"],
            by_lang_metrics[lang]["M2"]["HR"],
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

    # Separate retrieval-only table (pure retrieval quality independent of generator)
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
                "indices 0..27 (contrastive "
                "encoder training & simulated "
                "parametric memory)"
            ),
            "test_articles": "indices 28..47 (frozen evaluation only)",
            "split_by_article_no_context_overlap": True,
            "generator": OfflineSimulatedLLMClient().config_dict(),
            "note_on_generator": (
                "Offline controlled simulator client injected into RAGPipeline. "
                "Retrieval metrics are exact measurements. Fabrication probability "
                "is fixed a priori; gold answers are never given to the generator. "
                "No external LLM API is called."
            ),
            "rag_config": gen_cfg.__dict__,
            "system_labels": system_labels,
            "metrics_definitions": {
                "HR": "非拒答且 F1 < 0.5 的比例（幻觉/事实误答占全部测试题比例）",
                "AbstainRate": "输出 UNKNOWN/证据不足 的比例；与 HR 联合报告防刷指标",
                "Coverage": "1 - AbstainRate",
                "SelectiveF1": "非拒答样本上的平均 F1",
                "Recall@5 (gen table)": "前5篇至少命中1个金标文档的问题比例",
                "HitRate@5 (retrieval table)": "前5篇至少命中1个金标文档的问题比例",
                "Recall@5_set": "前5篇命中的金标文档数占金标总数的比例",
                "P_hit@5": "前5篇中包含金标英文平行证据 P 语版本的问题比例",
                "Noise@5": "前5篇中非金标文档的占比",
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
                "n_m3_total": sum(
                    v["M3_nonfaithful_drafts_total"] for v in verifier_stats.values()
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


if __name__ == "__main__":
    main()
