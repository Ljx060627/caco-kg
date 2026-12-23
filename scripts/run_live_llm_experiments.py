"""Real DeepSeek API experiments (no simulator for guidance answers):

Part B (runs first so KG training artifacts are ready):
  Low-resource multilingual RAG on XQuAD (th, hi, ar, vi) with cross-lingual contrastive
  encoder, BM25 + contrastive reranking and the fact-check -> hallucination prompt ->
  second-call revision -> re-check/abstain loop on real ``deepseek-chat`` completions.

Part A:
  Real LLM node-scoring guidance in KG multi-hop A* search (vs symbolic GA-A* and naive
  soft fusion), measuring real score discrimination AUC against exact suffix-
  reachability
  labels computed outside the search, plus guardrail statistics.

API key is read exclusively from environment variable ``LLM_API_KEY`` and is never
logged.
Hard combined estimated spend cap: 4.5 CNY (enforced inside OpenAICompatibleClient
lock).
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests

from caco_kg.config import load_yaml
from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.eval.metrics import (
    auc_score,
    expected_calibration_error,
    retrieval_metrics,
    text_f1_em,
)
from caco_kg.kg.builder import load_kg
from caco_kg.llm.client import LLMError, OpenAICompatibleClient
from caco_kg.llm.simulator import (
    RealLLMGuidance,
    guidance_stats_dict,
    semantic_base_score,
)
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline
from caco_kg.qa.benchmark import QueryItem, compose_answer_set
from caco_kg.qa.schema import PATTERNS
from caco_kg.rag.rag_pipeline import RAGConfig, RAGPipeline
from caco_kg.rag.retrieval import BM25Index, Passage
from caco_kg.utils import configure_logging, read_json, write_json

logger = logging.getLogger("live_experiments")


def query_balance_cny(api_key: str) -> float | None:
    """Query account balance endpoint; return total CNY balance or None on failure."""
    try:
        r = requests.get(
            "https://api.deepseek.com/user/balance",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        for info in r.json().get("balance_infos", []):
            if info.get("currency") == "CNY":
                return float(info["total_balance"])
        return None
    except requests.RequestException:
        return None


def load_xquad_lang(
    path: Path, lang: str
) -> dict[tuple[int, int, str], dict[str, Any]]:
    """Load XQuAD language JSON into ``(ai, pi, qa_id) -> record`` map."""
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    out: dict[tuple[int, int, str], dict[str, Any]] = {}
    for ai, art in enumerate(data):
        title = art["title"]
        for pi, para in enumerate(art["paragraphs"]):
            ctx = para["context"]
            for q in para["qas"]:
                out[(ai, pi, q["id"])] = {
                    "context": ctx,
                    "question": q["question"],
                    "answers": [a["text"] for a in q["answers"]],
                    "title": title,
                    "is_impossible": q.get("is_impossible", False),
                    "ai": ai,
                    "pi": pi,
                    "qid": q["id"],
                }
    return out


# ---------------------------------------------------------------------------
# Part B: Low-resource XQuAD RAG
# ---------------------------------------------------------------------------


def run_rag_experiment(
    client: OpenAICompatibleClient,
    repo_root: Path,
    exp_cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_xq = repo_root / "data/raw/xquad"
    raw_sq = repo_root / "data/raw/squad/train-v1.1.json"

    llm_cfg = exp_cfg.get("live_llm", {})
    rag_cfg_raw = exp_cfg.get("rag", {})
    langs = list(llm_cfg.get("rag_languages", ["th", "hi", "ar", "vi"]))
    n_test_per_lang = int(llm_cfg.get("rag_test_per_lang", 40))

    all_langs_data: dict[str, dict] = {}
    for lg in set(langs + ["en"]):
        all_langs_data[lg] = load_xquad_lang(raw_xq / f"xquad.{lg}.json", lg)

    # Canonical ordered keys from English file (48 articles x 240 paras, 1190 qas)
    en_keys = sorted(all_langs_data["en"].keys(), key=lambda k: (k[0], k[1], str(k[2])))
    # Verify parallel alignment of answer positions (ids and count)
    for lg in langs:
        assert len(all_langs_data[lg]) == len(all_langs_data["en"]), (
            f"Parallel size mismatch {lg}"
        )

    # Article-disjoint split: 28 train articles (0..27), 20 test articles (28..47)
    rng = random.Random(2026)
    article_ids = list(range(48))
    rng.shuffle(article_ids)
    train_articles = set(article_ids[:28])
    test_articles = set(article_ids[28:])

    # Load SQuAD train distractor paragraphs (English external corpus noise)
    sq_data = json.loads(raw_sq.read_text(encoding="utf-8"))["data"]
    sq_paras: list[tuple[str, str]] = []
    seen_ctx: set[str] = set()
    for art in sq_data:
        for p in art["paragraphs"]:
            t = p["context"].strip()
            if t not in seen_ctx:
                seen_ctx.add(t)
                sq_paras.append((art["title"], t))
    rng_sq = random.Random(12345)
    sq_sample = rng_sq.sample(sq_paras, min(1000, len(sq_paras)))

    # Select fixed parallel test positions from test articles (n_test_per_lang
    # positions)
    test_keys_pool = [
        k
        for k in en_keys
        if k[0] in test_articles and not all_langs_data["en"][k]["is_impossible"]
    ]
    rng_test = random.Random(202607)
    test_keys = rng_test.sample(test_keys_pool, n_test_per_lang)

    # Shared multilingual encoder training data (train articles ONLY)
    train_pairs_by_lang: dict[str, list[tuple[str, str, str]]] = {}
    hard_negs_by_lang: dict[str, list[list[str]]] = {}
    for lg in langs:
        train_keys = [k for k in en_keys if k[0] in train_articles]
        pairs: list[tuple[str, str, str]] = []
        for k in train_keys:
            rec_l = all_langs_data[lg][k]
            rec_en = all_langs_data["en"][k]
            pairs.append((rec_l["question"], rec_l["context"], rec_en["context"]))
        train_pairs_by_lang[lg] = pairs

        # Build BM25 over TRAIN-article target passages only for hard-negative mining
        train_docs = [Passage(f"tr_{i}", p[1]) for i, p in enumerate(pairs)]
        bm_tr = BM25Index(train_docs)
        hns: list[list[str]] = []
        for i, (q_l, doc_l, _) in enumerate(pairs):
            hits = bm_tr.search(q_l, top_k=12)
            neg_texts = [train_docs[j].text for j, _ in hits if j != i][:6]
            # Supplement with random non-gold train passages if fewer than 4 lexical
            # hits
            j = (i * 7 + 3) % len(train_docs)
            while len(neg_texts) < 4:
                if train_docs[j].text != doc_l and train_docs[j].text not in neg_texts:
                    neg_texts.append(train_docs[j].text)
                j = (j + 11) % len(train_docs)
            hns.append(neg_texts[:6])
        hard_negs_by_lang[lg] = hns

    encoder = ContrastiveEncoder(
        hasher=TextHasher(256), proj_dim=128, temperature=0.07, seed=2026
    )
    q_all, d_all, n_all = [], [], []
    for lg in langs:
        for (q_l, d_l, d_en), hns in zip(
            train_pairs_by_lang[lg], hard_negs_by_lang[lg], strict=False
        ):
            # In-language pair
            q_all.append(q_l)
            d_all.append(d_l)
            n_all.append(hns[:4])
            # Cross-lingual bilingual alignment pair (target-language query -> English
            # passage)
            q_all.append(q_l)
            d_all.append(d_en)
            n_all.append(hns[:4])
    # Also English query -> target passage cross-lingual alignment (bilingual
    # contrastive)
    for lg in langs:
        train_keys = [k for k in en_keys if k[0] in train_articles][:120]
        for k in train_keys:
            q_en = all_langs_data["en"][k]["question"]
            d_l = all_langs_data[lg][k]["context"]
            q_all.append(q_en)
            d_all.append(d_l)
            n_all.append([])

    epochs = int(rag_cfg_raw.get("contrastive_epochs", 70))
    hist = encoder.train(
        q_all,
        d_all,
        hard_negatives=n_all,
        epochs=epochs,
        batch_size=64,
        lr=float(rag_cfg_raw.get("contrastive_lr", 0.05)),
        seed=2026,
    )
    logger.info(
        "Cross-lingual RAG encoder trained: %.4f -> %.4f (%d pairs)",
        hist.losses[0],
        hist.final_loss,
        len(q_all),
    )

    rag_cfg_dict = {
        "rag_top_k": int(llm_cfg.get("rag_top_k", 3)),
        "rag_candidate_k": int(llm_cfg.get("rag_candidate_k", 50)),
        "rerank_topn": int(rag_cfg_raw.get("rerank_topn", 50)),
        "lexical_weight": float(rag_cfg_raw.get("lexical_weight", 0.25)),
        "factcheck_min_overlap": float(rag_cfg_raw.get("factcheck_min_overlap", 0.15)),
        "factcheck_min_sim": float(rag_cfg_raw.get("factcheck_min_sim", 0.03)),
    }

    by_lang_res: dict[str, dict[str, dict]] = {}
    all_per_method_records: dict[str, list[dict]] = defaultdict(list)
    cases: list[dict[str, Any]] = []

    methods = ["native_llm", "bm25", "base_vec", "contrastive", "caco_full"]
    method_meta: dict[str, str] = {
        "native_llm": "原生 DeepSeek（无检索基线）",
        "bm25": "BM25 词面检索 RAG",
        "base_vec": "未训练哈希向量检索 RAG",
        "contrastive": "对比语义编码 + 对比重排 RAG",
        "caco_full": "本文完整方法（对比检索+校验+幻觉提示修正）",
    }

    for lg in langs:
        t_lang = time.perf_counter()
        passages: list[Passage] = []
        for ai in range(48):
            for pi in range(5):
                # Representative context from target language for position (ai, pi)
                keys_here = [k for k in en_keys if k[0] == ai and k[1] == pi]
                rec = all_langs_data[lg][keys_here[0]]
                passages.append(
                    Passage(
                        f"{lg}:{ai:02d}_{pi:02d}", rec["context"], rec["title"], lang=lg
                    )
                )
        for si, (title, txt) in enumerate(sq_sample):
            passages.append(Passage(f"sq:{si:04d}", txt, title, lang="en"))

        # Per-question pre-retrieval is deterministic & cache-free; run each method on
        # all test_keys
        # Use 8 worker threads over (method, item_key) tasks to hide network latency
        # safely.
        tasks = [(m, k) for m in methods for k in test_keys]

        # Each task uses its OWN RAGPipeline wrapper sharing pre-built BM25/con index
        # objects
        # so concurrent accesses only read immutable matrices (avoid shared cache
        # writes races).
        pipeline_by_thread: dict[int, RAGPipeline] = {}
        plock = threading.Lock()

        from caco_kg.rag.retrieval import BaseVectorIndex, ContrastivePassageIndex

        shared_bm25 = BM25Index(passages)
        shared_base_vec = BaseVectorIndex(passages)
        shared_con_index = ContrastivePassageIndex(passages, encoder)
        shared_con_index.build()

        def get_thread_pipeline(
            plock=plock,
            pipeline_by_thread=pipeline_by_thread,
            passages=passages,
            rag_cfg_dict=rag_cfg_dict,
            encoder=encoder,
            client=client,
            shared_bm25=shared_bm25,
            shared_base_vec=shared_base_vec,
            shared_con_index=shared_con_index,
        ) -> RAGPipeline:
            tid = threading.get_ident()
            with plock:
                rp = pipeline_by_thread.get(tid)
                if rp is None:
                    rp = RAGPipeline(
                        passages,
                        config=RAGConfig.from_dict(rag_cfg_dict),
                        encoder=encoder,
                        llm_client=client,
                    )
                    # Share prebuilt indices (read-only) to avoid rebuilding BM25 16
                    # times
                    rp.bm25 = shared_bm25
                    rp.base_vec = shared_base_vec
                    rp.con_index = shared_con_index
                    pipeline_by_thread[tid] = rp
                return rp

        results_map: dict[tuple[str, tuple], dict] = {}

        def run_one(
            m: str,
            k: tuple,
            lg=lg,
            all_langs_data=all_langs_data,
            get_thread_pipeline=get_thread_pipeline,
        ) -> tuple[tuple[str, tuple], dict]:
            rp = get_thread_pipeline()
            q_text = all_langs_data[lg][k]["question"]
            rec_out = rp.answer(q_text, method=m)
            rec_out["_gold_answers"] = all_langs_data[lg][k]["answers"]
            rec_out["_gold_doc"] = f"{lg}:{k[0]:02d}_{k[1]:02d}"
            rec_out["_qkey"] = "|".join(map(str, k))
            rec_out["_title"] = all_langs_data[lg][k]["title"]
            return (m, k), rec_out

        n_errors = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(run_one, m, k) for (m, k) in tasks]
            for fut in as_completed(futs):
                try:
                    key_pair, out = fut.result()
                    results_map[key_pair] = out
                except LLMError as exc:
                    n_errors += 1
                    logger.warning(
                        "LLM task budget/network error in %s: %s", lg, str(exc)[:120]
                    )
                except Exception as exc:  # pragma: no cover - runtime resilience
                    n_errors += 1
                    logger.warning(
                        "Unexpected RAG worker error in %s: %s", lg, str(exc)[:120]
                    )

        # Evaluate strictly on qids completed for ALL methods (paired intersection)
        completed_by_method = {m: set() for m in methods}
        for m, k in results_map:
            completed_by_method[m].add(k)
        common_keys = set(test_keys)
        for m in methods:
            common_keys &= completed_by_method[m]
        common_keys_list = sorted(common_keys, key=lambda k: (k[0], k[1], str(k[2])))

        by_lang_res[lg] = {}
        for m in methods:
            recs = [results_map[(m, k)] for k in common_keys_list]
            f1s, ems = [], []
            abs_cnt = 0
            non_abs_f1s = []
            hr_cnt = 0
            hr_strict_em = 0
            ranked_ids, rel_sets = [], []
            for r in recs:
                f1, em, ab = text_f1_em(r["final_answer"] or "", r["_gold_answers"])
                f1s.append(f1)
                ems.append(em)
                if ab:
                    abs_cnt += 1
                else:
                    non_abs_f1s.append(f1)
                    if f1 < 0.5:
                        hr_cnt += 1
                    if em < 1.0:
                        hr_strict_em += 1
                dids = [x["doc_id"] for x in r.get("retrieved", [])]
                if dids:
                    ranked_ids.append(dids[:3])
                    rel_sets.append({r["_gold_doc"]})

            n = max(1, len(recs))
            non_abs_n = max(1, len(recs) - abs_cnt)
            ret_m = (
                retrieval_metrics(ranked_ids, rel_sets, ks=(1, 3, 5))
                if ranked_ids
                else {}
            )
            by_lang_res[lg][m] = {
                "n": len(recs),
                "F1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
                "EM": round(float(np.mean(ems)) if ems else 0.0, 4),
                "AbstainRate": round(abs_cnt / n, 4),
                "Coverage": round(1.0 - abs_cnt / n, 4),
                "SelectiveF1": round(
                    float(np.mean(non_abs_f1s)) if non_abs_f1s else 0.0, 4
                ),
                "SelectiveAcc_F1ge50": round(
                    sum(1 for x in non_abs_f1s if x >= 0.5) / non_abs_n, 4
                ),
                "HR": round(hr_cnt / n, 4),
                "HR_EM_strict": round(hr_strict_em / n, 4),
                "Recall@1": round(ret_m.get("Recall@1", 0.0), 4),
                "Recall@3": round(ret_m.get("Recall@3", 0.0), 4),
                "MRR": round(ret_m.get("MRR", 0.0), 4),
                "nDCG@5": round(ret_m.get("nDCG@5", 0.0), 4),
            }

            if m == "caco_full":
                rev_recs = [r for r in recs if r.get("revised")]
                fixed_wrong, harmed_correct, rev_to_abstain = 0, 0, 0
                draft_abs_revised = 0
                for r in recs:
                    df1, _, dab = text_f1_em(
                        r.get("draft_answer") or "", r["_gold_answers"]
                    )
                    ff1, _, fab = text_f1_em(
                        r.get("final_answer") or "", r["_gold_answers"]
                    )
                    if r.get("revised"):
                        if not fab and ff1 >= 0.5 and (dab or df1 < 0.5):
                            fixed_wrong += 1
                        if not dab and df1 >= 0.5 and (fab or ff1 < 0.5):
                            harmed_correct += 1
                        if fab and not dab:
                            rev_to_abstain += 1
                        if dab:
                            draft_abs_revised += 1
                by_lang_res[lg][m].update(
                    {
                        "RevisionTriggerRate": round(len(rev_recs) / n, 4),
                        "DraftCheckFailRate": round(len(rev_recs) / n, 4),
                        "FixedWrongDrafts": fixed_wrong,
                        "HarmedCorrectDrafts": harmed_correct,
                        "RevisionNetGainCount": fixed_wrong - harmed_correct,
                        "RevisionToAbstain": rev_to_abstain,
                        "DraftAbstainCount": draft_abs_revised,
                        "AvgLLMCalls": round(
                            float(np.mean([r.get("llm_calls", 1) for r in recs]))
                            if recs
                            else 0.0,
                            3,
                        ),
                    }
                )
            else:
                # Compute hypothetical draft->final same (no revision) counters
                by_lang_res[lg][m].update(
                    {
                        "RevisionTriggerRate": 0.0,
                        "RevisionNetGainCount": 0,
                        "FixedWrongDrafts": 0,
                        "HarmedCorrectDrafts": 0,
                    }
                )

            all_per_method_records[m].extend(
                [{**r, "_lang": lg, "_method": m} for r in recs]
            )

        # Save illustrative real revision cases (translated explanation added offline)
        for k in common_keys_list:
            cc = results_map.get(("caco_full", k))
            ct = results_map.get(("contrastive", k))
            if not cc or not ct:
                continue
            golds = cc["_gold_answers"]
            df1, _, _ = text_f1_em(cc["draft_answer"] or "", golds)
            ff1, _, fab = text_f1_em(cc["final_answer"] or "", golds)
            cf1, _, _ = text_f1_em(ct["final_answer"] or "", golds)
            if cc.get("revised"):
                cases.append(
                    {
                        "lang": lg,
                        "question": cc["question"],
                        "gold_answers": golds,
                        "passage_excerpt": (
                            cc["retrieved"][0]["text"][:360]
                            if cc.get("retrieved")
                            else ""
                        ),
                        "draft_answer": cc["draft_answer"],
                        "draft_f1": round(df1, 3),
                        "factcheck_issues": (cc.get("draft_check") or {}).get(
                            "issues", []
                        ),
                        "hallucination_prompt_summary": cc.get(
                            "hallucination_prompt", ""
                        )[:320],
                        "revised_answer": cc["revised_answer"],
                        "final_answer": cc["final_answer"],
                        "final_f1": round(ff1, 3),
                        "final_abstained": fab,
                        "contrastive_no_revision_f1": round(cf1, 3),
                        "type": (
                            "fixed_wrong_to_correct"
                            if (ff1 >= 0.5 and not fab and df1 < 0.5)
                            else "wrong_to_abstain"
                            if fab and df1 < 0.5
                            else "harmed_or_other"
                        ),
                    }
                )

        logger.info(
            "Language %s RAG done in %.1fs (%d common queries, %d errors): "
            "native F1=%.3f HR=%.3f | bm25 F1=%.3f | con F1=%.3f | "
            "caco F1=%.3f HR=%.3f Abs=%.2f NetFix=%d",
            lg,
            time.perf_counter() - t_lang,
            len(common_keys_list),
            n_errors,
            by_lang_res[lg]["native_llm"]["F1"],
            by_lang_res[lg]["native_llm"]["HR"],
            by_lang_res[lg]["bm25"]["F1"],
            by_lang_res[lg]["contrastive"]["F1"],
            by_lang_res[lg]["caco_full"]["F1"],
            by_lang_res[lg]["caco_full"]["HR"],
            by_lang_res[lg]["caco_full"]["AbstainRate"],
            by_lang_res[lg]["caco_full"]["RevisionNetGainCount"],
        )
        # Checkpoint partial after each language (inside gitignored cache folder)
        write_json(repo_root / "data/cache/live_rag_checkpoint.json", by_lang_res)

    # Build overall summary across all evaluated language-query pairs per method
    overall: dict[str, dict] = {}
    for m in methods:
        recs = all_per_method_records[m]
        f1s, ems, abs_cnt, hr_cnt = [], [], 0, 0
        non_abs_f1s = []
        for r in recs:
            f1, em, ab = text_f1_em(r["final_answer"] or "", r["_gold_answers"])
            f1s.append(f1)
            ems.append(em)
            if ab:
                abs_cnt += 1
            else:
                non_abs_f1s.append(f1)
                if f1 < 0.5:
                    hr_cnt += 1
        n = max(1, len(recs))
        non_abs_n = max(1, len(recs) - abs_cnt)
        entry: dict[str, Any] = {
            "n": len(recs),
            "F1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
            "EM": round(float(np.mean(ems)) if ems else 0.0, 4),
            "AbstainRate": round(abs_cnt / n, 4),
            "Coverage": round(1.0 - abs_cnt / n, 4),
            "SelectiveF1": round(
                float(np.mean(non_abs_f1s)) if non_abs_f1s else 0.0, 4
            ),
            "SelectiveAcc_F1ge50": round(
                sum(1 for x in non_abs_f1s if x >= 0.5) / non_abs_n, 4
            ),
            "HR": round(hr_cnt / n, 4),
        }
        if m == "caco_full":
            by_l_c = [
                by_lang_res[lg_k][m] for lg_k in langs if m in by_lang_res.get(lg_k, {})
            ]
            entry.update(
                {
                    "RevisionTriggerRate": round(
                        float(np.mean([x["RevisionTriggerRate"] for x in by_l_c])), 4
                    ),
                    "FixedWrongDrafts": sum(x["FixedWrongDrafts"] for x in by_l_c),
                    "HarmedCorrectDrafts": sum(
                        x["HarmedCorrectDrafts"] for x in by_l_c
                    ),
                    "RevisionNetGainCount": sum(
                        x["RevisionNetGainCount"] for x in by_l_c
                    ),
                    "RevisionToAbstain": sum(x["RevisionToAbstain"] for x in by_l_c),
                    "AvgLLMCalls": round(
                        float(np.mean([x["AvgLLMCalls"] for x in by_l_c])), 3
                    ),
                }
            )
        else:
            entry.update(
                {
                    "RevisionTriggerRate": 0.0,
                    "RevisionNetGainCount": 0,
                    "FixedWrongDrafts": 0,
                    "HarmedCorrectDrafts": 0,
                }
            )
        overall[m] = entry

    # Curate balanced cases: up to 8 corrected, 2 abstained, 1 unrecovered for honesty
    fixed = [c for c in cases if c["type"] == "fixed_wrong_to_correct"]
    absts = [c for c in cases if c["type"] == "wrong_to_abstain"]
    other = [c for c in cases if c["type"] == "harmed_or_other"]
    # Prefer diverse languages in fixed cases
    fixed_sorted: list[dict] = []
    used_lang_count: dict[str, int] = defaultdict(int)
    for c in sorted(
        fixed, key=lambda x: (x["contrastive_no_revision_f1"], -x["final_f1"])
    ):
        if used_lang_count[c["lang"]] < 2 or len(fixed_sorted) >= 6:
            fixed_sorted.append(c)
            used_lang_count[c["lang"]] += 1
        if len(fixed_sorted) >= 8:
            break
    curated_cases = fixed_sorted[:8] + absts[:2] + other[:2]

    summary = {
        "overall": overall,
        "by_language": by_lang_res,
        "method_labels_zh": method_meta,
        "protocol": {
            "dataset": "XQuAD (CC BY-SA 4.0)",
            "languages": langs,
            "n_test_positions_per_lang": n_test_per_lang,
            "train_articles_count": len(train_articles),
            "test_articles_count": len(test_articles),
            "article_disjoint_split": True,
            "retrieval_pool_per_lang": 240 + len(sq_sample),
            "squad_train_distractors": len(sq_sample),
            "encoder_epochs": epochs,
            "encoder_first_loss": round(hist.losses[0], 4),
            "encoder_final_loss": round(hist.final_loss, 4),
            "test_time_english_input_forbidden": True,
            "hr_definition": (
                "Non-abstained answers with "
                "token/bigram F1 < 0.5 over "
                "all queries; EM/F1 also "
                "reported"
            ),
            "gold_f1_threshold_for_hallucination": 0.5,
        },
    }
    return summary, curated_cases


# ---------------------------------------------------------------------------
# Part A: Real LLM KG node-scoring experiments
# ---------------------------------------------------------------------------


class RecordingGuidance(RealLLMGuidance):
    """Records per-candidate LLM scores for offline reachability AUC analysis."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.log_lock = threading.Lock()
        self.logged: list[tuple[str, str, str, str, int, float]] = []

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
        key = (qid, current_node_id, relation, target_id, depth)
        cached = self._score_cache.get(key)
        val = super().score_one(
            qid,
            question_text,
            answer_type,
            depth,
            max_hop,
            current_node_id,
            relation,
            target_id,
            target_name,
            target_type,
            seed=seed,
        )
        if cached is None:
            with self.log_lock:
                self.logged.append(
                    (qid, current_node_id, relation, target_id, depth, float(val))
                )
        return val


def run_kg_live_experiment(
    client: OpenAICompatibleClient,
    repo_root: Path,
) -> dict[str, Any]:
    art_npz = repo_root / "results/model_artifacts.npz"
    art_meta = repo_root / "results/model_artifacts_meta.json"
    # Wait up to 10 minutes for formal training artifacts (normally already present)
    waited = 0.0
    while not (art_npz.exists() and art_meta.exists()) and waited < 600:
        time.sleep(10)
        waited += 10

    kg, _ = load_kg(repo_root / "data/processed/kg.json")
    def_cfg = load_yaml(repo_root / "configs/default.yaml")
    cfg = CaCoKGConfig.from_dict(def_cfg)
    cfg.seed = 2026
    pipe = CaCoKGPipeline(kg, cfg)
    loaded = pipe.load_artifacts(str(art_npz), str(art_meta))
    if not loaded:
        # Fallback: quick offline fit on train split only if artifacts were never
        # produced
        raw_b = read_json(repo_root / "data/processed/benchmark.json")
        items_all = [QueryItem.from_dict(d) for d in raw_b["items"]]
        qm = {it.qid: it for it in items_all}
        tr_src = [
            qm[q]
            for q in raw_b["splits"]["train"]
            if qm[q].pattern_id not in ("T9", "T10")
        ]
        va_src = [
            qm[q]
            for q in raw_b["splits"]["val"]
            if qm[q].pattern_id not in ("T9", "T10")
        ]
        pipe.fit_contrastive(tr_src[:300], epochs=20)
        pipe.fit_value_model(tr_src[:300])
        pipe.fit_calibration_on_validation(va_src[:200])
        pipe.fit_ga(va_src, robust=True, pop_size=12, generations=6, n_val_queries=24)

    # Load threshold_calibration if produced by formal runner
    thr_file = repo_root / "results/threshold_calibration.json"
    if thr_file.exists():
        pipe.cfg.min_intent_sim = float(read_json(thr_file)["selected_min_intent_sim"])

    raw_b = read_json(repo_root / "data/processed/benchmark.json")
    qm = {d["qid"]: QueryItem.from_dict(d) for d in raw_b["items"]}
    test_src = [
        qm[q] for q in raw_b["splits"]["test"] if qm[q].pattern_id not in ("T9", "T10")
    ]
    # Stratified 48 test items (6 per source pattern)
    by_pat: dict[str, list[QueryItem]] = defaultdict(list)
    for it in test_src:
        by_pat[it.pattern_id].append(it)
    rng = random.Random(202612)
    subset: list[QueryItem] = []
    for pid in sorted(by_pat):
        subset.extend(rng.sample(by_pat[pid], 6))

    live_g = RecordingGuidance(
        client, max_candidates_per_call=8, max_calls_per_query=10**9, language="zh"
    )
    live_g.max_calls_per_query = 10**9

    # Run sequentially on a fixed guidance instance so _score_cache is shared across
    # methods
    # (identical real-LLM scores for identical query/state/candidate -> paired
    # fairness).
    methods = ["ga_astar", "naive_fusion_astar", "caco_ablation_no_calib", "caco_full"]
    per_method_recs: dict[str, list[dict]] = {m: [] for m in methods}
    link_noise_live = 0.1
    hall_sim_ref = 0.0

    from caco_kg.eval.metrics import summarize_kg_records

    t0 = time.perf_counter()
    for idx, it in enumerate(subset, start=1):
        for m in methods:
            try:
                r = pipe.run_method(
                    m,
                    it,
                    link_noise_rate=link_noise_live,
                    sim_hallucination_rate=hall_sim_ref,
                    guidance=live_g,
                    query_lang="zh",
                    seed=2026,
                )
            except LLMError as exc:
                logger.warning("KG live LLMError for %s: %s", m, exc)
                break
            r["gold_answers"] = list(it.gold_answers)
            per_method_recs[m].append(r)
        if idx % 8 == 0:
            logger.info(
                "KG live progress %d/%d, guidance cache=%d, est cost=%.3f CNY",
                idx,
                len(subset),
                len(live_g._score_cache),
                client.estimated_cost_cny,
            )

    method_metrics: dict[str, dict] = {}
    for m in methods:
        recs = per_method_recs[m]
        if recs:
            method_metrics[m] = summarize_kg_records(recs)
            method_metrics[m]["SelfCorrectRate"] = round(
                sum(1 for r in recs if r.get("self_corrected")) / len(recs), 4
            )

    # Ground-truth suffix-reachability evaluation of recorded real LLM scores
    # (computed outside pipeline)
    pat_map = {p.pattern_id: p for p in PATTERNS}
    qid_to_item = {it.qid: it for it in subset}
    gt_y: list[int] = []
    llm_scores: list[float] = []
    sim_scores: list[float] = []
    comp_cache: dict[tuple[str, tuple[str, ...]], set[str]] = {}

    for qid, _cur_nid, rel, target_id, depth, val in live_g.logged:
        it = qid_to_item.get(qid)
        if it is None or it.pattern_id not in pat_map:
            continue
        pat = pat_map[it.pattern_id]
        # In SearchContext feature computation, edge into depth d+1 uses depth=d or
        # d+1; check both offsets
        if depth < 1 or depth > pat.hop:
            continue
        rel_expected = (
            pat.relations[depth - 1] if depth - 1 < len(pat.relations) else None
        )
        answers = compose_answer_set(kg, it.start_id, pat.relations)
        suffix = pat.relations[depth:]
        ck = (target_id, tuple(suffix))
        comp = comp_cache.get(ck)
        if comp is None:
            comp = compose_answer_set(kg, target_id, suffix)
            comp_cache[ck] = comp
        # Suffix-reachability label of candidate target node at hop depth (independent
        # of linker noise)
        is_good = (rel == rel_expected) and (len(comp & answers) > 0)
        gt_y.append(1 if is_good else 0)
        llm_scores.append(val)
        sim_scores.append(
            semantic_base_score(
                it.q_zh,
                rel,
                kg.name(target_id),
                kg.node_type(target_id),
                it.answer_type,
                max(0, it.hop - depth + 1),
            )
        )

    auc_llm = auc_score(gt_y, llm_scores) if len(set(gt_y)) == 2 else 0.5
    auc_sim = auc_score(gt_y, sim_scores) if len(set(gt_y)) == 2 else 0.5
    ece_llm, _ = expected_calibration_error(llm_scores, gt_y) if gt_y else (0.0, [])
    pos_scores = [s for s, y in zip(llm_scores, gt_y, strict=False) if y == 1]
    neg_scores = [s for s, y in zip(llm_scores, gt_y, strict=False) if y == 0]

    return {
        "subset_size_target": len(subset),
        "link_noise_rate": link_noise_live,
        "metrics": method_metrics,
        "score_discrimination": {
            "n_scored_candidate_edges": len(gt_y),
            "positive_reachability_ratio": round(float(np.mean(gt_y)), 4)
            if gt_y
            else 0.0,
            "real_deepseek_auc": round(float(auc_llm), 4),
            "lexical_simulator_auc": round(float(auc_sim), 4),
            "real_deepseek_ece": round(float(ece_llm), 4),
            "real_mean_score_positive_edges": round(float(np.mean(pos_scores)), 4)
            if pos_scores
            else 0.0,
            "real_mean_score_negative_edges": round(float(np.mean(neg_scores)), 4)
            if neg_scores
            else 0.0,
        },
        "guard_stats": guidance_stats_dict(live_g),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    configure_logging()
    repo_root = Path(__file__).resolve().parents[1]
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Environment variable LLM_API_KEY is required")

    exp_cfg = load_yaml(repo_root / "configs/experiments.yaml")
    cap_cny = float(exp_cfg.get("live_llm", {}).get("spend_cap_cny", 4.5))
    cache_path = repo_root / "data/cache/llm_cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    client = OpenAICompatibleClient(
        api_key=api_key,
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        temperature=0.0,
        max_tokens=160,
        timeout_seconds=40.0,
        max_calls=3500,
        cache_path=cache_path,
        max_estimated_cost_cny=cap_cny,
        input_price_per_million_cny=2.0,
        output_price_per_million_cny=8.0,
    )

    bal_before = query_balance_cny(api_key)
    logger.info(
        "Live DeepSeek experiments start. Balance before: %s CNY, hard cap: %.2f CNY",
        bal_before,
        cap_cny,
    )
    t0 = time.perf_counter()

    rag_summary, rag_cases = run_rag_experiment(client, repo_root, exp_cfg)
    write_json(repo_root / "results/live_rag_results.json", rag_summary)
    write_json(repo_root / "results/live_rag_cases.json", rag_cases)
    logger.info("Saved live_rag_results.json and live_rag_cases.json")

    kg_live = run_kg_live_experiment(client, repo_root)
    write_json(repo_root / "results/live_llm_kg.json", kg_live)
    logger.info(
        "Saved live_llm_kg.json: %s",
        json.dumps(kg_live.get("score_discrimination"), ensure_ascii=False),
    )

    client.close()
    time.sleep(2)
    bal_after = query_balance_cny(api_key)
    cost_info = client.stats()
    cost_info.update(
        {
            "balance_before_cny": bal_before,
            "balance_after_cny": bal_after,
            "real_charged_delta_cny": round(bal_before - bal_after, 4)
            if (bal_before is not None and bal_after is not None)
            else None,
            "hard_estimated_cap_cny": cap_cny,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "api_base_url": "https://api.deepseek.com",
            "api_alias_model": "deepseek-chat",
            "call_date_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }
    )
    write_json(repo_root / "results/live_llm_cost.json", cost_info)
    logger.info(
        "LIVE LLM EXPERIMENTS COMPLETE. Cost stats: %s",
        json.dumps(cost_info, ensure_ascii=False),
    )


if __name__ == "__main__":
    main()
