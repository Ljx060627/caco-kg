"""End-to-end low-resource RAG pipeline with contrastive alignment and revision loop."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.contrastive.factcheck import check_text_support, is_abstention
from caco_kg.llm.client import OpenAICompatibleClient
from caco_kg.rag.retrieval import (
    BaseVectorIndex,
    BM25Index,
    ContrastivePassageIndex,
    Passage,
)

logger = logging.getLogger(__name__)

NATIVE_SYSTEM = (
    "You are a factual question-answering assistant. Answer the user's question in the "
    "language of the question using a short answer phrase (at most 12 words). "
    "If you are not confident you know the factual answer reliably, "
    "output UNKNOWN instead of guessing. "
    'Return ONLY a strict JSON object {"answer": "..."} '
    "with no markdown fences or extra text."
)

RAG_SYSTEM = (
    "You are a strict evidence-grounded reading comprehension model. "
    "Answer the question ONLY using facts stated in the evidence passages. "
    "Copy a concise span (at most 12 words) in the exact wording of the passage. "
    "Do not use outside knowledge. Do not write explanations. "
    "If the passages do not contain the answer, output UNKNOWN. "
    'Return ONLY a strict JSON object {"answer": "..."} '
    "with no markdown fences or extra text."
)


@dataclass
class RAGConfig:
    """Configuration of retrieval, re-ranking, and fact-check thresholds."""

    top_k: int = 3
    candidate_k: int = 50
    rerank_topn: int = 50
    lexical_weight: float = 0.25
    filter_margin: float = 0.22  # drop candidates far below top rerank score
    factcheck_min_overlap: float = 0.15
    factcheck_min_sim: float = 0.02
    max_context_chars: int = 900

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> RAGConfig:
        d = d or {}
        return cls(
            top_k=int(d.get("rag_top_k", d.get("top_k", 3))),
            candidate_k=int(d.get("rag_candidate_k", d.get("candidate_k", 50))),
            rerank_topn=int(d.get("rerank_topn", 50)),
            lexical_weight=float(d.get("lexical_weight", 0.25)),
            filter_margin=float(d.get("filter_margin", 0.22)),
            factcheck_min_overlap=float(d.get("factcheck_min_overlap", 0.15)),
            factcheck_min_sim=float(d.get("factcheck_min_sim", 0.03)),
        )


def parse_answer_json(raw: str) -> str:
    """Extract concise answer string from LLM JSON or plain text response."""
    t = (raw or "").strip()
    if t.startswith("```"):
        lines = [ln for ln in t.splitlines() if not ln.strip().startswith("```")]
        t = "\n".join(lines).strip()
    obj: Any = None
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
        return obj["answer"].strip()
    m = re.search(r'"answer"\s*:\s*"([^"]+)"', t)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if m2:
        try:
            obj2 = json.loads(m2.group(0))
            if isinstance(obj2, dict) and isinstance(obj2.get("answer"), str):
                return obj2["answer"].strip()
        except json.JSONDecodeError as exc:
            logger.debug("Fallback JSON brace extraction failed: %s", exc)
    cleaned = re.sub(r"^(answer|答案)\s*[:：]\s*", "", t, flags=re.IGNORECASE).strip()
    return cleaned[:200]


class RAGPipeline:
    """Implements Report 5's three components over multilingual passage knowledge bases.

    1. Bilingual contrastive semantic encoder (aligns low-resource queries with target
       passages and parallel English passages via InfoNCE with hard negatives).
    2. Contrastive re-ranking + quality filtering of candidate passages (removes noisy
       distractors that share surface tokens but miss the asked relation/attribute).
    3. Fact-consistency verification branch producing explicit hallucination warnings
       and a second LLM call that revises the draft answer against evidence (followed by
       re-verification and abstention fallback if still unsupported).
    """

    def __init__(
        self,
        passages: Sequence[Passage],
        config: RAGConfig | dict[str, Any] | None = None,
        encoder: ContrastiveEncoder | None = None,
        llm_client: OpenAICompatibleClient | None = None,
    ) -> None:
        if isinstance(config, dict):
            merged = dict(config.get("rag", {}))
            merged.update(config.get("live_llm", {}))
            self.cfg = RAGConfig.from_dict(merged)
        else:
            self.cfg = config or RAGConfig()
        self.passages = list(passages)
        self.passage_by_id = {p.doc_id: i for i, p in enumerate(self.passages)}
        self.encoder = encoder or ContrastiveEncoder(
            hasher=TextHasher(256), proj_dim=128, temperature=0.07, seed=2026
        )
        self.llm = llm_client

        self.bm25 = BM25Index(self.passages)
        self.base_vec = BaseVectorIndex(self.passages)
        self.con_index = ContrastivePassageIndex(self.passages, self.encoder)

    def fit_contrastive(
        self,
        train_pairs: Sequence[tuple[str, str, str]],
        hard_negative_texts: Sequence[Sequence[str]] | None = None,
        epochs: int = 80,
        lr: float = 0.05,
        temperature: float = 0.07,
        seed: int = 2026,
        cross_lingual: bool = True,
        mask_duplicate_positives: bool = False,
    ) -> dict[str, Any]:
        """Train encoder on ``(query_L, passage_L, passage_en)`` triplets.

        When ``cross_lingual`` is True (default), each triplet produces both an
        in-language positive pair ``(query_L, passage_L)`` and a cross-lingual pair
        ``(query_L, parallel_en_passage)``. When ``cross_lingual`` is False, only
        in-language pairs ``(query_L, passage_L)`` are trained against same-topic
        hard negatives, which avoids unaligned surface-hash cross-lingual drift.
        """
        self.encoder.temperature = temperature
        queries: list[str] = []
        docs: list[str] = []
        negs: list[list[str]] = []
        rng = random.Random(seed)
        grp_ids: list[int] = []

        for idx, (q_l, doc_l, doc_en) in enumerate(train_pairs):
            hn_base = (
                list(hard_negative_texts[idx])
                if hard_negative_texts and idx < len(hard_negative_texts)
                else []
            )
            neg_source = q_l if not cross_lingual else doc_en[:200]
            if len(hn_base) < 3:
                bm_hits = self.bm25.search(neg_source, top_k=8)
                hn_base.extend(
                    self.passages[i].text
                    for i, _ in bm_hits
                    if self.passages[i].text != doc_l
                )
            hn_base = [h for h in hn_base if h != doc_l and h != doc_en][:6]
            rng.shuffle(hn_base)
            neg_sample = hn_base[:4]

            queries.append(q_l)
            docs.append(doc_l)
            negs.append(neg_sample)
            grp_ids.append(idx)
            if cross_lingual:
                queries.append(q_l)
                docs.append(doc_en)
                negs.append(neg_sample)
                grp_ids.append(idx)

        hist = self.encoder.train(
            queries,
            docs,
            hard_negatives=negs,
            epochs=epochs,
            batch_size=64,
            lr=lr,
            seed=seed,
            mask_duplicate_positives=mask_duplicate_positives,
            positive_group_ids=grp_ids,
        )
        self.con_index.build()
        return {
            "n_train_pairs": len(train_pairs),
            "epochs": epochs,
            "first_loss": round(hist.losses[0], 4),
            "final_loss": round(hist.final_loss, 4),
        }

    def retrieve(
        self,
        question: str,
        mode: str = "contrastive",
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve and optionally contrastively re-rank passages for ``question``."""
        k_out = int(top_k or self.cfg.top_k)
        if mode == "bm25":
            hits = self.bm25.search(question, top_k=k_out)
            return [
                {
                    "doc_id": self.passages[i].doc_id,
                    "text": self.passages[i].text,
                    "title": self.passages[i].title,
                    "score": round(s, 4),
                }
                for i, s in hits
            ]
        if mode == "base_vec":
            hits = self.base_vec.search(question, top_k=k_out)
            return [
                {
                    "doc_id": self.passages[i].doc_id,
                    "text": self.passages[i].text,
                    "title": self.passages[i].title,
                    "score": round(s, 4),
                }
                for i, s in hits
            ]

        # Candidate pool: union of contrastive index top-K and BM25 top-K for re-ranking
        pool_k = min(self.cfg.candidate_k, len(self.passages))
        con_hits = self.con_index.search(question, top_k=pool_k)
        bm_hits = self.bm25.search(question, top_k=min(pool_k, 30))

        pool_ids: list[int] = []
        seen: set[int] = set()
        for i, _ in con_hits + bm_hits:
            if i not in seen:
                seen.add(i)
                pool_ids.append(i)
        pool_ids = pool_ids[: self.cfg.rerank_topn]

        cand_texts = [self.passages[i].text for i in pool_ids]
        q_vec = self.encoder.encode_queries([question])[0].astype(np.float64)
        d_vecs = self.encoder.encode_docs(cand_texts).astype(np.float64)
        con_scores = d_vecs @ q_vec

        bm_scores_raw = np.array(
            [dict(bm_hits).get(i, 0.0) for i in pool_ids], dtype=np.float64
        )
        bmax = float(bm_scores_raw.max()) if len(bm_scores_raw) else 0.0
        bm_norm = bm_scores_raw / bmax if bmax > 0 else np.zeros_like(bm_scores_raw)
        blended = (
            1.0 - self.cfg.lexical_weight
        ) * con_scores + self.cfg.lexical_weight * bm_norm

        order = sorted(range(len(pool_ids)), key=lambda j: (-blended[j], j))
        out: list[dict[str, Any]] = []
        top1_sc = float(con_scores[order[0]]) if order else 0.0
        for j in order:
            # Contrastive quality filter on margin below top candidate (mode
            # contrastive/caco_full)
            c_sc = float(con_scores[j])
            if (
                mode in ("contrastive", "caco_full")
                and c_sc < top1_sc - self.cfg.filter_margin
                and len(out) >= 1
            ):
                continue
            i = pool_ids[j]
            out.append(
                {
                    "doc_id": self.passages[i].doc_id,
                    "text": self.passages[i].text,
                    "title": self.passages[i].title,
                    "score": round(float(blended[j]), 4),
                    "con_score": round(c_sc, 4),
                }
            )
            if len(out) >= (max(k_out, k_out + 3) if mode == "caco_full" else k_out):
                break
        return out[: max(k_out, k_out + 3)] if mode == "caco_full" else out[:k_out]

    def _format_passages(self, passages: Sequence[dict[str, Any]], limit: int) -> str:
        blocks = []
        for idx, p in enumerate(passages[:limit], start=1):
            text = p["text"][: self.cfg.max_context_chars]
            blocks.append(f"[Passage {idx}]\n{text}")
        return "\n\n".join(blocks)

    def _call_llm_answer(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, str, float]:
        """Invoke LLM and parse ``answer`` field. Returns ``(answer, raw_text, el"""
        if self.llm is None:
            raise RuntimeError("LLM client is required for RAG answer generation")
        t0 = time.perf_counter()
        raw, _ = self.llm.complete_raw(system_prompt, user_prompt, max_tokens=120)
        ms = (time.perf_counter() - t0) * 1000.0
        ans = parse_answer_json(raw)
        return ans, raw, ms

    def answer(
        self,
        question: str,
        method: str = "caco_full",
    ) -> dict[str, Any]:
        """Run full QA pipeline for one question under specified ``method``.

        Methods:
        - ``native_llm``: no retrieval, LLM parametric knowledge only.
        - ``bm25``: BM25 top-k passages + LLM generation, no check/revision.
        - ``base_vec``: untrained hashed vector top-k + LLM generation.
        - ``contrastive``: trained contrastive retrieval + re-rank filter + LLM
        generation.
        - ``caco_full``: all of ``contrastive`` plus fact-consistency check,
        hallucination
          prompt feedback, second LLM revision, re-check, and abstention fallback.
        """
        t0 = time.perf_counter()
        rec: dict[str, Any] = {
            "method": method,
            "question": question,
            "retrieved": [],
            "draft_answer": None,
            "revised_answer": None,
            "final_answer": None,
            "revised": False,
            "draft_check": None,
            "final_check": None,
            "abstained": False,
            "abstain_reason": "",
            "hallucination_prompt": "",
            "llm_calls": 0,
        }

        if method == "native_llm":
            ans, raw, _ = self._call_llm_answer(NATIVE_SYSTEM, f"Question: {question}")
            rec["llm_calls"] = 1
            rec["draft_answer"] = ans
            rec["final_answer"] = ans
            rec["raw_draft"] = raw[:500]
            rec["abstained"] = is_abstention(ans)
            rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return rec

        retr_mode = (
            method if method in ("bm25", "base_vec", "caco_full") else "contrastive"
        )
        retrieved = self.retrieve(question, mode=retr_mode, top_k=self.cfg.top_k)
        use_for_draft = retrieved[: self.cfg.top_k]
        rec["retrieved"] = [
            {"doc_id": r["doc_id"], "score": r["score"], "text": r["text"][:220]}
            for r in retrieved
        ]

        ctx_block = self._format_passages(use_for_draft, self.cfg.top_k)
        user_draft = f"Question: {question}\n\nEvidence passages:\n{ctx_block}"
        draft, raw_draft, _ = self._call_llm_answer(RAG_SYSTEM, user_draft)
        rec["llm_calls"] = 1
        rec["draft_answer"] = draft
        rec["raw_draft"] = raw_draft[:500]

        if method != "caco_full":
            rec["final_answer"] = draft
            rec["abstained"] = is_abstention(draft)
            rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return rec

        # Fact-consistency verification branch (never uses gold labels)
        ref_texts = [r["text"] for r in use_for_draft]
        draft_check = check_text_support(
            question,
            draft,
            ref_texts,
            encoder=self.encoder,
            min_overlap=self.cfg.factcheck_min_overlap,
            min_semantic_sim=self.cfg.factcheck_min_sim,
        )
        rec["draft_check"] = draft_check.to_dict()

        if draft_check.passed or is_abstention(draft):
            # Legitimate abstention or verified draft is preserved (never forced to
            # guess)
            rec["final_answer"] = draft
            rec["final_check"] = draft_check.to_dict()
            rec["abstained"] = is_abstention(draft)
            rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return rec

        # Build hallucination warning prompt and invoke model to revise output
        issues_str = "; ".join(draft_check.issues)
        rec["revised"] = True
        rec["hallucination_prompt"] = f"Draft '{draft}' failed fact check: {issues_str}"
        extra_ctx = self._format_passages(
            retrieved, min(len(retrieved), self.cfg.top_k + 3)
        )
        user_fix = (
            f"Question: {question}\n\n"
            f"HALLUCINATION WARNING (from fact-consistency checker): "
            f'The previous draft answer "{draft}" could not be verified. '
            f"Reason: {issues_str}.\n"
            f"INSTRUCTION: Re-read the evidence passages below "
            f"and CORRECT your answer. "
            f"Only output a short span that literally appears in the passages "
            f"and answers the question. If no passage supports a specific answer, "
            f"you MUST output UNKNOWN (do not guess).\n\n"
            f"Evidence passages:\n{extra_ctx}"
        )
        revised, raw_rev, _ = self._call_llm_answer(RAG_SYSTEM, user_fix)
        rec["llm_calls"] = 2
        rec["revised_answer"] = revised
        rec["raw_revised"] = raw_rev[:500]

        rev_check = check_text_support(
            question,
            revised,
            [r["text"] for r in retrieved[: self.cfg.top_k + 3]],
            encoder=self.encoder,
            min_overlap=self.cfg.factcheck_min_overlap,
            min_semantic_sim=self.cfg.factcheck_min_sim,
        )
        rec["final_check"] = rev_check.to_dict()

        if is_abstention(revised):
            rec["final_answer"] = "UNKNOWN"
            rec["abstained"] = True
            rec["abstain_reason"] = "revision_abstained_after_hallucination_warning"
        elif rev_check.passed:
            rec["final_answer"] = revised
            rec["abstained"] = False
        else:
            # Both draft and revised draft failed grounding checks: abstain safely
            rec["final_answer"] = "UNKNOWN"
            rec["abstained"] = True
            rec["abstain_reason"] = "ungrounded_after_two_attempts"

        rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return rec
