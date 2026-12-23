"""Contrastive re-ranking and noise filtering of candidate documents."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher


def rerank_candidates(
    query_text: str,
    candidate_ids: Sequence[str],
    candidate_texts: Sequence[str],
    encoder: ContrastiveEncoder | None = None,
    hasher: TextHasher | None = None,
    top_k: int = 3,
    margin_threshold: float | None = None,
    first_stage_scores: Sequence[float] | None = None,
    first_stage_weight: float = 0.0,
) -> list[dict]:
    """Re-rank candidate documents with contrastive cosine similarity.

    Args:
        query_text: Query string.
        candidate_ids: Candidate identifiers.
        candidate_texts: Candidate text strings aligned with ``candidate_ids``.
        encoder: Trained contrastive encoder (if None, uses unprojected base hasher).
        hasher: Base text hasher fallback.
        top_k: Maximum number of candidates returned.
        margin_threshold: Optional absolute similarity cutoff filtering low-quality
        noise
            (candidates scoring below this threshold are dropped).
        first_stage_scores: Optional initial retrieval scores for hybrid blending.
        first_stage_weight: Blend weight on normalized first-stage score.

    Returns:
        Ranked list of dicts with ``id``, ``text``, ``score``, ``index``.
    """
    if not candidate_ids:
        return []
    if len(candidate_ids) != len(candidate_texts):
        raise ValueError("candidate_ids and candidate_texts length mismatch")

    if encoder is not None:
        q_vec = encoder.encode_queries([query_text])[0]
        d_vecs = encoder.encode_docs(candidate_texts)
        scores = (d_vecs @ q_vec).astype(np.float64)
    else:
        h = hasher or TextHasher()
        q_vec = h.encode(query_text)
        d_mat = h.encode_batch(candidate_texts)
        scores = d_mat @ q_vec

    if first_stage_scores is not None and first_stage_weight > 0.0:
        fs = np.asarray(first_stage_scores, dtype=np.float64)
        if len(fs) == len(scores):
            span = fs.max() - fs.min()
            fs_norm = (fs - fs.min()) / span if span > 1e-12 else np.zeros_like(fs)
            scores = (1.0 - first_stage_weight) * scores + first_stage_weight * fs_norm

    order = sorted(
        range(len(candidate_ids)),
        key=lambda i: (-float(scores[i]), str(candidate_ids[i])),
    )
    out: list[dict] = []
    for i in order:
        sc = float(scores[i])
        if margin_threshold is not None and sc < margin_threshold:
            continue
        out.append(
            {
                "id": candidate_ids[i],
                "text": candidate_texts[i],
                "score": round(sc, 6),
                "index": i,
            }
        )
        if len(out) >= top_k:
            break
    return out
