"""Hashed text representation and two-tower contrastive encoder (pure NumPy)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from caco_kg.utils import char_ngrams, stable_hash, word_tokens


class TextHasher:
    """Deterministic signed feature hashing into a dense L2-normalized vector."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 8:
            raise ValueError("hash dimension must be >= 8")
        self.dim = dim
        self._vec_cache: dict[str, np.ndarray] = {}

    def encode(self, text: str) -> np.ndarray:
        """Map ``text`` to a dense ``float32`` vector of length ``dim`` (copied).

        Deterministic text->vector mapping; vectors are memoized on this instance
        and copied on return so callers can never mutate cached state.
        """
        cached = self._vec_cache.get(text)
        if cached is not None:
            return cached.copy()
        vec = np.zeros(self.dim, dtype=np.float32)
        weights: dict[int, float] = {}
        for tok in word_tokens(text):
            idx = stable_hash("w:" + tok, self.dim)
            sign = 1.0 if stable_hash("s:" + tok, 2) == 0 else -1.0
            weights[idx] = weights.get(idx, 0.0) + 1.2 * sign
        for gram in char_ngrams(text, 3, 5):
            idx = stable_hash("c:" + gram, self.dim)
            sign = 1.0 if stable_hash("cs:" + gram, 2) == 0 else -1.0
            weights[idx] = weights.get(idx, 0.0) + 0.5 * sign
        for idx, val in weights.items():
            vec[idx] = val
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        if len(self._vec_cache) >= 80000:
            self._vec_cache.clear()
        self._vec_cache[text] = vec
        return vec.copy()

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a list of texts into an ``(N, dim)`` matrix."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.encode(t) for t in texts]).astype(np.float32)


@dataclass
class ContrastiveHistory:
    """Training loss trace for reproducibility auditing."""

    losses: list[float]
    epochs: int
    final_loss: float


def _l2_normalize_rows(
    mat: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return mat / norms, norms


class ContrastiveEncoder:
    """Two-tower linear contrastive encoder trained with InfoNCE loss in NumPy.

    ``W_q`` maps query hashed features into a shared ``proj_dim`` space; ``W_d`` maps
    document/relation hashed features into the same space. Training pulls positives
    together and pushes both in-batch negatives and explicitly mined hard negatives
    apart, addressing Report 5's weak cross-lingual alignment and noisy negatives.
    """

    def __init__(
        self,
        hasher: TextHasher | None = None,
        proj_dim: int = 128,
        temperature: float = 0.08,
        seed: int = 2026,
    ) -> None:
        self.hasher = hasher or TextHasher(256)
        self.proj_dim = proj_dim
        self.temperature = temperature
        rng = np.random.default_rng(seed)
        base_dim = self.hasher.dim
        scale = 1.0 / np.sqrt(base_dim)
        # Initialize near identity-like orthogonal projection scaled down
        q_eye = np.zeros((proj_dim, base_dim), dtype=np.float64)
        k = min(proj_dim, base_dim)
        q_eye[np.arange(k), np.arange(k)] = 1.0
        self.W_q = (q_eye + rng.normal(0.0, scale * 0.2, q_eye.shape)).astype(
            np.float64
        )
        self.W_d = (q_eye + rng.normal(0.0, scale * 0.2, q_eye.shape)).astype(
            np.float64
        )

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode query texts to L2-normalized ``(N, proj_dim)`` vectors."""
        x = self.hasher.encode_batch(texts).astype(np.float64)
        z = x @ self.W_q.T
        z_norm, _ = _l2_normalize_rows(z)
        return z_norm.astype(np.float32)

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document/edge texts to L2-normalized ``(N, proj_dim)`` vectors."""
        y = self.hasher.encode_batch(texts).astype(np.float64)
        z = y @ self.W_d.T
        z_norm, _ = _l2_normalize_rows(z)
        return z_norm.astype(np.float32)

    def similarity_matrix(
        self,
        query_embs: np.ndarray,
        doc_embs: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarities ``query_embs @ doc_embs.T``."""
        q = np.asarray(query_embs, dtype=np.float64)
        d = np.asarray(doc_embs, dtype=np.float64)
        qn, _ = _l2_normalize_rows(q)
        dn, _ = _l2_normalize_rows(d)
        return qn @ dn.T

    def train(
        self,
        queries: Sequence[str],
        positive_docs: Sequence[str],
        hard_negatives: Sequence[Sequence[str]] | None = None,
        epochs: int = 60,
        batch_size: int = 64,
        lr: float = 0.05,
        seed: int = 2026,
        verbose: bool = False,
        mask_duplicate_positives: bool = False,
        positive_group_ids: Sequence[int] | None = None,
    ) -> ContrastiveHistory:
        """Train ``W_q`` and ``W_d`` with Adam on contrastive InfoNCE loss.

        Args:
            queries: Positive-pair query strings (length N).
            positive_docs: Positive document strings aligned with ``queries``.
            hard_negatives: Optional per-query lists of hard negative doc strings.
            epochs: Number of training epochs.
            batch_size: Mini-batch size.
            lr: Adam learning rate.
            seed: Random seed for shuffling.
            verbose: Whether to log loss occasionally.

        Returns:
            Training loss history (first and final loss can verify convergence).
        """
        if len(queries) != len(positive_docs):
            raise ValueError("queries and positive_docs must have equal length")
        n = len(queries)
        if positive_group_ids is not None and len(positive_group_ids) != n:
            raise ValueError("positive_group_ids must align with queries length")
        pg_arr = (
            np.asarray(positive_group_ids, dtype=np.int64)
            if positive_group_ids is not None
            else None
        )
        if n == 0:
            raise ValueError("training set must not be empty")

        rng = np.random.default_rng(seed)
        q_all = self.hasher.encode_batch(queries).astype(np.float64)
        d_all = self.hasher.encode_batch(positive_docs).astype(np.float64)

        # Pre-encode hard negatives per sample (keep first K per sample for tensor
        # batching)
        k_hard = 0
        if hard_negatives is not None:
            k_hard = min(max((len(h) for h in hard_negatives), default=0), 4)
        hard_arr: np.ndarray | None = None
        if k_hard > 0 and hard_negatives is not None:
            hard_arr = np.zeros((n, k_hard, self.hasher.dim), dtype=np.float64)
            hard_mask = np.zeros((n, k_hard), dtype=bool)
            for i in range(n):
                hs = hard_negatives[i][:k_hard]
                for j, h in enumerate(hs):
                    hard_arr[i, j] = self.hasher.encode(h)
                    hard_mask[i, j] = True
        else:
            hard_mask = np.zeros((n, 0), dtype=bool)

        mwq = np.zeros_like(self.W_q)
        vw_q = np.zeros_like(self.W_q)
        mwd = np.zeros_like(self.W_d)
        vw_d = np.zeros_like(self.W_d)
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        losses: list[float] = []
        tau = max(1e-3, float(self.temperature))

        for ep in range(epochs):
            order = rng.permutation(n)
            ep_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                b = len(idx)
                if b < 2 and k_hard == 0:
                    continue
                Xq = q_all[idx]
                # Candidate docs: positives of the mini-batch plus hard negatives for
                # this batch
                pos_d = d_all[idx]  # (b, base_dim)
                cand_list = [pos_d]
                if hard_arr is not None and k_hard > 0:
                    flat_h = hard_arr[idx].reshape(-1, self.hasher.dim)
                    flat_m = hard_mask[idx].reshape(-1)
                    valid_h = flat_h[flat_m]
                    if len(valid_h) > 0:
                        cand_list.append(valid_h)
                Yd = np.vstack(cand_list)  # (C, base_dim)

                Zq = Xq @ self.W_q.T
                Eq, nq_norm = _l2_normalize_rows(Zq)
                Zd = Yd @ self.W_d.T
                Ed, nd_norm = _l2_normalize_rows(Zd)

                logits = (Eq @ Ed.T) / tau
                if (pg_arr is not None or mask_duplicate_positives) and b > 1:
                    # False-negative suppression: parallel translations sharing a
                    # group id and exact duplicate passages are never mutual negatives.
                    ign = np.zeros_like(logits, dtype=bool)
                    if pg_arr is not None:
                        same_g = pg_arr[idx][:, None] == pg_arr[idx][None, :]
                        ign[:, :b] |= same_g
                    if mask_duplicate_positives:
                        pd_mat = pos_d[:, None, :]
                        dup = np.linalg.norm(pd_mat - pos_d[None, :, :], axis=-1) < 1e-9
                        ign[:, :b] |= dup
                    np.fill_diagonal(ign, False)
                    logits = np.where(ign, -1e9, logits)
                logits -= logits.max(axis=1, keepdims=True)
                exp_l = np.exp(logits)
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                loss = float(
                    -np.mean(
                        np.log(np.maximum(probs[np.arange(b), np.arange(b)], 1e-12))
                    )
                )
                ep_loss += loss
                batches += 1

                dlogits = probs.copy()
                dlogits[np.arange(b), np.arange(b)] -= 1.0
                dlogits /= b * tau

                dEq = dlogits @ Ed
                dEd = dlogits.T @ Eq

                dZq = (dEq - Eq * np.sum(dEq * Eq, axis=1, keepdims=True)) / nq_norm
                dZd = (dEd - Ed * np.sum(dEd * Ed, axis=1, keepdims=True)) / nd_norm

                gWq = dZq.T @ Xq
                gWd = dZd.T @ Yd

                step += 1
                for param, grad, m_arr, v_arr in (
                    (self.W_q, gWq, mwq, vw_q),
                    (self.W_d, gWd, mwd, vw_d),
                ):
                    m_arr[:] = b1 * m_arr + (1.0 - b1) * grad
                    v_arr[:] = b2 * v_arr + (1.0 - b2) * (grad * grad)
                    m_hat = m_arr / (1.0 - b1**step)
                    v_hat = v_arr / (1.0 - b2**step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

            mean_loss = ep_loss / max(1, batches)
            losses.append(mean_loss)
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                import logging

                logging.getLogger(__name__).info(
                    "Contrastive epoch %d/%d: loss=%.4f", ep + 1, epochs, mean_loss
                )

        return ContrastiveHistory(losses=losses, epochs=epochs, final_loss=losses[-1])
