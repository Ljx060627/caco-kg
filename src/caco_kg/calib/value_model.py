"""Logistic regression path value model implemented in pure NumPy."""

from __future__ import annotations

import numpy as np


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], 0, 60)))
    ex = np.exp(np.clip(x[~pos], -60, 0))
    out[~pos] = ex / (1.0 + ex)
    return out


class LogisticValueModel:
    """L2-regularized logistic regression on standardized feature vectors."""

    def __init__(self, l2: float = 0.05, lr: float = 0.15, epochs: int = 250) -> None:
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.src_mu: np.ndarray | None = None
        self.src_sigma: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticValueModel:
        """Fit on raw feature matrix ``X`` (N, D) and binary labels ``y`` (N,)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("X and y must be non-empty and have matching length")
        self.src_mu = X.mean(axis=0)
        self.src_sigma = np.maximum(X.std(axis=0), 1e-3)
        Z = (X - self.src_mu) / self.src_sigma

        n, d = Z.shape
        w = np.zeros(d, dtype=np.float64)
        b = float(np.log((y.mean() + 1e-3) / (1.0 - y.mean() + 1e-3)))
        mw = np.zeros_like(w)
        vw = np.zeros_like(w)
        mb = 0.0
        vb = 0.0
        step = 0
        b1, b2 = 0.9, 0.999
        for _ in range(self.epochs):
            logits = Z @ w + b
            p = sigmoid_np(logits)
            grad_z = (p - y) / n
            gw = Z.T @ grad_z + self.l2 * w / n
            gb = float(grad_z.sum())
            step += 1
            mw = b1 * mw + (1 - b1) * gw
            vw = b2 * vw + (1 - b2) * (gw * gw)
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * (gb * gb)
            w -= self.lr * (mw / (1 - b1**step)) / (np.sqrt(vw / (1 - b2**step)) + 1e-8)
            b -= self.lr * (mb / (1 - b1**step)) / (np.sqrt(vb / (1 - b2**step)) + 1e-8)

        self.w = w
        self.b = b
        return self

    def logits_on_z(self, Z: np.ndarray) -> np.ndarray:
        """Compute logits on already-standardized feature matrix ``Z``."""
        if self.w is None:
            raise RuntimeError("Model must be fit before inference")
        Z = np.asarray(Z, dtype=np.float64)
        return Z @ self.w + self.b

    def proba_on_z(self, Z: np.ndarray) -> np.ndarray:
        """Predict probabilities from standardized coordinates."""
        return sigmoid_np(self.logits_on_z(Z))

    def proba_raw(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities from raw features assuming source distribution."""
        if self.src_mu is None or self.src_sigma is None:
            raise RuntimeError("Model must be fit before inference")
        Z = (np.asarray(X, dtype=np.float64) - self.src_mu) / self.src_sigma
        return self.proba_on_z(Z)
