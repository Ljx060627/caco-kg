"""Few-shot feature and score calibration strategies (pure NumPy).

Strategies for controlled comparison on the same base value model and same support set:
- ``none``: uncalibrated source normalization and temperature T=1.
- ``support_bn``: naive mean/std re-estimation on tiny support set (Report 4 BN lesson).
- ``sample_cov``: full sample covariance CORAL/whitening on tiny support (Report 4
  covariance-whitening overfitting lesson; tiny ridge solely to keep Cholesky defined).
- ``shrink``: shrinkage FMC mean/variance + diagonal CORAL alignment residual (DAR).
- ``caco_full``: cross-validation-guarded calibration portfolio that chooses on 2-fold
  support CV NLL among:
    (a) temperature-only calibration on source-normalized logits,
    (b) shrinkage FMC + DAR transform with temperature scaling (no prototype),
    (c) full shrinkage FMC + DAR + gated prototype adaptive update (PAU) + temperature.
  This prevents small-sample covariance/prototype overfitting from silently degrading
  calibration, directly implementing Report 4's shrinkage-and-gating lesson.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from caco_kg.calib.value_model import LogisticValueModel, sigmoid_np

STRATEGY_NAMES = ("none", "support_bn", "sample_cov", "shrink", "caco_full")


@dataclass
class CalibParams:
    """Hyperparameters of few-shot calibration (fixed a priori / tuned on val only)."""

    tau_mu: float = 4.0  # shrinkage strength for mean: lambda = tau / (K + tau)
    tau_var: float = 4.0  # shrinkage strength for variance
    tau_dar: float = 6.0  # residual source-prior blend in z-space
    tau_gate: float = 4.0  # prototype gate tau: g = K / (K + tau_gate)
    proto_blend: float = 0.18  # centered perturbation weight of prototype score
    temp_reg: float = 0.05  # penalty on log(T)^2 to regularize temperature toward 1
    min_temp: float = 0.35
    max_temp: float = 6.0


def neg_log_likelihood(logits: np.ndarray, y: np.ndarray) -> float:
    """Binary cross-entropy loss from raw logits."""
    eps = 1e-12
    p = np.clip(sigmoid_np(logits), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_temperature(
    logits: np.ndarray,
    y: np.ndarray,
    temp_reg: float = 0.05,
    min_temp: float = 0.35,
    max_temp: float = 6.0,
) -> float:
    """Fit scalar temperature minimizing NLL + ``temp_reg * log(T)^2`` (prior T=1)."""
    if len(logits) < 2 or len(np.unique(y)) < 2:
        return 1.0
    grid = np.geomspace(min_temp, max_temp, 60)
    best_t = 1.0
    best_val = float("inf")
    for t in grid:
        val = neg_log_likelihood(logits / t, y) + temp_reg * float(np.log(t) ** 2)
        if val < best_val:
            best_val = val
            best_t = float(t)
    fine = np.linspace(max(min_temp, best_t * 0.85), min(max_temp, best_t * 1.15), 21)
    for t in fine:
        val = neg_log_likelihood(logits / t, y) + temp_reg * float(np.log(t) ** 2)
        if val < best_val:
            best_val = val
            best_t = float(t)
    return best_t


class CalibratedValueAdapter:
    """Adapt a fitted ``LogisticValueModel`` to a target few-shot support set."""

    def __init__(
        self,
        base_model: LogisticValueModel,
        params: CalibParams | None = None,
    ) -> None:
        if (
            base_model.w is None
            or base_model.src_mu is None
            or base_model.src_sigma is None
        ):
            raise ValueError("base_model must be fitted before constructing adapter")
        self.base = base_model
        self.params = params or CalibParams()
        self.Z_pos_proto_src: np.ndarray | None = None
        self.Z_neg_proto_src: np.ndarray | None = None
        self.selected_mode: str = "none"
        self.temperature: float = 1.0
        self.dar_alpha: float = 0.0
        self.mu_eff: np.ndarray | None = None
        self.sig_eff: np.ndarray | None = None
        self.cov_matrix: np.ndarray | None = None
        self.pos_proto_z: np.ndarray | None = None
        self.neg_proto_z: np.ndarray | None = None
        self.use_prototype: bool = False

    def set_source_prototypes(
        self,
        Z_pos: np.ndarray | None,
        Z_neg: np.ndarray | None,
    ) -> None:
        """Register source positive/negative prototypes in standardized space."""
        self.Z_pos_proto_src = Z_pos
        self.Z_neg_proto_src = Z_neg

    def _mu_sig_for_shrink(self, X_sup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        n_pos_est = max(1.0, float((X_sup.shape[0]) / 2.0))
        lam_mu = p.tau_mu / (n_pos_est + p.tau_mu)
        lam_var = p.tau_var / (n_pos_est + p.tau_var)
        mu_sup = X_sup.mean(axis=0)
        sig_sup = np.sqrt(X_sup.var(axis=0) + 1e-4)
        mu_eff = (1.0 - lam_mu) * mu_sup + lam_mu * self.base.src_mu
        sig_eff = np.sqrt(
            (1.0 - lam_var) * sig_sup**2 + lam_var * self.base.src_sigma**2
        )
        return mu_eff, np.maximum(sig_eff, 1e-3)

    def _transform_shrink(
        self,
        X: np.ndarray,
        mu_eff: np.ndarray,
        sig_eff: np.ndarray,
        dar_alpha: float,
    ) -> np.ndarray:
        Z_target = (X - mu_eff) / sig_eff
        Z_source = (X - self.base.src_mu) / self.base.src_sigma
        return (1.0 - dar_alpha) * Z_target + dar_alpha * Z_source

    @staticmethod
    def _proto_logits(
        Z: np.ndarray, p_pos: np.ndarray, p_neg: np.ndarray
    ) -> np.ndarray:
        d_pos = np.sum((Z - p_pos) ** 2, axis=1)
        d_neg = np.sum((Z - p_neg) ** 2, axis=1)
        proto = (d_neg - d_pos) / max(1.0, Z.shape[1] * 0.5)
        return proto - float(np.mean(proto))  # center: never shift LR intercept mean

    def _build_proto_centroids(
        self,
        Z_sup: np.ndarray,
        y_sup: np.ndarray,
        k_eff: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        pos_mask = y_sup >= 0.5
        neg_mask = ~pos_mask
        if not pos_mask.any() or not neg_mask.any():
            return None, None
        gate = k_eff / (k_eff + self.params.tau_gate)
        p_pos_s = Z_sup[pos_mask].mean(axis=0)
        p_neg_s = Z_sup[neg_mask].mean(axis=0)
        src_p = self.Z_pos_proto_src if self.Z_pos_proto_src is not None else p_pos_s
        src_n = self.Z_neg_proto_src if self.Z_neg_proto_src is not None else p_neg_s

        def agree(a: np.ndarray, b: np.ndarray) -> float:
            denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
            cos = float(np.dot(a, b)) / denom
            return 0.5 + 0.5 * max(-1.0, min(1.0, cos))

        g_pos = gate * agree(p_pos_s, src_p)
        g_neg = gate * agree(p_neg_s, src_n)
        return (1.0 - g_pos) * src_p + g_pos * p_pos_s, (
            1.0 - g_neg
        ) * src_n + g_neg * p_neg_s

    def _compute_logits_for_mode(
        self,
        X: np.ndarray,
        mode: str,
        mu_eff: np.ndarray,
        sig_eff: np.ndarray,
        dar_alpha: float,
        p_pos: np.ndarray | None,
        p_neg: np.ndarray | None,
    ) -> np.ndarray:
        if mode == "temperature_only":
            Z = (X - self.base.src_mu) / self.base.src_sigma
            return self.base.logits_on_z(Z)
        Z = self._transform_shrink(X, mu_eff, sig_eff, dar_alpha)
        logits = self.base.logits_on_z(Z)
        if mode == "full_proto_temp" and p_pos is not None and p_neg is not None:
            proto = self._proto_logits(Z, p_pos, p_neg)
            scale = float(np.std(logits)) / (float(np.std(proto)) + 1e-6)
            logits = logits + self.params.proto_blend * scale * proto
        return logits

    def fit_on_support(
        self,
        X_sup: np.ndarray,
        y_sup: np.ndarray,
        strategy: str = "caco_full",
    ) -> CalibratedValueAdapter:
        """Fit calibration parameters for one strategy on few-shot support data."""
        if strategy not in STRATEGY_NAMES:
            raise ValueError(f"Unknown calibration strategy: {strategy}")
        X_sup = np.asarray(X_sup, dtype=np.float64)
        y_sup = np.asarray(y_sup, dtype=np.float64).reshape(-1)
        if len(X_sup) == 0:
            raise ValueError("Support set cannot be empty")

        p = self.params
        self.strategy = strategy
        self.cov_matrix = None
        self.use_prototype = False
        self.dar_alpha = 0.0
        self.temperature = 1.0

        mu_src, sig_src = self.base.src_mu, self.base.src_sigma
        mu_sup = X_sup.mean(axis=0)
        sig_sup = np.maximum(np.sqrt(X_sup.var(axis=0) + 1e-4), 1e-4)

        if strategy == "none":
            self.selected_mode = "none"
            self.mu_eff, self.sig_eff = mu_src.copy(), sig_src.copy()
            return self

        if strategy == "support_bn":
            self.selected_mode = "support_bn"
            self.mu_eff, self.sig_eff = mu_sup.copy(), sig_sup.copy()
            return self

        if strategy == "sample_cov":
            self.selected_mode = "sample_cov"
            diff = X_sup - mu_sup
            cov_sup = (diff.T @ diff) / max(1, len(X_sup) - 1) + 1e-3 * np.eye(
                X_sup.shape[1]
            )
            L_sup = np.linalg.cholesky(cov_sup)
            cov_src = np.diag(sig_src**2) + 1e-3 * np.eye(len(sig_src))
            L_src = np.linalg.cholesky(cov_src)
            self.cov_matrix = L_src @ np.linalg.inv(L_sup)
            self.mu_eff = mu_sup.copy()
            self.sig_eff = sig_src.copy()
            return self

        k_eff = max(1.0, len(X_sup) / 2.0)
        dar_alpha = p.tau_dar / (k_eff + p.tau_dar)

        if strategy == "shrink":
            mu_eff, sig_eff = self._mu_sig_for_shrink(X_sup)
            self.mu_eff, self.sig_eff, self.dar_alpha = mu_eff, sig_eff, dar_alpha
            self.selected_mode = "shrink_dar_only"
            return self

        # strategy == "caco_full": 2-fold CV selection over guarded candidate portfolio
        modes = ("temperature_only", "shrink_dar_temp", "full_proto_temp")
        rng = np.random.default_rng(12345)
        idx_pos = np.where(y_sup >= 0.5)[0]
        idx_neg = np.where(y_sup < 0.5)[0]
        rng.shuffle(idx_pos)
        rng.shuffle(idx_neg)
        fold_a = np.concatenate([idx_pos[::2], idx_neg[::2]])
        fold_b = np.concatenate([idx_pos[1::2], idx_neg[1::2]])
        folds = [(fold_a, fold_b), (fold_b, fold_a)]
        temp_reg_eff = p.temp_reg * (8.0 / max(1.0, k_eff))

        cv_scores: dict[str, float] = {m: 0.0 for m in modes}
        n_folds_valid = 0
        if len(fold_a) >= 4 and len(fold_b) >= 4:
            n_folds_valid = 2
            for tr_idx, va_idx in folds:
                Xtr, ytr = X_sup[tr_idx], y_sup[tr_idx]
                Xva, yva = X_sup[va_idx], y_sup[va_idx]
                mu_f, sig_f = self._mu_sig_for_shrink(Xtr)
                p_pos_f, p_neg_f = self._build_proto_centroids(
                    self._transform_shrink(Xtr, mu_f, sig_f, dar_alpha), ytr, k_eff
                )
                for m in modes:
                    l_tr = self._compute_logits_for_mode(
                        Xtr, m, mu_f, sig_f, dar_alpha, p_pos_f, p_neg_f
                    )
                    t_f = fit_temperature(
                        l_tr, ytr, temp_reg_eff, p.min_temp, p.max_temp
                    )
                    l_va = self._compute_logits_for_mode(
                        Xva, m, mu_f, sig_f, dar_alpha, p_pos_f, p_neg_f
                    )
                    cv_scores[m] += neg_log_likelihood(l_va / t_f, yva)
            for m in modes:
                cv_scores[m] /= n_folds_valid
            # Guard against tiny CV noise chasing complex models: prefer simpler mode
            # on ties
            chosen_mode = min(
                modes,
                key=lambda m: (round(cv_scores[m], 4), modes.index(m)),
            )
        else:
            chosen_mode = "temperature_only"

        self.selected_mode = chosen_mode
        mu_eff, sig_eff = self._mu_sig_for_shrink(X_sup)
        self.mu_eff, self.sig_eff, self.dar_alpha = mu_eff, sig_eff, dar_alpha
        if chosen_mode == "temperature_only":
            self.mu_eff, self.sig_eff, self.dar_alpha = (
                mu_src.copy(),
                sig_src.copy(),
                1.0,
            )
        else:
            Z_sup_eff = self._transform_shrink(X_sup, mu_eff, sig_eff, dar_alpha)
            self.use_prototype = chosen_mode == "full_proto_temp"
            if self.use_prototype:
                self.pos_proto_z, self.neg_proto_z = self._build_proto_centroids(
                    Z_sup_eff, y_sup, k_eff
                )
            l_sup = self._compute_logits_for_mode(
                X_sup,
                chosen_mode,
                self.mu_eff,
                self.sig_eff,
                self.dar_alpha,
                self.pos_proto_z,
                self.neg_proto_z,
            )
            self.temperature = fit_temperature(
                l_sup, y_sup, temp_reg_eff, p.min_temp, p.max_temp
            )
            if chosen_mode == "temperature_only":
                self.temperature = fit_temperature(
                    self.base.logits_on_z(self.base_z_source(X_sup)),
                    y_sup,
                    temp_reg_eff,
                    p.min_temp,
                    p.max_temp,
                )
        self.cv_scores = {k: round(v, 4) for k, v in cv_scores.items()}
        return self

    def base_z_source(self, X: np.ndarray) -> np.ndarray:
        """Project raw features using source mean/std."""
        return (X - self.base.src_mu) / self.base.src_sigma

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Map raw features into calibrated standardized space."""
        X = np.asarray(X, dtype=np.float64)
        if self.cov_matrix is not None:
            return (X - self.mu_eff) @ self.cov_matrix.T
        if (
            self.strategy in ("none", "temperature_only")
            or self.selected_mode == "temperature_only"
        ):
            return self.base_z_source(X)
        Z_target = (X - self.mu_eff) / self.sig_eff
        if self.strategy == "support_bn":
            return Z_target
        Z_source = self.base_z_source(X)
        return (1.0 - self.dar_alpha) * Z_target + self.dar_alpha * Z_source

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated probability that candidate belongs to a valuable path."""
        Z = self.transform(X)
        logits = self.base.logits_on_z(Z)
        if (
            self.use_prototype
            and self.pos_proto_z is not None
            and self.neg_proto_z is not None
        ):
            proto = self._proto_logits(Z, self.pos_proto_z, self.neg_proto_z)
            scale = float(np.std(logits)) / (float(np.std(proto)) + 1e-6)
            logits = logits + self.params.proto_blend * scale * proto
        return sigmoid_np(logits / self.temperature)
