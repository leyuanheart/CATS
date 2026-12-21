"""Subset utility estimators for CATS.

Provides closed-form analytical LOOCV ridge utilities with high-dimensional EBIC
complexity penalties (Chen & Chen, Biometrika 2008), as well as legacy 5-fold CV
utilities (strictly in-fold standardized) for ablation studies.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

__all__ = ["SubsetUtility"]


class SubsetUtility:
    """Unified cached subset utility evaluator for regression and classification.

    Parameters
    ----------
    X : ndarray of shape (n, p)
        Design matrix.
    y : ndarray of shape (n,)
        Target vector (continuous for regression, discrete labels for classification).
    task : {'regression', 'classification'}
        Learning task type.
    mode : {'hierarchical_ebic', 'poly2_ebic', 'linear_ebic', 'linear_cv', 'logistic_l1'}
        Utility estimator mode. Default is ``'hierarchical_ebic'``, which evaluates
        an orthogonalized 3-level basis hierarchy (linear, additive quadratic, and
        pairwise interactions) via exact closed-form Ridge LOOCV and penalizes
        feature count with high-dimensional EBIC.
    ebic_gamma : float, default 0.35
        EBIC sparsity exponent in ``[0, 1]`` (Chen & Chen, 2008).
    max_inter_k : int, default 10
        Maximum subset cardinality for evaluating explicit pairwise interactions.
    max_n : int, default 2000
        If ``n > max_n``, draw a stratified/uniform subsample of size ``max_n``
        for fast search evaluation.
    estimator_C : float, default 0.05
        Regularization inverse strength when ``mode='logistic_l1'``.
    random_state : int, default 42
        Random seed for subsampling and CV splits.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        task: str = "regression",
        mode: str = "hierarchical_ebic",
        ebic_gamma: float = 0.35,
        nl_block_scale: float = 0.5,
        inter_pen_factor: float = 0.6,
        lam_scale: float = 1.0,
        max_inter_k: int = 10,
        max_n: int = 2000,
        estimator_C: float = 0.05,
        random_state: int = 42,
    ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
        if y.ndim != 1 or len(y) != X.shape[0]:
            raise ValueError(f"y must be 1D with length {X.shape[0]}, got shape {y.shape}")
        if X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError(f"Need at least n>=2 and p>=1, got shape {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values.")
        n_orig, p = X.shape

        rng = np.random.RandomState(random_state)
        if n_orig > max_n:
            if task == "classification":
                classes, counts = np.unique(y, return_counts=True)
                idx_list = []
                for cls, cnt in zip(classes, counts):
                    cls_idx = np.where(y == cls)[0]
                    take = max(2, min(len(cls_idx), int(round(max_n * cnt / n_orig))))
                    idx_list.append(rng.choice(cls_idx, size=take, replace=False))
                sub_idx = np.concatenate(idx_list)
                rng.shuffle(sub_idx)
            else:
                sub_idx = rng.choice(n_orig, size=max_n, replace=False)
            X_use = X[sub_idx]
            y_use = y[sub_idx]
        else:
            X_use = X
            y_use = y

        self.n_orig = n_orig
        self.n, self.p = X_use.shape
        self.task = task
        self.mode = mode
        self.ebic_gamma = float(ebic_gamma)
        self.nl_block_scale = float(nl_block_scale)
        self.inter_pen_factor = float(inter_pen_factor)
        self.lam_scale = float(lam_scale)
        self.max_inter_k = int(max_inter_k)
        self.max_n = int(max_n)
        self.estimator_C = float(estimator_C)
        self.random_state = int(random_state)

        # Raw arrays kept for strict in-fold scaling in CV modes
        self.X_raw = X_use
        self.y_raw = y_use

        # Standardized columns & orthogonalized quadratic basis for closed-form LOOCV
        mu = X_use.mean(axis=0)
        sd = X_use.std(axis=0)
        sd[sd < 1e-12] = 1.0
        self.X = (X_use - mu) / sd

        X2 = self.X ** 2
        X2 -= X2.mean(axis=0)
        proj = np.sum(X2 * self.X, axis=0) / self.n
        X2 = X2 - self.X * proj
        sd2 = X2.std(axis=0)
        sd2[sd2 < 1e-12] = 1.0
        self.X2 = X2 / sd2

        if task == "regression":
            yc = y_use.astype(float) - float(np.mean(y_use))
            self.Y = yc[:, None]
            self.n_out = 1
        else:
            classes = np.unique(y_use)
            C = len(classes)
            if C == 2:
                yc = (y_use == classes[1]).astype(float)
                yc -= yc.mean()
                self.Y = yc[:, None]
                self.n_out = 1
            else:
                Y_oh = np.zeros((self.n, C), dtype=float)
                for idx_c, cls in enumerate(classes):
                    Y_oh[y_use == cls, idx_c] = 1.0
                self.Y = Y_oh - Y_oh.mean(axis=0, keepdims=True)
                self.n_out = C

        self.mse0 = float(np.sum(self.Y ** 2)) / (self.n * self.n_out)
        self.log_mse0 = float(np.log(max(self.mse0, 1e-12)))

        # EBIC-inspired per-feature and nonlinear block penalties
        self.ebic_per_feat = (
            np.log(self.n) + 2.0 * self.ebic_gamma * np.log(max(self.p, 2))
        ) / self.n
        self.nl_block_pen = self.nl_block_scale * np.log(self.n) / self.n
        self._lam1 = tuple(l * self.lam_scale for l in (1e-3, 0.1, 1.0, 10.0, 50.0))
        self._lam2 = tuple(l * self.lam_scale for l in (0.05, 0.5, 5.0, 25.0))
        self._lam3 = tuple(l * self.lam_scale for l in (0.1, 1.0, 10.0, 50.0))

        # Precomputed CV splits for legacy CV modes (strictly in-fold standardized)
        self._cv_splits = None
        if mode in ("linear_cv", "logistic_l1"):
            if task == "regression":
                self._cv_splits = list(
                    KFold(n_splits=5, shuffle=True, random_state=random_state).split(X_use)
                )
            else:
                self._cv_splits = list(
                    StratifiedKFold(
                        n_splits=5, shuffle=True, random_state=random_state
                    ).split(X_use, y_use)
                )

        # Baseline empty-set utility anchored at 0.0
        self.empty_baseline = 0.0
        if mode == "logistic_l1":
            _, counts = np.unique(y_use, return_counts=True)
            self.empty_baseline = float(np.max(counts) / self.n)
        self.cache: dict[Tuple[int, ...], float] = {(): 0.0}

    def _ridge_loo_log_gain(
        self, Phi: np.ndarray, lam_grid: Tuple[float, ...]
    ) -> float:
        """Exact closed-form LOOCV log(MSE_0 / MSE_LOO) maximized over lam_grid."""
        n = Phi.shape[0]
        Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
        G = Phi_c.T @ Phi_c
        evals, evecs = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        Z = Phi_c @ evecs
        ZtY = Z.T @ self.Y
        Z2 = Z * Z

        best_gain = -1e9
        inv_n = 1.0 / n
        for lam in lam_grid:
            shrink = 1.0 / (evals + lam)
            h = inv_n + Z2 @ shrink
            denom = np.maximum(1.0 - h, 1e-6)
            Y_hat = Z @ (shrink[:, None] * ZtY)
            E_loo = (self.Y - Y_hat) / denom[:, None]
            mse_loo = float(np.sum(E_loo * E_loo)) / (n * self.n_out)
            gain = self.log_mse0 - float(np.log(max(mse_loo, 1e-12)))
            if gain > best_gain:
                best_gain = gain
        return best_gain

    def _eval_linear_cv(self, idx: list[int]) -> float:
        """5-fold CV adjusted R^2 with strict in-fold standardization."""
        r2_scores = []
        p_cols = len(idx)
        for tr, va in self._cv_splits:
            X_tr_raw = self.X_raw[tr][:, idx]
            X_va_raw = self.X_raw[va][:, idx]
            mu = X_tr_raw.mean(axis=0)
            sd = X_tr_raw.std(axis=0)
            sd[sd < 1e-12] = 1.0
            X_tr = np.column_stack([np.ones(len(tr)), (X_tr_raw - mu) / sd])
            X_va = np.column_stack([np.ones(len(va)), (X_va_raw - mu) / sd])
            y_tr = self.y_raw[tr].astype(float)
            y_va = self.y_raw[va].astype(float)
            coef, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
            y_pred = X_va @ coef
            ss_res = float(np.sum((y_va - y_pred) ** 2))
            ss_tot = float(np.sum((y_va - np.mean(y_va)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            n_val = len(va)
            if n_val > p_cols + 1:
                adj_r2 = 1.0 - (1.0 - r2) * (n_val - 1) / (n_val - p_cols - 1)
            else:
                adj_r2 = r2
            r2_scores.append(adj_r2)
        return float(np.mean(r2_scores))

    def _eval_logistic_cv(self, idx: list[int]) -> float:
        """5-fold CV accuracy gain over majority baseline with strict in-fold scaling."""
        accs = []
        for tr, va in self._cv_splits:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(self.X_raw[tr][:, idx])
            X_va = scaler.transform(self.X_raw[va][:, idx])
            clf = LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=self.estimator_C,
                random_state=self.random_state,
                max_iter=1000,
            )
            clf.fit(X_tr, self.y_raw[tr])
            accs.append(float(np.mean(clf.predict(X_va) == self.y_raw[va])))
        return float(np.mean(accs)) - self.empty_baseline

    def eval_subset(self, subset: Sequence[int]) -> float:
        """Return cached utility M(S) with M(empty) = 0."""
        key = tuple(sorted(subset))
        if key in self.cache:
            return self.cache[key]
        k = len(key)
        if k == 0:
            return 0.0

        idx = list(key)
        if self.mode == "linear_cv":
            val = self._eval_linear_cv(idx)
            self.cache[key] = val
            return val
        if self.mode == "logistic_l1":
            val = self._eval_logistic_cv(idx)
            self.cache[key] = val
            return val

        X_lin = self.X[:, idx]
        best_score = self._ridge_loo_log_gain(X_lin, self._lam1)

        if self.mode in ("poly2_ebic", "hierarchical_ebic"):
            X_add = np.hstack([X_lin, self.X2[:, idx]])
            gain_add = self._ridge_loo_log_gain(X_add, self._lam2)
            score_add = gain_add - k * self.nl_block_pen
            if score_add > best_score:
                best_score = score_add

            if (
                self.mode == "hierarchical_ebic"
                and 2 <= k <= self.max_inter_k
            ):
                iu = np.triu_indices(k, k=1)
                X_inter = X_lin[:, iu[0]] * X_lin[:, iu[1]]
                X_full = np.hstack([X_add, X_inter])
                n_extra = k + X_inter.shape[1]
                gain_full = self._ridge_loo_log_gain(X_full, self._lam3)
                score_full = gain_full - self.inter_pen_factor * n_extra * self.nl_block_pen
                if score_full > best_score:
                    best_score = score_full

        val = best_score - k * self.ebic_per_feat
        self.cache[key] = val
        return val

    @property
    def n_unique_evals(self) -> int:
        return len(self.cache)
