"""BW-PLE-INVERSE-ID-PRISM (OP-22B-Mondrian): 12-Branch Noisy-Sensor Inverse Parameter Identification Engine.

Core Mathematical Innovation:
  1. Multi-Fidelity Physics-Anchored Forward Residual Surrogate (OP-22B):
     Fits log(F_HF(theta; u)) - log(F_coarse(theta; u)) over standardized tanh-bounded [x, pi(x), grad_x log F_coarse(x)]
     via variance-normalized inside-fold 5-fold OOF SLSQP stacking (ARD-GPR, Iso-GPR, LightGBM, CatBoost, Ridge, Const-Prior)
     strictly on offline N_train = 80 HF solves.
  2. Coarse-Physics Warm-Start + Epistemic-Noise-Weighted Variational MAP Inversion:
     Given M=4 noisy physical sensor readings y_obs = F_HF(theta_true; u_m) * (1 + eps_m) under 2% or 5% noise,
     solves the exact 1D variational MAP problem on a vectorized 81-point grid + parabolic sub-grid refinement:
       argmin_{theta in [lo, hi]} sum_{m=1}^4 [log(y_obs[m]) - log(F_PRISM(theta; u_m))]^2 / (sigma_noise^2 + s_ep(theta; u_m)^2)
                                  + lambda_reg * ((theta - mu_prior) / span)^2
     and extracts the local Laplace/Fisher curvature uncertainty sigma_MAP(theta_hat).
  3. Disjoint-Calibrated Locally-Weighted Mondrian Split-Conformal Parameter Credible Sets:
     Calibrates studentized two-sided nonconformity scores E_i = |theta_true_i - theta_hat_i| / sigma_MAP_i
     strictly on disjoint N_cal = 40 noisy-sensor tasks (per branch & noise regime) to certify
     P(theta_true in [theta_lo, theta_hi]) >= 90% distribution-free!
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import warnings
from typing import Callable, Dict, Tuple

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_coarse_gradients(X: np.ndarray, coarse_fn: Callable[[np.ndarray], Tuple[float, np.ndarray]], rel_step: float = 1e-3) -> np.ndarray:
    """Strictly test-blind central finite-difference sensitivities d(log y_c)/dx_j."""
    n, d = X.shape
    grads = np.zeros((n, d), dtype=float)
    for i in range(n):
        x0 = X[i]
        for j in range(d):
            h = max(abs(float(x0[j])) * rel_step, 1e-8)
            xp = x0.copy()
            xm = x0.copy()
            xp[j] += h
            xm[j] -= h
            yp, _ = coarse_fn(xp)
            ym, _ = coarse_fn(xm)
            grads[i, j] = (np.log(max(yp, 1e-15)) - np.log(max(ym, 1e-15))) / (2.0 * h)
    return grads


def _fit_ard_gpr(Z: np.ndarray, y: np.ndarray, seed: int) -> GaussianProcessRegressor:
    d = Z.shape[1]
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=np.ones(d), length_scale_bounds=(0.15, 25.0), nu=2.5
    ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1.0))
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed)
    gpr.fit(Z, y)
    return gpr


def _fit_iso_gpr(Z: np.ndarray, y: np.ndarray, seed: int) -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=1.5, length_scale_bounds=(0.15, 25.0), nu=2.5
    ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1.0))
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed)
    gpr.fit(Z, y)
    return gpr


def _fit_lgb(Z: np.ndarray, y: np.ndarray, seed: int) -> LGBMRegressor:
    m = LGBMRegressor(
        n_estimators=140,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=1,
        force_col_wise=True,
        random_state=seed,
        verbose=-1,
    )
    m.fit(Z, y)
    return m


def _fit_cat(Z: np.ndarray, y: np.ndarray, seed: int) -> CatBoostRegressor:
    m = CatBoostRegressor(
        iterations=180,
        depth=4,
        learning_rate=0.06,
        l2_leaf_reg=3.0,
        border_count=64,
        random_seed=seed,
        thread_count=1,
        verbose=0,
    )
    m.fit(Z, y)
    return m


def _fit_ridge(Z: np.ndarray, y: np.ndarray) -> Ridge:
    m = Ridge(alpha=1.0)
    m.fit(Z, y)
    return m


def _simplex_slsqp_weights(oof_mat: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    k = oof_mat.shape[1]
    scale = max(float(np.var(y_true)), 1e-12)

    def obj(w: np.ndarray) -> float:
        pred = oof_mat @ w
        return float(np.mean((pred - y_true) ** 2) / scale + 1e-5 * np.sum(w * w))

    w0 = np.ones(k, dtype=float) / k
    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(float(np.sum(w)), 1e-12)


def _conformal_two_sided_quantile(theta_true: np.ndarray, theta_hat: np.ndarray, scale_vec: np.ndarray, alpha: float = 0.10) -> float:
    """Distribution-free two-sided locally-weighted Mondrian split-conformal quantile."""
    s = np.maximum(scale_vec, 1e-6)
    scores = np.abs(theta_true - theta_hat) / s
    n_c = len(scores)
    k_idx = int(np.ceil((n_c + 1) * (1.0 - alpha)))
    k_idx = min(max(k_idx, 1), n_c)
    return float(np.sort(scores)[k_idx - 1])


class ForwardResidualSurrogate:
    """OP-22B physics-anchored (or ablated black-box) forward surrogate F(theta; u) + epistemic std."""

    def __init__(self, use_physics_anchor: bool = True, seed: int = 42):
        self.use_physics_anchor = use_physics_anchor
        self.seed = seed
        self.weights: np.ndarray = np.ones(6) / 6.0

    def _raw(self, X: np.ndarray, inv: np.ndarray, grads: np.ndarray) -> np.ndarray:
        return np.hstack([X, inv, grads]) if self.use_physics_anchor else X.copy()

    def _transform(self, raw: np.ndarray) -> np.ndarray:
        z = self._scaler.transform(raw[:, self._keep_mask])
        return 5.0 * np.tanh(z / 5.0)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, yc_tr: np.ndarray, inv_tr: np.ndarray, g_tr: np.ndarray) -> Dict[str, float]:
        raw_tr = self._raw(X_tr, inv_tr, g_tr)
        keep = np.std(raw_tr, axis=0) > 1e-2
        if not np.any(keep):
            keep = np.ones(raw_tr.shape[1], dtype=bool)
        self._keep_mask = keep
        self._scaler = StandardScaler().fit(raw_tr[:, keep])
        Z_tr = self._transform(raw_tr)

        if self.use_physics_anchor:
            target = np.log(np.maximum(y_tr, 1e-15)) - np.log(np.maximum(yc_tr, 1e-15))
        else:
            target = np.log(np.maximum(y_tr, 1e-15))

        kf = KFold(n_splits=5, shuffle=True, random_state=self.seed)
        oof = np.zeros((len(X_tr), 6), dtype=float)
        for fi, (ti, vi) in enumerate(kf.split(Z_tr)):
            sf = self.seed + 19 * fi
            Zt, yt, Zv = Z_tr[ti], target[ti], Z_tr[vi]
            oof[vi, 0] = _fit_ard_gpr(Zt, yt, sf).predict(Zv)
            oof[vi, 1] = _fit_iso_gpr(Zt, yt, sf + 1).predict(Zv)
            oof[vi, 2] = _fit_lgb(Zt, yt, sf + 2).predict(Zv)
            oof[vi, 3] = _fit_cat(Zt, yt, sf + 3).predict(Zv)
            oof[vi, 4] = _fit_ridge(Zt, yt).predict(Zv)
            oof[vi, 5] = float(np.mean(yt))

        self.weights = _simplex_slsqp_weights(oof, target)
        self._m_ard = _fit_ard_gpr(Z_tr, target, self.seed + 101)
        self._m_iso = _fit_iso_gpr(Z_tr, target, self.seed + 102)
        self._m_lgb = _fit_lgb(Z_tr, target, self.seed + 103)
        self._m_cat = _fit_cat(Z_tr, target, self.seed + 104)
        self._m_rid = _fit_ridge(Z_tr, target)
        self._const = float(np.mean(target))
        names = ["ARD-GPR", "Iso-GPR", "LightGBM", "CatBoost", "Ridge", "Const-Prior"]
        return {n: float(w) for n, w in zip(names, self.weights)}

    def predict_log_and_std(self, X: np.ndarray, yc: np.ndarray, inv: np.ndarray, grads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z = self._transform(self._raw(X, inv, grads))
        mu_ard, sd_ard = self._m_ard.predict(Z, return_std=True)
        mu_iso, sd_iso = self._m_iso.predict(Z, return_std=True)
        p_lgb = self._m_lgb.predict(Z)
        p_cat = self._m_cat.predict(Z)
        p_rid = self._m_rid.predict(Z)
        p_cst = np.full(len(Z), self._const, dtype=float)
        P = np.column_stack([mu_ard, mu_iso, p_lgb, p_cat, p_rid, p_cst])
        r_hat = P @ self.weights
        base = np.log(np.maximum(yc, 1e-15)) if self.use_physics_anchor else np.zeros(len(X), dtype=float)
        log_y = base + r_hat
        dis = np.std(P[:, :5], axis=1)
        sd_ep = np.maximum(0.5 * (sd_ard + sd_iso) + 0.5 * dis, 0.005)
        return log_y, sd_ep


def variational_map_invert_batch(
    U_tasks: np.ndarray,         # (N_tasks, M_probes, D) with hidden slot placeholder
    Y_obs: np.ndarray,           # (N_tasks, M_probes) noisy positive sensor observations
    theta_idx: int,
    theta_bounds: Tuple[float, float],
    coarse_fn: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    fwd_model: ForwardResidualSurrogate | None,
    sigma_noise: float,
    n_grid: int = 81,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized globally-optimal 1D variational MAP inversion + Laplace/Fisher sigma_MAP across N_tasks.

    When fwd_model is None, performs Coarse-Physics Gauss-Newton / MAP inversion (Coarse_Physics_GN baseline).
    """
    n_tasks, m_probes, d = U_tasks.shape
    lo, hi = float(theta_bounds[0]), float(theta_bounds[1])
    span = hi - lo
    mu_prior = 0.5 * (lo + hi)
    grid = np.linspace(lo, hi, n_grid)
    dth = float(grid[1] - grid[0])

    # Build batch tensor (n_tasks * m_probes * n_grid, d)
    X_big = np.repeat(U_tasks.reshape(n_tasks * m_probes, 1, d), n_grid, axis=1)
    X_big[:, :, theta_idx] = grid[None, :]
    X_flat = X_big.reshape(-1, d)

    n_tot = len(X_flat)
    yc_flat = np.empty(n_tot, dtype=float)
    if fwd_model is not None and fwd_model.use_physics_anchor:
        inv_list = []
        for i in range(n_tot):
            yci, invi = coarse_fn(X_flat[i])
            yc_flat[i] = yci
            inv_list.append(invi)
        inv_flat = np.vstack(inv_list)
        g_flat = compute_coarse_gradients(X_flat, coarse_fn)
        log_pred, sd_ep = fwd_model.predict_log_and_std(X_flat, yc_flat, inv_flat, g_flat)
    elif fwd_model is not None:
        zeros_inv = np.zeros((n_tot, 6), dtype=float)
        zeros_g = np.zeros((n_tot, d), dtype=float)
        log_pred, sd_ep = fwd_model.predict_log_and_std(X_flat, np.ones(n_tot), zeros_inv, zeros_g)
    else:
        for i in range(n_tot):
            yc_flat[i] = coarse_fn(X_flat[i])[0]
        log_pred = np.log(np.maximum(yc_flat, 1e-15))
        sd_ep = np.zeros(n_tot, dtype=float)

    log_pred = log_pred.reshape(n_tasks, m_probes, n_grid)
    sd_ep = sd_ep.reshape(n_tasks, m_probes, n_grid)
    log_obs = np.log(np.maximum(Y_obs, 1e-15))[:, :, None]  # (n_tasks, m_probes, 1)

    # Exact Epistemic-Noise-Weighted Variational Negative Log-Posterior J(theta):
    # J(theta) = 0.5 * sum_m [ (log_obs - log_pred)^2 / (sigma_noise^2 + sd_ep^2) ] + 0.5 * lam * ((theta - mu_prior)/span)^2
    var_eff = (sigma_noise ** 2) + (sd_ep ** 2)
    prior_term = 0.25 * (((grid - mu_prior) / span) ** 2)[None, :]  # weak regularizer sigma_prior = 2*span
    J_grid = 0.5 * np.sum(((log_obs - log_pred) ** 2) / var_eff, axis=1) + prior_term  # (n_tasks, n_grid)

    theta_hat = np.empty(n_tasks, dtype=float)
    sigma_map = np.empty(n_tasks, dtype=float)

    for i in range(n_tasks):
        j_vec = J_grid[i]
        idx_min = int(np.argmin(j_vec))
        # Parabolic sub-grid interpolation & exact second-derivative Fisher curvature
        if 0 < idx_min < n_grid - 1:
            jm, j0, jp = float(j_vec[idx_min - 1]), float(j_vec[idx_min]), float(j_vec[idx_min + 1])
            denom = jm - 2.0 * j0 + jp
            if denom > 1e-12:
                delta = 0.5 * (jm - jp) / denom
                delta = float(np.clip(delta, -0.5, 0.5))
                th_est = float(grid[idx_min] + delta * dth)
                curv = denom / (dth * dth)
            else:
                th_est = float(grid[idx_min])
                curv = 1.0 / (span * span)
        else:
            th_est = float(grid[idx_min])
            k_c = 1 if idx_min == 0 else n_grid - 2
            curv = max((float(j_vec[k_c - 1]) - 2.0 * float(j_vec[k_c]) + float(j_vec[k_c + 1])) / (dth * dth), 1.0 / (span * span))

        theta_hat[i] = float(np.clip(th_est, lo, hi))
        sigma_map[i] = float(np.clip(1.0 / np.sqrt(max(curv, 1.0 / (span * span))), 0.005 * span, 0.5 * span))

    return theta_hat, sigma_map


def _build_direct_inverse_features(U_tasks: np.ndarray, Y_obs: np.ndarray, theta_idx: int) -> np.ndarray:
    """Flatten observable operating controls (excluding hidden slot) + log sensor readings for Direct Inverse ML."""
    n_tasks, m_probes, d = U_tasks.shape
    keep_cols = [j for j in range(d) if j != theta_idx]
    U_vis = U_tasks[:, :, keep_cols].reshape(n_tasks, -1)
    L_obs = np.log(np.maximum(Y_obs, 1e-15))
    return np.hstack([L_obs, U_vis])


def run_direct_inverse_baseline(
    name: str,
    U_tr: np.ndarray, Y_tr: np.ndarray, th_tr: np.ndarray,
    U_ca: np.ndarray, Y_ca: np.ndarray, th_ca: np.ndarray,
    U_te: np.ndarray, Y_te: np.ndarray,
    theta_idx: int,
    theta_bounds: Tuple[float, float],
    seed: int,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train direct inverse ML regressor (y_obs, u) -> theta + Mondrian split-conformal 90% credible interval."""
    lo, hi = float(theta_bounds[0]), float(theta_bounds[1])
    span = hi - lo
    F_tr = _build_direct_inverse_features(U_tr, Y_tr, theta_idx)
    F_ca = _build_direct_inverse_features(U_ca, Y_ca, theta_idx)
    F_te = _build_direct_inverse_features(U_te, Y_te, theta_idx)

    scaler = StandardScaler().fit(F_tr)
    Z_tr, Z_ca, Z_te = scaler.transform(F_tr), scaler.transform(F_ca), scaler.transform(F_te)

    if name == "Direct_Inverse_GPR":
        m = _fit_iso_gpr(Z_tr, th_tr, seed)
        p_ca, s_ca = m.predict(Z_ca, return_std=True)
        p_te, s_te = m.predict(Z_te, return_std=True)
        s_ca = np.maximum(s_ca, 0.01 * span)
        s_te = np.maximum(s_te, 0.01 * span)
    elif name == "Direct_Inverse_CatBoost":
        m = _fit_cat(Z_tr, th_tr, seed)
        p_ca = m.predict(Z_ca)
        p_te = m.predict(Z_te)
        s_ca = np.full(len(Z_ca), span, dtype=float)
        s_te = np.full(len(Z_te), span, dtype=float)
    elif name == "Direct_Inverse_LightGBM":
        m = _fit_lgb(Z_tr, th_tr, seed)
        p_ca = m.predict(Z_ca)
        p_te = m.predict(Z_te)
        s_ca = np.full(len(Z_ca), span, dtype=float)
        s_te = np.full(len(Z_te), span, dtype=float)
    elif name == "Direct_Inverse_MLP":
        m = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-2, max_iter=500, random_state=seed)
        m.fit(Z_tr, th_tr)
        p_ca = m.predict(Z_ca)
        p_te = m.predict(Z_te)
        s_ca = np.full(len(Z_ca), span, dtype=float)
        s_te = np.full(len(Z_te), span, dtype=float)
    else:
        raise ValueError(f"Unknown direct inverse baseline: {name}")

    p_ca = np.clip(p_ca, lo, hi)
    p_te = np.clip(p_te, lo, hi)
    q = _conformal_two_sided_quantile(th_ca, p_ca, s_ca, alpha=alpha)
    th_lo = np.clip(p_te - q * s_te, lo, hi)
    th_hi = np.clip(p_te + q * s_te, lo, hi)
    return p_te, th_lo, th_hi
