"""Stage 1: Gravitational & motor parameter estimation using five linear regression
methods (LS, Ridge, LASSO, Elastic Net, WLS) and WLS parameter uncertainty analysis.
Corresponds to Section III-C, Section IV-B, Fig. 4, Fig. 5, and Table II.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from .ur5_kinematics_gravity import build_all_augmented_regressors


@dataclass
class JointRegressionResult:
    """Estimation results for a single UR5 joint under one regression method."""

    joint_index: int
    method_name: str
    theta: np.ndarray                      # (p_i,) estimated parameter vector Theta_i
    predicted_current: np.ndarray          # (N,) predicted gravity-only motor current
    residual_current: np.ndarray           # (N,) i_i - i_hat_grav (target for Stage 2 MLPNN)
    rmse: float                            # RMSE on motor current (A)
    param_std: Optional[np.ndarray] = None # (p_i,) parameter standard error (for WLS)
    sample_weights: Optional[np.ndarray] = None  # (N,) 1 / sigma_j^2 weights (for WLS)


@dataclass
class Stage1ComparisonResult:
    """Aggregated Stage 1 results across all 5 methods and all 6 joints."""

    methods: List[str]
    per_method_joints: Dict[str, Dict[int, JointRegressionResult]] = field(default_factory=dict)
    mean_rmse: Dict[str, float] = field(default_factory=dict)
    elapsed_sec: Dict[str, float] = field(default_factory=dict)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Square Error."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(diff ** 2)))


def estimate_sample_variances_ols(
    R_i: np.ndarray,
    current_i: np.ndarray,
    pose_ids: Optional[np.ndarray] = None,
    min_variance: float = 1e-6,
) -> np.ndarray:
    """Two-step sample variance estimation sigma_j^2 for WLS (Section III-C5).

    1. Orthogonal (QR) Least Squares fit to obtain initial residuals e_OLS = i_i - R_i * Theta_OLS;
    2. If pose_ids are provided (each steady-state pose has ~10 repeated samples), estimate
       local variance within each pose cluster from the OLS residuals; otherwise use local
       moving-window variance of e_OLS.
    """
    y = np.asarray(current_i, dtype=np.float64).ravel()
    # Orthogonal least squares via QR decomposition
    Q, R_qr = np.linalg.qr(R_i, mode="reduced")
    theta_ols = np.linalg.solve(R_qr, Q.T @ y)
    e_ols = y - R_i @ theta_ols

    sigma2 = np.empty_like(y)
    if pose_ids is not None and len(pose_ids) == len(y):
        # Fast vectorized groupby over contiguous or arbitrary pose_ids
        unique_poses, inverse_idx = np.unique(pose_ids, return_inverse=True)
        counts = np.bincount(inverse_idx)
        # Compute local mean squared OLS residual + within-pose measurement variance
        sum_e = np.bincount(inverse_idx, weights=e_ols)
        mean_e = sum_e / np.maximum(counts, 1)
        centered_sq = (e_ols - mean_e[inverse_idx]) ** 2
        # Combine within-pose noise variance and local residual scale for robust heteroscedastic weights
        within_var = np.bincount(inverse_idx, weights=centered_sq) / np.maximum(counts - 1, 1)
        pose_mse = np.bincount(inverse_idx, weights=e_ols ** 2) / np.maximum(counts, 1)
        pose_var = np.where(counts > 1, 0.5 * within_var + 0.5 * pose_mse, pose_mse)
        sigma2 = np.maximum(pose_var[inverse_idx], min_variance)
    else:
        # Moving window variance fallback (window = 10 samples)
        win = 10
        pad = win // 2
        padded = np.pad(e_ols ** 2, (pad, pad), mode="edge")
        kernel = np.ones(win, dtype=np.float64) / float(win)
        sigma2 = np.maximum(np.convolve(padded, kernel, mode="valid")[: len(y)], min_variance)

    return sigma2


def fit_single_joint_regression(
    R_i: np.ndarray,
    current_i: np.ndarray,
    method: str,
    joint_index: int = 0,
    pose_ids: Optional[np.ndarray] = None,
    alpha: float = 0.001,
    tol: float = 1e-8,
) -> JointRegressionResult:
    """Fit one of the five regression estimators on a single joint's augmented regressor."""
    y = np.asarray(current_i, dtype=np.float64).ravel()
    N, p = R_i.shape
    param_std: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None

    m_key = method.strip().upper()
    if m_key in ("LS", "LEAST SQUARES"):
        mdl = LinearRegression(fit_intercept=False)
        mdl.fit(R_i, y)
        theta = mdl.coef_.copy()
        y_pred = mdl.predict(R_i)
        canonical_name = "Least Squares"

    elif m_key in ("RIDGE", "RIDGE REGRESSION"):
        mdl = Ridge(alpha=alpha, tol=tol, fit_intercept=False)
        mdl.fit(R_i, y)
        theta = mdl.coef_.copy()
        y_pred = mdl.predict(R_i)
        canonical_name = "Ridge Regression"

    elif m_key == "LASSO":
        mdl = Lasso(alpha=alpha, tol=tol, max_iter=50000, fit_intercept=False)
        mdl.fit(R_i, y)
        theta = mdl.coef_.copy()
        y_pred = mdl.predict(R_i)
        canonical_name = "LASSO"

    elif m_key in ("ELASTIC NET", "ELASTICNET"):
        mdl = ElasticNet(alpha=alpha, l1_ratio=0.5, tol=tol, max_iter=50000, fit_intercept=False)
        mdl.fit(R_i, y)
        theta = mdl.coef_.copy()
        y_pred = mdl.predict(R_i)
        canonical_name = "Elastic Net"

    elif m_key in ("WLS", "WEIGHTED LEAST SQUARES"):
        sigma2 = estimate_sample_variances_ols(R_i, y, pose_ids=pose_ids)
        weights = 1.0 / sigma2
        mdl = LinearRegression(fit_intercept=False)
        mdl.fit(R_i, y, sample_weight=weights)
        theta = mdl.coef_.copy()
        y_pred = mdl.predict(R_i)

        # WLS parameter covariance and standard errors: Cov(Theta) = s^2 * (R^T W R)^{-1}
        residual = y - y_pred
        dof = max(N - p, 1)
        s2 = float(np.sum(weights * (residual ** 2)) / dof)
        rt_w_r = R_i.T @ (R_i * weights[:, None])
        cov_theta = s2 * np.linalg.pinv(rt_w_r)
        param_std = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
        canonical_name = "WLS"

    else:
        raise ValueError(f"Unsupported regression method: {method}")

    residual = y - y_pred
    rmse = compute_rmse(y, y_pred)
    return JointRegressionResult(
        joint_index=joint_index,
        method_name=canonical_name,
        theta=theta,
        predicted_current=y_pred,
        residual_current=residual,
        rmse=rmse,
        param_std=param_std,
        sample_weights=weights,
    )


def run_stage1_all_methods(
    positions: np.ndarray,
    currents: np.ndarray,
    pose_ids: Optional[np.ndarray] = None,
    alpha: float = 0.001,
    tol: float = 1e-8,
    include_gravity_const: bool = False,
) -> Stage1ComparisonResult:
    """Run all five linear regression methods across joints J1..J6 (Table II & Fig. 4/5).

    Note on gravity constant scaling:
        In Eq. (15), phi_2..phi_5 are pure trigonometric functions (g_scale = 1.0).
        For Fig. 4 visualization of theta_21..theta_26 in physical gravity-normalized units
        (dividing by g = 9.81 m/s^2), `extract_wls_theta2_for_fig4` provides the g-normalized
        parameters and their standard errors while keeping predictions identical.
    """
    regressors = build_all_augmented_regressors(
        positions,
        currents,
        include_gravity_const=include_gravity_const,
        include_bias=True,
    )
    method_list = [
        "Least Squares",
        "Ridge Regression",
        "LASSO",
        "Elastic Net",
        "WLS",
    ]
    comp = Stage1ComparisonResult(methods=method_list)

    for m_name in method_list:
        t0 = time.perf_counter()
        joint_dict: Dict[int, JointRegressionResult] = {}
        rmses: List[float] = []
        for j in range(6):
            res_j = fit_single_joint_regression(
                R_i=regressors[j],
                current_i=currents[:, j],
                method=m_name,
                joint_index=j,
                pose_ids=pose_ids,
                alpha=alpha,
                tol=tol,
            )
            joint_dict[j] = res_j
            rmses.append(res_j.rmse)
        elapsed = time.perf_counter() - t0
        comp.per_method_joints[m_name] = joint_dict
        comp.mean_rmse[m_name] = float(np.mean(rmses))
        comp.elapsed_sec[m_name] = elapsed

    return comp


def extract_wls_theta2_for_fig4(
    positions: np.ndarray,
    currents: np.ndarray,
    pose_ids: Optional[np.ndarray] = None,
    g_mps2: float = 9.81,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return WLS gravity parameters theta_21..theta_26 and their uncertainty stds for Joint #2 (Fig. 4).

    Uses g_mps2 = 9.81 in phi_2 (as in Eq. 13: G(q) = sum m_i g^T dp_ci/dq) so parameter
    magnitudes match Fig. 4's [-0.33, +0.05] vertical scale directly.
    """
    regressors_g = build_all_augmented_regressors(
        positions,
        currents,
        include_gravity_const=True,
        include_bias=True,
    )
    wls_j2 = fit_single_joint_regression(
        R_i=regressors_g[1],
        current_i=currents[:, 1],
        method="WLS",
        joint_index=1,
        pose_ids=pose_ids,
    )
    # First 6 entries of Theta_2 correspond to phi_2 gravity terms theta_21 .. theta_26
    return wls_j2.theta[:6].copy(), wls_j2.param_std[:6].copy()
