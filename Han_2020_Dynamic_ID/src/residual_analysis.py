"""Residual Statistical Diagnostics & Torque Prediction Evaluation (Section III-D & Section IV-D).

Implements:
    - Torque prediction & unweighted/whitened/weighted residual computation
    - RMS error across all velocities (Tables IV, VIII) and excluding low velocities |dq_j| > 0.05 rad/s (Tables V, IX)
    - Normal probability (Q-Q) theoretical quantiles vs sorted normalized residuals (Figs. 2, 9)
    - Sample autocorrelation function (ACF) up to arbitrary lag (Fig. 13)
    - Residual vs fitted response (with pi_f = 0 and full pi, Fig. 14)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .dynamics_regressor import (
    N_BASE_INERTIAL,
    N_BASE_TOTAL,
    N_LINKS,
    compute_minimal_regressor,
)
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification
from .trajectory_opt import compute_omega_inv_sqrt


def predict_torques_and_residuals(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    tau_measured: np.ndarray,
    pi_est: np.ndarray,
    alpha_est: np.ndarray,
    omega_est: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> dict[str, np.ndarray]:
    """Compute predicted torques, inertial-only torques (pi_f=0), raw residuals E, and normalized E^#."""
    m = len(q)
    Y_3d = compute_minimal_regressor(q, dq, ddq, alpha=alpha_est, spec=spec)
    Y_obs = Y_3d.reshape(m * N_LINKS, N_BASE_TOTAL)
    T_obs = np.asarray(tau_measured, dtype=np.float64).reshape(m * N_LINKS)

    tau_pred_full = (Y_obs @ pi_est).reshape(m, N_LINKS)

    pi_no_fric = np.zeros_like(pi_est)
    pi_no_fric[:N_BASE_INERTIAL] = pi_est[:N_BASE_INERTIAL]
    tau_pred_inertial = (Y_obs @ pi_no_fric).reshape(m, N_LINKS)

    residual_2d = np.asarray(tau_measured, dtype=np.float64) - tau_pred_full  # (M, 6)
    E_raw = residual_2d.T  # (6, M)

    if omega_est is not None:
        om_inv_half = compute_omega_inv_sqrt(omega_est)
        E_star = om_inv_half @ E_raw  # (6, M)
    else:
        std_per_j = np.std(E_raw, axis=1, keepdims=True) + 1e-12
        E_star = E_raw / std_per_j

    if weights is not None:
        W_2d = np.asarray(weights, dtype=np.float64).reshape(m, N_LINKS).T  # (6, M)
        E_hash = E_star * W_2d
    else:
        E_hash = E_star.copy()

    return {
        "tau_pred_full": tau_pred_full,
        "tau_pred_inertial": tau_pred_inertial,
        "residual_2d": residual_2d,
        "E_raw": E_raw,
        "E_star": E_star,
        "E_hash": E_hash,
    }


def compute_rms_errors(
    residual_2d: np.ndarray,
    dq: np.ndarray,
    low_vel_threshold: float = 0.05,
) -> dict[str, np.ndarray]:
    """Compute per-joint RMS of residuals for all samples and for |dq_j| > 0.05 rad/s.

    Aligns directly with Tables IV, V, VIII, and IX of Han et al. (2020).
    """
    res = np.asarray(residual_2d, dtype=np.float64)
    vel = np.asarray(dq, dtype=np.float64)
    n = res.shape[1]

    rms_all = np.sqrt(np.mean(res**2, axis=0))
    rms_high_vel = np.zeros(n, dtype=np.float64)

    for j in range(n):
        mask = np.abs(vel[:, j]) > low_vel_threshold
        if np.any(mask):
            rms_high_vel[j] = float(np.sqrt(np.mean(res[mask, j] ** 2)))
        else:
            rms_high_vel[j] = float(rms_all[j])

    return {
        "rms_all": rms_all,
        "rms_excl_low_vel": rms_high_vel,
    }


def compute_normal_probability_curve(
    samples_1d: np.ndarray,
    exclude_exact_zeros: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute theoretical normal quantiles (x) and sorted sample values (y) for Q-Q plot (Figs. 2, 9).

    When T-class hard redescender sets outliers to weight 0, E^# has exact zeros at rejected points;
    excluding zero-weighted points (or plotting active inliers) cleanly reveals the unit-slope Gaussian
    distribution clamped within [-3, +3].
    """
    arr = np.asarray(samples_1d, dtype=np.float64).reshape(-1)
    if exclude_exact_zeros:
        arr = arr[np.abs(arr) > 1e-12]
    n = len(arr)
    if n == 0:
        return np.array([0.0]), np.array([0.0])
    y_sorted = np.sort(arr)
    # Blom / Hazen plotting positions (i - 0.5) / n
    probs = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / float(n)
    x_theor = norm.ppf(probs)
    return x_theor, y_sorted


def compute_autocorrelation(
    series_1d: np.ndarray,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized autocorrelation function (ACF) via FFT for serial independence check (Fig. 13)."""
    x = np.asarray(series_1d, dtype=np.float64).reshape(-1)
    n = len(x)
    if max_lag is None or max_lag >= n:
        max_lag = n - 1
    x_centered = x - np.mean(x)
    var = float(np.dot(x_centered, x_centered))
    if var <= 1e-16:
        return np.arange(max_lag + 1), np.zeros(max_lag + 1)

    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x_centered, n=n_fft)
    acf_full = np.fft.irfft(f * np.conj(f), n=n_fft)[: max_lag + 1]
    acf_norm = acf_full / var
    return np.arange(max_lag + 1), acf_norm
