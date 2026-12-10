"""Nonlinear Friction Estimation and Interior-Point Power-Law Fitting (Section III-C).

Implements:
    - Eq. (29): F_est = T - Y * [pi_b^T, 0^T]^T (isolating joint friction torques)
    - Eq. (30): f_j = (Fc_j + Fv_j * |dq_j|^{alpha_j}) * sign(dq_j) + B_j
    - Eq. (31): Constrained nonlinear least-squares optimization via trust-region interior-point
                method ([53] Byrd et al., scipy 'trust-constr' / bound-constrained TRF)
                warm-started from current (alpha_j, Fc_j, Fv_j, B_j).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from .dynamics_regressor import N_BASE_INERTIAL, N_LINKS


def estimate_friction_from_inertial_subtraction(
    Y_obs: np.ndarray,
    T_obs: np.ndarray,
    pi_est: np.ndarray,
    n_dof: int = N_LINKS,
) -> np.ndarray:
    """Compute estimated friction torques F_est (Eq. 29) reshaped to (M, 6).

    Eq. (29): F_est = T - Y * [pi_b^T, 0^T]^T.
    """
    pi_inertial_only = np.zeros_like(pi_est, dtype=np.float64)
    pi_inertial_only[:N_BASE_INERTIAL] = pi_est[:N_BASE_INERTIAL]
    f_flat = T_obs - Y_obs @ pi_inertial_only
    m = len(T_obs) // n_dof
    return f_flat.reshape(m, n_dof)


def evaluate_nonlinear_friction_joint(
    dq_j: np.ndarray,
    alpha_j: float,
    fc_j: float,
    fv_j: float,
    b_j: float,
) -> np.ndarray:
    """Evaluate single-joint nonlinear friction model Eq. (30)."""
    dq_arr = np.asarray(dq_j, dtype=np.float64)
    return (fc_j + fv_j * (np.abs(dq_arr) ** alpha_j)) * np.sign(dq_arr) + b_j


def fit_single_joint_nonlinear_friction(
    dq_j: np.ndarray,
    f_est_j: np.ndarray,
    alpha_init: float,
    fc_init: float,
    fv_init: float,
    b_init: float,
    sample_weights: np.ndarray | None = None,
    eps_pos: float = 1e-5,
) -> dict[str, float]:
    """Solve Eq. (31) for joint j using interior-point trust-region method ('trust-constr').

    Problem (31):
        min_{alpha_j, Fc_j, Fv_j, B_j}  || f_j(dq_j) - F_j ||_2
        subject to: Fc_j > 0, Fv_j > 0, alpha_j > 0

    When sample_weights (e.g., final inlier mask W_j from L2) is provided, only inlier points
    contribute so that low-speed presliding outliers and vibration spikes do not bias alpha_j
    (consistent with Fig. 12(f) showing inliers vs excluded outliers in the friction fit).
    """
    dq_arr = np.asarray(dq_j, dtype=np.float64)
    f_arr = np.asarray(f_est_j, dtype=np.float64)

    if sample_weights is not None:
        w_arr = np.asarray(sample_weights, dtype=np.float64)
        valid = w_arr > 0.0
        if np.sum(valid) > 20:
            dq_arr = dq_arr[valid]
            f_arr = f_arr[valid]
            w_sub = np.ones_like(f_arr)
        else:
            w_sub = np.ones_like(f_arr)
    else:
        w_sub = np.ones_like(f_arr)

    sgn = np.sign(dq_arr)
    abs_dq = np.abs(dq_arr)
    # Safe log for analytical gradient (where abs_dq == 0, |dq|^alpha * ln|dq| -> 0 for alpha > 0)
    nonzero = abs_dq > 1e-12
    log_abs_dq = np.zeros_like(abs_dq)
    log_abs_dq[nonzero] = np.log(abs_dq[nonzero])

    def objective_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        alpha, fc, fv, b = x[0], x[1], x[2], x[3]
        pow_dq = np.zeros_like(abs_dq)
        pow_dq[nonzero] = abs_dq[nonzero] ** alpha
        pred = (fc + fv * pow_dq) * sgn + b
        res = w_sub * (pred - f_arr)
        cost = 0.5 * float(np.dot(res, res))

        # Analytical gradient for fast, exact convergence
        wr = w_sub * res
        d_alpha = float(np.dot(wr, fv * pow_dq * log_abs_dq * sgn))
        d_fc = float(np.dot(wr, sgn))
        d_fv = float(np.dot(wr, pow_dq * sgn))
        d_b = float(np.sum(wr))
        grad = np.array([d_alpha, d_fc, d_fv, d_b], dtype=np.float64)
        return cost, grad

    x0 = np.array(
        [
            max(float(alpha_init), 0.05),
            max(float(fc_init), 1e-3),
            max(float(fv_init), 1e-3),
            float(b_init),
        ],
        dtype=np.float64,
    )
    bounds = [
        (eps_pos, 3.0),     # alpha_j > 0
        (eps_pos, None),    # Fc_j > 0
        (eps_pos, None),    # Fv_j > 0
        (None, None),       # B_j unconstrained
    ]

    res_opt = minimize(
        objective_and_grad,
        x0,
        method="trust-constr",
        jac=True,
        bounds=bounds,
        options={"gtol": 1e-9, "xtol": 1e-9, "maxiter": 300},
    )
    x_sol = res_opt.x
    return {
        "alpha": float(x_sol[0]),
        "Fc": float(x_sol[1]),
        "Fv": float(x_sol[2]),
        "B": float(x_sol[3]),
        "success": bool(res_opt.success),
        "cost": float(res_opt.fun),
    }


def update_all_joints_alpha(
    dq_batch: np.ndarray,
    F_est_batch: np.ndarray,
    alpha_old: np.ndarray,
    pi_f_current: np.ndarray,
    W_weights_flat: np.ndarray | None = None,
    use_inlier_weights: bool = True,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Update nonlinear friction exponents alpha_1..alpha_6 across all 6 joints (outer loop L3).

    Args:
        dq_batch: Joint velocities of shape (M, 6).
        F_est_batch: Estimated joint frictions of shape (M, 6) from Eq. (29).
        alpha_old: Previous alpha vector of shape (6,).
        pi_f_current: Current 18-D friction parameter vector [Fv_1..6, Fc_1..6, B_1..6].
        W_weights_flat: Current IRLS weight vector of shape (6M,) reshaped to (M, 6).
        use_inlier_weights: Whether to weight Eq. (31) by W so detected outliers are excluded.

    Returns:
        alpha_new: Updated alpha vector of shape (6,).
        joint_fit_details: List of 6 dicts with fitted (alpha, Fc, Fv, B) for diagnostics/plotting.
    """
    m, n = dq_batch.shape
    w_mat = (
        W_weights_flat.reshape(m, n)
        if (W_weights_flat is not None and use_inlier_weights)
        else None
    )

    alpha_new = np.zeros(n, dtype=np.float64)
    details: list[dict[str, float]] = []

    for j in range(n):
        fv_init = pi_f_current[j]
        fc_init = pi_f_current[6 + j]
        b_init = pi_f_current[12 + j]
        w_j = w_mat[:, j] if w_mat is not None else None

        fit_j = fit_single_joint_nonlinear_friction(
            dq_j=dq_batch[:, j],
            f_est_j=F_est_batch[:, j],
            alpha_init=float(alpha_old[j]),
            fc_init=float(fc_init),
            fv_init=float(fv_init),
            b_init=float(b_init),
            sample_weights=w_j,
        )
        alpha_new[j] = fit_j["alpha"]
        details.append(fit_j)

    return alpha_new, details
