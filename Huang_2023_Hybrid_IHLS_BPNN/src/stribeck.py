"""Nonlinear Stribeck friction model fitting per joint (Section IV-B, Eq. 18-22).

In Huang et al. (2023), the Stribeck friction torque for joint i is:
    Fri(dq_i) = Fc_i * sign(dq_i) + Fv_i * dq_i + Fd_i * exp(-gamma_si * |dq_i|) * sign(dq_i) (+ B_i)
where Fd_i = Fs_i - Fc_i and gamma_si = 1 / q_si > 0.

Key numerical insight (Variable Projection / Separable Nonlinear Least Squares):
For any candidate gamma_si > 0, Fri is strictly linear in [Fc_i, Fv_i, Fd_i, B_i]!
And once initialized or refined jointly via `scipy.optimize.minimize(..., method='SLSQP' / 'trust-constr')`
with analytical Jacobian (replacing MATLAB `fmincon`), variable projection provides a guaranteed
globally-informed starting point so `minimize` never gets trapped in poor local minima of exp(-gamma_si * |dq_i|).
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import minimize, minimize_scalar


@dataclass
class StribeckFitResult:
    fc: np.ndarray      # shape (n,), Fc_i > 0
    fv: np.ndarray      # shape (n,), Fv_i > 0
    fd: np.ndarray      # shape (n,), Fd_i = Fs_i - Fc_i (can be negative or positive, see Table VIII/IX)
    bias: np.ndarray    # shape (n,), B_i >= 0 (or small offset)
    gamma_s: np.ndarray # shape (n,), gamma_si = 1 / q_si > 0


def evaluate_stribeck_joint(
    dq_i: np.ndarray,
    fc_i: float,
    fv_i: float,
    fd_i: float,
    gamma_si: float,
    bias_i: float = 0.0,
) -> np.ndarray:
    """Evaluate Stribeck friction torque (Eq. 18/19) for a single joint."""
    sgn = np.sign(dq_i)
    return (
        fc_i * sgn
        + fv_i * dq_i
        + fd_i * np.exp(-gamma_si * np.abs(dq_i)) * sgn
        + bias_i
    )


def evaluate_stribeck_all(
    dq: np.ndarray,
    fc: np.ndarray,
    fv: np.ndarray,
    fd: np.ndarray,
    gamma_s: np.ndarray,
    bias: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate Stribeck friction torque matrix of shape (M, n) across all joints."""
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=float))
    m, n = dq_arr.shape
    out = np.zeros((m, n), dtype=float)
    b_vec = np.zeros(n, dtype=float) if bias is None else np.asarray(bias, dtype=float)
    for i in range(n):
        out[:, i] = evaluate_stribeck_joint(
            dq_arr[:, i], float(fc[i]), float(fv[i]), float(fd[i]), float(gamma_s[i]), float(b_vec[i])
        )
    return out


def fit_stribeck_single_joint(
    dq_i: np.ndarray,
    gamma_rest_i: np.ndarray,
    include_bias: bool = False,
    gamma_bounds: tuple = (2.0, 400.0),
    init_gamma: Optional[float] = None,
    method: str = "SLSQP",
) -> tuple:
    """Fit Stribeck parameters (Fc_i, Fv_i, Fd_i, B_i, gamma_si) for joint i to residual torque Gamma_rest,i (Eq. 22).

    Replaces MATLAB `fmincon` using `scipy.optimize.minimize` (supports 'SLSQP' and 'trust-constr')
    with analytical gradient and multi-grid variable-projection initialization for global reliability.
    """
    dq_col = np.asarray(dq_i, dtype=float).ravel()
    y_col = np.asarray(gamma_rest_i, dtype=float).ravel()
    sgn = np.sign(dq_col)
    abs_dq = np.abs(dq_col)
    m = len(dq_col)

    # Step 1: Global 1D Variable Projection search over gamma_si (exact linear LS for [Fc, Fv, Fd(, B)] at each gamma)
    def varproj_loss(g_cand: float) -> float:
        exp_term = np.exp(-g_cand * abs_dq) * sgn
        a_mat = np.column_stack([sgn, dq_col, exp_term, np.ones_like(dq_col)]) if include_bias else np.column_stack([sgn, dq_col, exp_term])
        coef, _, _, _ = np.linalg.lstsq(a_mat, y_col, rcond=None)
        fc_c = max(1e-4, float(coef[0]))
        fv_c = max(1e-4, float(coef[1]))
        fd_c = float(coef[2])
        b_c = max(0.0, float(coef[3])) if include_bias else 0.0
        pred = fc_c * sgn + fv_c * dq_col + fd_c * exp_term + b_c
        return float(np.mean((pred - y_col) ** 2))

    grid_gammas = np.geomspace(gamma_bounds[0], gamma_bounds[1], 45)
    if init_gamma is not None and gamma_bounds[0] <= init_gamma <= gamma_bounds[1]:
        grid_gammas = np.sort(np.unique(np.append(grid_gammas, float(init_gamma))))

    losses = [varproj_loss(float(g)) for g in grid_gammas]
    best_idx = int(np.argmin(losses))
    g_lo = float(grid_gammas[max(0, best_idx - 2)])
    g_hi = float(grid_gammas[min(len(grid_gammas) - 1, best_idx + 2)])
    res_1d = minimize_scalar(varproj_loss, bounds=(g_lo, g_hi), method="bounded", options={"xatol": 1e-4})
    g_best = float(res_1d.x)

    exp_term = np.exp(-g_best * abs_dq) * sgn
    a_mat = np.column_stack([sgn, dq_col, exp_term, np.ones_like(dq_col)]) if include_bias else np.column_stack([sgn, dq_col, exp_term])
    coef, _, _, _ = np.linalg.lstsq(a_mat, y_col, rcond=None)
    best_x0 = np.array([
        max(1e-4, float(coef[0])),
        max(1e-4, float(coef[1])),
        float(coef[2]),
        max(0.0, float(coef[3])) if include_bias else 0.0,
        g_best,
    ], dtype=float)

    # Step 2: Constrained nonlinear multivariable optimization (Eq. 22: Fc > 0, Fv > 0, B >= 0, gamma_s > 0)
    y_scale = max(1.0, float(np.std(y_col)))

    if include_bias:
        # Variables: [Fc, Fv, Fd, B, gamma_s]
        x0 = best_x0
        bounds = [
            (1e-5, None),
            (1e-5, None),
            (None, None),
            (1e-6, None),
            (gamma_bounds[0], gamma_bounds[1]),
        ]

        def obj_and_grad(x):
            fc_v, fv_v, fd_v, b_v, gam_v = x
            exp_abs = np.exp(-gam_v * abs_dq)
            exp_sgn = exp_abs * sgn
            res = (fc_v * sgn + fv_v * dq_col + fd_v * exp_sgn + b_v - y_col) / y_scale
            f_val = 0.5 * float(np.dot(res, res)) / m
            factor = 1.0 / (m * y_scale)
            g_fc = factor * float(np.dot(res, sgn))
            g_fv = factor * float(np.dot(res, dq_col))
            g_fd = factor * float(np.dot(res, exp_sgn))
            g_b = factor * float(np.sum(res))
            g_gam = factor * float(np.dot(res, -fd_v * abs_dq * exp_sgn))
            return f_val, np.array([g_fc, g_fv, g_fd, g_b, g_gam], dtype=float)

        res_opt = minimize(
            obj_and_grad,
            x0,
            method=method,
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-10} if method == "SLSQP" else {"maxiter": 300, "gtol": 1e-8},
        )
        fc_opt, fv_opt, fd_opt, b_opt, gam_opt = res_opt.x
    else:
        # Variables: [Fc, Fv, Fd, gamma_s] (aligned with Eq. 19 & Table VIII/IX IHLS output without B_i)
        x0 = np.array([best_x0[0], best_x0[1], best_x0[2], best_x0[4]], dtype=float)
        bounds = [
            (1e-5, None),
            (1e-5, None),
            (None, None),
            (gamma_bounds[0], gamma_bounds[1]),
        ]

        def obj_and_grad_nobias(x):
            fc_v, fv_v, fd_v, gam_v = x
            exp_abs = np.exp(-gam_v * abs_dq)
            exp_sgn = exp_abs * sgn
            res = (fc_v * sgn + fv_v * dq_col + fd_v * exp_sgn - y_col) / y_scale
            f_val = 0.5 * float(np.dot(res, res)) / m
            factor = 1.0 / (m * y_scale)
            g_fc = factor * float(np.dot(res, sgn))
            g_fv = factor * float(np.dot(res, dq_col))
            g_fd = factor * float(np.dot(res, exp_sgn))
            g_gam = factor * float(np.dot(res, -fd_v * abs_dq * exp_sgn))
            return f_val, np.array([g_fc, g_fv, g_fd, g_gam], dtype=float)

        res_opt = minimize(
            obj_and_grad_nobias,
            x0,
            method=method,
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-10} if method == "SLSQP" else {"maxiter": 300, "gtol": 1e-8},
        )
        fc_opt, fv_opt, fd_opt, gam_opt = res_opt.x
        b_opt = 0.0

    return float(fc_opt), float(fv_opt), float(fd_opt), float(b_opt), float(gam_opt)


def fit_stribeck_all_joints(
    dq: np.ndarray,
    gamma_rest: np.ndarray,
    include_bias: bool = False,
    gamma_bounds: tuple = (2.0, 400.0),
    prev_gamma: Optional[np.ndarray] = None,
    method: str = "SLSQP",
) -> StribeckFitResult:
    """Fit Stribeck nonlinear friction model independently for each joint i = 1..n."""
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=float))
    rest_arr = np.atleast_2d(np.asarray(gamma_rest, dtype=float))
    _, n = dq_arr.shape

    fc = np.zeros(n, dtype=float)
    fv = np.zeros(n, dtype=float)
    fd = np.zeros(n, dtype=float)
    bias = np.zeros(n, dtype=float)
    gamma_s = np.zeros(n, dtype=float)

    for i in range(n):
        g_init = None if prev_gamma is None else float(prev_gamma[i])
        fc[i], fv[i], fd[i], bias[i], gamma_s[i] = fit_stribeck_single_joint(
            dq_arr[:, i],
            rest_arr[:, i],
            include_bias=include_bias,
            gamma_bounds=gamma_bounds,
            init_gamma=g_init,
            method=method,
        )

    return StribeckFitResult(fc=fc, fv=fv, fd=fd, bias=bias, gamma_s=gamma_s)
