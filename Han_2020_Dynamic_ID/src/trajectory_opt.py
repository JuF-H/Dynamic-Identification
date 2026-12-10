"""Exciting Trajectory Parameterization and Subregressor Condition Number Optimization.

Implements Section IV-B (Eq. 32 - Eq. 34, Table II):
    - 3-harmonic finite Fourier series at 0.1, 0.2, 0.4 Hz (period T = 10 s, 7 params/joint, beta in R^42)
    - Zero initial velocity equality constraint & joint angle/velocity/acceleration analytical bounds
    - Subregressors by physical quantity type (inertial Y_i, gravity Y_g, friction Y_f)
    - Criterion 1, Criterion 2, and Criterion 3 (with measurement noise covariance prior Omega_0)
    - Sequential multi-motion optimization (600*k x 58 stacked normalized observation matrix)
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import minimize

from .dynamics_regressor import (
    N_BASE_TOTAL,
    N_LINKS,
    SUBREGRESSOR_IDX_FRICTION,
    SUBREGRESSOR_IDX_GRAVITY,
    SUBREGRESSOR_IDX_INERTIA,
    compute_minimal_regressor,
)
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification

EXCITING_FREQS_HZ = np.array([0.1, 0.2, 0.4], dtype=np.float64)
EXCITING_OMEGAS = 2.0 * np.pi * EXCITING_FREQS_HZ  # [0.2*pi, 0.4*pi, 0.8*pi]
TRAJ_PERIOD_SEC = 10.0


def evaluate_fourier_trajectory(
    beta: np.ndarray,
    t: np.ndarray,
    omegas: np.ndarray = EXCITING_OMEGAS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate q(t), dq(t), ddq(t) for 6 joints from 42-D parameter vector beta (Eq. 32).

    For each joint j in 0..5, beta_j = [mu_1, mu_2, mu_3, nu_1, nu_2, nu_3, delta]^T:
        q_j(t)   = sum_{i=1}^3 [mu_i * sin(w_i t) + nu_i * cos(w_i t)] + delta
        dq_j(t)  = sum_{i=1}^3 w_i * [mu_i * cos(w_i t) - nu_i * sin(w_i t)]
        ddq_j(t) = sum_{i=1}^3 (-w_i^2) * [mu_i * sin(w_i t) + nu_i * cos(w_i t)]

    Args:
        beta: Parameter array of shape (42,) or (6, 7).
        t: Time vector of shape (M,).
        omegas: Angular frequencies array of shape (3,).

    Returns:
        q, dq, ddq: Arrays of shape (M, 6).
    """
    B = np.asarray(beta, dtype=np.float64).reshape(N_LINKS, 7)
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    wt = np.outer(t_arr, omegas)  # (M, 3)
    sin_wt = np.sin(wt)
    cos_wt = np.cos(wt)

    mu = B[:, 0:3]     # (6, 3)
    nu = B[:, 3:6]     # (6, 3)
    delta = B[:, 6]    # (6,)

    # q: (M, 6)
    q = sin_wt @ mu.T + cos_wt @ nu.T + delta[None, :]
    w_mu = mu * omegas[None, :]
    w_nu = nu * omegas[None, :]
    dq = cos_wt @ w_mu.T - sin_wt @ w_nu.T

    w2_mu = mu * (omegas**2)[None, :]
    w2_nu = nu * (omegas**2)[None, :]
    ddq = -(sin_wt @ w2_mu.T + cos_wt @ w2_nu.T)

    return q, dq, ddq


def compute_omega_inv_sqrt(omega_cov: np.ndarray) -> np.ndarray:
    """Compute symmetric inverse square root Omega^{-1/2} of an (n x n) SPD covariance matrix."""
    eigvals, eigvecs = np.linalg.eigh(np.asarray(omega_cov, dtype=np.float64))
    eigvals_safe = np.maximum(eigvals, 1e-14)
    return (eigvecs * (1.0 / np.sqrt(eigvals_safe))[None, :]) @ eigvecs.T


def compute_omega_sqrt_and_inv_sqrt(omega_cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute both symmetric Omega^{1/2} and Omega^{-1/2} via eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(np.asarray(omega_cov, dtype=np.float64))
    eigvals_safe = np.maximum(eigvals, 1e-14)
    om_half = (eigvecs * np.sqrt(eigvals_safe)[None, :]) @ eigvecs.T
    om_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals_safe))[None, :]) @ eigvecs.T
    return om_half, om_inv_half


def compute_trajectory_condition_metrics(
    Y_unweighted: np.ndarray,
    omega_0_inv_sqrt: np.ndarray | None = None,
    fast_gram: bool = False,
) -> dict[str, float]:
    """Compute whole-regressor and subregressor condition numbers (Table II).

    When fast_gram=True (used inside optimizer objective evaluations), computes singular values via
    symmetric 58x58 Gram matrix Y^T Y eigendecomposition (50x faster than full 3000x58 SVD!).
    Final logged metrics use exact SVD (fast_gram=False).
    """
    m_total = Y_unweighted.shape[0] // N_LINKS
    Y_3d = Y_unweighted.reshape(m_total, N_LINKS, N_BASE_TOTAL)

    if omega_0_inv_sqrt is not None:
        Y_star_3d = np.einsum("ij,mjp->mip", omega_0_inv_sqrt, Y_3d)
        Y_star = Y_star_3d.reshape(m_total * N_LINKS, N_BASE_TOTAL)
    else:
        Y_star = Y_unweighted

    def _cond(mat: np.ndarray) -> float:
        if not fast_gram:
            return float(np.linalg.cond(mat))
        gram = mat.T @ mat
        ev = np.linalg.eigvalsh(gram)
        if ev[0] <= 1e-18:
            return 1e12
        return float(np.sqrt(ev[-1] / ev[0]))

    c_Y = _cond(Y_unweighted)
    c_Yi = _cond(Y_unweighted[:, SUBREGRESSOR_IDX_INERTIA])
    c_Yg = _cond(Y_unweighted[:, SUBREGRESSOR_IDX_GRAVITY])
    c_Yf = _cond(Y_unweighted[:, SUBREGRESSOR_IDX_FRICTION])

    c_Ys = _cond(Y_star)
    c_Ysi = _cond(Y_star[:, SUBREGRESSOR_IDX_INERTIA])
    c_Ysg = _cond(Y_star[:, SUBREGRESSOR_IDX_GRAVITY])
    c_Ysf = _cond(Y_star[:, SUBREGRESSOR_IDX_FRICTION])

    crit1 = c_Y
    crit2 = 10.0 * c_Y + 5.0 * c_Yi + c_Yg + c_Yf
    crit3 = 10.0 * c_Ys + 5.0 * c_Ysi + c_Ysg + c_Ysf

    return {
        "cond_Y": c_Y,
        "cond_Yi": c_Yi,
        "cond_Yg": c_Yg,
        "cond_Yf": c_Yf,
        "cond_Y_star": c_Ys,
        "cond_Yi_star": c_Ysi,
        "cond_Yg_star": c_Ysg,
        "cond_Yf_star": c_Ysf,
        "criterion_1": crit1,
        "criterion_2": crit2,
        "criterion_3": crit3,
    }


def sample_feasible_random_beta(
    rng: np.random.Generator,
    spec: FoxbotSpecification = FOXBOT_SPEC,
    fill_ratio_min: float = 0.45,
    fill_ratio_max: float = 0.88,
) -> np.ndarray:
    """Generate a random strictly feasible 42-D parameter vector beta satisfying Eq. (34).

    Enforces:
        1. Exact zero initial velocity: w_1*mu_1 + w_2*mu_2 + w_3*mu_3 = 0
           by sampling mu_2, mu_3 freely and setting mu_1 = -(w_2*mu_2 + w_3*mu_3) / w_1.
        2. Position, velocity, and acceleration bounds via constructive scaling.
    """
    B = np.zeros((N_LINKS, 7), dtype=np.float64)
    w1, w2, w3 = EXCITING_OMEGAS

    for j in range(N_LINKS):
        q_lo = spec.q_min[j]
        q_hi = spec.q_max[j]
        q_half_span = 0.5 * (q_hi - q_lo)
        q_center = 0.5 * (q_hi + q_lo)

        # Sample raw harmonic coefficients
        mu2 = rng.normal(0.0, 0.5)
        mu3 = rng.normal(0.0, 0.35)
        mu1 = -(w2 * mu2 + w3 * mu3) / w1
        mu = np.array([mu1, mu2, mu3], dtype=np.float64)
        nu = rng.normal(0.0, [0.7, 0.45, 0.3])

        amps = np.sqrt(mu**2 + nu**2)
        if np.sum(amps) < 1e-6:
            nu[0] = 0.5
            amps = np.sqrt(mu**2 + nu**2)

        # Pick small offset delta within middle 30% of joint range
        delta = q_center + rng.uniform(-0.22, 0.22) * q_half_span
        avail_pos = min(q_hi - delta, delta - q_lo) * 0.96

        # Maximum allowed scale s so all 4 inequality bounds in Eq. (34) hold
        s_pos = avail_pos / np.sum(amps)
        s_vel = (0.95 * spec.dq_max[j]) / np.sum(EXCITING_OMEGAS * amps)
        s_acc = (0.95 * spec.ddq_max[j]) / np.sum((EXCITING_OMEGAS**2) * amps)
        s_max = min(s_pos, s_vel, s_acc)

        scale = s_max * rng.uniform(fill_ratio_min, fill_ratio_max)
        B[j, 0:3] = mu * scale
        B[j, 3:6] = nu * scale
        B[j, 6] = delta

    return B.reshape(-1)


def check_trajectory_constraints(
    beta: np.ndarray,
    spec: FoxbotSpecification = FOXBOT_SPEC,
    tol: float = 1e-5,
) -> dict[str, object]:
    """Verify all kinematic equality and inequality constraints in Eq. (34)."""
    B = np.asarray(beta, dtype=np.float64).reshape(N_LINKS, 7)
    mu = B[:, 0:3]
    nu = B[:, 3:6]
    delta = B[:, 6]
    amps = np.sqrt(mu**2 + nu**2)

    eq_err = np.abs(mu @ EXCITING_OMEGAS)  # |sum w_i * mu_i^j|
    sum_amps = np.sum(amps, axis=1)
    q_upper_margin = np.asarray(spec.q_max) - (sum_amps + delta)
    q_lower_margin = (-sum_amps + delta) - np.asarray(spec.q_min)
    dq_margin = np.asarray(spec.dq_max) - (amps @ EXCITING_OMEGAS)
    ddq_margin = np.asarray(spec.ddq_max) - (amps @ (EXCITING_OMEGAS**2))

    min_ineq_margin = float(
        min(
            np.min(q_upper_margin),
            np.min(q_lower_margin),
            np.min(dq_margin),
            np.min(ddq_margin),
        )
    )
    max_eq_err = float(np.max(eq_err))
    is_valid = (max_eq_err <= tol) and (min_ineq_margin >= -tol)
    return {
        "is_valid": is_valid,
        "max_zero_vel_error": max_eq_err,
        "min_inequality_margin": min_ineq_margin,
    }


def _reduce_36_to_beta42(u36: np.ndarray) -> np.ndarray:
    """Map 36 unconstrained DOFs (6 per joint: mu2, mu3, nu1, nu2, nu3, delta) to 42-D beta.

    Analytically satisfies the equality constraint sum_{i=1}^3 w_i * mu_i^j == 0 identically!
    """
    U = np.asarray(u36, dtype=np.float64).reshape(N_LINKS, 6)
    B = np.zeros((N_LINKS, 7), dtype=np.float64)
    w1, w2, w3 = EXCITING_OMEGAS
    mu2 = U[:, 0]
    mu3 = U[:, 1]
    B[:, 0] = -(w2 * mu2 + w3 * mu3) / w1
    B[:, 1] = mu2
    B[:, 2] = mu3
    B[:, 3:6] = U[:, 2:5]
    B[:, 6] = U[:, 5]
    return B.reshape(-1)


def _beta42_to_u36(beta42: np.ndarray) -> np.ndarray:
    """Extract 36 reduced optimization variables from a 42-D beta vector."""
    B = np.asarray(beta42, dtype=np.float64).reshape(N_LINKS, 7)
    U = np.zeros((N_LINKS, 6), dtype=np.float64)
    U[:, 0] = B[:, 1]
    U[:, 1] = B[:, 2]
    U[:, 2:5] = B[:, 3:6]
    U[:, 5] = B[:, 6]
    return U.reshape(-1)


def optimize_sequential_trajectories(
    criterion: int = 3,
    n_motions: int = 5,
    omega_0: np.ndarray | None = None,
    n_points_opt: int = 100,
    max_no_improve_trials: int = 5,
    max_iter_per_trial: int = 65,
    seed: int = 42,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> dict[str, object]:
    """Optimize sequential exciting trajectories per Section IV-B & Table II.

    At step k in {1..n_motions}, optimizes the k-th 10-second motion beta_k (discretized into
    100 points -> 600 regressor rows) appended below the previously optimized 600*(k-1) rows,
    with friction exponents fixed at alpha_j = 1.

    Uses reduced-coordinate SLSQP (equality constraint satisfied identically to machine precision)
    with multi-start trials as described in Section IV-B.
    """
    assert criterion in (1, 2, 3)
    rng = np.random.default_rng(seed)
    t_opt = np.linspace(0.0, TRAJ_PERIOD_SEC, n_points_opt, endpoint=False)
    alpha_ones = np.ones(N_LINKS, dtype=np.float64)

    if omega_0 is not None:
        omega_0_inv_sqrt = compute_omega_inv_sqrt(omega_0)
    else:
        omega_0_inv_sqrt = np.eye(N_LINKS, dtype=np.float64)

    q_min_arr = np.asarray(spec.q_min, dtype=np.float64)
    q_max_arr = np.asarray(spec.q_max, dtype=np.float64)
    dq_max_arr = np.asarray(spec.dq_max, dtype=np.float64)
    ddq_max_arr = np.asarray(spec.ddq_max, dtype=np.float64)

    def ineq_constraints_u36(u36: np.ndarray) -> np.ndarray:
        """All entries must be >= 0 (with 1e-5 safety margin for strict feasibility)."""
        beta = _reduce_36_to_beta42(u36)
        B = beta.reshape(N_LINKS, 7)
        amps = np.sqrt(B[:, 0:3] ** 2 + B[:, 3:6] ** 2 + 1e-16)
        sum_amps = np.sum(amps, axis=1)
        delta = B[:, 6]

        c1 = q_max_arr - (sum_amps + delta) - 1e-5
        c2 = (-sum_amps + delta) - q_min_arr - 1e-5
        c3 = dq_max_arr - (amps @ EXCITING_OMEGAS) - 1e-5
        c4 = ddq_max_arr - (amps @ (EXCITING_OMEGAS**2)) - 1e-5
        return np.concatenate([c1, c2, c3, c4])

    Y_accum = np.empty((0, N_BASE_TOTAL), dtype=np.float64)
    G_accum = np.zeros((N_BASE_TOTAL, N_BASE_TOTAL), dtype=np.float64)
    G_star_accum = np.zeros((N_BASE_TOTAL, N_BASE_TOTAL), dtype=np.float64)
    betas_opt: list[np.ndarray] = []
    iteration_metrics: list[dict[str, float]] = []

    def _cond_from_gram(gram: np.ndarray, idx: np.ndarray | None = None) -> float:
        sub = gram if idx is None else gram[np.ix_(idx, idx)]
        ev = np.linalg.eigvalsh(sub)
        if ev[0] <= 1e-18:
            return 1e12
        return float(np.sqrt(ev[-1] / ev[0]))

    for k in range(1, n_motions + 1):
        def objective_u36(u36: np.ndarray) -> float:
            beta = _reduce_36_to_beta42(u36)
            q_k, dq_k, ddq_k = evaluate_fourier_trajectory(beta, t_opt)
            Y_k_3d = compute_minimal_regressor(q_k, dq_k, ddq_k, alpha=alpha_ones, spec=spec)
            Y_k = Y_k_3d.reshape(n_points_opt * N_LINKS, N_BASE_TOTAL)

            if criterion == 1:
                G_tot = G_accum + (Y_k.T @ Y_k)
                return _cond_from_gram(G_tot)
            if criterion == 2:
                G_tot = G_accum + (Y_k.T @ Y_k)
                return (
                    10.0 * _cond_from_gram(G_tot)
                    + 5.0 * _cond_from_gram(G_tot, SUBREGRESSOR_IDX_INERTIA)
                    + _cond_from_gram(G_tot, SUBREGRESSOR_IDX_GRAVITY)
                    + _cond_from_gram(G_tot, SUBREGRESSOR_IDX_FRICTION)
                )
            # Criterion 3: whitened with Omega_0^{-1/2}
            Y_k_star = np.einsum("ij,mjp->mip", omega_0_inv_sqrt, Y_k_3d).reshape(
                n_points_opt * N_LINKS, N_BASE_TOTAL
            )
            Gs_tot = G_star_accum + (Y_k_star.T @ Y_k_star)
            return (
                10.0 * _cond_from_gram(Gs_tot)
                + 5.0 * _cond_from_gram(Gs_tot, SUBREGRESSOR_IDX_INERTIA)
                + _cond_from_gram(Gs_tot, SUBREGRESSOR_IDX_GRAVITY)
                + _cond_from_gram(Gs_tot, SUBREGRESSOR_IDX_FRICTION)
            )

        # Pre-screen 30 random feasible candidates to get strong diverse starting points
        candidates = [sample_feasible_random_beta(rng, spec=spec) for _ in range(30)]
        cand_costs = [float(objective_u36(_beta42_to_u36(b))) for b in candidates]
        order = np.argsort(cand_costs)
        sorted_starts = [candidates[idx] for idx in order]

        # Initialize best solution with the best strictly feasible candidate
        best_beta = sorted_starts[0].copy()
        best_cost = float(cand_costs[order[0]])
        no_improve = 0
        max_total_trials = max_no_improve_trials + 3

        trial_idx = 0
        while no_improve < max_no_improve_trials and trial_idx < max_total_trials:
            if trial_idx < len(sorted_starts) and trial_idx < 3:
                b0 = sorted_starts[trial_idx]
            else:
                b0 = sample_feasible_random_beta(rng, spec=spec)
            trial_idx += 1

            u0 = _beta42_to_u36(b0)
            res = minimize(
                objective_u36,
                u0,
                method="SLSQP",
                constraints={"type": "ineq", "fun": ineq_constraints_u36},
                options={"maxiter": max_iter_per_trial, "ftol": 1e-2, "disp": False},
            )
            b_cand = _reduce_36_to_beta42(res.x)
            chk = check_trajectory_constraints(b_cand, spec=spec, tol=1e-3)
            cost_cand = float(objective_u36(res.x)) if chk["is_valid"] else np.inf

            if cost_cand < best_cost - 0.1:
                best_cost = cost_cand
                best_beta = b_cand
                no_improve = 0
            else:
                no_improve += 1

        assert best_beta is not None
        betas_opt.append(best_beta)
        q_k, dq_k, ddq_k = evaluate_fourier_trajectory(best_beta, t_opt)
        Y_k_3d = compute_minimal_regressor(q_k, dq_k, ddq_k, alpha=alpha_ones, spec=spec)
        Y_k = Y_k_3d.reshape(n_points_opt * N_LINKS, N_BASE_TOTAL)
        Y_k_star = np.einsum("ij,mjp->mip", omega_0_inv_sqrt, Y_k_3d).reshape(
            n_points_opt * N_LINKS, N_BASE_TOTAL
        )
        G_accum = G_accum + (Y_k.T @ Y_k)
        G_star_accum = G_star_accum + (Y_k_star.T @ Y_k_star)
        Y_accum = Y_k if Y_accum.shape[0] == 0 else np.vstack([Y_accum, Y_k])

        step_metrics = compute_trajectory_condition_metrics(Y_accum, omega_0_inv_sqrt)
        step_metrics["motion_step"] = k
        iteration_metrics.append(step_metrics)

    return {
        "criterion": criterion,
        "betas": np.array(betas_opt, dtype=np.float64),  # (n_motions, 42)
        "history_metrics": iteration_metrics,
        "Y_opt_100pts": Y_accum,
    }
