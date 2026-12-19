"""5th-Order Finite Fourier Series Excitation Trajectory Generation and Condition-Number Optimization
(Section V-A, Eq. 31-32).

For each joint i = 1..n:
    q_i(t)   = q_i0 + sum_{k=1}^5 ( a_{ik} / (w_f * k) * sin(w_f * k * t) - b_{ik} / (w_f * k) * cos(w_f * k * t) )
    dq_i(t)  = sum_{k=1}^5 ( a_{ik} * cos(w_f * k * t) + b_{ik} * sin(w_f * k * t) )
    ddq_i(t) = w_f * sum_{k=1}^5 ( -a_{ik} * k * sin(w_f * k * t) + b_{ik} * k * cos(w_f * k * t) )
where w_f = 0.1 * pi rad/s (period T_f = 20 s).
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from .robots import RobotConfig
from .base_parameters import BaseParameterStructure


@dataclass
class FourierTrajectoryParams:
    q0: np.ndarray     # shape (n,)
    a_coef: np.ndarray # shape (n, 5)
    b_coef: np.ndarray # shape (n, 5)
    omega_f: float = 0.1 * np.pi
    cond_num: float = np.inf


def evaluate_fourier_trajectory(
    params: FourierTrajectoryParams,
    t: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate q(t), dq(t), ddq(t) of shapes (M, n) according to Eq. (31)."""
    t_col = np.asarray(t, dtype=float).reshape(-1, 1)  # (M, 1)
    n = params.q0.shape[0]
    n_harm = params.a_coef.shape[1]
    wf = float(params.omega_f)

    k_vec = np.arange(1, n_harm + 1, dtype=float).reshape(1, -1)  # (1, 5)
    phases = wf * (t_col @ k_vec)  # (M, 5)
    sin_p = np.sin(phases)
    cos_p = np.cos(phases)

    # q(t): (M, n)
    a_scaled = params.a_coef / (wf * k_vec)  # (n, 5)
    b_scaled = params.b_coef / (wf * k_vec)  # (n, 5)
    q = params.q0[None, :] + sin_p @ a_scaled.T - cos_p @ b_scaled.T

    # dq(t): (M, n)
    dq = cos_p @ params.a_coef.T + sin_p @ params.b_coef.T

    # ddq(t): (M, n)
    ak_k = wf * (params.a_coef * k_vec)
    bk_k = wf * (params.b_coef * k_vec)
    ddq = -sin_p @ ak_k.T + cos_p @ bk_k.T

    return q, dq, ddq


def _sample_feasible_fourier_candidate(
    robot: RobotConfig,
    rng: np.random.Generator,
    t_check: np.ndarray,
    omega_f: float = 0.1 * np.pi,
    amp_scale: float = 1.0,
) -> FourierTrajectoryParams:
    """Sample a random 5-harmonic Fourier trajectory strictly satisfying Eq. (32) joint limits."""
    n = robot.dof
    n_harm = 5
    k_vec = np.arange(1, n_harm + 1, dtype=float)[None, :]

    q_mid = 0.5 * (robot.q_min + robot.q_max)
    q_half_span = 0.5 * (robot.q_max - robot.q_min)

    q0 = q_mid + rng.uniform(-0.22, 0.22, size=n) * q_half_span
    # Harmonic decay ~ 1 / k^0.85 keeps velocity & acceleration smooth while strongly exciting all harmonics
    raw_a = rng.uniform(-1.0, 1.0, size=(n, n_harm)) / (k_vec ** 0.85)
    raw_b = rng.uniform(-1.0, 1.0, size=(n, n_harm)) / (k_vec ** 0.85)

    cand = FourierTrajectoryParams(q0=q0, a_coef=raw_a, b_coef=raw_b, omega_f=omega_f)
    q, dq, ddq = evaluate_fourier_trajectory(cand, t_check)

    # Scale per-joint amplitudes so q, dq, ddq all stay comfortably within [min, max] bounds (Eq. 32)
    for i in range(n):
        q_dev = np.max(np.abs(q[:, i] - q0[i])) + 1e-9
        avail_q = 0.88 * amp_scale * min(q0[i] - robot.q_min[i], robot.q_max[i] - q0[i])
        s_q = avail_q / q_dev

        dq_peak = np.max(np.abs(dq[:, i])) + 1e-9
        s_dq = (0.85 * amp_scale * robot.dq_max[i]) / dq_peak

        ddq_peak = np.max(np.abs(ddq[:, i])) + 1e-9
        s_ddq = (0.85 * amp_scale * robot.ddq_max[i]) / ddq_peak

        scale_i = min(s_q, s_dq, s_ddq)
        cand.a_coef[i, :] *= scale_i
        cand.b_coef[i, :] *= scale_i

    return cand


def generate_trajectory_suite(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    n_trajectories: int = 13,
    seed: int = 202304,
    n_search_ident: int = 60,
    n_search_other: int = 15,
) -> List[FourierTrajectoryParams]:
    """Generate 13 distinct persistently-exciting finite Fourier trajectories (Section V-A/B/C):
      - Trajectory 1 (index 0): Identification trajectory optimized for minimal cond(Phi_b) (Eq. 32).
      - Trajectories 2..5 (indices 1..4): Validation trajectories VT1..VT4.
      - Trajectories 6..9 (indices 5..8): BPNN training/validation Set 1.
      - Trajectories 10..13 (indices 9..12): Independent testing Set 2 (Test1..Test4).
    """
    rng = np.random.default_rng(seed)
    # Coarse grid of 200 time steps over one 20s period for fast condition-number optimization
    t_coarse = np.linspace(0.0, 20.0, 200, endpoint=False)
    omega_f = 0.1 * np.pi

    suite: List[FourierTrajectoryParams] = []

    for traj_idx in range(n_trajectories):
        n_trials = n_search_ident if traj_idx == 0 else n_search_other
        # Slightly vary amplitude profile across validation/test trajectories for rich speed coverage (including low speeds!)
        amp_scale = 1.0 if traj_idx == 0 else float(rng.uniform(0.68, 0.98))

        best_cand = None
        best_cond = np.inf

        for _ in range(n_trials):
            cand = _sample_feasible_fourier_candidate(
                robot, rng, t_coarse, omega_f=omega_f, amp_scale=amp_scale
            )
            q_c, dq_c, ddq_c = evaluate_fourier_trajectory(cand, t_coarse)
            phi_b = base_struct.compute_full_base_regressor(robot, q_c, dq_c, ddq_c, friction_mode="linear")
            phi_2d = phi_b.reshape(-1, phi_b.shape[2])
            # Normalize columns lightly or evaluate direct condition number cond(Phi_b) (Eq. 32)
            s_vals = np.linalg.svd(phi_2d, compute_uv=False)
            cond_val = float(s_vals[0] / max(1e-12, s_vals[-1]))
            cand.cond_num = cond_val
            if cond_val < best_cond:
                best_cond = cond_val
                best_cand = cand

        assert best_cand is not None
        suite.append(best_cand)

    return suite
