"""
Excitation trajectory design and signal processing pipeline:
  - 4th-order finite Fourier series trajectories (Paper Eq. 43, Tf = 6 s, Ts = 1 ms)
  - 10-cycle time-domain averaging (Paper Eq. 44)
  - Frequency-domain position reconstruction and analytical differentiation ([32] Swevers 2007)
  - Zero-phase 4th-order low-pass Butterworth torque filter with 80 Hz cutoff ([9])
  - Central difference velocity and acceleration differentiation for validation sets ([9])
  - Table I 20 dataset combinations DS_1 .. DS_20
"""

from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.signal import butter, filtfilt

from .regressor_eds_bds import BaseParameterReduction, compute_eds_regressor
from .robot_kinematics import RobotConfig


# Exact Table I combinations: i -> (h, j, k) in 1-based trajectory indices (1..6)
TABLE_I_COMBINATIONS: list[tuple[int, int, int]] = list(combinations(range(1, 7), 3))


@dataclass
class FourierTrajectorySpec:
    """Parameters of a 6-joint finite Fourier series trajectory (Paper Eq. 43)."""

    order: int        # 4 in Paper Eq. (43)
    period_tf: float  # 6.0 s
    dt: float         # 0.001 s
    q0: np.ndarray    # (n_dof,) offset terms
    a: np.ndarray     # (n_dof, order) sine coefficients
    b: np.ndarray     # (n_dof, order) cosine coefficients

    @property
    def omega_f(self) -> float:
        return 2.0 * np.pi / self.period_tf


def evaluate_fourier_trajectory(
    spec: FourierTrajectorySpec, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact (q, dq, ddq) of shape (N, n_dof) for time vector t of shape (N,)."""
    t_col = np.asarray(t, dtype=float).reshape(-1, 1)  # (N, 1)
    n_dof, order = spec.a.shape
    wf = spec.omega_f

    q = np.broadcast_to(spec.q0, (t_col.shape[0], n_dof)).copy()
    dq = np.zeros_like(q)
    ddq = np.zeros_like(q)

    for k in range(1, order + 1):
        kw = k * wf
        s_kt = np.sin(kw * t_col)  # (N, 1)
        c_kt = np.cos(kw * t_col)  # (N, 1)
        ak = spec.a[:, k - 1][None, :]  # (1, n_dof)
        bk = spec.b[:, k - 1][None, :]  # (1, n_dof)

        q += ak * s_kt + bk * c_kt
        dq += kw * (ak * c_kt - bk * s_kt)
        ddq += -(kw * kw) * (ak * s_kt + bk * c_kt)

    return q, dq, ddq


def design_fourier_trajectories(
    config: RobotConfig,
    eds_reduction: BaseParameterReduction,
    n_trajectories: int = 6,
    order: int = 4,
    period_tf: float = 6.0,
    dt: float = 0.001,
    zero_start_velocity: bool = False,
    n_candidates_per_slot: int = 18,
    seed: int = 2022,
) -> list[FourierTrajectorySpec]:
    """
    Generate well-conditioned 4th-order Fourier excitation or validation trajectories
    within joint position, velocity, and acceleration bounds ([31] Jin & Gans 2015).
    """
    rng = np.random.default_rng(seed)
    n_dof = config.n_dof
    wf = 2.0 * np.pi / period_tf
    # Coarse time grid (120 points) for fast candidate conditioning & limit checks
    t_coarse = np.linspace(0.0, period_tf, 121)

    q_center = 0.5 * (config.q_min + config.q_max)
    q_half_span = 0.5 * (config.q_max - config.q_min)

    selected_specs: list[FourierTrajectorySpec] = []
    for slot in range(n_trajectories):
        best_cond = float("inf")
        best_spec: FourierTrajectorySpec | None = None

        for _ in range(n_candidates_per_slot):
            q0 = q_center + rng.uniform(-0.22, 0.22, size=n_dof) * q_half_span
            # Decay harmonic amplitudes as 1/k so accelerations remain smooth and physical
            harm_scale = 1.0 / np.arange(1, order + 1, dtype=float)
            a = rng.uniform(-1.0, 1.0, size=(n_dof, order)) * harm_scale[None, :]
            b = rng.uniform(-1.0, 1.0, size=(n_dof, order)) * harm_scale[None, :]

            if zero_start_velocity:
                # Enforce dq(0) = wf * sum_{k=1}^order k * a_{i,k} = 0 => adjust a_{i,1}
                ks = np.arange(2, order + 1, dtype=float)
                a[:, 0] = -np.sum(a[:, 1:] * ks[None, :], axis=1)

            spec = FourierTrajectorySpec(order=order, period_tf=period_tf, dt=dt, q0=q0, a=a, b=b)
            _, dq_c, ddq_c = evaluate_fourier_trajectory(spec, t_coarse)

            # Scale amplitudes per joint to utilize ~65%-82% of joint limits safely
            target_util = rng.uniform(0.62, 0.82, size=n_dof)
            for j in range(n_dof):
                osc_span = float(np.max(np.abs(np.sum(a[j]) ) ))  # rough init replaced by exact peak
                q_osc, dq_j, ddq_j = evaluate_fourier_trajectory(spec, t_coarse)
                max_q_exc = float(np.max(np.abs(q_osc[:, j] - q0[j]))) + 1e-8
                avail_q = max(
                    min(float(config.q_max[j] - q0[j]), float(q0[j] - config.q_min[j])),
                    0.2,
                )
                ratio_q = max_q_exc / (0.85 * avail_q)
                ratio_dq = (float(np.max(np.abs(dq_j[:, j]))) + 1e-8) / float(config.dq_max[j])
                ratio_ddq = (float(np.max(np.abs(ddq_j[:, j]))) + 1e-8) / float(config.ddq_max[j])
                scale_j = target_util[j] / max(ratio_q, ratio_dq, ratio_ddq)
                a[j, :] *= scale_j
                b[j, :] *= scale_j

            spec = FourierTrajectorySpec(order=order, period_tf=period_tf, dt=dt, q0=q0, a=a, b=b)
            q_c, dq_c, ddq_c = evaluate_fourier_trajectory(spec, t_coarse)
            W_bar = compute_eds_regressor(config, q_c, dq_c, ddq_c)
            W_b = eds_reduction.reduce_regressor(W_bar).reshape(-1, eds_reduction.n_base)
            # Normalize columns lightly or check condition number directly
            s_vals = np.linalg.svd(W_b, compute_uv=False)
            cond_val = float(s_vals[0] / max(s_vals[-1], 1e-12))
            if cond_val < best_cond:
                best_cond = cond_val
                best_spec = spec

        assert best_spec is not None
        selected_specs.append(best_spec)

    return selected_specs


def average_cycles(
    q_cycles: np.ndarray, tau_cycles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Time-domain synchronous cycle averaging over H=10 cycles (Paper Eq. 44).
    Inputs have shape (n_cycles, N_samples, n_dof) -> outputs have shape (N_samples, n_dof).
    """
    return np.mean(q_cycles, axis=0), np.mean(tau_cycles, axis=0)


def frequency_domain_reconstruct(
    q_avg: np.ndarray,
    dt: float = 0.001,
    period_tf: float = 6.0,
    max_harmonic: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Frequency-domain data filtering approach (Swevers et al. 2007 [32]):
    Projects cycle-averaged positions onto the exact periodic Fourier basis {0..max_harmonic}
    over an integer fundamental period N_p = round(period_tf / dt), filtering out encoder noise
    and computing exact analytical spectral derivatives dQ_n and ddQ_n.
    """
    q_arr = np.asarray(q_avg, dtype=float)
    N_total, n_dof = q_arr.shape
    N_period = int(round(period_tf / dt))
    if N_total < N_period:
        N_period = N_total

    wf = 2.0 * np.pi / period_tf
    t_all = np.arange(N_total, dtype=float) * dt
    t_per = t_all[:N_period]

    # Orthogonal harmonic projection over one exact period [0, Tf)
    q0_hat = np.mean(q_arr[:N_period, :], axis=0)  # (n_dof,)
    a_hat = np.zeros((n_dof, max_harmonic), dtype=float)
    b_hat = np.zeros((n_dof, max_harmonic), dtype=float)

    for k in range(1, max_harmonic + 1):
        s_vec = np.sin(k * wf * t_per)[:, None]
        c_vec = np.cos(k * wf * t_per)[:, None]
        a_hat[:, k - 1] = (2.0 / N_period) * np.sum(q_arr[:N_period, :] * s_vec, axis=0)
        b_hat[:, k - 1] = (2.0 / N_period) * np.sum(q_arr[:N_period, :] * c_vec, axis=0)

    spec_hat = FourierTrajectorySpec(
        order=max_harmonic, period_tf=period_tf, dt=dt, q0=q0_hat, a=a_hat, b=b_hat
    )
    return evaluate_fourier_trajectory(spec_hat, t_all)


def filter_torques_butterworth(
    tau_avg: np.ndarray,
    cutoff_hz: float = 80.0,
    fs_hz: float = 1000.0,
    order: int = 4,
) -> np.ndarray:
    """
    Zero-phase 4th-order low-pass Butterworth filter with 80 Hz cutoff frequency
    applied to cycle-averaged training torques (Paper Section VI.A, [9]).
    """
    b, a = butter(N=order, Wn=cutoff_hz, btype="low", fs=fs_hz)
    return filtfilt(b, a, np.asarray(tau_avg, dtype=float), axis=0)


def central_difference_kinematics(
    q_meas: np.ndarray, dt: float = 0.001
) -> tuple[np.ndarray, np.ndarray]:
    """
    Central difference method for reconstructing joint velocity and acceleration
    during the validation phase (Paper Section VI.A, [9]).
    Uses O(dt^2) central differences on interior points and O(dt^2) one-sided
    differences at the two boundary instants k=0 and k=N-1.
    """
    q = np.asarray(q_meas, dtype=float)
    N, n_dof = q.shape
    dq = np.zeros((N, n_dof), dtype=float)
    ddq = np.zeros((N, n_dof), dtype=float)

    # Interior central differences
    dq[1:-1] = (q[2:] - q[:-2]) / (2.0 * dt)
    ddq[1:-1] = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / (dt * dt)

    # Second-order boundary formulas
    dq[0] = (-3.0 * q[0] + 4.0 * q[1] - q[2]) / (2.0 * dt)
    dq[-1] = (3.0 * q[-1] - 4.0 * q[-2] + q[-3]) / (2.0 * dt)

    ddq[0] = (2.0 * q[0] - 5.0 * q[1] + 4.0 * q[2] - q[3]) / (dt * dt)
    ddq[-1] = (2.0 * q[-1] - 5.0 * q[-2] + 4.0 * q[-3] - q[-4]) / (dt * dt)

    return dq, ddq
