"""Excitation trajectory optimization (Eqs. 9-10), 5-part spliced CNN trajectory (Fig. 3), and payload Z trajectory."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kinematics import (
    RobotDHConfig,
    forward_kinematics_tcp,
    geometric_jacobian,
    inverse_kinematics_dls,
)
from .rbd_regressor import BaseParameterReducer


@dataclass
class FourierTrajectoryParams:
    """5th-order Fourier series trajectory parameters for 6 joints (Eq. 9).

    q_i(t) = sum_{k=1}^5 [a_{ik} sin(k*omega*t) + b_{ik} cos(k*omega*t)] + q_{i0}
    Satisfying smooth start/stop constraints dq_i(0) = ddq_i(0) = 0 (Eq. 10).
    """

    a: np.ndarray  # (6, 5)
    b: np.ndarray  # (6, 5)
    q0: np.ndarray  # (6,)
    omega: float = 0.2 * np.pi  # 0.2*pi rad/s -> T = 10 s

    def evaluate(self, t: np.ndarray, time_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate q(t/s), dq(t/s)/dt, ddq(t/s)/dt^2 for time-stretching factor s = time_scale.

        When time_scale = m (e.g., m = 1, 2, 3, 4, 5 in Fig. 3):
            F_part(t) = f(t / m), with period m * T, velocity scaled by 1/m, acceleration scaled by 1/m^2.
        """
        t_arr = np.asarray(t, dtype=np.float64)
        w_eff = self.omega / float(time_scale)
        k = np.arange(1, 6, dtype=np.float64)  # (5,)
        kw = k * w_eff  # (5,)

        phase = np.outer(t_arr, kw)  # (N, 5)
        sin_p = np.sin(phase)
        cos_p = np.cos(phase)

        # q: (N, 6)
        q = sin_p @ self.a.T + cos_p @ self.b.T + self.q0[None, :]
        dq = (cos_p * kw[None, :]) @ self.a.T - (sin_p * kw[None, :]) @ self.b.T
        kw2 = kw * kw
        ddq = -(sin_p * kw2[None, :]) @ self.a.T - (cos_p * kw2[None, :]) @ self.b.T
        return q, dq, ddq


def _complete_boundary_constrained_coeffs(
    a_free: np.ndarray,
    b_free: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytically enforce dq_i(0) = 0 and ddq_i(0) = 0 on 5th harmonic (Eq. 10).

    dq_i(0) = omega * sum_{k=1}^5 k * a_{ik} = 0  => a_{i5} = -(1/5) sum_{k=1}^4 k * a_{ik}
    ddq_i(0) = -omega^2 * sum_{k=1}^5 k^2 * b_{ik} = 0 => b_{i5} = -(1/25) sum_{k=1}^4 k^2 * b_{ik}
    """
    k4 = np.arange(1, 5, dtype=np.float64)
    a5 = -np.sum(a_free * k4[None, :], axis=1, keepdims=True) / 5.0
    b5 = -np.sum(b_free * (k4 * k4)[None, :], axis=1, keepdims=True) / 25.0
    return np.hstack([a_free, a5]), np.hstack([b_free, b5])


def optimize_fourier_excitation(
    dh: RobotDHConfig | None = None,
    reducer: BaseParameterReducer | None = None,
    omega: float = 0.2 * np.pi,
    max_vel_rad_s: float = 1.0,
    max_acc_rad_s2: float = 3.5,
    n_candidates: int = 80,
    seed: int = 101,
) -> tuple[FourierTrajectoryParams, float]:
    """Design a well-conditioned 5th-order Fourier excitation trajectory satisfying Eq. (10).

    Uses evolutionary random search / genetic mutation over boundary-feasible Fourier parameters
    to minimize the condition number of the stacked minimal base regressor Y_tilde.
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()
    if reducer is None:
        reducer = BaseParameterReducer.build(dh=dh, include_friction=True)

    rng = np.random.default_rng(seed)
    period = 2.0 * np.pi / omega
    t_eval = np.linspace(0.0, period, 200, endpoint=False)

    q_margin = 0.75
    q_center = 0.5 * (dh.joint_min_rad + dh.joint_max_rad)
    q_half_span = 0.5 * (dh.joint_max_rad - dh.joint_min_rad) * q_margin

    best_cond = float("inf")
    best_params: FourierTrajectoryParams | None = None

    for idx in range(n_candidates):
        if best_params is not None and idx > n_candidates // 2:
            # Mutate around current best candidate (GA mutation step)
            a_free = best_params.a[:, :4] + rng.normal(0.0, 0.04, size=(6, 4))
            b_free = best_params.b[:, :4] + rng.normal(0.0, 0.04, size=(6, 4))
            q0 = best_params.q0 + rng.normal(0.0, 0.05, size=6)
            q0 = np.clip(q0, q_center - 0.25 * q_half_span, q_center + 0.25 * q_half_span)
        else:
            a_free = rng.uniform(-0.28, 0.28, size=(6, 4))
            b_free = rng.uniform(-0.28, 0.28, size=(6, 4))
            q0 = q_center + rng.uniform(-0.2, 0.2, size=6) * q_half_span

        a_full, b_full = _complete_boundary_constrained_coeffs(a_free, b_free)
        cand = FourierTrajectoryParams(a=a_full, b=b_full, q0=q0, omega=omega)
        q, dq, ddq = cand.evaluate(t_eval)

        # Scale amplitudes per joint if velocity, acceleration, or position bounds are exceeded
        for j in range(6):
            vel_peak = float(np.max(np.abs(dq[:, j])))
            acc_peak = float(np.max(np.abs(ddq[:, j])))
            osc = q[:, j] - q0[j]
            osc_peak = float(np.max(np.abs(osc)))
            avail_span = float(
                min(dh.joint_max_rad[j] - q0[j], q0[j] - dh.joint_min_rad[j]) * 0.88
            )

            scale_vel = max_vel_rad_s / max(vel_peak, 1e-8)
            scale_acc = max_acc_rad_s2 / max(acc_peak, 1e-8)
            scale_pos = avail_span / max(osc_peak, 1e-8)
            # Scale up slightly if under-stimulated while respecting all limits
            target_scale = min(scale_vel * 0.92, scale_acc * 0.92, scale_pos)
            a_full[j] *= target_scale
            b_full[j] *= target_scale

        cand = FourierTrajectoryParams(a=a_full, b=b_full, q0=q0, omega=omega)
        q, dq, ddq = cand.evaluate(t_eval)

        # Workspace check: keep TCP above base table (z > 0.12 m)
        _, p_tcp = forward_kinematics_tcp(q, dh)
        if np.min(p_tcp[:, 2]) < 0.10:
            continue

        Y_tilde = reducer.compute_base_regressor(q, dq, ddq, dh=dh).reshape(-1, reducer.n_base)
        cond_val = float(np.linalg.cond(Y_tilde))
        if cond_val < best_cond:
            best_cond = cond_val
            best_params = cand

    if best_params is None:
        raise RuntimeError("Failed to find workspace-feasible excitation trajectory.")

    return best_params, best_cond


def generate_spliced_five_part_trajectory(
    base_traj: FourierTrajectoryParams,
    dt: float = 0.001,
    total_points: int = 208000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate the 5-part multi-speed spliced continuous trajectory F_i(t) (p. 3688 Step 2 & Fig. 3).

    Splices f_i(t), f_i(t/2), f_i(t/3), f_i(t/4), f_i(t/5) sequentially with durations 1 : 2 : 3 : 4 : 5.
    Because f_i is periodic and satisfies df_i/dt(0) = d^2f_i/dt^2(0) = 0, position, velocity, and
    acceleration are all C^2 continuous across every splice boundary.

    Args:
        base_traj: base Fourier trajectory f_i(t).
        dt: sampling period in seconds (1 ms = 0.001 s).
        total_points: total number of samples N (multiple of 10; 208,000 in paper).

    Returns:
        t_all: (N,) timestamps in seconds.
        q_all, dq_all, ddq_all: each (N, 6).
    """
    if total_points % 10 != 0:
        raise ValueError(f"total_points must be a multiple of 10 (got {total_points}).")

    total_duration = total_points * dt
    # Sum of relative durations (1 + 2 + 3 + 4 + 5) = 15
    t_part1 = total_duration / 15.0
    omega_adjusted = 2.0 * np.pi / t_part1

    adjusted_traj = FourierTrajectoryParams(
        a=base_traj.a.copy(),
        b=base_traj.b.copy(),
        q0=base_traj.q0.copy(),
        omega=omega_adjusted,
    )

    # Exact integer partition of total_points with ratios 1:2:3:4:5
    ratios = np.array([1, 2, 3, 4, 5], dtype=int)
    counts = (total_points * ratios) // 15
    counts[-1] = total_points - int(np.sum(counts[:-1]))

    q_parts, dq_parts, ddq_parts = [], [], []
    for scale, n_pts in zip(ratios, counts):
        t_local = np.arange(n_pts, dtype=np.float64) * dt
        # Adjust local period slightly on the last segment if integer rounding differed by a few samples
        seg_duration = n_pts * dt
        seg_traj = FourierTrajectoryParams(
            a=adjusted_traj.a,
            b=adjusted_traj.b,
            q0=adjusted_traj.q0,
            omega=(2.0 * np.pi * float(scale)) / seg_duration,
        )
        q_s, dq_s, ddq_s = seg_traj.evaluate(t_local, time_scale=float(scale))
        q_parts.append(q_s)
        dq_parts.append(dq_s)
        ddq_parts.append(ddq_s)

    t_all = np.arange(total_points, dtype=np.float64) * dt
    return (
        t_all,
        np.vstack(q_parts),
        np.vstack(dq_parts),
        np.vstack(ddq_parts),
    )


def generate_cartesian_z_payload_trajectory(
    duration_s: float,
    dt: float = 0.001,
    z_stroke_m: float = 0.34,
    n_cycles: int = 1,
    dh: RobotDHConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth Cartesian Z-axis downward cruise trajectory for payload identification (p. 3693 & Fig. 10).

    Uses a smooth C^2 cosine-blended constant-velocity downward stroke along Cartesian Z (15% ramp-up,
    70% steady cruise, 15% ramp-down), keeping X, Y and downward tool orientation constant across {15s, 30s, 60s}.
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()

    # Non-singular reference pose with tool pointing vertically downward (-Z_0), matching Fig. 9
    q_ref = np.deg2rad(np.array([15.0, -25.0, -35.0, 0.0, -30.0, 15.0], dtype=np.float64))
    R_ref, p_ref = forward_kinematics_tcp(q_ref, dh)

    n_pts = int(round(duration_s / dt))
    n_pts = (n_pts // 10) * 10
    t = np.arange(n_pts, dtype=np.float64) * dt
    T = n_pts * dt

    # Smooth C^2 trapezoidal velocity profile (15% smooth ramp, 70% constant cruise, 15% smooth ramp)
    tau = t / T
    r = 0.15
    vel_shape = np.ones_like(tau)
    m_up = tau < r
    m_dn = tau > (1.0 - r)
    vel_shape[m_up] = 0.5 * (1.0 - np.cos(np.pi * tau[m_up] / r))
    vel_shape[m_dn] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - tau[m_dn]) / r))
    s = np.cumsum(vel_shape)
    s = (s - s[0]) / max(s[-1] - s[0], 1e-12)

    # Move downward along Z from +0.5*stroke to -0.5*stroke
    dz = -abs(z_stroke_m) * s

    n_key = min(n_pts, 500)
    idx_key = np.linspace(0, n_pts - 1, n_key).astype(int)
    q_key = np.zeros((n_key, 6), dtype=np.float64)
    q_curr = q_ref.copy()

    for k_i, sample_idx in enumerate(idx_key):
        p_target = p_ref.copy()
        p_target[2] = p_ref[2] + 0.5 * abs(z_stroke_m) + dz[sample_idx]
        q_curr = inverse_kinematics_dls(p_target, R_ref, q_curr, dh=dh, max_iter=30, tol=1e-10)
        q_key[k_i] = q_curr

    from scipy.interpolate import CubicSpline

    t_key = t[idx_key]
    cs = CubicSpline(t_key, q_key, axis=0, bc_type="clamped")
    q_traj = cs(t)
    dq_traj = cs(t, 1)
    ddq_traj = cs(t, 2)
    return t, q_traj, dq_traj, ddq_traj
