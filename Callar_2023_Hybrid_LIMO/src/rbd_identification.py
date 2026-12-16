"""Upstream Rigid Body Dynamics (RBD) preprocessing, QR base-parameter reduction, OLS identification, and excitation optimization."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from scipy import linalg, optimize, signal

from .kinematics_iiwa14 import (
    IIWA14_DDQ_MAX,
    IIWA14_DQ_MAX,
    IIWA14_Q_MAX,
    forward_kinematics_all_links,
)
from .rbd_regressor import rne_regressor


def zero_phase_lowpass(data: np.ndarray, dt: float, cutoff_hz: float = 15.0, order: int = 4) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass filter along axis 0."""
    arr = np.asarray(data, dtype=np.float64)
    fs = 1.0 / dt
    nyq = 0.5 * fs
    if cutoff_hz >= nyq or arr.shape[0] <= 3 * (order + 1):
        return arr.copy()
    b, a = signal.butter(order, cutoff_hz / nyq, btype="low")
    return signal.filtfilt(b, a, arr, axis=0)


def filter_and_differentiate(
    q_meas: np.ndarray,
    tau_meas: np.ndarray,
    dt: float,
    cutoff_hz: float = 15.0,
    order: int = 4,
    segment_slices: Optional[list] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Low-pass filter q_meas and tau_meas, and compute dq_meas and ddq_meas by numeric differentiation.

    Matches Section III-A & III-D: low-pass filtering reduces noise amplification from numeric
    differentiation of joint positions and attenuates actuator transmission torque ripples.
    """
    q_arr = np.asarray(q_meas, dtype=np.float64)
    tau_arr = np.asarray(tau_meas, dtype=np.float64)

    if segment_slices is None:
        segment_slices = [(0, q_arr.shape[0])]

    q_filt = np.zeros_like(q_arr)
    dq_est = np.zeros_like(q_arr)
    ddq_est = np.zeros_like(q_arr)
    tau_filt = np.zeros_like(tau_arr)

    for start, end in segment_slices:
        # Apply identical zero-phase Butterworth low-pass filter to q_meas and tau_meas
        # so the linear regressor system tau_f = K(q_f, dq_f, ddq_f) * Phi has zero filter-gain mismatch.
        qf = zero_phase_lowpass(q_arr[start:end], dt=dt, cutoff_hz=cutoff_hz, order=order)
        tf = zero_phase_lowpass(tau_arr[start:end], dt=dt, cutoff_hz=cutoff_hz, order=order)
        dq = np.gradient(qf, dt, axis=0, edge_order=2)
        ddq = np.gradient(dq, dt, axis=0, edge_order=2)

        q_filt[start:end] = qf
        dq_est[start:end] = dq
        ddq_est[start:end] = ddq
        tau_filt[start:end] = tf

    return q_filt, dq_est, ddq_est, tau_filt


def qr_base_parameter_reduction(
    K_stacked: np.ndarray,
    rel_tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Perform pivoted QR rank reduction on stacked regressor K_bar in R^{(7N) x 84}.

    Follows Khalil & Dombre [9]:
        K_bar @ P = Q @ R,   R = [[R1, R2], [0, 0]]
        Phi_b = Phi_indep + R1^{-1} R2 Phi_dep

    Returns:
        pivot_indep: Indices of identifiable base columns (length b = 57 for KUKA iiwa 14).
        pivot_dep: Indices of dependent/unidentifiable columns (length 84 - b = 27).
        regroup_matrix: Beta = R1^{-1} @ R2 of shape (b, 84 - b).
        rank: Numerical rank b.
    """
    _, R, P = linalg.qr(K_stacked, mode="economic", pivoting=True)
    diag_abs = np.abs(np.diag(R))
    if diag_abs.size == 0 or diag_abs[0] == 0.0:
        raise RuntimeError("Stacked regressor matrix is identically zero.")

    tol = max(rel_tol * diag_abs[0], max(K_stacked.shape) * np.finfo(np.float64).eps * diag_abs[0])
    rank = int(np.sum(diag_abs > tol))

    pivot_indep = P[:rank]
    pivot_dep = P[rank:]
    R1 = R[:rank, :rank]
    R2 = R[:rank, rank:]
    regroup_matrix = linalg.solve_triangular(R1, R2, lower=False) if pivot_dep.size > 0 else np.zeros((rank, 0))
    return pivot_indep, pivot_dep, regroup_matrix, rank


@dataclass
class RBDIdentificationResult:
    """ Identified upstream RBD model parameters and diagnostics."""

    pivot_indep: np.ndarray
    pivot_dep: np.ndarray
    regroup_matrix: np.ndarray
    phi_base_ls: np.ndarray
    rank: int
    cond_kb: float
    cond_kb_equilibrated: float
    train_mse_per_joint: np.ndarray
    train_mse_avg: float


class UpstreamRBDModel:
    """Parametric Rigid Body Dynamics model F_RBD identified via QR reduction + OLS pseudo-inverse."""

    def __init__(self):
        self.result: Optional[RBDIdentificationResult] = None

    def fit(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        tau_meas: np.ndarray,
        rel_tol: float = 1e-7,
        ridge_lambda: float = 0.0,
    ) -> RBDIdentificationResult:
        K_3d = rne_regressor(q, dq, ddq)  # (N, 7, 84)
        K_bar = K_3d.reshape(-1, 84)
        tau_bar = np.asarray(tau_meas, dtype=np.float64).reshape(-1)

        pivot_indep, pivot_dep, regroup_matrix, rank = qr_base_parameter_reduction(K_bar, rel_tol=rel_tol)
        K_b = K_bar[:, pivot_indep]  # (7N, 57)

        # Column-equilibrated SVD / OLS pseudo-inverse with optional tiny Tikhonov damping on noisy data
        col_norms = np.linalg.norm(K_b, axis=0)
        col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
        K_b_eq = K_b / col_norms[None, :]
        U, svals_eq, Vt = linalg.svd(K_b_eq, full_matrices=False)
        cond_kb_eq = float(svals_eq[0] / svals_eq[-1])

        svals_raw = linalg.svdvals(K_b)
        cond_kb = float(svals_raw[0] / svals_raw[-1])

        if ridge_lambda > 0.0:
            reg = (ridge_lambda * svals_eq[0]) ** 2
            filt = svals_eq / (svals_eq ** 2 + reg)
        else:
            filt = 1.0 / svals_eq
        phi_eq = Vt.T @ (filt * (U.T @ tau_bar))
        phi_base_ls = phi_eq / col_norms

        tau_pred = (K_b @ phi_base_ls).reshape(-1, 7)
        mse_per_joint = np.mean((tau_pred - tau_meas) ** 2, axis=0)
        mse_avg = float(np.mean(mse_per_joint))

        self.result = RBDIdentificationResult(
            pivot_indep=pivot_indep,
            pivot_dep=pivot_dep,
            regroup_matrix=regroup_matrix,
            phi_base_ls=phi_base_ls,
            rank=rank,
            cond_kb=cond_kb,
            cond_kb_equilibrated=cond_kb_eq,
            train_mse_per_joint=mse_per_joint,
            train_mse_avg=mse_avg,
        )
        return self.result

    def predict(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        """Compute F_RBD(q, dq, ddq, k) = K_b(q, dq, ddq, k) @ Phi_b^LS."""
        if self.result is None:
            raise RuntimeError("UpstreamRBDModel must be fitted or loaded before calling predict().")

        single = q.ndim == 1
        q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
        dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
        ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=np.float64))

        n = q_arr.shape[0]
        tau_out = np.zeros((n, 7), dtype=np.float64)
        piv = self.result.pivot_indep
        phi_b = self.result.phi_base_ls

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            K_chunk = rne_regressor(q_arr[start:end], dq_arr[start:end], ddq_arr[start:end], chunk_size=chunk_size)
            tau_out[start:end] = np.einsum("njm,m->nj", K_chunk[:, :, piv], phi_b)

        if single:
            return tau_out[0]
        return tau_out

    def theoretical_base_parameters(self, phi_84_true: np.ndarray) -> np.ndarray:
        """Project ground-truth 84 standard parameters onto the identified 57 base subspace."""
        if self.result is None:
            raise RuntimeError("UpstreamRBDModel must be fitted first.")
        phi = np.asarray(phi_84_true, dtype=np.float64)
        return phi[self.result.pivot_indep] + self.result.regroup_matrix @ phi[self.result.pivot_dep]

    def save(self, path: Path) -> None:
        if self.result is None:
            raise RuntimeError("Cannot save unfitted UpstreamRBDModel.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            pivot_indep=self.result.pivot_indep,
            pivot_dep=self.result.pivot_dep,
            regroup_matrix=self.result.regroup_matrix,
            phi_base_ls=self.result.phi_base_ls,
            rank=self.result.rank,
            cond_kb=self.result.cond_kb,
            cond_kb_equilibrated=self.result.cond_kb_equilibrated,
            train_mse_per_joint=self.result.train_mse_per_joint,
            train_mse_avg=self.result.train_mse_avg,
        )

    @classmethod
    def load(cls, path: Path) -> "UpstreamRBDModel":
        data = np.load(path)
        model = cls()
        model.result = RBDIdentificationResult(
            pivot_indep=data["pivot_indep"],
            pivot_dep=data["pivot_dep"],
            regroup_matrix=data["regroup_matrix"],
            phi_base_ls=data["phi_base_ls"],
            rank=int(data["rank"]),
            cond_kb=float(data["cond_kb"]),
            cond_kb_equilibrated=float(data["cond_kb_equilibrated"]),
            train_mse_per_joint=data["train_mse_per_joint"],
            train_mse_avg=float(data["train_mse_avg"]),
        )
        return model


def synthesize_fourier_trajectory(
    t: np.ndarray,
    a_coeffs: np.ndarray,
    b_coeffs: np.ndarray,
    q0: np.ndarray,
    omega0: float,
    joint_freq_mult: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate joint-wise disjunct sinusoidal excitation trajectory (q, dq, ddq) with smooth start/stop.

    Applies a smooth sin^2(pi*t/T) envelope or boundary-matched Fourier synthesis so q(0)=q(T)=q0,
    dq(0)=dq(T)=0, and scales amplitudes safely within KUKA iiwa 14 position/velocity/acceleration limits.
    """
    n_joints, n_harm = a_coeffs.shape
    T_total = float(t[-1] - t[0]) if t.size > 1 else 20.0
    tau_norm = (t - t[0]) / max(T_total, 1e-6)

    # Smooth window w(t) = sin^2(pi * t / T) -> w(0)=w(T)=0, w'(0)=w'(T)=0
    s_env = np.sin(np.pi * tau_norm)
    c_env = np.cos(np.pi * tau_norm)
    w = s_env ** 2
    dw = (2.0 * np.pi / T_total) * s_env * c_env
    ddw = (2.0 * (np.pi ** 2) / (T_total ** 2)) * (c_env ** 2 - s_env ** 2)

    if joint_freq_mult is None:
        # Disjunct base frequency multipliers across joints to maximize wide-workspace parametric identifiability
        joint_freq_mult = np.array([0.85, 0.93, 1.01, 1.09, 1.17, 1.25, 1.33], dtype=np.float64)

    raw_q = np.zeros((t.size, n_joints), dtype=np.float64)
    raw_dq = np.zeros((t.size, n_joints), dtype=np.float64)
    raw_ddq = np.zeros((t.size, n_joints), dtype=np.float64)

    for j in range(n_joints):
        for h in range(1, n_harm + 1):
            w_jh = omega0 * h * joint_freq_mult[j]
            sw = np.sin(w_jh * t)
            cw = np.cos(w_jh * t)
            a_jh = a_coeffs[j, h - 1]
            b_jh = b_coeffs[j, h - 1]

            u = (a_jh / (h * omega0)) * sw - (b_jh / (h * omega0)) * cw
            du = (w_jh / (h * omega0)) * (a_jh * cw + b_jh * sw)
            ddu = -(w_jh ** 2 / (h * omega0)) * (a_jh * sw - b_jh * cw)

            raw_q[:, j] += u
            raw_dq[:, j] += du
            raw_ddq[:, j] += ddu

    # Apply smooth envelope via product rule
    q_osc = w[:, None] * raw_q
    dq_osc = dw[:, None] * raw_q + w[:, None] * raw_dq
    ddq_osc = ddw[:, None] * raw_q + 2.0 * dw[:, None] * raw_dq + w[:, None] * raw_ddq

    # Scale each joint cleanly within physical position, velocity, and acceleration bounds
    q_avail = 0.85 * IIWA14_Q_MAX - np.abs(q0)
    dq_avail = 0.88 * IIWA14_DQ_MAX
    ddq_avail = 0.88 * IIWA14_DDQ_MAX

    max_q = np.maximum(np.max(np.abs(q_osc), axis=0), 1e-8)
    max_dq = np.maximum(np.max(np.abs(dq_osc), axis=0), 1e-8)
    max_ddq = np.maximum(np.max(np.abs(ddq_osc), axis=0), 1e-8)

    scale = np.minimum(1.0, np.minimum(q_avail / max_q, np.minimum(dq_avail / max_dq, ddq_avail / max_ddq)))
    q = q0[None, :] + q_osc * scale[None, :]
    dq = dq_osc * scale[None, :]
    ddq = ddq_osc * scale[None, :]
    return q, dq, ddq


def optimize_excitation_trajectory(
    duration_s: float = 20.0,
    dt: float = 0.004,
    n_harmonics: int = 4,
    n_iters: int = 100,
    seed: int = 42,
) -> dict:
    """Optimize closed-cycle joint-wise disjunct sinusoidal excitation trajectory minimizing cond(K_b).

    Uses exact integer harmonic multipliers over [0, duration_s] so conservative gravity forces are
    strictly orthogonal to direction-dependent friction/hysteresis (Section III-A & Fig. 3).
    """
    rng = np.random.default_rng(seed)
    omega0 = 2.0 * np.pi / duration_s

    joint_harms = np.array(
        [
            [1, 4, 11, 19],
            [2, 5, 13, 21],
            [1, 6, 14, 22],
            [3, 7, 15, 23],
            [2, 8, 16, 24],
            [3, 9, 17, 25],
            [4, 10, 18, 26],
        ],
        dtype=np.int64,
    )[:, :n_harmonics]

    t_coarse = np.linspace(0.0, duration_s, 250, dtype=np.float64)
    dt_c = float(t_coarse[1] - t_coarse[0])

    q_rand = rng.uniform(-0.8 * IIWA14_Q_MAX, 0.8 * IIWA14_Q_MAX, size=(120, 7))
    dq_rand = rng.uniform(-0.8 * IIWA14_DQ_MAX, 0.8 * IIWA14_DQ_MAX, size=(120, 7))
    ddq_rand = rng.uniform(-0.8 * IIWA14_DDQ_MAX, 0.8 * IIWA14_DDQ_MAX, size=(120, 7))
    K_rand = rne_regressor(q_rand, dq_rand, ddq_rand).reshape(-1, 84)
    pivot_indep, _, _, rank = qr_base_parameter_reduction(K_rand)

    def eval_closed_fourier(t_grid: np.ndarray, dt_step: float, phases: np.ndarray, weights: np.ndarray):
        q_out = np.zeros((t_grid.size, 7), dtype=np.float64)
        for j in range(7):
            w_sum = np.zeros(t_grid.size, dtype=np.float64)
            for k in range(n_harmonics):
                h = int(joint_harms[j, k])
                wj = omega0 * h
                base_amp = (
                    (0.46 / (1.0 + 0.55 * k)) * IIWA14_Q_MAX[j]
                    if k < 2
                    else (0.20 / max(k, 1)) * IIWA14_DQ_MAX[j] / wj
                )
                w_sum += weights[j, k] * base_amp * np.sin(wj * t_grid + phases[j, k])
            w_sum *= min(1.0, float(0.86 * IIWA14_Q_MAX[j] / max(np.max(np.abs(w_sum)), 1e-6)))
            v_max = float(np.max(np.abs(np.gradient(w_sum, dt_step))))
            w_sum *= min(1.0, float(0.90 * IIWA14_DQ_MAX[j] / max(v_max, 1e-6)))
            q_out[:, j] = w_sum
        dq_out = np.gradient(q_out, dt_step, axis=0, edge_order=2)
        ddq_out = np.gradient(dq_out, dt_step, axis=0, edge_order=2)
        return q_out, dq_out, ddq_out

    best_phases = None
    best_weights = None
    best_cost = float("inf")

    for _ in range(max(40, n_iters)):
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(7, n_harmonics))
        wt = rng.uniform(0.75, 1.25, size=(7, n_harmonics))
        q_c, dq_c, ddq_c = eval_closed_fourier(t_coarse, dt_c, ph, wt)

        origins, _ = forward_kinematics_all_links(q_c)
        min_z = float(np.min(origins[:, 2:, 2]))
        penalty = 0.0 if min_z >= 0.06 else 5000.0 * (0.06 - min_z + 0.1)

        K_c = rne_regressor(q_c, dq_c, ddq_c).reshape(-1, 84)[:, pivot_indep]
        col_norms = np.maximum(np.linalg.norm(K_c, axis=0), 1e-12)
        svals_eq = linalg.svdvals(K_c / col_norms[None, :])
        cond_eq = float(svals_eq[0] / max(svals_eq[-1], 1e-12)) + penalty
        if cond_eq < best_cost:
            best_cost = cond_eq
            best_phases = ph.copy()
            best_weights = wt.copy()

    n_steps = int(round(duration_s / dt)) + 1
    t_full = np.linspace(0.0, duration_s, n_steps, dtype=np.float64)
    q_full, dq_full, ddq_full = eval_closed_fourier(t_full, dt, best_phases, best_weights)

    idx_sub = np.linspace(0, n_steps - 1, min(1000, n_steps), dtype=int)
    K_sub = rne_regressor(q_full[idx_sub], dq_full[idx_sub], ddq_full[idx_sub]).reshape(-1, 84)[:, pivot_indep]
    svals = linalg.svdvals(K_sub)
    cond_raw = float(svals[0] / svals[-1])
    col_norms = np.maximum(np.linalg.norm(K_sub, axis=0), 1e-12)
    svals_eq = linalg.svdvals(K_sub / col_norms[None, :])
    cond_eq = float(svals_eq[0] / svals_eq[-1])

    origins_full, _ = forward_kinematics_all_links(q_full)
    ee_pos = origins_full[:, 7, :]

    return {
        "t": t_full,
        "q": q_full,
        "dq": dq_full,
        "ddq": ddq_full,
        "ee_pos": ee_pos,
        "a_coeffs": best_weights,
        "b_coeffs": best_phases,
        "rank": rank,
        "cond_kb": cond_raw,
        "cond_kb_equilibrated": cond_eq,
    }
