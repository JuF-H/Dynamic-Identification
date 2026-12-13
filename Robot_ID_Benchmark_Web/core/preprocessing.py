"""Dual-Mode Signal Preprocessing: Dynamic Zero-Phase Butterworth Differentiation & Static Steady-State Extraction."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def infer_pose_clusters(positions: np.ndarray, jump_threshold_rad: float = 1e-2) -> np.ndarray:
    """Cluster consecutive samples into stationary pose IDs when ||q[k] - q[k-1]||_2 > jump_threshold_rad."""
    pos = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    if pos.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if pos.shape[0] == 1:
        return np.zeros(1, dtype=np.int64)
    diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    is_jump = (diffs > jump_threshold_rad).astype(np.int64)
    return np.concatenate([[0], np.cumsum(is_jump)])


def zero_phase_butterworth_filter(
    signal: np.ndarray,
    fs_hz: float,
    cutoff_hz: float = 6.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase forward-backward Butterworth low-pass filter."""
    arr = np.atleast_2d(np.asarray(signal, dtype=np.float64))
    nyq = 0.5 * float(fs_hz)
    if cutoff_hz >= nyq:
        cutoff_hz = 0.85 * nyq
    wn = float(cutoff_hz) / nyq
    b, a = butter(int(order), wn, btype="low", analog=False)
    padlen = min(3 * max(len(a), len(b)), max(1, arr.shape[0] - 2))
    return filtfilt(b, a, arr, axis=0, padtype="odd", padlen=padlen)


def central_difference_derivatives(
    q_filt: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order central difference joint velocities and accelerations."""
    q_arr = np.atleast_2d(np.asarray(q_filt, dtype=np.float64))
    n_pts = q_arr.shape[0]
    if n_pts < 4:
        dq = np.gradient(q_arr, dt, axis=0)
        ddq = np.gradient(dq, dt, axis=0)
        return dq, ddq

    dq = np.gradient(q_arr, dt, edge_order=2, axis=0)
    ddq = np.zeros_like(q_arr)
    ddq[1:-1] = (q_arr[2:] - 2.0 * q_arr[1:-1] + q_arr[:-2]) / (dt * dt)
    ddq[0] = (2.0 * q_arr[0] - 5.0 * q_arr[1] + 4.0 * q_arr[2] - q_arr[3]) / (dt * dt)
    ddq[-1] = (2.0 * q_arr[-1] - 5.0 * q_arr[-2] + 4.0 * q_arr[-3] - q_arr[-4]) / (dt * dt)
    return dq, ddq


def apply_dynamic_filter_and_derivatives(
    time_raw: np.ndarray,
    q_raw: np.ndarray,
    tau_raw: np.ndarray,
    current_raw: np.ndarray,
    fs_hz: float,
    cutoff_hz: float = 6.0,
    butter_order: int = 4,
    downsample_factor: int = 1,
    filter_effort: bool = False,
) -> dict[str, np.ndarray | float]:
    """Filter raw positions, differentiate to dq & ddq, and optionally downsample."""
    dt = 1.0 / float(fs_hz)
    q_filt = zero_phase_butterworth_filter(q_raw, fs_hz=fs_hz, cutoff_hz=cutoff_hz, order=butter_order)
    dq_filt, ddq_filt = central_difference_derivatives(q_filt, dt=dt)

    tau_arr = np.asarray(tau_raw, dtype=np.float64)
    curr_arr = np.asarray(current_raw, dtype=np.float64)
    if filter_effort:
        tau_arr = zero_phase_butterworth_filter(tau_arr, fs_hz=fs_hz, cutoff_hz=cutoff_hz, order=butter_order)
        curr_arr = zero_phase_butterworth_filter(curr_arr, fs_hz=fs_hz, cutoff_hz=cutoff_hz, order=butter_order)

    ds = max(1, int(downsample_factor))
    t_out = np.asarray(time_raw, dtype=np.float64)[::ds].copy()
    q_out = q_filt[::ds].copy()
    dq_out = dq_filt[::ds].copy()
    ddq_out = ddq_filt[::ds].copy()
    tau_out = tau_arr[::ds].copy()
    curr_out = curr_arr[::ds].copy()
    pose_out = np.full(len(q_out), -1, dtype=np.int64)

    return {
        "time": t_out,
        "q": q_out,
        "dq": dq_out,
        "ddq": ddq_out,
        "tau": tau_out,
        "current": curr_out,
        "pose_id": pose_out,
        "fs_hz": float(fs_hz) / float(ds),
    }


def extract_static_steady_state_segments(
    time_raw: np.ndarray,
    q_raw: np.ndarray,
    dq_raw: np.ndarray | None,
    tau_raw: np.ndarray,
    current_raw: np.ndarray,
    fs_hz: float = 125.0,
    vel_tol_rad_s: float = 1e-3,
    acc_tol_rad_s2: float = 1e-2,
    samples_per_pose: int = 10,
) -> dict[str, np.ndarray]:
    """Extract settled steady-state windows (dq ~ 0, ddq ~ 0) from continuous motion-dwell logs."""
    pos = np.atleast_2d(np.asarray(q_raw, dtype=np.float64))
    dt = 1.0 / float(fs_hz)
    if dq_raw is not None:
        vel = np.atleast_2d(np.asarray(dq_raw, dtype=np.float64))
    else:
        vel = np.gradient(pos, dt, axis=0)

    acc = np.zeros_like(vel)
    if len(vel) > 1:
        acc[1:] = np.diff(vel, axis=0) / dt
        acc[0] = acc[1]

    is_static = (np.max(np.abs(vel), axis=1) <= vel_tol_rad_s) & (
        np.max(np.abs(acc), axis=1) <= acc_tol_rad_s2
    )
    padded = np.concatenate([[False], is_static, [False]])
    starts = np.where(padded[1:] & (~padded[:-1]))[0]
    ends = np.where((~padded[1:]) & padded[:-1])[0]

    sel_t, sel_q, sel_dq, sel_ddq, sel_tau, sel_curr, sel_pose = [], [], [], [], [], [], []
    pose_counter = 0
    k_win = max(1, int(samples_per_pose))

    for s, e in zip(starts, ends):
        seg_len = e - s
        if seg_len >= k_win:
            offset = (seg_len - k_win) // 2
            sl = slice(s + offset, s + offset + k_win)
            sel_t.append(time_raw[sl])
            sel_q.append(pos[sl])
            sel_dq.append(vel[sl])
            sel_ddq.append(np.zeros((k_win, pos.shape[1]), dtype=np.float64))
            sel_tau.append(tau_raw[sl])
            sel_curr.append(current_raw[sl])
            sel_pose.append(np.full(k_win, pose_counter, dtype=np.int64))
            pose_counter += 1

    if not sel_q:
        raise ValueError(
            f"未检测到长度 >= {k_win} 的静态稳态驻留窗口（当前阈值 |dq| <= {vel_tol_rad_s} rad/s, "
            f"|ddq| <= {acc_tol_rad_s2} rad/s²）。请适当放宽速度/加速度阈值或减小每路点采样数。"
        )

    return {
        "time": np.concatenate(sel_t, axis=0),
        "q": np.vstack(sel_q),
        "dq": np.vstack(sel_dq),
        "ddq": np.vstack(sel_ddq),
        "tau": np.vstack(sel_tau),
        "current": np.vstack(sel_curr),
        "pose_id": np.concatenate(sel_pose, axis=0),
    }
