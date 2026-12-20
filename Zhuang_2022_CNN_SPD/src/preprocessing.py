"""Signal preprocessing (5 Hz Butterworth filter, numerical diff) and sliding-window builder (Fig. 2, Fig. 4, Fig. 7)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, filtfilt


@dataclass
class FilteredTrajectoryData:
    """Preprocessed 6-DoF robot trajectory signals at 1 kHz."""

    t: np.ndarray  # (N,)
    q: np.ndarray  # (N, 6) filtered joint angle (rad)
    dq: np.ndarray  # (N, 6) filtered joint velocity (rad/s)
    ddq: np.ndarray  # (N, 6) numerical derivative of filtered velocity (rad/s^2)
    tau_act: np.ndarray  # (N, 6) filtered actual joint torque (Nm)


def butterworth_lowpass_filter(
    signal: np.ndarray,
    cutoff_hz: float = 5.0,
    fs_hz: float = 1000.0,
    order: int = 3,
) -> np.ndarray:
    """Apply zero-phase 3rd-order Butterworth low-pass filter with 5 Hz cutoff (p. 3690)."""
    sig = np.asarray(signal, dtype=np.float64)
    b, a = butter(N=order, Wn=cutoff_hz, btype="low", fs=fs_hz)
    return filtfilt(b, a, sig, axis=0)


def compute_first_order_numerical_acceleration(
    dq: np.ndarray,
    dt: float = 0.001,
) -> np.ndarray:
    """Compute angular acceleration by first-order numerical differentiation of angular velocity (p. 3690).

    ddq[k] = (dq[k] - dq[k-1]) / dt for k >= 1, and ddq[0] = (dq[1] - dq[0]) / dt.
    """
    dq_arr = np.asarray(dq, dtype=np.float64)
    ddq = np.empty_like(dq_arr)
    ddq[1:] = (dq_arr[1:] - dq_arr[:-1]) / dt
    ddq[0] = ddq[1] if dq_arr.shape[0] > 1 else 0.0
    return ddq


def preprocess_raw_signals(
    t: np.ndarray,
    q_raw: np.ndarray,
    dq_raw: np.ndarray,
    tau_raw: np.ndarray,
    cutoff_hz: float = 5.0,
    dt: float = 0.001,
    order: int = 3,
) -> FilteredTrajectoryData:
    """Filter raw encoder and current-derived torque signals at 1 ms sampling and compute ddq."""
    fs_hz = 1.0 / dt
    q_f = butterworth_lowpass_filter(q_raw, cutoff_hz=cutoff_hz, fs_hz=fs_hz, order=order)
    dq_f = butterworth_lowpass_filter(dq_raw, cutoff_hz=cutoff_hz, fs_hz=fs_hz, order=order)
    tau_f = butterworth_lowpass_filter(tau_raw, cutoff_hz=cutoff_hz, fs_hz=fs_hz, order=order)
    ddq_f = compute_first_order_numerical_acceleration(dq_f, dt=dt)
    return FilteredTrajectoryData(
        t=np.asarray(t, dtype=np.float64),
        q=q_f,
        dq=dq_f,
        ddq=ddq_f,
        tau_act=tau_f,
    )


def build_sliding_windows_single_joint(
    q_j: np.ndarray,
    dq_j: np.ndarray,
    ddq_j: np.ndarray | None = None,
    residual_j: np.ndarray | None = None,
    window_size: int = 10,
    include_acc: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Construct stride-1 front-zero-padded 10x3x1 (or 10x2x1) sliding windows for a single joint.

    Follows Figure 2 & Figure 7 strictly:
      - Prepends (window_size - 1) = 9 rows of zeros before t = 1:
          Window 0 (t=1): 9 zero rows + [q_1, dq_1, ddq_1]
          Window 1 (t=2): 8 zero rows + [q_1..q_2]
          ...
          Window t (t>=10): [q_{t-9}..q_t]
      - Output tensor shape: (N, 1, window_size, n_features) in PyTorch NCHW layout,
        where (H, W, C) = (10, 3, 1) for CNNSPD and (10, 2, 1) for CNNSPDa.
      - Target y_win (when residual_j is provided): mean torque error over the corresponding
        10-point front-zero-padded window (shape (N, 1)).

    Returns:
        X_win: (N, 1, 10, 3) or (N, 1, 10, 2) float32 array.
        y_win: (N, 1) float32 array if residual_j is not None, else None.
    """
    q_col = np.asarray(q_j, dtype=np.float64).reshape(-1, 1)
    dq_col = np.asarray(dq_j, dtype=np.float64).reshape(-1, 1)

    if include_acc:
        if ddq_j is None:
            raise ValueError("ddq_j is required when include_acc=True.")
        ddq_col = np.asarray(ddq_j, dtype=np.float64).reshape(-1, 1)
        d_in = np.hstack([q_col, dq_col, ddq_col])  # (N, 3)
    else:
        d_in = np.hstack([q_col, dq_col])  # (N, 2)

    n_samples, n_feat = d_in.shape
    pad_len = window_size - 1

    padded_in = np.zeros((n_samples + pad_len, n_feat), dtype=np.float32)
    padded_in[pad_len:, :] = d_in.astype(np.float32)

    # sliding_window_view along axis 0 yields (N, n_feat, window_size); transpose to (N, 1, window_size, n_feat)
    win_view = sliding_window_view(padded_in, window_shape=window_size, axis=0)  # (N, n_feat, 10)
    X_win = np.transpose(win_view, (0, 2, 1))[:, None, :, :]  # (N, 1, 10, n_feat)
    X_win = np.ascontiguousarray(X_win, dtype=np.float32)

    if residual_j is None:
        return X_win, None

    e_arr = np.asarray(residual_j, dtype=np.float64).reshape(-1)
    if e_arr.shape[0] != n_samples:
        raise ValueError(f"residual_j length {e_arr.shape[0]} != q_j length {n_samples}")

    padded_e = np.zeros(n_samples + pad_len, dtype=np.float64)
    padded_e[pad_len:] = e_arr
    e_windows = sliding_window_view(padded_e, window_shape=window_size, axis=0)  # (N, 10)
    y_win = np.mean(e_windows, axis=1, keepdims=True).astype(np.float32)

    return X_win, y_win
