"""Signal Preprocessing Pipeline (Section IV-B & Table III).

Implements:
    - 4th-order zero-phase Butterworth low-pass filter (6 Hz cutoff, 15x max exciting frequency 0.4 Hz)
    - 2nd-order central difference differentiation for joint velocities and accelerations
    - Periodic/padded boundary handling and 10x downsampling (1 kHz -> 100 Hz)
    - Motor commanded current/torque to joint-side torque conversion (Table III)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification


def motor_to_joint_torque(
    motor_signal: np.ndarray,
    is_current_amp: bool = True,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> np.ndarray:
    """Convert motor-side commanded currents or motor torques to joint-side torques (Table III).

    Args:
        motor_signal: Array of shape (M, 6). Either motor currents (A) or motor torques (N.m).
        is_current_amp: If True, multiplies by both motor_gains and gear_ratios;
                        if False (already motor-side torque), multiplies only by gear_ratios.
        spec: Foxbot specification containing motor_gains and gear_ratios.

    Returns:
        joint_torque: Array of shape (M, 6) in N.m.
    """
    sig = np.asarray(motor_signal, dtype=np.float64)
    ratios = np.asarray(spec.gear_ratios, dtype=np.float64)
    if is_current_amp:
        gains = np.asarray(spec.motor_gains, dtype=np.float64)
        return sig * (gains * ratios)
    return sig * ratios


def zero_phase_butterworth_filter(
    q_raw: np.ndarray,
    fs_hz: float = 1000.0,
    cutoff_hz: float = 6.0,
    order: int = 4,
) -> np.ndarray:
    """Filter joint position trajectories back-and-forth (zero-lag) with a 4th-order Butterworth filter.

    Args:
        q_raw: Raw position array of shape (N_samples, 6).
        fs_hz: Sampling frequency in Hz (default 1000 Hz, i.e., 1 ms sample time).
        cutoff_hz: Cutoff frequency in Hz (default 6.0 Hz = 15 * 0.4 Hz).
        order: Butterworth filter order (default 4).

    Returns:
        q_filt: Zero-phase filtered position array of shape (N_samples, 6).
    """
    nyquist = 0.5 * fs_hz
    wn = cutoff_hz / nyquist
    b, a = butter(order, wn, btype="low", analog=False)
    q_arr = np.asarray(q_raw, dtype=np.float64)
    return filtfilt(b, a, q_arr, axis=0, padtype="odd")


def central_difference_derivatives(
    q_filt: np.ndarray,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute joint velocities and accelerations using central difference filtering.

    Interior points use exact central differences:
        dq[k]  = (q[k+1] - q[k-1]) / (2 * dt)
        ddq[k] = (q[k+1] - 2*q[k] + q[k-1]) / (dt^2)
    Boundaries use 2nd-order one-sided differences (in periodic steady-state acquisition,
    padding before filtering and slicing the middle period eliminates boundary effects entirely).

    Args:
        q_filt: Filtered position array of shape (N_samples, 6).
        dt: Sample interval in seconds (default 0.001 s).

    Returns:
        dq: Joint velocity array of shape (N_samples, 6).
        ddq: Joint acceleration array of shape (N_samples, 6).
    """
    q_arr = np.asarray(q_filt, dtype=np.float64)
    dq = np.gradient(q_arr, dt, edge_order=2, axis=0)

    ddq = np.zeros_like(q_arr)
    ddq[1:-1] = (q_arr[2:] - 2.0 * q_arr[1:-1] + q_arr[:-2]) / (dt * dt)
    # 2nd-order boundary fallback if non-padded signal is passed
    ddq[0] = (2.0 * q_arr[0] - 5.0 * q_arr[1] + 4.0 * q_arr[2] - q_arr[3]) / (dt * dt)
    ddq[-1] = (
        2.0 * q_arr[-1] - 5.0 * q_arr[-2] + 4.0 * q_arr[-3] - q_arr[-4]
    ) / (dt * dt)
    return dq, ddq


def preprocess_periodic_motion_segment(
    q_raw_1khz: np.ndarray,
    tau_raw_1khz: np.ndarray,
    fs_hz: float = 1000.0,
    cutoff_hz: float = 6.0,
    butter_order: int = 4,
    downsample_factor: int = 10,
    pad_samples: int = 0,
) -> dict[str, np.ndarray]:
    """Full preprocessing pipeline for one motion period per Section IV-B.

    Steps:
        1. Zero-phase 4th-order Butterworth filtering of position at 6 Hz.
        2. Central difference calculation of velocities and accelerations.
        3. Optional removal of periodic warm-up/cool-down padding (if pad_samples > 0).
        4. Downsampling by a scale of 10 (1000 Hz -> 100 Hz, yielding 1000 points per 10 s period)
           for both motion data (q, dq, ddq) and joint-side torque data (tau).
    """
    dt = 1.0 / fs_hz
    q_filt = zero_phase_butterworth_filter(
        q_raw_1khz, fs_hz=fs_hz, cutoff_hz=cutoff_hz, order=butter_order
    )
    dq_filt, ddq_filt = central_difference_derivatives(q_filt, dt=dt)
    tau_arr = np.asarray(tau_raw_1khz, dtype=np.float64)

    if pad_samples > 0:
        sl = slice(pad_samples, len(q_filt) - pad_samples)
        q_filt = q_filt[sl]
        dq_filt = dq_filt[sl]
        ddq_filt = ddq_filt[sl]
        tau_arr = tau_arr[sl]

    q_ds = q_filt[::downsample_factor].copy()
    dq_ds = dq_filt[::downsample_factor].copy()
    ddq_ds = ddq_filt[::downsample_factor].copy()
    tau_ds = tau_arr[::downsample_factor].copy()
    t_ds = np.arange(len(q_ds), dtype=np.float64) * (dt * downsample_factor)

    return {
        "t": t_ds,
        "q": q_ds,
        "dq": dq_ds,
        "ddq": ddq_ds,
        "tau": tau_ds,
    }
