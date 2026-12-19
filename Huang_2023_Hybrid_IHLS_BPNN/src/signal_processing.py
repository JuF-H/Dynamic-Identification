"""Signal processing pipeline strictly aligned with Section V-B1 (UR5) and Section V-C1 (Panda):
- Zero-phase 3rd-order low-pass Butterworth filter (`scipy.signal.butter` + `filtfilt`)
  * UR5:   dt = 8 ms  (fs = 125 Hz), cutoff = 20 Hz, order = 3
  * Panda: dt = 10 ms (fs = 100 Hz), cutoff = 4 Hz,  order = 3
- Central difference numerical differentiation for velocity dq and acceleration ddq
- UR5 joint torque conversion from motor current: Gamma_i = R_i * K_i * i_i (Eq. 33, Table I)
"""

from typing import Tuple
import numpy as np
from scipy.signal import butter, filtfilt
from .robots import RobotConfig


def zero_phase_butterworth_lowpass(
    signal_2d: np.ndarray,
    dt: float,
    cutoff_hz: float,
    order: int = 3,
) -> np.ndarray:
    """Apply a zero-phase Nth-order low-pass Butterworth filter along time axis 0."""
    arr = np.atleast_2d(np.asarray(signal_2d, dtype=float))
    fs = 1.0 / float(dt)
    nyq = 0.5 * fs
    wn = float(cutoff_hz) / nyq
    if not (0.0 < wn < 1.0):
        raise ValueError(f"Invalid normalized cutoff frequency wn={wn} (cutoff={cutoff_hz} Hz, fs={fs} Hz)")
    b, a = butter(order, wn, btype="low", analog=False)
    padlen = min(arr.shape[0] - 1, 3 * max(len(a), len(b)))
    return filtfilt(b, a, arr, axis=0, padlen=padlen)


def central_difference(signal_2d: np.ndarray, dt: float) -> np.ndarray:
    """Compute time derivative via central difference (2nd-order interior, 2nd-order boundary via np.gradient)."""
    arr = np.atleast_2d(np.asarray(signal_2d, dtype=float))
    return np.gradient(arr, float(dt), axis=0, edge_order=2)


def ur5_current_to_torque(current_2d: np.ndarray, robot: RobotConfig) -> np.ndarray:
    """Compute UR5 joint-side torque from motor current: Gamma_i = R_i * K_i * i_i (Eq. 33, Table I)."""
    assert robot.gear_ratio is not None and robot.motor_constant is not None, "Robot lacks gear_ratio/motor_constant"
    gain = robot.gear_ratio * robot.motor_constant  # shape (6,)
    return np.atleast_2d(np.asarray(current_2d, dtype=float)) * gain[None, :]


def process_ur5_raw_signals(
    q_raw: np.ndarray,
    current_raw: np.ndarray,
    robot: RobotConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """UR5 signal processing pipeline (Section V-B1):
      1. Convert current to joint torque via Gamma_i = R_i * K_i * i_i (Eq. 33).
      2. Filter position q_raw and torque with zero-phase 3rd-order 20 Hz Butterworth filter.
      3. Apply central difference to obtain dq and ddq (with zero-phase smoothing against differentiation noise).
    """
    tau_raw = ur5_current_to_torque(current_raw, robot)
    q_filt = zero_phase_butterworth_lowpass(q_raw, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    dq_diff = central_difference(q_filt, robot.dt)
    dq_filt = zero_phase_butterworth_lowpass(dq_diff, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    ddq_diff = central_difference(dq_filt, robot.dt)
    ddq_filt = zero_phase_butterworth_lowpass(ddq_diff, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    tau_filt = zero_phase_butterworth_lowpass(tau_raw, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    return q_filt, dq_filt, ddq_filt, tau_filt


def process_panda_raw_signals(
    q_raw: np.ndarray,
    dq_raw: np.ndarray,
    tau_raw: np.ndarray,
    robot: RobotConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Franka Emika Panda signal processing pipeline (Section V-C1):
      1. Smooth measured q, dq, and link-side torque tau with zero-phase 3rd-order 4 Hz Butterworth filter.
      2. Compute angular acceleration ddq via central difference on filtered velocity dq, then smooth at 4 Hz.
    """
    q_filt = zero_phase_butterworth_lowpass(q_raw, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    dq_filt = zero_phase_butterworth_lowpass(dq_raw, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    ddq_diff = central_difference(dq_filt, robot.dt)
    ddq_filt = zero_phase_butterworth_lowpass(ddq_diff, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    tau_filt = zero_phase_butterworth_lowpass(tau_raw, robot.dt, robot.cutoff_hz, order=robot.filter_order)
    return q_filt, dq_filt, ddq_filt, tau_filt
