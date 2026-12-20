"""Payload mass identification via virtual force sensor (Eqs. 25-27, Table 5, Fig. 10)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kinematics import RobotDHConfig, geometric_jacobian, tcp_kinematics_state
from .rbd_regressor import GRAVITY_MPS2


@dataclass
class PayloadEstimationResult:
    """Pointwise and averaged payload estimation results (Eqs. 25-27)."""

    wrench_tcp: np.ndarray  # (N, 6) [Fx, Fy, Fz, tau_x, tau_y, tau_z] in base orientation
    mass_pointwise: np.ndarray  # (N,) m_i at each sampling point (kg)
    mass_mean: float  # scalar mean estimated mass (kg), Eq. (27)
    az_gravity_dir: np.ndarray  # (N,) TCP acceleration component along gravity direction (m/s^2)


def estimate_payload_mass(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    tau_actual_loaded: np.ndarray,
    tau_predicted_nominal: np.ndarray,
    dh: RobotDHConfig | None = None,
    gravity: float = GRAVITY_MPS2,
    pinv_rcond: float = 1e-3,
    trim_edge_samples: int = 50,
) -> PayloadEstimationResult:
    """Estimate end-effector payload mass using virtual force sensor Eqs. (25)-(27).

    Eq. (25): [Fx, Fy, Fz, tx, ty, tz]^T = (J(q)^T)^+ (tau_J - tau)
    Eq. (26): m_i = Fz_i / (g - a_z,i)
    Eq. (27): m = (1 / n) * sum_{i=1}^n m_i

    Frame consistency:
        In base frame O_0 (+Z_0 vertically upward, gravity vector g_0 = [0, 0, -g]^T),
        TCP acceleration upward is ddp_z, so acceleration along gravity direction is a_z = -ddp_z,
        yielding F_z = m * (g + ddp_z) = m * (g - a_z).
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()

    q_arr = np.asarray(q, dtype=np.float64)
    dq_arr = np.asarray(dq, dtype=np.float64)
    ddq_arr = np.asarray(ddq, dtype=np.float64)
    delta_tau = np.asarray(tau_actual_loaded, dtype=np.float64) - np.asarray(
        tau_predicted_nominal, dtype=np.float64
    )

    n = q_arr.shape[0]
    J_batch = geometric_jacobian(q_arr, dh=dh)  # (N, 6, 6)
    JT_batch = np.swapaxes(J_batch, 1, 2)  # (N, 6, 6)

    # Vectorized Moore-Penrose pseudo-inverse with singular-value cutoff rcond
    JT_pinv = np.linalg.pinv(JT_batch, rcond=pinv_rcond)  # (N, 6, 6)
    wrench = np.einsum("nij,nj->ni", JT_pinv, delta_tau)  # (N, 6)

    _, _, a_tcp_base = tcp_kinematics_state(q_arr, dq_arr, ddq_arr, dh=dh)
    az_grav = -a_tcp_base[:, 2]  # TCP acceleration component along downward gravity direction

    denom = gravity - az_grav
    # Guard against extreme vertical acceleration near free-fall (never reached in normal robot motion)
    denom_safe = np.where(np.abs(denom) < 0.5, np.sign(denom + 1e-12) * 0.5, denom)
    mass_pointwise = wrench[:, 2] / denom_safe

    if n > 2 * trim_edge_samples and trim_edge_samples > 0:
        valid_slice = mass_pointwise[trim_edge_samples : n - trim_edge_samples]
    else:
        valid_slice = mass_pointwise

    mass_mean = float(np.mean(valid_slice))

    return PayloadEstimationResult(
        wrench_tcp=wrench,
        mass_pointwise=mass_pointwise,
        mass_mean=mass_mean,
        az_gravity_dir=az_grav,
    )
