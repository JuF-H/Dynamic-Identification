"""6-DoF industrial robot Standard DH kinematics and geometric Jacobian (Table 1 & Fig. 5)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RobotDHConfig:
    """Standard Denavit-Hartenberg parameters from Table 1 of Zhuang et al. (2022).

    Units:
        alpha_rad: link twist angles in radians
        a_m: link lengths in meters
        d_m: link offsets in meters
        theta0_rad: joint home offsets in radians
    """

    alpha_rad: np.ndarray
    a_m: np.ndarray
    d_m: np.ndarray
    theta0_rad: np.ndarray
    joint_min_rad: np.ndarray
    joint_max_rad: np.ndarray

    @classmethod
    def zhuang2022_6dof(cls) -> "RobotDHConfig":
        alpha_deg = np.array([90.0, 0.0, 90.0, -90.0, 90.0, 0.0], dtype=np.float64)
        a_mm = np.array([29.90, 270.60, 69.27, 0.0, 0.0, 0.0], dtype=np.float64)
        d_mm = np.array([379.50, 0.0, 0.0, 323.30, 0.0, 130.64], dtype=np.float64)
        theta0_deg = np.array([0.0, 90.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Standard 6-DoF industrial robot workspace limits (rad)
        joint_min_deg = np.array([-165.0, -110.0, -110.0, -180.0, -115.0, -350.0], dtype=np.float64)
        joint_max_deg = np.array([165.0, 110.0, 70.0, 180.0, 115.0, 350.0], dtype=np.float64)

        return cls(
            alpha_rad=np.deg2rad(alpha_deg),
            a_m=a_mm * 1e-3,
            d_m=d_mm * 1e-3,
            theta0_rad=np.deg2rad(theta0_deg),
            joint_min_rad=np.deg2rad(joint_min_deg),
            joint_max_rad=np.deg2rad(joint_max_deg),
        )


def sdh_transform_batch(
    q_i: np.ndarray,
    alpha_i: float,
    a_i: float,
    d_i: float,
    theta0_i: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Standard DH rotation R_{i-1,i} and translation p_{i-1,i} for batch q_i of shape (N,).

    T_{i-1,i} = Rot_z(q_i + theta0_i) * Trans_z(d_i) * Trans_x(a_i) * Rot_x(alpha_i)
    Returns:
        R: (N, 3, 3)
        p: (N, 3)
    """
    th = np.asarray(q_i, dtype=np.float64) + theta0_i
    ct = np.cos(th)
    st = np.sin(th)
    ca = float(np.cos(alpha_i))
    sa = float(np.sin(alpha_i))

    n = th.shape[0]
    R = np.zeros((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = ct
    R[:, 0, 1] = -st * ca
    R[:, 0, 2] = st * sa
    R[:, 1, 0] = st
    R[:, 1, 1] = ct * ca
    R[:, 1, 2] = -ct * sa
    R[:, 2, 0] = 0.0
    R[:, 2, 1] = sa
    R[:, 2, 2] = ca

    p = np.zeros((n, 3), dtype=np.float64)
    p[:, 0] = a_i * ct
    p[:, 1] = a_i * st
    p[:, 2] = d_i
    return R, p


def forward_kinematics_all_frames(
    q: np.ndarray,
    dh: RobotDHConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world rotations R_{0,i} and origins p_{0,i} for frames i = 0..6.

    Args:
        q: (6,) or (N, 6) joint positions in radians.
        dh: RobotDHConfig (defaults to Table 1 parameters).

    Returns:
        R_world: (N, 7, 3, 3) or (7, 3, 3) if input was 1D.
        p_world: (N, 7, 3) or (7, 3) if input was 1D.
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()

    q_arr = np.asarray(q, dtype=np.float64)
    single = q_arr.ndim == 1
    if single:
        q_arr = q_arr[None, :]
    n = q_arr.shape[0]

    R_world = np.zeros((n, 7, 3, 3), dtype=np.float64)
    p_world = np.zeros((n, 7, 3), dtype=np.float64)
    R_world[:, 0] = np.eye(3, dtype=np.float64)

    for i in range(6):
        R_rel, p_rel = sdh_transform_batch(
            q_arr[:, i],
            dh.alpha_rad[i],
            dh.a_m[i],
            dh.d_m[i],
            dh.theta0_rad[i],
        )
        p_world[:, i + 1] = p_world[:, i] + np.einsum("nij,nj->ni", R_world[:, i], p_rel)
        R_world[:, i + 1] = np.einsum("nij,njk->nik", R_world[:, i], R_rel)

    if single:
        return R_world[0], p_world[0]
    return R_world, p_world


def forward_kinematics_tcp(
    q: np.ndarray,
    dh: RobotDHConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return TCP rotation R_{0,6} and position p_{0,6} in base frame O_0."""
    R_all, p_all = forward_kinematics_all_frames(q, dh)
    if np.asarray(q).ndim == 1:
        return R_all[6], p_all[6]
    return R_all[:, 6], p_all[:, 6]


def geometric_jacobian(
    q: np.ndarray,
    dh: RobotDHConfig | None = None,
) -> np.ndarray:
    """Compute 6x6 geometric Jacobian J(q) in base frame O_0 (linear velocity on top, angular on bottom).

    Args:
        q: (6,) or (N, 6) joint angles in radians.

    Returns:
        J: (6, 6) or (N, 6, 6) Jacobian mapping dq -> [v_x, v_y, v_z, w_x, w_y, w_z]^T.
    """
    R_all, p_all = forward_kinematics_all_frames(q, dh)
    single = np.asarray(q).ndim == 1
    if single:
        R_all = R_all[None, ...]
        p_all = p_all[None, ...]

    n = R_all.shape[0]
    J = np.zeros((n, 6, 6), dtype=np.float64)
    p_tcp = p_all[:, 6, :]  # (N, 3)

    for i in range(6):
        z_prev = R_all[:, i, :, 2]  # z_{i-1} in base frame (N, 3)
        dp = p_tcp - p_all[:, i, :]
        J[:, 0:3, i] = np.cross(z_prev, dp)
        J[:, 3:6, i] = z_prev

    if single:
        return J[0]
    return J


def tcp_kinematics_state(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    dh: RobotDHConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact TCP position p_0, velocity v_0, and linear acceleration a_0 in base frame O_0.

    Uses exact recursive rigid-body kinematics so there is zero finite-difference lag.

    Args:
        q, dq, ddq: (N, 6) or (6,) joint states.

    Returns:
        p_tcp, v_tcp, a_tcp: each (N, 3) or (3,) in base frame O_0 (m, m/s, m/s^2).
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()

    q_arr = np.asarray(q, dtype=np.float64)
    dq_arr = np.asarray(dq, dtype=np.float64)
    ddq_arr = np.asarray(ddq, dtype=np.float64)
    single = q_arr.ndim == 1
    if single:
        q_arr = q_arr[None, :]
        dq_arr = dq_arr[None, :]
        ddq_arr = ddq_arr[None, :]

    n = q_arr.shape[0]
    R_w = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    p_w = np.zeros((n, 3), dtype=np.float64)
    v_w = np.zeros((n, 3), dtype=np.float64)
    w_w = np.zeros((n, 3), dtype=np.float64)
    a_w = np.zeros((n, 3), dtype=np.float64)
    dw_w = np.zeros((n, 3), dtype=np.float64)

    for i in range(6):
        z_prev = R_w[:, :, 2]  # joint i axis in base frame
        dq_i = dq_arr[:, i : i + 1]
        ddq_i = ddq_arr[:, i : i + 1]

        # Link i angular velocity & angular acceleration in base frame
        dw_next = dw_w + ddq_i * z_prev + np.cross(w_w, dq_i * z_prev)
        w_next = w_w + dq_i * z_prev

        R_rel, p_rel = sdh_transform_batch(
            q_arr[:, i],
            dh.alpha_rad[i],
            dh.a_m[i],
            dh.d_m[i],
            dh.theta0_rad[i],
        )
        # Displacement vector from O_{i-1} to O_i expressed in base frame (rigidly fixed on link i)
        dp_base = np.einsum("nij,nj->ni", R_w, p_rel)

        p_w = p_w + dp_base
        v_w = v_w + np.cross(w_next, dp_base)
        a_w = a_w + np.cross(dw_next, dp_base) + np.cross(w_next, np.cross(w_next, dp_base))
        w_w = w_next
        dw_w = dw_next
        R_w = np.einsum("nij,njk->nik", R_w, R_rel)

    if single:
        return p_w[0], v_w[0], a_w[0]
    return p_w, v_w, a_w


def inverse_kinematics_dls(
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    q_init: np.ndarray,
    dh: RobotDHConfig | None = None,
    max_iter: int = 80,
    tol: float = 1e-9,
    damping: float = 1e-4,
) -> np.ndarray:
    """Solve 6-DoF inverse kinematics via damped least-squares Newton-Raphson."""
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()

    q = np.asarray(q_init, dtype=np.float64).copy()
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(max_iter):
        R_cur, p_cur = forward_kinematics_tcp(q, dh)
        err_p = target_pos - p_cur
        # Orientation error vector in base frame from skew-symmetric part of R_err
        R_err = target_rot @ R_cur.T
        err_o = 0.5 * np.array(
            [
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ],
            dtype=np.float64,
        )
        err = np.concatenate([err_p, err_o])
        if np.linalg.norm(err) < tol:
            break
        J = geometric_jacobian(q, dh)
        dq = J.T @ np.linalg.solve(J @ J.T + damping * eye6, err)
        q = q + dq

    return q
