"""Generic Kinematics (MDH & SDH), Newton-Euler Standard Regressor, Numerical QR Base Reduction,
and Generic Potential-Energy Gravity Regressors for Arbitrary n-DoF Serial Robots.
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import scipy.linalg as sla

from .robot_config import RobotConfig

N_STD_PER_LINK = 11  # [XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M, Ia]


def _mdh_transform_batch(
    alpha: float, a: float, d: float, theta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Craig Modified DH: T_{j-1, j} = Rot_x(alpha) * Trans_x(a) * Rot_z(theta) * Trans_z(d)."""
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = float(np.cos(alpha))
    sa = float(np.sin(alpha))
    m = theta.shape[0]
    R = np.zeros((m, 3, 3), dtype=np.float64)
    R[:, 0, 0] = ct
    R[:, 0, 1] = -st
    R[:, 1, 0] = st * ca
    R[:, 1, 1] = ct * ca
    R[:, 1, 2] = -sa
    R[:, 2, 0] = st * sa
    R[:, 2, 1] = ct * sa
    R[:, 2, 2] = ca
    p = np.broadcast_to(np.array([a, -d * sa, d * ca], dtype=np.float64), (m, 3)).copy()
    return R, p


def _sdh_transform_batch(
    alpha: float, a: float, d: float, theta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard Classic DH: T_{j-1, j} = Rot_z(theta) * Trans_z(d) * Trans_x(a) * Rot_x(alpha)."""
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = float(np.cos(alpha))
    sa = float(np.sin(alpha))
    m = theta.shape[0]
    R = np.zeros((m, 3, 3), dtype=np.float64)
    R[:, 0, 0] = ct
    R[:, 0, 1] = -st * ca
    R[:, 0, 2] = st * sa
    R[:, 1, 0] = st
    R[:, 1, 1] = ct * ca
    R[:, 1, 2] = -ct * sa
    R[:, 2, 1] = sa
    R[:, 2, 2] = ca
    p = np.column_stack([a * ct, a * st, np.full(m, d, dtype=np.float64)])
    return R, p


def _dot_L_operator(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    m = v.shape[0]
    B = np.zeros((m, 3, 6), dtype=np.float64)
    B[:, 0, 0], B[:, 0, 1], B[:, 0, 2] = vx, vy, vz
    B[:, 1, 1], B[:, 1, 3], B[:, 1, 4] = vx, vy, vz
    B[:, 2, 2], B[:, 2, 4], B[:, 2, 5] = vx, vy, vz
    return B


def _skew_batch(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    m = v.shape[0]
    S = np.zeros((m, 3, 3), dtype=np.float64)
    S[:, 0, 1], S[:, 0, 2] = -vz, vy
    S[:, 1, 0], S[:, 1, 2] = vz, -vx
    S[:, 2, 0], S[:, 2, 1] = -vy, vx
    return S


def compute_generic_standard_inertial_regressor(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    robot_config: RobotConfig,
) -> np.ndarray:
    """Compute Newton-Euler standard inertial regressor W_s(q, dq, ddq) of shape (M, n, 11*n)
    supporting both Modified DH (joint j axis is Z_j) and Standard DH (joint j axis is Z_{j-1}).
    """
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=np.float64))
    m, n = q_arr.shape
    if n != robot_config.dof:
        raise ValueError(f"q columns ({n}) != robot_config.dof ({robot_config.dof})")

    is_mdh = robot_config.dh_convention == "modified"
    alphas = robot_config.alpha_rad
    a_arr = robot_config.a_m
    d_arr = robot_config.d_m
    offsets = robot_config.theta_offset_rad
    g_base = np.asarray(robot_config.gravity_vec_mps2, dtype=np.float64)

    R_list = np.zeros((n, m, 3, 3), dtype=np.float64)
    p_list = np.zeros((n, m, 3), dtype=np.float64)
    omega = np.zeros((n, m, 3), dtype=np.float64)
    domega = np.zeros((n, m, 3), dtype=np.float64)
    dv = np.zeros((n, m, 3), dtype=np.float64)
    z_joint_in_curr = np.zeros((n, m, 3), dtype=np.float64)

    w_prev = np.zeros((m, 3), dtype=np.float64)
    dw_prev = np.zeros((m, 3), dtype=np.float64)
    dv_prev = np.broadcast_to(-g_base, (m, 3)).copy()
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for j in range(n):
        th_j = q_arr[:, j] + offsets[j]
        if is_mdh:
            R_pj, p_pj = _mdh_transform_batch(alphas[j], a_arr[j], d_arr[j], th_j)
            # In MDH, joint j rotates around Z_j (in frame {j})
            z_j_curr = np.broadcast_to(z_axis, (m, 3)).copy()
            dw_cross_p = np.cross(dw_prev, p_pj)
            w_cross_w_cross_p = np.cross(w_prev, np.cross(w_prev, p_pj))
            dv_curr = np.einsum("mji,mj->mi", R_pj, dv_prev + dw_cross_p + w_cross_w_cross_p)

            w_rot = np.einsum("mji,mj->mi", R_pj, w_prev)
            dw_rot = np.einsum("mji,mj->mi", R_pj, dw_prev)
            dq_z = dq_arr[:, j : j + 1] * z_axis
            ddq_z = ddq_arr[:, j : j + 1] * z_axis
            w_curr = w_rot + dq_z
            dw_curr = dw_rot + np.cross(w_rot, dq_z) + ddq_z
        else:
            R_pj, p_pj = _sdh_transform_batch(alphas[j], a_arr[j], d_arr[j], th_j)
            # In SDH, joint j rotates around Z_{j-1} (in frame {j-1})
            z_j_curr = np.einsum("mji,i->mj", R_pj, z_axis)
            dq_z_prev = dq_arr[:, j : j + 1] * z_axis
            ddq_z_prev = ddq_arr[:, j : j + 1] * z_axis
            w_joint_prev = w_prev + dq_z_prev
            dw_joint_prev = dw_prev + np.cross(w_prev, dq_z_prev) + ddq_z_prev

            w_curr = np.einsum("mji,mj->mi", R_pj, w_joint_prev)
            dw_curr = np.einsum("mji,mj->mi", R_pj, dw_joint_prev)
            dv_O_prev = (
                dv_prev
                + np.cross(dw_joint_prev, p_pj)
                + np.cross(w_joint_prev, np.cross(w_joint_prev, p_pj))
            )
            dv_curr = np.einsum("mji,mj->mi", R_pj, dv_O_prev)

        R_list[j] = R_pj
        p_list[j] = p_pj
        omega[j] = w_curr
        domega[j] = dw_curr
        dv[j] = dv_curr
        z_joint_in_curr[j] = z_j_curr

        w_prev, dw_prev, dv_prev = w_curr, dw_curr, dv_curr

    W_s = np.zeros((m, n, n * N_STD_PER_LINK), dtype=np.float64)

    for k in range(n):
        col_start = k * N_STD_PER_LINK
        wk, dwk, dvk = omega[k], domega[k], dv[k]
        Sw = _skew_batch(wk)
        Sdw = _skew_batch(dwk)
        Sdv = _skew_batch(dvk)

        F_op = np.zeros((m, 3, 10), dtype=np.float64)
        N_op = np.zeros((m, 3, 10), dtype=np.float64)

        N_op[:, :, 0:6] = _dot_L_operator(dwk) + np.einsum("mij,mjk->mik", Sw, _dot_L_operator(wk))
        F_op[:, :, 6:9] = Sdw + np.einsum("mij,mjk->mik", Sw, Sw)
        N_op[:, :, 6:9] = -Sdv
        F_op[:, :, 9] = dvk

        # Project onto joint k axis expressed in frame {k}
        W_s[:, k, col_start : col_start + 10] += np.einsum(
            "ma,map->mp", z_joint_in_curr[k], N_op
        )
        W_s[:, k, col_start + 10] += ddq_arr[:, k]  # Rotor inertia Ia_k

        f_curr = F_op
        n_curr = N_op
        for i in range(k - 1, -1, -1):
            R_next = R_list[i + 1]
            p_next = p_list[i + 1]
            f_prev = np.einsum("mab,mbp->map", R_next, f_curr)
            n_rot = np.einsum("mab,mbp->map", R_next, n_curr)
            p_skew = _skew_batch(p_next)
            n_prev = n_rot + np.einsum("mab,mbp->map", p_skew, f_prev)
            W_s[:, i, col_start : col_start + 10] += np.einsum(
                "ma,map->mp", z_joint_in_curr[i], n_prev
            )
            f_curr, n_curr = f_prev, n_prev

    return W_s


def numerical_qr_base_reduction(
    robot_config: RobotConfig,
    n_probe: int = 250,
    tol: float = 1e-9,
    seed: int = 12345,
) -> Tuple[np.ndarray, list[int]]:
    """Identify minimal linearly independent base inertial columns via rank-revealing QR
    over persistently excited random probe states (Gautier 1991 numerical base parameter method).
    """
    rng = np.random.default_rng(seed)
    n = robot_config.dof
    q_rand = rng.uniform(-np.pi, np.pi, size=(n_probe, n))
    dq_rand = rng.uniform(-2.5, 2.5, size=(n_probe, n))
    ddq_rand = rng.uniform(-5.0, 5.0, size=(n_probe, n))

    W_probe = compute_generic_standard_inertial_regressor(q_rand, dq_rand, ddq_rand, robot_config)
    W_mat = W_probe.reshape(n_probe * n, n * N_STD_PER_LINK)

    _, R, piv = sla.qr(W_mat, mode="economic", pivoting=True)
    diag_abs = np.abs(np.diag(R))
    max_diag = float(np.max(diag_abs)) if len(diag_abs) > 0 else 1.0
    rank = int(np.sum(diag_abs > tol * max_diag * max(W_mat.shape)))
    base_cols = sorted([int(c) for c in piv[:rank]])
    return np.asarray(base_cols, dtype=np.int64), base_cols


def compute_generic_gravity_regressors_per_joint(
    q: np.ndarray,
    robot_config: RobotConfig,
    rank_tol: float = 1e-8,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Build per-joint gravity regressor basis phi_j(q) for arbitrary RobotConfig using exact
    zero-velocity/zero-acceleration Newton-Euler first-moment & mass columns [MX, MY, MZ, M].

    Returns:
        phis: {joint_idx: (M, d_j)} independent gravity regressor columns on dataset q
        col_indices_map: {joint_idx: selected column indices into the 4*n static parameter columns}
    """
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    m, n = q_arr.shape
    zeros = np.zeros_like(q_arr)
    W_static = compute_generic_standard_inertial_regressor(q_arr, zeros, zeros, robot_config)

    # Extract only static gravity-active columns per link: [MX, MY, MZ, M] -> indices 6, 7, 8, 9 in each 11-block
    grav_std_cols = []
    for k in range(n):
        base = k * N_STD_PER_LINK
        grav_std_cols.extend([base + 6, base + 7, base + 8, base + 9])
    grav_std_cols_arr = np.asarray(grav_std_cols, dtype=np.int64)

    # Probe full workspace once so basis selection is configuration-invariant (consistent between fit and predict!)
    rng = np.random.default_rng(2023)
    q_probe = rng.uniform(-np.pi, np.pi, size=(160, n))
    z_probe = np.zeros_like(q_probe)
    W_probe = compute_generic_standard_inertial_regressor(q_probe, z_probe, z_probe, robot_config)

    phis: Dict[int, np.ndarray] = {}
    selected_map: Dict[int, np.ndarray] = {}

    for j in range(n):
        G_probe_j = W_probe[:, j, :][:, grav_std_cols_arr]  # (160, 4n)
        col_norms = np.linalg.norm(G_probe_j, axis=0)
        non_zero = np.where(col_norms > 1e-9)[0]
        if len(non_zero) == 0:
            phis[j] = np.empty((m, 0), dtype=np.float64)
            selected_map[j] = np.empty(0, dtype=np.int64)
            continue

        G_sub = G_probe_j[:, non_zero]
        _, R_j, piv_j = sla.qr(G_sub, mode="economic", pivoting=True)
        d_abs = np.abs(np.diag(R_j))
        rk = int(np.sum(d_abs > rank_tol * float(np.max(d_abs))))
        chosen_local = np.sort(piv_j[:rk])
        chosen_std = grav_std_cols_arr[non_zero[chosen_local]]

        selected_map[j] = chosen_std
        phis[j] = W_static[:, j, :][:, chosen_std]

    return phis, selected_map
