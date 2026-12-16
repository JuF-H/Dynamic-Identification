"""Vectorized Recursive Newton-Euler (RNE) solver and 84-parameter linear regressor for KUKA iiwa 14."""

import numpy as np
from .kinematics_iiwa14 import GRAVITY_VEC, mdh_transforms_batch


def skew_batch(v: np.ndarray) -> np.ndarray:
    """Construct skew-symmetric cross-product matrices [v x] of shape (N, 3, 3) from v of shape (N, 3)."""
    n = v.shape[0]
    S = np.zeros((n, 3, 3), dtype=np.float64)
    S[:, 0, 1] = -v[:, 2]
    S[:, 0, 2] = v[:, 1]
    S[:, 1, 0] = v[:, 2]
    S[:, 1, 2] = -v[:, 0]
    S[:, 2, 0] = -v[:, 1]
    S[:, 2, 1] = v[:, 0]
    return S


def bullet_batch(w: np.ndarray) -> np.ndarray:
    """Construct 3x6 Bullet matrices [.w] of shape (N, 3, 6) such that I*w = [.w]*[Ixx,Ixy,Ixz,Iyy,Iyz,Izz]^T."""
    n = w.shape[0]
    B = np.zeros((n, 3, 6), dtype=np.float64)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    B[:, 0, 0] = wx
    B[:, 0, 1] = wy
    B[:, 0, 2] = wz
    B[:, 1, 1] = wx
    B[:, 1, 3] = wy
    B[:, 1, 4] = wz
    B[:, 2, 2] = wx
    B[:, 2, 4] = wy
    B[:, 2, 5] = wz
    return B


def _forward_kinematic_velocities_accelerations(
    q_arr: np.ndarray,
    dq_arr: np.ndarray,
    ddq_arr: np.ndarray,
    gravity: np.ndarray,
):
    """Forward RNE pass computing link-frame omega, domega, ddp, R_parent_to_child, p_parent_to_child."""
    n = q_arr.shape[0]
    R_p2c, p_p2c = mdh_transforms_batch(q_arr)  # (N, 7, 3, 3), (7, 3)
    R_c2p = np.swapaxes(R_p2c, -1, -2)  # ^{i}R_{i-1} of shape (N, 7, 3, 3)

    omega = np.zeros((n, 7, 3), dtype=np.float64)
    domega = np.zeros((n, 7, 3), dtype=np.float64)
    ddp = np.zeros((n, 7, 3), dtype=np.float64)

    w_prev = np.zeros((n, 3), dtype=np.float64)
    dw_prev = np.zeros((n, 3), dtype=np.float64)
    # Base upward acceleration -g incorporates gravitational torques identically
    ddp_prev = np.broadcast_to(-np.asarray(gravity, dtype=np.float64)[None, :], (n, 3)).copy()

    for i in range(7):
        Rt = R_c2p[:, i]  # (N, 3, 3)
        p_vec = p_p2c[i][None, :]  # (1, 3)

        # Linear acceleration of O_i in parent frame, rotated into Frame i
        acc_parent = (
            ddp_prev
            + np.cross(dw_prev, p_vec)
            + np.cross(w_prev, np.cross(w_prev, p_vec))
        )
        ddp_i = np.einsum("nij,nj->ni", Rt, acc_parent)

        # Angular velocity and angular acceleration in Frame i (z_hat = [0, 0, 1]^T)
        Rt_w = np.einsum("nij,nj->ni", Rt, w_prev)
        Rt_dw = np.einsum("nij,nj->ni", Rt, dw_prev)

        w_i = Rt_w.copy()
        w_i[:, 2] += dq_arr[:, i]

        # (Rt_w) x (dq_i * z_hat) = [Rt_w_y * dq_i, -Rt_w_x * dq_i, 0]^T
        dw_i = Rt_dw.copy()
        dw_i[:, 0] += Rt_w[:, 1] * dq_arr[:, i]
        dw_i[:, 1] -= Rt_w[:, 0] * dq_arr[:, i]
        dw_i[:, 2] += ddq_arr[:, i]

        omega[:, i] = w_i
        domega[:, i] = dw_i
        ddp[:, i] = ddp_i

        w_prev = w_i
        dw_prev = dw_i
        ddp_prev = ddp_i

    return omega, domega, ddp, R_p2c, p_p2c


def rne_inverse_dynamics(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    phi_84: np.ndarray,
    gravity: np.ndarray = GRAVITY_VEC,
) -> np.ndarray:
    """Compute exact rigid-body + viscous/Coulomb friction joint torques via RNE.

    Args:
        q, dq, ddq: Arrays of shape (N, 7) or (7,).
        phi_84: Standard 84-parameter vector (12 parameters per link).
        gravity: 3D gravitational acceleration vector in base frame (default [0, 0, -9.81]).

    Returns:
        tau: Joint torques of shape (N, 7) or (7,).
    """
    single = q.ndim == 1
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=np.float64))
    phi = np.asarray(phi_84, dtype=np.float64).reshape(7, 12)

    n = q_arr.shape[0]
    omega, domega, ddp, R_p2c, p_p2c = _forward_kinematic_velocities_accelerations(
        q_arr, dq_arr, ddq_arr, gravity
    )

    f_next = np.zeros((n, 3), dtype=np.float64)
    n_next = np.zeros((n, 3), dtype=np.float64)
    tau = np.zeros((n, 7), dtype=np.float64)

    for i in range(6, -1, -1):
        m_i = phi[i, 0]
        mc_i = phi[i, 1:4]  # (3,)
        ixx, ixy, ixz, iyy, iyz, izz = phi[i, 4:10]
        I_i = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
        fv_i, fc_i = phi[i, 10], phi[i, 11]

        w_i = omega[:, i]
        dw_i = domega[:, i]
        ddp_i = ddp[:, i]

        F_i = (
            m_i * ddp_i
            + np.cross(dw_i, mc_i[None, :])
            + np.cross(w_i, np.cross(w_i, mc_i[None, :]))
        )
        Iw = w_i @ I_i.T
        Idw = dw_i @ I_i.T
        N_i = Idw + np.cross(w_i, Iw) + np.cross(mc_i[None, :], ddp_i)

        if i < 6:
            R_next = R_p2c[:, i + 1]  # ^{i}R_{i+1}
            p_next = p_p2c[i + 1][None, :]  # ^{i}p_{i+1}
            Rf = np.einsum("nij,nj->ni", R_next, f_next)
            Rn = np.einsum("nij,nj->ni", R_next, n_next)
            f_curr = F_i + Rf
            n_curr = N_i + Rn + np.cross(p_next, Rf)
        else:
            f_curr = F_i
            n_curr = N_i

        # Smooth Coulomb regularizer tanh(dq / v_eps) avoids infinite-frequency square-wave Gibbs jumps vs 15 Hz filtered torques
        tau[:, i] = n_curr[:, 2] + fv_i * dq_arr[:, i] + fc_i * np.tanh(dq_arr[:, i] / 0.04)
        f_next = f_curr
        n_next = n_curr

    if single:
        return tau[0]
    return tau


def _rne_regressor_chunk(
    q_arr: np.ndarray,
    dq_arr: np.ndarray,
    ddq_arr: np.ndarray,
    gravity: np.ndarray,
) -> np.ndarray:
    """Compute (N, 7, 84) linear observation regressor K for a chunk of samples."""
    n = q_arr.shape[0]
    omega, domega, ddp, R_p2c, p_p2c = _forward_kinematic_velocities_accelerations(
        q_arr, dq_arr, ddq_arr, gravity
    )

    # Local inertial force/moment regressors per link: shapes (7, N, 3, 10)
    F_local = []
    N_local = []
    for i in range(7):
        w_i = omega[:, i]
        dw_i = domega[:, i]
        ddp_i = ddp[:, i]

        Sw = skew_batch(w_i)
        Sdw = skew_batch(dw_i)
        Sddp = skew_batch(ddp_i)

        F_reg = np.zeros((n, 3, 10), dtype=np.float64)
        F_reg[:, :, 0] = ddp_i
        F_reg[:, :, 1:4] = Sdw + np.einsum("nij,njk->nik", Sw, Sw)

        N_reg = np.zeros((n, 3, 10), dtype=np.float64)
        N_reg[:, :, 1:4] = -Sddp
        N_reg[:, :, 4:10] = bullet_batch(dw_i) + np.einsum("nij,njk->nik", Sw, bullet_batch(w_i))

        F_local.append(F_reg)
        N_local.append(N_reg)

    K = np.zeros((n, 7, 84), dtype=np.float64)
    # Propagated force/moment blocks for active descendant links k >= i
    f_blocks = {}
    n_blocks = {}

    for i in range(6, -1, -1):
        new_f_blocks = {i: F_local[i]}
        new_n_blocks = {i: N_local[i]}

        if i < 6:
            R_next = R_p2c[:, i + 1]  # (N, 3, 3)
            p_skew = skew_batch(np.broadcast_to(p_p2c[i + 1][None, :], (n, 3)))  # (N, 3, 3)
            for k in range(i + 1, 7):
                Rf = np.einsum("nij,njm->nim", R_next, f_blocks[k])
                Rn = np.einsum("nij,njm->nim", R_next, n_blocks[k])
                new_f_blocks[k] = Rf
                new_n_blocks[k] = Rn + np.einsum("nij,njm->nim", p_skew, Rf)

        for k in range(i, 7):
            K[:, i, 12 * k : 12 * k + 10] = new_n_blocks[k][:, 2, :]

        # Joint viscous and smoothed Coulomb friction columns for joint i
        K[:, i, 12 * i + 10] = dq_arr[:, i]
        K[:, i, 12 * i + 11] = np.tanh(dq_arr[:, i] / 0.04)

        f_blocks = new_f_blocks
        n_blocks = new_n_blocks

    return K


def rne_regressor(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    gravity: np.ndarray = GRAVITY_VEC,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Compute linear RNE regressor matrix K(q, dq, ddq, k) of shape (N, 7, 84) or (7, 84).

    Satisfies tau_RBD = K @ Phi for any 84-dimensional standard parameter vector Phi.
    """
    single = q.ndim == 1
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=np.float64))

    n = q_arr.shape[0]
    if n <= chunk_size:
        K = _rne_regressor_chunk(q_arr, dq_arr, ddq_arr, gravity)
    else:
        chunks = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunks.append(_rne_regressor_chunk(q_arr[start:end], dq_arr[start:end], ddq_arr[start:end], gravity))
        K = np.concatenate(chunks, axis=0)

    if single:
        return K[0]
    return K
