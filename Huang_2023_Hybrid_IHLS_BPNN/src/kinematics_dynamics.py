"""Vectorized Modified-DH Newton-Euler standard dynamic regressor computation.

Computes phi_s(q, dq, ddq) in Eq. (3) such that:
    tau = phi_s(q, dq, ddq) @ beta_s
where each link i has 11 inertial standard parameters:
    beta_is_i = [M_i, MX_i, MY_i, MZ_i, XX_i, XY_i, XZ_i, YY_i, YZ_i, ZZ_i, Ia_i]^T
plus 3 friction basis columns per joint:
    - Linear friction mode (Eq. 2): [sign(dq_i), dq_i, 1] -> [Fc_i, Fv_i, B_i]^T
    - Stribeck friction mode (Eq. 19): [sign(dq_i), dq_i, exp(-gamma_si * |dq_i|) * sign(dq_i)] -> [Fc_i, Fv_i, Fd_i]^T

Vectorized across all M time samples simultaneously in NumPy for fast evaluation on 25,000-30,000 samples.
"""

from typing import Optional
import numpy as np
from .robots import RobotConfig


def _skew_batch(v: np.ndarray) -> np.ndarray:
    """Batch skew-symmetric matrix [v]_x for v of shape (M, 3) -> (M, 3, 3)."""
    m = v.shape[0]
    s = np.zeros((m, 3, 3), dtype=v.dtype)
    s[:, 0, 1] = -v[:, 2]
    s[:, 0, 2] = v[:, 1]
    s[:, 1, 0] = v[:, 2]
    s[:, 1, 2] = -v[:, 0]
    s[:, 2, 0] = -v[:, 1]
    s[:, 2, 1] = v[:, 0]
    return s


def _bullet_operator_batch(w: np.ndarray) -> np.ndarray:
    """Batch symmetric inertia linear operator L(w) of shape (M, 3, 6) such that:
        I @ w = L(w) @ [XX, XY, XZ, YY, YZ, ZZ]^T
    """
    m = w.shape[0]
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    l_mat = np.zeros((m, 3, 6), dtype=w.dtype)
    # Row 0: XX*wx + XY*wy + XZ*wz
    l_mat[:, 0, 0] = wx
    l_mat[:, 0, 1] = wy
    l_mat[:, 0, 2] = wz
    # Row 1: XY*wx + YY*wy + YZ*wz
    l_mat[:, 1, 1] = wx
    l_mat[:, 1, 3] = wy
    l_mat[:, 1, 4] = wz
    # Row 2: XZ*wx + YZ*wy + ZZ*wz
    l_mat[:, 2, 2] = wx
    l_mat[:, 2, 4] = wy
    l_mat[:, 2, 5] = wz
    return l_mat


def _mdh_transforms_batch(alpha: float, a: float, d: float, theta: np.ndarray):
    """Craig Modified-DH transform T_{i-1}^i for batch theta of shape (M,).
    T_{i-1}^i = Rot_x(alpha) * Trans_x(a) * Rot_z(theta) * Trans_z(d)

    Returns:
        R_prev_to_i: shape (M, 3, 3) rotation matrix R_{i-1}^i (maps vectors in frame i to frame i-1)
        p_prev_to_i: shape (M, 3) position vector of origin i expressed in frame i-1
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    m = theta.shape[0]

    r = np.zeros((m, 3, 3), dtype=theta.dtype)
    r[:, 0, 0] = ct
    r[:, 0, 1] = -st
    r[:, 0, 2] = 0.0

    r[:, 1, 0] = st * ca
    r[:, 1, 1] = ct * ca
    r[:, 1, 2] = -sa

    r[:, 2, 0] = st * sa
    r[:, 2, 1] = ct * sa
    r[:, 2, 2] = ca

    p = np.zeros((m, 3), dtype=theta.dtype)
    p[:, 0] = a
    p[:, 1] = -sa * d
    p[:, 2] = ca * d
    return r, p


def compute_inertial_standard_regressor(
    robot: RobotConfig,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
) -> np.ndarray:
    """Compute the standard inertial regressor Phi_is of shape (M, n, 11*n) for M samples.

    For each link j in 0..n-1, the 11 columns correspond to:
        [M_j, MX_j, MY_j, MZ_j, XX_j, XY_j, XZ_j, YY_j, YZ_j, ZZ_j, Ia_j].
    """
    q_arr = np.atleast_2d(np.asarray(q, dtype=float))
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=float))
    ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=float))

    m, n = q_arr.shape
    assert n == robot.dof, f"Expected dof={robot.dof}, got {n}"

    # Forward kinematics & kinematics derivatives (Newton-Euler outward pass in local link frames)
    r_prev_i = []
    p_prev_i = []

    w = np.zeros((m, 3), dtype=float)
    dw = np.zeros((m, 3), dtype=float)
    # Base linear acceleration accounts for gravity: a_0 = -g0
    dv = np.tile(-robot.gravity.astype(float), (m, 1))

    w_list = []
    dw_list = []
    dv_list = []

    for i in range(n):
        theta_i = q_arr[:, i] + robot.theta_offset[i]
        r_mat, p_vec = _mdh_transforms_batch(robot.alpha[i], robot.a[i], robot.d[i], theta_i)
        r_prev_i.append(r_mat)
        p_prev_i.append(p_vec)

        # Transpose R_i^{i-1} = (R_{i-1}^i)^T maps vectors from frame i-1 into frame i
        rt = np.swapaxes(r_mat, 1, 2)

        # Angular velocity in frame i: w_i = R^T w_{i-1} + dq_i * z_i
        w_rot = np.einsum("mij,mj->mi", rt, w)
        w_i = w_rot.copy()
        w_i[:, 2] += dq_arr[:, i]

        # Angular acceleration in frame i: dw_i = R^T dw_{i-1} + (R^T w_{i-1}) x (dq_i z_i) + ddq_i z_i
        dw_i = np.einsum("mij,mj->mi", rt, dw)
        # (w_rot x [0, 0, dq_i]) = [w_rot_y * dq_i, -w_rot_x * dq_i, 0]
        dw_i[:, 0] += w_rot[:, 1] * dq_arr[:, i]
        dw_i[:, 1] -= w_rot[:, 0] * dq_arr[:, i]
        dw_i[:, 2] += ddq_arr[:, i]

        # Linear acceleration of origin i expressed in frame i-1:
        # dv_{i, in i-1} = dv_{i-1} + dw_{i-1} x p_{i-1,i} + w_{i-1} x (w_{i-1} x p_{i-1,i})
        w_x_p = np.cross(w, p_vec)
        dv_in_prev = dv + np.cross(dw, p_vec) + np.cross(w, w_x_p)
        dv_i = np.einsum("mij,mj->mi", rt, dv_in_prev)

        w_list.append(w_i)
        dw_list.append(dw_i)
        dv_list.append(dv_i)

        w, dw, dv = w_i, dw_i, dv_i

    # For each link j, form its local wrench regressor [F_j; N_j] in frame j with respect to the 10 link parameters:
    #   F_j = M_j * dv_j + ( [dw_j]_x + [w_j]_x [w_j]_x ) * MS_j
    #   N_j = - [dv_j]_x * MS_j + ( L(dw_j) + [w_j]_x L(w_j) ) * I_vec_j
    f_reg_local = []
    n_reg_local = []
    for j in range(n):
        wj = w_list[j]
        dwj = dw_list[j]
        dvj = dv_list[j]

        sw = _skew_batch(wj)
        sdw = _skew_batch(dwj)
        sdv = _skew_batch(dvj)

        # Force regressor (M, 3, 10)
        fj = np.zeros((m, 3, 10), dtype=float)
        fj[:, :, 0] = dvj
        fj[:, :, 1:4] = sdw + np.einsum("mik,mkj->mij", sw, sw)

        # Moment regressor about origin j (M, 3, 10)
        nj = np.zeros((m, 3, 10), dtype=float)
        nj[:, :, 1:4] = -sdv
        lw = _bullet_operator_batch(wj)
        ldw = _bullet_operator_batch(dwj)
        nj[:, :, 4:10] = ldw + np.einsum("mik,mkp->mip", sw, lw)

        f_reg_local.append(fj)
        n_reg_local.append(nj)

    # Backward recursion: project link j wrench regressor backward down to joint i <= j
    phi_is = np.zeros((m, n, 11 * n), dtype=float)

    for j in range(n):
        f_curr = f_reg_local[j]  # (M, 3, 10) in frame j
        n_curr = n_reg_local[j]  # (M, 3, 10) in frame j

        col_start = 11 * j
        # Joint j torque contribution from link j is z_j^T @ n_curr = n_curr[:, 2, :]
        phi_is[:, j, col_start : col_start + 10] = n_curr[:, 2, :]
        # Rotor inertia Ia_j acts directly on joint j acceleration: Ia_j * ddq_j
        phi_is[:, j, col_start + 10] = ddq_arr[:, j]

        # Propagate backward from frame k = j down to frame k-1 (for k = j, j-1, ..., 1)
        for k in range(j, 0, -1):
            rk = r_prev_i[k]  # R_{k-1}^k (M, 3, 3)
            pk = p_prev_i[k]  # p_{k-1, k} in frame k-1 (M, 3)
            spk = _skew_batch(pk)

            f_prev = np.einsum("mab,mbp->map", rk, f_curr)
            n_rot = np.einsum("mab,mbp->map", rk, n_curr)
            n_prev = n_rot + np.einsum("mab,mbp->map", spk, f_prev)

            f_curr, n_curr = f_prev, n_prev
            phi_is[:, k - 1, col_start : col_start + 10] = n_curr[:, 2, :]

    return phi_is


def compute_friction_regressor(
    dq: np.ndarray,
    mode: str = "linear",
    gamma_s: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute friction regressor Phi_f of shape (M, n, 3*n).

    Parameter ordering in beta_f (length 3*n, grouped by parameter type to match Table VIII & IX):
    - If mode == 'linear' (Eq. 2):
        beta_f = [Fc_1..Fc_n, Fv_1..Fv_n, B_1..B_n]^T
        Fri(dq_i) = sign(dq_i)*Fc_i + dq_i*Fv_i + 1*B_i
    - If mode == 'stribeck' (Eq. 19):
        beta_f = [Fc_1..Fc_n, Fv_1..Fv_n, Fd_1..Fd_n]^T
        Fri(dq_i) = sign(dq_i)*Fc_i + dq_i*Fv_i + exp(-gamma_si*|dq_i|)*sign(dq_i)*Fd_i
    """
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=float))
    m, n = dq_arr.shape
    phi_f = np.zeros((m, n, 3 * n), dtype=float)
    sgn = np.sign(dq_arr)

    for i in range(n):
        phi_f[:, i, i] = sgn[:, i]            # Fc_i
        phi_f[:, i, n + i] = dq_arr[:, i]     # Fv_i
        if mode == "linear":
            phi_f[:, i, 2 * n + i] = 1.0      # B_i
        elif mode == "stribeck":
            if gamma_s is None:
                raise ValueError("gamma_s must be provided when mode='stribeck'")
            phi_f[:, i, 2 * n + i] = np.exp(-float(gamma_s[i]) * np.abs(dq_arr[:, i])) * sgn[:, i]  # Fd_i
        else:
            raise ValueError(f"Unknown friction mode: {mode}")

    return phi_f
