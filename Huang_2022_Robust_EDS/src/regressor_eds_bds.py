"""
Vectorized Newton-Euler regressors for Standard Dynamic Parameters,
Base Dynamic Parameter Set (BDS: W_b1 in R^{6x53}, W_b2 in R^{6x55}),
and Extended Dynamic Parameter Set (EDS: W_bar in R^{6x150} -> W_bar_b in R^{6x83}).

Implements Equations (1)-(18) of Huang et al. (2022).
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import qr

from .robot_kinematics import GRAVITY_MAG, RobotConfig


def _skew_batch(v: np.ndarray) -> np.ndarray:
    """Batch skew-symmetric matrices for v of shape (N, 3) -> (N, 3, 3)."""
    N = v.shape[0]
    S = np.zeros((N, 3, 3), dtype=float)
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    S[:, 0, 1] = -vz
    S[:, 0, 2] = vy
    S[:, 1, 0] = vz
    S[:, 1, 2] = -vx
    S[:, 2, 0] = -vy
    S[:, 2, 1] = vx
    return S


def _L_mat_batch(w: np.ndarray) -> np.ndarray:
    """
    Batch inertia-product linear operator L(w) of shape (N, 3, 6) such that
    I * w = L(w) * [Ixx, Ixy, Ixz, Iyy, Iyz, Izz]^T.
    """
    N = w.shape[0]
    L = np.zeros((N, 3, 6), dtype=float)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    L[:, 0, 0] = wx
    L[:, 0, 1] = wy
    L[:, 0, 2] = wz
    L[:, 1, 1] = wx
    L[:, 1, 3] = wy
    L[:, 1, 4] = wz
    L[:, 2, 2] = wx
    L[:, 2, 4] = wy
    L[:, 2, 5] = wz
    return L


def compute_standard_regressor(
    config: RobotConfig,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    g0_vec: np.ndarray,
    include_friction_and_rotor: bool = True,
) -> np.ndarray:
    """
    Vectorized Newton-Euler linear regressor W_std(q, dq, ddq; g0_vec) with respect to
    the 78-dimensional standard parameter vector sigma in R^{13n}.

    Parameters
    ----------
    q, dq, ddq : array-like of shape (6,) or (N, 6)
    g0_vec : array-like of shape (3,), gravity acceleration vector in base frame B (e.g. [0, 0, -9.8])

    Returns
    -------
    W : ndarray of shape (6, 78) if input was 1D, else (N, 6, 78).
    """
    single = q.ndim == 1
    q_b = np.atleast_2d(np.asarray(q, dtype=float))
    dq_b = np.atleast_2d(np.asarray(dq, dtype=float))
    ddq_b = np.atleast_2d(np.asarray(ddq, dtype=float))
    N, n = q_b.shape
    g0 = np.asarray(g0_vec, dtype=float).reshape(3)

    # Precompute Modified DH transforms R_i^{i-1} (N, 3, 3) and p_i^{i-1} (3,)
    R_list: list[np.ndarray] = []
    p_list: list[np.ndarray] = []
    for i in range(n):
        alpha, a, d, th0 = config.mdh_table[i]
        ca, sa = np.cos(alpha), np.sin(alpha)
        th = q_b[:, i] + th0
        ct, st = np.cos(th), np.sin(th)
        R = np.zeros((N, 3, 3), dtype=float)
        R[:, 0, 0] = ct
        R[:, 0, 1] = -st
        R[:, 1, 0] = st * ca
        R[:, 1, 1] = ct * ca
        R[:, 1, 2] = -sa
        R[:, 2, 0] = st * sa
        R[:, 2, 1] = ct * sa
        R[:, 2, 2] = ca
        p = np.array([a, -sa * d, ca * d], dtype=float)
        R_list.append(R)
        p_list.append(p)

    # Forward kinematic recursion for angular velocity, angular acceleration, linear acceleration
    w_prev = np.zeros((N, 3), dtype=float)
    dw_prev = np.zeros((N, 3), dtype=float)
    dv_prev = np.broadcast_to(-g0, (N, 3)).copy()

    w_links: list[np.ndarray] = []
    dw_links: list[np.ndarray] = []
    dv_links: list[np.ndarray] = []

    for i in range(n):
        RT = np.swapaxes(R_list[i], 1, 2)  # (N, 3, 3)
        p_i = p_list[i]                    # (3,)

        rt_w = np.einsum("nij,nj->ni", RT, w_prev)
        rt_dw = np.einsum("nij,nj->ni", RT, dw_prev)

        wi = rt_w.copy()
        wi[:, 2] += dq_b[:, i]

        # cross(RT @ w_prev, dq_i * z) = [ (RT w)_y * dq_i, -(RT w)_x * dq_i, 0 ]
        dwi = rt_dw.copy()
        dwi[:, 0] += rt_w[:, 1] * dq_b[:, i]
        dwi[:, 1] -= rt_w[:, 0] * dq_b[:, i]
        dwi[:, 2] += ddq_b[:, i]

        # dv_prev + dw_prev x p_i + w_prev x (w_prev x p_i)
        dw_cross_p = np.cross(dw_prev, p_i)
        w_cross_p = np.cross(w_prev, p_i)
        w_cross_wp = np.cross(w_prev, w_cross_p)
        dvi = np.einsum("nij,nj->ni", RT, dv_prev + dw_cross_p + w_cross_wp)

        w_links.append(wi)
        dw_links.append(dwi)
        dv_links.append(dvi)

        w_prev, dw_prev, dv_prev = wi, dwi, dvi

    # Unit-parameter wrench blocks and backward projection to joint axes
    W = np.zeros((N, n, 13 * n), dtype=float)
    for i in range(n):
        wi = w_links[i]
        dwi = dw_links[i]
        dvi = dv_links[i]

        Sw = _skew_batch(wi)
        Sdw = _skew_batch(dwi)
        Sdv = _skew_batch(dvi)
        Lw = _L_mat_batch(wi)
        Ldw = _L_mat_batch(dwi)

        # F_reg: (N, 3, 10), N_reg: (N, 3, 10) for [m, m*cx, m*cy, m*cz, Ixx..Izz]
        F_reg = np.zeros((N, 3, 10), dtype=float)
        N_reg = np.zeros((N, 3, 10), dtype=float)

        F_reg[:, :, 0] = dvi
        F_reg[:, :, 1:4] = Sdw + np.matmul(Sw, Sw)
        N_reg[:, :, 1:4] = -Sdv
        N_reg[:, :, 4:10] = Ldw + np.matmul(Sw, Lw)

        f_cur = F_reg
        n_cur = N_reg
        col0 = i * 13
        for j in range(i, -1, -1):
            W[:, j, col0 : col0 + 10] = n_cur[:, 2, :]
            if j > 0:
                Rf = np.matmul(R_list[j], f_cur)  # (N, 3, 10)
                Rn = np.matmul(R_list[j], n_cur)  # (N, 3, 10)
                # p_j x Rf
                px, py, pz = p_list[j]
                p_cross_Rf = np.empty_like(Rf)
                p_cross_Rf[:, 0, :] = py * Rf[:, 2, :] - pz * Rf[:, 1, :]
                p_cross_Rf[:, 1, :] = pz * Rf[:, 0, :] - px * Rf[:, 2, :]
                p_cross_Rf[:, 2, :] = px * Rf[:, 1, :] - py * Rf[:, 0, :]
                n_cur = Rn + p_cross_Rf
                f_cur = Rf

        if include_friction_and_rotor:
            # Actuator inertia I_mi * ddq_i and Eq. (4) friction: F_vi * dq_i + F_si * tanh(20 * dq_i)
            W[:, i, col0 + 10] = ddq_b[:, i]
            W[:, i, col0 + 11] = dq_b[:, i]
            W[:, i, col0 + 12] = np.tanh(20.0 * dq_b[:, i])

    return W[0] if single else W


def compute_eds_regressor(
    config: RobotConfig,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Extended Dynamic Parameter Set (EDS) regressor W_bar(q, dq, ddq)
    with respect to sigma_bar in R^{150} (25 params per link, Eq. 8-10).
    Requires NO prior knowledge of the gravity direction vector.

    Returns
    -------
    W_bar : ndarray of shape (6, 150) if input was 1D, else (N, 6, 150).
    """
    single = q.ndim == 1
    q_b = np.atleast_2d(np.asarray(q, dtype=float))
    dq_b = np.atleast_2d(np.asarray(dq, dtype=float))
    ddq_b = np.atleast_2d(np.asarray(ddq, dtype=float))
    N, n = q_b.shape
    zeros = np.zeros_like(q_b)

    # Kinetic + rotor + friction part (g0 = 0)
    W_kin = compute_standard_regressor(
        config, q_b, dq_b, ddq_b, np.zeros(3), include_friction_and_rotor=True
    )
    # Unit gravity basis functions along +x, +y, +z axes of base frame B (Eq. 6-8)
    W_gx = compute_standard_regressor(
        config, q_b, zeros, zeros, np.array([GRAVITY_MAG, 0.0, 0.0]), include_friction_and_rotor=False
    )
    W_gy = compute_standard_regressor(
        config, q_b, zeros, zeros, np.array([0.0, GRAVITY_MAG, 0.0]), include_friction_and_rotor=False
    )
    W_gz = compute_standard_regressor(
        config, q_b, zeros, zeros, np.array([0.0, 0.0, GRAVITY_MAG]), include_friction_and_rotor=False
    )

    W_bar = np.zeros((N, n, 25 * n), dtype=float)
    for i in range(n):
        c_std = i * 13
        c_eds = i * 25
        W_bar[:, :, c_eds : c_eds + 13] = W_kin[:, :, c_std : c_std + 13]
        # Four gravity-augmented subsets pi_i^1 (mass), pi_i^2..4 (first moments)
        for k in range(4):
            W_bar[:, :, c_eds + 13 + 3 * k + 0] = W_gx[:, :, c_std + k]
            W_bar[:, :, c_eds + 13 + 3 * k + 1] = W_gy[:, :, c_std + k]
            W_bar[:, :, c_eds + 13 + 3 * k + 2] = W_gz[:, :, c_std + k]

    return W_bar[0] if single else W_bar


@dataclass
class BaseParameterReduction:
    """
    Stores the column indices and linear regrouping matrix K_b (beta = K_b @ full_params)
    for reducing either W_std (78 cols -> 53/55 cols) or W_bar (150 cols -> 83 cols)
    while preserving link-wise upper-triangular block structure (Eq. 12-18).
    """

    mode: str                     # 'BDS' or 'EDS'
    n_dof: int
    params_per_link: int          # 13 for BDS, 25 for EDS
    selected_cols: np.ndarray     # 1D int array of length n_b, strictly ascending
    K_b: np.ndarray               # Regrouping matrix of shape (n_b, n_full)
    link_col_slices: list[slice]  # Slice in [0..n_b) belonging to each subsystem k=1..n
    gravity_vec: np.ndarray | None = None

    @property
    def n_base(self) -> int:
        return int(self.selected_cols.size)

    def reduce_regressor(self, W_full: np.ndarray) -> np.ndarray:
        """Extract W_b of shape (..., 6, n_b) from W_full of shape (..., 6, n_full)."""
        return W_full[..., self.selected_cols]

    def project_parameters(self, full_params: np.ndarray) -> np.ndarray:
        """Map full physical parameters (sigma or sigma_bar) to identifiable base vector beta."""
        return self.K_b @ full_params


def build_base_reduction(
    config: RobotConfig,
    mode: str = "EDS",
    gravity_dir: np.ndarray | None = None,
    selection_strategy: str = "pivoted_within_link",
    n_probe_samples: int = 240,
    rank_tol: float = 1e-9,
    seed: int = 2022,
) -> BaseParameterReduction:
    """
    Numerically exact QR/SVD base parameter reduction (Gautier 1991 / Paper Eq. 12-14)
    using random persistently exciting state probes.

    Parameters
    ----------
    mode : 'EDS' (150 -> 83) or 'BDS' (78 -> 53 for horizontal, 55 for tilted)
    selection_strategy :
        - 'pivoted_within_link': Left-to-right across links 1..6 (preserving upper-triangular
          subsystem structure Eq. 16), with column-pivoted QR inside each link block.
          Note: selecting larger-norm link-k columns (such as m_k or axial moments that act
          on joints < k) can naturally make diagonal subregressors rank-deficient, exercising
          the SVD kernel-space recursion in Section III-IV, or full-rank depending on block pivot.
        - 'sequential': Strict index-order greedy rank-revealing QR from col 0 to n_full-1.
        - 'right_to_left_pivoted': Right-to-left link priority (links 6 -> 1) then sorted
          ascending; retains link-k mass/axial-moment columns in subsystem k so diagonal
          subregressors H_tilde_k^k (k > 1) exhibit structural rank deficiency as analyzed
          in Proposition 1 & 2.
    """
    rng = np.random.default_rng(seed)
    q_p = rng.uniform(-np.pi, np.pi, size=(n_probe_samples, config.n_dof))
    dq_p = rng.uniform(-3.0, 3.0, size=(n_probe_samples, config.n_dof))
    ddq_p = rng.uniform(-8.0, 8.0, size=(n_probe_samples, config.n_dof))

    mode_u = mode.upper()
    if mode_u == "EDS":
        params_per_link = 25
        g_vec = None
        W_batch = compute_eds_regressor(config, q_p, dq_p, ddq_p)
    elif mode_u == "BDS":
        if gravity_dir is None:
            raise ValueError("gravity_dir must be provided when mode='BDS'")
        params_per_link = 13
        g_vec = np.asarray(gravity_dir, dtype=float).reshape(3) * GRAVITY_MAG
        W_batch = compute_standard_regressor(config, q_p, dq_p, ddq_p, g_vec)
    else:
        raise ValueError(f"Unsupported reduction mode: {mode}")

    n_full = params_per_link * config.n_dof
    H = W_batch.reshape(-1, n_full)
    # Normalize non-zero columns for scale-invariant rank determination
    col_norms = np.linalg.norm(H, axis=0)
    H_norm = np.where(col_norms > 1e-12, H / np.maximum(col_norms, 1e-12), 0.0)

    total_rank = int(np.linalg.matrix_rank(H_norm, tol=rank_tol))

    if selection_strategy == "sequential":
        candidate_order = list(range(n_full))
    elif selection_strategy == "pivoted_within_link":
        candidate_order = []
        for i in range(config.n_dof):
            c0, c1 = i * params_per_link, (i + 1) * params_per_link
            _, _, piv = qr(H_norm[:, c0:c1], mode="economic", pivoting=True)
            candidate_order.extend([c0 + int(p) for p in piv])
    elif selection_strategy == "right_to_left_pivoted":
        candidate_order = []
        for i in range(config.n_dof - 1, -1, -1):
            c0, c1 = i * params_per_link, (i + 1) * params_per_link
            _, _, piv = qr(H_norm[:, c0:c1], mode="economic", pivoting=True)
            candidate_order.extend([c0 + int(p) for p in piv])
    else:
        raise ValueError(f"Unknown selection_strategy: {selection_strategy}")

    selected: list[int] = []
    cur_rank = 0
    for c in candidate_order:
        if col_norms[c] <= 1e-12:
            continue
        trial = selected + [c]
        r = int(np.linalg.matrix_rank(H_norm[:, trial], tol=rank_tol))
        if r > cur_rank:
            selected.append(c)
            cur_rank = r
            if cur_rank == total_rank:
                break

    # Sort selected column indices in ascending order so W_b retains link upper-triangularity (Eq. 16)
    selected_cols = np.array(sorted(selected), dtype=int)
    assert selected_cols.size == total_rank, "Selected columns did not reach full matrix rank"

    # Compute exact linear regrouping matrix K_b: H = H_b @ K_b => K_b = pinv(H_b) @ H
    H_b = H[:, selected_cols]
    K_b, _, _, _ = np.linalg.lstsq(H_b, H, rcond=None)
    # Clean numerical noise below 1e-12
    K_b[np.abs(K_b) < 1e-12] = 0.0

    link_slices: list[slice] = []
    cursor = 0
    for i in range(config.n_dof):
        c0, c1 = i * params_per_link, (i + 1) * params_per_link
        cnt = int(np.sum((selected_cols >= c0) & (selected_cols < c1)))
        link_slices.append(slice(cursor, cursor + cnt))
        cursor += cnt

    return BaseParameterReduction(
        mode=mode_u,
        n_dof=config.n_dof,
        params_per_link=params_per_link,
        selected_cols=selected_cols,
        K_b=K_b,
        link_col_slices=link_slices,
        gravity_vec=g_vec,
    )
