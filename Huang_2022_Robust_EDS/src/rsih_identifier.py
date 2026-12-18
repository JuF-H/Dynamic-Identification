"""
RSIH (Robust; Dynamic Subsystems; Inverse Iteration; Hybrid) Identification Technique.
Implements Section III (Proposition 1-2, Corollary 1-2) and Section IV.B (Eq. 33-41)
of Huang et al. (2022).
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import qr, svd

from .mm_estimator import TUKEY_C0, TUKEY_C1, TUKEY_K, compute_m_scale, mm_estimate


@dataclass
class RSIHResult:
    """Output container for the RSIH identification procedure."""

    beta_hat: np.ndarray            # Identified parameter vector beta_bar_RSIH in R^{n_b}
    sigma_e_joints: np.ndarray      # Robust residual scale sigma_hat_e^i for each joint i=1..n
    subsystem_ranks: list[int]      # Numerical rank r_k of each solved subsystem block
    subsystem_nullities: list[int]  # Kernel dimension nu_k encountered at each subsystem step


def _solve_subsystem_svd_mm(
    A_k: np.ndarray,
    y_k: np.ndarray,
    svd_tol: float = 1e-8,
    c0: float = TUKEY_C0,
    K: float = TUKEY_K,
    c1: float = TUKEY_C1,
    n_subsamples: int = 60,
    seed: int = 2022,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Solve a possibly rank-deficient dynamic subsystem A_k * z = y_k + eps
    using orthonormal column-space MM-estimation and SVD kernel-space basis V_{k2}
    (Paper Equations 35-40).

    Returns
    -------
    z_star : ndarray of shape (p_k,), particular solution
    V_k2   : ndarray of shape (p_k, nu_k), orthonormal basis of kernel N(A_k)
    r_k    : int, numerical rank of A_k
    nu_k   : int, kernel dimension p_k - r_k
    """
    N_rows, p_k = A_k.shape
    if p_k == 0:
        return np.zeros(0, dtype=float), np.zeros((0, 0), dtype=float), 0, 0

    # Economic SVD avoids N x N memory explosion when N ~ 18,000 while returning full p_k x p_k Vt when N >= p_k
    if N_rows >= p_k:
        U_econ, s_vals, Vt_full = np.linalg.svd(A_k, full_matrices=False)
    else:
        U_econ, s_vals, Vt_full = svd(A_k, full_matrices=True)

    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if s_max <= 1e-14:
        # Entire subregressor block is zero: z_star = 0, kernel is full R^{p_k}
        return np.zeros(p_k, dtype=float), np.eye(p_k, dtype=float), 0, p_k

    r_k = int(np.sum(s_vals > svd_tol * s_max))
    nu_k = p_k - r_k

    U_k1 = U_econ[:, :r_k]    # Orthonormal basis of R(A_k), condition number = 1 (Eq. 36)
    V_k = Vt_full.T           # Full p_k x p_k unitary matrix [V_k1 | V_k2]
    V_k2 = V_k[:, r_k:]       # Orthonormal basis of kernel N(A_k), shape (p_k, nu_k)

    # Eq. (37): Robust MM estimate in the orthogonal column space U_k1
    gamma_star = mm_estimate(
        U_k1, y_k, c0=c0, K=K, c1=c1, n_subsamples=n_subsamples, seed=seed
    )

    if nu_k == 0:
        # Full rank: A_k = U_k1 * Sigma_k * V_k1^T => C_k = Sigma_k * V_k1^T is invertible
        V_k1 = V_k[:, :r_k]
        z_star = V_k1 @ (gamma_star / s_vals[:r_k])
        return z_star, np.zeros((p_k, 0), dtype=float), r_k, 0

    # Rank-deficient case: strictly follow Paper Equations (38)-(40)
    # Find r_k maximal linearly independent columns A_k^* of A_k via column-pivoted QR
    col_scales = np.linalg.norm(A_k, axis=0)
    A_scaled = np.where(col_scales > 1e-14, A_k / np.maximum(col_scales, 1e-14), 0.0)
    _, _, piv = qr(A_scaled, mode="economic", pivoting=True)
    indep_cols = piv[:r_k]

    A_k_star = A_k[:, indep_cols]
    # Eq. (39): A_k^* = U_k1 * C_k => C_k = U_k1^T * A_k^* in R^{r_k x r_k}
    C_k = U_k1.T @ A_k_star
    # Eq. (38): beta_dagger = C_k^{-1} * gamma_star
    beta_dagger = np.linalg.solve(C_k, gamma_star)

    # Zero-fill remaining columns excluding A_k^* to form particular solution z_star (Eq. 40)
    z_star = np.zeros(p_k, dtype=float)
    z_star[indep_cols] = beta_dagger

    return z_star, V_k2, r_k, nu_k


def rsih_identify(
    W_b_batch: np.ndarray,
    tau_batch: np.ndarray,
    link_col_slices: list[slice],
    hybrid_root_joints: int = 2,
    svd_tol: float = 1e-8,
    c0: float = TUKEY_C0,
    K: float = TUKEY_K,
    c1: float = TUKEY_C1,
    n_subsamples: int = 60,
    seed: int = 2022,
) -> RSIHResult:
    """
    Execute the complete RSIH identification algorithm (Paper Section IV.B, Eq. 33-41).

    Parameters
    ----------
    W_b_batch : ndarray of shape (N, n_dof, n_b), reduced upper-triangular regressor sequence
    tau_batch : ndarray of shape (N, n_dof), measured/filtered joint torque sequence
    link_col_slices : list of n_dof slice objects partitioning [0..n_b) by dynamic subsystem
    hybrid_root_joints : number of root subsystems solved jointly (2 for 6-DOF robot, Eq. 41)
    """
    N, n_dof, n_b = W_b_batch.shape
    assert tau_batch.shape == (N, n_dof), "tau_batch shape mismatch"
    assert len(link_col_slices) == n_dof, "link_col_slices length must equal n_dof"
    assert 1 <= hybrid_root_joints <= n_dof

    # Reorganize rows by joint k = 0..n_dof-1 (Eq. 15-16):
    # H_b_joints[k] has shape (N, n_b), tau_joints[k] has shape (N,)
    H_b_joints = [W_b_batch[:, k, :] for k in range(n_dof)]
    tau_joints = [tau_batch[:, k] for k in range(n_dof)]

    # Maintain affine general solution of tail [beta_{k+1}; ...; beta_{n}]:
    #   beta_tail = beta_tail_star + L_tail @ xi
    # where columns of L_tail are orthonormal (L_tail^T L_tail = I_nu).
    beta_tail_star = np.zeros(0, dtype=float)
    L_tail = np.zeros((0, 0), dtype=float)
    tail_col_start = n_b

    ranks_rev: list[int] = []
    nullities_rev: list[int] = []

    # Step A: Inverse sequential iteration from link n down to hybrid_root_joints + 1
    # For 6-DOF with hybrid_root_joints=2: k_idx = 5, 4, 3, 2 (Joints 6, 5, 4, 3)
    for k_idx in range(n_dof - 1, hybrid_root_joints - 1, -1):
        sl_k = link_col_slices[k_idx]
        p_sub_k = sl_k.stop - sl_k.start

        H_diag_k = H_b_joints[k_idx][:, sl_k]                # H_tilde_{b_k}^k: (N, p_sub_k)
        H_tail_k = H_b_joints[k_idx][:, tail_col_start:n_b]  # [H_tilde_{b_k}^{k+1}..n]: (N, len_tail)

        # Eq. (18) & Corollary 2 Eq. (27): subtract known particular coupling torque
        y_k = tau_joints[k_idx] - (H_tail_k @ beta_tail_star if beta_tail_star.size else 0.0)
        if L_tail.shape[1] > 0:
            A_k = np.hstack([H_diag_k, H_tail_k @ L_tail])
        else:
            A_k = H_diag_k

        z_star, V_k2, r_k, nu_k = _solve_subsystem_svd_mm(
            A_k,
            y_k,
            svd_tol=svd_tol,
            c0=c0,
            K=K,
            c1=c1,
            n_subsamples=n_subsamples,
            seed=seed + k_idx,
        )
        ranks_rev.append(r_k)
        nullities_rev.append(nu_k)

        beta_k_star = z_star[:p_sub_k]
        xi_prev_star = z_star[p_sub_k:]

        # Lift affine general solution to include subsystem k_idx
        updated_prev_tail = beta_tail_star + (L_tail @ xi_prev_star if xi_prev_star.size else 0.0)
        beta_tail_star = np.concatenate([beta_k_star, updated_prev_tail])

        if nu_k == 0:
            L_tail = np.zeros((beta_tail_star.size, 0), dtype=float)
        else:
            # Lift orthonormal kernel basis: diag(I_{p_sub_k}, L_tail) @ V_k2
            top_part = V_k2[:p_sub_k, :]
            bot_part = L_tail @ V_k2[p_sub_k:, :] if L_tail.shape[1] > 0 else np.zeros((updated_prev_tail.size, nu_k))
            L_tail = np.vstack([top_part, bot_part])

        tail_col_start = sl_k.start

    # Step B: Root hybrid joint identification for subsystems 1..hybrid_root_joints (Eq. 41)
    root_col_end = tail_col_start
    G_blocks: list[np.ndarray] = []
    tau_root_blocks: list[np.ndarray] = []
    for r_idx in range(hybrid_root_joints):
        H_root_r = H_b_joints[r_idx][:, :root_col_end]
        H_tail_r = H_b_joints[r_idx][:, tail_col_start:n_b]
        y_r = tau_joints[r_idx] - (H_tail_r @ beta_tail_star if beta_tail_star.size else 0.0)
        if L_tail.shape[1] > 0:
            row_block = np.hstack([H_root_r, H_tail_r @ L_tail])
        else:
            row_block = H_root_r
        G_blocks.append(row_block)
        tau_root_blocks.append(y_r)

    G_hybrid = np.vstack(G_blocks)
    tau_hybrid = np.concatenate(tau_root_blocks)

    z_root, _, r_root, nu_root = _solve_subsystem_svd_mm(
        G_hybrid,
        tau_hybrid,
        svd_tol=svd_tol,
        c0=c0,
        K=K,
        c1=c1,
        n_subsamples=n_subsamples,
        seed=seed,
    )
    ranks_rev.append(r_root)
    nullities_rev.append(nu_root)

    beta_root = z_root[:root_col_end]
    xi_final = z_root[root_col_end:]
    beta_resolved_tail = beta_tail_star + (L_tail @ xi_final if xi_final.size else 0.0)

    beta_rsih = np.concatenate([beta_root, beta_resolved_tail])
    assert beta_rsih.size == n_b

    # Compute per-joint robust residual scales sigma_hat_e^i (Section V, Fig. 2 & Algorithm 1)
    sigma_e_joints = np.zeros(n_dof, dtype=float)
    for k_idx in range(n_dof):
        res_k = tau_joints[k_idx] - H_b_joints[k_idx] @ beta_rsih
        sigma_e_joints[k_idx] = compute_m_scale(res_k, c=c0, K=K)

    return RSIHResult(
        beta_hat=beta_rsih,
        sigma_e_joints=sigma_e_joints,
        subsystem_ranks=list(reversed(ranks_rev)),
        subsystem_nullities=list(reversed(nullities_rev)),
    )
