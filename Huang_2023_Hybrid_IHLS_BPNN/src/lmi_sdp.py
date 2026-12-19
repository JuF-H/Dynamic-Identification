"""LMI-SDP physically feasible base parameter estimator using CVXPY (CLARABEL / SCS).

Implements Eq. (11)-(12) (FBPE-OLS) and Eq. (17) (Weighted LMI-SDP for IHLS inner loop):
    min_{beta_b, beta_is} || W * Gamma - W * Phi_b * beta_b ||_2^2
    s.t.  beta_ib = P_ib @ beta_is
          J(beta_i) >= eps_sdp * I_4,   for i = 1..n
          Ia_i >= eps_sdp,              for i = 1..n
          Fc_i >= eps_sdp,              for i = 1..n
          Fv_i >= eps_sdp,              for i = 1..n

where J(beta_i) in R^{4x4} is Sousa & Cortesao's (2014) pseudo-inertia matrix (Eq. 12):
    J(beta_i) = [ 0.5 * tr(I_i) * E_3 - I_i,   MS_i ]
                [ MS_i^T,                      M_i  ]

Uses thin QR orthogonal compression of (W*Phi_b, W*Gamma) so 180,000+ sample rows reduce losslessly
to an n_b x n_b triangular system before entering CVXPY, achieving ~30 ms solve times with CLARABEL.
"""

from typing import Optional, Tuple
import numpy as np
import cvxpy as cp
from .base_parameters import BaseParameterStructure


def build_pseudo_inertia_matrix_np(beta_link_11: np.ndarray) -> np.ndarray:
    """Build 4x4 pseudo-inertia matrix J(beta_i) in NumPy from [M, MX, MY, MZ, XX, XY, XZ, YY, YZ, ZZ, Ia]."""
    m, mx, my, mz, xx, xy, xz, yy, yz, zz, _ = beta_link_11
    i_mat = np.array([
        [xx, xy, xz],
        [xy, yy, yz],
        [xz, yz, zz],
    ], dtype=float)
    half_tr = 0.5 * (xx + yy + zz)
    upper_left = half_tr * np.eye(3) - i_mat
    ms = np.array([[mx], [my], [mz]], dtype=float)
    j_mat = np.block([
        [upper_left, ms],
        [ms.T, np.array([[m]], dtype=float)],
    ])
    return j_mat


def apply_block_weight(
    phi_b_3d: np.ndarray,
    tau_2d: np.ndarray,
    c_inv_sqrt: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Left-multiply stacked observation system by W = diag(C^{-1/2}, ..., C^{-1/2}) (Eq. 15-16)
    without allocating an (m*n) x (m*n) matrix.

    Args:
        phi_b_3d: shape (m, n, n_b)
        tau_2d: shape (m, n)
        c_inv_sqrt: shape (n, n) symmetric matrix C^{-1/2}, or None for unweighted OLS.

    Returns:
        w_phi_2d: shape (m*n, n_b)
        w_gamma_1d: shape (m*n,)
    """
    m, n, n_b = phi_b_3d.shape
    if c_inv_sqrt is None:
        return phi_b_3d.reshape(m * n, n_b), tau_2d.reshape(m * n)

    w_phi = np.einsum("ij,mjp->mip", c_inv_sqrt, phi_b_3d).reshape(m * n, n_b)
    w_tau = np.einsum("ij,mj->mi", c_inv_sqrt, tau_2d).reshape(m * n)
    return w_phi, w_tau


def solve_lmi_sdp(
    base_struct: BaseParameterStructure,
    phi_b_3d: np.ndarray,
    tau_2d: np.ndarray,
    c_inv_sqrt: Optional[np.ndarray] = None,
    eps_sdp: float = 1e-5,
    reg_std: float = 1e-9,
    solver_preference: Tuple[str, ...] = ("CLARABEL", "SCS"),
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve physically feasible (weighted or unweighted) LMI-SDP problem (Eq. 11 or Eq. 17).

    Args:
        base_struct: BaseParameterStructure with P_ib of shape (n_ib, 11*n)
        phi_b_3d: shape (m, n, n_b) where n_b = n_ib + 3*n
        tau_2d: shape (m, n)
        c_inv_sqrt: None for FBPE-OLS (Eq. 11), or C^{-1/2} (n, n) for IHLS inner loop (Eq. 17)
        eps_sdp: small positive margin converting strict > 0 / >> 0 into non-strict SDP constraints
        reg_std: tiny null-space tie-breaker (1e-9) on redundant standard parameters so CLARABEL's
                 interior-point Hessian is strictly well-conditioned without altering base predictions

    Returns:
        beta_b_opt: shape (n_b,) optimal base parameter vector [beta_ib; beta_f]
        beta_is_opt: shape (11*n,) physically feasible underlying standard inertial parameter vector
    """
    n = base_struct.dof
    n_ib = base_struct.n_ib
    n_b = phi_b_3d.shape[2]
    assert n_b == n_ib + 3 * n, f"Expected n_b={n_ib + 3 * n}, got {n_b}"

    w_phi, w_gamma = apply_block_weight(phi_b_3d, tau_2d, c_inv_sqrt=c_inv_sqrt)

    # Lossless orthogonal QR reduction: ||w_gamma - w_phi @ beta_b||_2^2 = ||qt_y - r_mat @ beta_b||_2^2 + const
    q_mat, r_mat = np.linalg.qr(w_phi, mode="reduced")
    qt_y = q_mat.T @ w_gamma

    # Rescale objective by 1 / m for solver numerical conditioning
    scale = 1.0 / np.sqrt(max(1, phi_b_3d.shape[0]))
    r_scaled = r_mat * scale
    y_scaled = qt_y * scale

    beta_b = cp.Variable(n_b, name="beta_b")
    beta_is = cp.Variable(11 * n, name="beta_is")

    constraints = [
        beta_b[:n_ib] == base_struct.p_ib @ beta_is
    ]

    e4_eps = eps_sdp * np.eye(4)

    for i in range(n):
        idx = 11 * i
        m_i = beta_is[idx + 0]
        mx_i = beta_is[idx + 1]
        my_i = beta_is[idx + 2]
        mz_i = beta_is[idx + 3]
        xx_i = beta_is[idx + 4]
        xy_i = beta_is[idx + 5]
        xz_i = beta_is[idx + 6]
        yy_i = beta_is[idx + 7]
        yz_i = beta_is[idx + 8]
        zz_i = beta_is[idx + 9]
        ia_i = beta_is[idx + 10]

        # 0.5 * tr(I_i) * E_3 - I_i
        d00 = 0.5 * (-xx_i + yy_i + zz_i)
        d11 = 0.5 * (xx_i - yy_i + zz_i)
        d22 = 0.5 * (xx_i + yy_i - zz_i)

        j_mat_i = cp.bmat([
            [d00, -xy_i, -xz_i, mx_i],
            [-xy_i, d11, -yz_i, my_i],
            [-xz_i, -yz_i, d22, mz_i],
            [mx_i, my_i, mz_i, m_i],
        ])

        constraints.append(j_mat_i - e4_eps >> 0)
        constraints.append(ia_i >= eps_sdp)

    # Friction positivity constraints: Fc_i > 0 and Fv_i > 0 (Eq. 11 & Eq. 17)
    # Note: In both linear mode [Fc, Fv, B] and Stribeck mode [Fc, Fv, Fd],
    # indices n_ib..n_ib+n-1 are Fc_1..Fc_n and n_ib+n..n_ib+2n-1 are Fv_1..Fv_n.
    # B_i (linear mode) and Fd_i = Fs_i - Fc_i (Stribeck mode, negative in Table VIII/IX) are unconstrained in SDP.
    constraints.append(beta_b[n_ib : n_ib + n] >= eps_sdp)
    constraints.append(beta_b[n_ib + n : n_ib + 2 * n] >= eps_sdp)

    obj_expr = cp.sum_squares(r_scaled @ beta_b - y_scaled)
    if reg_std > 0.0:
        obj_expr = obj_expr + reg_std * cp.sum_squares(beta_is)

    prob = cp.Problem(cp.Minimize(obj_expr), constraints)

    installed = set(cp.installed_solvers())
    last_err = None
    for s_name in solver_preference:
        if s_name not in installed:
            continue
        try:
            if s_name == "CLARABEL":
                prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
            elif s_name == "SCS":
                prob.solve(solver=cp.SCS, eps=1e-7, max_iters=10000)
            else:
                prob.solve(solver=s_name)
            if beta_b.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return np.asarray(beta_b.value, dtype=float), np.asarray(beta_is.value, dtype=float)
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"LMI-SDP failed to converge (status={prob.status}, last_err={last_err})")
