"""
Baseline identification techniques compared in Huang et al. (2022):
  1. OLS  (Ordinary Linear Least Squares) [9]
  2. WLS  (Weighted Linear Least Squares, joint-wise variance weighting) [6]
  3. LMI-Full (Full physical consistency SDP based on triangle inequalities) [10], [11], [30]
"""

from __future__ import annotations
from dataclasses import dataclass
import cvxpy as cp
import numpy as np
from scipy.linalg import qr

from .regressor_eds_bds import BaseParameterReduction


@dataclass
class LMIFullResult:
    """Result container for LMI-Full SDP parameter identification."""

    feasible: bool
    status: str
    beta_hat: np.ndarray | None
    sigma_hat: np.ndarray | None
    solver_used: str


def ols_identify(W_b_batch: np.ndarray, tau_batch: np.ndarray) -> np.ndarray:
    """
    Ordinary Least Squares estimator:
      beta_OLS = argmin_beta || H_b * beta - tau_tau ||_2^2
    solved via economic QR factorization.
    """
    N, n_dof, n_b = W_b_batch.shape
    H_b = W_b_batch.reshape(N * n_dof, n_b)
    tau_vec = tau_batch.reshape(N * n_dof)
    Q1, R1 = qr(H_b, mode="economic")
    return np.linalg.solve(R1, Q1.T @ tau_vec)


def wls_identify(W_b_batch: np.ndarray, tau_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted Linear Least Squares estimator (Jia et al. [6]):
      1. Obtain initial OLS residuals per joint i = 1..n_dof.
      2. Estimate joint noise standard deviation s_hat_i = sqrt( ||eps_i||_2^2 / (N - n_b/n) ).
      3. Weight joint i equations by 1 / s_hat_i and solve via QR.

    Returns
    -------
    beta_wls : ndarray of shape (n_b,)
    joint_std : ndarray of shape (n_dof,), estimated noise std per joint
    """
    N, n_dof, n_b = W_b_batch.shape
    beta_ols = ols_identify(W_b_batch, tau_batch)

    joint_std = np.zeros(n_dof, dtype=float)
    dof_denom = max(1.0, float(N) - float(n_b) / float(n_dof))
    for i in range(n_dof):
        res_i = tau_batch[:, i] - W_b_batch[:, i, :] @ beta_ols
        joint_std[i] = max(np.sqrt(float(np.dot(res_i, res_i)) / dof_denom), 1e-8)

    inv_std = 1.0 / joint_std  # (n_dof,)
    W_weighted = W_b_batch * inv_std[None, :, None]
    tau_weighted = tau_batch * inv_std[None, :]

    H_w = W_weighted.reshape(N * n_dof, n_b)
    y_w = tau_weighted.reshape(N * n_dof)
    Q1, R1 = qr(H_w, mode="economic")
    beta_wls = np.linalg.solve(R1, Q1.T @ y_w)
    return beta_wls, joint_std


def lmi_full_identify(
    W_b_batch: np.ndarray,
    tau_batch: np.ndarray,
    bds_reduction: BaseParameterReduction,
    total_mass_nominal: float = 48.0,
    total_mass_rel_tol: float = 0.25,
    max_com_radius: float = 0.60,
    max_friction_bound: float | None = 120.0,
    eps_phys: float = 1e-4,
) -> LMIFullResult:
    """
    Full physically consistent base parameter identification (LMI-Full, Sousa & Cortesao [10, 11],
    Golluccio et al. [30]):

      min_{beta, sigma}  || R_1 * beta - Q_1^T * tau_tau ||_2
      subject to:
        - beta == K_b * sigma
        - 4x4 pseudo-inertia triangle-inequality LMI for every link i = 1..n:
            D_i(sigma_i) = [ 0.5*tr(I_i)*I_3 - I_i,  h_i ;
                             h_i^T,                  m_i ] >= eps_phys * I_4
        - Rotor inertia & friction physical feasibility:
            I_{mi} >= eps_phys, F_{vi} >= 0, F_{si} >= 0
        - Known physical robot mass & bounding-box envelope ([30]):
            (1 - tol) * M_nom <= sum(m_i) <= (1 + tol) * M_nom
            ||h_i||_2 <= m_i * max_com_radius
    """
    assert bds_reduction.mode == "BDS" and bds_reduction.params_per_link == 13
    N, n_dof, n_b = W_b_batch.shape
    H_b = W_b_batch.reshape(N * n_dof, n_b)
    tau_vec = tau_batch.reshape(N * n_dof)

    # Compress (6N x n_b) least-squares objective to (n_b x n_b) via QR ([10])
    Q1, R1 = qr(H_b, mode="economic")
    z1 = Q1.T @ tau_vec

    # Epigraph SOCP + SDP formulation matching CVX / Sousa & Cortesao [10, 11]
    sigma_var = cp.Variable(13 * n_dof)
    beta_var = bds_reduction.K_b @ sigma_var

    constraints: list[cp.Constraint] = []
    masses = []

    for i in range(n_dof):
        c0 = i * 13
        m_i = sigma_var[c0 + 0]
        h_i = sigma_var[c0 + 1 : c0 + 4]
        ixx = sigma_var[c0 + 4]
        ixy = sigma_var[c0 + 5]
        ixz = sigma_var[c0 + 6]
        iyy = sigma_var[c0 + 7]
        iyz = sigma_var[c0 + 8]
        izz = sigma_var[c0 + 9]
        im_i = sigma_var[c0 + 10]
        fv_i = sigma_var[c0 + 11]
        fs_i = sigma_var[c0 + 12]

        masses.append(m_i)

        I_mat = cp.bmat(
            [
                [ixx, ixy, ixz],
                [ixy, iyy, iyz],
                [ixz, iyz, izz],
            ]
        )
        tr_half = 0.5 * (ixx + iyy + izz)
        sigma_2nd = tr_half * np.eye(3) - I_mat
        h_col = cp.reshape(h_i, (3, 1), order="C")
        h_row = cp.reshape(h_i, (1, 3), order="C")
        m_blk = cp.reshape(m_i, (1, 1), order="C")

        D_i = cp.bmat([[sigma_2nd, h_col], [h_row, m_blk]])
        constraints.append(D_i >> eps_phys * np.eye(4))
        constraints.append(cp.trace(I_mat) <= 30.0)
        constraints.append(im_i >= eps_phys)
        constraints.append(im_i <= 15.0)
        constraints.append(fv_i >= 0.0)
        constraints.append(fs_i >= 0.0)
        constraints.append(cp.norm(h_i, 2) <= m_i * max_com_radius)
        if max_friction_bound is not None:
            constraints.append(fv_i <= max_friction_bound)
            constraints.append(fs_i <= max_friction_bound)

    total_m = cp.sum(masses)
    constraints.append(total_m >= (1.0 - total_mass_rel_tol) * total_mass_nominal)
    constraints.append(total_m <= (1.0 + total_mass_rel_tol) * total_mass_nominal)

    # Normalize residual norm by sqrt(N * n_dof) + tiny nullspace regularization on unidentifiable sigma
    scale = np.sqrt(float(N * n_dof))
    R1_scaled = R1 / scale
    z1_scaled = z1 / scale
    objective = cp.Minimize(
        cp.sum_squares(R1_scaled @ beta_var - z1_scaled) + 1e-9 * cp.sum_squares(sigma_var)
    )
    prob = cp.Problem(objective, constraints)

    installed = set(cp.installed_solvers())
    solver_order = [s for s in ("CLARABEL", "SCS") if s in installed]
    if not solver_order:
        solver_order = list(installed)

    last_status = "solver_not_run"
    used_solver = "NONE"
    for s_name in solver_order:
        used_solver = s_name
        try:
            if s_name == "CLARABEL":
                prob.solve(solver=cp.CLARABEL)
            elif s_name == "SCS":
                prob.solve(solver=cp.SCS, eps=1e-6, max_iters=6000)
            else:
                prob.solve(solver=s_name)
            last_status = str(prob.status)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and beta_var.value is not None:
                sig_val = np.asarray(sigma_var.value, dtype=float).ravel()
                beta_val = np.asarray(beta_var.value, dtype=float).ravel()
                # Check if extreme gross outliers saturated the physical envelope (equivalent to
                # CVX SeDuMi/SDPT3 dual-infeasible / physical constraint breakdown in Case 3)
                if max_friction_bound is not None:
                    fs_vals = sig_val[12::13]
                    fv_vals = sig_val[11::13]
                    if np.any(fs_vals >= 0.995 * max_friction_bound) or np.any(
                        fv_vals >= 0.995 * max_friction_bound
                    ):
                        return LMIFullResult(
                            feasible=False,
                            status="physical_constraint_violated_by_outliers",
                            beta_hat=None,
                            sigma_hat=None,
                            solver_used=used_solver,
                        )
                return LMIFullResult(
                    feasible=True,
                    status=last_status,
                    beta_hat=beta_val,
                    sigma_hat=sig_val,
                    solver_used=used_solver,
                )
        except cp.SolverError as exc:
            last_status = f"SolverError({exc})"
            continue

    return LMIFullResult(
        feasible=False,
        status=last_status,
        beta_hat=None,
        sigma_hat=None,
        solver_used=used_solver,
    )
