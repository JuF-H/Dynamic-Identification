"""Physically feasible RBD parameter identification via LMI-SDP (Eqs. 11-18, Sousa & Cortesao 2014)."""

from __future__ import annotations

from dataclasses import dataclass
import cvxpy as cp
import numpy as np
from scipy.linalg import qr

from .kinematics import RobotDHConfig
from .rbd_regressor import BaseParameterReducer, compute_full_regressor


def build_spatial_inertia_matrix_np(delta_link10: np.ndarray) -> np.ndarray:
    """Construct the 6x6 link spatial inertia matrix D_i(delta_i) (without -eps*I) in Eq. (16).

    delta_link10 = [m, l_x, l_y, l_z, L_xx, L_xy, L_xz, L_yy, L_yz, L_zz]
    """
    m, lx, ly, lz, Lxx, Lxy, Lxz, Lyy, Lyz, Lzz = delta_link10
    return np.array(
        [
            [Lxx, Lxy, Lxz, 0.0, -lz, ly],
            [Lxy, Lyy, Lyz, lz, 0.0, -lx],
            [Lxz, Lyz, Lzz, -ly, lx, 0.0],
            [0.0, lz, -ly, m, 0.0, 0.0],
            [-lz, 0.0, lx, 0.0, m, 0.0],
            [ly, -lx, 0.0, 0.0, 0.0, m],
        ],
        dtype=np.float64,
    )


def _build_spatial_inertia_matrix_cp(delta_link10: cp.Expression) -> cp.Expression:
    """Construct symbolic CVXPY 6x6 matrix for Eq. (16)."""
    m = delta_link10[0]
    lx = delta_link10[1]
    ly = delta_link10[2]
    lz = delta_link10[3]
    Lxx = delta_link10[4]
    Lxy = delta_link10[5]
    Lxz = delta_link10[6]
    Lyy = delta_link10[7]
    Lyz = delta_link10[8]
    Lzz = delta_link10[9]

    return cp.bmat(
        [
            [Lxx, Lxy, Lxz, 0.0, -lz, ly],
            [Lxy, Lyy, Lyz, lz, 0.0, -lx],
            [Lxz, Lyz, Lzz, -ly, lx, 0.0],
            [0.0, lz, -ly, m, 0.0, 0.0],
            [-lz, 0.0, lx, 0.0, m, 0.0],
            [ly, -lx, 0.0, 0.0, 0.0, m],
        ]
    )


@dataclass
class RBDIdentificationResult:
    """Identified parameters and diagnostics for RBD parametric dynamic model (RBDPD)."""

    pi_tilde: np.ndarray  # (n_base,) minimal base parameters
    delta_full: np.ndarray  # (72,) physically feasible full parameters
    pi_ols: np.ndarray  # (n_base,) unconstrained pseudo-inverse (OLS) solution (Eq. 12)
    reducer: BaseParameterReducer
    solver_used: str
    objective_rss: float
    min_inertia_eig: float
    min_friction_coeff: float

    def predict_torque(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        dh: RobotDHConfig | None = None,
        include_friction: bool = True,
    ) -> np.ndarray:
        """Compute tau_RBD = Y_tilde @ pi_tilde (or inertial-only tau_RBD - F(dq) when include_friction=False)."""
        Y_tilde = self.reducer.compute_base_regressor(q, dq, ddq, dh=dh)
        if Y_tilde.ndim == 2:
            tau_total = Y_tilde @ self.pi_tilde
        else:
            tau_total = np.einsum("nij,j->ni", Y_tilde, self.pi_tilde)

        if include_friction:
            return tau_total

        return tau_total - self.predict_friction(dq)

    def predict_friction(self, dq: np.ndarray) -> np.ndarray:
        """Compute identified parametric friction F(dq) = k1 * sgn(dq) + k2 * dq (Eq. 2)."""
        c_idx, v_idx = self.reducer.friction_column_indices_in_full()
        k1 = self.delta_full[c_idx]
        k2 = self.delta_full[v_idx]
        dq_arr = np.asarray(dq, dtype=np.float64)
        return k1 * np.sign(dq_arr) + k2 * dq_arr


def solve_ols_pseudoinverse(Y_stacked: np.ndarray, tau_stacked: np.ndarray) -> np.ndarray:
    """Solve unconstrained pseudo-inverse problem pi_tilde = Y_tilde^+ tau (Eq. 12)."""
    pi_ols, *_ = np.linalg.lstsq(Y_stacked, tau_stacked, rcond=None)
    return pi_ols


def solve_lmi_sdp_identification(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    tau_act: np.ndarray,
    reducer: BaseParameterReducer | None = None,
    dh: RobotDHConfig | None = None,
    eps_inertia: float = 1e-4,
    eps_friction: float = 1e-4,
    reg_full_nullspace: float = 1e-8,
) -> RBDIdentificationResult:
    """Solve LMI-SDP physically feasible RBD identification (Eqs. 13-18) using CVXPY (CLARABEL / SCS).

    Applies exact thin-QR orthogonal compression on stacked Y_tilde (6M x n_b) so that
    Q(u, pi_tilde) >= 0 in Eq. (14) has size (n_b + 1) x (n_b + 1) with zero approximation error.
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()
    if reducer is None:
        reducer = BaseParameterReducer.build(dh=dh, include_friction=True)

    inc_fric = reducer.include_friction
    Y_full_3d = compute_full_regressor(q, dq, ddq, dh=dh, include_friction=inc_fric)
    Y_tilde_3d = reducer.reduce_regressor(Y_full_3d)  # (M, 6, n_b)

    n_b = reducer.n_base
    n_full = reducer.n_full
    Y_stacked = Y_tilde_3d.reshape(-1, n_b)
    tau_stacked = np.asarray(tau_act, dtype=np.float64).reshape(-1)

    pi_ols = solve_ols_pseudoinverse(Y_stacked, tau_stacked)

    # Thin QR compression: ||tau - Y_stacked @ pi||_2^2 = ||tau_1 - R_1 @ pi||_2^2 + c_perp
    Q_1, R_1 = qr(Y_stacked, mode="economic")
    tau_1 = Q_1.T @ tau_stacked
    perp_vec = tau_stacked - Q_1 @ tau_1
    c_perp = float(np.dot(perp_vec, perp_vec))

    # Scale residual inside Schur block for numerical conditioning of interior-point SDP solver
    scale = max(float(np.linalg.norm(tau_1)), 1.0)
    R_scaled = R_1 / scale
    tau_scaled = tau_1 / scale

    u_scaled = cp.Variable(nonneg=True)
    pi_var = cp.Variable(n_b)
    delta_var = cp.Variable(n_full)

    res_scaled = cp.reshape(tau_scaled - R_scaled @ pi_var, (n_b, 1), order="C")
    u_mat = cp.reshape(u_scaled, (1, 1), order="C")
    Q_block = cp.bmat(
        [
            [u_mat, res_scaled.T],
            [res_scaled, np.eye(n_b, dtype=np.float64)],
        ]
    )

    constraints: list[cp.Constraint] = [
        Q_block >> 0,
        pi_var == reducer.K_b @ delta_var,
    ]

    stride = 12 if inc_fric else 10
    eye6 = np.eye(6, dtype=np.float64)
    for i in range(6):
        offset = stride * i
        D_i = _build_spatial_inertia_matrix_cp(delta_var[offset : offset + 10]) - eps_inertia * eye6
        constraints.append(D_i >> 0)
        if inc_fric:
            # Positive Coulomb (k_i1) and viscous (k_i2) friction coefficients (Eq. 15)
            constraints.append(delta_var[offset + 10] >= eps_friction)
            constraints.append(delta_var[offset + 11] >= eps_friction)

    # Tiny regularizer on delta_var only disambiguates the unobservable nullspace of K_b
    objective = cp.Minimize(u_scaled + reg_full_nullspace * cp.sum_squares(delta_var))
    prob = cp.Problem(objective, constraints)

    solver_used = "CLARABEL"
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-7, max_iters=15000)
        solver_used = "SCS"

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or pi_var.value is None:
        prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
        solver_used = "SCS"

    if pi_var.value is None or delta_var.value is None:
        raise RuntimeError(f"LMI-SDP identification failed with status: {prob.status}")

    pi_val = np.asarray(pi_var.value, dtype=np.float64)
    delta_val = np.asarray(delta_var.value, dtype=np.float64)

    rss = float(np.sum((tau_stacked - Y_stacked @ pi_val) ** 2))
    assert abs(rss - (float(np.sum((tau_1 - R_1 @ pi_val) ** 2)) + c_perp)) < 1e-4 * max(rss, 1.0)

    min_eig = float("inf")
    min_fric = float("inf") if inc_fric else 0.0
    for i in range(6):
        offset = stride * i
        D_np = build_spatial_inertia_matrix_np(delta_val[offset : offset + 10])
        eigvals = np.linalg.eigvalsh(D_np)
        min_eig = min(min_eig, float(eigvals[0]))
        if inc_fric:
            min_fric = min(min_fric, float(delta_val[offset + 10]), float(delta_val[offset + 11]))

    return RBDIdentificationResult(
        pi_tilde=pi_val,
        delta_full=delta_val,
        pi_ols=pi_ols,
        reducer=reducer,
        solver_used=solver_used,
        objective_rss=rss,
        min_inertia_eig=min_eig,
        min_friction_coeff=min_fric,
    )
