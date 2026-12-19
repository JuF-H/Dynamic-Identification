"""Dynamic Parameter Identification Methods (Section III & Section IV):
1. LS (Ordinary Least Squares, Eq. 8-9)
2. FBPE-OLS (Feasible Base Parameter Estimation with OLS via LMI-SDP, Eq. 11-12)
3. IHLS (Iterative Hybrid Least Square two-loop algorithm with inter-joint covariance weighting,
   LMI-SDP physical feasibility, and Stribeck friction substitution, Algorithm 1, Eq. 13-26)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from .robots import RobotConfig
from .base_parameters import BaseParameterStructure
from .lmi_sdp import solve_lmi_sdp, apply_block_weight
from .stribeck import fit_stribeck_all_joints, evaluate_stribeck_all


def symmetric_matrix_powers(c_mat: np.ndarray, reg: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric matrix square root C^{1/2} and inverse square root C^{-1/2}
    via eigendecomposition of symmetric positive-definite covariance matrix C in R^{n x n}.
    """
    c_sym = 0.5 * (c_mat + c_mat.T)
    eigvals, eigvecs = np.linalg.eigh(c_sym)
    eigvals_clamped = np.maximum(eigvals, reg)
    c_sqrt = (eigvecs * np.sqrt(eigvals_clamped)) @ eigvecs.T
    c_inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals_clamped))) @ eigvecs.T
    return 0.5 * (c_sqrt + c_sqrt.T), 0.5 * (c_inv_sqrt + c_inv_sqrt.T)


def compute_error_covariance(r_mat: np.ndarray) -> np.ndarray:
    """Compute n x n inter-joint covariance matrix C = cov(R) (Eq. 14) for R in R^{m x n}."""
    c = np.cov(r_mat, rowvar=False, ddof=1)
    return np.atleast_2d(0.5 * (c + c.T))


def update_ihls_covariance(c_prev: np.ndarray, r_weighted: np.ndarray) -> Tuple[np.ndarray, float]:
    """Update covariance matrix in IHLS inner loop according to Eq. (24)-(25):
        C_j = C_{j-1}^{1/2} @ cov(R_j) @ C_{j-1}^{1/2}
        delta_C = norm(C_j - C_{j-1}) / norm(C_{j-1})
    where R_j in R^{m x n} is the reshaped weighted residual epsilon_j = W_{j-1} Gamma - W_{j-1} Phi_b beta_b.
    """
    c_prev_sqrt, _ = symmetric_matrix_powers(c_prev)
    cov_rj = compute_error_covariance(r_weighted)
    c_new = c_prev_sqrt @ cov_rj @ c_prev_sqrt
    c_new = 0.5 * (c_new + c_new.T)
    denom = max(1e-12, float(np.linalg.norm(c_prev, ord=2)))
    delta_c = float(np.linalg.norm(c_new - c_prev, ord=2)) / denom
    return c_new, delta_c


@dataclass
class IdentificationModel:
    method: str                          # 'LS', 'FBPE-OLS', or 'IHLS'
    friction_mode: str                   # 'linear' or 'stribeck'
    beta_b: np.ndarray                   # shape (n_ib + 3*n,)
    beta_ib: np.ndarray                  # shape (n_ib,)
    beta_f: np.ndarray                   # shape (3*n,): [Fc, Fv, B] (linear) or [Fc, Fv, Fd] (stribeck)
    gamma_s: Optional[np.ndarray] = None # shape (n,) for IHLS
    beta_is: Optional[np.ndarray] = None # shape (11*n,) underlying feasible standard parameters (FBPE-OLS / IHLS)
    cov_matrix: Optional[np.ndarray] = None
    history: Dict[str, List] = field(default_factory=dict)

    def predict_inertial_torque(
        self,
        robot: RobotConfig,
        base_struct: BaseParameterStructure,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """Predict rigid-body inertial/Coriolis/gravity torque Gamma_ib of shape (M, n)."""
        phi_ib = base_struct.compute_inertial_base_regressor(robot, q, dq, ddq)
        return np.einsum("mip,p->mi", phi_ib, self.beta_ib)

    def predict_friction_torque(self, dq: np.ndarray) -> np.ndarray:
        """Predict parametric joint friction torque F_r of shape (M, n) (Eq. 2 or Eq. 18/19)."""
        dq_arr = np.atleast_2d(np.asarray(dq, dtype=float))
        n = dq_arr.shape[1]
        fc = self.beta_f[:n]
        fv = self.beta_f[n : 2 * n]
        third = self.beta_f[2 * n : 3 * n]
        if self.friction_mode == "linear":
            return np.sign(dq_arr) * fc + dq_arr * fv + third
        elif self.friction_mode == "stribeck":
            assert self.gamma_s is not None
            return evaluate_stribeck_all(dq_arr, fc=fc, fv=fv, fd=third, gamma_s=self.gamma_s)
        else:
            raise ValueError(f"Unknown friction_mode: {self.friction_mode}")

    def predict_torque(
        self,
        robot: RobotConfig,
        base_struct: BaseParameterStructure,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """Predict total joint torque tau_hat = Gamma_ib + F_r of shape (M, n) (Eq. 27)."""
        return self.predict_inertial_torque(robot, base_struct, q, dq, ddq) + self.predict_friction_torque(dq)

    def compute_friction_residual(
        self,
        robot: RobotConfig,
        base_struct: BaseParameterStructure,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        tau_meas: np.ndarray,
    ) -> np.ndarray:
        """Compute friction residual torque Gamma_rest = Gamma - Phi_b [beta_ib^T, 0^T]^T (Eq. 21) of shape (M, n)."""
        tau_ib = self.predict_inertial_torque(robot, base_struct, q, dq, ddq)
        return np.asarray(tau_meas, dtype=float) - tau_ib


def identify_ls(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    tau_meas: np.ndarray,
) -> IdentificationModel:
    """Standard Least Squares (LS) identification with linear Coulomb-viscous-offset friction (Eq. 8-9)."""
    phi_b_3d = base_struct.compute_full_base_regressor(robot, q, dq, ddq, friction_mode="linear")
    m, n, n_b = phi_b_3d.shape
    phi_2d = phi_b_3d.reshape(m * n, n_b)
    gamma_1d = np.asarray(tau_meas, dtype=float).reshape(m * n)

    beta_b, _, _, _ = np.linalg.lstsq(phi_2d, gamma_1d, rcond=None)
    n_ib = base_struct.n_ib

    res_2d = (gamma_1d - phi_2d @ beta_b).reshape(m, n)
    c0 = compute_error_covariance(res_2d)

    return IdentificationModel(
        method="LS",
        friction_mode="linear",
        beta_b=beta_b,
        beta_ib=beta_b[:n_ib].copy(),
        beta_f=beta_b[n_ib:].copy(),
        gamma_s=None,
        beta_is=None,
        cov_matrix=c0,
    )


def identify_fbpe_ols(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    tau_meas: np.ndarray,
    eps_sdp: float = 1e-5,
) -> IdentificationModel:
    """Feasible Base Parameter Estimation with OLS (FBPE-OLS, Sousa & Cortesao 2014, Eq. 11-12)."""
    phi_b_3d = base_struct.compute_full_base_regressor(robot, q, dq, ddq, friction_mode="linear")
    beta_b, beta_is = solve_lmi_sdp(
        base_struct=base_struct,
        phi_b_3d=phi_b_3d,
        tau_2d=np.asarray(tau_meas, dtype=float),
        c_inv_sqrt=None,
        eps_sdp=eps_sdp,
    )
    n_ib = base_struct.n_ib
    return IdentificationModel(
        method="FBPE-OLS",
        friction_mode="linear",
        beta_b=beta_b,
        beta_ib=beta_b[:n_ib].copy(),
        beta_f=beta_b[n_ib:].copy(),
        gamma_s=None,
        beta_is=beta_is,
    )


def identify_ihls(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    tau_meas: np.ndarray,
    tol_c: float = 0.001,
    tol_gamma: float = 0.001,
    i_max_iter: int = 12,
    j_max_iter: int = 15,
    eps_sdp: float = 1e-5,
    stribeck_method: str = "SLSQP",
) -> IdentificationModel:
    """Iterative Hybrid Least Square (IHLS) two-loop identification (Algorithm 1, Section IV-C).

    Fast initialization (Section IV-C end):
      1. Solve analytic LS (Eq. 9) to get initial beta_b^(0).
      2. Compute initial error matrix R_0 and covariance C_0 = cov(R_0) (Eq. 10, 14) -> W_0 (Eq. 15).
      3. Set beta_f = 0 to compute Gamma_rest^(0) (Eq. 21) and solve Stribeck nonlinear fit (Eq. 22)
         to obtain initial Stribeck parameters (Fc0, Fd0, B0, gamma_s0).
      4. Build Stribeck regressor Phi_b(gamma_s0) and enter Algorithm 1 outer/inner loops.
    """
    tau_arr = np.asarray(tau_meas, dtype=float)
    m, n = tau_arr.shape
    n_ib = base_struct.n_ib

    # Precompute inertial base regressor Phi_ib once! Only the 3*n friction columns change across outer loops!
    phi_ib_3d = base_struct.compute_inertial_base_regressor(robot, q, dq, ddq)
    from .kinematics_dynamics import compute_friction_regressor

    # --- Fast Initialization via LS (Section IV-C) ---
    ls_init = identify_ls(robot, base_struct, q, dq, ddq, tau_arr)
    c_curr = ls_init.cov_matrix.copy()
    _, c_inv_sqrt = symmetric_matrix_powers(c_curr)

    gamma_rest_0 = tau_arr - np.einsum("mip,p->mi", phi_ib_3d, ls_init.beta_ib)
    strib_0 = fit_stribeck_all_joints(dq, gamma_rest_0, include_bias=False, method=stribeck_method)
    gamma_s_curr = strib_0.gamma_s.copy()

    history: Dict[str, List] = {
        "inner_delta_c": [],
        "outer_delta_gamma": [],
        "gamma_s": [gamma_s_curr.copy()],
    }

    beta_b_curr = None
    beta_is_curr = None

    for outer_i in range(1, i_max_iter + 1):
        phi_f_3d = compute_friction_regressor(dq, mode="stribeck", gamma_s=gamma_s_curr)
        phi_b_3d = np.concatenate([phi_ib_3d, phi_f_3d], axis=2)

        inner_deltas = []
        for inner_j in range(1, j_max_iter + 1):
            # Step 1: Solve weighted LMI-SDP optimal problem (17)
            beta_b_curr, beta_is_curr = solve_lmi_sdp(
                base_struct=base_struct,
                phi_b_3d=phi_b_3d,
                tau_2d=tau_arr,
                c_inv_sqrt=c_inv_sqrt,
                eps_sdp=eps_sdp,
            )

            # Step 2: Compute weighted error vector epsilon_j = W_{j-1} Gamma - W_{j-1} Phi_b beta_b (Eq. 23)
            w_phi, w_gamma = apply_block_weight(phi_b_3d, tau_arr, c_inv_sqrt=c_inv_sqrt)
            eps_j = w_gamma - w_phi @ beta_b_curr
            r_j = eps_j.reshape(m, n)

            # Step 3: Update covariance matrix C_j = C_{j-1}^{1/2} cov(R_j) C_{j-1}^{1/2} (Eq. 24-25)
            c_next, delta_c = update_ihls_covariance(c_curr, r_j)
            inner_deltas.append(delta_c)
            c_curr = c_next
            _, c_inv_sqrt = symmetric_matrix_powers(c_curr)

            if delta_c < tol_c:
                break

        history["inner_delta_c"].append(inner_deltas)

        # Outer loop: compute friction residual torque Gamma_rest (Eq. 21) by setting beta_f = 0
        beta_ib_curr = beta_b_curr[:n_ib]
        gamma_rest_i = tau_arr - np.einsum("mip,p->mi", phi_ib_3d, beta_ib_curr)

        # Solve nonlinear Stribeck fitting (Eq. 22) for each joint
        strib_i = fit_stribeck_all_joints(
            dq,
            gamma_rest_i,
            include_bias=False,
            prev_gamma=gamma_s_curr,
            method=stribeck_method,
        )
        gamma_s_new = strib_i.gamma_s

        denom_g = max(1e-12, float(np.linalg.norm(gamma_s_curr, ord=2)))
        delta_gamma = float(np.linalg.norm(gamma_s_new - gamma_s_curr, ord=2)) / denom_g
        history["outer_delta_gamma"].append(delta_gamma)
        history["gamma_s"].append(gamma_s_new.copy())

        gamma_s_curr = gamma_s_new
        if delta_gamma < tol_gamma:
            # Perform one final SDP solve with converged gamma_s_curr so beta_b exactly matches gamma_s_curr
            phi_f_final = compute_friction_regressor(dq, mode="stribeck", gamma_s=gamma_s_curr)
            phi_b_final = np.concatenate([phi_ib_3d, phi_f_final], axis=2)
            beta_b_curr, beta_is_curr = solve_lmi_sdp(
                base_struct=base_struct,
                phi_b_3d=phi_b_final,
                tau_2d=tau_arr,
                c_inv_sqrt=c_inv_sqrt,
                eps_sdp=eps_sdp,
            )
            break

    return IdentificationModel(
        method="IHLS",
        friction_mode="stribeck",
        beta_b=beta_b_curr,
        beta_ib=beta_b_curr[:n_ib].copy(),
        beta_f=beta_b_curr[n_ib:].copy(),
        gamma_s=gamma_s_curr.copy(),
        beta_is=beta_is_curr,
        cov_matrix=c_curr,
        history=history,
    )
