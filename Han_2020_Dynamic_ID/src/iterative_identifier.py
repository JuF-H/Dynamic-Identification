"""Three-Loop Nested Iterative Dynamic Model Identifier (Section III & Section IV-D).

Supports all 4 experimental methods from Han et al. (2020) plus the fast engineering mode:
    - Method 1: Linear friction (alpha = 1 fixed) + T-class weight (thresh=3.0) + Analytic LS (Eq. 24)
    - Method 2: Nonlinear friction (Eq. 30-31)    + T-class weight (thresh=3.0) + Analytic LS (Eq. 24)
    - Method 3: Nonlinear friction (Eq. 30-31)    + Huber weight (H=1.345)      + Analytic LS (Eq. 24)
    - Method 4: Nonlinear friction (Eq. 30-31)    + T-class weight (thresh=3.0) + LMI-SDP (Eq. 23)
    - Method 2_BPFC: Method 2 fast analytic iterations + final-step LMI/BPFC physical feasibility correction

Stopping criteria strictly follow Table VII footnotes 3*, 4*, 5*:
    - Inner loop L1:  max(abs(Omega_new - Omega_old)) <= 1e-7
    - Middle loop L2: max(abs(W_new - W_old))         <= 1e-5
    - Outer loop L3:  max(abs(alpha_new - alpha_old)) <= 1e-3
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from .dynamics_regressor import (
    N_BASE_INERTIAL,
    N_BASE_TOTAL,
    N_LINKS,
    check_physical_feasibility_standard,
    compute_friction_regressor,
    compute_standard_inertial_regressor,
    G_INV_B,
)
from .friction_model import (
    estimate_friction_from_inertial_subtraction,
    update_all_joints_alpha,
)
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification
from .lmi_sdp_solver import PhysicalFeasibilitySDPSolver
from .trajectory_opt import compute_omega_sqrt_and_inv_sqrt
from .weight_functions import update_weights_monotonic


@dataclass
class IdentificationConfig:
    """Configuration for a specific identification method combination."""

    method_name: str = "Method 2"
    nonlinear_friction: bool = True         # False -> Method 1 (alpha fixed to 1)
    weight_type: str = "t_class"            # 't_class' or 'huber'
    t_threshold: float = 3.0                # Fig. 1 threshold = 3
    huber_h: float = 1.345                  # Section IV-D footnote 2: H = 1.345
    use_lmi_every_step: bool = False        # True -> Method 4
    apply_final_bpfc: bool = False          # True -> Method 2 + Final LMI/BPFC acceleration

    # Stopping tolerances from Table VII
    tol_l1_omega: float = 1e-7
    tol_l2_weight: float = 1e-5
    tol_l3_alpha: float = 1e-3

    max_iter_l1: int = 80
    max_iter_l2: int = 80
    max_iter_l3: int = 40

    # Record detailed intermediate snapshots in first L3 pass (for Figs. 8, 9, 10)
    record_diagnostics: bool = True


@dataclass
class IdentificationResult:
    """Complete output of an identification run."""

    method_name: str
    pi: np.ndarray                          # (58,) identified base parameters
    sigma_pi: np.ndarray                    # (58,) standard deviation sqrt(var_pi) (Eq. 25)
    alpha: np.ndarray                       # (6,) final friction power exponents
    omega: np.ndarray                       # (6, 6) final error covariance matrix
    weights: np.ndarray                     # (6*M,) final IRLS weight vector W

    # Physical feasibility fields (populated for Method 4 and Method 2+BPFC; checked via SDP projection otherwise)
    pi_s: np.ndarray | None = None
    pi_d: np.ndarray | None = None
    feasibility_report: dict[str, object] = field(default_factory=dict)

    # Iteration counters & wall-clock timing (Table VII)
    elapsed_sec: float = 0.0
    total_iters_l1: int = 0
    total_iters_l2: int = 0
    total_iters_l3: int = 0

    # Convergence trajectories & diagnostic snapshots for plotting Figs. 8, 9, 10, 11, 12
    l1_first_cond_omega_history: list[float] = field(default_factory=list)
    l2_first_sum_w_history: list[float] = field(default_factory=list)
    l3_end_sum_w_history: list[float] = field(default_factory=list)
    alpha_history: list[np.ndarray] = field(default_factory=list)
    l2_first_snapshots: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    final_friction_fits: list[dict[str, float]] = field(default_factory=list)
    final_F_est: np.ndarray | None = None


def get_preset_config(method_key: str, record_diagnostics: bool = True) -> IdentificationConfig:
    """Factory for Method 1, Method 2, Method 3, Method 4, and Method 2+BPFC."""
    key = method_key.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("method_1", "m1", "1"):
        return IdentificationConfig(
            method_name="Method 1",
            nonlinear_friction=False,
            weight_type="t_class",
            use_lmi_every_step=False,
            record_diagnostics=record_diagnostics,
        )
    if key in ("method_2", "m2", "2"):
        return IdentificationConfig(
            method_name="Method 2",
            nonlinear_friction=True,
            weight_type="t_class",
            use_lmi_every_step=False,
            record_diagnostics=record_diagnostics,
        )
    if key in ("method_3", "m3", "3"):
        return IdentificationConfig(
            method_name="Method 3",
            nonlinear_friction=True,
            weight_type="huber",
            use_lmi_every_step=False,
            record_diagnostics=record_diagnostics,
        )
    if key in ("method_4", "m4", "4"):
        return IdentificationConfig(
            method_name="Method 4",
            nonlinear_friction=True,
            weight_type="t_class",
            use_lmi_every_step=True,
            record_diagnostics=record_diagnostics,
        )
    if key in ("method_2_bpfc", "m2_bpfc", "bpfc"):
        return IdentificationConfig(
            method_name="Method 2 + BPFC",
            nonlinear_friction=True,
            weight_type="t_class",
            use_lmi_every_step=False,
            apply_final_bpfc=True,
            record_diagnostics=record_diagnostics,
        )
    raise ValueError(f"Unknown method_key: {method_key!r}")


class IterativeDynamicIdentifier:
    """Unified implementation of the 3-loop iterative identification framework (Fig. 5)."""

    def __init__(
        self,
        config: IdentificationConfig,
        spec: FoxbotSpecification = FOXBOT_SPEC,
        sdp_solver: PhysicalFeasibilitySDPSolver | None = None,
    ) -> None:
        self.config = config
        self.spec = spec
        if config.use_lmi_every_step or config.apply_final_bpfc:
            self.sdp_solver = sdp_solver if sdp_solver is not None else PhysicalFeasibilitySDPSolver()
        else:
            self.sdp_solver = sdp_solver

    @staticmethod
    def _whiten_observation(
        Y_3d: np.ndarray,
        tau_2d: np.ndarray,
        omega_inv_half: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply left-multiplication by Omega^{-1/2} across all M samples (Eq. 18-20) via fast BLAS GEMM."""
        m = Y_3d.shape[0]
        # Equivalent to einsum('ij,mjp->mip', omega_inv_half, Y_3d) via single BLAS dgemm:
        # Y_3d transposed to (6, m*58) -> omega_inv_half @ (6, m*58) -> (6, m, 58) -> transpose(1, 0, 2)
        Y_perm = np.transpose(Y_3d, (1, 0, 2)).reshape(N_LINKS, m * N_BASE_TOTAL)
        Y_star_perm = (omega_inv_half @ Y_perm).reshape(N_LINKS, m, N_BASE_TOTAL)
        Y_star = np.transpose(Y_star_perm, (1, 0, 2)).reshape(m * N_LINKS, N_BASE_TOTAL)
        tau_star = (tau_2d @ omega_inv_half.T).reshape(m * N_LINKS)
        return Y_star, tau_star

    @staticmethod
    def _solve_analytic_ls(Y_hash: np.ndarray, T_hash: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Solve unconstrained weighted/normalized LS Eq. (24) and variance Eq. (25) via normal equations."""
        # Gram matrix G = Y_#^T Y_# is only 58 x 58 (10x faster than 30,000 x 58 QR decomposition!)
        gram = Y_hash.T @ Y_hash
        rhs = Y_hash.T @ T_hash
        try:
            L = np.linalg.cholesky(gram)
            y_tmp = np.linalg.solve(L, rhs)
            pi = np.linalg.solve(L.T, y_tmp)
            L_inv = np.linalg.inv(L)
            var_pi = np.sum(L_inv**2, axis=0)
        except np.linalg.LinAlgError:
            gram_inv = np.linalg.pinv(gram)
            pi = gram_inv @ rhs
            var_pi = np.diag(gram_inv)
        return pi, var_pi

    def identify(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        tau: np.ndarray,
    ) -> IdentificationResult:
        """Execute the 3-loop identification algorithm shown in Fig. 5.

        Args:
            q, dq, ddq, tau: Motion & measured joint torque arrays of shape (M, 6).

        Returns:
            IdentificationResult containing identified parameters, statistics, timing, and histories.
        """
        t_start = time.perf_counter()

        q_arr = np.asarray(q, dtype=np.float64)
        dq_arr = np.asarray(dq, dtype=np.float64)
        ddq_arr = np.asarray(ddq, dtype=np.float64)
        tau_arr = np.asarray(tau, dtype=np.float64)
        m, n = q_arr.shape
        assert n == N_LINKS
        mn = m * n
        dof_denom = float(m - N_BASE_TOTAL)
        assert dof_denom > 0, "Number of samples m must exceed p = 58."

        T_obs = tau_arr.reshape(mn)

        # Precompute inertial part of Y once! Only the 18 friction columns depend on alpha!
        W_s = compute_standard_inertial_regressor(q_arr, dq_arr, ddq_arr, self.spec)
        Y_inertial_3d = np.einsum("mjp,pb->mjb", W_s, G_INV_B)  # (M, 6, 40)

        # Initialize alpha = [1, 1, 1, 1, 1, 1]^T
        alpha = np.ones(n, dtype=np.float64)
        alpha_history: list[np.ndarray] = [alpha.copy()]

        l1_first_cond_omega: list[float] = []
        l2_first_sum_w: list[float] = []
        l3_end_sum_w: list[float] = []
        l2_first_snapshots: dict[int, dict[str, np.ndarray]] = {}

        total_l1 = 0
        total_l2 = 0
        total_l3 = 0

        pi_curr = np.zeros(N_BASE_TOTAL, dtype=np.float64)
        var_pi_curr = np.zeros(N_BASE_TOTAL, dtype=np.float64)
        pi_s_curr: np.ndarray | None = None
        pi_d_curr: np.ndarray | None = None
        omega_curr = np.eye(n, dtype=np.float64)
        W_curr = np.ones(mn, dtype=np.float64)
        final_fric_fits: list[dict[str, float]] = []
        F_est_batch: np.ndarray | None = None

        cfg = self.config

        # ===================== OUTER LOOP L3 (Friction exponent alpha) =====================
        l3_step = 0
        while True:
            # Initialize W to ones every time alpha gets updated (Fig. 5 & Section III-E)
            W_curr = np.ones(mn, dtype=np.float64)

            # Calculate Y(alpha) (M, 6, 58) and stacked Y_obs (6M, 58)
            Y_fric_3d = compute_friction_regressor(dq_arr, alpha=alpha)
            Y_3d = np.concatenate([Y_inertial_3d, Y_fric_3d], axis=2)
            Y_obs = Y_3d.reshape(mn, N_BASE_TOTAL)

            # ===================== MIDDLE LOOP L2 (IRLS weight W) =====================
            l2_step = 0
            while True:
                l2_step += 1
                total_l2 += 1
                if l3_step == 0:
                    l2_first_sum_w.append(float(np.sum(W_curr)))

                # Initialize Omega = I_6 at start of L2 step (Fig. 5)
                omega_curr = np.eye(n, dtype=np.float64)

                # ===================== INNER LOOP L1 (Covariance Omega) =====================
                l1_step = 0
                while True:
                    l1_step += 1
                    total_l1 += 1

                    om_half, om_inv_half = compute_omega_sqrt_and_inv_sqrt(omega_curr)

                    # Eq. (18)-(20): Calculate Y* and T*
                    Y_star, T_star = self._whiten_observation(Y_3d, tau_arr, om_inv_half)

                    # Eq. (21)-(22): Calculate Y^# and T^#
                    Y_hash = Y_star * W_curr[:, None]
                    T_hash = T_star * W_curr

                    # Obtain pi by solving Eq. (23) [SDP] or Eq. (24) [Analytic LS]
                    if cfg.use_lmi_every_step:
                        assert self.sdp_solver is not None
                        R_qr, z_qr = self.sdp_solver.qr_compress(Y_hash, T_hash)
                        sdp_out = self.sdp_solver.solve_from_qr(R_qr, z_qr)
                        pi_curr = sdp_out["pi"]
                        pi_s_curr = sdp_out["pi_s"]
                        pi_d_curr = sdp_out["pi_d"]
                        R_inv = np.linalg.inv(R_qr)
                        var_pi_curr = np.sum(R_inv**2, axis=1)
                    else:
                        pi_curr, var_pi_curr = self._solve_analytic_ls(Y_hash, T_hash)

                    # Eq. (26): Calculate R^# and reshaped E^# (n x m)
                    R_hash = T_hash - Y_hash @ pi_curr
                    # T_hash is sample-major [t=0 (j=1..6), t=1 (j=1..6), ...], so reshape(m, n).T gives (n, m)!
                    E_hash = R_hash.reshape(m, n).T

                    # Eq. (27): Update Omega
                    omega_new = (om_half @ (E_hash @ E_hash.T) @ om_half) / dof_denom
                    # Enforce exact symmetry
                    omega_new = 0.5 * (omega_new + omega_new.T)

                    if l3_step == 0 and l2_step == 1:
                        l1_first_cond_omega.append(float(np.linalg.cond(omega_new)))

                    diff_omega = float(np.max(np.abs(omega_new - omega_curr)))
                    omega_curr = omega_new

                    if diff_omega <= cfg.tol_l1_omega or l1_step >= cfg.max_iter_l1:
                        break
                # ===================== END INNER LOOP L1 =====================

                # Eq. (11): Unweighted residual R and reshaped E (n x m) for residual analysis
                R_unweighted = T_obs - Y_obs @ pi_curr
                E_unweighted = R_unweighted.reshape(m, n).T

                if cfg.record_diagnostics and l3_step == 0 and (
                    l2_step in (1, 5, 10) or l2_step <= 20
                ):
                    # Store lightweight diagnostic snapshot for Figs. 9 & 10
                    l2_first_snapshots[l2_step] = {
                        "E_hash": E_hash.copy(),
                        "E_unweighted": E_unweighted.copy(),
                        "W": W_curr.copy(),
                    }

                # Eq. (28): Update W_new = Min(W_old, Psi(R^#)) strictly using normalized weighted residual R^#
                W_new = update_weights_monotonic(
                    W_curr,
                    R_hash,
                    weight_type=cfg.weight_type,
                    t_threshold=cfg.t_threshold,
                    huber_h=cfg.huber_h,
                )

                diff_w = float(np.max(np.abs(W_new - W_curr)))
                W_curr = W_new

                if diff_w <= cfg.tol_l2_weight or l2_step >= cfg.max_iter_l2:
                    if cfg.record_diagnostics and l3_step == 0:
                        l2_first_snapshots[-1] = {
                            "iter": np.array([l2_step]),
                            "E_hash": E_hash.copy(),
                            "E_unweighted": E_unweighted.copy(),
                            "W": W_curr.copy(),
                        }
                    break
            # ===================== END MIDDLE LOOP L2 =====================

            l3_end_sum_w.append(float(np.sum(W_curr)))

            # Estimate pure joint friction by Eq. (29)
            F_est_batch = estimate_friction_from_inertial_subtraction(
                Y_obs, T_obs, pi_curr, n_dof=n
            )

            if not cfg.nonlinear_friction:
                # Method 1: linear friction model, no L3 loop executed (Table VII: L3 iters = 1)
                total_l3 = 1
                break

            l3_step += 1
            total_l3 = l3_step

            # Update alpha by solving Eq. (31) via interior-point method
            pi_f_curr = pi_curr[N_BASE_INERTIAL:]
            alpha_new, final_fric_fits = update_all_joints_alpha(
                dq_batch=dq_arr,
                F_est_batch=F_est_batch,
                alpha_old=alpha,
                pi_f_current=pi_f_curr,
                W_weights_flat=W_curr,
                use_inlier_weights=True,
            )
            alpha_history.append(alpha_new.copy())

            diff_alpha = float(np.max(np.abs(alpha_new - alpha)))
            alpha = alpha_new

            if diff_alpha <= cfg.tol_l3_alpha or l3_step >= cfg.max_iter_l3:
                # Final re-evaluation of Y(alpha), L2, and L1 with the converged alpha
                Y_fric_3d = compute_friction_regressor(dq_arr, alpha=alpha)
                Y_3d = np.concatenate([Y_inertial_3d, Y_fric_3d], axis=2)
                Y_obs = Y_3d.reshape(mn, N_BASE_TOTAL)

                W_curr = np.ones(mn, dtype=np.float64)
                l2_fin = 0
                while True:
                    l2_fin += 1
                    total_l2 += 1
                    omega_curr = np.eye(n, dtype=np.float64)
                    l1_fin = 0
                    while True:
                        l1_fin += 1
                        total_l1 += 1
                        om_half, om_inv_half = compute_omega_sqrt_and_inv_sqrt(omega_curr)
                        Y_star, T_star = self._whiten_observation(Y_3d, tau_arr, om_inv_half)
                        Y_hash = Y_star * W_curr[:, None]
                        T_hash = T_star * W_curr
                        if cfg.use_lmi_every_step:
                            assert self.sdp_solver is not None
                            R_qr, z_qr = self.sdp_solver.qr_compress(Y_hash, T_hash)
                            sdp_out = self.sdp_solver.solve_from_qr(R_qr, z_qr)
                            pi_curr = sdp_out["pi"]
                            pi_s_curr = sdp_out["pi_s"]
                            pi_d_curr = sdp_out["pi_d"]
                            R_inv = np.linalg.inv(R_qr)
                            var_pi_curr = np.sum(R_inv**2, axis=1)
                        else:
                            pi_curr, var_pi_curr = self._solve_analytic_ls(Y_hash, T_hash)
                        R_hash = T_hash - Y_hash @ pi_curr
                        E_hash = R_hash.reshape(m, n).T
                        omega_new = (om_half @ (E_hash @ E_hash.T) @ om_half) / dof_denom
                        omega_new = 0.5 * (omega_new + omega_new.T)
                        if float(np.max(np.abs(omega_new - omega_curr))) <= cfg.tol_l1_omega or l1_fin >= cfg.max_iter_l1:
                            omega_curr = omega_new
                            break
                        omega_curr = omega_new

                    W_new = update_weights_monotonic(
                        W_curr, R_hash, cfg.weight_type, cfg.t_threshold, cfg.huber_h
                    )
                    if float(np.max(np.abs(W_new - W_curr))) <= cfg.tol_l2_weight or l2_fin >= cfg.max_iter_l2:
                        W_curr = W_new
                        break
                    W_curr = W_new

                l3_end_sum_w.append(float(np.sum(W_curr)))
                F_est_batch = estimate_friction_from_inertial_subtraction(
                    Y_obs, T_obs, pi_curr, n_dof=n
                )
                break
        # ===================== END OUTER LOOP L3 =====================

        # Optional Engineering Acceleration Mode: Final-Step BPFC / LMI SDP Correction
        if cfg.apply_final_bpfc and not cfg.use_lmi_every_step:
            assert self.sdp_solver is not None
            _, om_inv_half = compute_omega_sqrt_and_inv_sqrt(omega_curr)
            Y_star, T_star = self._whiten_observation(Y_3d, tau_arr, om_inv_half)
            Y_hash = Y_star * W_curr[:, None]
            T_hash = T_star * W_curr
            R_qr, _ = self.sdp_solver.qr_compress(Y_hash, T_hash)
            bpfc_out = self.sdp_solver.solve_bpfc(pi_curr, R_qr)
            pi_curr = bpfc_out["pi"]
            pi_s_curr = bpfc_out["pi_s"]
            pi_d_curr = bpfc_out["pi_d"]
            R_inv = np.linalg.inv(R_qr)
            var_pi_curr = np.sum(R_inv**2, axis=1)

        elapsed = time.perf_counter() - t_start

        # Evaluate physical feasibility report if pi_s is available
        feas_report: dict[str, object] = {}
        if pi_s_curr is not None:
            feas_report = check_physical_feasibility_standard(
                pi_s_curr, pi_curr[N_BASE_INERTIAL:], tol=0.0
            )

        return IdentificationResult(
            method_name=cfg.method_name,
            pi=pi_curr,
            sigma_pi=np.sqrt(np.maximum(var_pi_curr, 0.0)),
            alpha=alpha.copy(),
            omega=omega_curr,
            weights=W_curr,
            pi_s=pi_s_curr,
            pi_d=pi_d_curr,
            feasibility_report=feas_report,
            elapsed_sec=elapsed,
            total_iters_l1=total_l1,
            total_iters_l2=total_l2,
            total_iters_l3=total_l3,
            l1_first_cond_omega_history=l1_first_cond_omega,
            l2_first_sum_w_history=l2_first_sum_w,
            l3_end_sum_w_history=l3_end_sum_w,
            alpha_history=alpha_history,
            l2_first_snapshots=l2_first_snapshots,
            final_friction_fits=final_fric_fits,
            final_F_est=F_est_batch,
        )
