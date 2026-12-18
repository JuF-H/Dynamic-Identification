"""
Incremental Sparse Spectrum Gaussian Process Regression (I-SSGPR, Gijsberts & Metta 2013 [15])
with Givens-rotation Rank-1 Cholesky updates and Robust-Scale Limited Unmodeled Dynamics
Compensation (ComRSIH, Algorithm 1 & Section V of Huang et al., 2022).
"""

from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import solve_triangular


def cholesky_rank1_update_inplace(R: np.ndarray, x: np.ndarray) -> None:
    """
    In-place Givens-rotation Rank-1 update of an upper-triangular Cholesky factor R (M x M)
    such that R_new^T @ R_new = R_old^T @ R_old + x @ x^T in O(M^2) time without matrix inversion
    (Paper Section VI.D Remark 4).
    """
    M = R.shape[0]
    v = x.astype(float, copy=True)
    for k in range(M):
        v_k = v[k]
        if abs(v_k) <= 1e-18:
            continue
        r_kk = R[k, k]
        r_new = float(np.hypot(r_kk, v_k))
        c = r_kk / r_new
        s = v_k / r_new
        R[k, k] = r_new
        if k + 1 < M:
            r_tail = R[k, k + 1 :].copy()
            v_tail = v[k + 1 :]
            R[k, k + 1 :] = c * r_tail + s * v_tail
            v[k + 1 :] = -s * r_tail + c * v_tail


class IncrementalSSGPR:
    """
    Single-output Incremental Sparse Spectrum Gaussian Process Regressor (I-SSGPR) [15].

    Approximates an ARD Squared-Exponential GP kernel:
        k(x, x') = sigma_f^2 * exp( -0.5 * sum_j ((x_j - x'_j) / ell_j)^2 )
    via 2D random Fourier features:
        phi(x) = (sigma_f / sqrt(D)) * [cos(Omega @ x); sin(Omega @ x)] in R^{2D}.
    """

    def __init__(
        self,
        input_dim: int,
        num_features: int = 60,
        sigma_f: float = 10.0,
        sigma_n: float = 1.0,
        length_scales: float | np.ndarray = 1.0,
        seed: int = 2022,
    ) -> None:
        self.input_dim = int(input_dim)
        self.D = int(num_features)
        self.M = 2 * self.D
        self.sigma_f = float(sigma_f)
        self.sigma_n = float(sigma_n)
        self.scale_factor = self.sigma_f / np.sqrt(float(self.D))

        if np.ndim(length_scales) == 0:
            ell = np.full(self.input_dim, float(length_scales), dtype=float)
        else:
            ell = np.asarray(length_scales, dtype=float).ravel()
            assert ell.size == self.input_dim

        self.length_scales = np.maximum(ell, 1e-6)
        rng = np.random.default_rng(seed)
        # Spectral frequencies Omega_{r, j} ~ N(0, ell_j^{-2})
        self.Omega = rng.normal(loc=0.0, scale=1.0, size=(self.D, self.input_dim)) / self.length_scales[None, :]

        # Upper-triangular Cholesky factor R of A = Phi^T Phi + sigma_n^2 I_{2D}
        self.R = np.eye(self.M, dtype=float) * self.sigma_n
        self.b = np.zeros(self.M, dtype=float)
        self.w = np.zeros(self.M, dtype=float)
        self.n_updates = 0

    def Reset(self) -> None:
        self.R = np.eye(self.M, dtype=float) * self.sigma_n
        self.b.fill(0.0)
        self.w.fill(0.0)
        self.n_updates = 0

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Compute 2D sparse spectrum feature vector phi(x) in R^{2D}."""
        proj = self.Omega @ np.asarray(x, dtype=float).ravel()
        return self.scale_factor * np.concatenate([np.cos(proj), np.sin(proj)])

    def update(self, x_sample: np.ndarray, y_sample: float) -> None:
        """Incrementally incorporate one observation (x_sample, y_sample) via Rank-1 Cholesky."""
        phi = self.transform(x_sample)
        cholesky_rank1_update_inplace(self.R, phi)
        self.b += phi * float(y_sample)
        # Solve R^T u = b, then R w = u in O((2D)^2)
        u = solve_triangular(self.R, self.b, trans="T", lower=False, check_finite=False)
        self.w = solve_triangular(self.R, u, trans="N", lower=False, check_finite=False)
        self.n_updates += 1

    def predict(self, x_query: np.ndarray) -> float:
        """Predict posterior mean w^T phi(x_query) in O(2D * d)."""
        if self.n_updates == 0:
            return 0.0
        phi = self.transform(x_query)
        return float(np.dot(self.w, phi))


def build_joint_ard_length_scales(
    n_dof: int,
    joint_idx: int,
    mode: str = "residual",
) -> np.ndarray:
    """
    Construct physically motivated ARD length-scales for x = [q_c(6), dq_c(6), ddq_c(6)] in R^{18}.
      - 'residual': unmodeled friction (Stribeck stiction near dq_i=0) & reducer ripple on joint_idx
                    have high sensitivity to joint_idx's own (q_i, dq_i) and moderate coupling to others.
      - 'full_dynamics': entire inverse dynamics depends globally on all joints' (q, dq, ddq).
    """
    if mode == "residual":
        ell_q = np.full(n_dof, 2.2, dtype=float)
        ell_dq = np.full(n_dof, 2.5, dtype=float)
        ell_ddq = np.full(n_dof, 10.0, dtype=float)
        ell_q[joint_idx] = 0.45
        ell_dq[joint_idx] = 0.22
        ell_ddq[joint_idx] = 3.5
    else:
        ell_q = np.full(n_dof, 1.1, dtype=float)
        ell_dq = np.full(n_dof, 1.4, dtype=float)
        ell_ddq = np.full(n_dof, 6.0, dtype=float)
        ell_q[joint_idx] = 0.85
        ell_dq[joint_idx] = 0.65
        ell_ddq[joint_idx] = 4.0
    return np.concatenate([ell_q, ell_dq, ell_ddq])


@dataclass
class ComRSIHRunResult:
    """Time-series outputs and timing statistics of Algorithm 1 (ComRSIH)."""

    tau_model: np.ndarray           # (N, n_dof) analytical EDS-RSIH torque predictions
    delta_tau_raw: np.ndarray       # (N, n_dof) raw unclipped I-SSGPR predictions
    delta_tau_limited: np.ndarray   # (N, n_dof) threshold-limited compensations Delta_tau_pre
    tau_compensated: np.ndarray     # (N, n_dof) final predicted torques tau_pre (Eq. 42)
    thresholds: np.ndarray          # (n_dof,) compensation bounds lambda_i * sigma_hat_e^i
    mean_step_time_us: float        # Average single-sample computation time (per joint, microseconds)
    analytical_step_time_us: float  # Average analytical model step time (microseconds)


def apply_compensation_limit(delta_raw: float, limit_bound: float) -> float:
    """
    Compensation limit criterion (Paper Algorithm 1, Step 4):
      Delta_tau_pre = Delta_tau_raw                        if |Delta_tau_raw| <= lambda_i * sigma_e^i
      Delta_tau_pre = sign(Delta_tau_raw) * lambda_i * sigma_e^i   otherwise
    """
    bound = max(float(limit_bound), 0.0)
    if abs(delta_raw) <= bound:
        return float(delta_raw)
    return float(np.sign(delta_raw) * bound)


def run_comrsih_online(
    W_bar_b_seq: np.ndarray,
    q_seq: np.ndarray,
    dq_seq: np.ndarray,
    ddq_seq: np.ndarray,
    tau_meas_seq: np.ndarray,
    beta_rsih: np.ndarray,
    sigma_e_joints: np.ndarray,
    lambda_factors: np.ndarray | float = 7.5,
    num_features: int = 60,
    seed: int = 2022,
) -> ComRSIHRunResult:
    """
    Execute Algorithm 1 (Unmodeled Dynamics Compensation - ComRSIH) step-by-step online
    across a trajectory sequence of length N.
    """
    N, n_dof, _ = W_bar_b_seq.shape
    X_seq = np.hstack([q_seq, dq_seq, ddq_seq])  # (N, 3 * n_dof)

    if np.ndim(lambda_factors) == 0:
        lambdas = np.full(n_dof, float(lambda_factors), dtype=float)
    else:
        lambdas = np.asarray(lambda_factors, dtype=float).ravel()

    thresholds = lambdas * np.asarray(sigma_e_joints, dtype=float).ravel()

    # Measure analytical model evaluation time per sample
    t0_ana = time.perf_counter()
    tau_model = np.einsum("njb,b->nj", W_bar_b_seq, beta_rsih)
    t_ana_us = ((time.perf_counter() - t0_ana) / max(N, 1)) * 1e6

    # Build one I-SSGPR incremental residual learner per joint
    learners: list[IncrementalSSGPR] = []
    for i in range(n_dof):
        sig_e_i = max(float(sigma_e_joints[i]), 0.05)
        ell_i = build_joint_ard_length_scales(n_dof, i, mode="residual")
        learners.append(
            IncrementalSSGPR(
                input_dim=3 * n_dof,
                num_features=num_features,
                sigma_f=max(3.5 * sig_e_i, 0.5),
                sigma_n=max(0.85 * sig_e_i, 0.05),
                length_scales=ell_i,
                seed=seed + 100 * i,
            )
        )

    delta_raw = np.zeros((N, n_dof), dtype=float)
    delta_lim = np.zeros((N, n_dof), dtype=float)
    tau_comp = np.zeros((N, n_dof), dtype=float)
    residuals = np.zeros((N, n_dof), dtype=float)

    # Step k = 0 (1-based k = 1 in Algorithm 1): Delta_tau_pre(1) = 0
    tau_comp[0, :] = tau_model[0, :]
    residuals[0, :] = tau_meas_seq[0, :] - tau_model[0, :]

    t0_online = time.perf_counter()
    for k in range(1, N):
        x_prev = X_seq[k - 1]
        x_curr = X_seq[k]
        for i in range(n_dof):
            # Line 3: Update I-SSGPR with Delta_tau^i(k - 1) and predict Delta_tau_pre^i(k)
            learners[i].update(x_prev, float(residuals[k - 1, i]))
            raw_val = learners[i].predict(x_curr)
            # Line 4: Apply robust-scale compensation limit criterion
            lim_val = apply_compensation_limit(raw_val, float(thresholds[i]))
            delta_raw[k, i] = raw_val
            delta_lim[k, i] = lim_val
            # Line 5 & Eq. (42): tau_pre^i(k) = tau_pre_model^i(k) + Delta_tau_pre^i(k)
            tau_comp[k, i] = tau_model[k, i] + lim_val
            # Line 6: Record residual Delta_tau^i(k) = tau^i(k) - tau_pre_model^i(k)
            residuals[k, i] = tau_meas_seq[k, i] - tau_model[k, i]

    elapsed_online = time.perf_counter() - t0_online
    # Single-joint single-sample I-SSGPR + limit + analytical prediction latency in microseconds
    mean_joint_step_us = (elapsed_online / max((N - 1) * n_dof, 1)) * 1e6 + (t_ana_us / n_dof)

    return ComRSIHRunResult(
        tau_model=tau_model,
        delta_tau_raw=delta_raw,
        delta_tau_limited=delta_lim,
        tau_compensated=tau_comp,
        thresholds=thresholds,
        mean_step_time_us=float(mean_joint_step_us),
        analytical_step_time_us=float(t_ana_us),
    )


def run_pure_issgpr_online(
    q_seq: np.ndarray,
    dq_seq: np.ndarray,
    ddq_seq: np.ndarray,
    tau_meas_seq: np.ndarray,
    joint_indices: list[int] | None = None,
    num_features: int = 60,
    sigma_f_per_joint: np.ndarray | None = None,
    sigma_n_per_joint: np.ndarray | None = None,
    seed: int = 3022,
) -> tuple[np.ndarray, float]:
    """
    Pure online entire-dynamics learning via I-SSGPR without analytical model or limit criterion
    (denoted as D60 and D200 in Paper Section VI.D, Fig. 10).

    Returns
    -------
    tau_pred : ndarray of shape (N, len(joint_indices))
    mean_step_time_us : float, average per-joint single-sample update + predict time in microseconds
    """
    N, n_dof = q_seq.shape
    if joint_indices is None:
        joint_indices = list(range(n_dof))
    X_seq = np.hstack([q_seq, dq_seq, ddq_seq])

    learners: list[IncrementalSSGPR] = []
    for idx_pos, j_idx in enumerate(joint_indices):
        tau_scale = float(np.std(tau_meas_seq[:, j_idx])) + 1.0
        sf = float(sigma_f_per_joint[j_idx]) if sigma_f_per_joint is not None else 1.5 * tau_scale
        sn = float(sigma_n_per_joint[j_idx]) if sigma_n_per_joint is not None else 0.08 * tau_scale
        ell = build_joint_ard_length_scales(n_dof, j_idx, mode="full_dynamics")
        learners.append(
            IncrementalSSGPR(
                input_dim=3 * n_dof,
                num_features=num_features,
                sigma_f=sf,
                sigma_n=sn,
                length_scales=ell,
                seed=seed + 100 * idx_pos,
            )
        )

    m_out = len(joint_indices)
    tau_pred = np.zeros((N, m_out), dtype=float)
    t0 = time.perf_counter()
    for k in range(1, N):
        x_prev = X_seq[k - 1]
        x_curr = X_seq[k]
        for idx_pos, j_idx in enumerate(joint_indices):
            learners[idx_pos].update(x_prev, float(tau_meas_seq[k - 1, j_idx]))
            tau_pred[k, idx_pos] = learners[idx_pos].predict(x_curr)

    elapsed = time.perf_counter() - t0
    mean_step_us = (elapsed / max((N - 1) * m_out, 1)) * 1e6
    return tau_pred, float(mean_step_us)
