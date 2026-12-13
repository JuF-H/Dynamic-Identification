"""Unified Benchmark Adapter for Han et al. (IEEE T-RO 2020):
Three-Loop Nested Iterative Dynamic Model Identification with Nonlinear Friction & LMI/BPFC Physical Feasibility.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = WORKSPACE_ROOT / "Robot_ID_Benchmark_Web"
for _p in (str(WORKSPACE_ROOT), str(WEB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.algorithm_base import BaseIDAlgorithm, FitSummary, PredictionResult
from core.data_models import StandardRobotDataset
from core.kinematics_common import (
    compute_generic_standard_inertial_regressor,
    numerical_qr_base_reduction,
)
from core.metrics import evaluate_predictions
from core.registry import register_algorithm
from core.robot_config import RobotConfig

from .dynamics_regressor import (
    N_BASE_INERTIAL,
    N_BASE_TOTAL,
    build_bijective_mapping_G,
    check_physical_feasibility_standard,
    compute_minimal_regressor,
    get_base_parameter_names,
)
from .friction_model import update_all_joints_alpha
from .iterative_identifier import (
    IdentificationConfig,
    IterativeDynamicIdentifier,
    get_preset_config,
)
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification
from .lmi_sdp_solver import PhysicalFeasibilitySDPSolver
from .trajectory_opt import compute_omega_sqrt_and_inv_sqrt
from .weight_functions import update_weights_monotonic


def _compute_generic_friction_regressor(dq: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Generic n-DoF nonlinear friction regressor Y_f(dq; alpha) of shape (M, n, 3*n)."""
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    m, n = dq_arr.shape
    Y_f = np.zeros((m, n, 3 * n), dtype=np.float64)
    sgn = np.sign(dq_arr)
    abs_dq = np.abs(dq_arr)
    for j in range(n):
        if alpha[j] == 1.0:
            Y_f[:, j, j] = dq_arr[:, j]
        else:
            Y_f[:, j, j] = (abs_dq[:, j] ** alpha[j]) * sgn[:, j]
        Y_f[:, j, n + j] = sgn[:, j]
        Y_f[:, j, 2 * n + j] = 1.0
    return Y_f


@register_algorithm
class Han2020UnifiedAlgorithm(BaseIDAlgorithm):
    """Unified adapter wrapping Han et al. (2020) 3-Loop Iterative Dynamic Model Identifier."""

    algo_id = "han_2020_iterative_dynamic"
    algo_name = "Han 2020 (3-Loop IRLS + Nonlinear Friction + LMI/BPFC)"
    paper_ref = "Y. Han et al., 'An Iterative Approach for Accurate Dynamic Model Identification of Industrial Robots,' IEEE T-RO, 2020."
    category = "dynamic"
    primary_domain = "torque"
    description = (
        "三环嵌套迭代动力学辨识框架：内环估计跨关节噪声协方差 Ω，中环采用单调非增 T类/Huber 权重剔除低速 Stribeck 与振动野值，"
        "外环采用内点法辨识非线性粘滞摩擦幂指数 α，并支持 LMI-SDP / BPFC 物理可行性约束。"
    )

    # Shared SDP solver cache to avoid repeated CVXPY canonicalization overhead across runs
    _shared_sdp_solver: PhysicalFeasibilitySDPSolver | None = None

    def __init__(self) -> None:
        super().__init__()
        self._use_foxbot_exact: bool = True
        self._foxbot_spec: FoxbotSpecification = FOXBOT_SPEC
        self._base_cols_generic: np.ndarray | None = None
        self._pi_est: np.ndarray | None = None
        self._sigma_pi: np.ndarray | None = None
        self._alpha_est: np.ndarray | None = None
        self._omega_est: np.ndarray | None = None
        self._method_label: str = "Han 2020 (Method 2 + BPFC)"

    @classmethod
    def get_param_schema(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "method_variant": {
                "type": "select",
                "label": "辨识方法变体 (Method Variant)",
                "options": [
                    "method_2_bpfc",
                    "method_2",
                    "method_1",
                    "method_3",
                    "method_4",
                ],
                "default": "method_2_bpfc",
                "help": (
                    "默认推荐 method_2_bpfc（快速解析迭代 + 终步 LMI 物理可行性修正，耗时约 1~3 秒）；"
                    "⚠️ 若选择 method_4（每步内环均求解完整 LMI-SDP），预计耗时约 35~90 秒！"
                ),
            },
            "t_threshold": {
                "type": "float",
                "label": "T类硬截断权重阈值 (T-Class Threshold)",
                "default": 3.0,
                "min": 1.5,
                "max": 6.0,
                "step": 0.1,
                "help": "论文 Fig. 1 标准正态 3σ 截断阈值，默认 3.0。",
            },
            "huber_h": {
                "type": "float",
                "label": "Huber 权重参数 H (仅 Method 3 生效)",
                "default": 1.345,
                "min": 0.5,
                "max": 4.0,
                "step": 0.05,
                "help": "95% 渐近正态效率对应的 Huber 常数 1.345。",
            },
            "max_iter_l3": {
                "type": "int",
                "label": "外环 (摩擦指数 α) 最大迭代步数",
                "default": 30,
                "min": 1,
                "max": 80,
                "step": 1,
                "help": "外环停止容差 |Δα| <= tol_l3 或达到最大步数。",
            },
            "tol_l3_alpha": {
                "type": "float",
                "label": "外环 α 收敛容差",
                "default": 0.001,
                "min": 0.0001,
                "max": 0.05,
                "step": 0.0005,
                "help": "论文 Table VII 注脚 5* 标准容差 1e-3。",
            },
        }

    @staticmethod
    def _is_foxbot_compatible_mdh(robot_config: RobotConfig) -> bool:
        """Check whether RobotConfig has Foxbot-family 6-DoF MDH structure where exact 58-param bijection G holds."""
        if robot_config.dof != 6 or robot_config.dh_convention != "modified":
            return False
        # Exact 66x66 analytical bijection G in dynamics_regressor.py assumes Foxbot's zero/90-deg alpha twist structure
        expected_alphas = np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, np.pi / 2, -np.pi / 2])
        expected_zeros_a = [robot_config.a_m[0], robot_config.a_m[4], robot_config.a_m[5]]
        expected_zeros_d = [
            robot_config.d_m[1],
            robot_config.d_m[2],
            robot_config.d_m[4],
            robot_config.d_m[5],
        ]
        return bool(
            np.allclose(robot_config.alpha_rad, expected_alphas, atol=1e-3)
            and np.allclose(expected_zeros_a, 0.0, atol=1e-4)
            and np.allclose(expected_zeros_d, 0.0, atol=1e-4)
        )

    def _fit_generic_3loop(
        self,
        train_data: StandardRobotDataset,
        robot_config: RobotConfig,
        cfg: IdentificationConfig,
        warnings: List[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[str]]:
        """Generalized 3-loop IRLS + nonlinear friction solver for arbitrary DH robots or degenerate static inputs."""
        q, dq, ddq, tau = train_data.q, train_data.dq, train_data.ddq, train_data.tau
        m, n = q.shape
        mn = m * n

        base_cols, _ = numerical_qr_base_reduction(robot_config)
        self._base_cols_generic = base_cols
        W_s = compute_generic_standard_inertial_regressor(q, dq, ddq, robot_config)
        Y_in_3d = W_s[:, :, base_cols]  # (M, n, p_in)
        p_in = Y_in_3d.shape[2]
        p_tot = p_in + 3 * n

        is_static = train_data.is_effectively_static
        nonlinear_fric = cfg.nonlinear_friction and (not is_static)
        if cfg.nonlinear_friction and is_static:
            warnings.append("检测到静态零速数据：非线性速度摩擦指数 α 外环已自动跳过，固定 α = 1.0。")

        alpha = np.ones(n, dtype=np.float64)
        dof_denom = float(max(m - p_tot, 1))
        total_l1, total_l2, total_l3 = 0, 0, 0

        pi_curr = np.zeros(p_tot, dtype=np.float64)
        var_pi = np.zeros(p_tot, dtype=np.float64)
        omega_curr = np.eye(n, dtype=np.float64)
        W_curr = np.ones(mn, dtype=np.float64)

        l3_step = 0
        while True:
            W_curr = np.ones(mn, dtype=np.float64)
            Y_fr_3d = _compute_generic_friction_regressor(dq, alpha)
            Y_3d = np.concatenate([Y_in_3d, Y_fr_3d], axis=2)

            l2_step = 0
            while True:
                l2_step += 1
                total_l2 += 1
                omega_curr = np.eye(n, dtype=np.float64)

                l1_step = 0
                while True:
                    l1_step += 1
                    total_l1 += 1
                    om_half, om_inv_half = compute_omega_sqrt_and_inv_sqrt(omega_curr)
                    Y_perm = np.transpose(Y_3d, (1, 0, 2)).reshape(n, m * p_tot)
                    Y_star = np.transpose(
                        (om_inv_half @ Y_perm).reshape(n, m, p_tot), (1, 0, 2)
                    ).reshape(mn, p_tot)
                    T_star = (tau @ om_inv_half.T).reshape(mn)

                    Y_hash = Y_star * W_curr[:, None]
                    T_hash = T_star * W_curr

                    # Safeguarded damped pinv when data is rank-deficient (e.g., static dataset)
                    gram = Y_hash.T @ Y_hash
                    if is_static or m <= p_tot:
                        gram_reg = gram + 1e-6 * np.eye(p_tot)
                        gram_inv = np.linalg.pinv(gram_reg)
                        pi_curr = gram_inv @ (Y_hash.T @ T_hash)
                        var_pi = np.maximum(np.diag(gram_inv), 0.0)
                    else:
                        gram_inv = np.linalg.pinv(gram)
                        pi_curr = gram_inv @ (Y_hash.T @ T_hash)
                        var_pi = np.maximum(np.diag(gram_inv), 0.0)

                    R_hash = T_hash - Y_hash @ pi_curr
                    E_hash = R_hash.reshape(m, n).T
                    omega_new = (om_half @ (E_hash @ E_hash.T) @ om_half) / dof_denom
                    omega_new = 0.5 * (omega_new + omega_new.T) + 1e-8 * np.eye(n)

                    if float(np.max(np.abs(omega_new - omega_curr))) <= cfg.tol_l1_omega or l1_step >= cfg.max_iter_l1:
                        omega_curr = omega_new
                        break
                    omega_curr = omega_new

                W_new = update_weights_monotonic(
                    W_curr, R_hash, cfg.weight_type, cfg.t_threshold, cfg.huber_h
                )
                if float(np.max(np.abs(W_new - W_curr))) <= cfg.tol_l2_weight or l2_step >= cfg.max_iter_l2:
                    W_curr = W_new
                    break
                W_curr = W_new

            if not nonlinear_fric:
                total_l3 = 1
                break

            l3_step += 1
            total_l3 = l3_step
            Y_obs = Y_3d.reshape(mn, p_tot)
            T_obs = tau.reshape(mn)
            pi_no_fric = np.zeros_like(pi_curr)
            pi_no_fric[:p_in] = pi_curr[:p_in]
            F_est = (T_obs - Y_obs @ pi_no_fric).reshape(m, n)

            alpha_new, _ = update_all_joints_alpha(
                dq_batch=dq,
                F_est_batch=F_est,
                alpha_old=alpha,
                pi_f_current=pi_curr[p_in:],
                W_weights_flat=W_curr,
                use_inlier_weights=True,
            )
            diff_a = float(np.max(np.abs(alpha_new - alpha)))
            alpha = alpha_new
            if diff_a <= cfg.tol_l3_alpha or l3_step >= cfg.max_iter_l3:
                break

        pnames = [f"pi_base_{k+1}" for k in range(p_in)]
        pnames += [f"Fv_{j+1}" for j in range(n)]
        pnames += [f"Fc_{j+1}" for j in range(n)]
        pnames += [f"B_{j+1}" for j in range(n)]

        conv = {
            "solver_path": "generic_qr_3loop",
            "total_iters_L1": total_l1,
            "total_iters_L2": total_l2,
            "total_iters_L3": total_l3,
            "cond_omega": float(np.linalg.cond(omega_curr)),
            "inlier_ratio": float(np.mean(W_curr > 0.5)),
        }
        return pi_curr, np.sqrt(var_pi), alpha, omega_curr, conv, pnames

    def fit(
        self,
        train_data: StandardRobotDataset,
        robot_config: RobotConfig,
        algo_params: Dict[str, Any] | None = None,
    ) -> FitSummary:
        t0 = time.perf_counter()
        params = self.get_default_params()
        if algo_params:
            params.update(algo_params)

        warnings = self.check_dataset_compatibility(train_data, robot_config)
        variant = str(params.get("method_variant", "method_2_bpfc"))
        cfg = get_preset_config(variant, record_diagnostics=False)
        cfg.t_threshold = float(params.get("t_threshold", 3.0))
        cfg.huber_h = float(params.get("huber_h", 1.345))
        cfg.max_iter_l3 = int(params.get("max_iter_l3", 30))
        cfg.tol_l3_alpha = float(params.get("tol_l3_alpha", 1e-3))

        self._method_label = f"Han 2020 ({cfg.method_name})"

        can_use_exact_foxbot = (
            self._is_foxbot_compatible_mdh(robot_config)
            and (not train_data.is_effectively_static)
            and (train_data.n_samples > N_BASE_TOTAL)
        )

        if can_use_exact_foxbot:
            self._use_foxbot_exact = True
            self._foxbot_spec = FoxbotSpecification.from_robot_config(robot_config)
            sdp_solver = None
            if cfg.use_lmi_every_step or cfg.apply_final_bpfc:
                if Han2020UnifiedAlgorithm._shared_sdp_solver is None:
                    Han2020UnifiedAlgorithm._shared_sdp_solver = PhysicalFeasibilitySDPSolver(eps_feas=1e-5)
                sdp_solver = Han2020UnifiedAlgorithm._shared_sdp_solver

            identifier = IterativeDynamicIdentifier(
                config=cfg,
                spec=self._foxbot_spec,
                sdp_solver=sdp_solver,
            )
            res = identifier.identify(train_data.q, train_data.dq, train_data.ddq, train_data.tau)
            self._pi_est = res.pi.copy()
            self._sigma_pi = res.sigma_pi.copy()
            self._alpha_est = res.alpha.copy()
            self._omega_est = res.omega.copy()
            param_names = get_base_parameter_names()
            conv_info = {
                "solver_path": "exact_foxbot_58_bijection",
                "method_name": res.method_name,
                "total_iters_L1": res.total_iters_l1,
                "total_iters_L2": res.total_iters_l2,
                "total_iters_L3": res.total_iters_l3,
                "cond_omega": float(np.linalg.cond(res.omega)),
                "inlier_ratio": float(np.mean(res.weights > 0.5)),
                "lmi_feasibility": res.feasibility_report,
            }
        else:
            self._use_foxbot_exact = False
            if cfg.use_lmi_every_step or cfg.apply_final_bpfc:
                warnings.append(
                    "当前构型非 Foxbot A-05-2 标准 MDH（或输入为静态/小样本数据），已自动启用通用数值 QR 最小基参数三环迭代求解器。"
                )
            pi_c, sig_c, alpha_c, om_c, conv_info, param_names = self._fit_generic_3loop(
                train_data, robot_config, cfg, warnings
            )
            self._pi_est = pi_c
            self._sigma_pi = sig_c
            self._alpha_est = alpha_c
            self._omega_est = om_c

        self.is_fitted = True
        fit_dt = time.perf_counter() - t0

        # Evaluate training fit metrics
        train_pred = self.predict(train_data, robot_config)
        n_total_params = int(len(self._pi_est) + (len(self._alpha_est) if cfg.nonlinear_friction else 0))

        summary = FitSummary(
            algo_id=self.algo_id,
            algo_name=self._method_label,
            fit_time_sec=fit_dt,
            num_parameters=n_total_params,
            identified_params={
                "parameter_names": param_names,
                "pi_mean": self._pi_est.tolist(),
                "pi_std": self._sigma_pi.tolist(),
                "alpha": self._alpha_est.tolist(),
                "omega_covariance": self._omega_est.tolist(),
            },
            convergence_info=conv_info,
            train_metrics_torque=train_pred.metrics_torque,
            train_metrics_current=train_pred.metrics_current,
            warnings=warnings,
        )
        self.last_fit_summary = summary
        return summary

    def predict(
        self,
        test_data: StandardRobotDataset,
        robot_config: RobotConfig,
    ) -> PredictionResult:
        if not self.is_fitted or self._pi_est is None or self._alpha_est is None:
            raise RuntimeError("Han2020UnifiedAlgorithm must be fitted via .fit() before calling .predict().")

        t0 = time.perf_counter()
        m, n = test_data.q.shape

        if self._use_foxbot_exact:
            _, G_inv, _ = build_bijective_mapping_G(self._foxbot_spec)
            G_inv_b = G_inv[:, :N_BASE_INERTIAL]
            Y_3d = compute_minimal_regressor(
                test_data.q,
                test_data.dq,
                test_data.ddq,
                alpha=self._alpha_est,
                spec=self._foxbot_spec,
                G_inv_b=G_inv_b,
            )
            p_in = N_BASE_INERTIAL
        else:
            assert self._base_cols_generic is not None
            W_s = compute_generic_standard_inertial_regressor(
                test_data.q, test_data.dq, test_data.ddq, robot_config
            )
            Y_in = W_s[:, :, self._base_cols_generic]
            Y_fr = _compute_generic_friction_regressor(test_data.dq, self._alpha_est)
            Y_3d = np.concatenate([Y_in, Y_fr], axis=2)
            p_in = Y_in.shape[2]

        p_tot = Y_3d.shape[2]
        Y_obs = Y_3d.reshape(m * n, p_tot)
        tau_pred = (Y_obs @ self._pi_est).reshape(m, n)

        pi_in = np.zeros_like(self._pi_est)
        pi_in[:p_in] = self._pi_est[:p_in]
        tau_inertial = (Y_obs @ pi_in).reshape(m, n)
        tau_friction = tau_pred - tau_inertial

        dt = time.perf_counter() - t0
        return self._build_dual_domain_prediction(
            test_data=test_data,
            robot_config=robot_config,
            predict_time_sec=dt,
            tau_pred=tau_pred,
            components={
                "tau_inertial_gravity": tau_inertial,
                "tau_friction": tau_friction,
            },
            display_name=self._method_label,
        )
