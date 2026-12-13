"""Unified Benchmark Adapter for Ahmadieh Khanesar et al. (IEEE TIM 2023):
Stage 1 Linear/WLS Gravity-Motor Estimation + Stage 2 Levenberg-Marquardt MLPNN Static Friction Separation.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = WORKSPACE_ROOT / "Robot_ID_Benchmark_Web"
for _p in (str(WORKSPACE_ROOT), str(WEB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.algorithm_base import BaseIDAlgorithm, FitSummary, PredictionResult
from core.data_models import StandardRobotDataset
from core.kinematics_common import (
    N_STD_PER_LINK,
    compute_generic_gravity_regressors_per_joint,
    compute_generic_standard_inertial_regressor,
)
from core.registry import register_algorithm
from core.robot_config import RobotConfig

from .stage1_linear_regression import JointRegressionResult, fit_single_joint_regression
from .stage2_mlp_friction import MLPFrictionModel, extract_mlp_inputs, train_mlp_lm
from .ur5_kinematics_gravity import build_augmented_regressor, compute_gravity_regressors


def _parse_hidden_layers_text(arch_str: str) -> Tuple[int, ...]:
    """Parse hidden layer string such as '20-20-10' or '20, 15, 10' into integer tuple."""
    cleaned = arch_str.strip().replace(",", "-").replace(" ", "-")
    parts = [int(tok) for tok in cleaned.split("-") if tok.strip()]
    if not parts or any(p <= 0 for p in parts):
        raise ValueError(f"无效的隐藏层结构描述: {arch_str!r}，示例格式: '20-20-10'")
    return tuple(parts)


def _parse_input_joints_spec(spec_str: str, dof: int) -> List[int]:
    """Parse 1-based joint selection string (e.g. '2,3,4,5' or 'all' or '1-6') into 0-based indices."""
    txt = spec_str.strip().lower()
    if txt in ("all", "*", "full", "全部"):
        return list(range(dof))
    indices: List[int] = []
    for chunk in txt.replace("j", "").replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            for k in range(int(a), int(b) + 1):
                if 1 <= k <= dof and (k - 1) not in indices:
                    indices.append(k - 1)
        else:
            k = int(chunk)
            if 1 <= k <= dof and (k - 1) not in indices:
                indices.append(k - 1)
    if not indices:
        return list(range(dof))
    return sorted(indices)


@register_algorithm
class Ahmadieh2023UnifiedAlgorithm(BaseIDAlgorithm):
    """Unified adapter wrapping Ahmadieh Khanesar et al. (2023) WLS + LM-MLPNN Static Friction Identifier."""

    algo_id = "ahmadieh_2023_wls_mlp_static"
    algo_name = "Ahmadieh 2023 (Stage 1 WLS Gravity + Stage 2 LM-MLPNN Friction)"
    paper_ref = "M. Ahmadieh Khanesar et al., 'Static Friction Identification of Robot Manipulators Using Novel Augmented Linear Regression and Neural Networks,' IEEE TIM, 2023."
    category = "static"
    primary_domain = "current"
    description = (
        "两阶段重力与多关节耦合静摩擦分离框架：第一阶段构建含二次非线性电流项的增广重力回归器并通过异方差加权最小二乘 (WLS) 辨识重力参数与不确定度；"
        "第二阶段采用解析雅可比 Levenberg-Marquardt (LM) 算法训练多层感知机 (MLPNN) 补偿多关节位置耦合静摩擦。"
    )

    def __init__(self) -> None:
        super().__init__()
        self._use_ur5_analytic_basis: bool = True
        self._generic_grav_cols: Dict[int, np.ndarray] = {}
        self._stage1_results: Dict[int, JointRegressionResult] = {}
        self._mlp_models: Dict[int, Optional[MLPFrictionModel]] = {}
        self._input_joint_indices: List[int] = [1, 2, 3, 4]
        self._enable_stage2: bool = True
        self._include_nonlinear_i2_in_reg: bool = False
        self._display_label: str = self.algo_name

    @classmethod
    def get_param_schema(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "stage1_method": {
                "type": "select",
                "label": "第一阶段线性回归器 (Stage 1 Estimator)",
                "options": ["WLS", "Least Squares", "Ridge Regression", "LASSO", "Elastic Net"],
                "default": "WLS",
                "help": "论文对比的 5 种回归方法，默认推荐异方差 WLS（无重复姿态时自动安全退化为等权重）。",
            },
            "enable_stage2_mlp": {
                "type": "bool",
                "label": "启用第二阶段 LM-MLPNN 静摩擦补偿",
                "default": True,
                "help": "关闭时仅输出第一阶段纯重力回归预测（可用于 Stage 1 vs Stage 1+2 消融对比）。",
            },
            "mlp_input_joints": {
                "type": "text",
                "label": "第二阶段 MLP 输入关节编号 (1-based 或 'all')",
                "default": "2,3,4,5",
                "help": "UR5 默认使用 '2,3,4,5' (J2~J5)；切换到实验室自定义构型时可填 'all' 或 '1-6' 选用全部关节！",
            },
            "mlp_hidden_layers": {
                "type": "select",
                "label": "MLPNN 隐藏层拓扑结构 (Hidden Layers)",
                "options": [
                    "20-20-10",
                    "20-15-10",
                    "15-15-10",
                    "20-10-10",
                    "10-10-10",
                    "20-10",
                    "15-10",
                    "10-10",
                ],
                "default": "20-20-10",
                "help": "论文 Table III 评选的最优结构为 3 隐藏层 20-20-10 (对应 4-20-20-10-1)。",
            },
            "lm_epochs": {
                "type": "int",
                "label": "Levenberg-Marquardt 最大训练轮数 (Epochs)",
                "default": 300,
                "min": 20,
                "max": 1500,
                "step": 20,
                "help": "Web 交互默认 300 轮（约 2~5 秒快速收敛），完整复现论文极限精度可设为 1000 轮。",
            },
            "ridge_alpha": {
                "type": "float",
                "label": "正则化系数 α (仅 Ridge / LASSO / ElasticNet 生效)",
                "default": 0.001,
                "min": 1e-6,
                "max": 1.0,
                "step": 0.001,
                "help": "L1/L2 惩罚项权重。",
            },
            "include_nonlinear_current_term": {
                "type": "bool",
                "label": "Stage 1 增广回归矩阵包含实测非线性电流项 i²·sign(i)",
                "default": True,
                "help": "对应论文公式 (20) 的 R_i = [φ_i(q), i_i²·sign(i_i), 1]。",
            },
            "seed": {
                "type": "int",
                "label": "随机种子 (Random Seed)",
                "default": 42,
                "min": 0,
                "max": 99999,
                "step": 1,
            },
        }

    @staticmethod
    def _is_ur5_standard_dh(robot_config: RobotConfig) -> bool:
        if robot_config.dof != 6 or robot_config.dh_convention != "standard":
            return False
        expected_alphas = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
        return bool(np.allclose(robot_config.alpha_rad, expected_alphas, atol=1e-2))

    def _build_gravity_phis(self, q: np.ndarray, robot_config: RobotConfig, is_fit: bool) -> Dict[int, np.ndarray]:
        if self._use_ur5_analytic_basis:
            return compute_gravity_regressors(q, include_gravity_const=False)

        if is_fit:
            phis, col_map = compute_generic_gravity_regressors_per_joint(q, robot_config)
            self._generic_grav_cols = col_map
            return phis

        # Use exact column indices selected during fit
        zeros = np.zeros_like(q)
        W_static = compute_generic_standard_inertial_regressor(q, zeros, zeros, robot_config)
        phis_pred: Dict[int, np.ndarray] = {}
        for j in range(robot_config.dof):
            cols_j = self._generic_grav_cols[j]
            if len(cols_j) == 0:
                phis_pred[j] = np.empty((q.shape[0], 0), dtype=np.float64)
            else:
                phis_pred[j] = W_static[:, j, :][:, cols_j]
        return phis_pred

    def _build_stage1_regressors(
        self, q: np.ndarray, currents: np.ndarray, robot_config: RobotConfig, is_fit: bool
    ) -> Dict[int, np.ndarray]:
        phis = self._build_gravity_phis(q, robot_config, is_fit=is_fit)
        out: Dict[int, np.ndarray] = {}
        n_rows = q.shape[0]
        for j in range(robot_config.dof):
            if self._include_nonlinear_i2_in_reg:
                out[j] = build_augmented_regressor(phis[j], currents[:, j], include_bias=True)
            else:
                out[j] = np.hstack([phis[j], np.ones((n_rows, 1), dtype=np.float64)])
        return out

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

        s1_method = str(params.get("stage1_method", "WLS"))
        self._enable_stage2 = bool(params.get("enable_stage2_mlp", True))
        self._include_nonlinear_i2_in_reg = bool(params.get("include_nonlinear_current_term", True))
        ridge_alpha = float(params.get("ridge_alpha", 0.001))
        lm_epochs = int(params.get("lm_epochs", 300))
        seed = int(params.get("seed", 42))

        joints_spec = str(params.get("mlp_input_joints", "2,3,4,5"))
        self._input_joint_indices = _parse_input_joints_spec(joints_spec, robot_config.dof)
        hidden_tuple = _parse_hidden_layers_text(str(params.get("mlp_hidden_layers", "20-20-10")))
        full_arch = (len(self._input_joint_indices), *hidden_tuple, 1)

        if self._enable_stage2:
            j_str = ",".join(f"J{idx+1}" for idx in self._input_joint_indices)
            self._display_label = f"Ahmadieh 2023 ({s1_method} + MLP {full_arch} on [{j_str}])"
        else:
            self._display_label = f"Ahmadieh 2023 (Stage 1 {s1_method} Only)"

        self._use_ur5_analytic_basis = self._is_ur5_standard_dh(robot_config)
        if not self._use_ur5_analytic_basis:
            warnings.append(
                f"当前机器人 `{robot_config.robot_name}` 非 UR5 标准 DH 构型，已自动切换为基于 `{robot_config.dh_convention}` DH 运动学的通用重力回归基。"
            )

        regressors = self._build_stage1_regressors(
            train_data.q, train_data.current, robot_config, is_fit=True
        )
        pose_for_wls = train_data.pose_id if train_data.has_repeated_pose_clusters else None

        self._stage1_results = {}
        self._mlp_models = {}
        X_mlp = extract_mlp_inputs(train_data.q, self._input_joint_indices)

        total_params = 0
        mlp_iters_per_joint: List[int] = []

        for j in range(robot_config.dof):
            res_j = fit_single_joint_regression(
                R_i=regressors[j],
                current_i=train_data.current[:, j],
                method=s1_method,
                joint_index=j,
                pose_ids=pose_for_wls,
                alpha=ridge_alpha,
            )
            self._stage1_results[j] = res_j
            total_params += int(res_j.theta.size)

            if self._enable_stage2:
                mdl_j = train_mlp_lm(
                    X_train=X_mlp,
                    y_train=res_j.residual_current,
                    layer_sizes=full_arch,
                    epochs=lm_epochs,
                    seed=seed + 100 * j,
                    use_pyrenn_backend=False,
                )
                self._mlp_models[j] = mdl_j
                total_params += mdl_j.num_parameters
                mlp_iters_per_joint.append(max(0, len(mdl_j.loss_history) - 1))
            else:
                self._mlp_models[j] = None

        self.is_fitted = True
        fit_dt = time.perf_counter() - t0
        train_pred = self.predict(train_data, robot_config)

        stage1_thetas = {
            f"joint_{j+1}_theta": self._stage1_results[j].theta.tolist()
            for j in range(robot_config.dof)
        }
        stage1_stds = {
            f"joint_{j+1}_theta_std": (
                self._stage1_results[j].param_std.tolist()
                if self._stage1_results[j].param_std is not None
                else None
            )
            for j in range(robot_config.dof)
        }

        summary = FitSummary(
            algo_id=self.algo_id,
            algo_name=self._display_label,
            fit_time_sec=fit_dt,
            num_parameters=total_params,
            identified_params={
                "stage1_method": s1_method,
                "stage1_thetas": stage1_thetas,
                "stage1_theta_stds": stage1_stds,
                "mlp_architecture": list(full_arch) if self._enable_stage2 else None,
                "mlp_input_joints_1based": [idx + 1 for idx in self._input_joint_indices],
            },
            convergence_info={
                "gravity_basis": "ur5_eq15_analytic" if self._use_ur5_analytic_basis else "generic_dh_static_qr",
                "wls_used_pose_clusters": bool(pose_for_wls is not None),
                "mlp_lm_epochs_executed_per_joint": mlp_iters_per_joint,
                "mlp_final_normalized_sse_per_joint": [
                    round(float(self._mlp_models[j].loss_history[-1]), 6)
                    for j in range(robot_config.dof)
                    if self._mlp_models[j] is not None
                ],
            },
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
        if not self.is_fitted:
            raise RuntimeError("Ahmadieh2023UnifiedAlgorithm must be fitted via .fit() before calling .predict().")

        t0 = time.perf_counter()
        m, n = test_data.q.shape
        regressors = self._build_stage1_regressors(
            test_data.q, test_data.current, robot_config, is_fit=False
        )
        X_mlp = extract_mlp_inputs(test_data.q, self._input_joint_indices)

        curr_grav = np.zeros((m, n), dtype=np.float64)
        curr_fric = np.zeros((m, n), dtype=np.float64)

        for j in range(n):
            theta_j = self._stage1_results[j].theta
            curr_grav[:, j] = regressors[j] @ theta_j
            mdl_j = self._mlp_models.get(j)
            if self._enable_stage2 and mdl_j is not None:
                curr_fric[:, j] = mdl_j.predict(X_mlp)

        curr_tot = curr_grav + curr_fric
        dt = time.perf_counter() - t0

        return self._build_dual_domain_prediction(
            test_data=test_data,
            robot_config=robot_config,
            predict_time_sec=dt,
            current_pred=curr_tot,
            components={
                "current_gravity_stage1": curr_grav,
                "current_friction_stage2": curr_fric,
            },
            display_name=self._display_label,
        )
