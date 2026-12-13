"""Unified Identification Algorithm Base Class, FitSummary, and PredictionResult Contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List
import numpy as np

from .data_models import StandardRobotDataset
from .metrics import BenchmarkMetrics, evaluate_predictions
from .robot_config import RobotConfig


@dataclass
class FitSummary:
    """Standardized output returned by BaseIDAlgorithm.fit()."""

    algo_id: str
    algo_name: str
    fit_time_sec: float
    num_parameters: int
    identified_params: Dict[str, Any]
    convergence_info: Dict[str, Any]
    train_metrics_torque: BenchmarkMetrics
    train_metrics_current: BenchmarkMetrics
    warnings: List[str] = field(default_factory=list)


@dataclass
class PredictionResult:
    """Standardized dual-domain output returned by BaseIDAlgorithm.predict()."""

    algo_id: str
    algo_name: str
    predict_time_sec: float
    tau_pred: np.ndarray            # (M, n) N·m
    tau_residual: np.ndarray        # (M, n) N·m (tau_meas - tau_pred)
    current_pred: np.ndarray        # (M, n) A
    current_residual: np.ndarray    # (M, n) A   (i_meas - current_pred)
    metrics_torque: BenchmarkMetrics
    metrics_current: BenchmarkMetrics
    components: Dict[str, np.ndarray] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class BaseIDAlgorithm(ABC):
    """Abstract base contract for all dynamic/static robot identification algorithms."""

    algo_id: str = "base_algorithm"
    algo_name: str = "Base Identification Algorithm"
    paper_ref: str = ""
    category: str = "dynamic"        # "dynamic" | "static" | "hybrid"
    primary_domain: str = "torque"   # "torque" | "current"
    description: str = ""

    def __init__(self) -> None:
        self.is_fitted: bool = False
        self.last_fit_summary: FitSummary | None = None

    @classmethod
    @abstractmethod
    def get_param_schema(cls) -> Dict[str, Dict[str, Any]]:
        """Return hyperparameter UI schema dictionary."""

    @classmethod
    def get_default_params(cls) -> Dict[str, Any]:
        """Extract default parameter dictionary from get_param_schema()."""
        return {k: spec.get("default") for k, spec in cls.get_param_schema().items()}

    def check_dataset_compatibility(
        self, dataset: StandardRobotDataset, robot_config: RobotConfig
    ) -> List[str]:
        """Return user-friendly cross-mode compatibility advisories without crashing."""
        notes: List[str] = []
        if self.category == "dynamic" and dataset.is_effectively_static:
            notes.append(
                f"[{self.algo_name}] 当前输入为静态/零速数据 (max|dq|≈0, max|ddq|≈0)：惯性项与速度粘滞摩擦项激励不足，动力学回归矩阵自动退化为仅辨识重力项与偏置项。"
            )
        if self.category == "static" and not dataset.is_effectively_static:
            notes.append(
                f"[{self.algo_name}] 当前输入为连续动态轨迹数据 (存在非零速度/加速度)：该静力学算法仅对位置相关的重力与静摩擦建模，未建模的惯性力与科氏力将被归入残差。"
            )
        if self.category == "static" and not dataset.has_repeated_pose_clusters:
            notes.append(
                f"[{self.algo_name}] 当前数据无重复驻留姿态簇 (pose_id 无重复样本)，Stage 1 WLS 已自动安全退化为等权重最小二乘以防止除零。"
            )
        return notes

    @abstractmethod
    def fit(
        self,
        train_data: StandardRobotDataset,
        robot_config: RobotConfig,
        algo_params: Dict[str, Any] | None = None,
    ) -> FitSummary:
        """Fit identification model on training dataset."""

    @abstractmethod
    def predict(
        self,
        test_data: StandardRobotDataset,
        robot_config: RobotConfig,
    ) -> PredictionResult:
        """Predict joint torques and motor currents on test dataset."""

    def _build_dual_domain_prediction(
        self,
        test_data: StandardRobotDataset,
        robot_config: RobotConfig,
        predict_time_sec: float,
        tau_pred: np.ndarray | None = None,
        current_pred: np.ndarray | None = None,
        components: Dict[str, np.ndarray] | None = None,
        warnings: List[str] | None = None,
        display_name: str | None = None,
    ) -> PredictionResult:
        """Helper converting native torque or current prediction into both domains and evaluating metrics."""
        if tau_pred is None and current_pred is None:
            raise ValueError("At least one of tau_pred or current_pred must be provided.")
        if tau_pred is None:
            current_arr = np.asarray(current_pred, dtype=np.float64)
            tau_arr = robot_config.current_to_torque(current_arr)
        elif current_pred is None:
            tau_arr = np.asarray(tau_pred, dtype=np.float64)
            current_arr = robot_config.torque_to_current(tau_arr)
        else:
            tau_arr = np.asarray(tau_pred, dtype=np.float64)
            current_arr = np.asarray(current_pred, dtype=np.float64)

        tau_res = test_data.tau - tau_arr
        curr_res = test_data.current - current_arr

        m_tau = evaluate_predictions(test_data.tau, tau_arr, unit="N·m")
        m_curr = evaluate_predictions(test_data.current, current_arr, unit="A")

        return PredictionResult(
            algo_id=self.algo_id,
            algo_name=display_name or self.algo_name,
            predict_time_sec=float(predict_time_sec),
            tau_pred=tau_arr,
            tau_residual=tau_res,
            current_pred=current_arr,
            current_residual=curr_res,
            metrics_torque=m_tau,
            metrics_current=m_curr,
            components=components or {},
            warnings=warnings or [],
        )
