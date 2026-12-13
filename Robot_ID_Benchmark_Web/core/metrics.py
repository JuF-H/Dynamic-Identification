"""Unified Evaluation Metrics (RMSE, MAE, Max Abs Error, R^2, NRMSE) per joint and globally."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class BenchmarkMetrics:
    """Standard quantitative metrics across n joints and globally."""

    unit: str
    rmse_per_joint: np.ndarray          # (n,)
    mae_per_joint: np.ndarray           # (n,)
    max_abs_err_per_joint: np.ndarray   # (n,)
    r2_per_joint: np.ndarray            # (n,)
    nrmse_pct_per_joint: np.ndarray     # (n,) RMSE / peak-to-peak * 100%

    mean_rmse: float
    overall_rmse: float
    mean_mae: float
    global_max_abs_err: float
    mean_r2: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "mean_rmse": float(self.mean_rmse),
            "overall_rmse": float(self.overall_rmse),
            "mean_mae": float(self.mean_mae),
            "global_max_abs_err": float(self.global_max_abs_err),
            "mean_r2": float(self.mean_r2),
            "rmse_per_joint": [float(x) for x in self.rmse_per_joint],
            "mae_per_joint": [float(x) for x in self.mae_per_joint],
            "max_abs_err_per_joint": [float(x) for x in self.max_abs_err_per_joint],
            "r2_per_joint": [float(x) for x in self.r2_per_joint],
            "nrmse_pct_per_joint": [float(x) for x in self.nrmse_pct_per_joint],
        }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit: str = "N·m",
) -> BenchmarkMetrics:
    """Compute unified per-joint and global accuracy metrics."""
    yt = np.atleast_2d(np.asarray(y_true, dtype=np.float64))
    yp = np.atleast_2d(np.asarray(y_pred, dtype=np.float64))
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch in evaluate_predictions: {yt.shape} vs {yp.shape}")

    err = yt - yp
    rmse_j = np.sqrt(np.mean(err**2, axis=0))
    mae_j = np.mean(np.abs(err), axis=0)
    max_j = np.max(np.abs(err), axis=0)

    ss_res = np.sum(err**2, axis=0)
    yt_mean = np.mean(yt, axis=0, keepdims=True)
    ss_tot = np.sum((yt - yt_mean) ** 2, axis=0)
    # Safe R^2: when true signal is near-constant (e.g., stationary G_1=0 with tiny noise), avoid division by ~0
    r2_j = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)

    ptp = np.ptp(yt, axis=0)
    nrmse_pct = np.where(ptp > 1e-9, (rmse_j / np.maximum(ptp, 1e-9)) * 100.0, 0.0)

    return BenchmarkMetrics(
        unit=unit,
        rmse_per_joint=rmse_j,
        mae_per_joint=mae_j,
        max_abs_err_per_joint=max_j,
        r2_per_joint=r2_j,
        nrmse_pct_per_joint=nrmse_pct,
        mean_rmse=float(np.mean(rmse_j)),
        overall_rmse=float(np.sqrt(np.mean(err**2))),
        mean_mae=float(np.mean(mae_j)),
        global_max_abs_err=float(np.max(max_j)),
        mean_r2=float(np.mean(r2_j)),
    )
