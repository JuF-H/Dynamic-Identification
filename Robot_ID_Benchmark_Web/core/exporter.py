"""Export Benchmark Reports (Markdown / JSON / Metrics CSV) and Multi-Algorithm Prediction Time-Series CSV."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from .algorithm_base import FitSummary, PredictionResult
from .data_models import StandardRobotDataset
from .robot_config import RobotConfig


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def build_global_leaderboard_df(
    runs: List[Dict[str, Any]],
    domain: str = "torque",  # "torque" | "current"
) -> pd.DataFrame:
    """Build quantitative global summary DataFrame across multiple algorithm runs."""
    rows = []
    for item in runs:
        label = item["run_label"]
        fit_sum: FitSummary = item["fit_summary"]
        pred_res: PredictionResult = item["pred_result"]
        m = pred_res.metrics_torque if domain == "torque" else pred_res.metrics_current
        rows.append(
            {
                "Run / Algorithm": label,
                "Unit": m.unit,
                "Mean RMSE": round(m.mean_rmse, 5),
                "Overall RMSE": round(m.overall_rmse, 5),
                "Mean MAE": round(m.mean_mae, 5),
                "Max Abs Error": round(m.global_max_abs_err, 5),
                "Mean R²": round(m.mean_r2, 5),
                "Fit Time (s)": round(fit_sum.fit_time_sec, 3),
                "Predict Time (s)": round(pred_res.predict_time_sec, 4),
                "# Parameters": fit_sum.num_parameters,
            }
        )
    return pd.DataFrame(rows)


def build_per_joint_comparison_df(
    runs: List[Dict[str, Any]],
    dof: int,
    domain: str = "torque",
    metric_key: str = "rmse",  # "rmse" | "mae" | "max_abs_err" | "r2"
) -> pd.DataFrame:
    """Build per-joint matrix comparing all runs on a chosen metric."""
    rows = []
    for item in runs:
        label = item["run_label"]
        pred_res: PredictionResult = item["pred_result"]
        m = pred_res.metrics_torque if domain == "torque" else pred_res.metrics_current
        arr = getattr(m, f"{metric_key}_per_joint")
        row: Dict[str, Any] = {"Run / Algorithm": label, "Unit": m.unit}
        for j in range(dof):
            row[f"Joint {j+1}"] = round(float(arr[j]), 5)
        row["Mean"] = round(float(np.mean(arr)), 5)
        rows.append(row)
    return pd.DataFrame(rows)


def build_predictions_export_df(
    test_data: StandardRobotDataset,
    runs: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Build comprehensive CSV containing ground-truth measurements and every algorithm's predictions & residuals."""
    cols: Dict[str, np.ndarray] = {"time": test_data.time}
    n = test_data.dof
    for j in range(n):
        cols[f"q{j+1}"] = test_data.q[:, j]
    for j in range(n):
        cols[f"dq{j+1}"] = test_data.dq[:, j]
    for j in range(n):
        cols[f"tau_meas_J{j+1}"] = test_data.tau[:, j]
    for j in range(n):
        cols[f"i_meas_J{j+1}"] = test_data.current[:, j]

    for idx, item in enumerate(runs):
        safe_tag = (
            item["run_label"]
            .replace(" ", "_")
            .replace("+", "plus")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
        )
        tag = f"run{idx+1}_{safe_tag}"
        pred: PredictionResult = item["pred_result"]
        for j in range(n):
            cols[f"{tag}_tau_pred_J{j+1}"] = pred.tau_pred[:, j]
            cols[f"{tag}_tau_res_J{j+1}"] = pred.tau_residual[:, j]
        for j in range(n):
            cols[f"{tag}_i_pred_J{j+1}"] = pred.current_pred[:, j]
            cols[f"{tag}_i_res_J{j+1}"] = pred.current_residual[:, j]

    return pd.DataFrame(cols)


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Zero-dependency DataFrame to GitHub-Flavored Markdown table formatter."""
    if df.empty:
        return "_No rows_"
    headers = [str(c) for c in df.columns]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = []
    for _, row in df.iterrows():
        cells = [str(val) for val in row.tolist()]
        body_lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([header_line, sep_line, *body_lines])


def build_markdown_report(
    robot_config: RobotConfig,
    train_data: StandardRobotDataset,
    test_data: StandardRobotDataset,
    runs: List[Dict[str, Any]],
) -> str:
    """Generate publication-ready Markdown summary report of a benchmark session."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df_tau = build_global_leaderboard_df(runs, domain="torque")
    df_cur = build_global_leaderboard_df(runs, domain="current")
    df_j_tau = build_per_joint_comparison_df(runs, robot_config.dof, domain="torque", metric_key="rmse")
    df_j_cur = build_per_joint_comparison_df(runs, robot_config.dof, domain="current", metric_key="rmse")

    lines = [
        "# Robot Dynamic/Static Identification Benchmark Report",
        "",
        f"- **Generated At**: `{ts}`",
        f"- **Robot Configuration**: `{robot_config.robot_name}` (`{robot_config.robot_id}`, DoF={robot_config.dof}, DH={robot_config.dh_convention})",
        f"- **Train Dataset**: `{train_data.dataset_name}` ({train_data.n_samples} samples, mode=`{train_data.data_mode}`, native=`{train_data.native_domain}`)",
        f"- **Test Dataset**: `{test_data.dataset_name}` ({test_data.n_samples} samples, mode=`{test_data.data_mode}`, native=`{test_data.native_domain}`)",
        "",
        "## 1. Global Quantitative Leaderboard — Joint Torque Domain (N·m)",
        "",
        _df_to_markdown_table(df_tau),
        "",
        "## 2. Per-Joint Torque RMSE (N·m)",
        "",
        _df_to_markdown_table(df_j_tau),
        "",
        "## 3. Global Quantitative Leaderboard — Motor Current Domain (A)",
        "",
        _df_to_markdown_table(df_cur),
        "",
        "## 4. Per-Joint Current RMSE (A)",
        "",
        _df_to_markdown_table(df_j_cur),
        "",
        "## 5. Algorithm Hyperparameters & Diagnostics",
        "",
    ]

    for item in runs:
        fs: FitSummary = item["fit_summary"]
        lines.append(f"### {item['run_label']}")
        lines.append(f"- **Algorithm ID**: `{fs.algo_id}`")
        lines.append(f"- **Hyperparameters**: `{json.dumps(_json_safe(item.get('params', {})), ensure_ascii=False)}`")
        lines.append(f"- **Convergence Info**: `{json.dumps(_json_safe(fs.convergence_info), ensure_ascii=False)}`")
        if fs.warnings:
            for w in fs.warnings:
                lines.append(f"- **Advisory**: {w}")
        lines.append("")

    return "\n".join(lines)


def archive_benchmark_results(
    results_root: str | Path,
    robot_config: RobotConfig,
    train_data: StandardRobotDataset,
    test_data: StandardRobotDataset,
    runs: List[Dict[str, Any]],
) -> Path:
    """Save complete benchmark artifacts (report.md, leaderboard.csv, predictions.csv, identified_params.json) to results/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(results_root) / f"benchmark_{stamp}_{robot_config.robot_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    report_md = build_markdown_report(robot_config, train_data, test_data, runs)
    (out_dir / "benchmark_report.md").write_text(report_md, encoding="utf-8")

    build_global_leaderboard_df(runs, domain="torque").to_csv(
        out_dir / "leaderboard_torque_nm.csv", index=False
    )
    build_global_leaderboard_df(runs, domain="current").to_csv(
        out_dir / "leaderboard_current_amp.csv", index=False
    )
    build_predictions_export_df(test_data, runs).to_csv(
        out_dir / "predictions_and_residuals.csv", index=False, float_format="%.7f"
    )

    params_payload = {
        item["run_label"]: {
            "algo_id": item["fit_summary"].algo_id,
            "hyperparameters": _json_safe(item.get("params", {})),
            "identified_params": _json_safe(item["fit_summary"].identified_params),
            "convergence_info": _json_safe(item["fit_summary"].convergence_info),
        }
        for item in runs
    }
    (out_dir / "identified_parameters.json").write_text(
        json.dumps(params_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir
