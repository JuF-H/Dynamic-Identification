"""Unified CSV Validator and Loader producing StandardRobotDataset + ValidationReport."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from .data_models import StandardRobotDataset
from .preprocessing import (
    apply_dynamic_filter_and_derivatives,
    extract_static_steady_state_segments,
    infer_pose_clusters,
)
from .robot_config import RobotConfig


@dataclass
class ValidationReport:
    """Detailed validation result for uploaded or built-in CSV datasets."""

    is_valid: bool
    detected_dof: int
    n_samples: int
    estimated_fs_hz: float
    detected_mode: str            # "dynamic_preprocessed" | "dynamic_raw" | "static_steady_state"
    native_domain: str            # "torque" | "current" | "both"
    has_velocity: bool
    has_acceleration: bool
    has_pose_id: bool
    suspected_degrees_unit: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def _detect_prefixed_columns(columns: List[str], prefix: str) -> List[str]:
    """Find consecutive 1-based columns prefix1, prefix2, ..., prefixN."""
    col_set = set(columns)
    found = []
    j = 1
    while f"{prefix}{j}" in col_set:
        found.append(f"{prefix}{j}")
        j += 1
    return found


def parse_and_validate_dataframe(
    df: pd.DataFrame,
    robot_config: RobotConfig,
    dataset_name: str = "uploaded_dataset",
    preprocess_mode: str = "auto",  # "auto" | "none" | "dynamic_filter" | "static_extract"
    convert_deg_to_rad: bool = False,
    filter_cutoff_hz: float = 6.0,
    filter_order: int = 4,
    downsample_factor: int = 1,
    static_vel_tol: float = 1e-3,
    static_acc_tol: float = 1e-2,
    static_samples_per_pose: int = 10,
    pose_jump_threshold_rad: float = 1e-2,
) -> Tuple[Optional[StandardRobotDataset], ValidationReport]:
    """Validate a DataFrame against DATA_INTERFACE_STANDARD and build StandardRobotDataset."""
    cols = [str(c).strip() for c in df.columns]
    df = df.copy()
    df.columns = cols

    warnings: List[str] = []
    errors: List[str] = []

    q_cols = _detect_prefixed_columns(cols, "q")
    detected_dof = len(q_cols)
    n_rows = len(df)

    if detected_dof == 0:
        errors.append("未找到标准关节位置列 `q1..qn`（必须从 `q1` 连续编号）。")
        return None, ValidationReport(
            is_valid=False,
            detected_dof=0,
            n_samples=n_rows,
            estimated_fs_hz=robot_config.sampling_rate_hz,
            detected_mode="unknown",
            native_domain="unknown",
            has_velocity=False,
            has_acceleration=False,
            has_pose_id=False,
            errors=errors,
        )

    if detected_dof != robot_config.dof:
        errors.append(
            f"数据自由度 (`q1..q{detected_dof}`, dof={detected_dof}) 与当前机器人配置 "
            f"`{robot_config.robot_name}` (dof={robot_config.dof}) 不一致。"
        )

    if n_rows < 5:
        errors.append(f"有效样本行数过少 (N={n_rows})，至少需要 5 行以上观测样本。")

    dq_cols = _detect_prefixed_columns(cols, "dq")
    ddq_cols = _detect_prefixed_columns(cols, "ddq")
    tau_cols = _detect_prefixed_columns(cols, "tau")
    i_cols = _detect_prefixed_columns(cols, "i")
    if len(i_cols) != detected_dof:
        curr_alias = _detect_prefixed_columns(cols, "current")
        if len(curr_alias) == detected_dof:
            i_cols = curr_alias
            warnings.append("检测到兼容电流列名 `current1..n`，已自动映射为标准列名 `i1..n`。")

    has_dq = len(dq_cols) == detected_dof
    has_ddq = len(ddq_cols) == detected_dof
    has_tau = len(tau_cols) == detected_dof
    has_i = len(i_cols) == detected_dof
    has_pose_id = "pose_id" in cols

    if not has_tau and not has_i:
        errors.append(
            f"缺失力矩或电流观测列：必须至少提供 `tau1..tau{detected_dof}` (N·m) 或 `i1..i{detected_dof}` (A) 中的一组。"
        )

    if errors:
        return None, ValidationReport(
            is_valid=False,
            detected_dof=detected_dof,
            n_samples=n_rows,
            estimated_fs_hz=robot_config.sampling_rate_hz,
            detected_mode="invalid",
            native_domain="unknown",
            has_velocity=has_dq,
            has_acceleration=has_ddq,
            has_pose_id=has_pose_id,
            warnings=warnings,
            errors=errors,
        )

    # Extract numeric arrays and check NaN / Inf
    check_cols = list(q_cols)
    if has_dq:
        check_cols.extend(dq_cols)
    if has_ddq:
        check_cols.extend(ddq_cols)
    if has_tau:
        check_cols.extend(tau_cols)
    if has_i:
        check_cols.extend(i_cols)
    if "time" in cols:
        check_cols.append("time")

    numeric_block = df[check_cols].apply(pd.to_numeric, errors="coerce")
    if numeric_block.isna().any().any():
        bad_cols = list(numeric_block.columns[numeric_block.isna().any()])
        errors.append(f"以下列存在 NaN 或非数值字符: {bad_cols}")
    arr_vals = numeric_block.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr_vals)):
        errors.append("数据中存在 Inf / -Inf 非有限数值，请先清理异常帧。")

    if errors:
        return None, ValidationReport(
            is_valid=False,
            detected_dof=detected_dof,
            n_samples=n_rows,
            estimated_fs_hz=robot_config.sampling_rate_hz,
            detected_mode="invalid",
            native_domain="unknown",
            has_velocity=has_dq,
            has_acceleration=has_ddq,
            has_pose_id=has_pose_id,
            warnings=warnings,
            errors=errors,
        )

    # Time & sampling rate estimation
    if "time" in cols:
        time_arr = numeric_block["time"].to_numpy(dtype=np.float64)
        diffs = np.diff(time_arr)
        pos_diffs = diffs[diffs > 1e-9]
        if len(pos_diffs) > 0:
            est_dt = float(np.median(pos_diffs))
            fs_hz = round(1.0 / est_dt, 3)
        else:
            fs_hz = float(robot_config.sampling_rate_hz)
    else:
        fs_hz = float(robot_config.sampling_rate_hz)
        time_arr = np.arange(n_rows, dtype=np.float64) / fs_hz
        warnings.append(f"CSV 未提供 `time` 列，已按机器人配置采样率 {fs_hz} Hz 自动生成时间戳。")

    q_arr = numeric_block[q_cols].to_numpy(dtype=np.float64)
    dq_arr = (
        numeric_block[dq_cols].to_numpy(dtype=np.float64)
        if has_dq
        else np.zeros_like(q_arr)
    )
    ddq_arr = (
        numeric_block[ddq_cols].to_numpy(dtype=np.float64)
        if has_ddq
        else np.zeros_like(q_arr)
    )

    # Check suspected degree unit instead of radians (> 4*pi ~ 12.56 rad)
    max_abs_q = float(np.max(np.abs(q_arr)))
    suspected_deg = max_abs_q > (4.0 * np.pi)
    if convert_deg_to_rad:
        deg2rad = np.pi / 180.0
        q_arr = q_arr * deg2rad
        if has_dq:
            dq_arr = dq_arr * deg2rad
        if has_ddq:
            ddq_arr = ddq_arr * deg2rad
        warnings.append("已执行角度制 -> 弧度制 (`deg -> rad`) 转换。")
        suspected_deg = False
    elif suspected_deg:
        warnings.append(
            f"检测到最大关节角绝对值 max|q| = {max_abs_q:.2f} > 4π，疑似为角度制 (deg)！标准要求使用弧度 (rad)，如确为角度制请勾选『角度转弧度』。"
        )

    # Electromechanical conversion between tau and i
    if has_tau and has_i:
        native_domain = "both"
        tau_arr = numeric_block[tau_cols].to_numpy(dtype=np.float64)
        curr_arr = numeric_block[i_cols].to_numpy(dtype=np.float64)
    elif has_tau:
        native_domain = "torque"
        tau_arr = numeric_block[tau_cols].to_numpy(dtype=np.float64)
        curr_arr = robot_config.torque_to_current(tau_arr)
        warnings.append("CSV 仅提供关节力矩 `tau`，已按当前机器人驱动参数自动反算补全电机电流 `i`。")
    else:
        native_domain = "current"
        curr_arr = numeric_block[i_cols].to_numpy(dtype=np.float64)
        tau_arr = robot_config.current_to_torque(curr_arr)
        warnings.append("CSV 仅提供电机电流 `i`，已按当前机器人驱动参数自动换算补全关节力矩 `tau`。")

    # Determine natural mode of raw CSV
    if has_pose_id:
        pose_arr = pd.to_numeric(df["pose_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    else:
        pose_arr = np.full(n_rows, -1, dtype=np.int64)

    vel_is_zero = (not has_dq) or (float(np.max(np.abs(dq_arr))) < 1e-2)
    if has_pose_id and np.any(pose_arr >= 0) and vel_is_zero:
        detected_mode = "static_steady_state"
    elif (not has_dq) and (not has_ddq):
        # Could be either raw 1kHz dynamic log or static positions+currents CSV
        jump_clusters = infer_pose_clusters(q_arr, jump_threshold_rad=pose_jump_threshold_rad)
        _, cluster_counts = np.unique(jump_clusters, return_counts=True)
        if float(np.median(cluster_counts)) >= 3.0:
            detected_mode = "static_steady_state"
        else:
            detected_mode = "dynamic_raw"
    elif vel_is_zero and float(np.max(np.abs(ddq_arr))) < 5e-2:
        detected_mode = "static_steady_state"
    else:
        detected_mode = "dynamic_preprocessed"

    # Apply requested preprocessing pipeline
    effective_mode = preprocess_mode
    if effective_mode == "auto":
        if detected_mode == "dynamic_raw":
            effective_mode = "dynamic_filter"
        elif detected_mode == "static_steady_state":
            effective_mode = "none_static"
        else:
            effective_mode = "none_dynamic"

    if effective_mode == "dynamic_filter":
        proc = apply_dynamic_filter_and_derivatives(
            time_raw=time_arr,
            q_raw=q_arr,
            tau_raw=tau_arr,
            current_raw=curr_arr,
            fs_hz=fs_hz,
            cutoff_hz=filter_cutoff_hz,
            butter_order=filter_order,
            downsample_factor=downsample_factor,
        )
        time_arr = proc["time"]
        q_arr = proc["q"]
        dq_arr = proc["dq"]
        ddq_arr = proc["ddq"]
        tau_arr = proc["tau"]
        curr_arr = proc["current"]
        pose_arr = proc["pose_id"]
        fs_hz = float(proc["fs_hz"])
        final_data_mode = "dynamic"
        warnings.append(
            f"已执行动态零相位 Butterworth 滤波 ({filter_order}阶, {filter_cutoff_hz} Hz) + 二阶中心差分求导 + {downsample_factor}x 降采样 (有效采样率 {fs_hz:.1f} Hz)。"
        )

    elif effective_mode == "static_extract":
        proc_st = extract_static_steady_state_segments(
            time_raw=time_arr,
            q_raw=q_arr,
            dq_raw=dq_arr if has_dq else None,
            tau_raw=tau_arr,
            current_raw=curr_arr,
            fs_hz=fs_hz,
            vel_tol_rad_s=static_vel_tol,
            acc_tol_rad_s2=static_acc_tol,
            samples_per_pose=static_samples_per_pose,
        )
        time_arr = proc_st["time"]
        q_arr = proc_st["q"]
        dq_arr = proc_st["dq"]
        ddq_arr = proc_st["ddq"]
        tau_arr = proc_st["tau"]
        curr_arr = proc_st["current"]
        pose_arr = proc_st["pose_id"]
        final_data_mode = "static"
        n_poses = len(np.unique(pose_arr))
        warnings.append(
            f"已执行静态稳态驻留提取：共提取 {n_poses} 个稳态路点 × {static_samples_per_pose} 点 = {len(q_arr)} 个样本。"
        )

    else:
        if detected_mode == "static_steady_state":
            final_data_mode = "static"
            if not np.any(pose_arr >= 0):
                pose_arr = infer_pose_clusters(q_arr, jump_threshold_rad=pose_jump_threshold_rad)
                warnings.append(
                    f"检测到静态稳态数据但无有效 `pose_id`，已按跳变阈值 {pose_jump_threshold_rad} rad 自动聚类出 {len(np.unique(pose_arr))} 个姿态路点。"
                )
        else:
            final_data_mode = "dynamic"

    # Check optional synthetic ground-truth columns
    extra: dict[str, np.ndarray] = {}
    for extra_prefix in ("tau_clean", "i_grav", "i_fric"):
        ecols = _detect_prefixed_columns(cols, extra_prefix)
        if len(ecols) == detected_dof and len(df) == len(q_arr):
            extra[extra_prefix] = df[ecols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    # Joint limit check warning
    q_min = np.asarray(robot_config.joint_limits.q_min_rad, dtype=np.float64)[None, :]
    q_max = np.asarray(robot_config.joint_limits.q_max_rad, dtype=np.float64)[None, :]
    out_of_bounds = np.any((q_arr < q_min - 1e-3) | (q_arr > q_max + 1e-3), axis=0)
    if np.any(out_of_bounds):
        oob_joints = [f"J{j+1}" for j, flag in enumerate(out_of_bounds) if flag]
        warnings.append(f"提示：关节 {oob_joints} 的部分采样角度超出当前机器人配置的软限位范围。")

    dataset = StandardRobotDataset(
        time=time_arr,
        q=q_arr,
        dq=dq_arr,
        ddq=ddq_arr,
        tau=tau_arr,
        current=curr_arr,
        pose_id=pose_arr,
        dof=detected_dof,
        fs_hz=fs_hz,
        data_mode=final_data_mode,
        native_domain=native_domain,
        dataset_name=dataset_name,
        extra=extra,
    )

    report = ValidationReport(
        is_valid=True,
        detected_dof=detected_dof,
        n_samples=dataset.n_samples,
        estimated_fs_hz=dataset.fs_hz,
        detected_mode=detected_mode,
        native_domain=native_domain,
        has_velocity=has_dq,
        has_acceleration=has_ddq,
        has_pose_id=has_pose_id,
        suspected_degrees_unit=suspected_deg,
        warnings=warnings,
        errors=[],
    )
    return dataset, report


def load_and_validate_csv(
    csv_path: str | Path,
    robot_config: RobotConfig,
    **kwargs,
) -> Tuple[Optional[StandardRobotDataset], ValidationReport]:
    """Load CSV from file path and validate into StandardRobotDataset."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    dataset_name = kwargs.pop("dataset_name", path.stem)
    return parse_and_validate_dataframe(df, robot_config, dataset_name=dataset_name, **kwargs)
