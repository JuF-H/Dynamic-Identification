"""Streamlit Session State Manager and Built-in Benchmark Dataset Bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import streamlit as st

from core.data_models import StandardRobotDataset
from core.preprocessing import infer_pose_clusters
from core.registry import AlgorithmRegistry
from core.robot_config import RobotConfig, load_all_builtin_robot_configs
from core.validator import load_and_validate_csv, parse_and_validate_dataframe

WEB_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = WEB_ROOT.parent
CONFIGS_DIR = WEB_ROOT / "configs"
DATA_CACHE_DIR = WEB_ROOT / "data_cache"
RESULTS_DIR = WEB_ROOT / "results"


def ensure_builtin_standard_csv_cache() -> Dict[str, Dict[str, Any]]:
    """Bridge existing datasets from Han 2020 & Ahmadieh 2023 into unified standard CSVs in data_cache/."""
    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    catalog: Dict[str, Dict[str, Any]] = {}

    # 1. Han 2020 Foxbot 100 Hz Dynamic Dataset (Train 5000 + Val 4000)
    han_train = WORKSPACE_ROOT / "Han_2020_Dynamic_ID" / "data" / "synthetic" / "train_criterion3_5000pts.csv"
    han_val = WORKSPACE_ROOT / "Han_2020_Dynamic_ID" / "data" / "synthetic" / "val_criterion2_4000pts.csv"
    if han_train.exists() and han_val.exists():
        catalog["foxbot_han2020_dynamic_100hz"] = {
            "title": "Foxbot A-05-2 动态激励轨迹 (Han 2020: Train 5000点 + Val 4000点, 100 Hz)",
            "recommended_robot_id": "foxbot_a05_2",
            "train_csv": han_train,
            "test_csv": han_val,
            "preprocess_mode": "auto",
        }

    # 2. Han 2020 Foxbot 1 kHz Raw Encoder + Motor Current Log Template
    han_raw_1khz = (
        WORKSPACE_ROOT
        / "Han_2020_Dynamic_ID"
        / "data"
        / "external_csv_template"
        / "sample_raw_1khz_motion1.csv"
    )
    if han_raw_1khz.exists():
        catalog["foxbot_han2020_raw_1khz"] = {
            "title": "Foxbot A-05-2 原始 1 kHz 编码器+电机电流日志 (演示动态滤波求导+10x降采样)",
            "recommended_robot_id": "foxbot_a05_2",
            "train_csv": han_raw_1khz,
            "test_csv": None,
            "preprocess_mode": "dynamic_filter",
            "downsample_factor": 10,
        }

    # 3. Ahmadieh 2023 Real Nottingham UR5 Static Dataset -> Convert once into unified standard single-file CSV
    ur5_dir = WORKSPACE_ROOT / "Ahmadieh_2023_Static_Friction" / "data"
    ur5_pos = ur5_dir / "Positions_reduced.csv"
    ur5_eff = ur5_dir / "Efforts_reduced.csv"
    ur5_vel = ur5_dir / "Velocities_reduced.csv"
    ur5_unified_csv = DATA_CACHE_DIR / "nottingham_ur5_real_static_standard.csv"

    if ur5_pos.exists() and ur5_eff.exists():
        if not ur5_unified_csv.exists():
            pos = np.loadtxt(ur5_pos, delimiter=",", dtype=np.float64)
            eff = np.loadtxt(ur5_eff, delimiter=",", dtype=np.float64)
            vel = np.loadtxt(ur5_vel, delimiter=",", dtype=np.float64) if ur5_vel.exists() else np.zeros_like(pos)
            valid = ~(np.all(pos == 0.0, axis=1) & np.all(eff == 0.0, axis=1))
            pos, vel, eff = pos[valid], vel[valid], eff[valid]
            pose_ids = infer_pose_clusters(pos, jump_threshold_rad=1e-2)
            n_rows = pos.shape[0]
            cols: Dict[str, np.ndarray] = {"time": np.arange(n_rows, dtype=np.float64) / 125.0}
            for j in range(6):
                cols[f"q{j+1}"] = pos[:, j]
            for j in range(6):
                cols[f"dq{j+1}"] = vel[:, j]
            for j in range(6):
                cols[f"ddq{j+1}"] = np.zeros(n_rows, dtype=np.float64)
            for j in range(6):
                cols[f"i{j+1}"] = eff[:, j]
            cols["pose_id"] = pose_ids
            pd.DataFrame(cols).to_csv(ur5_unified_csv, index=False, float_format="%.8f")

        catalog["ur5_nottingham_static_real"] = {
            "title": "Nottingham UR5 真实静态重力+静摩擦数据集 (Ahmadieh 2023, 125 Hz 电机电流)",
            "recommended_robot_id": "ur5_standard",
            "train_csv": ur5_unified_csv,
            "test_csv": None,
            "preprocess_mode": "auto",
        }

    # 4. Ahmadieh 2023 Synthetic UR5 Static Dataset (.npz -> unified standard CSV)
    ur5_syn_npz = ur5_dir / "synthetic_ur5_static.npz"
    ur5_syn_csv = DATA_CACHE_DIR / "synthetic_ur5_static_standard.csv"
    if ur5_syn_npz.exists():
        if not ur5_syn_csv.exists():
            arc = np.load(ur5_syn_npz)
            pos = arc["positions"]
            vel = arc["velocities"]
            curr = arc["currents"]
            pids = arc["pose_ids"]
            n_rows = pos.shape[0]
            cols_syn: Dict[str, np.ndarray] = {"time": np.arange(n_rows, dtype=np.float64) / 125.0}
            for j in range(6):
                cols_syn[f"q{j+1}"] = pos[:, j]
            for j in range(6):
                cols_syn[f"dq{j+1}"] = vel[:, j]
            for j in range(6):
                cols_syn[f"ddq{j+1}"] = np.zeros(n_rows, dtype=np.float64)
            for j in range(6):
                cols_syn[f"i{j+1}"] = curr[:, j]
            cols_syn["pose_id"] = pids
            pd.DataFrame(cols_syn).to_csv(ur5_syn_csv, index=False, float_format="%.8f")

        catalog["ur5_synthetic_static"] = {
            "title": "UR5 合成闭环静态基准数据集 (650路点×10采样=6500点, 含二次电流非线性与异方差噪声)",
            "recommended_robot_id": "ur5_standard",
            "train_csv": ur5_syn_csv,
            "test_csv": None,
            "preprocess_mode": "auto",
        }

    return catalog


def init_session_state() -> None:
    """Initialize global Streamlit session state once per browser session."""
    AlgorithmRegistry.discover_all(WORKSPACE_ROOT, WEB_ROOT)

    if "robot_configs" not in st.session_state:
        st.session_state.robot_configs = load_all_builtin_robot_configs(CONFIGS_DIR)

    if "active_robot_id" not in st.session_state:
        cfgs = st.session_state.robot_configs
        st.session_state.active_robot_id = "foxbot_a05_2" if "foxbot_a05_2" in cfgs else next(iter(cfgs))

    if "builtin_catalog" not in st.session_state:
        st.session_state.builtin_catalog = ensure_builtin_standard_csv_cache()

    if "train_dataset" not in st.session_state:
        st.session_state.train_dataset = None
        st.session_state.test_dataset = None
        st.session_state.validation_report = None
        # Auto-load default Foxbot dataset on first visit so dashboard works out-of-the-box
        cat = st.session_state.builtin_catalog
        if "foxbot_han2020_dynamic_100hz" in cat:
            item = cat["foxbot_han2020_dynamic_100hz"]
            rcfg = st.session_state.robot_configs[item["recommended_robot_id"]]
            ds_tr, rep_tr = load_and_validate_csv(item["train_csv"], rcfg)
            ds_te, _ = load_and_validate_csv(item["test_csv"], rcfg)
            st.session_state.train_dataset = ds_tr
            st.session_state.test_dataset = ds_te
            st.session_state.validation_report = rep_tr

    if "algo_queue" not in st.session_state:
        # Pre-populate comparison queue with Han 2020 (method_2_bpfc) & Ahmadieh 2023
        queue: List[Dict[str, Any]] = []
        for algo_cls in AlgorithmRegistry.list_algorithms():
            defaults = algo_cls.get_default_params()
            if algo_cls.algo_id == "han_2020_iterative_dynamic":
                defaults["method_variant"] = "method_2_bpfc"
                label = "Han 2020 (Method 2 + BPFC)"
            elif algo_cls.algo_id == "ahmadieh_2023_wls_mlp_static":
                label = "Ahmadieh 2023 (WLS + LM-MLPNN)"
            else:
                label = algo_cls.algo_name
            queue.append(
                {
                    "queue_id": f"{algo_cls.algo_id}_default",
                    "algo_id": algo_cls.algo_id,
                    "run_label": label,
                    "enabled": True,
                    "params": defaults,
                }
            )
        st.session_state.algo_queue = queue

    if "benchmark_runs" not in st.session_state:
        st.session_state.benchmark_runs = []

    if "last_archive_dir" not in st.session_state:
        st.session_state.last_archive_dir = None


def get_active_robot_config() -> RobotConfig:
    return st.session_state.robot_configs[st.session_state.active_robot_id]
