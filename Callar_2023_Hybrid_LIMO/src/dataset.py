"""Dataset loading (external real LIMODyn CSV/NPZ priority + synthetic fallback) and causal sub-sequence PyTorch Datasets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import EXTERNAL_DATA_DIR, SYNTHETIC_DATA_DIR, ExperimentConfig
from .features import build_full_feature_matrix, compute_rotational_history_encoding, select_ablation_features
from .limopa import (
    generate_cyclical_linear_trajectory,
    generate_limopa_trajectory,
    generate_non_limo_validation_trajectory,
)
from .rbd_identification import UpstreamRBDModel, filter_and_differentiate, optimize_excitation_trajectory
from .simulator_iiwa14 import KukaIIWA14LimoSimulator


def try_load_external_limodyn_csv_or_npz(external_dir: Path = EXTERNAL_DATA_DIR) -> Optional[Dict[str, np.ndarray]]:
    """Scan data/external/ for real KUKA LBR iiwa 14 proprioceptive recordings (CSV or NPZ)."""
    if not external_dir.exists():
        return None

    npz_files = sorted(external_dir.glob("*.npz"))
    for fpath in npz_files:
        data = np.load(fpath)
        if "q_meas" in data and "tau_meas" in data:
            q_meas = np.asarray(data["q_meas"], dtype=np.float64)
            tau_meas = np.asarray(data["tau_meas"], dtype=np.float64)
            dt = float(data["dt"]) if "dt" in data else 0.004
            t = np.asarray(data["t"], dtype=np.float64) if "t" in data else np.arange(len(q_meas)) * dt
            block_slices = (
                np.asarray(data["block_slices"], dtype=np.int64)
                if "block_slices" in data
                else _auto_partition_slices(len(q_meas), block_len=2000)
            )
            return {
                "source": f"external:{fpath.name}",
                "t": t,
                "dt": np.array(dt),
                "q_meas": q_meas,
                "tau_meas": tau_meas,
                "block_slices": block_slices,
            }

    csv_files = sorted(external_dir.glob("*.csv"))
    for fpath in csv_files:
        df = pd.read_csv(fpath)
        q_cols = [c for c in df.columns if c.lower().startswith(("q_", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "pos"))]
        tau_cols = [c for c in df.columns if c.lower().startswith(("tau_", "tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7", "trq", "torque"))]
        if len(q_cols) >= 7 and len(tau_cols) >= 7:
            q_meas = df[q_cols[:7]].to_numpy(dtype=np.float64)
            tau_meas = df[tau_cols[:7]].to_numpy(dtype=np.float64)
            if "time" in df.columns or "t" in df.columns:
                t_col = "time" if "time" in df.columns else "t"
                t = df[t_col].to_numpy(dtype=np.float64)
                dt = float(np.median(np.diff(t)))
            else:
                dt = 0.004
                t = np.arange(len(q_meas), dtype=np.float64) * dt
            return {
                "source": f"external:{fpath.name}",
                "t": t,
                "dt": np.array(dt),
                "q_meas": q_meas,
                "tau_meas": tau_meas,
                "block_slices": _auto_partition_slices(len(q_meas), block_len=2000),
            }

    return None


def _auto_partition_slices(total_len: int, block_len: int = 2000) -> np.ndarray:
    slices = []
    for s in range(0, total_len, block_len):
        e = min(s + block_len, total_len)
        if e - s >= 600:
            slices.append((s, e))
    return np.asarray(slices, dtype=np.int64)


def prepare_all_raw_datasets(cfg: ExperimentConfig, force_regenerate: bool = False) -> Dict[str, Path]:
    """Generate (or reuse cached) excitation, cyclical hysteresis, LIMOPA, and non-LIMO validation datasets."""
    out_dir = SYNTHETIC_DATA_DIR / cfg.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "excitation": out_dir / "excitation_dataset.npz",
        "hysteresis": out_dir / "cyclical_hysteresis_dataset.npz",
        "limopa": out_dir / "limopa_dataset.npz",
        "non_limo": out_dir / "non_limo_validation_dataset.npz",
    }

    if not force_regenerate and all(p.exists() for p in paths.values()):
        return paths

    sim = KukaIIWA14LimoSimulator(seed=cfg.seed)

    # 1. Optimized excitation trajectory for upstream RBD parametric regression (Fig. 3)
    exc = optimize_excitation_trajectory(
        duration_s=cfg.excitation_duration_s,
        dt=cfg.dt,
        n_harmonics=cfg.excitation_harmonics,
        n_iters=cfg.excitation_opt_iters,
        seed=cfg.seed,
    )
    sim_exc = sim.simulate(exc["q"], exc["dq"], exc["ddq"], dt=cfg.dt, add_noise=True, seed_offset=10)
    q_f, dq_f, ddq_f, tau_f = filter_and_differentiate(
        sim_exc["q_meas"], sim_exc["tau_meas"], dt=cfg.dt, cutoff_hz=cfg.filter_cutoff_hz, order=cfg.filter_order
    )
    np.savez_compressed(
        paths["excitation"],
        t=exc["t"],
        dt=cfg.dt,
        q_true=exc["q"],
        q_meas=sim_exc["q_meas"],
        tau_meas=sim_exc["tau_meas"],
        tau_true_clean=sim_exc["tau_true_clean"],
        q_filt=q_f,
        dq_filt=dq_f,
        ddq_filt=ddq_f,
        tau_filt=tau_f,
        ee_pos=exc["ee_pos"],
        cond_kb_traj=exc["cond_kb"],
        cond_kb_eq_traj=exc["cond_kb_equilibrated"],
    )

    # 2. Common cyclical linear trajectory in [-10 deg, +10 deg] for joint hysteresis loops (Fig. 1)
    cyc = generate_cyclical_linear_trajectory(dt=cfg.dt, amplitude_deg=10.0, period_s=6.0, n_cycles=2)
    sim_cyc = sim.simulate(cyc["q"], cyc["dq_true"], cyc["ddq_true"], dt=cfg.dt, add_noise=True, seed_offset=20)
    qc_f, dqc_f, ddqc_f, tauc_f = filter_and_differentiate(
        sim_cyc["q_meas"], sim_cyc["tau_meas"], dt=cfg.dt, cutoff_hz=cfg.filter_cutoff_hz, order=cfg.filter_order
    )
    np.savez_compressed(
        paths["hysteresis"],
        t=cyc["t"],
        dt=cfg.dt,
        q_true=cyc["q"],
        q_meas=sim_cyc["q_meas"],
        tau_meas=sim_cyc["tau_meas"],
        tau_true_clean=sim_cyc["tau_true_clean"],
        q_filt=qc_f,
        dq_filt=dqc_f,
        ddq_filt=ddqc_f,
        tau_filt=tauc_f,
    )

    # 3. LIMOPA dataset: external real data if present, else Algorithm 1 + high-fidelity simulator
    ext = try_load_external_limodyn_csv_or_npz()
    if ext is not None:
        dt_limo = float(ext["dt"])
        slices_list = [tuple(map(int, row)) for row in ext["block_slices"]]
        ql_f, dql_f, ddql_f, taul_f = filter_and_differentiate(
            ext["q_meas"],
            ext["tau_meas"],
            dt=dt_limo,
            cutoff_hz=cfg.filter_cutoff_hz,
            order=cfg.filter_order,
            segment_slices=slices_list,
        )
        np.savez_compressed(
            paths["limopa"],
            source=ext["source"],
            t=ext["t"],
            dt=dt_limo,
            q_meas=ext["q_meas"],
            tau_meas=ext["tau_meas"],
            q_filt=ql_f,
            dq_filt=dql_f,
            ddq_filt=ddql_f,
            tau_filt=taul_f,
            block_slices=ext["block_slices"],
            phase_mask=np.ones(len(ql_f), dtype=np.int8),
        )
    else:
        limo = generate_limopa_trajectory(cfg)
        sim_limo = sim.simulate(
            limo["q"],
            limo["dq_true"],
            limo["ddq_true"],
            dt=cfg.dt,
            add_noise=True,
            seed_offset=30,
        )
        ql_f, dql_f, ddql_f, taul_f = filter_and_differentiate(
            sim_limo["q_meas"],
            sim_limo["tau_meas"],
            dt=cfg.dt,
            cutoff_hz=cfg.filter_cutoff_hz,
            order=cfg.filter_order,
        )
        np.savez_compressed(
            paths["limopa"],
            source="synthetic_limopa",
            t=limo["t"],
            dt=cfg.dt,
            q_true=limo["q"],
            q_meas=sim_limo["q_meas"],
            tau_meas=sim_limo["tau_meas"],
            tau_true_clean=sim_limo["tau_true_clean"],
            q_filt=ql_f,
            dq_filt=dql_f,
            ddq_filt=ddql_f,
            tau_filt=taul_f,
            ee_pos=limo["ee_pos"],
            phase_mask=limo["phase_mask"],
            scaffolds=limo["scaffolds"],
            block_slices=limo["block_slices"],
        )

    # 4. Out-of-distribution large-amplitude decreasing-frequency non-LIMO validation trajectory
    val = generate_non_limo_validation_trajectory(duration_s=cfg.non_limo_duration_s, dt=cfg.dt, seed=cfg.seed + 99)
    sim_val = sim.simulate(val["q"], val["dq_true"], val["ddq_true"], dt=cfg.dt, add_noise=True, seed_offset=40)
    qv_f, dqv_f, ddqv_f, tauv_f = filter_and_differentiate(
        sim_val["q_meas"], sim_val["tau_meas"], dt=cfg.dt, cutoff_hz=cfg.filter_cutoff_hz, order=cfg.filter_order
    )
    np.savez_compressed(
        paths["non_limo"],
        t=val["t"],
        dt=cfg.dt,
        q_true=val["q"],
        q_meas=sim_val["q_meas"],
        tau_meas=sim_val["tau_meas"],
        tau_true_clean=sim_val["tau_true_clean"],
        q_filt=qv_f,
        dq_filt=dqv_f,
        ddq_filt=ddqv_f,
        tau_filt=tauv_f,
        ee_pos=val["ee_pos"],
    )

    return paths


@dataclass
class SplitFeatureBundle:
    """Precomputed 35-dim features, RBD torques, filtered target torques, and aligned block/target indices."""

    t: np.ndarray
    dt: float
    x_full_35: np.ndarray       # (N, 35) float32
    tau_rbd: np.ndarray         # (N, 7) float32
    tau_filt: np.ndarray        # (N, 7) float32
    block_slices: np.ndarray    # (B, 2) int64
    train_blocks: np.ndarray    # (B_train,) int64
    test_blocks: np.ndarray     # (B_test,) int64
    train_target_indices: np.ndarray
    eval_train_target_indices: np.ndarray
    eval_test_target_indices: np.ndarray

    # Non-LIMO OOD validation arrays
    val_t: np.ndarray
    val_x_full_35: np.ndarray
    val_tau_rbd: np.ndarray
    val_tau_filt: np.ndarray
    eval_val_target_indices: np.ndarray


def _partition_into_subsequences(total_len: int, subseq_len: int = 900, min_len: int = 560) -> np.ndarray:
    """Partition continuous trajectory into non-overlapping contiguous sub-sequences (Section III-D).

    Reserves one 5500-step (~22 s at 250 Hz) contiguous sub-sequence in the test split
    for continuous 20-second Fig. 7 visualization, and partitions the rest into 900-step blocks
    (~4 blocks per scaffold exploration phase, matching paper's multi-subsequence-per-pose 80/20 split).
    """
    slices = []
    fig7_len = min(5500, total_len // 20)
    mid_start = (total_len // 2 // subseq_len) * subseq_len

    cursor = 0
    while cursor < total_len:
        if cursor == mid_start and (cursor + fig7_len <= total_len) and fig7_len >= min_len:
            slices.append((cursor, cursor + fig7_len))
            cursor += fig7_len
            continue
        end = min(cursor + subseq_len, total_len)
        if end - cursor >= min_len:
            slices.append((cursor, end))
        cursor = end
    return np.asarray(slices, dtype=np.int64)


def build_feature_bundle(
    limopa_npz_path: Path,
    non_limo_npz_path: Path,
    rbd_model: UpstreamRBDModel,
    cfg: ExperimentConfig,
    max_seq_len: int = 500,
) -> SplitFeatureBundle:
    """Compute r, tau_RBD, x_full_35, and 80/20 sub-sequence split preserving intra-sequence chronology."""
    limo = np.load(limopa_npz_path)
    val = np.load(non_limo_npz_path)

    q_l = limo["q_filt"]
    dq_l = limo["dq_filt"]
    ddq_l = limo["ddq_filt"]
    tau_l = limo["tau_filt"]
    t_l = limo["t"]
    dt = float(limo["dt"])

    # Partition continuous trajectory into non-overlapping sub-sequences > max_seq_len (Section III-D)
    block_slices = _partition_into_subsequences(q_l.shape[0], subseq_len=900, min_len=max_seq_len + 60)

    # Compute rotational history encoding r across continuous trajectory
    r_l = compute_rotational_history_encoding(
        q_l, clip_deg=cfg.r_clip_deg, deadband_rad=cfg.r_deadband_rad
    )
    tau_rbd_l = rbd_model.predict(q_l, dq_l, ddq_l)
    x_full_l = build_full_feature_matrix(q_l, dq_l, ddq_l, r_l, tau_rbd_l)

    # Shuffle sub-sequence blocks into 80% train / 20% test, ensuring the long Fig. 7 block is in test_blocks
    n_blocks = block_slices.shape[0]
    lengths = block_slices[:, 1] - block_slices[:, 0]
    fig7_block_idx = int(np.argmax(lengths))

    rng = np.random.default_rng(cfg.seed)
    other_blocks = np.array([i for i in range(n_blocks) if i != fig7_block_idx], dtype=np.int64)
    rng.shuffle(other_blocks)

    n_train = max(1, int(round(cfg.train_ratio * n_blocks)))
    if n_train >= n_blocks:
        n_train = n_blocks - 1
    train_blocks = np.sort(other_blocks[:n_train])
    test_blocks = np.concatenate([[fig7_block_idx], np.sort(other_blocks[n_train:])])

    def collect_targets(blocks: np.ndarray, stride: int) -> np.ndarray:
        idxs = []
        for b_idx in blocks:
            s, e = int(block_slices[b_idx, 0]), int(block_slices[b_idx, 1])
            if e - s >= max_seq_len:
                idxs.append(np.arange(s + max_seq_len - 1, e, stride, dtype=np.int64))
        if not idxs:
            raise RuntimeError(f"No block had length >= max_seq_len ({max_seq_len}).")
        return np.concatenate(idxs, axis=0)

    train_targets = collect_targets(train_blocks, stride=cfg.window_stride_train)
    eval_train_targets = collect_targets(train_blocks, stride=cfg.window_stride_eval)
    eval_test_targets = collect_targets(test_blocks, stride=cfg.window_stride_eval)

    # Process non-LIMO out-of-distribution validation set
    q_v = val["q_filt"]
    dq_v = val["dq_filt"]
    ddq_v = val["ddq_filt"]
    tau_v = val["tau_filt"]
    t_v = val["t"]
    r_v = compute_rotational_history_encoding(
        q_v, clip_deg=cfg.r_clip_deg, deadband_rad=cfg.r_deadband_rad
    )
    tau_rbd_v = rbd_model.predict(q_v, dq_v, ddq_v)
    x_full_v = build_full_feature_matrix(q_v, dq_v, ddq_v, r_v, tau_rbd_v)
    eval_val_targets = np.arange(max_seq_len - 1, q_v.shape[0], cfg.window_stride_eval, dtype=np.int64)

    return SplitFeatureBundle(
        t=t_l,
        dt=dt,
        x_full_35=x_full_l,
        tau_rbd=tau_rbd_l.astype(np.float32),
        tau_filt=tau_l.astype(np.float32),
        block_slices=block_slices,
        train_blocks=train_blocks,
        test_blocks=test_blocks,
        train_target_indices=train_targets,
        eval_train_target_indices=eval_train_targets,
        eval_test_target_indices=eval_test_targets,
        val_t=t_v,
        val_x_full_35=x_full_v,
        val_tau_rbd=tau_rbd_v.astype(np.float32),
        val_tau_filt=tau_v.astype(np.float32),
        eval_val_target_indices=eval_val_targets,
    )


class CausalIDMDataset(Dataset):
    """Zero-copy sliding-window PyTorch Dataset returning (x_input, tau_rbd_t, tau_meas_t)."""

    def __init__(
        self,
        x_selected: np.ndarray,
        tau_rbd: np.ndarray,
        tau_filt: np.ndarray,
        target_indices: np.ndarray,
        seq_len: int = 1,
    ):
        super().__init__()
        self.x = torch.as_tensor(np.ascontiguousarray(x_selected), dtype=torch.float32)
        self.tau_rbd = torch.as_tensor(np.ascontiguousarray(tau_rbd), dtype=torch.float32)
        self.tau_filt = torch.as_tensor(np.ascontiguousarray(tau_filt), dtype=torch.float32)
        self.target_indices = np.asarray(target_indices, dtype=np.int64)
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return int(self.target_indices.shape[0])

    def __getitem__(self, idx: int):
        t = int(self.target_indices[idx])
        if self.seq_len == 1:
            x_item = self.x[t]  # (d_in,)
        else:
            x_item = self.x[t - self.seq_len + 1 : t + 1]  # (T, d_in)
        return x_item, self.tau_rbd[t], self.tau_filt[t]


def compute_training_normalization_stats(
    bundle: SplitFeatureBundle,
    ablation_mode: str,
    use_residual_target: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Z-score mean and std exclusively over all samples in the training blocks (Section III-B5)."""
    train_sample_idxs = []
    for b_idx in bundle.train_blocks:
        s, e = int(bundle.block_slices[b_idx, 0]), int(bundle.block_slices[b_idx, 1])
        train_sample_idxs.append(np.arange(s, e, dtype=np.int64))
    all_train_idx = np.concatenate(train_sample_idxs, axis=0)

    x_train = select_ablation_features(bundle.x_full_35[all_train_idx], ablation_mode)
    if use_residual_target:
        y_train = bundle.tau_filt[all_train_idx] - bundle.tau_rbd[all_train_idx]
    else:
        y_train = bundle.tau_filt[all_train_idx]

    x_mean = np.mean(x_train, axis=0).astype(np.float32)
    x_std = np.maximum(np.std(x_train, axis=0), 1e-6).astype(np.float32)
    y_mean = np.mean(y_train, axis=0).astype(np.float32)
    y_std = np.maximum(np.std(y_train, axis=0), 1e-6).astype(np.float32)
    return x_mean, x_std, y_mean, y_std
