"""Standard In-Memory Dataset Model and Unified CSV Reader / Writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from .robot_config import RobotConfig


@dataclass
class StandardRobotDataset:
    """Canonical in-memory representation of dynamic or static robot identification data."""

    time: np.ndarray               # (M,) float64, unit: s
    q: np.ndarray                  # (M, n) float64, unit: rad
    dq: np.ndarray                 # (M, n) float64, unit: rad/s
    ddq: np.ndarray                # (M, n) float64, unit: rad/s^2
    tau: np.ndarray                # (M, n) float64, unit: N·m
    current: np.ndarray            # (M, n) float64, unit: A
    pose_id: np.ndarray            # (M,) int64 (-1 if continuous dynamic, >=0 if static clusters)
    dof: int
    fs_hz: float
    data_mode: str                 # "dynamic" | "static"
    native_domain: str             # "torque" | "current" | "both"
    dataset_name: str = "unnamed"
    extra: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.q.shape[0])

    @property
    def has_repeated_pose_clusters(self) -> bool:
        """Return True if pose_id defines valid static clusters with >= 2 samples per pose on average."""
        if self.pose_id is None or len(self.pose_id) == 0:
            return False
        valid = self.pose_id >= 0
        if not np.any(valid):
            return False
        _, counts = np.unique(self.pose_id[valid], return_counts=True)
        return bool(np.median(counts) >= 2)

    @property
    def is_effectively_static(self) -> bool:
        """Heuristic check whether velocities and accelerations are essentially zero."""
        max_dq = float(np.max(np.abs(self.dq))) if self.dq.size > 0 else 0.0
        max_ddq = float(np.max(np.abs(self.ddq))) if self.ddq.size > 0 else 0.0
        return self.data_mode == "static" or (max_dq < 1e-2 and max_ddq < 5e-2)

    def refresh_electromechanical_conversion(self, robot_config: RobotConfig) -> StandardRobotDataset:
        """Re-compute derived tau or current when RobotConfig drive parameters are modified in UI."""
        tau_new = self.tau.copy()
        curr_new = self.current.copy()
        if self.native_domain == "current":
            tau_new = robot_config.current_to_torque(curr_new)
        elif self.native_domain == "torque":
            curr_new = robot_config.torque_to_current(tau_new)
        return StandardRobotDataset(
            time=self.time.copy(),
            q=self.q.copy(),
            dq=self.dq.copy(),
            ddq=self.ddq.copy(),
            tau=tau_new,
            current=curr_new,
            pose_id=self.pose_id.copy(),
            dof=self.dof,
            fs_hz=self.fs_hz,
            data_mode=self.data_mode,
            native_domain=self.native_domain,
            dataset_name=self.dataset_name,
            extra={k: v.copy() for k, v in self.extra.items()},
        )

    def subset(self, indices: np.ndarray, suffix: str = "") -> StandardRobotDataset:
        """Slice dataset along sample axis."""
        idx = np.asarray(indices, dtype=np.int64)
        extra_sub = {
            k: (v[idx].copy() if len(v) == self.n_samples else v.copy())
            for k, v in self.extra.items()
        }
        return StandardRobotDataset(
            time=self.time[idx].copy(),
            q=self.q[idx].copy(),
            dq=self.dq[idx].copy(),
            ddq=self.ddq[idx].copy(),
            tau=self.tau[idx].copy(),
            current=self.current[idx].copy(),
            pose_id=self.pose_id[idx].copy(),
            dof=self.dof,
            fs_hz=self.fs_hz,
            data_mode=self.data_mode,
            native_domain=self.native_domain,
            dataset_name=f"{self.dataset_name}{suffix}",
            extra=extra_sub,
        )

    def split_train_test(
        self,
        train_ratio: float = 0.75,
        seed: int = 42,
        shuffle_for_static: bool = True,
    ) -> Tuple[StandardRobotDataset, StandardRobotDataset]:
        """Split dataset into train and test subsets (random stratified/sample split for static, contiguous or strided for dynamic)."""
        n = self.n_samples
        n_train = max(1, min(n - 1, int(round(n * train_ratio))))
        if self.data_mode == "static" and shuffle_for_static:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            tr_idx = np.sort(perm[:n_train])
            te_idx = np.sort(perm[n_train:])
        else:
            tr_idx = np.arange(0, n_train, dtype=np.int64)
            te_idx = np.arange(n_train, n, dtype=np.int64)
        return self.subset(tr_idx, "_train"), self.subset(te_idx, "_test")

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to canonical standard CSV DataFrame."""
        cols: dict[str, np.ndarray] = {"time": self.time}
        for j in range(self.dof):
            cols[f"q{j+1}"] = self.q[:, j]
        for j in range(self.dof):
            cols[f"dq{j+1}"] = self.dq[:, j]
        for j in range(self.dof):
            cols[f"ddq{j+1}"] = self.ddq[:, j]
        for j in range(self.dof):
            cols[f"tau{j+1}"] = self.tau[:, j]
        for j in range(self.dof):
            cols[f"i{j+1}"] = self.current[:, j]
        cols["pose_id"] = self.pose_id
        for k, arr in self.extra.items():
            if arr.ndim == 2 and arr.shape[1] == self.dof and arr.shape[0] == self.n_samples:
                for j in range(self.dof):
                    cols[f"{k}{j+1}"] = arr[:, j]
        return pd.DataFrame(cols)

    def save_csv(self, csv_path: str | Path) -> Path:
        """Write canonical CSV to disk."""
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False, float_format="%.8f")
        return path
