"""Data loading, 125 Hz steady-state sample extraction, pose clustering,
train/test/val splitting, and high-fidelity synthetic UR5 static data generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from .ur5_kinematics_gravity import (
    UR5PhysicalParams,
    compute_gravity_regressors,
    numerical_gravity_vector,
)


@dataclass
class StaticRobotDataset:
    """Container for static UR5 identification data."""

    positions: np.ndarray          # (N, 6) joint angles in rad
    velocities: np.ndarray         # (N, 6) joint angular velocities in rad/s (~0)
    currents: np.ndarray           # (N, 6) joint motor currents in A
    pose_ids: np.ndarray           # (N,) integer waypoint/pose cluster ID for each sample
    source_name: str               # 'nottingham_ur5_real' or 'synthetic_ur5'
    true_gravity_currents: Optional[np.ndarray] = None   # (N, 6) ground-truth if synthetic
    true_friction_currents: Optional[np.ndarray] = None  # (N, 6) ground-truth if synthetic


@dataclass
class DataSplitIndices:
    """75% train / 20% test / 5% validation index split."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    val_idx: np.ndarray


def infer_pose_clusters(positions: np.ndarray, jump_threshold_rad: float = 1e-2) -> np.ndarray:
    """Assign each consecutive steady-state sample to a pose cluster ID.

    In the UR5 experiment (125 Hz with >=95 ms pause per waypoint), ~10 consecutive
    static samples belong to each stationary pose. Pose boundaries correspond to step
    changes ||q[k] - q[k-1]||_2 > jump_threshold_rad.
    """
    pos = np.asarray(positions, dtype=np.float64)
    if pos.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if pos.shape[0] == 1:
        return np.zeros(1, dtype=np.int64)
    diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    is_jump = (diffs > jump_threshold_rad).astype(np.int64)
    return np.concatenate([[0], np.cumsum(is_jump)])


def extract_steady_state_samples(
    raw_positions: np.ndarray,
    raw_velocities: np.ndarray,
    raw_currents: np.ndarray,
    fs_hz: float = 125.0,
    vel_tol_rad_s: float = 1e-4,
    acc_tol_rad_s2: float = 5e-3,
    samples_per_pose: int = 10,
) -> StaticRobotDataset:
    """Extract consecutive static samples (dot_q = 0, ddot_q = 0) from 125 Hz continuous logs.

    Implements Section IV-A/B: at 125 Hz (dt = 8 ms), a >= 95 ms dwell yields at least
    10 consecutive static samples per waypoint.
    """
    pos = np.asarray(raw_positions, dtype=np.float64)
    vel = np.asarray(raw_velocities, dtype=np.float64)
    cur = np.asarray(raw_currents, dtype=np.float64)

    dt = 1.0 / float(fs_hz)
    acc = np.zeros_like(vel)
    if len(vel) > 1:
        acc[1:] = np.diff(vel, axis=0) / dt
        acc[0] = acc[1]

    is_static = (np.max(np.abs(vel), axis=1) <= vel_tol_rad_s) & (
        np.max(np.abs(acc), axis=1) <= acc_tol_rad_s2
    )

    # Locate contiguous static segments
    padded = np.concatenate([[False], is_static, [False]])
    starts = np.where(padded[1:] & (~padded[:-1]))[0]
    ends = np.where((~padded[1:]) & padded[:-1])[0]

    sel_pos, sel_vel, sel_cur, sel_pose = [], [], [], []
    pose_counter = 0
    for s, e in zip(starts, ends):
        seg_len = e - s
        if seg_len >= samples_per_pose:
            # Take the middle/settled window of `samples_per_pose` consecutive samples
            offset = (seg_len - samples_per_pose) // 2
            sl = slice(s + offset, s + offset + samples_per_pose)
            sel_pos.append(pos[sl])
            sel_vel.append(vel[sl])
            sel_cur.append(cur[sl])
            sel_pose.append(np.full(samples_per_pose, pose_counter, dtype=np.int64))
            pose_counter += 1

    if not sel_pos:
        raise ValueError("No steady-state segments of sufficient length found in raw data.")

    return StaticRobotDataset(
        positions=np.vstack(sel_pos),
        velocities=np.vstack(sel_vel),
        currents=np.vstack(sel_cur),
        pose_ids=np.concatenate(sel_pose),
        source_name="extracted_125hz_steady_state",
    )


def load_nottingham_ur5_csv(
    data_dir: Path | str,
    drop_zero_padding_rows: bool = True,
) -> StaticRobotDataset:
    """Load official University of Nottingham UR5 public CSV files (Ref. [56]).

    Files:
        - Positions_reduced.csv (rad)
        - Velocities_reduced.csv (rad/s)
        - Efforts_reduced.csv (motor currents in A)
    """
    dpath = Path(data_dir)
    pos_file = dpath / "Positions_reduced.csv"
    vel_file = dpath / "Velocities_reduced.csv"
    eff_file = dpath / "Efforts_reduced.csv"

    if not (pos_file.exists() and eff_file.exists()):
        raise FileNotFoundError(
            f"Missing UR5 CSV files in {dpath}. Expected Positions_reduced.csv and Efforts_reduced.csv."
        )

    pos = np.loadtxt(pos_file, delimiter=",", dtype=np.float64)
    eff = np.loadtxt(eff_file, delimiter=",", dtype=np.float64)
    if vel_file.exists():
        vel = np.loadtxt(vel_file, delimiter=",", dtype=np.float64)
    else:
        vel = np.zeros_like(pos)

    if drop_zero_padding_rows:
        valid_mask = ~(np.all(pos == 0.0, axis=1) & np.all(eff == 0.0, axis=1))
        pos = pos[valid_mask]
        vel = vel[valid_mask]
        eff = eff[valid_mask]

    pose_ids = infer_pose_clusters(pos, jump_threshold_rad=1e-2)
    return StaticRobotDataset(
        positions=pos,
        velocities=vel,
        currents=eff,
        pose_ids=pose_ids,
        source_name="nottingham_ur5_real",
    )


def solve_motor_current_from_torque(
    torque: np.ndarray,
    k2: float,
    k1: float,
    k0: float,
) -> np.ndarray:
    """Invert tau = k2 * i^2 * sign(i) + k1 * i + k0 for motor current i (Eq. 16).

    Assumes k1 > 0 and k2 >= 0 so that tau(i) is strictly monotonically increasing.
    """
    rhs = np.asarray(torque, dtype=np.float64) - float(k0)
    sgn = np.sign(rhs)
    abs_rhs = np.abs(rhs)
    if abs(k2) < 1e-12:
        return rhs / float(k1)
    # k2 * |i|^2 + k1 * |i| - |rhs| = 0  =>  |i| = (-k1 + sqrt(k1^2 + 4*k2*|rhs|)) / (2*k2)
    disc = float(k1) ** 2 + 4.0 * float(k2) * abs_rhs
    abs_i = (-float(k1) + np.sqrt(np.maximum(disc, 0.0))) / (2.0 * float(k2))
    return sgn * abs_i


def generate_synthetic_ur5_static_data(
    n_waypoints: int = 650,
    samples_per_pose: int = 10,
    seed: int = 42,
) -> StaticRobotDataset:
    """Generate high-fidelity synthetic UR5 static dataset with ground-truth separation.

    Includes:
    1. 650 persistently excited 6-DoF waypoints, 10 consecutive static samples per pose;
    2. Exact UR5 DH potential-energy partial derivatives G(q) (G_1 = G_6 = 0);
    3. Multi-joint coupled nonlinear static friction tau_f(q_2, q_3, q_4, q_5) across all 6 joints;
    4. Nonlinear quadratic torque-current mapping tau_i = K2_i * i_i^2 * sign(i_i) + K1_i * i_i + K0_i;
    5. Heteroscedastic pose-dependent measurement noise (validating WLS weighting).
    """
    rng = np.random.default_rng(seed)
    params = UR5PhysicalParams()

    # Link CoMs obeying Eq. (2) sparsity structure (in meters)
    com_local = np.array(
        [
            [0.0, -0.02, 0.0],      # Link 1: [0, ry1, rz1]
            [0.21, 0.0, 0.11],      # Link 2: [rx2, 0, rz2]
            [0.19, 0.0, 0.02],      # Link 3: [rx3, 0, rz3]
            [0.0, 0.0, 0.02],       # Link 4: [0, ry4, rz4]
            [0.0, -0.01, 0.02],     # Link 5: [0, ry5, rz5]
            [0.0, 0.0, -0.02],      # Link 6: [0, 0, rz6]
        ],
        dtype=np.float64,
    )

    # Motor parameters (K1_i in Nm/A, K2_i >= 0 in Nm/A^2, K0_i in Nm)
    K1 = np.array([14.0, 18.5, 15.0, 8.5, 8.5, 8.0], dtype=np.float64)
    K2 = np.array([0.45, 0.75, 0.55, 0.30, 0.30, 0.25], dtype=np.float64)
    K0 = np.array([0.03, -0.45, 0.85, -0.10, 0.02, -0.02], dtype=np.float64)

    waypoints = rng.uniform(
        low=[-np.pi, -2.6, -2.5, -2.8, -2.8, -np.pi],
        high=[np.pi, 0.4, 2.5, 2.8, 2.8, np.pi],
        size=(n_waypoints, 6),
    )

    N = n_waypoints * samples_per_pose
    positions = np.zeros((N, 6), dtype=np.float64)
    velocities = np.zeros((N, 6), dtype=np.float64)
    currents = np.zeros((N, 6), dtype=np.float64)
    grav_currents = np.zeros((N, 6), dtype=np.float64)
    fric_currents = np.zeros((N, 6), dtype=np.float64)
    pose_ids = np.repeat(np.arange(n_waypoints, dtype=np.int64), samples_per_pose)

    for m in range(n_waypoints):
        q_wp = waypoints[m]
        g_tau = numerical_gravity_vector(q_wp, com_local, params)
        q2, q3, q4, q5 = q_wp[1], q_wp[2], q_wp[3], q_wp[4]

        # Smooth multi-joint coupled static friction torques (Nm) depending on (q2, q3, q4, q5)
        tau_f = np.array(
            [
                1.15 * np.tanh(0.8 * q2 - 0.5 * q3) + 0.35 * np.sin(q4 + q5),
                2.80 * np.tanh(0.6 * np.cos(q2) + 0.7 * np.sin(q3)) + 0.65 * np.cos(q4 - 0.5 * q5),
                0.75 * np.sin(q2 + q3) + 0.45 * np.tanh(q4 * q5 * 0.3),
                0.55 * np.tanh(0.9 * q3 + 0.6 * q4) + 0.25 * np.cos(q2 + q5),
                0.45 * np.sin(0.7 * q2 - q4) + 0.30 * np.tanh(q5),
                0.25 * np.tanh(0.5 * q3 - 0.4 * q5) + 0.12 * np.sin(q2 + q4),
            ],
            dtype=np.float64,
        )

        i_grav_wp = np.array(
            [solve_motor_current_from_torque(g_tau[j], K2[j], K1[j], K0[j]) for j in range(6)],
            dtype=np.float64,
        )
        i_tot_wp = np.array(
            [
                solve_motor_current_from_torque(g_tau[j] + tau_f[j], K2[j], K1[j], K0[j])
                for j in range(6)
            ],
            dtype=np.float64,
        )

        # Heteroscedastic measurement noise std across poses (larger under high load poses)
        pose_noise_scale = 0.002 + 0.008 * (0.5 + 0.5 * np.abs(np.cos(q2)))
        sl = slice(m * samples_per_pose, (m + 1) * samples_per_pose)
        positions[sl] = q_wp + rng.normal(0.0, 1e-5, size=(samples_per_pose, 6))
        grav_currents[sl] = i_grav_wp
        fric_currents[sl] = i_tot_wp - i_grav_wp
        currents[sl] = i_tot_wp + rng.normal(
            0.0, pose_noise_scale, size=(samples_per_pose, 6)
        )

    return StaticRobotDataset(
        positions=positions,
        velocities=velocities,
        currents=currents,
        pose_ids=pose_ids,
        source_name="synthetic_ur5",
        true_gravity_currents=grav_currents,
        true_friction_currents=fric_currents,
    )


def create_train_test_val_split(
    n_samples: int,
    train_ratio: float = 0.75,
    test_ratio: float = 0.20,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> DataSplitIndices:
    """Create reproducible 75% train / 20% test / 5% validation split (Section IV-C)."""
    if not np.isclose(train_ratio + test_ratio + val_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_train = int(round(n_samples * train_ratio))
    n_test = int(round(n_samples * test_ratio))
    train_idx = np.sort(perm[:n_train])
    test_idx = np.sort(perm[n_train : n_train + n_test])
    val_idx = np.sort(perm[n_train + n_test :])
    return DataSplitIndices(train_idx=train_idx, test_idx=test_idx, val_idx=val_idx)
