"""External CSV Loader and High-Fidelity Synthetic Benchmark Database Generator
for UR5 (6-DOF) and Franka Emika Panda (7-DOF).

Database specification (Section V-B & Section V-C):
  - 13 distinct trajectories per robot:
      * Trajectory 1          -> Identification set
      * Trajectory 2..5       -> Validation set (VT1..VT4)
      * Trajectory 6..9       -> BPNN Set 1 (9:1 train/val for UR5; 8:2 train/val for Panda)
      * Trajectory 10..13     -> Testing Set 2 (Test1..Test4)
  - Each trajectory is executed 10 times repeatedly (UR5: 2500 x 10 samples at 8 ms; Panda: 3000 x 10 samples at 10 ms).

Priority rule:
  1. Checks `data/<robot_lower>/` for external real CSV files (`traj_01.csv`..`traj_13.csv` or `external_*.csv`).
  2. If external CSVs are absent, synthesizes and caches `.npz` (plus representative `.csv` exports)
     using physically feasible rigid-body dynamics + Stribeck friction + smooth unmodeled nonlinear
     harmonic-drive/load-coupled friction + inter-joint correlated noise & occasional outlier disturbances,
     passing all raw measurements through the exact platform-specific Butterworth + central-difference pipeline.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .robots import RobotConfig
from .base_parameters import BaseParameterStructure
from .kinematics_dynamics import compute_inertial_standard_regressor
from .stribeck import evaluate_stribeck_all
from .trajectory import generate_trajectory_suite, evaluate_fourier_trajectory
from .signal_processing import process_ur5_raw_signals, process_panda_raw_signals


@dataclass
class TrajectoryGroup:
    """Stores N_rep repetitions of a single reference trajectory (shape: n_repeats x m x dof)."""
    name: str          # e.g. 'Traj1', 'VT1', 'BPNN1', 'Test1'
    traj_index: int    # 1..13
    t: np.ndarray      # shape (m,)
    q: np.ndarray      # shape (n_repeats, m, dof)
    dq: np.ndarray     # shape (n_repeats, m, dof)
    ddq: np.ndarray    # shape (n_repeats, m, dof)
    tau: np.ndarray    # shape (n_repeats, m, dof)
    source: str = "synthetic"

    def stacked(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Stack all repetitions into (n_repeats * m, dof) arrays."""
        r, m, n = self.q.shape
        return (
            self.q.reshape(r * m, n),
            self.dq.reshape(r * m, n),
            self.ddq.reshape(r * m, n),
            self.tau.reshape(r * m, n),
        )


@dataclass
class RobotDatabase:
    robot_name: str
    dof: int
    n_repeats: int
    trajectories: List[TrajectoryGroup]  # length 13 (indices 0..12 -> Traj 1..13)
    source: str                          # 'external_csv' or 'synthetic'

    @property
    def ident_traj(self) -> TrajectoryGroup:
        return self.trajectories[0]

    @property
    def vt_trajs(self) -> List[TrajectoryGroup]:
        return self.trajectories[1:5]

    @property
    def bpnn_train_trajs(self) -> List[TrajectoryGroup]:
        return self.trajectories[5:9]

    @property
    def test_trajs(self) -> List[TrajectoryGroup]:
        return self.trajectories[9:13]


def _unmodeled_nonlinear_friction(robot: RobotConfig, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
    """Realistic unmodeled joint friction discrepancy delta_f(dq_i, ddq_i) capturing:
      1. Direction-dependent harmonic-drive asymmetry proportional to even (dq_i)^2 (orthogonal to odd Stribeck)
      2. Stick-slip / acceleration-deceleration hysteresis loop depending on (dq_i, ddq_i)
      3. Low-speed presliding nonlinear transition
    These physical effects motivate Eq. (28) features [dq_i, (dq_i)^2, ddq_i, F_ri] in the 4-10-1 BPNN.
    """
    n = robot.dof
    if robot.name == "UR5":
        asym_quad = np.array([0.55, 0.80, 0.22, 0.28, 0.26, 0.22])
        hyst_gain = np.array([0.75, 1.10, 0.30, 0.38, 0.35, 0.30])
        preslide_hyst = np.array([0.32, 0.45, 0.14, 0.16, 0.15, 0.13])
    else:
        asym_quad = np.array([0.075, 0.115, 0.055, 0.080, 0.052, 0.045, 0.028])
        hyst_gain = np.array([0.095, 0.145, 0.070, 0.095, 0.065, 0.055, 0.035])
        preslide_hyst = np.array([0.040, 0.060, 0.030, 0.040, 0.028, 0.024, 0.015])

    assert len(asym_quad) == n
    # Even velocity-squared directional asymmetry (centered only partially by dynamic trajectories)
    term_asym = asym_quad[None, :] * ((dq ** 2) - 0.35)
    # Velocity-acceleration hysteresis loop (differs between speeding up vs slowing down at identical dq)
    term_hyst = hyst_gain[None, :] * np.tanh(3.0 * dq) * np.tanh(0.45 * ddq)
    # Low-speed stick-slip acceleration drag
    term_stick_slip = preslide_hyst[None, :] * ddq * np.exp(-3.5 * (dq ** 2))
    return term_asym + term_hyst + term_stick_slip


def _build_interjoint_noise_covariance(robot: RobotConfig) -> np.ndarray:
    """Build realistic non-diagonal inter-joint torque measurement noise covariance Sigma_tau in R^{n x n}.
    Strong anisotropy + cross-joint coupling validates IHLS's full covariance matrix C = cov(R) (Section IV-A).
    """
    n = robot.dof
    if robot.name == "UR5":
        stds = np.array([0.68, 1.35, 0.92, 0.34, 0.36, 0.26])
    else:
        stds = np.array([0.16, 0.28, 0.12, 0.17, 0.10, 0.085, 0.052])

    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            # Mechanical & power-bus coupling between joints
            rho = 0.48 * (0.65 ** (j - i - 1))
            corr[i, j] = rho
            corr[j, i] = rho

    cov = np.outer(stds, stds) * corr
    return cov


def _try_load_external_csvs(data_dir: Path, robot: RobotConfig) -> Optional[RobotDatabase]:
    """Check if user-supplied external real CSV trajectories exist in `data/<robot>/external/`.
    Expected CSV columns:
      - time `t` (optional)
      - `q1..qn`
      - optional `dq1..dqn`, `ddq1..ddqn`
      - `tau1..taun` (or `i1..i6` for UR5 raw motor currents)
      - optional `rep` column (0..9) if multiple repetitions are stacked in each CSV.
    """
    ext_dir = data_dir / "external"
    csv_files = sorted(ext_dir.glob("*.csv")) if ext_dir.exists() else []
    if not csv_files:
        # Also check top-level data_dir excluding auto-exported `synthetic_*.csv`
        csv_files = sorted([
            p for p in data_dir.glob("*.csv")
            if not p.name.startswith("synthetic_")
        ])
    if len(csv_files) < 13:
        return None

    csv_files = csv_files[:13]
    n = robot.dof
    traj_names = (
        ["Ident"]
        + [f"VT{k}" for k in range(1, 5)]
        + [f"BPNN_Set1_{k}" for k in range(1, 5)]
        + [f"Test{k}" for k in range(1, 5)]
    )

    groups: List[TrajectoryGroup] = []
    n_repeats_found = 1

    for idx, csv_path in enumerate(csv_files):
        df = pd.read_csv(csv_path)
        q_cols = [f"q{i + 1}" for i in range(n)]
        if not all(c in df.columns for c in q_cols):
            return None

        if "rep" in df.columns:
            rep_ids = sorted(df["rep"].unique())
        else:
            rep_ids = [0]
        n_repeats_found = len(rep_ids)

        q_reps, dq_reps, ddq_reps, tau_reps = [], [], [], []
        t_vec = None

        for r_id in rep_ids:
            sub = df[df["rep"] == r_id] if "rep" in df.columns else df
            q_raw = sub[q_cols].to_numpy(dtype=float)
            m_pts = q_raw.shape[0]
            if t_vec is None:
                t_vec = sub["t"].to_numpy(dtype=float) if "t" in sub.columns else np.arange(m_pts) * robot.dt

            tau_cols = [f"tau{i + 1}" for i in range(n)]
            curr_cols = [f"i{i + 1}" for i in range(n)]
            dq_cols = [f"dq{i + 1}" for i in range(n)]
            ddq_cols = [f"ddq{i + 1}" for i in range(n)]

            if all(c in sub.columns for c in tau_cols) and all(c in sub.columns for c in dq_cols) and all(c in sub.columns for c in ddq_cols):
                q_f = q_raw
                dq_f = sub[dq_cols].to_numpy(dtype=float)
                ddq_f = sub[ddq_cols].to_numpy(dtype=float)
                tau_f = sub[tau_cols].to_numpy(dtype=float)
            elif robot.name == "UR5" and all(c in sub.columns for c in curr_cols):
                curr_raw = sub[curr_cols].to_numpy(dtype=float)
                q_f, dq_f, ddq_f, tau_f = process_ur5_raw_signals(q_raw, curr_raw, robot)
            elif all(c in sub.columns for c in tau_cols):
                tau_raw = sub[tau_cols].to_numpy(dtype=float)
                if all(c in sub.columns for c in dq_cols):
                    dq_raw = sub[dq_cols].to_numpy(dtype=float)
                    q_f, dq_f, ddq_f, tau_f = process_panda_raw_signals(q_raw, dq_raw, tau_raw, robot)
                else:
                    from .signal_processing import central_difference, zero_phase_butterworth_lowpass
                    q_f = zero_phase_butterworth_lowpass(q_raw, robot.dt, robot.cutoff_hz, robot.filter_order)
                    dq_f = zero_phase_butterworth_lowpass(central_difference(q_f, robot.dt), robot.dt, robot.cutoff_hz, robot.filter_order)
                    ddq_f = zero_phase_butterworth_lowpass(central_difference(dq_f, robot.dt), robot.dt, robot.cutoff_hz, robot.filter_order)
                    tau_f = zero_phase_butterworth_lowpass(tau_raw, robot.dt, robot.cutoff_hz, robot.filter_order)
            else:
                return None

            q_reps.append(q_f)
            dq_reps.append(dq_f)
            ddq_reps.append(ddq_f)
            tau_reps.append(tau_f)

        groups.append(
            TrajectoryGroup(
                name=f"{robot.name}-{traj_names[idx]}",
                traj_index=idx + 1,
                t=t_vec,
                q=np.stack(q_reps, axis=0),
                dq=np.stack(dq_reps, axis=0),
                ddq=np.stack(ddq_reps, axis=0),
                tau=np.stack(tau_reps, axis=0),
                source="external_csv",
            )
        )

    return RobotDatabase(
        robot_name=robot.name,
        dof=n,
        n_repeats=n_repeats_found,
        trajectories=groups,
        source="external_csv",
    )


def load_or_generate_database(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    data_root: Path,
    n_repeats: int = 10,
    seed: int = 2023,
    force_regenerate: bool = False,
) -> RobotDatabase:
    """Load external CSV database if present; otherwise load cached synthetic database or generate a new one."""
    robot_dir = Path(data_root) / robot.name.lower()
    robot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Always check external real CSV data first
    ext_db = _try_load_external_csvs(robot_dir, robot)
    if ext_db is not None:
        return ext_db

    # 2. Check cached synthetic .npz archive
    cache_npz = robot_dir / f"synthetic_{robot.name.lower()}_13x{n_repeats}.npz"
    traj_labels = (
        ["Trajectory1_Ident"]
        + [f"VT{k}" for k in range(1, 5)]
        + [f"BPNN_Set1_{k}" for k in range(1, 5)]
        + [f"Test{k}" for k in range(1, 5)]
    )

    if cache_npz.exists() and not force_regenerate:
        archive = np.load(cache_npz)
        t_vec = archive["t"]
        groups = []
        for idx in range(13):
            groups.append(
                TrajectoryGroup(
                    name=f"{robot.name}-{traj_labels[idx]}",
                    traj_index=idx + 1,
                    t=t_vec,
                    q=archive[f"q_{idx}"].astype(float),
                    dq=archive[f"dq_{idx}"].astype(float),
                    ddq=archive[f"ddq_{idx}"].astype(float),
                    tau=archive[f"tau_{idx}"].astype(float),
                    source="synthetic",
                )
            )
        return RobotDatabase(
            robot_name=robot.name,
            dof=robot.dof,
            n_repeats=n_repeats,
            trajectories=groups,
            source="synthetic",
        )

    # 3. Synthesize high-fidelity 13-trajectory x n_repeats database
    rng = np.random.default_rng(seed + (100 if robot.name == "UR5" else 200))
    n = robot.dof
    m_samples = int(round(robot.duration / robot.dt))
    t_vec = np.arange(m_samples, dtype=float) * robot.dt

    fourier_suite = generate_trajectory_suite(
        robot, base_struct, n_trajectories=13, seed=seed + (11 if robot.name == "UR5" else 29)
    )

    beta_is_true = robot.build_true_standard_inertial_params()
    cov_tau = _build_interjoint_noise_covariance(robot)
    enc_std = 4.5e-5 if robot.name == "UR5" else 2.5e-5

    groups: List[TrajectoryGroup] = []
    save_dict: Dict[str, np.ndarray] = {"t": t_vec}

    # Trim filter boundary transient by padding 0.4 s before & after periodic trajectory during filtering!
    n_pad = 50
    t_padded = np.arange(-n_pad, m_samples + n_pad, dtype=float) * robot.dt

    for idx, f_params in enumerate(fourier_suite):
        q_clean_pad, dq_clean_pad, ddq_clean_pad = evaluate_fourier_trajectory(f_params, t_padded)

        # True rigid-body inertial/Coriolis/gravity torque
        phi_is_pad = compute_inertial_standard_regressor(robot, q_clean_pad, dq_clean_pad, ddq_clean_pad)
        tau_ib_pad = np.einsum("mip,p->mi", phi_is_pad, beta_is_true)

        # True Stribeck friction + smooth unmodeled nonlinear low-speed/load-coupled friction
        tau_strib_pad = evaluate_stribeck_all(
            dq_clean_pad,
            fc=robot.true_fc,
            fv=robot.true_fv,
            fd=robot.true_fd,
            gamma_s=robot.true_gamma,
            bias=robot.true_bias,
        )
        tau_unmod_pad = _unmodeled_nonlinear_friction(robot, dq_clean_pad, ddq_clean_pad)
        tau_true_pad = tau_ib_pad + tau_strib_pad + tau_unmod_pad

        q_reps = np.zeros((n_repeats, m_samples, n), dtype=float)
        dq_reps = np.zeros((n_repeats, m_samples, n), dtype=float)
        ddq_reps = np.zeros((n_repeats, m_samples, n), dtype=float)
        tau_reps = np.zeros((n_repeats, m_samples, n), dtype=float)

        m_pad_total = len(t_padded)
        for r in range(n_repeats):
            q_meas_pad = q_clean_pad + rng.normal(0.0, enc_std, size=(m_pad_total, n))
            noise_tau = rng.multivariate_normal(np.zeros(n), cov_tau, size=m_pad_total)

            # Inject 1% impulsive sensor glitches (Section IV-D & V-D: abnormal data points downweighted by IHLS W)
            glitch_mask = rng.random(size=(m_pad_total, 1)) < 0.012
            glitch_amp = np.sqrt(np.diag(cov_tau))[None, :] * rng.normal(0.0, 4.0, size=(m_pad_total, n))
            tau_noisy_pad = tau_true_pad + noise_tau + glitch_mask * glitch_amp

            if robot.name == "UR5":
                assert robot.gear_ratio is not None and robot.motor_constant is not None
                gain = robot.gear_ratio * robot.motor_constant
                current_raw_pad = tau_noisy_pad / gain[None, :]
                q_f, dq_f, ddq_f, tau_f = process_ur5_raw_signals(q_meas_pad, current_raw_pad, robot)
            else:
                dq_meas_pad = dq_clean_pad + rng.normal(0.0, enc_std * 15.0, size=(m_pad_total, n))
                q_f, dq_f, ddq_f, tau_f = process_panda_raw_signals(q_meas_pad, dq_meas_pad, tau_noisy_pad, robot)

            # Crop away boundary padding so periodic trajectory has zero edge artifacts
            sl = slice(n_pad, n_pad + m_samples)
            q_reps[r] = q_f[sl]
            dq_reps[r] = dq_f[sl]
            ddq_reps[r] = ddq_f[sl]
            tau_reps[r] = tau_f[sl]

        save_dict[f"q_{idx}"] = q_reps.astype(np.float32)
        save_dict[f"dq_{idx}"] = dq_reps.astype(np.float32)
        save_dict[f"ddq_{idx}"] = ddq_reps.astype(np.float32)
        save_dict[f"tau_{idx}"] = tau_reps.astype(np.float32)

        groups.append(
            TrajectoryGroup(
                name=f"{robot.name}-{traj_labels[idx]}",
                traj_index=idx + 1,
                t=t_vec,
                q=q_reps,
                dq=dq_reps,
                ddq=ddq_reps,
                tau=tau_reps,
                source="synthetic",
            )
        )

    np.savez_compressed(cache_npz, **save_dict)

    # Also export repetition-0 CSVs of Ident and VT1 so users can inspect human-readable CSV format in `data/`
    for export_idx in (0, 1):
        g = groups[export_idx]
        cols = {"t": g.t}
        for j in range(n):
            cols[f"q{j + 1}"] = g.q[0, :, j]
        for j in range(n):
            cols[f"dq{j + 1}"] = g.dq[0, :, j]
        for j in range(n):
            cols[f"ddq{j + 1}"] = g.ddq[0, :, j]
        for j in range(n):
            cols[f"tau{j + 1}"] = g.tau[0, :, j]
        pd.DataFrame(cols).to_csv(robot_dir / f"synthetic_sample_{traj_labels[export_idx]}.csv", index=False)

    return RobotDatabase(
        robot_name=robot.name,
        dof=n,
        n_repeats=n_repeats,
        trajectories=groups,
        source="synthetic",
    )
