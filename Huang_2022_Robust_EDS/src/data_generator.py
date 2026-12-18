"""
High-fidelity closed-loop synthetic dataset generation for HSR-BR609 across Cases 1-4
(including Stribeck static friction, reducer compliance unmodeled dynamics,
sensor/current noise, 40x/200x gross outlier injection Eq. 45, tilted base gravity,
and online abnormal disturbance injection) plus external CSV loading interface.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .regressor_eds_bds import BaseParameterReduction, compute_standard_regressor
from .robot_kinematics import GRAVITY_MAG, RobotConfig
from .signal_processing import (
    FourierTrajectorySpec,
    TABLE_I_COMBINATIONS,
    average_cycles,
    central_difference_kinematics,
    design_fourier_trajectories,
    evaluate_fourier_trajectory,
    filter_torques_butterworth,
    frequency_domain_reconstruct,
)


# Realistic encoder & torque noise profiles for 6-DOF industrial robot HSR-BR609
# (23-bit motor encoder reflected through ~1:100 harmonic/RV reducer -> ~1.5e-7 rad joint jitter)
DEFAULT_ENCODER_NOISE_STD = 1.5e-7  # rad
DEFAULT_TORQUE_NOISE_STD = np.array([8.5, 8.6, 4.4, 1.45, 0.95, 0.36], dtype=float)  # Nm
# Asymmetric RV/Harmonic drive preload friction bias [Nm] (unmodeled in symmetric Eq. 4)
DEFAULT_ASYMMETRIC_PRELOAD = np.array([-1.65, 0.52, 0.22, -0.062, -0.012, 0.015], dtype=float)
# Realistic industrial floor mounting flatness error (~1.1 deg) on nominal "horizontal" base plate
# (Paper Section II: small errors in assumed default [0, 0, -g]^T gravity direction cause systematic BDS bias)
REAL_HORIZONTAL_FLOOR_GRAVITY_DIR = np.array([-0.018, 0.011, -0.999777], dtype=float)


@dataclass
class ProcessedTrajectoryGroup:
    """Processed single trajectory group (6001 samples) ready for dataset assembly."""

    t: np.ndarray            # (N,)
    q_clean: np.ndarray      # (N, 6)
    dq_clean: np.ndarray     # (N, 6)
    ddq_clean: np.ndarray    # (N, 6)
    q_recon: np.ndarray      # (N, 6) frequency-domain filtered Q_n (train) or measured Q (val)
    dq_recon: np.ndarray     # (N, 6) frequency-domain dQ_n (train) or central-diff dQ (val)
    ddq_recon: np.ndarray    # (N, 6) frequency-domain ddQ_n (train) or central-diff ddQ (val)
    tau_used: np.ndarray     # (N, 6) 80 Hz filtered torque (train) or unfiltered torque (val)
    tau_raw_cycles: np.ndarray | None = None  # (10, N, 6) raw cycles for Case 3 Eq. (45)
    q_raw_cycles: np.ndarray | None = None    # (10, N, 6)


def compute_unmodeled_dynamics_torque(
    config: RobotConfig,
    q: np.ndarray,
    dq: np.ndarray,
    include_unmodeled: bool = True,
) -> np.ndarray:
    """
    Compute physical unmodeled dynamics torque Delta_tau_unmod(q, dq) of shape (N, 6):
      1. Stribeck stiction excess near velocity reversal / start-up:
         (F_brk - F_s) * exp(-(dq / v_st)^2) * tanh(35 * dq)
      2. Harmonic/RV reducer position-dependent compliance ripple & asymmetric preload bias
      3. Nonlinear quadratic lubricant drag
    """
    if not include_unmodeled:
        return np.zeros_like(q)

    f_coulomb = config.sigma_true[12::13]  # (6,)
    stribeck_excess = (config.f_breakaway - f_coulomb)[None, :] * np.exp(
        -((dq / config.v_stribeck[None, :]) ** 2)
    ) * np.tanh(35.0 * dq)

    phases = np.array([0.3, -0.5, 0.8, -0.4, 0.6, -0.2], dtype=float)[None, :]
    ripple = config.c_ripple[None, :] * np.sin(2.0 * q + phases)
    quad_drag = config.c_quad_drag[None, :] * dq * np.abs(dq)
    preload_bias = DEFAULT_ASYMMETRIC_PRELOAD[None, :]

    return stribeck_excess + ripple + quad_drag + preload_bias


def simulate_closed_loop_trajectory(
    config: RobotConfig,
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    gravity_dir: np.ndarray,
    n_cycles: int = 10,
    include_unmodeled: bool = True,
    encoder_noise_std: float = DEFAULT_ENCODER_NOISE_STD,
    torque_noise_std: np.ndarray = DEFAULT_TORQUE_NOISE_STD,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate n_cycles of rough sampled joint positions Q_s_i_h(k) and torques tau_s_i_h(k)
    at sampling interval Ts = 1 ms.

    Returns
    -------
    q_cycles   : (n_cycles, N, 6)
    tau_cycles : (n_cycles, N, 6)
    tau_true_total : (N, 6) noise-free total physical torque (rigid + friction + unmodeled)
    """
    if rng is None:
        rng = np.random.default_rng(2022)

    g0_vec = np.asarray(gravity_dir, dtype=float).reshape(3) * GRAVITY_MAG
    W_std = compute_standard_regressor(config, q, dq, ddq, g0_vec)
    tau_modeled = np.einsum("njb,b->nj", W_std, config.sigma_true)
    tau_unmod = compute_unmodeled_dynamics_torque(config, q, dq, include_unmodeled=include_unmodeled)
    tau_true_total = tau_modeled + tau_unmod

    N, n_dof = q.shape
    q_cycles = q[None, :, :] + rng.normal(0.0, encoder_noise_std, size=(n_cycles, N, n_dof))
    tau_cycles = tau_true_total[None, :, :] + rng.normal(
        0.0, 1.0, size=(n_cycles, N, n_dof)
    ) * torque_noise_std[None, None, :]

    # Realistic industrial servo current-loop impulsive switching noise during multi-cycle data acquisition
    if n_cycles > 1 and include_unmodeled:
        glitch_mask = rng.random(size=(n_cycles, N, n_dof)) < 0.0025
        glitch_amp = rng.choice([-1.0, 1.0], size=(n_cycles, N, n_dof)) * (
            12.0 * torque_noise_std[None, None, :]
        )
        tau_cycles = tau_cycles + glitch_mask * glitch_amp

    return q_cycles, tau_cycles, tau_true_total


def generate_excitation_and_validation_suite(
    config: RobotConfig,
    eds_reduction: BaseParameterReduction,
    gravity_dir: np.ndarray,
    dt: float = 0.001,
    period_tf: float = 6.0,
    n_cycles: int = 10,
    include_unmodeled: bool = True,
    seed: int = 2022,
    excitation_specs: list[FourierTrajectorySpec] | None = None,
    validation_specs: list[FourierTrajectorySpec] | None = None,
) -> tuple[
    list[ProcessedTrajectoryGroup],
    list[ProcessedTrajectoryGroup],
    list[FourierTrajectorySpec],
    list[FourierTrajectorySpec],
]:
    """
    Generate the 6 excitation trajectory groups (10 cycles each -> cycle average ->
    frequency-domain motion filtering + 80 Hz zero-phase Butterworth torque filtering)
    and 4 validation trajectories VT1..VT4 (1 cycle, unfiltered torque, central-difference
    velocity and acceleration) as specified in Paper Section VI.A.
    """
    rng = np.random.default_rng(seed)
    N_samples = int(round(period_tf / dt)) + 1  # 6001 points for t in [0, 6] s
    t = np.arange(N_samples, dtype=float) * dt
    fs_hz = 1.0 / dt

    if excitation_specs is None:
        excitation_specs = design_fourier_trajectories(
            config,
            eds_reduction,
            n_trajectories=6,
            order=4,
            period_tf=period_tf,
            dt=dt,
            zero_start_velocity=False,
            seed=seed,
        )

    if validation_specs is None:
        # Enforce zero start velocity so start-up stiction effect (Fig. 9) is clearly excited
        validation_specs = design_fourier_trajectories(
            config,
            eds_reduction,
            n_trajectories=4,
            order=4,
            period_tf=period_tf,
            dt=dt,
            zero_start_velocity=True,
            seed=seed + 777,
        )

    train_groups: list[ProcessedTrajectoryGroup] = []
    for spec in excitation_specs:
        q_c, dq_c, ddq_c = evaluate_fourier_trajectory(spec, t)
        q_cyc, tau_cyc, _ = simulate_closed_loop_trajectory(
            config,
            q_c,
            dq_c,
            ddq_c,
            gravity_dir=gravity_dir,
            n_cycles=n_cycles,
            include_unmodeled=include_unmodeled,
            rng=rng,
        )
        q_avg, tau_avg = average_cycles(q_cyc, tau_cyc)
        qn, dqn, ddqn = frequency_domain_reconstruct(q_avg, dt=dt, period_tf=period_tf, max_harmonic=4)
        tau_filt = filter_torques_butterworth(tau_avg, cutoff_hz=80.0, fs_hz=fs_hz, order=4)

        train_groups.append(
            ProcessedTrajectoryGroup(
                t=t,
                q_clean=q_c,
                dq_clean=dq_c,
                ddq_clean=ddq_c,
                q_recon=qn,
                dq_recon=dqn,
                ddq_recon=ddqn,
                tau_used=tau_filt,
                tau_raw_cycles=tau_cyc,
                q_raw_cycles=q_cyc,
            )
        )

    val_groups: list[ProcessedTrajectoryGroup] = []
    for spec in validation_specs:
        q_c, dq_c, ddq_c = evaluate_fourier_trajectory(spec, t)
        # Validation phase: single actual motion run, unfiltered torque, central-diff kinematics
        q_cyc, tau_cyc, _ = simulate_closed_loop_trajectory(
            config,
            q_c,
            dq_c,
            ddq_c,
            gravity_dir=gravity_dir,
            n_cycles=1,
            include_unmodeled=include_unmodeled,
            rng=rng,
        )
        q_meas = q_cyc[0]
        tau_meas_unfiltered = tau_cyc[0]
        dq_cd, ddq_cd = central_difference_kinematics(q_meas, dt=dt)

        val_groups.append(
            ProcessedTrajectoryGroup(
                t=t,
                q_clean=q_c,
                dq_clean=dq_c,
                ddq_clean=ddq_c,
                q_recon=q_meas,
                dq_recon=dq_cd,
                ddq_recon=ddq_cd,
                tau_used=tau_meas_unfiltered,
                tau_raw_cycles=None,
                q_raw_cycles=None,
            )
        )

    return train_groups, val_groups, excitation_specs, validation_specs


def assemble_20_datasets(
    precomputed_W_list: list[np.ndarray],
    train_groups: list[ProcessedTrajectoryGroup],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Assemble the 20 combination datasets DS_1 .. DS_20 from the 6 excitation trajectory groups
    following Paper Table I: DS_i combines trajectories (h, j, k).
    """
    assert len(precomputed_W_list) == 6 and len(train_groups) == 6
    datasets: list[tuple[np.ndarray, np.ndarray]] = []
    for h, j, k in TABLE_I_COMBINATIONS:
        W_comb = np.concatenate(
            [precomputed_W_list[h - 1], precomputed_W_list[j - 1], precomputed_W_list[k - 1]],
            axis=0,
        )
        tau_comb = np.concatenate(
            [
                train_groups[h - 1].tau_used,
                train_groups[j - 1].tau_used,
                train_groups[k - 1].tau_used,
            ],
            axis=0,
        )
        datasets.append((W_comb, tau_comb))
    return datasets


def inject_case3_gross_outliers(
    train_groups: list[ProcessedTrajectoryGroup],
    n_outliers_per_cycle: int = 20,
    dt: float = 0.001,
    seed: int = 3030,
) -> list[ProcessedTrajectoryGroup]:
    """
    Inject 40x and 200x gross loading outliers into the rough measured torques tau_s_i_h(k)
    strictly following Paper Equation (45) in MATLAB 1-based indexing:
        k = ceil(rand * 6001)
        tau_s_i_h(k) = 200 * tau_s_i_h(k)  if mod(k, 2) == 0
                     =  40 * tau_s_i_h(k)  if mod(k, 2) != 0
    followed by the identical 10-cycle averaging (Eq. 44) and 80 Hz zero-phase Butterworth filter.
    """
    rng = np.random.default_rng(seed)
    fs_hz = 1.0 / dt
    corrupted_groups: list[ProcessedTrajectoryGroup] = []

    for grp in train_groups:
        assert grp.tau_raw_cycles is not None
        tau_cyc = grp.tau_raw_cycles.astype(float, copy=True)  # (10, 6001, 6)
        n_cycles, N_samples, n_dof = tau_cyc.shape

        for i in range(n_dof):
            for h in range(n_cycles):
                # MATLAB: k = ceil(rand * N_samples) in {1, ..., 6001}
                k_1based = np.ceil(rng.random(n_outliers_per_cycle) * N_samples).astype(int)
                k_1based = np.clip(k_1based, 1, N_samples)
                for k_val in k_1based:
                    idx0 = int(k_val - 1)
                    factor = 200.0 if (k_val % 2 == 0) else 40.0
                    tau_cyc[h, idx0, i] = factor * tau_cyc[h, idx0, i]

        tau_avg_bad = np.mean(tau_cyc, axis=0)
        tau_filt_bad = filter_torques_butterworth(tau_avg_bad, cutoff_hz=80.0, fs_hz=fs_hz, order=4)

        corrupted_groups.append(
            ProcessedTrajectoryGroup(
                t=grp.t,
                q_clean=grp.q_clean,
                dq_clean=grp.dq_clean,
                ddq_clean=grp.ddq_clean,
                q_recon=grp.q_recon,
                dq_recon=grp.dq_recon,
                ddq_recon=grp.ddq_recon,
                tau_used=tau_filt_bad,
                tau_raw_cycles=tau_cyc,
                q_raw_cycles=grp.q_raw_cycles,
            )
        )

    return corrupted_groups


def generate_case2_tilted_constant_vel_validation(
    config: RobotConfig,
    gravity_dir_tilted: np.ndarray,
    dt: float = 0.005,
    seed: int = 2026,
) -> tuple[np.ndarray, ProcessedTrajectoryGroup, slice]:
    """
    Generate Case 2 constant-velocity Joint 1 motion on a tilted base plate (Paper Fig. 6 & Fig. 7):
      - Joints 2..6 remain stationary in an extended arm posture to highlight G(q) on Joint 1.
      - Joint 1 accelerates smoothly in [0, 4.48) s and moves at constant velocity (-0.14 rad/s)
        over the evaluation window [4.48, 24.48] s (total duration 25.0 s).
    """
    rng = np.random.default_rng(seed)
    t_end = 25.0
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    N = t.size
    n_dof = config.n_dof

    # Outstretched manipulator arm posture (Fig. 6a) maximizing radial CoM moment about Joint 1
    q_fixed = np.array([0.0, -0.35, 0.15, 0.10, -0.25, 0.0], dtype=float)
    q = np.tile(q_fixed, (N, 1))
    dq = np.zeros((N, n_dof), dtype=float)
    ddq = np.zeros((N, n_dof), dtype=float)

    v_const = -0.14  # rad/s (matches Fig. 6b ~ -0.14 rad/s constant velocity phase)
    t_ramp = 4.48
    q1_start = 1.40  # rad (~ +80 deg -> sweeps to ~ -80 deg over 20 s at -0.14 rad/s)

    for idx, tk in enumerate(t):
        if tk < t_ramp:
            # Smooth C^2 polynomial ramp from 0 to v_const over [0, t_ramp]
            s = tk / t_ramp
            vel_factor = 3.0 * s * s - 2.0 * s * s * s
            acc_factor = (6.0 * s - 6.0 * s * s) / t_ramp
            pos_int = t_ramp * (s**3 - 0.5 * s**4)
            q[idx, 0] = q1_start + v_const * pos_int
            dq[idx, 0] = v_const * vel_factor
            ddq[idx, 0] = v_const * acc_factor
        else:
            q1_at_ramp = q1_start + 0.5 * v_const * t_ramp
            q[idx, 0] = q1_at_ramp + v_const * (tk - t_ramp)
            dq[idx, 0] = v_const
            ddq[idx, 0] = 0.0

    q_cyc, tau_cyc, _ = simulate_closed_loop_trajectory(
        config,
        q,
        dq,
        ddq,
        gravity_dir=gravity_dir_tilted,
        n_cycles=1,
        include_unmodeled=True,
        rng=rng,
    )
    q_meas = q_cyc[0]
    tau_meas = tau_cyc[0]
    dq_cd, ddq_cd = central_difference_kinematics(q_meas, dt=dt)

    idx_start = int(round(4.48 / dt))
    idx_stop = int(round(24.48 / dt)) + 1
    const_vel_slice = slice(idx_start, idx_stop)

    grp = ProcessedTrajectoryGroup(
        t=t,
        q_clean=q,
        dq_clean=dq,
        ddq_clean=ddq,
        q_recon=q_meas,
        dq_recon=dq_cd,
        ddq_recon=ddq_cd,
        tau_used=tau_meas,
    )
    return t, grp, const_vel_slice


def inject_case4_online_disturbance(
    tau_meas: np.ndarray,
    t: np.ndarray,
    joint_idx: int = 4,
    seed: int = 4040,
) -> np.ndarray:
    """
    Simulate abnormal measurement disturbance (data transmission fault / vibration spike)
    during online incremental learning on Joint 5 (0-based joint_idx=4), matching Paper Fig. 10(b).
    """
    rng = np.random.default_rng(seed)
    tau_dist = tau_meas.copy()
    # Inject two localized abnormal magnification bursts around t ~ 1.82s and t ~ 2.15s (Fig. 10b)
    burst_windows = [(1.82, 1.85, 4.2), (2.14, 2.18, 5.5)]
    for t0, t1, mag in burst_windows:
        mask = (t >= t0) & (t <= t1)
        tau_dist[mask, joint_idx] = mag * np.abs(tau_dist[mask, joint_idx]) + rng.uniform(
            6.0, 9.0, size=int(np.sum(mask))
        )
    return tau_dist


def load_csv_trajectory(
    csv_path: str | Path,
    n_dof: int = 6,
    is_training: bool = False,
    period_tf: float = 6.0,
) -> ProcessedTrajectoryGroup:
    """
    Standard external CSV experimental data loader.
    Expected columns (with header row):
      Required: time, q1..q6, tau1..tau6
      Optional: dq1..dq6, ddq1..ddq6
    If dq/ddq are omitted, automatically reconstructs them via frequency-domain filtering
    (if is_training=True) or central difference method (if is_training=False).
    """
    path = Path(csv_path)
    with path.open("r", encoding="utf-8") as f:
        header_line = f.readline().strip()
    headers = [h.strip() for h in header_line.split(",")]
    col_map = {name: idx for idx, name in enumerate(headers)}

    raw = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    t = raw[:, col_map["time"]]
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.001

    q = np.column_stack([raw[:, col_map[f"q{i}"]] for i in range(1, n_dof + 1)])
    tau = np.column_stack([raw[:, col_map[f"tau{i}"]] for i in range(1, n_dof + 1)])

    has_dq = all(f"dq{i}" in col_map for i in range(1, n_dof + 1))
    has_ddq = all(f"ddq{i}" in col_map for i in range(1, n_dof + 1))

    if has_dq and has_ddq:
        dq = np.column_stack([raw[:, col_map[f"dq{i}"]] for i in range(1, n_dof + 1)])
        ddq = np.column_stack([raw[:, col_map[f"ddq{i}"]] for i in range(1, n_dof + 1)])
        q_rec = q
        tau_out = filter_torques_butterworth(tau, cutoff_hz=80.0, fs_hz=1.0 / dt) if is_training else tau
    elif is_training:
        q_rec, dq, ddq = frequency_domain_reconstruct(q, dt=dt, period_tf=period_tf, max_harmonic=4)
        tau_out = filter_torques_butterworth(tau, cutoff_hz=80.0, fs_hz=1.0 / dt)
    else:
        q_rec = q
        dq, ddq = central_difference_kinematics(q, dt=dt)
        tau_out = tau

    return ProcessedTrajectoryGroup(
        t=t,
        q_clean=q,
        dq_clean=dq,
        ddq_clean=ddq,
        q_recon=q_rec,
        dq_recon=dq,
        ddq_recon=ddq,
        tau_used=tau_out,
    )
