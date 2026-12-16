"""LIMOPA (Algorithm 1) trajectory generation, cyclical hysteresis test trajectory, and non-LIMO validation trajectory."""

from typing import Dict, List, Tuple
import numpy as np
from scipy.spatial import KDTree

from .config import ExperimentConfig
from .kinematics_iiwa14 import (
    IIWA14_DQ_MAX,
    IIWA14_Q_MAX,
    IIWA14_Q_MIN,
    check_configuration_feasibility,
    forward_kinematics_ee,
)


def sample_scaffold_configurations(
    num_scaffolds: int = 150,
    workspace_radius_m: float = 0.80,
    margin_deg: float = 12.0,
    seed: int = 42,
) -> np.ndarray:
    """Uniformly sample collision-free scaffold configurations inside effective workspace W_eff (Algorithm 1)."""
    rng = np.random.default_rng(seed)
    margin_rad = np.deg2rad(margin_deg)
    q_low = IIWA14_Q_MIN + margin_rad
    q_high = IIWA14_Q_MAX - margin_rad

    collected: List[np.ndarray] = []
    batch_size = max(512, num_scaffolds * 8)

    while sum(arr.shape[0] for arr in collected) < num_scaffolds:
        candidates = rng.uniform(q_low, q_high, size=(batch_size, 7))
        feasible = check_configuration_feasibility(
            candidates,
            workspace_radius_m=workspace_radius_m,
            check_effective_workspace=True,
        )
        valid = candidates[feasible]
        if valid.shape[0] > 0:
            collected.append(valid)

    scaffolds = np.concatenate(collected, axis=0)[:num_scaffolds]
    return scaffolds


def sort_scaffolds_kdtree(scaffolds: np.ndarray) -> np.ndarray:
    """Greedy nearest-neighbor sorting in 7D configuration space using a KD-Tree (Algorithm 1)."""
    n = scaffolds.shape[0]
    if n <= 1:
        return scaffolds.copy()

    tree = KDTree(scaffolds)
    visited = np.zeros(n, dtype=bool)
    order = np.zeros(n, dtype=np.int64)

    curr_idx = 0
    visited[0] = True
    order[0] = 0

    for step in range(1, n):
        # Query k=n neighbors from KD-tree and pick nearest unvisited index
        _, idxs = tree.query(scaffolds[curr_idx], k=n)
        idxs_arr = np.atleast_1d(idxs)
        next_idx = -1
        for cand in idxs_arr:
            if not visited[cand]:
                next_idx = int(cand)
                break
        visited[next_idx] = True
        order[step] = next_idx
        curr_idx = next_idx

    return scaffolds[order]


def _quintic_reaching_segment(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    dt: float,
    rel_vel_ratio: float,
) -> np.ndarray:
    """Generate smooth C^2 linear configuration-space reaching interpolation at given relative speed ratio."""
    delta = q_goal - q_start
    max_abs_delta = np.abs(delta)
    if np.all(max_abs_delta < 1e-6):
        return q_goal[None, :].copy()

    # Peak velocity of quintic profile s(u) = 10u^3 - 15u^4 + 6u^5 occurs at u=0.5 where ds/du = 1.875
    v_target = rel_vel_ratio * IIWA14_DQ_MAX
    duration = float(np.max(1.875 * max_abs_delta / np.maximum(v_target, 1e-6)))
    duration = max(duration, 10 * dt)
    n_steps = max(10, int(np.ceil(duration / dt)))

    u = np.linspace(0.0, 1.0, n_steps, endpoint=False, dtype=np.float64)
    s = u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2)
    return q_start[None, :] + s[:, None] * delta[None, :]


def _random_sinusoidal_exploration_segment(
    q_scaf: np.ndarray,
    n_steps: int,
    dt: float,
    fourier_order: int,
    amp_deg_range: Tuple[float, float],
    freq_range: Tuple[float, float],
    vel_ratio_range: Tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate 3rd-order randomized Fourier sinusoidal exploration path around q_scaf (Eq. 13-14).

    Smoothly tapered at start and end so transition to the next reaching phase is C^2 continuous,
    with time scale chosen so peak joint speed lies in [10%, 30%] of dq_max (Section III-C).
    """
    n_joints = q_scaf.shape[0]
    amps_rad = np.deg2rad(rng.uniform(amp_deg_range[0], amp_deg_range[1], size=(n_joints, fourier_order)))
    freqs = rng.uniform(freq_range[0], freq_range[1], size=(n_joints, fourier_order))
    # Ensure non-degenerate frequencies so frequent directional reversals occur inside exploration
    small_mask = np.abs(freqs) < 0.6
    freqs[small_mask] = np.where(freqs[small_mask] >= 0, 0.8, -0.8)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_joints, fourier_order))

    t_local = np.arange(n_steps, dtype=np.float64) * dt
    T_seg = max(float(t_local[-1]), dt)

    # Smooth cosine-taper envelope (flat 1.0 over middle 84%, smooth sin^2 ramp at boundaries)
    taper_frac = 0.08
    u = t_local / T_seg
    env = np.ones_like(u)
    left = u < taper_frac
    right = u > (1.0 - taper_frac)
    env[left] = np.sin(0.5 * np.pi * (u[left] / taper_frac)) ** 2
    env[right] = np.sin(0.5 * np.pi * ((1.0 - u[right]) / taper_frac)) ** 2

    # Evaluate joint-wise Fourier series and adjust per-joint rate multiplier to hit [10%, 30%] * dq_max
    q_explore = np.zeros((n_steps, n_joints), dtype=np.float64)
    target_vel_ratios = rng.uniform(vel_ratio_range[0], vel_ratio_range[1], size=n_joints)

    for j in range(n_joints):
        # First evaluate at nominal rate=1.0 to measure peak velocity
        osc_nom = np.zeros(n_steps, dtype=np.float64)
        for k in range(fourier_order):
            osc_nom += amps_rad[j, k] * (
                np.sin(2.0 * np.pi * freqs[j, k] * t_local + phases[j, k]) - np.sin(phases[j, k])
            )
        osc_nom *= env
        v_peak = float(np.max(np.abs(np.gradient(osc_nom, dt))))
        desired_v = target_vel_ratios[j] * IIWA14_DQ_MAX[j]

        # Scale time frequency factor so peak velocity matches desired [10%, 30%] * dq_max while keeping amplitude intact
        rate_scale = np.clip(desired_v / max(v_peak, 1e-4), 0.15, 1.50)
        osc = np.zeros(n_steps, dtype=np.float64)
        for k in range(fourier_order):
            osc += amps_rad[j, k] * (
                np.sin(2.0 * np.pi * (freqs[j, k] * rate_scale) * t_local + phases[j, k])
                - np.sin(phases[j, k])
            )
        # Normalize zero-mean shift and clamp within joint limits
        osc = (osc - np.mean(osc)) * env
        q_j = np.clip(q_scaf[j] + osc, IIWA14_Q_MIN[j] + 1e-3, IIWA14_Q_MAX[j] - 1e-3)
        q_explore[:, j] = q_j

    return q_explore


def generate_limopa_trajectory(cfg: ExperimentConfig) -> Dict[str, np.ndarray]:
    """Execute Algorithm 1 (LIMOPA) to build full training/testing LIMO configuration trajectory."""
    rng = np.random.default_rng(cfg.seed)
    raw_scaffolds = sample_scaffold_configurations(
        num_scaffolds=cfg.num_scaffold_configs,
        workspace_radius_m=cfg.workspace_radius_m,
        seed=cfg.seed,
    )
    sorted_scaffolds = sort_scaffolds_kdtree(raw_scaffolds)

    q_blocks: List[np.ndarray] = []
    phase_blocks: List[np.ndarray] = []
    block_slices: List[Tuple[int, int]] = []

    cursor = 0
    q_prev = sorted_scaffolds[0].copy()

    for idx in range(cfg.num_scaffold_configs):
        q_target = sorted_scaffolds[idx]
        if idx == 0:
            q_reach = np.repeat(q_target[None, :], repeats=25, axis=0)
        else:
            rel_vel = float(rng.uniform(cfg.reach_vel_ratio_range[0], cfg.reach_vel_ratio_range[1]))
            q_reach = _quintic_reaching_segment(q_prev, q_target, dt=cfg.dt, rel_vel_ratio=rel_vel)

        t_rand = int(rng.integers(cfg.explore_len_range[0], cfg.explore_len_range[1] + 1))
        q_exp = _random_sinusoidal_exploration_segment(
            q_scaf=q_target,
            n_steps=t_rand,
            dt=cfg.dt,
            fourier_order=cfg.fourier_order,
            amp_deg_range=cfg.fourier_amp_deg_range,
            freq_range=cfg.fourier_freq_range,
            vel_ratio_range=cfg.explore_vel_ratio_range,
            rng=rng,
        )

        q_block = np.concatenate([q_reach, q_exp], axis=0)
        phase_block = np.concatenate(
            [np.zeros(q_reach.shape[0], dtype=np.int8), np.ones(q_exp.shape[0], dtype=np.int8)],
            axis=0,
        )

        q_blocks.append(q_block)
        phase_blocks.append(phase_block)
        block_slices.append((cursor, cursor + q_block.shape[0]))
        cursor += q_block.shape[0]
        q_prev = q_block[-1].copy()

    q_all = np.concatenate(q_blocks, axis=0)
    phase_mask = np.concatenate(phase_blocks, axis=0)
    t_all = np.arange(q_all.shape[0], dtype=np.float64) * cfg.dt
    dq_true = np.gradient(q_all, cfg.dt, axis=0, edge_order=2)
    ddq_true = np.gradient(dq_true, cfg.dt, axis=0, edge_order=2)
    ee_pos = forward_kinematics_ee(q_all)

    return {
        "t": t_all,
        "q": q_all,
        "dq_true": dq_true,
        "ddq_true": ddq_true,
        "ee_pos": ee_pos,
        "phase_mask": phase_mask,  # 0=reaching, 1=exploring
        "scaffolds": sorted_scaffolds,
        "block_slices": np.asarray(block_slices, dtype=np.int64),
    }


def generate_cyclical_linear_trajectory(
    dt: float = 0.004,
    amplitude_deg: float = 10.0,
    period_s: float = 6.0,
    n_cycles: int = 2,
) -> Dict[str, np.ndarray]:
    """Generate low-velocity joint-wise common cyclical linear trajectory in [-10 deg, +10 deg] reproducing Fig. 1."""
    total_time = n_cycles * period_s
    n_steps = int(round(total_time / dt)) + 1
    t = np.linspace(0.0, total_time, n_steps, dtype=np.float64)

    # Low-velocity (~13 deg/s) quasi-linear ramp with smooth C^2 rounded turnaround corners
    # so inertial acceleration H(q)*ddq stays small and hysteresis loops + backlash dominate (Fig. 1).
    amp_rad = np.deg2rad(amplitude_deg)
    tri = (2.0 / np.pi) * np.arcsin(0.95 * np.sin(2.0 * np.pi * t / period_s))
    tri = tri / np.max(np.abs(tri)) * amp_rad

    q = np.tile(tri[:, None], (1, 7))
    dq = np.gradient(q, dt, axis=0, edge_order=2)
    ddq = np.gradient(dq, dt, axis=0, edge_order=2)
    return {"t": t, "q": q, "dq_true": dq, "ddq_true": ddq}


def generate_non_limo_validation_trajectory(
    duration_s: float = 40.0,
    dt: float = 0.004,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """Generate out-of-distribution large-amplitude sinusoidal trajectory with decreasing base frequency (Section IV)."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / dt)) + 1
    t = np.linspace(0.0, duration_s, n_steps, dtype=np.float64)
    u = t / max(duration_s, 1e-6)

    # Smooth start/stop envelope
    env = np.ones_like(u)
    edge = 0.08
    env[u < edge] = np.sin(0.5 * np.pi * (u[u < edge] / edge)) ** 2
    env[u > 1.0 - edge] = np.sin(0.5 * np.pi * ((1.0 - u[u > 1.0 - edge]) / edge)) ** 2

    # Decreasing base frequency sweep f(t) from 0.16 Hz down to 0.06 Hz across full workspace
    # (keeps large +/-100 deg swings smoothly within KUKA iiwa 14 velocity limits without clipping spikes)
    f_start, f_end = 0.16, 0.06
    phase_base = 2.0 * np.pi * (f_start * t + 0.5 * (f_end - f_start) * (t ** 2) / duration_s)

    joint_mult = np.array([1.0, 0.85, 1.12, 0.92, 1.22, 1.10, 1.30], dtype=np.float64)
    phases1 = rng.uniform(0.0, 2.0 * np.pi, size=7)
    phases2 = rng.uniform(0.0, 2.0 * np.pi, size=7)
    amps1 = 0.55 * IIWA14_Q_MAX
    amps2 = 0.18 * IIWA14_Q_MAX

    q = np.zeros((n_steps, 7), dtype=np.float64)
    for j in range(7):
        wave = amps1[j] * (np.sin(joint_mult[j] * phase_base + phases1[j]) - np.sin(phases1[j]) * 0.3)
        wave += amps2[j] * (np.sin(1.6 * joint_mult[j] * phase_base + phases2[j]) - np.sin(phases2[j]) * 0.3)
        wave = (wave - np.mean(wave) * 0.3) * env
        # Smoothly scale if peak position or peak velocity exceeds 85% of robot limits (no hard np.clip corners!)
        q_scale = min(1.0, float(0.85 * IIWA14_Q_MAX[j] / max(np.max(np.abs(wave)), 1e-6)))
        wave *= q_scale
        v_peak = float(np.max(np.abs(np.gradient(wave, dt))))
        if v_peak > 0.88 * IIWA14_DQ_MAX[j]:
            wave *= float(0.88 * IIWA14_DQ_MAX[j] / v_peak)
        q[:, j] = wave

    dq = np.gradient(q, dt, axis=0, edge_order=2)
    ddq = np.gradient(dq, dt, axis=0, edge_order=2)
    ee_pos = forward_kinematics_ee(q)
    return {"t": t, "q": q, "dq_true": dq, "ddq_true": ddq, "ee_pos": ee_pos}
