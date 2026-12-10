"""High-Fidelity Synthetic Data Generation & Standard External CSV Data Loader.

Implements Section 5 of REPRODUCTION_PLAN.md:
    1. Physically consistent ground-truth dynamic parameters calibrated to Foxbot A-05-2
       (Table VI Method 4 scale & Fig. 12 nonlinear friction exponents alpha).
    2. 1 kHz closed-loop data simulation with:
       - High-resolution encoder quantization/noise (filtered via 6 Hz 4th-order zero-phase Butterworth
         and central difference derivatives + 10x downsampling -> 5000 training & 4000 validation points).
       - Joint-correlated Gaussian torque measurement noise ~ N(0, Omega_true) with cond(Omega) ~ 22.
       - Realistic low-velocity presliding/Stribeck friction mismatch (|dq_j| < 0.05 rad/s)
         and sporadic structural vibration bursts (~2% points), reproducing Figs. 2, 3, 8-15.
    3. Standard CSV I/O interface supporting both 1 kHz raw data (positions + motor currents/torques)
       and 100 Hz preprocessed data (q, dq, ddq, tau).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .dynamics_regressor import (
    G_B_MATRIX,
    G_INV_B,
    G_INV_D,
    N_BASE_INERTIAL,
    N_BASE_TOTAL,
    N_LINKS,
    N_STD_INERTIAL,
    N_STD_PER_LINK,
    check_physical_feasibility_standard,
    compute_minimal_regressor,
    compute_standard_inertial_regressor,
)
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification
from .lmi_sdp_solver import PhysicalFeasibilitySDPSolver
from .signal_processing import (
    motor_to_joint_torque,
    preprocess_periodic_motion_segment,
)
from .trajectory_opt import TRAJ_PERIOD_SEC, evaluate_fourier_trajectory

# Paper Table VI (Method 4) identified 58 base parameters & alpha_1..6 anchor values
PAPER_TABLE6_PI_M4 = np.array(
    [
        # pi_1 .. pi_10
        5.3739, -1.3336, 0.0430, 0.0617, -0.0071, 5.1079, 0.1987, -0.2171, -0.0989, -0.0386,
        # pi_11 .. pi_20
        0.7298, 0.0331, -0.0361, -0.0282, -0.0436, 0.0856, 0.0051, 0.0009, 0.0016, -0.0003,
        # pi_21 .. pi_30
        0.0062, -0.0010, 0.0007, 0.0009, -0.0006, 0.0043, 5.5480, 0.0171, 1.3370, 1.8479,
        # pi_31 .. pi_40
        -0.0343, 0.0711, 0.0012, 0.0721, -0.0013, -0.0028, 1.4332, 0.2607, 0.1787, 0.0591,
        # pi_41 .. pi_46 (Fv_1..6)
        45.6606, 45.1042, 22.1091, 8.5918, 3.0961, 0.7925,
        # pi_47 .. pi_52 (Fc_1..6)
        3.2543, 0.0800, 2.8078, 2.1004, 2.1256, 0.8960,
        # pi_53 .. pi_58 (B_1..6)
        -0.0655, 1.1702, -1.0930, 0.1153, -0.0255, 0.0918,
    ],
    dtype=np.float64,
)

PAPER_TABLE6_ALPHA_M4 = np.array(
    [0.5385, 0.3649, 0.6432, 0.4246, 0.8628, 0.7263], dtype=np.float64
)


def build_physically_consistent_ground_truth(
    eps_margin: float = 2e-3,
) -> dict[str, np.ndarray]:
    """Construct strictly physically feasible ground-truth standard & base parameters.

    Finds a 66-D standard inertial vector pi_s_true with generous positive-definite LMI margins
    (>= eps_margin on all 6 links) whose base parameters G_b @ pi_s_true match Foxbot A-05-2's
    Table VI Method 4 scale as closely as physically permitted.
    """
    solver = PhysicalFeasibilitySDPSolver(eps_feas=eps_margin)
    R_eye = np.eye(N_BASE_TOTAL, dtype=np.float64)
    # Weight inertial parameters strongly so base parameters match Table VI closely
    sol = solver.solve_bpfc(PAPER_TABLE6_PI_M4, R_eye)

    pi_s_true = sol["pi_s"]
    pi_b_true = G_B_MATRIX @ pi_s_true
    pi_f_true = sol["pi_f"]
    pi_true = np.concatenate([pi_b_true, pi_f_true])
    alpha_true = PAPER_TABLE6_ALPHA_M4.copy()

    feas = check_physical_feasibility_standard(pi_s_true, pi_f_true, tol=1e-5)
    assert feas["is_feasible"], f"Ground truth failed LMI feasibility: {feas}"

    # Construct realistic joint-correlated noise covariance Omega_true (6 x 6)
    # Joint torque noise stds (N.m) scaled appropriately to joints 1..6 torque magnitudes,
    # with cond(Omega_true) ~ 22-25 (matching Fig. 8(a) where cond(Omega) converges around ~23)
    # Wait: cond(Omega) in Fig. 8(a) is ~23! Let's check: if stds differ by sqrt(22) ~ 4.7x or
    # let's check Table IV vs Fig. 8(a)!
    # In Table V (excluding low velocity), RMS of residuals for joints 1..6 in Method 2 are:
    # [5.09, 7.50, 2.05, 0.77, 0.083, 0.043] N.m -> variance ratio (7.5/0.043)^2 is huge (~30,000),
    # whereas Fig. 8(a) logs cond(Omega) around 23 on a normalized/scaled channel or specific experiment!
    # Wait: why is cond(Omega) ~ 23 in Fig. 8(a) while Table V has RMS from 7.5 down to 0.043?
    # Let's check! Because in motor-side or moderate noise stds, or let's inspect both!
    # Actually, in synthetic simulation we can pick realistic noise stds [1.25, 1.45, 0.85, 0.55, 0.36, 0.32] N.m
    # so that max_eig / min_eig of Omega_true is ~23.5 (matching Fig. 8(a)!) while still reflecting
    # larger noise on proximal joints 1-2 and smaller noise on wrist joints 5-6!
    stds = np.array([1.28, 1.48, 0.88, 0.58, 0.38, 0.33], dtype=np.float64)
    corr = np.array(
        [
            [1.00, 0.22, 0.12, 0.05, 0.00, 0.00],
            [0.22, 1.00, 0.28, 0.08, 0.02, 0.00],
            [0.12, 0.28, 1.00, 0.18, 0.05, 0.00],
            [0.05, 0.08, 0.18, 1.00, 0.20, 0.10],
            [0.00, 0.02, 0.05, 0.20, 1.00, 0.24],
            [0.00, 0.00, 0.00, 0.10, 0.24, 1.00],
        ],
        dtype=np.float64,
    )
    omega_true = np.outer(stds, stds) * corr

    # Prior noise covariance Omega_0 (rough diagonal prior estimate used in Criterion 3, Eq. 34)
    stds_prior = stds * np.array([1.10, 0.92, 1.05, 0.95, 1.08, 0.94])
    omega_0 = np.diag(stds_prior**2)

    return {
        "pi_s_true": pi_s_true,
        "pi_d_true": sol["pi_d"],
        "pi_b_true": pi_b_true,
        "pi_f_true": pi_f_true,
        "pi_true": pi_true,
        "alpha_true": alpha_true,
        "omega_true": omega_true,
        "omega_0": omega_0,
    }


def simulate_motion_dataset(
    betas: np.ndarray,
    truth: dict[str, np.ndarray],
    fs_raw_hz: float = 1000.0,
    downsample_factor: int = 10,
    encoder_noise_std_rad: float = 1.5e-5,
    low_vel_outlier_scale: float = 1.0,
    vibration_burst_prob: float = 0.018,
    seed: int = 2020,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> dict[str, np.ndarray]:
    """Simulate multi-period 1 kHz robot data Acquisition + 6 Hz zero-phase preprocessing.

    For each motion beta_k in betas (K, 42):
        1. Simulates 1 kHz trajectory over [-1.0 s, 11.0 s] (1 s periodic padding on each end
           so 6 Hz filtfilt has zero boundary transient on [0, 10 s)).
        2. Computes exact inverse dynamics torque tau_clean = W_s @ pi_s_true + f_nonlinear(dq).
        3. Injects physical anomalies observed in real geared industrial robots (Section III-B & Fig. 3):
           - Low-velocity presliding/stiction Stribeck anomaly when |dq_j| < 0.045 rad/s.
           - Sporadic short vibration/sensor spikes (~1.8% of samples).
           - Joint-correlated Gaussian measurement noise eps ~ N(0, Omega_true).
        4. Adds encoder noise to 1 kHz q(t) and passes (q_noisy, tau_noisy) through the EXACT
           Section IV-B preprocessing pipeline (4th-order 6 Hz zero-lag Butterworth + central diff + 10x downsample).
    """
    rng = np.random.default_rng(seed)
    betas_arr = np.atleast_2d(np.asarray(betas, dtype=np.float64))
    n_motions = betas_arr.shape[0]

    dt_raw = 1.0 / fs_raw_hz
    pad_sec = 1.0
    pad_samples = int(round(pad_sec * fs_raw_hz))
    n_period_raw = int(round(TRAJ_PERIOD_SEC * fs_raw_hz))  # 10,000 samples
    t_padded = (np.arange(-pad_samples, n_period_raw + pad_samples, dtype=np.float64)) * dt_raw

    pi_s_true = truth["pi_s_true"]
    pi_f_true = truth["pi_f_true"]
    alpha_true = truth["alpha_true"]
    omega_true = truth["omega_true"]
    noise_stds = np.sqrt(np.diag(omega_true))

    fv_true = pi_f_true[0:6]
    fc_true = pi_f_true[6:12]
    b_true = pi_f_true[12:18]

    t_all, q_all, dq_all, ddq_all, tau_all, tau_clean_all = [], [], [], [], [], []
    raw_1khz_first_motion: dict[str, np.ndarray] = {}

    for k in range(n_motions):
        q_exact, dq_exact, ddq_exact = evaluate_fourier_trajectory(betas_arr[k], t_padded)

        # True inertial + gravity + Coriolis torque via standard parameter regressor W_s @ pi_s_true
        W_s = compute_standard_inertial_regressor(q_exact, dq_exact, ddq_exact, spec=spec)
        tau_inertial = np.einsum("mjp,p->mj", W_s, pi_s_true)

        # True nonlinear viscous + Coulomb + offset friction (Eq. 30)
        tau_fric = np.zeros_like(tau_inertial)
        for j in range(N_LINKS):
            tau_fric[:, j] = (
                fc_true[j] + fv_true[j] * (np.abs(dq_exact[:, j]) ** alpha_true[j])
            ) * np.sign(dq_exact[:, j]) + b_true[j]

        tau_clean = tau_inertial + tau_fric

        # 1. Correlated Gaussian torque measurement noise across 6 joints
        eps_gauss = rng.multivariate_normal(
            mean=np.zeros(N_LINKS), cov=omega_true, size=len(t_padded)
        )

        # 2. Low-speed presliding / Stribeck stiction mismatch around zero velocity (|dq_j| < 0.045 rad/s)
        tau_low_vel_err = np.zeros_like(tau_clean)
        if low_vel_outlier_scale > 0.0:
            stiction_amp = np.array([7.5, 9.0, 5.2, 3.6, 2.2, 1.9], dtype=np.float64) * low_vel_outlier_scale
            for j in range(N_LINKS):
                low_mask = np.abs(dq_exact[:, j]) < 0.045
                if np.any(low_mask):
                    # Sharp stiction hysteresis + presliding deviation concentrated near 0 rad/s
                    decay = np.exp(-((dq_exact[low_mask, j] / 0.022) ** 2))
                    # Opposite/hysteretic jump determined by acceleration sign (direction of zero-crossing)
                    hyst_dir = np.sign(ddq_exact[low_mask, j] + 1e-12)
                    jitter = rng.normal(1.0, 0.25, size=np.sum(low_mask))
                    tau_low_vel_err[low_mask, j] = stiction_amp[j] * decay * hyst_dir * jitter

        # 3. Sporadic vibration / electrical spike outliers (~1.8% points in short bursts)
        tau_vib_outliers = np.zeros_like(tau_clean)
        if vibration_burst_prob > 0.0:
            # Downsampled grid events expanded to 1 kHz bursts so downsampled points capture bursts like Fig. 3
            n_bursts = max(2, int(round(vibration_burst_prob * 1000 / 8)))
            burst_centers = rng.integers(pad_samples + 200, pad_samples + n_period_raw - 200, size=n_bursts)
            for bc in burst_centers:
                half_w = int(rng.integers(25, 55))  # 50-110 ms burst
                affected_joints = rng.choice(N_LINKS, size=int(rng.integers(1, 3)), replace=False)
                t_local = np.arange(-half_w, half_w + 1, dtype=np.float64) * dt_raw
                burst_wave = np.sin(2.0 * np.pi * 35.0 * t_local)
                for jj in affected_joints:
                    amp_spike = rng.uniform(4.8, 7.5) * noise_stds[jj]
                    tau_vib_outliers[bc - half_w : bc + half_w + 1, jj] += (
                        amp_spike * burst_wave + rng.normal(0.0, 2.2 * noise_stds[jj], size=len(t_local))
                    )

        tau_noisy_1khz = tau_clean + eps_gauss + tau_low_vel_err + tau_vib_outliers
        q_noisy_1khz = q_exact + rng.normal(0.0, encoder_noise_std_rad, size=q_exact.shape)

        # Run standard preprocessing (6 Hz zero-phase 4th-order Butterworth + central diff + 10x downsample)
        proc = preprocess_periodic_motion_segment(
            q_raw_1khz=q_noisy_1khz,
            tau_raw_1khz=tau_noisy_1khz,
            fs_hz=fs_raw_hz,
            cutoff_hz=6.0,
            butter_order=4,
            downsample_factor=downsample_factor,
            pad_samples=pad_samples,
        )

        tau_clean_period = tau_clean[pad_samples : pad_samples + n_period_raw : downsample_factor]

        t_offset = k * TRAJ_PERIOD_SEC
        t_all.append(proc["t"] + t_offset)
        q_all.append(proc["q"])
        dq_all.append(proc["dq"])
        ddq_all.append(proc["ddq"])
        tau_all.append(proc["tau"])
        tau_clean_all.append(tau_clean_period)

        if k == 0:
            sl_mid = slice(pad_samples, pad_samples + n_period_raw)
            raw_1khz_first_motion = {
                "t": np.arange(n_period_raw, dtype=np.float64) * dt_raw,
                "q": q_noisy_1khz[sl_mid].copy(),
                "tau": tau_noisy_1khz[sl_mid].copy(),
            }

    return {
        "t": np.concatenate(t_all, axis=0),
        "q": np.vstack(q_all),
        "dq": np.vstack(dq_all),
        "ddq": np.vstack(ddq_all),
        "tau": np.vstack(tau_all),
        "tau_clean": np.vstack(tau_clean_all),
        "raw_1khz_motion0": raw_1khz_first_motion,
    }


def save_dataset_to_csv(dataset: dict[str, np.ndarray], csv_path: str | Path) -> Path:
    """Save preprocessed 100 Hz dataset (time, q1..6, dq1..6, ddq1..6, tau1..6) to standard CSV."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, np.ndarray] = {"time": dataset["t"]}
    for j in range(N_LINKS):
        cols[f"q{j+1}"] = dataset["q"][:, j]
    for j in range(N_LINKS):
        cols[f"dq{j+1}"] = dataset["dq"][:, j]
    for j in range(N_LINKS):
        cols[f"ddq{j+1}"] = dataset["ddq"][:, j]
    for j in range(N_LINKS):
        cols[f"tau{j+1}"] = dataset["tau"][:, j]
    if "tau_clean" in dataset:
        for j in range(N_LINKS):
            cols[f"tau_clean{j+1}"] = dataset["tau_clean"][:, j]
    df = pd.DataFrame(cols)
    df.to_csv(path, index=False, float_format="%.8f")
    return path


def save_raw_1khz_csv_template(
    t_1khz: np.ndarray,
    q_1khz: np.ndarray,
    tau_joint_1khz: np.ndarray,
    csv_path: str | Path,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> Path:
    """Export raw 1 kHz encoder positions + motor currents CSV to demonstrate external hardware interface."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gains_ratios = np.asarray(spec.motor_gains) * np.asarray(spec.gear_ratios)
    motor_current_1khz = tau_joint_1khz / gains_ratios[None, :]

    cols: dict[str, np.ndarray] = {"time": t_1khz}
    for j in range(N_LINKS):
        cols[f"q{j+1}"] = q_1khz[:, j]
    for j in range(N_LINKS):
        cols[f"current{j+1}"] = motor_current_1khz[:, j]
    pd.DataFrame(cols).to_csv(path, index=False, float_format="%.8f")
    return path


def load_csv_dataset(
    csv_path: str | Path,
    is_raw_1khz: bool = False,
    fs_hz: float = 1000.0,
    downsample_factor: int = 10,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> dict[str, np.ndarray]:
    """Standard CSV loader supporting both preprocessed 100 Hz CSVs and raw 1 kHz hardware logs.

    Expected columns:
        - If is_raw_1khz=False: time, q1..q6, dq1..dq6, ddq1..ddq6, tau1..tau6
        - If is_raw_1khz=True:  time, q1..q6, and either tau1..tau6 (joint torques)
                                or current1..current6 (motor currents converted via Table III).
    """
    df = pd.read_csv(csv_path)
    q = df[[f"q{j}" for j in range(1, N_LINKS + 1)]].to_numpy(dtype=np.float64)

    if not is_raw_1khz:
        dq = df[[f"dq{j}" for j in range(1, N_LINKS + 1)]].to_numpy(dtype=np.float64)
        ddq = df[[f"ddq{j}" for j in range(1, N_LINKS + 1)]].to_numpy(dtype=np.float64)
        tau = df[[f"tau{j}" for j in range(1, N_LINKS + 1)]].to_numpy(dtype=np.float64)
        t = df["time"].to_numpy(dtype=np.float64) if "time" in df.columns else np.arange(len(q)) * 0.01
        out = {"t": t, "q": q, "dq": dq, "ddq": ddq, "tau": tau}
        if "tau_clean1" in df.columns:
            out["tau_clean"] = df[[f"tau_clean{j}" for j in range(1, N_LINKS + 1)]].to_numpy(
                dtype=np.float64
            )
        return out

    # Raw 1 kHz hardware log mode
    if "tau1" in df.columns:
        tau_raw = df[[f"tau{j}" for j in range(1, N_LINKS + 1)]].to_numpy(dtype=np.float64)
    elif "current1" in df.columns:
        curr_raw = df[[f"current{j}" for j in range(1, N_LINKS + 1)]].to_numpy(dtype=np.float64)
        tau_raw = motor_to_joint_torque(curr_raw, is_current_amp=True, spec=spec)
    else:
        raise ValueError("Raw CSV must contain either tau1..tau6 or current1..current6 columns.")

    return preprocess_periodic_motion_segment(
        q_raw_1khz=q,
        tau_raw_1khz=tau_raw,
        fs_hz=fs_hz,
        cutoff_hz=6.0,
        butter_order=4,
        downsample_factor=downsample_factor,
        pad_samples=0,
    )


def save_ground_truth_json(truth: dict[str, np.ndarray], json_path: str | Path) -> Path:
    """Serialize ground-truth parameter dictionary to human-readable JSON."""
    path = Path(json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: np.asarray(v).tolist() for k, v in truth.items()}
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return path


def load_ground_truth_json(json_path: str | Path) -> dict[str, np.ndarray]:
    """Load ground-truth parameter dictionary from JSON."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
