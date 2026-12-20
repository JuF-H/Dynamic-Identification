"""Step 1: Load external 1 kHz robot CSVs if available, otherwise generate high-fidelity 6-DoF synthetic dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import RobotDHConfig
from src.rbd_regressor import BaseParameterReducer
from src.synthetic_plant import SyntheticRobotPlant, load_trajectory_csv, save_trajectory_csv
from src.trajectory import (
    FourierTrajectoryParams,
    generate_cartesian_z_payload_trajectory,
    generate_spliced_five_part_trajectory,
    optimize_fourier_excitation,
)

REQUIRED_FILES = [
    "rbd_id_traj.csv",
    "cnn_train_spliced.csv",
    "test_low_speed.csv",
    "test_medium_speed.csv",
    "test_high_speed.csv",
    "payload_0.568kg_15s.csv",
    "payload_0.568kg_30s.csv",
    "payload_0.568kg_60s.csv",
    "payload_1.581kg_15s.csv",
    "payload_1.581kg_30s.csv",
    "payload_1.581kg_60s.csv",
]


def run_step1(mode: str = "full", force_regen: bool = False) -> dict[str, str]:
    data_dir = PROJECT_ROOT / "data"
    ext_dir = data_dir / "external"
    syn_dir = data_dir / "synthetic"
    manifest_path = data_dir / "dataset_manifest.json"

    # 1. Priority check: external real 1 kHz CSV files
    if ext_dir.exists() and all((ext_dir / fname).exists() for fname in REQUIRED_FILES):
        print(f"[Step 1] Found complete external dataset in {ext_dir}. Validating format...")
        manifest = {"source": "external", "mode": mode, "files": {}}
        for fname in REQUIRED_FILES:
            fpath = ext_dir / fname
            _ = load_trajectory_csv(fpath)
            manifest["files"][fname] = str(fpath)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest["files"]

    # 2. High-fidelity 6-DoF synthetic closed-loop generation
    if (
        not force_regen
        and manifest_path.exists()
        and all((syn_dir / fname).exists() for fname in REQUIRED_FILES)
    ):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("mode") == mode and existing.get("source") == "synthetic":
            print(f"[Step 1] Reusing existing '{mode}' synthetic dataset in {syn_dir}.")
            return existing["files"]

    syn_dir.mkdir(parents=True, exist_ok=True)
    dh = RobotDHConfig.zhuang2022_6dof()
    reducer = BaseParameterReducer.build(dh=dh, include_friction=True)
    plant = SyntheticRobotPlant.create_default()
    dt = 0.001  # 1 ms (1 kHz) sampling

    train_points = 208000 if mode == "full" else 30000
    low_test_points = 60000 if mode == "full" else 12000
    med_test_points = 30000 if mode == "full" else 10000
    high_test_points = 20000 if mode == "full" else 10000

    print(f"[Step 1] Generating '{mode}' 6-DoF synthetic dataset at 1 kHz (train N={train_points})...")
    q_work_center = np.deg2rad(np.array([15.0, -25.0, -35.0, 0.0, -30.0, 15.0], dtype=np.float64))

    def _rescale_around_center(
        traj: FourierTrajectoryParams,
        target_pos_span: float,
        target_max_vel: float,
        omega_eval: float,
    ) -> FourierTrajectoryParams:
        """Center trajectory around robot working home q_work_center with controlled workspace & velocity span."""
        t_chk = np.linspace(0.0, 2.0 * np.pi / omega_eval, 400, endpoint=False)
        tmp = FourierTrajectoryParams(a=traj.a.copy(), b=traj.b.copy(), q0=q_work_center.copy(), omega=omega_eval)
        q_c, dq_c, _ = tmp.evaluate(t_chk)
        a_new = tmp.a.copy()
        b_new = tmp.b.copy()
        for j in range(6):
            pos_amp = float(np.max(np.abs(q_c[:, j] - q_work_center[j])))
            vel_amp = float(np.max(np.abs(dq_c[:, j])))
            s_pos = target_pos_span / max(pos_amp, 1e-8)
            s_vel = target_max_vel / max(vel_amp, 1e-8)
            s = min(s_pos, s_vel)
            a_new[j] *= s
            b_new[j] *= s
        return FourierTrajectoryParams(a=a_new, b=b_new, q0=q_work_center.copy(), omega=omega_eval)

    # A. RBD identification trajectory: full-workspace well-conditioned 5th-order Fourier trajectory
    # (omega = 0.2*pi rad/s, T = 10 s; repeated 2 periods = 20,000 pts for clean zero-phase filtering & low cond)
    rbd_traj, cond_rbd = optimize_fourier_excitation(
        dh=dh,
        reducer=reducer,
        omega=0.2 * np.pi,
        max_vel_rad_s=1.35,
        max_acc_rad_s2=4.8,
        n_candidates=120,
        seed=101,
    )
    print(f"  - RBD excitation trajectory optimized: cond(Y_tilde) = {cond_rbd:.2f}")
    t_rbd = np.arange(10000, dtype=np.float64) * dt
    q_rbd, dq_rbd, ddq_rbd = rbd_traj.evaluate(t_rbd)
    raw_rbd = plant.simulate_raw_measurements(t_rbd, q_rbd, dq_rbd, ddq_rbd, payload_mass_kg=0.0, seed=1001)
    save_trajectory_csv(syn_dir / "rbd_id_traj.csv", raw_rbd)

    # B. CNN 5-part spliced training trajectory F_i(t) (Step 1-2, Fig. 3): C^2-continuous across all 5 parts!
    # In 'full' mode: 208,000 points (base Part 1 period = 13.867 s -> total 208 s).
    # In 'fast' mode: 60,000 points of C^2-continuous 5-part spliced trajectory (Part 1 = 4s .. Part 5 = 20s)
    # scaled so Part 1 peak speed is ~1.25 rad/s and Part 5 peak speed is ~0.25 rad/s (zero discontinuities!).
    spliced_pts = 208000 if mode == "full" else 60000
    omega_part1 = 2.0 * np.pi / ((spliced_pts * dt) / 15.0)

    cnn_base_raw, cond_cnn = optimize_fourier_excitation(
        dh=dh,
        reducer=reducer,
        omega=omega_part1,
        max_vel_rad_s=1.30,
        max_acc_rad_s2=5.2,
        n_candidates=100,
        seed=202,
    )
    cnn_base_traj = _rescale_around_center(
        cnn_base_raw,
        target_pos_span=0.72,
        target_max_vel=1.28,
        omega_eval=omega_part1,
    )
    print(f"  - CNN base trajectory optimized: cond(Y_tilde) = {cond_cnn:.2f}")

    t_train, q_train, dq_train, ddq_train = generate_spliced_five_part_trajectory(
        cnn_base_traj,
        dt=dt,
        total_points=spliced_pts,
    )
    raw_train = plant.simulate_raw_measurements(
        t_train, q_train, dq_train, ddq_train, payload_mass_kg=0.0, seed=2002
    )
    save_trajectory_csv(syn_dir / "cnn_train_spliced.csv", raw_train)
    print(
        f"  - Saved cnn_train_spliced.csv: N={len(t_train)}, "
        f"max|q-q_c|={np.max(np.abs(q_train - q_work_center)):.3f} rad, max|dq|={np.max(np.abs(dq_train)):.3f} rad/s"
    )

    # C. Validation / Generalization trajectories at Low, Medium, and High speeds (distinct Fourier seeds)
    # Note: Low speed uses t_scale=6.0 (single 60 s period = 60,000 pts matching Fig. 6 without mid-run stops!)
    test_specs = [
        # (filename, seed_opt, target_pos_span, target_max_vel_eff, t_scale, n_pts, seed_sim)
        ("test_low_speed.csv", 303, 0.44, 0.28, 6.0, low_test_points, 3001),
        ("test_medium_speed.csv", 404, 0.44, 0.65, 1.5, med_test_points, 3002),
        ("test_high_speed.csv", 505, 0.44, 1.15, 0.74, high_test_points, 3003),
    ]
    for fname, seed_opt, pos_span, vmax_eff, t_scale, n_pts, seed_sim in test_specs:
        omega_eff = (0.2 * np.pi) / t_scale
        traj_raw, _ = optimize_fourier_excitation(
            dh=dh,
            reducer=reducer,
            omega=omega_eff,
            max_vel_rad_s=vmax_eff,
            max_acc_rad_s2=6.5,
            n_candidates=60,
            seed=seed_opt,
        )
        traj_scaled = _rescale_around_center(
            traj_raw,
            target_pos_span=pos_span,
            target_max_vel=vmax_eff,
            omega_eval=omega_eff,
        )
        t_te = np.arange(n_pts, dtype=np.float64) * dt
        q_te, dq_te, ddq_te = traj_scaled.evaluate(t_te, time_scale=1.0)
        raw_te = plant.simulate_raw_measurements(t_te, q_te, dq_te, ddq_te, payload_mass_kg=0.0, seed=seed_sim)
        save_trajectory_csv(syn_dir / fname, raw_te)
        print(
            f"  - Saved {fname}: N={n_pts}, max|q-q_c|={np.max(np.abs(q_te - q_work_center)):.3f} rad, "
            f"max|dq|={np.max(np.abs(dq_te)):.3f} rad/s, max|ddq|={np.max(np.abs(ddq_te)):.3f} rad/s^2"
        )

    # D. Payload identification Cartesian Z trajectories: {0.568, 1.581} kg x {15, 30, 60} s
    for dur_idx, dur_s in enumerate((15, 30, 60)):
        t_p, q_p, dq_p, ddq_p = generate_cartesian_z_payload_trajectory(
            duration_s=float(dur_s),
            dt=dt,
            z_stroke_m=0.34,
            n_cycles=1,
            dh=dh,
        )
        for m_idx, mass_kg in enumerate((0.568, 1.581)):
            fname = f"payload_{mass_kg:.3f}kg_{dur_s}s.csv"
            raw_p = plant.simulate_raw_measurements(
                t_p,
                q_p,
                dq_p,
                ddq_p,
                payload_mass_kg=mass_kg,
                seed=5000 + 10 * dur_idx + m_idx,
            )
            save_trajectory_csv(syn_dir / fname, raw_p)
            print(f"  - Saved {fname}: N={len(t_p)}")

    files_map = {fname: str(syn_dir / fname) for fname in REQUIRED_FILES}
    manifest = {"source": "synthetic", "mode": mode, "files": files_map}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Step 1] Dataset manifest written to {manifest_path}.")
    return files_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or load 6-DoF 1 kHz robot dataset.")
    parser.add_argument("--mode", choices=["full", "fast"], default="full")
    parser.add_argument("--force", action="store_true", help="Force regeneration of synthetic data.")
    args = parser.parse_args()
    run_step1(mode=args.mode, force_regen=args.force)


if __name__ == "__main__":
    main()
