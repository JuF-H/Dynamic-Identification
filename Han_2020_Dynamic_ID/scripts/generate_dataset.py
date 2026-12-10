"""Step 1 Script: Optimize Exciting Trajectories (Criterion 1-3) & Generate Synthetic Datasets.

Produces:
    - data/synthetic/ground_truth.json
    - data/synthetic/train_criterion3_5000pts.csv      (5 motions x 1000 pts = 5000 samples, Y: 30000x58)
    - data/synthetic/val_criterion2_4000pts.csv        (4 motions x 1000 pts = 4000 samples, Y: 24000x58)
    - data/external_csv_template/sample_raw_1khz.csv   (10,000 samples @ 1 kHz raw encoder + motor current)
    - results/tables/table02_trajectory_optimization.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_io import (
    build_physically_consistent_ground_truth,
    save_dataset_to_csv,
    save_ground_truth_json,
    save_raw_1khz_csv_template,
    simulate_motion_dataset,
)
from src.trajectory_opt import optimize_sequential_trajectories


def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Building physically consistent ground-truth parameters for Foxbot A-05-2...")
    truth = build_physically_consistent_ground_truth()
    syn_dir = PROJECT_ROOT / "data" / "synthetic"
    tpl_dir = PROJECT_ROOT / "data" / "external_csv_template"
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    syn_dir.mkdir(parents=True, exist_ok=True)
    tpl_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    save_ground_truth_json(truth, syn_dir / "ground_truth.json")
    omega_0 = truth["omega_0"]
    print(f"      cond(Omega_true) = {np.linalg.cond(truth['omega_true']):.2f}, "
          f"cond(Omega_0) = {np.linalg.cond(omega_0):.2f}")

    # Optimize Criterion 1 (5 motions, benchmark comparison for Table II),
    # Criterion 2 (4 motions, used for Cross-Validation per Section IV-B),
    # Criterion 3 (5 motions with noise prior Omega_0, used for Identification per Section IV-B)
    print("[2/4] Optimizing sequential exciting trajectories (Criterion 1, 2, 3)...")
    opt_c1 = optimize_sequential_trajectories(
        criterion=1, n_motions=5, omega_0=omega_0, max_no_improve_trials=2, max_iter_per_trial=25, seed=101
    )
    opt_c2 = optimize_sequential_trajectories(
        criterion=2, n_motions=4, omega_0=omega_0, max_no_improve_trials=3, max_iter_per_trial=30, seed=202
    )
    opt_c3 = optimize_sequential_trajectories(
        criterion=3, n_motions=5, omega_0=omega_0, max_no_improve_trials=3, max_iter_per_trial=30, seed=303
    )

    # Export Table II comparison CSV
    rows_t2 = []
    for crit_name, opt_res in [("Criterion 1", opt_c1), ("Criterion 2", opt_c2), ("Criterion 3", opt_c3)]:
        for m in opt_res["history_metrics"]:
            rows_t2.append(
                {
                    "criterion": crit_name,
                    "itr": int(m["motion_step"]),
                    "cond_Yi_star": round(m["cond_Yi_star"], 2),
                    "cond_Yg_star": round(m["cond_Yg_star"], 2),
                    "cond_Yf_star": round(m["cond_Yf_star"], 2),
                    "cond_Y_star": round(m["cond_Y_star"], 2),
                    "cond_Y": round(m["cond_Y"], 2),
                }
            )
    df_t2 = pd.DataFrame(rows_t2)
    df_t2.to_csv(tbl_dir / "table02_trajectory_optimization.csv", index=False)
    print("\n--- Trajectory Optimization Summary (Aligned with Table II) ---")
    print(df_t2.to_string(index=False))

    # Save optimized trajectory Fourier parameters beta
    traj_meta = {
        "criterion1_betas": opt_c1["betas"].tolist(),
        "criterion2_val_betas": opt_c2["betas"].tolist(),
        "criterion3_train_betas": opt_c3["betas"].tolist(),
    }
    (syn_dir / "optimized_trajectories.json").write_text(
        json.dumps(traj_meta, indent=2), encoding="utf-8"
    )

    print("\n[3/4] Simulating 1 kHz closed-loop acquisition + 6 Hz zero-phase Butterworth preprocessing...")
    ds_train = simulate_motion_dataset(
        betas=opt_c3["betas"],
        truth=truth,
        fs_raw_hz=1000.0,
        downsample_factor=10,
        seed=2020,
    )
    ds_val = simulate_motion_dataset(
        betas=opt_c2["betas"],
        truth=truth,
        fs_raw_hz=1000.0,
        downsample_factor=10,
        seed=2021,
    )

    train_csv = save_dataset_to_csv(ds_train, syn_dir / "train_criterion3_5000pts.csv")
    val_csv = save_dataset_to_csv(ds_val, syn_dir / "val_criterion2_4000pts.csv")

    print("[4/4] Exporting external 1 kHz hardware CSV template...")
    raw0 = ds_train["raw_1khz_motion0"]
    raw_csv = save_raw_1khz_csv_template(
        raw0["t"], raw0["q"], raw0["tau"], tpl_dir / "sample_raw_1khz.csv"
    )
    readme_tpl = (
        "# External Robot Data CSV Specification\n\n"
        "Use `src.dataset_io.load_csv_dataset(csv_path, is_raw_1khz=...)` to load your real robot logs:\n"
        "1. **Raw 1 kHz hardware log (`is_raw_1khz=True`)**: Columns `time, q1..q6, current1..current6` "
        "(or `tau1..tau6`). Automatically runs 6 Hz 4th-order zero-phase Butterworth filtering, "
        "central-difference differentiation, Table III gain/gear conversion, and 10x downsampling.\n"
        "2. **Preprocessed 100 Hz log (`is_raw_1khz=False`)**: Columns `time, q1..q6, dq1..dq6, ddq1..ddq6, tau1..tau6`.\n"
    )
    (tpl_dir / "README_CSV_FORMAT.md").write_text(readme_tpl, encoding="utf-8")

    print(f"\nDataset generation completed in {time.perf_counter() - t0:.2f} s.")
    print(f"  Train CSV (5000 pts -> 30000x58): {train_csv}")
    print(f"  Val CSV   (4000 pts -> 24000x58): {val_csv}")
    print(f"  Raw 1kHz Template               : {raw_csv}")


if __name__ == "__main__":
    main()
