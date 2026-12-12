"""Master end-to-end reproduction script executing data verification, Stage 1
linear regression & WLS uncertainty analysis, Stage 2 LM-MLPNN architecture
selection & 6-joint static friction identification, plus synthetic closed-loop check.
"""

from __future__ import annotations

import argparse
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from pathlib import Path
import sys
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    create_train_test_val_split,
    generate_synthetic_ur5_static_data,
    load_nottingham_ur5_csv,
)
from src.evaluation_plotting import (
    plot_fig3_joint_angles,
    plot_fig4_wls_theta2_uncertainty,
    plot_fig5_stage1_comparison,
    plot_fig6_j3_regression_scatter,
    plot_fig7_all_joints_tracking,
    save_table2,
    save_table3,
    save_table4,
)
from src.stage1_linear_regression import extract_wls_theta2_for_fig4, run_stage1_all_methods
from src.stage2_mlp_friction import (
    OPTIMAL_ARCHITECTURE,
    evaluate_table3_architectures,
    run_stage2_all_joints,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full reproduction of Ahmadieh Khanesar et al. (2023).")
    parser.add_argument("--epochs", type=int, default=1000, help="LM training epochs (default: 1000).")
    parser.add_argument(
        "--also-run-synthetic",
        action="store_true",
        help="Also generate and validate the synthetic UR5 closed-loop dataset.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    data_dir = PROJECT_ROOT / "data"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    figures_dir = PROJECT_ROOT / "results" / "figures"

    # 1. Load real UR5 dataset (and save synthetic dataset archive)
    ds = load_nottingham_ur5_csv(data_dir)
    print(f"[1/4] Loaded {ds.source_name}: N={ds.positions.shape[0]} samples, "
          f"{len(np.unique(ds.pose_ids))} static poses.")
    plot_fig3_joint_angles(ds.positions, figures_dir / "fig3_joint_angles.png")

    # Always generate synthetic .npz artifact in data/ as documented in plan
    syn_ds = generate_synthetic_ur5_static_data(n_waypoints=650, samples_per_pose=10, seed=42)
    np.savez_compressed(
        data_dir / "synthetic_ur5_static.npz",
        positions=syn_ds.positions,
        velocities=syn_ds.velocities,
        currents=syn_ds.currents,
        pose_ids=syn_ds.pose_ids,
        true_gravity_currents=syn_ds.true_gravity_currents,
        true_friction_currents=syn_ds.true_friction_currents,
    )

    # 2. Stage 1: Five linear regression estimators & WLS uncertainty analysis
    print("[2/4] Running Stage 1: LS, Ridge, LASSO, Elastic Net, and WLS...")
    stage1_res = run_stage1_all_methods(
        positions=ds.positions,
        currents=ds.currents,
        pose_ids=ds.pose_ids,
        alpha=0.001,
        tol=1e-8,
        include_gravity_const=False,
    )
    df_t2 = save_table2(stage1_res, tables_dir)
    print(df_t2.to_string(index=False))

    theta2, theta2_std = extract_wls_theta2_for_fig4(ds.positions, ds.currents, ds.pose_ids)
    plot_fig4_wls_theta2_uncertainty(theta2, theta2_std, figures_dir / "fig4_wls_theta2_uncertainty.png")
    plot_fig5_stage1_comparison(ds.currents, stage1_res, figures_dir / "fig5_stage1_current_comparison.png")

    # 3. Stage 2: Table III MLPNN structure comparison (75% / 20% / 5% split, 1000 LM epochs)
    split = create_train_test_val_split(ds.positions.shape[0], 0.75, 0.20, 0.05, seed=42)
    wls_joints = stage1_res.per_method_joints["WLS"]
    wls_preds = {j: wls_joints[j].predicted_current for j in range(6)}

    print(f"\n[3/4] Running Stage 2 Table III: 8 MLPNN architectures ({args.epochs} LM epochs each)...")
    # Evaluate Table III on Joint #2 (main lifting joint with largest static friction residual ~0.21 A)
    arch_rows = evaluate_table3_architectures(
        positions=ds.positions,
        wls_residual_target=wls_joints[1].residual_current,
        train_idx=split.train_idx,
        test_idx=split.test_idx,
        val_idx=split.val_idx,
        epochs=args.epochs,
        seed=42,
    )
    df_t3 = save_table3(arch_rows, tables_dir)
    print(df_t3.to_string(index=False))

    # 4. Stage 2: Optimal 4-20-20-10-1 MLPNN across all 6 joints (Table IV, Fig. 6, Fig. 7)
    print(f"\n[4/4] Training optimal {OPTIMAL_ARCHITECTURE} LM-MLPNN across all 6 joints...")
    stage2_res = run_stage2_all_joints(
        positions=ds.positions,
        currents=ds.currents,
        wls_gravity_predictions=wls_preds,
        train_idx=split.train_idx,
        test_idx=split.test_idx,
        val_idx=split.val_idx,
        architecture=OPTIMAL_ARCHITECTURE,
        epochs=args.epochs,
        seed=42,
    )
    df_t4 = save_table4(stage2_res, tables_dir)
    print(df_t4.to_string(index=False))

    plot_fig6_j3_regression_scatter(
        currents=ds.currents,
        j3_res=stage2_res[2],
        train_idx=split.train_idx,
        test_idx=split.test_idx,
        out_path=figures_dir / "fig6_j3_regression_scatter.png",
    )
    plot_fig7_all_joints_tracking(
        currents=ds.currents,
        stage2_res=stage2_res,
        out_path=figures_dir / "fig7_all_joints_static_model.png",
    )

    if args.also_run_synthetic:
        print("\n[Bonus] Running closed-loop verification on synthetic UR5 dataset...")
        s1_syn = run_stage1_all_methods(syn_ds.positions, syn_ds.currents, syn_ds.pose_ids)
        save_table2(s1_syn, tables_dir, prefix="synthetic_")
        sp_syn = create_train_test_val_split(syn_ds.positions.shape[0], 0.75, 0.20, 0.05, seed=42)
        s2_syn = run_stage2_all_joints(
            positions=syn_ds.positions,
            currents=syn_ds.currents,
            wls_gravity_predictions={
                j: s1_syn.per_method_joints["WLS"][j].predicted_current for j in range(6)
            },
            train_idx=sp_syn.train_idx,
            test_idx=sp_syn.test_idx,
            val_idx=sp_syn.val_idx,
            architecture=OPTIMAL_ARCHITECTURE,
            epochs=300,
            seed=42,
        )
        df_syn_t4 = save_table4(s2_syn, tables_dir, prefix="synthetic_")
        print(df_syn_t4.to_string(index=False))

    total_dt = time.perf_counter() - t_start
    print(f"\nAll experiments finished successfully in {total_dt:.1f} s.")


if __name__ == "__main__":
    main()
