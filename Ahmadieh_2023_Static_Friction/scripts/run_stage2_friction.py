"""Entry script 3: Run Stage 2 LM-MLPNN static friction identification, Table III
architecture comparison, and full 6-joint end-to-end evaluation (Table IV, Fig. 6, Fig. 7).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    create_train_test_val_split,
    generate_synthetic_ur5_static_data,
    load_nottingham_ur5_csv,
)
from src.evaluation_plotting import (
    plot_fig6_j3_regression_scatter,
    plot_fig7_all_joints_tracking,
    save_table3,
    save_table4,
)
from src.stage1_linear_regression import run_stage1_all_methods
from src.stage2_mlp_friction import (
    OPTIMAL_ARCHITECTURE,
    evaluate_table3_architectures,
    run_stage2_all_joints,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 LM-MLPNN static friction benchmark.")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic UR5 data.")
    parser.add_argument("--epochs", type=int, default=1000, help="LM epochs (default: 1000).")
    parser.add_argument(
        "--skip-table3",
        action="store_true",
        help="Skip 8-architecture Table III sweep and only train optimal 4-20-20-10-1.",
    )
    parser.add_argument(
        "--table3-joint",
        type=int,
        default=1,
        help="0-based joint index for Table III structure comparison (default: 1 -> Joint #2).",
    )
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    figures_dir = PROJECT_ROOT / "results" / "figures"

    if args.synthetic or not (data_dir / "Positions_reduced.csv").exists():
        ds = generate_synthetic_ur5_static_data()
        prefix = "synthetic_"
    else:
        ds = load_nottingham_ur5_csv(data_dir)
        prefix = ""

    split = create_train_test_val_split(
        ds.positions.shape[0], train_ratio=0.75, test_ratio=0.20, val_ratio=0.05, seed=42
    )
    print(
        f"Dataset: {ds.source_name} | Total N={ds.positions.shape[0]} "
        f"(Train={len(split.train_idx)}, Test={len(split.test_idx)}, Val={len(split.val_idx)})"
    )

    stage1_res = run_stage1_all_methods(
        positions=ds.positions,
        currents=ds.currents,
        pose_ids=ds.pose_ids,
    )
    wls_joints = stage1_res.per_method_joints["WLS"]
    wls_preds = {j: wls_joints[j].predicted_current for j in range(6)}

    if not args.skip_table3:
        j_t3 = args.table3_joint
        print(
            f"\nRunning Table III MLPNN structure comparison (8 architectures, {args.epochs} LM epochs) "
            f"on Joint #{j_t3 + 1} WLS residual..."
        )
        arch_rows = evaluate_table3_architectures(
            positions=ds.positions,
            wls_residual_target=wls_joints[j_t3].residual_current,
            train_idx=split.train_idx,
            test_idx=split.test_idx,
            val_idx=split.val_idx,
            epochs=args.epochs,
            seed=42,
        )
        df_t3 = save_table3(arch_rows, tables_dir, prefix=prefix)
        print("\n=== Table III: MLPNN Structure Selection Results ===")
        print(df_t3.to_string(index=False))

    print(
        f"\nTraining optimal {OPTIMAL_ARCHITECTURE} LM-MLPNN across all 6 joints ({args.epochs} epochs)..."
    )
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

    df_t4 = save_table4(stage2_res, tables_dir, prefix=prefix)
    print("\n=== Table IV: End-to-End Identification Errors on Each Joint ===")
    print(df_t4.to_string(index=False))

    plot_fig6_j3_regression_scatter(
        currents=ds.currents,
        j3_res=stage2_res[2],
        train_idx=split.train_idx,
        test_idx=split.test_idx,
        out_path=figures_dir / f"{prefix}fig6_j3_regression_scatter.png",
    )
    plot_fig7_all_joints_tracking(
        currents=ds.currents,
        stage2_res=stage2_res,
        out_path=figures_dir / f"{prefix}fig7_all_joints_static_model.png",
    )
    print(f"\nSaved Table IV and Figs. 6-7 to {PROJECT_ROOT / 'results'}")


if __name__ == "__main__":
    main()
