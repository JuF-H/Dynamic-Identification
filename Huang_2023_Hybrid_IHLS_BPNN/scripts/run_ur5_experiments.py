"""Run full UR5 (6-DOF) dynamic parameter identification & BPNN friction mapping experiments
(reproducing Section V-B: Fig. 3, Fig. 4, Table II, Table III, Table IV, and Table VIII).
"""

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.robots import get_ur5_config
from src.base_parameters import build_base_parameter_structure
from src.dataset import load_or_generate_database
from src.identifiers import identify_ls, identify_fbpe_ols, identify_ihls
from src.bpnn_friction import train_ihls_bpnn
from src.evaluation_plotting import (
    export_vt_rmse_table,
    export_relative_error_table,
    export_identified_parameters_table,
    plot_vt_torque_comparison,
    plot_test_rmse_radar,
)
import numpy as np


def run_ur5_pipeline(n_repeats: int = 10, force_regen: bool = False) -> dict:
    t0 = time.perf_counter()
    robot = get_ur5_config()
    base_struct = build_base_parameter_structure(robot)
    data_root = PROJECT_ROOT / "data"
    results_dir = PROJECT_ROOT / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"

    print(f"[UR5] Loading/generating 13-trajectory x {n_repeats}-repeat database...")
    db = load_or_generate_database(
        robot, base_struct, data_root=data_root, n_repeats=n_repeats, force_regenerate=force_regen
    )

    # 1. Parameter identification on UR5-Trajectory 1 (stacked across repetitions)
    q_id, dq_id, ddq_id, tau_id = db.ident_traj.stacked()
    print(f"[UR5] Running LS, FBPE-OLS, and IHLS on {q_id.shape[0]} samples (n_ib={base_struct.n_ib})...")
    ls_model = identify_ls(robot, base_struct, q_id, dq_id, ddq_id, tau_id)
    fbpe_model = identify_fbpe_ols(robot, base_struct, q_id, dq_id, ddq_id, tau_id)
    ihls_model = identify_ihls(
        robot, base_struct, q_id, dq_id, ddq_id, tau_id, tol_c=0.001, tol_gamma=0.001
    )

    # 2. Validation on UR5-VT1..VT4 (Table II, Table III, Fig. 3)
    vt_models = {"LS": ls_model, "FBPE-OLS": fbpe_model, "IHLS": ihls_model}
    df_table2 = export_vt_rmse_table(
        robot,
        base_struct,
        db.vt_trajs,
        vt_models,
        tables_dir / "table_II_ur5_vt_rmse",
        "Table II: RMSE of UR5-VT1 to UR5-VT4 (Nm)",
    )
    df_table3 = export_relative_error_table(
        robot,
        base_struct,
        db.vt_trajs,
        ["VT1", "VT2", "VT3", "VT4"],
        vt_models,
        tables_dir / "table_III_ur5_vt_relative_error",
        "Table III: Overall Percentage of the Relative Torque Error of UR5-VT1 to UR5-VT4 (%)",
    )
    for vt_idx, vt_traj in enumerate(db.vt_trajs, start=1):
        plot_vt_torque_comparison(
            robot,
            base_struct,
            vt_traj,
            vt_models,
            figures_dir / f"fig3_ur5_vt{vt_idx}_torque_comparison.png",
            f"Fig. 3 (VT{vt_idx}): Comparison between measured and estimated torques for UR5-VT{vt_idx}",
        )

    # 3. Train per-joint 4-10-1 BPNN on Set 1 (Trajectories 6..9, 9:1 train/val split, Section V-B3)
    q_bp_list, dq_bp_list, ddq_bp_list, tau_bp_list = [], [], [], []
    for tr in db.bpnn_train_trajs:
        qs, dqs, ddqs, taus = tr.stacked()
        q_bp_list.append(qs)
        dq_bp_list.append(dqs)
        ddq_bp_list.append(ddqs)
        tau_bp_list.append(taus)

    print(f"[UR5] Training per-joint 4-10-1 BPNN (train/val = 9:1)...")
    ihls_bpnn_model = train_ihls_bpnn(
        robot,
        base_struct,
        ihls_model,
        np.vstack(q_bp_list),
        np.vstack(dq_bp_list),
        np.vstack(ddq_bp_list),
        np.vstack(tau_bp_list),
    )

    # 4. Evaluate all 4 methods on Testing Set 2 (UR5-Test1..Test4: Fig. 4 & Table IV)
    test_models = {
        "LS": ls_model,
        "FBPE-OLS": fbpe_model,
        "IHLS": ihls_model,
        "IHLS-BPNN": ihls_bpnn_model,
    }
    df_table4 = export_relative_error_table(
        robot,
        base_struct,
        db.test_trajs,
        ["UR5-Test1", "UR5-Test2", "UR5-Test3", "UR5-Test4"],
        test_models,
        tables_dir / "table_IV_ur5_test_relative_error",
        "Table IV: Overall Percentage of the Relative Torque Error of UR5 Testing Set (%)",
    )
    df_radar = plot_test_rmse_radar(
        robot,
        base_struct,
        db.test_trajs,
        test_models,
        figures_dir / "fig4_ur5_test_rmse_radar.png",
        "Fig. 4: Radar chart of RMSE of the UR5 testing set",
    )
    df_radar.to_csv(tables_dir / "fig4_ur5_test_joint_rmse.csv", index=False)

    # 5. Export identified base parameters (Table VIII)
    df_table8 = export_identified_parameters_table(
        robot,
        base_struct,
        ls_model,
        fbpe_model,
        ihls_model,
        tables_dir / "table_VIII_ur5_identified_parameters",
        "Table VIII: Identification Result of UR5",
    )

    elapsed = time.perf_counter() - t0
    print(f"[UR5] Completed in {elapsed:.2f}s. Overall Test Relative Error (%):\n{df_table4.to_string(index=False)}\n")
    return {
        "table_II": df_table2,
        "table_III": df_table3,
        "table_IV": df_table4,
        "table_VIII": df_table8,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UR5 identification & BPNN experiments.")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--force-regen", action="store_true")
    args = parser.parse_args()
    run_ur5_pipeline(n_repeats=args.n_repeats, force_regen=args.force_regen)


if __name__ == "__main__":
    main()
