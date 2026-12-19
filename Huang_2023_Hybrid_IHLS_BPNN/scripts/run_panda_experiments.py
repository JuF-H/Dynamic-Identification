"""Run full Franka Emika Panda (7-DOF) dynamic parameter identification & BPNN friction mapping experiments
(reproducing Section V-C: Fig. 6, Fig. 7, Table V, Table VI, Table VII, and Table IX).
"""

import argparse
from pathlib import Path
import sys
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.robots import get_panda_config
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


def run_panda_pipeline(n_repeats: int = 10, force_regen: bool = False) -> dict:
    t0 = time.perf_counter()
    robot = get_panda_config()
    base_struct = build_base_parameter_structure(robot)
    data_root = PROJECT_ROOT / "data"
    results_dir = PROJECT_ROOT / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"

    print(f"[Panda] Loading/generating 13-trajectory x {n_repeats}-repeat database...")
    db = load_or_generate_database(
        robot, base_struct, data_root=data_root, n_repeats=n_repeats, force_regenerate=force_regen
    )

    # 1. Parameter identification on Panda-Trajectory 1
    q_id, dq_id, ddq_id, tau_id = db.ident_traj.stacked()
    print(f"[Panda] Running LS, FBPE-OLS, and IHLS on {q_id.shape[0]} samples (n_ib={base_struct.n_ib})...")
    ls_model = identify_ls(robot, base_struct, q_id, dq_id, ddq_id, tau_id)
    fbpe_model = identify_fbpe_ols(robot, base_struct, q_id, dq_id, ddq_id, tau_id)
    ihls_model = identify_ihls(
        robot, base_struct, q_id, dq_id, ddq_id, tau_id, tol_c=0.001, tol_gamma=0.001
    )

    # 2. Validation on Panda-VT1..VT4 (Table V, Table VI, Fig. 6)
    vt_models = {"LS": ls_model, "FBPE-OLS": fbpe_model, "IHLS": ihls_model}
    df_table5 = export_vt_rmse_table(
        robot,
        base_struct,
        db.vt_trajs,
        vt_models,
        tables_dir / "table_V_panda_vt_rmse",
        "Table V: RMSE of Panda-VT1 to Panda-VT4 (Nm)",
    )
    df_table6 = export_relative_error_table(
        robot,
        base_struct,
        db.vt_trajs,
        ["Panda-VT1", "Panda-VT2", "Panda-VT3", "Panda-VT4"],
        vt_models,
        tables_dir / "table_VI_panda_vt_relative_error",
        "Table VI: Overall Percentage of the Relative Torque Error of Panda-VT1 to Panda-VT4 (%)",
    )
    for vt_idx, vt_traj in enumerate(db.vt_trajs, start=1):
        plot_vt_torque_comparison(
            robot,
            base_struct,
            vt_traj,
            vt_models,
            figures_dir / f"fig6_panda_vt{vt_idx}_torque_comparison.png",
            f"Fig. 6 (VT{vt_idx}): Comparison between measured and estimated torques for Panda-VT{vt_idx}",
        )

    # 3. Train per-joint 4-10-1 BPNN on Set 1 (Trajectories 6..9, 8:2 train/val split, Section V-C3)
    q_bp_list, dq_bp_list, ddq_bp_list, tau_bp_list = [], [], [], []
    for tr in db.bpnn_train_trajs:
        qs, dqs, ddqs, taus = tr.stacked()
        q_bp_list.append(qs)
        dq_bp_list.append(dqs)
        ddq_bp_list.append(ddqs)
        tau_bp_list.append(taus)

    print(f"[Panda] Training per-joint 4-10-1 BPNN (train/val = 8:2)...")
    ihls_bpnn_model = train_ihls_bpnn(
        robot,
        base_struct,
        ihls_model,
        np.vstack(q_bp_list),
        np.vstack(dq_bp_list),
        np.vstack(ddq_bp_list),
        np.vstack(tau_bp_list),
    )

    # 4. Evaluate all 4 methods on Testing Set 2 (Panda-Test1..Test4: Fig. 7 & Table VII)
    test_models = {
        "LS": ls_model,
        "FBPE-OLS": fbpe_model,
        "IHLS": ihls_model,
        "IHLS-BPNN": ihls_bpnn_model,
    }
    df_table7 = export_relative_error_table(
        robot,
        base_struct,
        db.test_trajs,
        ["Panda-Test1", "Panda-Test2", "Panda-Test3", "Panda-Test4"],
        test_models,
        tables_dir / "table_VII_panda_test_relative_error",
        "Table VII: Overall Percentage of the Relative Torque Error of Panda Testing Set (%)",
    )
    df_radar = plot_test_rmse_radar(
        robot,
        base_struct,
        db.test_trajs,
        test_models,
        figures_dir / "fig7_panda_test_rmse_radar.png",
        "Fig. 7: Radar chart of RMSE of the Panda Testing Set",
    )
    df_radar.to_csv(tables_dir / "fig7_panda_test_joint_rmse.csv", index=False)

    # 5. Export identified base parameters (Table IX)
    df_table9 = export_identified_parameters_table(
        robot,
        base_struct,
        ls_model,
        fbpe_model,
        ihls_model,
        tables_dir / "table_IX_panda_identified_parameters",
        "Table IX: Identification Result of Franka Emika Panda",
    )

    elapsed = time.perf_counter() - t0
    print(f"[Panda] Completed in {elapsed:.2f}s. Overall Test Relative Error (%):\n{df_table7.to_string(index=False)}\n")
    return {
        "table_V": df_table5,
        "table_VI": df_table6,
        "table_VII": df_table7,
        "table_IX": df_table9,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Franka Emika Panda identification & BPNN experiments.")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--force-regen", action="store_true")
    args = parser.parse_args()
    run_panda_pipeline(n_repeats=args.n_repeats, force_regen=args.force_regen)


if __name__ == "__main__":
    main()
