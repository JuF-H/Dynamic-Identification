"""
Case 1: Comparison on a Horizontal Base Plate (Paper Section VI.A, Fig. 4, Fig. 5, Table II, Table III).
Compares RSIH (based on EDS W_bar_b in R^{6x83}) against WLS and LMI-Full (based on BDS W_b1 in R^{6x53})
across all 20 trajectory combinations DS_1 .. DS_20 and 4 validation trajectories VT1 .. VT4.
"""

from __future__ import annotations
import csv
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_datasets import generate_all_datasets, unpack_groups
from src.baselines import lmi_full_identify, wls_identify
from src.data_generator import assemble_20_datasets
from src.metrics_plotting import evaluate_model_predictions, plot_case1_fig4, plot_case1_fig5_radar
from src.regressor_eds_bds import (
    build_base_reduction,
    compute_eds_regressor,
    compute_standard_regressor,
)
from src.robot_kinematics import GRAVITY_DIR_HORIZONTAL, GRAVITY_MAG, build_hsr_br609_config
from src.rsih_identifier import rsih_identify


def run_case1() -> dict:
    horiz_path, _ = generate_all_datasets(force=False)
    npz_h = np.load(horiz_path)
    train_groups = unpack_groups(npz_h, "train")
    val_groups = unpack_groups(npz_h, "val")

    cfg = build_hsr_br609_config()
    red_eds = build_base_reduction(cfg, mode="EDS", selection_strategy="pivoted_within_link")
    red_bds1 = build_base_reduction(cfg, mode="BDS", gravity_dir=GRAVITY_DIR_HORIZONTAL)
    print(f"[Case 1] Regressor dims -> BDS W_b1: 6x{red_bds1.n_base}, EDS W_bar_b: 6x{red_eds.n_base}")

    g0_horiz = GRAVITY_DIR_HORIZONTAL * GRAVITY_MAG

    # Precompute reduced regressors for the 6 excitation trajectories and 4 validation trajectories
    W_eds_train = [
        red_eds.reduce_regressor(compute_eds_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon))
        for g in train_groups
    ]
    W_bds_train = [
        red_bds1.reduce_regressor(
            compute_standard_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon, g0_horiz)
        )
        for g in train_groups
    ]

    W_eds_val = [
        red_eds.reduce_regressor(compute_eds_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon))
        for g in val_groups
    ]
    W_bds_val = [
        red_bds1.reduce_regressor(
            compute_standard_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon, g0_horiz)
        )
        for g in val_groups
    ]

    ds_eds_20 = assemble_20_datasets(W_eds_train, train_groups)
    ds_bds_20 = assemble_20_datasets(W_bds_train, train_groups)

    betas_rsih: list[np.ndarray] = []
    betas_wls: list[np.ndarray] = []
    betas_lmi: list[np.ndarray] = []

    rmse_grid = {
        "RSIH": np.zeros((4, 20), dtype=float),
        "WLS": np.zeros((4, 20), dtype=float),
        "LMI-Full": np.zeros((4, 20), dtype=float),
    }

    for ds_idx in range(20):
        W_e, tau_e = ds_eds_20[ds_idx]
        W_b, tau_b = ds_bds_20[ds_idx]

        res_rsih = rsih_identify(
            W_e, tau_e, red_eds.link_col_slices, n_subsamples=35, seed=2022 + ds_idx
        )
        beta_w, _ = wls_identify(W_b, tau_b)
        res_lmi = lmi_full_identify(W_b, tau_b, red_bds1)
        assert res_lmi.feasible and res_lmi.beta_hat is not None, f"LMI-Full failed on clean DS{ds_idx+1}"

        betas_rsih.append(res_rsih.beta_hat)
        betas_wls.append(beta_w)
        betas_lmi.append(res_lmi.beta_hat)

        for v_idx in range(4):
            tau_v = val_groups[v_idx].tau_used
            pred_rsih = np.einsum("njb,b->nj", W_eds_val[v_idx], res_rsih.beta_hat)
            pred_wls = np.einsum("njb,b->nj", W_bds_val[v_idx], beta_w)
            pred_lmi = np.einsum("njb,b->nj", W_bds_val[v_idx], res_lmi.beta_hat)

            rmse_grid["RSIH"][v_idx, ds_idx] = evaluate_model_predictions(tau_v, pred_rsih)["model_rmse"]
            rmse_grid["WLS"][v_idx, ds_idx] = evaluate_model_predictions(tau_v, pred_wls)["model_rmse"]
            rmse_grid["LMI-Full"][v_idx, ds_idx] = evaluate_model_predictions(tau_v, pred_lmi)["model_rmse"]

        print(
            f"  [DS{ds_idx + 1:02d}] VT4 Model RMSE -> "
            f"WLS: {rmse_grid['WLS'][3, ds_idx]:.3f}, "
            f"LMI-Full: {rmse_grid['LMI-Full'][3, ds_idx]:.3f}, "
            f"RSIH: {rmse_grid['RSIH'][3, ds_idx]:.3f} Nm"
        )

    fig_dir = PROJECT_ROOT / "results" / "figures"
    tab_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Fig. 4 & Table II: DS2 (0-based index 1) evaluated on VT4 (0-based index 3)
    ds2_idx, vt4_idx = 1, 3
    vt4 = val_groups[vt4_idx]
    tau_vt4_wls = np.einsum("njb,b->nj", W_bds_val[vt4_idx], betas_wls[ds2_idx])
    tau_vt4_lmi = np.einsum("njb,b->nj", W_bds_val[vt4_idx], betas_lmi[ds2_idx])
    tau_vt4_rsih = np.einsum("njb,b->nj", W_eds_val[vt4_idx], betas_rsih[ds2_idx])

    fig4_path = fig_dir / "case1_fig4_vt4_torques.png"
    plot_case1_fig4(vt4.t, vt4.tau_used, tau_vt4_wls, tau_vt4_lmi, tau_vt4_rsih, fig4_path)

    fig5_path = fig_dir / "case1_fig5_rmse_radar.png"
    plot_case1_fig5_radar(rmse_grid, fig5_path)

    eval_wls = evaluate_model_predictions(vt4.tau_used, tau_vt4_wls)
    eval_lmi = evaluate_model_predictions(vt4.tau_used, tau_vt4_lmi)
    eval_rsih = evaluate_model_predictions(vt4.tau_used, tau_vt4_rsih)

    # Write Table II CSV & Markdown
    tab2_csv = tab_dir / "case1_table2_vt4_metrics.csv"
    rows_t2 = []
    for j in range(6):
        rows_t2.append(
            [
                f"Joint {j + 1}",
                f"{eval_wls['joint_rmse'][j]:.3f}",
                f"{eval_lmi['joint_rmse'][j]:.3f}",
                f"{eval_rsih['joint_rmse'][j]:.3f}",
                f"{eval_wls['joint_r2'][j]:.4f}",
                f"{eval_lmi['joint_r2'][j]:.4f}",
                f"{eval_rsih['joint_r2'][j]:.4f}",
            ]
        )
    rows_t2.append(
        [
            "Model",
            f"{eval_wls['model_rmse']:.3f}",
            f"{eval_lmi['model_rmse']:.3f}",
            f"{eval_rsih['model_rmse']:.3f}",
            f"{eval_wls['model_r2']:.4f}",
            f"{eval_lmi['model_r2']:.4f}",
            f"{eval_rsih['model_r2']:.4f}",
        ]
    )
    with tab2_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Item", "WLS_RMSE", "LMI_Full_RMSE", "RSIH_RMSE", "WLS_R2", "LMI_Full_R2", "RSIH_R2"])
        writer.writerows(rows_t2)

    # Write Table III (number of times each technique gets optimal RMSE across DS1..DS20)
    methods = ["WLS", "LMI-Full", "RSIH"]
    win_counts = {m: [0, 0, 0, 0] for m in methods}
    for v_idx in range(4):
        stacked = np.vstack([rmse_grid[m][v_idx] for m in methods])  # (3, 20)
        winners = np.argmin(stacked, axis=0)
        for ds_i in range(20):
            win_counts[methods[int(winners[ds_i])]][v_idx] += 1

    tab3_csv = tab_dir / "case1_table3_optimal_counts.csv"
    with tab3_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "VT1", "VT2", "VT3", "VT4", "Total_Wins"])
        for m in methods:
            writer.writerow([m, *win_counts[m], sum(win_counts[m])])

    print(f"[Case 1] Saved Fig. 4 -> {fig4_path}")
    print(f"[Case 1] Saved Fig. 5 -> {fig5_path}")
    print(f"[Case 1] Optimal RMSE Win Counts (Table III): {win_counts}")
    return {
        "eval_vt4_wls": eval_wls,
        "eval_vt4_lmi": eval_lmi,
        "eval_vt4_rsih": eval_rsih,
        "win_counts": win_counts,
    }


if __name__ == "__main__":
    run_case1()
