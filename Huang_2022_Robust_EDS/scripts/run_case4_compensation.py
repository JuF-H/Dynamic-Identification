"""
Case 4: Analysis of Unmodeled Dynamics Compensation & Anti-Disturbance Limit Criterion
(Paper Section VI.D, Algorithm 1, Fig. 9, Fig. 10, Table V).
Compares:
  - Pure analytical model identified by RSIH (on DS1 of Case 1)
  - ComRSIH (Algorithm 1 with I-SSGPR D=60 + Rank-1 Cholesky update + +-lambda_i * sigma_hat_e^i limit)
  - Pure online entire-dynamics learning via I-SSGPR with D=60 (D60) and D=200 (D200)
  - Online abnormal measurement disturbance protection test on Joint 5 (lambda_5 = 7.5, Fig. 10b)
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
from src.data_generator import assemble_20_datasets, inject_case4_online_disturbance
from src.issgpr_compensator import run_comrsih_online, run_pure_issgpr_online
from src.metrics_plotting import compute_rmse, plot_case4_fig9, plot_case4_fig10
from src.regressor_eds_bds import build_base_reduction, compute_eds_regressor
from src.robot_kinematics import build_hsr_br609_config
from src.rsih_identifier import rsih_identify


def run_case4() -> dict:
    horiz_path, _ = generate_all_datasets(force=False)
    npz_h = np.load(horiz_path)
    train_groups = unpack_groups(npz_h, "train")
    val_groups = unpack_groups(npz_h, "val")

    cfg = build_hsr_br609_config()
    red_eds = build_base_reduction(cfg, mode="EDS", selection_strategy="pivoted_within_link")

    # Step 1: Identify beta_bar_RSIH and robust scales sigma_hat_e^i from DS1 of Case 1
    W_eds_tr = [
        red_eds.reduce_regressor(compute_eds_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon))
        for g in train_groups
    ]
    W_ds1, tau_ds1 = assemble_20_datasets(W_eds_tr, train_groups)[0]
    rsih_ds1 = rsih_identify(W_ds1, tau_ds1, red_eds.link_col_slices, n_subsamples=40, seed=2022)

    print(f"[Case 4] Robust scales sigma_hat_e from RSIH (DS1) [Nm]: {np.round(rsih_ds1.sigma_e_joints, 3)}")

    # Step 2: Evaluate RSIH vs ComRSIH (D=60) on validation trajectory VT2 (Paper Section VI.D)
    vt2 = val_groups[1]  # VT2 (0-based index 1)
    # Desired joint motions (q_c, dq_c, ddq_c) used as feedforward inputs (Paper Eq. 42 discussion)
    W_eds_vt2 = red_eds.reduce_regressor(
        compute_eds_regressor(cfg, vt2.q_clean, vt2.dq_clean, vt2.ddq_clean)
    )

    com_res = run_comrsih_online(
        W_bar_b_seq=W_eds_vt2,
        q_seq=vt2.q_clean,
        dq_seq=vt2.dq_clean,
        ddq_seq=vt2.ddq_clean,
        tau_meas_seq=vt2.tau_used,
        beta_rsih=rsih_ds1.beta_hat,
        sigma_e_joints=rsih_ds1.sigma_e_joints,
        lambda_factors=7.5,
        num_features=60,
        seed=4001,
    )

    # Mean of residuals across all 6 joints (Table V)
    res_rsih_all = vt2.tau_used - com_res.tau_model
    res_com_all = vt2.tau_used - com_res.tau_compensated
    mean_res_rsih = np.mean(res_rsih_all, axis=0)
    mean_res_com = np.mean(res_com_all, axis=0)

    # Step 3: Entire dynamic behavior learning via I-SSGPR (D=60 and D=200) on Joint 4 (Fig. 10a)
    tau_d60_all, time_d60_us = run_pure_issgpr_online(
        vt2.q_clean, vt2.dq_clean, vt2.ddq_clean, vt2.tau_used, num_features=60, seed=5060
    )
    tau_d200_all, time_d200_us = run_pure_issgpr_online(
        vt2.q_clean, vt2.dq_clean, vt2.ddq_clean, vt2.tau_used, num_features=200, seed=5200
    )

    rmse_j4_rsih = compute_rmse(vt2.tau_used[:, 3], com_res.tau_model[:, 3])
    rmse_j4_com = compute_rmse(vt2.tau_used[:, 3], com_res.tau_compensated[:, 3])
    rmse_j4_d60 = compute_rmse(vt2.tau_used[:, 3], tau_d60_all[:, 3])
    rmse_j4_d200 = compute_rmse(vt2.tau_used[:, 3], tau_d200_all[:, 3])

    # Step 4: Anti-disturbance test on Joint 5 (0-based index 4, lambda_5 = 7.5, Paper Fig. 10b)
    lambda_5 = 7.5
    tau_vt2_disturbed = inject_case4_online_disturbance(vt2.tau_used, vt2.t, joint_idx=4, seed=4040)

    com_dist_res = run_comrsih_online(
        W_bar_b_seq=W_eds_vt2,
        q_seq=vt2.q_clean,
        dq_seq=vt2.dq_clean,
        ddq_seq=vt2.ddq_clean,
        tau_meas_seq=tau_vt2_disturbed,
        beta_rsih=rsih_ds1.beta_hat,
        sigma_e_joints=rsih_ds1.sigma_e_joints,
        lambda_factors=lambda_5,
        num_features=60,
        seed=4001,
    )
    tau_d200_dist_j5, _ = run_pure_issgpr_online(
        vt2.q_clean,
        vt2.dq_clean,
        vt2.ddq_clean,
        tau_vt2_disturbed,
        joint_indices=[4],
        num_features=200,
        seed=5200,
    )

    fig_dir = PROJECT_ROOT / "results" / "figures"
    tab_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    fig9_path = fig_dir / "case4_fig9_comrsih_joint1.png"
    plot_case4_fig9(
        t=vt2.t,
        tau1_meas=vt2.tau_used[:, 0],
        tau1_rsih=com_res.tau_model[:, 0],
        tau1_comrsih=com_res.tau_compensated[:, 0],
        save_path=fig9_path,
    )

    fig10_path = fig_dir / "case4_fig10_learning_and_antidisturbance.png"
    plot_case4_fig10(
        t=vt2.t,
        tau4_meas=vt2.tau_used[:, 3],
        tau4_comrsih=com_res.tau_compensated[:, 3],
        tau4_d60=tau_d60_all[:, 3],
        tau4_d200=tau_d200_all[:, 3],
        tau5_meas_dist=tau_vt2_disturbed[:, 4],
        tau5_model=com_dist_res.tau_model[:, 4],
        tau5_comrsih_dist=com_dist_res.tau_compensated[:, 4],
        tau5_d200_dist=tau_d200_dist_j5[:, 0],
        threshold_j5=float(com_dist_res.thresholds[4]),
        lambda_5=lambda_5,
        sigma_e_5=float(rsih_ds1.sigma_e_joints[4]),
        save_path=fig10_path,
    )

    tab5_csv = tab_dir / "case4_table5_residual_means_and_timing.csv"
    with tab5_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", *[f"Joint_{j + 1}_MeanRes_Nm" for j in range(6)], "Joint4_RMSE_Nm", "Step_Time_us"])
        writer.writerow(
            [
                "RSIH (Analytical)",
                *[f"{v:.4f}" for v in mean_res_rsih],
                f"{rmse_j4_rsih:.3f}",
                f"{com_res.analytical_step_time_us:.2f}",
            ]
        )
        writer.writerow(
            [
                "ComRSIH (D=60)",
                *[f"{v:.4f}" for v in mean_res_com],
                f"{rmse_j4_com:.3f}",
                f"{com_res.mean_step_time_us:.2f}",
            ]
        )
        writer.writerow(
            [
                "Pure I-SSGPR (D=60)",
                *[f"{np.mean(vt2.tau_used[:, j] - tau_d60_all[:, j]):.4f}" for j in range(6)],
                f"{rmse_j4_d60:.3f}",
                f"{time_d60_us:.2f}",
            ]
        )
        writer.writerow(
            [
                "Pure I-SSGPR (D=200)",
                *[f"{np.mean(vt2.tau_used[:, j] - tau_d200_all[:, j]):.4f}" for j in range(6)],
                f"{rmse_j4_d200:.3f}",
                f"{time_d200_us:.2f}",
            ]
        )

    print(f"[Case 4] Table V Mean Residuals [Nm]:")
    print(f"  RSIH   : {np.round(mean_res_rsih, 4)}")
    print(f"  ComRSIH: {np.round(mean_res_com, 4)}")
    print(
        f"[Case 4] Joint 4 RMSE -> RSIH: {rmse_j4_rsih:.3f}, ComRSIH(D60): {rmse_j4_com:.3f}, "
        f"Pure D60: {rmse_j4_d60:.3f}, Pure D200: {rmse_j4_d200:.3f} Nm"
    )
    print(
        f"[Case 4] Single-sample inference time -> Analytical: {com_res.analytical_step_time_us:.1f} us, "
        f"ComRSIH(D60): {com_res.mean_step_time_us:.1f} us, Pure D200: {time_d200_us:.1f} us"
    )
    print(f"[Case 4] Saved Fig. 9 -> {fig9_path}")
    print(f"[Case 4] Saved Fig. 10 -> {fig10_path}")
    return {
        "mean_res_rsih": mean_res_rsih,
        "mean_res_com": mean_res_com,
        "rmse_j4": (rmse_j4_rsih, rmse_j4_com, rmse_j4_d60, rmse_j4_d200),
        "timing_us": (com_res.analytical_step_time_us, com_res.mean_step_time_us, time_d60_us, time_d200_us),
        "sigma_e_joints": rsih_ds1.sigma_e_joints,
    }


if __name__ == "__main__":
    run_case4()
