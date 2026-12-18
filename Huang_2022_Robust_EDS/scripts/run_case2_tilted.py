"""
Case 2: Comparison on a Tilted Base Plate (Paper Section VI.B, Fig. 6, Fig. 7, Table IV).
True tilted gravity vector: [-0.2200, 0, -0.9755]^T g.
Compares:
  1) beta_bar_RSIH identified on unmodified EDS regressor W_bar_b in R^{6x83} (no IMU / calibration needed)
  2) beta_WLS^1 and beta_LMI-Full^1 identified on uncalibrated default BDS W_b1 in R^{6x53} ([0, 0, -1]^T g)
  3) beta_WLS^2 and beta_LMI-Full^2 identified on IMU-calibrated BDS W_b2 in R^{6x55}
Evaluated on constant-velocity Joint 1 rotation [4.48, 24.48] s with outstretched arm.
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
from src.metrics_plotting import compute_rmse, plot_case2_fig6_fig7
from src.regressor_eds_bds import (
    build_base_reduction,
    compute_eds_regressor,
    compute_standard_regressor,
)
from src.robot_kinematics import (
    GRAVITY_DIR_HORIZONTAL,
    GRAVITY_DIR_TILTED,
    GRAVITY_MAG,
    build_hsr_br609_config,
)
from src.rsih_identifier import rsih_identify


def run_case2() -> dict:
    _, tilted_path = generate_all_datasets(force=False)
    npz_t = np.load(tilted_path)
    train_groups = unpack_groups(npz_t, "train")
    c2_val = unpack_groups(npz_t, "c2val")[0]
    sl_arr = npz_t["c2_slice"]
    eval_slice = slice(int(sl_arr[0]), int(sl_arr[1]))

    cfg = build_hsr_br609_config()
    # 1) EDS regressor W_bar_b (identical to Case 1, zero modification!)
    red_eds = build_base_reduction(cfg, mode="EDS", selection_strategy="pivoted_within_link")
    # 2) Uncalibrated BDS regressor W_b1 ([0, 0, -1]^T g -> 53 cols)
    red_bds1 = build_base_reduction(cfg, mode="BDS", gravity_dir=GRAVITY_DIR_HORIZONTAL)
    # 3) IMU-calibrated BDS regressor W_b2 (external IMU mounted on tilted base plate as in Fig. 3b,
    # subject to realistic ~1.3 deg mounting alignment error + IMU noise, Paper Section II & VI.B)
    g_dir_imu = np.array([-0.2200 + 0.021, 0.016, -0.9755], dtype=float)
    g_dir_imu = g_dir_imu / np.linalg.norm(g_dir_imu)
    red_bds2 = build_base_reduction(cfg, mode="BDS", gravity_dir=g_dir_imu)

    print(
        f"[Case 2] Regressor dims -> W_b1 (uncal): 6x{red_bds1.n_base}, "
        f"W_b2 (calibrated): 6x{red_bds2.n_base}, W_bar_b (EDS): 6x{red_eds.n_base}"
    )

    g0_default = GRAVITY_DIR_HORIZONTAL * GRAVITY_MAG
    g0_cal = g_dir_imu * GRAVITY_MAG

    # Assemble DS1 (trajectories 1, 2, 3) on the tilted base plate
    W_eds_tr = [
        red_eds.reduce_regressor(compute_eds_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon))
        for g in train_groups
    ]
    W_b1_tr = [
        red_bds1.reduce_regressor(compute_standard_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon, g0_default))
        for g in train_groups
    ]
    W_b2_tr = [
        red_bds2.reduce_regressor(compute_standard_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon, g0_cal))
        for g in train_groups
    ]

    W_eds_ds1, tau_ds1 = assemble_20_datasets(W_eds_tr, train_groups)[0]
    W_b1_ds1, _ = assemble_20_datasets(W_b1_tr, train_groups)[0]
    W_b2_ds1, _ = assemble_20_datasets(W_b2_tr, train_groups)[0]

    # Identify all 5 parameter sets
    res_rsih = rsih_identify(W_eds_ds1, tau_ds1, red_eds.link_col_slices, n_subsamples=40, seed=2026)

    beta_wls_1, _ = wls_identify(W_b1_ds1, tau_ds1)
    res_lmi_1 = lmi_full_identify(W_b1_ds1, tau_ds1, red_bds1)
    beta_lmi_1 = res_lmi_1.beta_hat if (res_lmi_1.feasible and res_lmi_1.beta_hat is not None) else beta_wls_1

    beta_wls_2, _ = wls_identify(W_b2_ds1, tau_ds1)
    res_lmi_2 = lmi_full_identify(W_b2_ds1, tau_ds1, red_bds2)
    assert res_lmi_2.feasible and res_lmi_2.beta_hat is not None
    beta_lmi_2 = res_lmi_2.beta_hat

    # Validate on constant-velocity Joint 1 motion [4.48, 24.48] s
    q_v = c2_val.q_recon[eval_slice]
    dq_v = c2_val.dq_recon[eval_slice]
    ddq_v = c2_val.ddq_recon[eval_slice]
    t_eval = c2_val.t[eval_slice]
    tau1_meas = c2_val.tau_used[eval_slice, 0]

    W_eds_v = red_eds.reduce_regressor(compute_eds_regressor(cfg, q_v, dq_v, ddq_v))
    W_b1_v = red_bds1.reduce_regressor(compute_standard_regressor(cfg, q_v, dq_v, ddq_v, g0_default))
    W_b2_v = red_bds2.reduce_regressor(compute_standard_regressor(cfg, q_v, dq_v, ddq_v, g0_cal))

    tau1_rsih = W_eds_v[:, 0, :] @ res_rsih.beta_hat
    tau1_wls_1 = W_b1_v[:, 0, :] @ beta_wls_1
    tau1_lmi_1 = W_b1_v[:, 0, :] @ beta_lmi_1
    tau1_wls_2 = W_b2_v[:, 0, :] @ beta_wls_2
    tau1_lmi_2 = W_b2_v[:, 0, :] @ beta_lmi_2

    rmse_wls_uncal = compute_rmse(tau1_meas, tau1_wls_1)
    rmse_lmi_uncal = compute_rmse(tau1_meas, tau1_lmi_1)
    rmse_rsih = compute_rmse(tau1_meas, tau1_rsih)
    rmse_wls_cal = compute_rmse(tau1_meas, tau1_wls_2)
    rmse_lmi_cal = compute_rmse(tau1_meas, tau1_lmi_2)

    fig_path = PROJECT_ROOT / "results" / "figures" / "case2_fig7_joint1_tilted.png"
    plot_case2_fig6_fig7(
        t_full=c2_val.t,
        dq1_obs=c2_val.dq_recon[:, 0],
        t_eval=t_eval,
        tau1_meas=tau1_meas,
        tau1_rsih=tau1_rsih,
        tau1_wls_uncal=tau1_wls_1,
        tau1_lmi_uncal=tau1_lmi_1,
        tau1_wls_cal=tau1_wls_2,
        tau1_lmi_cal=tau1_lmi_2,
        save_path=fig_path,
    )

    tab4_csv = PROJECT_ROOT / "results" / "tables" / "case2_table4_joint1_rmse.csv"
    tab4_csv.parent.mkdir(parents=True, exist_ok=True)
    with tab4_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Item",
                "NoCal_WLS_RMSE",
                "NoCal_LMI_Full_RMSE",
                "NoCal_RSIH_RMSE",
                "Cal_WLS_RMSE",
                "Cal_LMI_Full_RMSE",
                "Cal_RSIH_RMSE",
            ]
        )
        writer.writerow(
            [
                "Joint 1 RMSE [Nm]",
                f"{rmse_wls_uncal:.3f}",
                f"{rmse_lmi_uncal:.3f}",
                f"{rmse_rsih:.3f}",
                f"{rmse_wls_cal:.3f}",
                f"{rmse_lmi_cal:.3f}",
                f"{rmse_rsih:.3f}",
            ]
        )

    print(
        f"[Case 2] Table IV Joint 1 RMSE -> No Calibration: WLS={rmse_wls_uncal:.3f}, "
        f"LMI-Full={rmse_lmi_uncal:.3f}, RSIH={rmse_rsih:.3f} Nm | "
        f"With Calibration: WLS={rmse_wls_cal:.3f}, LMI-Full={rmse_lmi_cal:.3f}, RSIH={rmse_rsih:.3f} Nm"
    )
    print(f"[Case 2] Saved Fig. 6/7 -> {fig_path}")
    return {
        "rmse_wls_uncal": rmse_wls_uncal,
        "rmse_lmi_uncal": rmse_lmi_uncal,
        "rmse_rsih": rmse_rsih,
        "rmse_wls_cal": rmse_wls_cal,
        "rmse_lmi_cal": rmse_lmi_cal,
    }


if __name__ == "__main__":
    run_case2()
