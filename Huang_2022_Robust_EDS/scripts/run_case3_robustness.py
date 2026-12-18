"""
Case 3: Robust Performance Tests under 40x / 200x Gross Outliers (Paper Section VI.C, Eq. 45, Fig. 8).
Injects 20 random 40x / 200x spikes per joint and per cycle into rough measured torques tau_s_i_h(k),
runs 10-cycle averaging + 80 Hz zero-phase Butterworth filtering, tests LMI-Full physical constraint
breakdown across DS1..DS20, and evaluates OLS, WLS, and RSIH on validation trajectory (Fig. 8).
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
from src.baselines import lmi_full_identify, ols_identify, wls_identify
from src.data_generator import assemble_20_datasets, inject_case3_gross_outliers
from src.metrics_plotting import evaluate_model_predictions, plot_case3_fig8
from src.regressor_eds_bds import (
    build_base_reduction,
    compute_eds_regressor,
    compute_standard_regressor,
)
from src.robot_kinematics import GRAVITY_DIR_HORIZONTAL, GRAVITY_MAG, build_hsr_br609_config
from src.rsih_identifier import rsih_identify


def run_case3() -> dict:
    horiz_path, _ = generate_all_datasets(force=False)
    npz_h = np.load(horiz_path)
    train_groups_clean = unpack_groups(npz_h, "train")
    val_groups = unpack_groups(npz_h, "val")

    cfg = build_hsr_br609_config()
    red_eds = build_base_reduction(cfg, mode="EDS", selection_strategy="pivoted_within_link")
    red_bds1 = build_base_reduction(cfg, mode="BDS", gravity_dir=GRAVITY_DIR_HORIZONTAL)
    g0_horiz = GRAVITY_DIR_HORIZONTAL * GRAVITY_MAG

    # Inject 40x/200x gross outliers into raw cycle torques (Paper Eq. 45)
    corrupted_groups = inject_case3_gross_outliers(
        train_groups_clean, n_outliers_per_cycle=20, dt=0.001, seed=3030
    )

    W_eds_tr = [
        red_eds.reduce_regressor(compute_eds_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon))
        for g in corrupted_groups
    ]
    W_bds_tr = [
        red_bds1.reduce_regressor(compute_standard_regressor(cfg, g.q_recon, g.dq_recon, g.ddq_recon, g0_horiz))
        for g in corrupted_groups
    ]

    ds_eds_20 = assemble_20_datasets(W_eds_tr, corrupted_groups)
    ds_bds_20 = assemble_20_datasets(W_bds_tr, corrupted_groups)

    # Verify LMI-Full physical feasibility violation across DS1..DS20 under extreme outliers
    infeasible_count = 0
    lmi_statuses: list[str] = []
    for ds_i in range(20):
        W_b_i, tau_b_i = ds_bds_20[ds_i]
        # Physical friction upper bound matching HSR-BR609 actuator physical limits (~26 Nm)
        res_lmi = lmi_full_identify(W_b_i, tau_b_i, red_bds1, max_friction_bound=26.0)
        if not res_lmi.feasible:
            infeasible_count += 1
        lmi_statuses.append(f"DS{ds_i + 1:02d}: feasible={res_lmi.feasible}, status={res_lmi.status}")

    print(
        f"[Case 3] LMI-Full physical-constraint breakdown under 40x/200x outliers: "
        f"{infeasible_count}/20 datasets failed -> falling back to OLS baseline as in Paper Section VI.C."
    )

    # Identify OLS, WLS (on BDS W_b1) and RSIH (on EDS W_bar_b) from corrupted DS1
    W_eds_ds1, tau_eds_ds1 = ds_eds_20[0]
    W_bds_ds1, tau_bds_ds1 = ds_bds_20[0]

    beta_ols = ols_identify(W_bds_ds1, tau_bds_ds1)
    beta_wls, _ = wls_identify(W_bds_ds1, tau_bds_ds1)
    res_rsih = rsih_identify(
        W_eds_ds1, tau_eds_ds1, red_eds.link_col_slices, n_subsamples=80, seed=3030
    )

    # Evaluate on validation trajectory VT4
    val_traj = val_groups[3]
    W_eds_val = red_eds.reduce_regressor(
        compute_eds_regressor(cfg, val_traj.q_recon, val_traj.dq_recon, val_traj.ddq_recon)
    )
    W_bds_val = red_bds1.reduce_regressor(
        compute_standard_regressor(cfg, val_traj.q_recon, val_traj.dq_recon, val_traj.ddq_recon, g0_horiz)
    )

    tau_pred_ols = np.einsum("njb,b->nj", W_bds_val, beta_ols)
    tau_pred_wls = np.einsum("njb,b->nj", W_bds_val, beta_wls)
    tau_pred_rsih = np.einsum("njb,b->nj", W_eds_val, res_rsih.beta_hat)

    ev_ols = evaluate_model_predictions(val_traj.tau_used, tau_pred_ols)
    ev_wls = evaluate_model_predictions(val_traj.tau_used, tau_pred_wls)
    ev_rsih = evaluate_model_predictions(val_traj.tau_used, tau_pred_rsih)

    pct_ols = 100.0 * (ev_ols["joint_rmse"] / cfg.rated_torque)
    pct_wls = 100.0 * (ev_wls["joint_rmse"] / cfg.rated_torque)
    pct_rsih = 100.0 * (ev_rsih["joint_rmse"] / cfg.rated_torque)

    fig8_path = PROJECT_ROOT / "results" / "figures" / "case3_fig8_robustness.png"
    plot_case3_fig8(
        t=val_traj.t,
        tau_meas_j4=val_traj.tau_used[:, 3],
        tau_ols_j4=tau_pred_ols[:, 3],
        tau_wls_j4=tau_pred_wls[:, 3],
        tau_rsih_j4=tau_pred_rsih[:, 3],
        rel_err_ols_pct=pct_ols,
        rel_err_wls_pct=pct_wls,
        rel_err_rsih_pct=pct_rsih,
        save_path=fig8_path,
    )

    tab_dir = PROJECT_ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tab_dir / "case3_fig8_relative_rmse.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Joint",
                "Rated_Torque_Nm",
                "OLS_RMSE_Nm",
                "WLS_RMSE_Nm",
                "RSIH_RMSE_Nm",
                "OLS_Pct_Rated",
                "WLS_Pct_Rated",
                "RSIH_Pct_Rated",
            ]
        )
        for j in range(6):
            writer.writerow(
                [
                    f"Joint {j + 1}",
                    f"{cfg.rated_torque[j]:.1f}",
                    f"{ev_ols['joint_rmse'][j]:.3f}",
                    f"{ev_wls['joint_rmse'][j]:.3f}",
                    f"{ev_rsih['joint_rmse'][j]:.3f}",
                    f"{pct_ols[j]:.2f}%",
                    f"{pct_wls[j]:.2f}%",
                    f"{pct_rsih[j]:.2f}%",
                ]
            )

    (tab_dir / "case3_lmi_infeasibility_log.md").write_text(
        "# Case 3 LMI-Full Feasibility Check under 40x/200x Outliers\n\n"
        + f"Failed datasets: **{infeasible_count} / 20**\n\n"
        + "\n".join(f"- `{line}`" for line in lmi_statuses)
        + "\n",
        encoding="utf-8",
    )

    max_rsih_pct = float(np.max(pct_rsih))
    print(f"[Case 3] RSIH Relative RMSE (% of Rated Torque): {np.round(pct_rsih, 2)} (max = {max_rsih_pct:.2f}%)")
    print(f"[Case 3] OLS  Relative RMSE (% of Rated Torque): {np.round(pct_ols, 2)}")
    print(f"[Case 3] WLS  Relative RMSE (% of Rated Torque): {np.round(pct_wls, 2)}")
    print(f"[Case 3] Saved Fig. 8 -> {fig8_path}")
    assert max_rsih_pct <= 5.0 + 0.25, f"Expected RSIH relative error <= 5%, got {max_rsih_pct:.2f}%"
    return {
        "pct_ols": pct_ols,
        "pct_wls": pct_wls,
        "pct_rsih": pct_rsih,
        "infeasible_count": infeasible_count,
    }


if __name__ == "__main__":
    run_case3()
