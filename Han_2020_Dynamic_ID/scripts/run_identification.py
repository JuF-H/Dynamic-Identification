"""Step 2 Script: Execute Identification Experiments (Method 1-4 & Method 2+BPFC) and Save Artifacts.

Evaluates on both:
    - Identification set (5000 samples -> Y: 30,000 x 58, Criterion 3)
    - Cross-validation set (4000 samples -> Y: 24,000 x 58, Criterion 2)
under both all-velocity samples and excluding low-velocity samples (|dq_j| > 0.05 rad/s).

Saves serialized identification results (.npz) and comparison tables (Tables IV, V, VI, VII, VIII, IX).
"""

from __future__ import annotations

from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_io import load_csv_dataset, load_ground_truth_json
from src.dynamics_regressor import N_BASE_INERTIAL, N_BASE_TOTAL, N_LINKS, get_base_parameter_names
from src.iterative_identifier import (
    IdentificationConfig,
    IdentificationResult,
    IterativeDynamicIdentifier,
    get_preset_config,
)
from src.lmi_sdp_solver import PhysicalFeasibilitySDPSolver
from src.residual_analysis import compute_rms_errors, predict_torques_and_residuals


def run_all_methods() -> None:
    syn_dir = PROJECT_ROOT / "data" / "synthetic"
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    truth = load_ground_truth_json(syn_dir / "ground_truth.json")
    ds_train = load_csv_dataset(syn_dir / "train_criterion3_5000pts.csv", is_raw_1khz=False)
    ds_val = load_csv_dataset(syn_dir / "val_criterion2_4000pts.csv", is_raw_1khz=False)

    print(f"Loaded Train set: {ds_train['q'].shape[0]} samples (Y: {ds_train['q'].shape[0]*6} x 58)")
    print(f"Loaded Val set  : {ds_val['q'].shape[0]} samples (Y: {ds_val['q'].shape[0]*6} x 58)")

    # Instantiate shared parameterized CVXPY SDP solver once (compile cone canonicalization upfront)
    sdp_solver = PhysicalFeasibilitySDPSolver(eps_feas=1e-5)
    # Warm-up dummy solve so CVXPY one-time compilation overhead doesn't distort runtime comparison
    _ = sdp_solver.solve_bpfc(truth["pi_true"], np.eye(N_BASE_TOTAL))

    method_keys = ["method_1", "method_2", "method_3", "method_4", "method_2_bpfc"]
    results: dict[str, IdentificationResult] = {}

    for mkey in method_keys:
        cfg = get_preset_config(mkey, record_diagnostics=(mkey in ("method_1", "method_2", "method_4")))
        print(f"\n>>> Running {cfg.method_name} ...")
        identifier = IterativeDynamicIdentifier(cfg, sdp_solver=sdp_solver)
        res = identifier.identify(
            ds_train["q"], ds_train["dq"], ds_train["ddq"], ds_train["tau"]
        )
        results[mkey] = res
        print(
            f"    Done in {res.elapsed_sec:.3f} s | "
            f"Iters (L1={res.total_iters_l1}, L2={res.total_iters_l2}, L3={res.total_iters_l3}) | "
            f"alpha = {np.round(res.alpha, 4)}"
        )

    # Also run a diagnostic pass with bad threshold = 3.5 (for Fig. 2(b) heavy-tails demonstration!)
    cfg_bad_thresh = IdentificationConfig(
        method_name="Method 2 (Threshold 3.5)",
        nonlinear_friction=True,
        weight_type="t_class",
        t_threshold=3.5,
        use_lmi_every_step=False,
        record_diagnostics=False,
    )
    res_thresh35 = IterativeDynamicIdentifier(cfg_bad_thresh).identify(
        ds_train["q"], ds_train["dq"], ds_train["ddq"], ds_train["tau"]
    )
    results["thresh_35"] = res_thresh35

    # Build quantitative comparison tables (Tables IV, V, VI, VII, VIII, IX)
    core_keys = ["method_1", "method_2", "method_3", "method_4", "method_2_bpfc"]

    rows_t4_id_all = []
    rows_t5_id_high = []
    rows_t8_val_all = []
    rows_t9_val_high = []
    rows_t7_cost = []

    for mkey in core_keys:
        res = results[mkey]
        pred_id = predict_torques_and_residuals(
            ds_train["q"], ds_train["dq"], ds_train["ddq"], ds_train["tau"],
            res.pi, res.alpha, res.omega, res.weights
        )
        rms_id = compute_rms_errors(pred_id["residual_2d"], ds_train["dq"], low_vel_threshold=0.05)

        pred_val = predict_torques_and_residuals(
            ds_val["q"], ds_val["dq"], ds_val["ddq"], ds_val["tau"],
            res.pi, res.alpha, res.omega
        )
        rms_val = compute_rms_errors(pred_val["residual_2d"], ds_val["dq"], low_vel_threshold=0.05)

        # Also evaluate noise-free torque prediction accuracy against true clean dynamics!
        err_clean_val = ds_val["tau_clean"] - pred_val["tau_pred_full"]
        rms_clean_val = compute_rms_errors(err_clean_val, ds_val["dq"], low_vel_threshold=0.05)

        def _fmt_joint_row(mname: str, arr6: np.ndarray) -> dict[str, object]:
            row: dict[str, object] = {"Method": mname}
            for j in range(N_LINKS):
                row[f"joint {j+1}"] = round(float(arr6[j]), 4)
            row["mean_rms"] = round(float(np.mean(arr6)), 4)
            return row

        rows_t4_id_all.append(_fmt_joint_row(res.method_name, rms_id["rms_all"]))
        rows_t5_id_high.append(_fmt_joint_row(res.method_name, rms_id["rms_excl_low_vel"]))
        rows_t8_val_all.append(_fmt_joint_row(res.method_name, rms_val["rms_all"]))
        rows_t9_val_high.append(_fmt_joint_row(res.method_name, rms_val["rms_excl_low_vel"]))

        # Base parameter error wrt ground truth
        pi_rmse = float(np.sqrt(np.mean((res.pi - truth["pi_true"]) ** 2)))
        alpha_mae = float(np.mean(np.abs(res.alpha - truth["alpha_true"])))
        is_lmi_feas = (
            bool(res.feasibility_report.get("is_feasible", False))
            if res.feasibility_report
            else False
        )
        min_lmi_eig = (
            round(float(res.feasibility_report.get("global_min_lmi_eig", np.nan)), 6)
            if res.feasibility_report
            else np.nan
        )

        rows_t7_cost.append(
            {
                "Method": res.method_name,
                "computation_time_s": round(res.elapsed_sec, 3),
                "iterations_L1": res.total_iters_l1,
                "iterations_L2": res.total_iters_l2,
                "iterations_L3": res.total_iters_l3,
                "guaranteed_LMI_feasible": is_lmi_feas,
                "min_LMI_eigenvalue": min_lmi_eig,
                "pi_RMSE_vs_truth": round(pi_rmse, 5),
                "alpha_MAE_vs_truth": round(alpha_mae, 5),
                "clean_val_torque_RMS_excl_low_vel": round(
                    float(np.mean(rms_clean_val["rms_excl_low_vel"])), 5
                ),
            }
        )

    df_t4 = pd.DataFrame(rows_t4_id_all)
    df_t5 = pd.DataFrame(rows_t5_id_high)
    df_t7 = pd.DataFrame(rows_t7_cost)
    df_t8 = pd.DataFrame(rows_t8_val_all)
    df_t9 = pd.DataFrame(rows_t9_val_high)

    df_t4.to_csv(tbl_dir / "table04_id_rms_all_samples.csv", index=False)
    df_t5.to_csv(tbl_dir / "table05_id_rms_excl_low_vel.csv", index=False)
    df_t7.to_csv(tbl_dir / "table07_computation_cost_and_feasibility.csv", index=False)
    df_t8.to_csv(tbl_dir / "table08_val_rms_all_samples.csv", index=False)
    df_t9.to_csv(tbl_dir / "table09_val_rms_excl_low_vel.csv", index=False)

    # Table VI: 58 base parameters + 6 alphas across Ground Truth & Methods
    param_names = get_base_parameter_names() + [f"alpha_{j}" for j in range(1, N_LINKS + 1)]
    t6_dict: dict[str, list[float | str]] = {"item": param_names}
    t6_dict["Ground_Truth"] = np.concatenate([truth["pi_true"], truth["alpha_true"]]).round(4).tolist()

    for mkey in core_keys:
        res = results[mkey]
        mcol = res.method_name.replace(" ", "_")
        t6_dict[f"{mcol}_mean"] = np.concatenate([res.pi, res.alpha]).round(4).tolist()
        sig_padded = np.concatenate([res.sigma_pi, np.full(N_LINKS, np.nan)])
        t6_dict[f"{mcol}_sigma"] = np.round(sig_padded, 4).tolist()

    df_t6 = pd.DataFrame(t6_dict)
    df_t6.to_csv(tbl_dir / "table06_identified_parameters.csv", index=False)

    # Save pickle cache for plotting script
    cache_path = PROJECT_ROOT / "results" / "identification_cache.pkl"
    with open(cache_path, "wb") as f:
        pickle.dump({"results": results}, f)

    print("\n=== Table IV: RMS of Residuals in Identification (All Samples) ===")
    print(df_t4.to_string(index=False))
    print("\n=== Table V: RMS of Residuals in Identification (|dq| > 0.05 rad/s) ===")
    print(df_t5.to_string(index=False))
    print("\n=== Table VIII: RMS of Residuals in Cross-Validation (All Samples) ===")
    print(df_t8.to_string(index=False))
    print("\n=== Table IX: RMS of Residuals in Cross-Validation (|dq| > 0.05 rad/s) ===")
    print(df_t9.to_string(index=False))
    print("\n=== Table VII: Computation Cost, Feasibility & Ground-Truth Accuracy ===")
    print(df_t7.to_string(index=False))


if __name__ == "__main__":
    run_all_methods()
