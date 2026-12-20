"""Step 4: Evaluate Low/Medium/High speed generalization (Table 4) and GPR/SVMR/MLP baselines (Fig. 8)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.step2_identify_rbd import load_saved_rbd_result
from scripts.step3_train_ablation import load_cnn_compensator
from src.baselines import PointwiseBaselineCompensator
from src.kinematics import RobotDHConfig
from src.preprocessing import preprocess_raw_signals
from src.synthetic_plant import load_trajectory_csv
from src.visualization import (
    compute_joint_rmse,
    export_dataframe_csv_and_md,
    plot_fig8_baseline_comparison,
)


def run_step4(mlp_epochs: int = 45) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = json.loads((PROJECT_ROOT / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
    rbd_res = load_saved_rbd_result(PROJECT_ROOT / "results" / "checkpoints" / "rbd_model.npz")
    cnn_spd = load_cnn_compensator(PROJECT_ROOT / "results" / "checkpoints" / "cnn_spd.pt")
    dh = RobotDHConfig.zhuang2022_6dof()
    res_dir = PROJECT_ROOT / "results"

    # 1. Multi-speed generalization evaluation (Table 4)
    speed_files = [
        ("Low", "test_low_speed.csv"),
        ("Medium", "test_medium_speed.csv"),
        ("High", "test_high_speed.csv"),
    ]

    t4_rows = []
    med_cache = {}

    print("[Step 4] Evaluating Low, Medium, and High speed generalization (Table 4)...")
    for speed_label, fname in speed_files:
        raw = load_trajectory_csv(Path(manifest["files"][fname]))
        dt = float(raw["t"][1] - raw["t"][0])
        filt = preprocess_raw_signals(raw["t"], raw["q_raw"], raw["dq_raw"], raw["tau_raw"], dt=dt)

        tau_rbd = rbd_res.predict_torque(filt.q, filt.dq, filt.ddq, dh=dh)
        tau_cnn = cnn_spd.predict_total_torque(filt.q, filt.dq, filt.ddq, tau_rbd)

        rmse_rbd = compute_joint_rmse(filt.tau_act, tau_rbd)
        rmse_cnn = compute_joint_rmse(filt.tau_act, tau_cnn)

        for method_name, arr in [("RBDPD", rmse_rbd), ("CNNSPD", rmse_cnn)]:
            row = {"Speed": speed_label, "Method": method_name}
            for j in range(6):
                row[f"Joint {j+1}"] = float(arr[j])
            row["Mean RMSE"] = float(np.mean(arr))
            t4_rows.append(row)

        if speed_label == "Medium":
            med_cache = {
                "filt": filt,
                "tau_rbd": tau_rbd,
                "rmse_cnn": rmse_cnn,
            }

    df_t4 = pd.DataFrame(t4_rows)
    export_dataframe_csv_and_md(
        df_t4,
        res_dir / "table4_speed_generalization.csv",
        res_dir / "table4_speed_generalization.md",
        title="Table 4: RMSEs of RBD-based Parametric and CNN-based SPD Models at Different Speeds (Nm)",
    )
    print(df_t4.to_string(index=False))

    # 2. Supervised semi-parametric baselines comparison at Medium Speed (Fig. 8)
    print("[Step 4] Training 1x3 -> 1x1 semi-parametric baselines (GPR, SVMR, MLP)...")
    raw_tr = load_trajectory_csv(Path(manifest["files"]["cnn_train_spliced.csv"]))
    dt_tr = float(raw_tr["t"][1] - raw_tr["t"][0])
    tr = preprocess_raw_signals(raw_tr["t"], raw_tr["q_raw"], raw_tr["dq_raw"], raw_tr["tau_raw"], dt=dt_tr)
    tau_rbd_tr = rbd_res.predict_torque(tr.q, tr.dq, tr.ddq, dh=dh)

    # Note: As described on p. 3687 & p. 3694, point-to-point 1x3 -> 1x1 methods map instantaneous
    # single-sample [q_t, dq_t, ddq_t] (where raw numerical ddq_t and current torque have instantaneous noise)
    # directly to torque error without 10-point temporal convolution or window averaging.
    from src.preprocessing import compute_first_order_numerical_acceleration

    ddq_tr_noisy = compute_first_order_numerical_acceleration(raw_tr["dq_raw"], dt=dt_tr)
    residual_tr_noisy = raw_tr["tau_raw"] - tau_rbd_tr

    med_raw = load_trajectory_csv(Path(manifest["files"]["test_medium_speed.csv"]))
    med_ddq_noisy = compute_first_order_numerical_acceleration(med_raw["dq_raw"], dt=dt_tr)

    med_filt = med_cache["filt"]
    med_tau_rbd = med_cache["tau_rbd"]

    rmse_baselines: dict[str, np.ndarray] = {"CNNSPD": med_cache["rmse_cnn"]}
    fig8_rows = []

    def _add_row(label: str, arr: np.ndarray) -> None:
        r = {"Method": label}
        for j in range(6):
            r[f"Joint {j+1}"] = float(arr[j])
        r["Mean RMSE"] = float(np.mean(arr))
        fig8_rows.append(r)

    _add_row("CNNSPD", med_cache["rmse_cnn"])

    for method in ("GPR", "SVMR", "MLP"):
        print(f"  - Fitting {method}-based semi-parametric model...")
        comp_b = PointwiseBaselineCompensator.fit(
            method=method,
            q=tr.q,
            dq=tr.dq,
            ddq=ddq_tr_noisy,
            residual=residual_tr_noisy,
            gpr_max_samples=1000,
            svmr_max_samples=5000,
            mlp_epochs=mlp_epochs,
            mlp_batch_size=512,
        )
        tau_b = comp_b.predict_total_torque(med_filt.q, med_filt.dq, med_ddq_noisy, tau_rbd=med_tau_rbd)
        rmse_b = compute_joint_rmse(med_filt.tau_act, tau_b)
        rmse_baselines[method] = rmse_b
        _add_row(f"{method}-SPD", rmse_b)

    df_fig8 = pd.DataFrame(fig8_rows)
    export_dataframe_csv_and_md(
        df_fig8,
        res_dir / "table_fig8_medium_baselines.csv",
        res_dir / "table_fig8_medium_baselines.md",
        title="Figure 8 Data: Medium-Speed RMSE Comparison of Semi-Parametric Models (Nm)",
    )
    plot_fig8_baseline_comparison(rmse_baselines, res_dir / "fig8_semiparametric_baselines.png")
    print("[Step 4] Medium-Speed Baseline Comparison:")
    print(df_fig8.to_string(index=False))
    print(f"  - Saved Fig. 8 bar chart to {res_dir / 'fig8_semiparametric_baselines.png'}")
    return df_t4, df_fig8


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate speed generalization and supervised baselines.")
    parser.add_argument("--mlp-epochs", type=int, default=45)
    args = parser.parse_args()
    run_step4(mlp_epochs=args.mlp_epochs)


if __name__ == "__main__":
    main()
