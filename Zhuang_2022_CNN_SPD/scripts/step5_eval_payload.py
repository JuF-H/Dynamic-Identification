"""Step 5: Payload mass identification via virtual force sensor (Eqs. 25-27, Table 5, Fig. 10)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.step2_identify_rbd import load_saved_rbd_result
from scripts.step3_train_ablation import load_cnn_compensator
from src.kinematics import RobotDHConfig
from src.payload_estimator import estimate_payload_mass
from src.preprocessing import preprocess_raw_signals
from src.synthetic_plant import load_trajectory_csv
from src.visualization import export_dataframe_csv_and_md, plot_fig10_payload_estimation


def run_step5() -> pd.DataFrame:
    manifest = json.loads((PROJECT_ROOT / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
    rbd_res = load_saved_rbd_result(PROJECT_ROOT / "results" / "checkpoints" / "rbd_model.npz")
    cnn_spd = load_cnn_compensator(PROJECT_ROOT / "results" / "checkpoints" / "cnn_spd.pt")
    dh = RobotDHConfig.zhuang2022_6dof()
    res_dir = PROJECT_ROOT / "results"

    masses = [0.568, 1.581]
    durations = [15, 30, 60]

    records_plot: dict[tuple[float, int], dict[str, object]] = {}
    table_rows = []

    print("[Step 5] Evaluating virtual-force-sensor payload identification (Table 5 & Fig. 10)...")
    for true_m in masses:
        row_rbd: dict[str, object] = {"True mass value (kg)": true_m, "Method": "RBDPD"}
        row_cnn: dict[str, object] = {"True mass value (kg)": true_m, "Method": "CNNSPD"}

        for dur in durations:
            fname = f"payload_{true_m:.3f}kg_{dur}s.csv"
            raw = load_trajectory_csv(Path(manifest["files"][fname]))
            dt = float(raw["t"][1] - raw["t"][0])
            filt = preprocess_raw_signals(raw["t"], raw["q_raw"], raw["dq_raw"], raw["tau_raw"], dt=dt)

            tau_rbd = rbd_res.predict_torque(filt.q, filt.dq, filt.ddq, dh=dh)
            tau_cnn = cnn_spd.predict_total_torque(filt.q, filt.dq, filt.ddq, tau_rbd)

            # Evaluate over steady cruise segment [18% .. 82%] (matching Fig. 10 sampling point ranges!)
            edge_trim = max(int(0.18 * len(filt.t)), 100)
            est_rbd = estimate_payload_mass(
                q=filt.q,
                dq=filt.dq,
                ddq=filt.ddq,
                tau_actual_loaded=filt.tau_act,
                tau_predicted_nominal=tau_rbd,
                dh=dh,
                trim_edge_samples=edge_trim,
            )
            est_cnn = estimate_payload_mass(
                q=filt.q,
                dq=filt.dq,
                ddq=filt.ddq,
                tau_actual_loaded=filt.tau_act,
                tau_predicted_nominal=tau_cnn,
                dh=dh,
                trim_edge_samples=edge_trim,
            )

            col_name = f"Time: {dur} s"
            row_rbd[col_name] = est_rbd.mass_mean
            row_cnn[col_name] = est_cnn.mass_mean

            records_plot[(true_m, dur)] = {
                "rbd": est_rbd.mass_pointwise,
                "cnn": est_cnn.mass_pointwise,
            }

        table_rows.append(row_rbd)
        table_rows.append(row_cnn)

    df_t5 = pd.DataFrame(table_rows)
    export_dataframe_csv_and_md(
        df_t5,
        res_dir / "table5_payload_identification.csv",
        res_dir / "table5_payload_identification.md",
        title="Table 5: Payload Estimation Results of RBD-based Parametric and CNN-based SPD Models (kg)",
    )
    plot_fig10_payload_estimation(
        records=records_plot,  # type: ignore[arg-type]
        save_path=res_dir / "fig10_payload_estimation.png",
        trim_edge=None,
    )

    print("[Step 5] Table 5 Payload Identification Summary:")
    print(df_t5.to_string(index=False))
    print(f"  - Saved Fig. 10 plot to {res_dir / 'fig10_payload_estimation.png'}")
    return df_t5


if __name__ == "__main__":
    run_step5()
