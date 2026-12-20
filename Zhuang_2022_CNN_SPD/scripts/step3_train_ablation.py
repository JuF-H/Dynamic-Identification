"""Step 3: Train CNNSPD, CNNSPDa, CNNSPDf and reproduce Table 3 & Figure 6."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.step2_identify_rbd import load_saved_rbd_result
from src.cnn_models import CNNTrainingConfig, MultiJointCNNCompensator, SingleJointCNN
from src.kinematics import RobotDHConfig
from src.preprocessing import preprocess_raw_signals
from src.synthetic_plant import load_trajectory_csv
from src.visualization import compute_joint_rmse, export_dataframe_csv_and_md, plot_fig6_torque_tracking


def save_cnn_compensator(comp: MultiJointCNNCompensator, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "include_acc": comp.include_acc,
        "remove_rbd_friction": comp.remove_rbd_friction,
        "state_dicts": [m.state_dict() for m in comp.models],
    }
    torch.save(payload, path)


def load_cnn_compensator(path: Path) -> MultiJointCNNCompensator:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    inc_acc = bool(payload["include_acc"])
    rem_fric = bool(payload["remove_rbd_friction"])
    models: list[SingleJointCNN] = []
    for sd in payload["state_dicts"]:
        m = SingleJointCNN(include_acc=inc_acc)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return MultiJointCNNCompensator(
        models=models,
        include_acc=inc_acc,
        remove_rbd_friction=rem_fric,
    )


def run_step3(epochs: int = 75, batch_size: int = 1024, reuse_spd: bool = False) -> pd.DataFrame:
    manifest = json.loads((PROJECT_ROOT / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
    rbd_res = load_saved_rbd_result(PROJECT_ROOT / "results" / "checkpoints" / "rbd_model.npz")
    dh = RobotDHConfig.zhuang2022_6dof()

    # Load and preprocess 5-part spliced training dataset & low-speed validation dataset
    raw_tr = load_trajectory_csv(Path(manifest["files"]["cnn_train_spliced.csv"]))
    dt_tr = float(raw_tr["t"][1] - raw_tr["t"][0])
    tr = preprocess_raw_signals(raw_tr["t"], raw_tr["q_raw"], raw_tr["dq_raw"], raw_tr["tau_raw"], dt=dt_tr)

    raw_te = load_trajectory_csv(Path(manifest["files"]["test_low_speed.csv"]))
    dt_te = float(raw_te["t"][1] - raw_te["t"][0])
    te = preprocess_raw_signals(raw_te["t"], raw_te["q_raw"], raw_te["dq_raw"], raw_te["tau_raw"], dt=dt_te)

    print(f"[Step 3] Computing RBDPD prior predictions (train N={len(tr.t)}, val N={len(te.t)})...")
    tau_rbd_tr = rbd_res.predict_torque(tr.q, tr.dq, tr.ddq, dh=dh)
    fric_rbd_tr = rbd_res.predict_friction(tr.dq)

    tau_rbd_te = rbd_res.predict_torque(te.q, te.dq, te.ddq, dh=dh)
    fric_rbd_te = rbd_res.predict_friction(te.dq)

    cfg = CNNTrainingConfig(
        lr=0.005,
        epochs=epochs,
        batch_size=batch_size,
        dropout_rate=0.3,
        seed=42,
    )

    spd_ckpt = PROJECT_ROOT / "results" / "checkpoints" / "cnn_spd.pt"
    spda_ckpt = PROJECT_ROOT / "results" / "checkpoints" / "cnn_spda.pt"

    # 1. CNNSPD (with angular acceleration, 10x3x1, Fig. 1)
    if reuse_spd and spd_ckpt.exists():
        print(f"[Step 3] Loading existing trained CNNSPD from {spd_ckpt}...")
        cnn_spd = load_cnn_compensator(spd_ckpt)
    else:
        print(f"[Step 3] Training CNNSPD (10x3x1, epochs={epochs}, lr=0.005, dropout=0.3)...")
        cnn_spd = MultiJointCNNCompensator.fit(
            q=tr.q,
            dq=tr.dq,
            ddq=tr.ddq,
            tau_act=tr.tau_act,
            tau_rbd_full=tau_rbd_tr,
            include_acc=True,
            remove_rbd_friction=False,
            config=cfg,
        )
        save_cnn_compensator(cnn_spd, spd_ckpt)

    # 2. CNNSPDa (without angular acceleration, 10x2x1, Fig. 7)
    if reuse_spd and spda_ckpt.exists():
        print(f"[Step 3] Loading existing trained CNNSPDa from {spda_ckpt}...")
        cnn_spda = load_cnn_compensator(spda_ckpt)
    else:
        print(f"[Step 3] Training CNNSPDa (10x2x1 acceleration-free, epochs={epochs})...")
        cnn_spda = MultiJointCNNCompensator.fit(
            q=tr.q,
            dq=tr.dq,
            ddq=tr.ddq,
            tau_act=tr.tau_act,
            tau_rbd_full=tau_rbd_tr,
            include_acc=False,
            remove_rbd_friction=False,
            config=cfg,
        )
        save_cnn_compensator(cnn_spda, spda_ckpt)

    # 3. CNNSPDf: Remove F(q, dq) from the RBD-based parametric model (p. 3691 & Eq. 24)
    # Identify frictionless RBD model M(q)ddq + C(q,dq)dq + G(q) = tau via LMI-SDP, and let CNN learn
    # both dynamic error and friction simultaneously.
    print(f"[Step 3] Identifying frictionless RBD & training CNNSPDf (p. 3691, Eq. 24, epochs={epochs})...")
    from src.lmi_sdp import solve_lmi_sdp_identification
    from src.rbd_regressor import BaseParameterReducer

    raw_id = load_trajectory_csv(Path(manifest["files"]["rbd_id_traj.csv"]))
    filt_id = preprocess_raw_signals(
        raw_id["t"], raw_id["q_raw"], raw_id["dq_raw"], raw_id["tau_raw"],
        dt=float(raw_id["t"][1] - raw_id["t"][0]),
    )
    sl_id = slice(50, len(filt_id.t) - 50)
    reducer_nofric = BaseParameterReducer.build(dh=dh, include_friction=False)
    rbd_nofric = solve_lmi_sdp_identification(
        q=filt_id.q[sl_id],
        dq=filt_id.dq[sl_id],
        ddq=filt_id.ddq[sl_id],
        tau_act=filt_id.tau_act[sl_id],
        reducer=reducer_nofric,
        dh=dh,
    )
    tau_rbd_nofric_tr = rbd_nofric.predict_torque(tr.q, tr.dq, tr.ddq, dh=dh, include_friction=True)
    tau_rbd_nofric_te = rbd_nofric.predict_torque(te.q, te.dq, te.ddq, dh=dh, include_friction=True)

    cfg_spdf = CNNTrainingConfig(
        lr=cfg.lr,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        dropout_rate=cfg.dropout_rate,
        normalize_target=False,
        seed=cfg.seed,
    )
    cnn_spdf = MultiJointCNNCompensator.fit(
        q=tr.q,
        dq=tr.dq,
        ddq=tr.ddq,
        tau_act=tr.tau_act,
        tau_rbd_full=tau_rbd_nofric_tr,
        include_acc=True,
        remove_rbd_friction=False,
        config=cfg_spdf,
    )
    save_cnn_compensator(cnn_spdf, PROJECT_ROOT / "results" / "checkpoints" / "cnn_spdf.pt")

    # Evaluate on validation trajectory (Table 3 & Fig. 6)
    tau_pred_spd = cnn_spd.predict_total_torque(te.q, te.dq, te.ddq, tau_rbd_te)
    tau_pred_spda = cnn_spda.predict_total_torque(te.q, te.dq, te.ddq, tau_rbd_te)
    tau_pred_spdf = cnn_spdf.predict_total_torque(te.q, te.dq, te.ddq, tau_rbd_nofric_te)

    rmse_rbd = compute_joint_rmse(te.tau_act, tau_rbd_te)
    rmse_spd = compute_joint_rmse(te.tau_act, tau_pred_spd)
    rmse_spda = compute_joint_rmse(te.tau_act, tau_pred_spda)
    rmse_spdf = compute_joint_rmse(te.tau_act, tau_pred_spdf)

    rows = []
    for name, arr in [
        ("RBDPD", rmse_rbd),
        ("CNNSPD", rmse_spd),
        ("CNNSPDa", rmse_spda),
        ("CNNSPDf", rmse_spdf),
    ]:
        row = {"Method": name}
        for j in range(6):
            row[f"Joint {j+1}"] = float(arr[j])
        row["Mean RMSE"] = float(np.mean(arr))
        rows.append(row)

    df_t3 = pd.DataFrame(rows)
    res_dir = PROJECT_ROOT / "results"
    export_dataframe_csv_and_md(
        df_t3,
        res_dir / "table3_ablation_rmse.csv",
        res_dir / "table3_ablation_rmse.md",
        title="Table 3: RMSEs of the RBD-based Parametric and CNN-based SPD Models (Nm)",
    )

    plot_fig6_torque_tracking(
        tau_actual=te.tau_act,
        tau_cnn_spd=tau_pred_spd,
        save_path=res_dir / "fig6_torque_tracking.png",
    )

    avg_reduction = 100.0 * (1.0 - float(np.mean(rmse_spd)) / float(np.mean(rmse_rbd)))
    print("[Step 3] Table 3 Summary:")
    print(df_t3.to_string(index=False))
    print(f"  - Average RMSE reduction of CNNSPD vs RBDPD: {avg_reduction:.2f}%")
    print(f"  - Saved Fig. 6 plot to {res_dir / 'fig6_torque_tracking.png'}")
    return df_t3


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNNSPD ablation variants and generate Table 3 & Fig. 6.")
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--reuse-spd", action="store_true")
    args = parser.parse_args()
    run_step3(epochs=args.epochs, batch_size=args.batch_size, reuse_spd=args.reuse_spd)


if __name__ == "__main__":
    main()
