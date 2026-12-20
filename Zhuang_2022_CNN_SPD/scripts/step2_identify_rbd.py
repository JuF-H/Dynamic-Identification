"""Step 2: Preprocess 1 kHz excitation data and solve physically feasible RBD identification via LMI-SDP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import RobotDHConfig
from src.lmi_sdp import RBDIdentificationResult, build_spatial_inertia_matrix_np, solve_lmi_sdp_identification
from src.preprocessing import preprocess_raw_signals
from src.rbd_regressor import BaseParameterReducer
from src.synthetic_plant import load_trajectory_csv
from src.visualization import compute_joint_rmse


def load_saved_rbd_result(ckpt_path: Path) -> RBDIdentificationResult:
    """Reload identified RBD parameters and base reducer from NPZ checkpoint."""
    data = np.load(ckpt_path)
    reducer = BaseParameterReducer(
        n_full=int(data["n_full"]),
        n_base=int(data["n_base"]),
        indep_cols=data["indep_cols"],
        K_b=data["K_b"],
        include_friction=True,
    )
    return RBDIdentificationResult(
        pi_tilde=data["pi_tilde"],
        delta_full=data["delta_full"],
        pi_ols=data["pi_ols"],
        reducer=reducer,
        solver_used=str(data["solver_used"]),
        objective_rss=float(data["objective_rss"]),
        min_inertia_eig=float(data["min_inertia_eig"]),
        min_friction_coeff=float(data["min_friction_coeff"]),
    )


def run_step2() -> RBDIdentificationResult:
    manifest_path = PROJECT_ROOT / "data" / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("dataset_manifest.json not found. Run step1_generate_or_load_data.py first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rbd_csv = Path(manifest["files"]["rbd_id_traj.csv"])

    print(f"[Step 2] Loading excitation data from {rbd_csv}...")
    raw = load_trajectory_csv(rbd_csv)
    dt = float(raw["t"][1] - raw["t"][0])

    # 3rd-order 5 Hz Butterworth low-pass filter + 1st-order numerical velocity differentiation
    filt = preprocess_raw_signals(
        raw["t"],
        raw["q_raw"],
        raw["dq_raw"],
        raw["tau_raw"],
        cutoff_hz=5.0,
        dt=dt,
        order=3,
    )

    dh = RobotDHConfig.zhuang2022_6dof()
    reducer = BaseParameterReducer.build(dh=dh, include_friction=True)
    print(f"  - Minimal base parameter dimension: n_base = {reducer.n_base} (from n_full = {reducer.n_full})")

    # Trim 50 ms filter boundary edge during parameter identification
    sl = slice(50, len(filt.t) - 50)
    res = solve_lmi_sdp_identification(
        q=filt.q[sl],
        dq=filt.dq[sl],
        ddq=filt.ddq[sl],
        tau_act=filt.tau_act[sl],
        reducer=reducer,
        dh=dh,
        eps_inertia=1e-4,
        eps_friction=1e-4,
    )

    tau_pred_id = res.predict_torque(filt.q, filt.dq, filt.ddq, dh=dh)
    rmse_id = compute_joint_rmse(filt.tau_act, tau_pred_id)

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "rbd_model.npz"
    np.savez(
        ckpt_path,
        pi_tilde=res.pi_tilde,
        delta_full=res.delta_full,
        pi_ols=res.pi_ols,
        n_full=reducer.n_full,
        n_base=reducer.n_base,
        indep_cols=reducer.indep_cols,
        K_b=reducer.K_b,
        solver_used=res.solver_used,
        objective_rss=res.objective_rss,
        min_inertia_eig=res.min_inertia_eig,
        min_friction_coeff=res.min_friction_coeff,
    )

    # Write physical feasibility diagnostic report
    lines = [
        "# Upstream RBD Parametric Model (RBDPD) LMI-SDP Identification Summary",
        "",
        f"- **SDP Solver**: `{res.solver_used}` (via `cvxpy`)",
        f"- **Full Standard Parameters**: `{reducer.n_full}` (10 inertial + 2 friction per link)",
        f"- **Minimal Base Parameters**: `{reducer.n_base}`",
        f"- **Minimum Spatial Inertia Eigenvalue** $\\min_i \\lambda_{{\\min}}(D_i(\\delta_i))$: `{res.min_inertia_eig:.6f}` (> 0, physically feasible)",
        f"- **Minimum Friction Coefficient**: `{res.min_friction_coeff:.6f}` (> 0, physically feasible)",
        "",
        "## Per-Link Identified Physical Feasibility Diagnostics",
        "",
        "| Link | Mass $m_i$ (kg) | $\\lambda_{\\min}(D_i)$ | Coulomb $k_{i1}$ (Nm) | Viscous $k_{i2}$ (Nm·s/rad) | Excitation Fit RMSE (Nm) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for i in range(6):
        off = 12 * i
        m_i = res.delta_full[off]
        eig_i = float(np.min(np.linalg.eigvalsh(build_spatial_inertia_matrix_np(res.delta_full[off : off + 10]))))
        k1_i = res.delta_full[off + 10]
        k2_i = res.delta_full[off + 11]
        lines.append(
            f"| Joint {i+1} | {m_i:.4f} | {eig_i:.6f} | {k1_i:.4f} | {k2_i:.4f} | {rmse_id[i]:.4f} |"
        )
    lines.append("")

    report_path = PROJECT_ROOT / "results" / "rbd_identification_summary.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[Step 2] LMI-SDP solved ({res.solver_used}): min_eig={res.min_inertia_eig:.5f}, min_fric={res.min_friction_coeff:.5f}")
    print(f"  - Excitation trajectory RMSE (Nm): {np.round(rmse_id, 4)}")
    print(f"  - Saved RBD checkpoint to {ckpt_path}")
    return res


if __name__ == "__main__":
    run_step2()
