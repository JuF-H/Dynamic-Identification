"""Evaluation Metrics, Table Generators (Tables II-IX), and IEEE-Style Visualizations (Figs. 3, 4, 6, 7).

Metrics:
  - Per-joint RMSE averaged over the 10 trajectory repetitions (Section V-B2 / V-C2):
      RMSE_i = (1 / N_rep) * sum_{r=1}^{N_rep} sqrt( mean_k (tau_meas_{r,k,i} - tau_pred_{r,k,i})^2 )
  - Overall percentage relative torque error across all joints (Eq. 34):
      epsilon_r = ( || Gamma - Gamma_hat ||_2 / || Gamma ||_2 ) * 100%
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from .robots import RobotConfig
from .base_parameters import BaseParameterStructure
from .identifiers import IdentificationModel
from .bpnn_friction import IHLSBPNNModel
from .dataset import TrajectoryGroup


def compute_trajectory_metrics(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    traj: TrajectoryGroup,
    model,
) -> Dict[str, object]:
    """Compute 10-repetition average per-joint RMSE and overall percentage relative torque error epsilon_r (Eq. 34)."""
    n_rep, m, n = traj.q.shape
    rmse_reps = np.zeros((n_rep, n), dtype=float)
    rel_err_reps = np.zeros(n_rep, dtype=float)

    for r in range(n_rep):
        tau_true = traj.tau[r]
        tau_pred = model.predict_torque(robot, base_struct, traj.q[r], traj.dq[r], traj.ddq[r])
        diff = tau_true - tau_pred
        rmse_reps[r] = np.sqrt(np.mean(diff ** 2, axis=0))
        denom = max(1e-12, float(np.linalg.norm(tau_true.ravel(), ord=2)))
        rel_err_reps[r] = (float(np.linalg.norm(diff.ravel(), ord=2)) / denom) * 100.0

    return {
        "rmse_per_joint": np.mean(rmse_reps, axis=0),
        "epsilon_r_pct": float(np.mean(rel_err_reps)),
    }


def _save_df_csv_and_md(df: pd.DataFrame, out_stem: Path, title: str, float_fmt: str = "{:.4f}") -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_stem.with_suffix(".csv"), index=False)

    # Build clean GitHub-Flavored Markdown table without requiring `tabulate`
    headers = list(df.columns)
    lines = [f"### {title}", "", "| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                cells.append("-")
            elif isinstance(val, (float, np.floating)):
                cells.append(float_fmt.format(float(val)))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    out_stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def export_vt_rmse_table(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    vt_trajs: List[TrajectoryGroup],
    models: Dict[str, object],
    out_stem: Path,
    table_title: str,
) -> pd.DataFrame:
    """Generate Table II (UR5-VT1..VT4) or Table V (Panda-VT1..VT4) per-joint RMSE table."""
    rows = []
    for idx, traj in enumerate(vt_trajs):
        vt_label = f"{robot.name}-VT{idx + 1}"
        for m_name, model in models.items():
            metrics = compute_trajectory_metrics(robot, base_struct, traj, model)
            row = {"Trajectory": vt_label, "Method": m_name}
            for j in range(robot.dof):
                row[f"joint{j + 1}"] = float(metrics["rmse_per_joint"][j])
            rows.append(row)
    df = pd.DataFrame(rows)
    _save_df_csv_and_md(df, out_stem, table_title, float_fmt="{:.4f}")
    return df


def export_relative_error_table(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    trajs: List[TrajectoryGroup],
    traj_col_names: List[str],
    models: Dict[str, object],
    out_stem: Path,
    table_title: str,
) -> pd.DataFrame:
    """Generate Table III, IV (UR5) or Table VI, VII (Panda) overall percentage relative error epsilon_r (%)."""
    rows = []
    for m_name, model in models.items():
        row = {"Method": m_name}
        for col_label, traj in zip(traj_col_names, trajs):
            metrics = compute_trajectory_metrics(robot, base_struct, traj, model)
            row[col_label] = float(metrics["epsilon_r_pct"])
        rows.append(row)
    df = pd.DataFrame(rows)
    _save_df_csv_and_md(df, out_stem, table_title, float_fmt="{:.2f}")
    return df


def export_identified_parameters_table(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    ls_model: IdentificationModel,
    fbpe_model: IdentificationModel,
    ihls_model: IdentificationModel,
    out_stem: Path,
    table_title: str,
) -> pd.DataFrame:
    """Generate Table VIII (UR5) or Table IX (Panda) identified minimal base parameter summary table."""
    n = robot.dof
    n_ib = base_struct.n_ib
    rows = []

    # 1. Inertial base parameters: beta_1..beta_{36 or 43}, Ia3..Ia_{6 or 7}
    for k, p_name in enumerate(base_struct.ib_names):
        rows.append({
            "item": p_name,
            "LS": float(ls_model.beta_ib[k]),
            "FBPE-OLS": float(fbpe_model.beta_ib[k]),
            "IHLS": float(ihls_model.beta_ib[k]),
        })

    # 2. Fc_1..Fc_n
    for j in range(n):
        rows.append({
            "item": f"Fc_{j + 1}",
            "LS": float(ls_model.beta_f[j]),
            "FBPE-OLS": float(fbpe_model.beta_f[j]),
            "IHLS": float(ihls_model.beta_f[j]),
        })

    # 3. Fv_1..Fv_n
    for j in range(n):
        rows.append({
            "item": f"Fv_{j + 1}",
            "LS": float(ls_model.beta_f[n + j]),
            "FBPE-OLS": float(fbpe_model.beta_f[n + j]),
            "IHLS": float(ihls_model.beta_f[n + j]),
        })

    # 4. B_1..B_n (present in LS and FBPE-OLS; "-" in IHLS as in Table VIII & Table IX)
    for j in range(n):
        rows.append({
            "item": f"B_{j + 1}",
            "LS": float(ls_model.beta_f[2 * n + j]),
            "FBPE-OLS": float(fbpe_model.beta_f[2 * n + j]),
            "IHLS": np.nan,
        })

    # 5. Fd_1..Fd_n (present in IHLS; "-" in LS and FBPE-OLS as in Table VIII & Table IX)
    for j in range(n):
        rows.append({
            "item": f"Fd_{j + 1}",
            "LS": np.nan,
            "FBPE-OLS": np.nan,
            "IHLS": float(ihls_model.beta_f[2 * n + j]),
        })

    # 6. gamma_1..gamma_n (present in IHLS; "-" in LS and FBPE-OLS as in Table VIII & Table IX)
    assert ihls_model.gamma_s is not None
    for j in range(n):
        rows.append({
            "item": f"gamma_{j + 1}",
            "LS": np.nan,
            "FBPE-OLS": np.nan,
            "IHLS": float(ihls_model.gamma_s[j]),
        })

    df = pd.DataFrame(rows)
    _save_df_csv_and_md(df, out_stem, table_title, float_fmt="{:.6f}")
    return df


def plot_vt_torque_comparison(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    traj: TrajectoryGroup,
    models: Dict[str, object],
    out_path: Path,
    fig_title: str,
) -> None:
    """Plot measured vs predicted joint torques (aligned with Fig. 3 for UR5-VT1 and Fig. 6 for Panda-VT1),
    including zoomed-in peak/zero-crossing inset axes as in the paper.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = traj.t
    q0, dq0, ddq0, tau_meas = traj.q[0], traj.dq[0], traj.ddq[0], traj.tau[0]
    n = robot.dof

    preds = {
        m_name: model.predict_torque(robot, base_struct, q0, dq0, ddq0)
        for m_name, model in models.items()
    }

    plt.rcParams.update({"font.family": "serif", "font.size": 9})

    if n == 6:
        fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), dpi=220)
        axes_flat = axes.ravel()
    else:
        fig, axes = plt.subplots(4, 2, figsize=(12.5, 13.5), dpi=220)
        axes_flat = axes.ravel()
        axes_flat[-1].axis("off")

    style_map = {
        "LS": {"color": "#e41a1c", "linestyle": "--", "linewidth": 1.15},
        "FBPE-OLS": {"color": "#377eb8", "linestyle": "-.", "linewidth": 1.15},
        "IHLS": {"color": "#2ca02c", "linestyle": ":", "linewidth": 1.35},
        "IHLS-BPNN": {"color": "#984ea3", "linestyle": "-", "linewidth": 1.15, "alpha": 0.9},
    }

    for j in range(n):
        ax = axes_flat[j]
        ax.plot(t, tau_meas[:, j], color="black", linestyle="-", linewidth=1.1, label="Measured")
        for m_name, tau_p in preds.items():
            st = style_map.get(m_name, {"linestyle": "--", "linewidth": 1.1})
            ax.plot(t, tau_p[:, j], label=m_name, **st)

        ax.set_title(f"joint{j + 1}", fontsize=10, fontweight="bold", pad=4)
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Torque (Nm)", fontsize=9)
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=7.2, framealpha=0.88)

        # Add zoomed-in inset around a prominent low-speed / peak discrepancy region (matching Fig. 3 & Fig. 6)
        if "LS" in preds and "IHLS" in preds:
            margin = len(t) // 8
            diff_adv = np.abs(tau_meas[margin:-margin, j] - preds["LS"][margin:-margin, j]) - np.abs(
                tau_meas[margin:-margin, j] - preds["IHLS"][margin:-margin, j]
            )
            # Smooth over a 1.0 s window to find best 1.2 s zoom window
            win_pts = max(10, int(round(1.0 / robot.dt)))
            kernel = np.ones(win_pts) / win_pts
            score = np.convolve(diff_adv, kernel, mode="same")
            center_idx = margin + int(np.argmax(score))
            half_w = max(8, int(round(0.6 / robot.dt)))
            i0 = max(0, center_idx - half_w)
            i1 = min(len(t) - 1, center_idx + half_w)

            ins = inset_axes(ax, width="36%", height="33%", loc="lower left", borderpad=1.6)
            ins.plot(t[i0:i1], tau_meas[i0:i1, j], color="black", linewidth=1.0)
            for m_name, tau_p in preds.items():
                st = style_map.get(m_name, {"linestyle": "--", "linewidth": 1.0})
                ins.plot(t[i0:i1], tau_p[i0:i1, j], **st)
            ins.set_xlim(float(t[i0]), float(t[i1]))
            ins.tick_params(labelsize=6.5)
            ins.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(fig_title, fontsize=12, fontweight="bold", y=0.985)
    if n == 6:
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.075, top=0.925, wspace=0.23, hspace=0.30)
    else:
        fig.subplots_adjust(left=0.070, right=0.980, bottom=0.045, top=0.945, wspace=0.24, hspace=0.32)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_test_rmse_radar(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    test_trajs: List[TrajectoryGroup],
    models: Dict[str, object],
    out_path: Path,
    fig_title: str,
) -> pd.DataFrame:
    """Plot 2x2 radar charts of per-joint RMSE on Test1..Test4 for LS, FBPE-OLS, IHLS, IHLS-BPNN
    (aligned with Fig. 4 for UR5 and Fig. 7 for Panda).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = robot.dof
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    joint_labels = [f"joint{j + 1}" for j in range(n)]

    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.8), subplot_kw={"polar": True}, dpi=220)
    axes_flat = axes.ravel()

    # Exact color coding matching Fig. 4 and Fig. 7 of Huang et al. (2023):
    # LS (purple/violet), FBPE-OLS (blue), IHLS (green), IHLS-BPNN (red, minimal inner area)
    palette = {
        "LS": ("#7b52ab", 0.22),
        "FBPE-OLS": ("#2b8cbe", 0.22),
        "IHLS": ("#4daf4a", 0.25),
        "IHLS-BPNN": ("#e41a1c", 0.34),
    }

    records = []

    for idx, traj in enumerate(test_trajs[:4]):
        ax = axes_flat[idx]
        test_title = f"{robot.name}-Test{idx + 1}"
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)

        max_r = 0.0
        for m_name, model in models.items():
            metrics = compute_trajectory_metrics(robot, base_struct, traj, model)
            vals = metrics["rmse_per_joint"].tolist()
            max_r = max(max_r, max(vals))
            vals_closed = vals + [vals[0]]
            color, alpha_fill = palette.get(m_name, ("#333333", 0.2))
            ax.plot(angles_closed, vals_closed, color=color, linewidth=1.6, label=m_name)
            ax.fill(angles_closed, vals_closed, color=color, alpha=alpha_fill)

            rec = {"TestTrajectory": test_title, "Method": m_name}
            for j in range(n):
                rec[f"joint{j + 1}"] = vals[j]
            records.append(rec)

        ax.set_xticks(angles)
        ax.set_xticklabels(joint_labels, fontsize=9)
        ax.set_ylim(0.0, max_r * 1.15)
        ax.set_title(test_title, fontsize=10.5, fontweight="bold", pad=14)
        ax.grid(True, linestyle="-", alpha=0.45)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle(fig_title, fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

    return pd.DataFrame(records)
