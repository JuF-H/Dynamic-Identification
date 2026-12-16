"""Publication-quality visualization and Markdown/CSV table exporters matching Callar & Bottger (2023)."""

from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from .trainer import ModelEvalSummary


PAPER_TABLE1_LABELS = [
    "RBD",
    "MLP-7",
    "MLP-7 with tau_RBD",
    "MLP-7 with tau_RBD, r",
    "LSTM-2 100",
    "LSTM-2 100 with tau_RBD",
    "LSTM-2 100 with tau_RBD, r",
    "LSTM-FCL 100",
    "LSTM-FCL 100 with r",
    "LSTM-FCL 100 with tau_RBD",
    "LSTM-FCL 100 with tau_RBD, r",
    "LSTM-FCL 500",
    "LSTM-FCL 500 with tau_RBD",
    "LSTM-FCL 500 with tau_RBD, r",
    "Transformer 500 with tau_RBD, r",
]


def summaries_to_dataframe(summaries: List[ModelEvalSummary]) -> pd.DataFrame:
    """Convert ModelEvalSummary list into a tidy DataFrame covering Training, Test, and Validation splits."""
    rows = []
    for split_name, attr_j, attr_avg in [
        ("Training MSE", "train_mse_joints", "train_mse_avg"),
        ("LIMO Test MSE", "test_mse_joints", "test_mse_avg"),
        ("Non-LIMO Validation MSE", "val_mse_joints", "val_mse_avg"),
    ]:
        for s in summaries:
            j_vals = getattr(s, attr_j)
            avg_val = getattr(s, attr_avg)
            row = {
                "Split": split_name,
                "Architecture": s.label,
                "BaseArch": s.base_arch,
                "Ablation": s.ablation_mode,
                "SeqLen": s.seq_len,
            }
            for j in range(7):
                row[f"Joint {j + 1}"] = float(j_vals[j])
            row["Joint Avg."] = float(avg_val)
            rows.append(row)
    return pd.DataFrame(rows)


def _df_to_markdown_table(df: pd.DataFrame, title: str) -> str:
    lines = [f"# {title}\n"]
    cols = ["Architecture"] + [f"Joint {j}" for j in range(1, 8)] + ["Joint Avg."]

    for split_name in ["Training MSE", "LIMO Test MSE", "Non-LIMO Validation MSE"]:
        sub = df[df["Split"] == split_name].copy()
        if sub.empty:
            continue
        best_idx = sub["Joint Avg."].idxmin()
        lines.append(f"## {split_name} ($\\text{{Nm}}^2$)\n")
        header = "| " + " | ".join(cols) + " |"
        sep = "| :--- | " + " | ".join(["---:" for _ in cols[1:]]) + " |"
        lines.append(header)
        lines.append(sep)

        for idx, row in sub.iterrows():
            arch_str = f"**{row['Architecture']}**" if idx == best_idx else str(row["Architecture"])
            vals = [f"{row[f'Joint {j}']:.4f}" for j in range(1, 8)]
            avg_str = f"**{row['Joint Avg.']:.4f}**" if idx == best_idx else f"{row['Joint Avg.']:.4f}"
            lines.append("| " + " | ".join([arch_str] + vals + [avg_str]) + " |")
        lines.append("")
    return "\n".join(lines)


def export_ablation_tables(summaries: List[ModelEvalSummary], results_dir: Path) -> pd.DataFrame:
    """Export full 25-row ablation CSV/Markdown, 15-row paper-subset Markdown, and Table I visual heatmap."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    df_full = summaries_to_dataframe(summaries)
    df_full.to_csv(results_dir / "table1_ablation_full.csv", index=False)

    md_full = _df_to_markdown_table(
        df_full,
        "Table I — Full Factorial Ablation Comparison (Training / LIMO Test / Non-LIMO Validation MSE)",
    )
    (results_dir / "table1_ablation_full.md").write_text(md_full, encoding="utf-8")

    df_paper = df_full[df_full["Architecture"].isin(PAPER_TABLE1_LABELS)].copy()
    md_paper = _df_to_markdown_table(
        df_paper,
        "Table I (Paper 15-Row Subset) — MSE Between Model Predictions and Filtered Measured Torques",
    )
    (results_dir / "table1_paper_subset.md").write_text(md_paper, encoding="utf-8")

    # Visual log-colored heatmap analogous to paper Table I shading (yellow=low MSE, purple=high MSE)
    fig, axes = plt.subplots(3, 1, figsize=(13, 16), constrained_layout=True)
    cols = [f"Joint {j}" for j in range(1, 8)] + ["Joint Avg."]

    for ax, split_name in zip(axes, ["Training MSE", "LIMO Test MSE", "Non-LIMO Validation MSE"]):
        sub = df_full[df_full["Split"] == split_name]
        mat = sub[cols].to_numpy(dtype=np.float64)
        vmin = max(float(np.min(mat)), 1e-4)
        vmax = max(float(np.max(mat)), vmin * 10.0)
        im = ax.imshow(
            np.clip(mat, vmin, vmax),
            aspect="auto",
            cmap="plasma_r",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
        ax.set_title(f"{split_name} (Nm², Log-Scaled Color Map — Bright Yellow = Best Accuracy)", fontsize=11, fontweight="bold")
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(cols, fontsize=9)
        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels(sub["Architecture"].tolist(), fontsize=8)

        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                txt = f"{val:.4f}" if val < 100.0 else f"{val:.1f}"
                color = "black" if val < np.sqrt(vmin * vmax) else "white"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=7.2, color=color)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

    fig.savefig(results_dir / "table1_ablation_heatmap.png", dpi=200)
    plt.close(fig)
    return df_full


def plot_fig1_joint_hysteresis(hysteresis_npz_path: Path, out_path: Path) -> None:
    """Reproduce Fig. 1: Joint torque hysteresis loops on KUKA LBR iiwa 14 during cyclical linear LIMO."""
    data = np.load(hysteresis_npz_path)
    t = data["t"]
    q_deg = np.rad2deg(data["q_filt"])
    tau_orig = data["tau_meas"]
    tau_filt = data["tau_filt"]

    # Skip first half-cycle transient so steady hysteresis loops are plotted cleanly
    total_t = float(t[-1])
    mask_loop = t >= 0.35 * total_t
    mask_time = t <= 0.60 * total_t

    fig, axes = plt.subplots(4, 2, figsize=(9.5, 10.5), constrained_layout=True)
    ax_traj = axes[0, 0]
    # Normalize cycle time axis to [0, 1.2] cycle units matching paper Fig. 1 top-left subplot
    period_est = max(total_t / 2.0, 1.0)
    ax_traj.plot(t[mask_time] / period_est, q_deg[mask_time, 0], color="#1f77b4", lw=1.8)
    ax_traj.set_title("Common Trajectory", fontsize=10, fontweight="bold")
    ax_traj.set_xlabel("normalized cycle time", fontsize=9)
    ax_traj.set_ylabel("angle (°)", fontsize=9)
    ax_traj.set_ylim(-12, 12)
    ax_traj.grid(True, alpha=0.3)

    joint_positions = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
    colors = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]

    for j_idx, (r_i, c_i) in enumerate(joint_positions):
        ax = axes[r_i, c_i]
        # Center around mean gravity offset if any so hysteresis loop shape is vivid
        offset = float(np.mean(tau_filt[mask_loop, j_idx])) if j_idx not in (1, 3) else 0.0
        ax.plot(
            q_deg[mask_loop, j_idx],
            tau_orig[mask_loop, j_idx] - offset,
            color="0.72",
            lw=0.7,
            alpha=0.85,
            label="Original Measurements",
        )
        ax.plot(
            q_deg[mask_loop, j_idx],
            tau_filt[mask_loop, j_idx] - offset,
            color=colors[j_idx],
            lw=1.5,
            label="Filtered Measurements",
        )
        ax.set_title(f"Joint {j_idx + 1}", fontsize=10, fontweight="bold")
        ax.set_xlabel("angle (°)", fontsize=8.5)
        ax.set_ylabel("torque (Nm)", fontsize=8.5)
        ax.set_xlim(-11, 11)
        ax.grid(True, alpha=0.3)
        if j_idx == 0:
            ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(
        "Fig. 1 Reproduction — Joint Torque Hysteresis & Reversal Backlash During Cyclical LIMO (±10°)",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig3_excitation_trajectory(excitation_npz_path: Path, out_path: Path) -> None:
    """Reproduce Fig. 3: Optimized RBD excitation trajectory in Cartesian and configuration space."""
    data = np.load(excitation_npz_path)
    t = data["t"]
    q_deg = np.rad2deg(data["q_filt"])
    ee = data["ee_pos"]
    dt = float(data["dt"])
    ee_speed = np.linalg.norm(np.gradient(ee, dt, axis=0), axis=1)
    cond_val = float(data["cond_kb_eq_traj"]) if "cond_kb_eq_traj" in data else float(data["cond_kb_traj"])

    fig = plt.figure(figsize=(11.5, 4.6), constrained_layout=True)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    sc = ax3d.scatter(ee[::3, 0], ee[::3, 1], ee[::3, 2], c=ee_speed[::3], cmap="plasma", s=4)
    ax3d.set_title(f"End-effector Trajectory (Equilibrated cond(K_b) = {cond_val:.1f})", fontsize=10, fontweight="bold")
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    fig.colorbar(sc, ax=ax3d, shrink=0.65, pad=0.08, label="speed (m/s)")

    ax_q = fig.add_subplot(1, 2, 2)
    for j in range(7):
        ax_q.plot(t, q_deg[:, j], lw=1.2, label=f"$j_{j + 1}$")
    ax_q.set_title("Excitation Joint Trajectories", fontsize=10, fontweight="bold")
    ax_q.set_xlabel("time (s)")
    ax_q.set_ylabel("angle (°)")
    ax_q.grid(True, alpha=0.3)
    ax_q.legend(ncol=2, fontsize=8, loc="upper right")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig5_6_limopa_overview(limopa_npz_path: Path, r_deg: np.ndarray, out_path: Path) -> None:
    """Reproduce Fig. 5 & Fig. 6: LIMOPA path overview and 4D dynamic state-space coverage."""
    data = np.load(limopa_npz_path)
    t = data["t"]
    q_deg = np.rad2deg(data["q_filt"])
    dq_deg = np.rad2deg(data["dq_filt"])
    tau = data["tau_filt"]
    phase_mask = data["phase_mask"] if "phase_mask" in data else np.ones(len(t), dtype=np.int8)

    fig = plt.figure(figsize=(13, 8.5), constrained_layout=True)

    # Top-left: Cartesian path (reaching vs exploring)
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    if "ee_pos" in data:
        ee = data["ee_pos"]
        step = max(1, len(t) // 8000)
        ee_s = ee[::step]
        pm_s = phase_mask[::step]
        ax1.scatter(ee_s[pm_s == 0, 0], ee_s[pm_s == 0, 1], ee_s[pm_s == 0, 2], s=1.5, c="#1f77b4", alpha=0.35, label="Reaching")
        ax1.scatter(ee_s[pm_s == 1, 0], ee_s[pm_s == 1, 1], ee_s[pm_s == 1, 2], s=2.0, c="#d62728", alpha=0.65, label="LIMO Exploring")
        ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title("LIMOPA Cartesian End-Effector Trajectory (Fig. 5a)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_zlabel("z (m)")

    # Top-right: Zoomed subsequence on Joint 1 showing scaffold transitions + LIMO oscillations
    ax2 = fig.add_subplot(2, 2, 2)
    n_zoom = min(len(t), int(25.0 / float(data["dt"])))
    ax2.plot(t[:n_zoom], q_deg[:n_zoom, 0], color="#1f77b4", lw=1.2, label="Joint 1 trajectory")
    exp_idx = np.where(phase_mask[:n_zoom] == 1)[0]
    if exp_idx.size > 0:
        ax2.scatter(t[exp_idx[::4]], q_deg[exp_idx[::4], 0], color="#d62728", s=2, label="LIMO exploration")
    ax2.set_title("Joint 1 Trajectory Subsequence (Fig. 5b)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("angle (°)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    # Bottom-left: All 7 joints configuration trajectory
    ax3 = fig.add_subplot(2, 2, 3)
    step_q = max(1, len(t) // 4000)
    for j in range(7):
        ax3.plot(t[::step_q], q_deg[::step_q, j], lw=0.8, label=f"$j_{j + 1}$")
    ax3.set_title("LIMOPA Full Joint-Space Trajectories (Fig. 5c)", fontsize=10, fontweight="bold")
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("angle (°)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(ncol=4, fontsize=7.5)

    # Bottom-right: Dynamic state space (angle, speed, torque, colored by r in [-10, 10] deg) for Joint 2 / Joint 7
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    step_d = max(1, len(t) // 5000)
    sc = ax4.scatter(
        q_deg[::step_d, 6],
        dq_deg[::step_d, 6],
        tau[::step_d, 6],
        c=r_deg[::step_d, 6],
        cmap="coolwarm",
        vmin=-10.0,
        vmax=10.0,
        s=3,
        alpha=0.75,
    )
    ax4.set_title("Joint 7 Dynamic Space Colored by r ∈ [-10°, 10°] (Fig. 6)", fontsize=10, fontweight="bold")
    ax4.set_xlabel("angle (°)")
    ax4.set_ylabel("speed (°/s)")
    ax4.set_zlabel("torque (Nm)")
    fig.colorbar(sc, ax=ax4, shrink=0.65, pad=0.08, label="r: angle since reversal (°)")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig7_torque_predictions(
    traces: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Reproduce Fig. 7: Torque predictions of evaluated architectures on a LIMOPA test trajectory for Joints 2 and 7."""
    preferred_order = [
        "RBD",
        "MLP-7",
        "MLP-7 with r",
        "MLP-7 with tau_RBD",
        "MLP-7 with tau_RBD, r",
        "LSTM-2 100",
        "LSTM-2 100 with tau_RBD",
        "LSTM-2 100 with tau_RBD, r",
        "LSTM-FCL 100",
        "LSTM-FCL 100 with r",
        "LSTM-FCL 100 with tau_RBD",
        "LSTM-FCL 100 with tau_RBD, r",
        "LSTM-FCL 500",
        "LSTM-FCL 500 with tau_RBD",
        "LSTM-FCL 500 with tau_RBD, r",
        "Transformer 500 with tau_RBD, r",
    ]
    cols = [k for k in preferred_order if k in traces]
    if not cols:
        cols = list(traces.keys())

    n_cols = len(cols)
    fig, axes = plt.subplots(2, n_cols, figsize=(1.55 * n_cols, 4.8), sharex=True, constrained_layout=True)
    if n_cols == 1:
        axes = axes[:, None]

    for c_i, label in enumerate(cols):
        tr = traces[label]
        t = tr["t"]
        tau_meas = tr["tau_filt"]
        tau_pred = tr["tau_pred"]

        # Row 0: Joint 2 (index 1, high gravitational + dynamic torque range)
        ax_j2 = axes[0, c_i]
        ax_j2.plot(t, tau_meas[:, 1], color="#1f77b4", lw=1.2, label="Filtered Measured $\\tilde{\\tau}_{\\mathrm{meas}}$")
        ax_j2.plot(t, tau_pred[:, 1], color="#ff7f0e", lw=1.1, alpha=0.9, label="Predicted $\\tau_{\\mathrm{pred}}$")
        short_title = label.replace(" with ", "\n").replace("Transformer 500", "TF 500")
        ax_j2.set_title(short_title, fontsize=7.5, fontweight="bold")
        ax_j2.grid(True, alpha=0.25)
        if c_i == 0:
            ax_j2.set_ylabel("Joint 2\nTorque (Nm)", fontsize=8.5, fontweight="bold")

        # Row 1: Joint 7 (index 6, gravity-free, dominated by directional reversal hysteresis)
        ax_j7 = axes[1, c_i]
        ax_j7.plot(t, tau_meas[:, 6], color="#1f77b4", lw=1.2)
        ax_j7.plot(t, tau_pred[:, 6], color="#ff7f0e", lw=1.1, alpha=0.9)
        ax_j7.grid(True, alpha=0.25)
        ax_j7.set_xlabel("time (s)", fontsize=7.5)
        if c_i == 0:
            ax_j7.set_ylabel("Joint 7\nTorque (Nm)", fontsize=8.5, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Fig. 7 Reproduction — Torque Predictions During LIMOPA Test Trajectory for Joint 2 & Joint 7",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Also render a zoomed directional-reversal detail view on Joint 2 & Joint 7 for top milestone models
    zoom_keys = [
        k
        for k in [
            "RBD",
            "MLP-7 with tau_RBD",
            "MLP-7 with tau_RBD, r",
            "LSTM-FCL 100 with tau_RBD, r",
            "LSTM-FCL 500 with tau_RBD, r",
            "Transformer 500 with tau_RBD, r",
        ]
        if k in traces
    ]
    if zoom_keys:
        fig_z, axes_z = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, constrained_layout=True)
        ref = traces[zoom_keys[0]]
        t = ref["t"]
        mask = t <= min(8.0, float(t[-1]))

        axes_z[0].plot(t[mask], ref["tau_filt"][mask, 1], color="black", lw=2.0, label="Filtered Measured $\\tilde{\\tau}_{\\mathrm{meas}}$")
        axes_z[1].plot(t[mask], ref["tau_filt"][mask, 6], color="black", lw=2.0, label="Filtered Measured $\\tilde{\\tau}_{\\mathrm{meas}}$")

        palette = ["#d62728", "#9467bd", "#2ca02c", "#17becf", "#ff7f0e", "#8c564b"]
        for idx_k, k in enumerate(zoom_keys):
            ls = "--" if k in ("RBD", "MLP-7 with tau_RBD") else "-"
            lw = 1.9 if "LSTM-FCL 500" in k else 1.25
            axes_z[0].plot(t[mask], traces[k]["tau_pred"][mask, 1], ls=ls, lw=lw, color=palette[idx_k % len(palette)], label=k)
            axes_z[1].plot(t[mask], traces[k]["tau_pred"][mask, 6], ls=ls, lw=lw, color=palette[idx_k % len(palette)], label=k)

        axes_z[0].set_title("Joint 2 — Zoomed Directional Reversal Tracking", fontsize=10.5, fontweight="bold")
        axes_z[0].set_ylabel("Torque (Nm)")
        axes_z[0].grid(True, alpha=0.3)
        axes_z[0].legend(ncol=3, fontsize=8)

        axes_z[1].set_title("Joint 7 (Gravity-Isolated) — Hysteresis Inflection Slope Tracking at Reversals", fontsize=10.5, fontweight="bold")
        axes_z[1].set_ylabel("Torque (Nm)")
        axes_z[1].set_xlabel("time (s)")
        axes_z[1].grid(True, alpha=0.3)

        zoom_out = out_path.with_name("fig7_reversal_zoom_j2_j7.png")
        fig_z.savefig(zoom_out, dpi=220)
        plt.close(fig_z)


def plot_fig8_hyperparam_ablation(
    summaries: List[ModelEvalSummary],
    results_dir: Path,
) -> pd.DataFrame:
    """Reproduce Fig. 8: Parallel-coordinates + grouped bar ablation of LSTM-FCL 500 with tau_RBD, r (Layers 1/2 x Width 15/35/55)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in summaries:
        rows.append(
            {
                "Layers": s.lstm_layers,
                "Width": s.lstm_width,
                "Training MSE": s.train_mse_avg,
                "Test MSE": s.test_mse_avg,
                "Val. MSE": s.val_mse_avg,
            }
        )
    df = pd.DataFrame(rows).sort_values(["Layers", "Width"]).reset_index(drop=True)
    df.to_csv(results_dir / "fig8_hyperparam_ablation.csv", index=False)

    fig, (ax_par, ax_bar) = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)

    # Left panel: Parallel coordinates diagram matching paper Fig. 8 layout
    axis_names = ["Layers", "Width", "Training MSE (Nm²)", "Test MSE (Nm²)", "Val. MSE (Nm²)"]
    cols_raw = ["Layers", "Width", "Training MSE", "Test MSE", "Val. MSE"]
    mins = df[cols_raw].min().to_numpy(dtype=np.float64)
    maxs = df[cols_raw].max().to_numpy(dtype=np.float64)
    spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)

    x_pos = np.arange(len(cols_raw))
    for _, row in df.iterrows():
        raw_vals = np.array([row[c] for c in cols_raw], dtype=np.float64)
        norm_vals = (raw_vals - mins) / spans
        color = "#1f3b73" if int(row["Layers"]) == 1 else "#d62728"
        lw = 2.2 if (int(row["Layers"]) == 2 and int(row["Width"]) == 55) else 1.4
        ls = "-" if int(row["Layers"]) == 2 else "--"
        ax_par.plot(
            x_pos,
            norm_vals,
            color=color,
            ls=ls,
            lw=lw,
            marker="o",
            ms=4.5,
            label=f"L={int(row['Layers'])}, W={int(row['Width'])}",
        )

    for idx_a in x_pos:
        ax_par.axvline(idx_a, color="0.35", lw=1.0)
        ax_par.text(idx_a, 1.04, f"{maxs[idx_a]:.4g}", ha="center", va="bottom", fontsize=8)
        ax_par.text(idx_a, -0.06, f"{mins[idx_a]:.4g}", ha="center", va="top", fontsize=8)

    ax_par.set_xticks(x_pos)
    ax_par.set_xticklabels(axis_names, fontsize=8.5, fontweight="bold")
    ax_par.set_yticks([])
    ax_par.set_ylim(-0.14, 1.14)
    ax_par.set_title("Parallel Coordinates (Paper Fig. 8 Style)", fontsize=10.5, fontweight="bold")
    ax_par.legend(loc="upper right", fontsize=7.5, ncol=2)

    # Right panel: Grouped log/linear bar comparison of Train & LIMO Test MSE
    labels = [f"L={int(r['Layers'])}, W={int(r['Width'])}" for _, r in df.iterrows()]
    xb = np.arange(len(labels))
    w_bar = 0.36
    ax_bar.bar(xb - w_bar / 2, df["Training MSE"], width=w_bar, color="#1f77b4", label="Training MSE")
    ax_bar.bar(xb + w_bar / 2, df["Test MSE"], width=w_bar, color="#ff7f0e", label="LIMO Test MSE")
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(labels, rotation=20, fontsize=8.5)
    ax_bar.set_ylabel("Joint Avg. MSE (Nm²)")
    ax_bar.set_title("LSTM-FCL-500 (with $\\tau_{\\mathrm{RBD}}, r$) Layer & Width Ablation", fontsize=10.5, fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(fontsize=8.5)

    fig.savefig(results_dir / "fig8_lstm_fcl_hyperparam_ablation.png", dpi=220)
    plt.close(fig)
    return df
