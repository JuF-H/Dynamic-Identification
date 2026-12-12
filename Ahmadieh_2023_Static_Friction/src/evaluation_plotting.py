"""Evaluation tables and publication-grade plotting routines reproducing
Table II, Table III, Table IV, and Fig. 3, Fig. 4, Fig. 5, Fig. 6, Fig. 7
of Ahmadieh Khanesar et al. (2023).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .stage1_linear_regression import Stage1ComparisonResult
from .stage2_mlp_friction import ArchitectureEvalRow, FullSeparationJointResult
from .ur5_kinematics_gravity import JOINT_NAMES


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-Flavored Markdown table without external dependencies."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body_lines = []
    for row in df.itertuples(index=False, name=None):
        body_lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join([header, sep] + body_lines)


def save_table2(
    stage1_res: Stage1ComparisonResult,
    out_dir: Path,
    prefix: str = "",
) -> pd.DataFrame:
    """Export Table II: Performance of the Five Estimation Methods."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    paper_ref = {
        "Least Squares": 0.086,
        "Ridge Regression": 0.086,
        "LASSO": 0.090,
        "Elastic Net": 0.094,
        "WLS": 0.086,
    }
    for m in stage1_res.methods:
        row = {
            "Method": m,
            "Mean_RMSE_A": round(stage1_res.mean_rmse[m], 4),
            "Mean_RMSE_3dec": round(stage1_res.mean_rmse[m], 3),
            "Paper_Table_II_RMSE": paper_ref.get(m, np.nan),
            "Time_ms": round(stage1_res.elapsed_sec[m] * 1000.0, 3),
        }
        for j in range(6):
            row[f"J{j+1}_RMSE"] = round(stage1_res.per_method_joints[m][j].rmse, 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{prefix}table2_linear_regression_rmse.csv"
    md_path = out_dir / f"{prefix}table2_linear_regression_rmse.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(
        "# Table II: Performance of the Five Estimation Methods\n\n" + _df_to_markdown(df) + "\n",
        encoding="utf-8",
    )
    return df


def save_table3(
    arch_rows: Sequence[ArchitectureEvalRow],
    out_dir: Path,
    prefix: str = "",
) -> pd.DataFrame:
    """Export Table III: Identification Errors Corresponding to Different MLPNNs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in arch_rows:
        arch_str = ",".join(str(x) for x in r.architecture)
        rows.append(
            {
                "Number_of_neurons_in_layers": arch_str,
                "Number_of_hidden_layers": r.num_hidden_layers,
                "Train_RMSE": round(r.train_rmse, 4),
                "Test_RMSE": round(r.test_rmse, 4),
                "Val_RMSE": round(r.val_rmse, 4),
                "Train_Time_sec": round(r.elapsed_sec, 2),
            }
        )
    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{prefix}table3_mlp_architecture_comparison.csv"
    md_path = out_dir / f"{prefix}table3_mlp_architecture_comparison.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(
        "# Table III: Identification Errors Corresponding to Different MLPNNs\n\n"
        + _df_to_markdown(df)
        + "\n",
        encoding="utf-8",
    )
    return df


def save_table4(
    stage2_res: Dict[int, FullSeparationJointResult],
    out_dir: Path,
    prefix: str = "",
) -> pd.DataFrame:
    """Export Table IV: Identification Errors of the Proposed Approach on Each Joint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_train = [0.009, 0.009, 0.003, 0.008, 0.006, 0.007]
    paper_test = [0.010, 0.010, 0.003, 0.011, 0.007, 0.007]
    rows = []
    for j in range(6):
        res_j = stage2_res[j]
        rows.append(
            {
                "Joint_name_number": JOINT_NAMES[j],
                "Train_RMSE": round(res_j.train_rmse, 4),
                "Test_RMSE": round(res_j.test_rmse, 4),
                "Val_RMSE": round(res_j.val_rmse, 4),
                "Train_R": round(res_j.train_r, 5),
                "Test_R": round(res_j.test_r, 5),
                "Paper_Train_RMSE": paper_train[j],
                "Paper_Test_RMSE": paper_test[j],
            }
        )
    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{prefix}table4_all_joints_final_rmse.csv"
    md_path = out_dir / f"{prefix}table4_all_joints_final_rmse.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(
        "# Table IV: Identification Errors of the Proposed Approach on Each Joint\n\n"
        + _df_to_markdown(df)
        + "\n",
        encoding="utf-8",
    )
    return df


def plot_fig3_joint_angles(
    positions: np.ndarray,
    out_path: Path,
    total_time_sec: float = 4782.0,
) -> None:
    """Plot Fig. 3: Joint angle data gathered from UR5."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    N = positions.shape[0]
    t = np.linspace(0.0, total_time_sec, N)
    labels = [
        "J1: shoulder pan joint",
        "J2: shoulder lift joint",
        "J3: elbow joint",
        "J4: wrist 1 joint",
        "J5: wrist 2 joint",
        "J6: wrist 3 joint",
    ]
    colors = ["blue", "red", "magenta", "green", "cyan", "black"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for j in range(6):
        ax.plot(t, positions[:, j], color=colors[j], lw=0.8, label=labels[j])
    ax.set_xlabel("time / sec")
    ax.set_ylabel("joint angles / rad")
    ax.set_title("Fig. 3. Joint angle data gathered from UR5")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig4_wls_theta2_uncertainty(
    theta2: np.ndarray,
    theta2_std: np.ndarray,
    out_path: Path,
) -> None:
    """Plot Fig. 4: Parameters associated with gravity terms for joint #2 (theta_2)
    estimated using WLS and their associated uncertainty error bars.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [rf"$\theta_{{2{k+1}}}$" for k in range(len(theta2))]
    x = np.arange(len(theta2))

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.bar(
        x,
        theta2,
        width=0.62,
        color="#0072BD",
        edgecolor="black",
        linewidth=0.7,
        zorder=2,
    )
    ax.errorbar(
        x,
        theta2,
        yerr=1.96 * theta2_std,
        fmt="none",
        ecolor="#D95319",
        elinewidth=1.4,
        capsize=4.5,
        capthick=1.3,
        zorder=3,
        label=r"95% CI ($\pm 1.96\,\mathrm{SE}$)",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Estimated Parameter Value")
    ax.set_title(r"Fig. 4. Gravity parameters for Joint #2 ($\theta_2$) via WLS with uncertainty")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig5_stage1_comparison(
    currents: np.ndarray,
    stage1_res: Stage1ComparisonResult,
    out_path: Path,
    joint_index: int = 2,
) -> None:
    """Plot Fig. 5: Stage 1 estimated motor currents vs real motor currents (I_3 / A)
    across samples 1..1000 with inset zoom on samples 750..1050.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    N = currents.shape[0]
    end_main = min(1050, N)
    samples = np.arange(1, end_main + 1)

    style_map = {
        "Ridge Regression": ("#0072BD", "-", 1.0),
        "LASSO": ("#D95319", "--", 1.0),
        "Elastic Net": ("#EDB120", "-.", 1.0),
        "Least Squares": ("#77AC30", ":", 1.1),
        "WLS": ("#7E2F8E", "-", 1.1),
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m_name in ["Ridge Regression", "LASSO", "Elastic Net", "Least Squares", "WLS"]:
        c, ls, lw = style_map[m_name]
        pred = stage1_res.per_method_joints[m_name][joint_index].predicted_current[:end_main]
        ax.plot(samples, pred, color=c, linestyle=ls, linewidth=lw, label=m_name)

    real_y = currents[:end_main, joint_index]
    ax.plot(samples, real_y, color="black", linestyle="-", linewidth=1.1, label="Real data")
    ax.set_xlabel("sample")
    ax.set_ylabel(rf"$I_{{{joint_index+1}}}$ / A")
    ax.set_title("Fig. 5. Stage 1 estimated motor currents vs real motor currents (gravity only)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.92)

    if N >= 1000:
        ins = ax.inset_axes([0.55, 0.10, 0.40, 0.34])
        z0, z1 = 750, min(1020, end_main)
        s_z = np.arange(z0 + 1, z1 + 1)
        for m_name in ["Ridge Regression", "LASSO", "Elastic Net", "Least Squares", "WLS"]:
            c, ls, lw = style_map[m_name]
            pred_z = stage1_res.per_method_joints[m_name][joint_index].predicted_current[z0:z1]
            ins.plot(s_z, pred_z, color=c, linestyle=ls, linewidth=lw)
        ins.plot(s_z, currents[z0:z1, joint_index], color="black", linewidth=1.0)
        ins.grid(True, linestyle=":", alpha=0.4)
        ins.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig6_j3_regression_scatter(
    currents: np.ndarray,
    j3_res: FullSeparationJointResult,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    out_path: Path,
) -> None:
    """Plot Fig. 6: Regression analysis for the overall static model in J3
    for (a) train data and (b) test data with linear fit equation and R value.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = currents[:, 2]
    y_pred = j3_res.pred_total_all

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    panels = [
        ("(a) Train data", train_idx, j3_res.train_r, "#0072BD"),
        ("(b) Test data", test_idx, j3_res.test_r, "#0072BD"),
    ]

    for ax, (subtitle, idx, r_val, col) in zip(axes, panels):
        t_sub = y_true[idx]
        p_sub = y_pred[idx]
        slope, intercept = np.polyfit(t_sub, p_sub, 1)

        lo = float(min(t_sub.min(), p_sub.min())) - 0.05
        hi = float(max(t_sub.max(), p_sub.max())) + 0.05
        grid_x = np.linspace(lo, hi, 200)

        ax.scatter(
            t_sub,
            p_sub,
            s=14,
            facecolors="none",
            edgecolors="black",
            alpha=0.65,
            label="Data",
        )
        ax.plot(grid_x, slope * grid_x + intercept, color=col, lw=1.8, label="Fit")
        ax.plot(grid_x, grid_x, color="gray", linestyle=":", lw=1.2, label="Y = T")

        sign_ch = "+" if intercept >= 0 else "-"
        ax.set_xlabel(r"Target ($I_3$ / A)")
        ax.set_ylabel(rf"Output $\approx {slope:.2f}\times\mathrm{{Target}} {sign_ch} {abs(intercept):.4f}$")
        ax.set_title(f"{subtitle} — Regression: R = {r_val:.5f}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper left")

    fig.suptitle("Fig. 6. Regression analysis for overall static model in Joint #3", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_all_joints_tracking(
    currents: np.ndarray,
    stage2_res: Dict[int, FullSeparationJointResult],
    out_path: Path,
    start_sample: int = 3000,
    end_sample: int = 3250,
) -> None:
    """Plot Fig. 7: Modeling performance of full static model (WLS gravity + MLPNN friction)
    across all 6 joints (a)-(f) on sample window [3000, 3250].
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    N = currents.shape[0]
    s0 = min(start_sample, max(0, N - 250))
    s1 = min(end_sample, N)
    x_idx = np.arange(s0, s1)

    sub_titles = [
        "(a) shoulder pan joint (J1)",
        "(b) shoulder lift joint (J2)",
        "(c) shoulder elbow joint (J3)",
        "(d) wrist 1 joint (J4)",
        "(e) wrist 2 joint (J5)",
        "(f) wrist 3 joint (J6)",
    ]

    fig, axes = plt.subplots(3, 2, figsize=(10.2, 8.6))
    for j, ax in enumerate(axes.ravel()):
        real_seg = currents[s0:s1, j]
        est_seg = stage2_res[j].pred_total_all[s0:s1]
        ax.plot(x_idx, real_seg, color="black", linestyle="-", lw=1.1, label="Real data")
        ax.plot(x_idx, est_seg, color="#0072BD", linestyle="--", lw=1.2, label="Estimated")
        ax.set_xlabel("sample")
        ax.set_ylabel(rf"$I_{{{j+1}}}$ / A")
        ax.set_title(sub_titles[j])
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="best", framealpha=0.9)

    fig.suptitle(
        "Fig. 7. Modeling performance of proposed static separation model (WLS Gravity + LM-MLPNN Friction)",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
