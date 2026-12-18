"""
Evaluation metrics (RMSE, R^2, residual means, relative error %) and publication-grade
plotting routines reproducing Figures 4, 5, 6, 7, 8, 9, 10 and Tables II, III, IV, V
of Huang et al. (2022).
"""

from __future__ import annotations
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

warnings.filterwarnings("ignore", message=".*tight_layout.*")


plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root-Mean-Square Error."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(diff * diff)))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-16:
        return 1.0
    return float(1.0 - ss_res / ss_tot)


def evaluate_model_predictions(
    tau_meas: np.ndarray, tau_pred: np.ndarray
) -> dict[str, np.ndarray | float]:
    """
    Compute per-joint RMSE (shape 6), per-joint R^2 (shape 6),
    and overall 'Model' RMSE and R^2 across all 6 joints combined (Paper Table II).
    """
    n_dof = tau_meas.shape[1]
    joint_rmse = np.array([compute_rmse(tau_meas[:, j], tau_pred[:, j]) for j in range(n_dof)])
    joint_r2 = np.array([compute_r2(tau_meas[:, j], tau_pred[:, j]) for j in range(n_dof)])
    model_rmse = compute_rmse(tau_meas.ravel(), tau_pred.ravel())
    model_r2 = compute_r2(tau_meas.ravel(), tau_pred.ravel())
    return {
        "joint_rmse": joint_rmse,
        "joint_r2": joint_r2,
        "model_rmse": model_rmse,
        "model_r2": model_r2,
    }


def plot_case1_fig4(
    t: np.ndarray,
    tau_meas: np.ndarray,
    tau_wls: np.ndarray,
    tau_lmi: np.ndarray,
    tau_rsih: np.ndarray,
    save_path: str | Path,
) -> None:
    """Reproduce Paper Fig. 4: 6-joint measured vs predicted torque on VT4 (from DS2)."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), dpi=300)
    sub_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    zoom_windows = [
        (4.35, 4.55),
        (3.00, 3.12),
        (1.40, 1.65),
        (3.45, 3.65),
        (1.40, 1.62),
        (2.85, 3.08),
    ]

    for j in range(6):
        ax = axes[j // 2, j % 2]
        ax.plot(t, tau_meas[:, j], color="#00b050", lw=0.8, alpha=0.85, label="Measured")
        ax.plot(t, tau_wls[:, j], color="#00b0f0", lw=1.1, label="WLS")
        ax.plot(t, tau_lmi[:, j], color="#002060", lw=1.1, ls="--", label="LMI-Full")
        ax.plot(t, tau_rsih[:, j], color="#ff0000", lw=1.15, label="RSIH")

        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_xlabel(f"{sub_labels[j]} Time (s)", fontsize=10)
        ax.set_ylabel(f"Torque_{j + 1} (Nm)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.text(
            0.83,
            0.07,
            f"Joint {j + 1}",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
        )
        if j == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

        # Zoom inset matching Paper Fig. 4 style
        t0, t1 = zoom_windows[j]
        mask = (t >= t0) & (t <= t1)
        if np.any(mask):
            axins = inset_axes(ax, width="34%", height="34%", loc="lower left", borderpad=1.8)
            axins.plot(t[mask], tau_meas[mask, j], color="#00b050", lw=0.8)
            axins.plot(t[mask], tau_wls[mask, j], color="#00b0f0", lw=1.1)
            axins.plot(t[mask], tau_lmi[mask, j], color="#002060", lw=1.1, ls="--")
            axins.plot(t[mask], tau_rsih[mask, j], color="#ff0000", lw=1.15)
            axins.set_xlim(t0, t1)
            axins.tick_params(labelsize=6.5)
            axins.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        "Case 1 (Fig. 4): Comparison of Measured and Predicted Torques on VT4 (Identified from DS2)",
        fontsize=12,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_case1_fig5_radar(
    rmse_matrix: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """
    Reproduce Paper Fig. 5: 4 radar charts (VT1 to VT4) over the 20 datasets DS1..DS20.
    rmse_matrix maps method name ('RSIH', 'WLS', 'LMI-Full') -> ndarray of shape (4, 20).
    """
    n_ds = 20
    angles = np.linspace(0.0, 2.0 * np.pi, n_ds, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    ds_labels = [f"$DS_{{{i + 1}}}$" for i in range(n_ds)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), subplot_kw={"polar": True}, dpi=300)
    styles = [
        ("RSIH", "#d62728", "-", "o"),
        ("WLS", "#2ca02c", "-", "s"),
        ("LMI-Full", "#1f77b4", "--", "^"),
    ]

    for v_idx in range(4):
        ax = axes[v_idx // 2, v_idx % 2]
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles)
        ax.set_xticklabels(ds_labels, fontsize=8.5)

        vals_all = []
        for name, color, ls, marker in styles:
            vals = rmse_matrix[name][v_idx].tolist()
            vals_all.extend(vals)
            vals_closed = vals + [vals[0]]
            ax.plot(angles_closed, vals_closed, color=color, ls=ls, lw=1.4, marker=marker, ms=3.2, label=name)
            ax.fill(angles_closed, vals_closed, color=color, alpha=0.06)

        vmin, vmax = min(vals_all), max(vals_all)
        span = max(vmax - vmin, 0.2)
        ax.set_ylim(max(0.0, vmin - 0.35 * span), vmax + 0.25 * span)
        ax.set_title(f"VT{v_idx + 1} Overall Model RMSE [Nm]", fontsize=11, fontweight="bold", pad=16)
        ax.tick_params(axis="y", labelsize=7.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10.5, frameon=True)
    fig.suptitle(
        "Case 1 (Fig. 5): Radar Charts of Overall RMSE [Nm] across DS1-DS20 on VT1-VT4",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_case2_fig6_fig7(
    t_full: np.ndarray,
    dq1_obs: np.ndarray,
    t_eval: np.ndarray,
    tau1_meas: np.ndarray,
    tau1_rsih: np.ndarray,
    tau1_wls_uncal: np.ndarray,
    tau1_lmi_uncal: np.ndarray,
    tau1_wls_cal: np.ndarray,
    tau1_lmi_cal: np.ndarray,
    save_path: str | Path,
) -> None:
    """
    Reproduce Paper Fig. 6(b) & Fig. 7(a)-(b): Joint 1 velocity observation and tilted-base
    torque prediction without gravity calibration (W_b1) vs with gravity calibration (W_b2) vs EDS-RSIH.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=300)

    # Panel 1: Fig. 6(b) Joint 1 constant velocity motion profile
    ax0 = axes[0]
    ax0.plot(t_full, dq1_obs, color="#1f77b4", lw=1.0)
    ax0.axvline(4.48, color="gray", ls="--", lw=0.9)
    ax0.axvline(24.48, color="gray", ls="--", lw=0.9)
    ax0.set_title("Fig. 6(b): Observed Velocity of Joint 1", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Velocity (rad/s)")
    ax0.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Fig. 7(a) Without gravity calibration (W_b1 vs W_bar_b)
    ax1 = axes[1]
    ax1.plot(t_eval, tau1_meas, color="#00b050", lw=0.85, alpha=0.85, label="Measured")
    ax1.plot(t_eval, tau1_wls_uncal, color="#00b0f0", lw=1.5, label=r"WLS ($\mathbf{W}_{b1}$ uncal.)")
    ax1.plot(t_eval, tau1_lmi_uncal, color="#002060", lw=1.4, ls="--", label=r"LMI-Full ($\mathbf{W}_{b1}$ uncal.)")
    ax1.plot(t_eval, tau1_rsih, color="#ff0000", lw=1.5, label=r"RSIH ($\bar{\mathbf{W}}_b$ EDS)")
    ax1.set_title(r"Fig. 7(a): Tilted Base without Calibration ($\mathbf{W}_{b1}$ vs $\bar{\mathbf{W}}_b$)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("(a) Time (s)")
    ax1.set_ylabel("Torque_1 (Nm)")
    ax1.legend(loc="lower right", fontsize=8.2)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Fig. 7(b) With IMU gravity calibration (W_b2 vs W_bar_b)
    ax2 = axes[2]
    ax2.plot(t_eval, tau1_meas, color="#00b050", lw=0.85, alpha=0.85, label="Measured")
    ax2.plot(t_eval, tau1_wls_cal, color="#00b0f0", lw=1.4, label=r"WLS ($\mathbf{W}_{b2}$ calibrated)")
    ax2.plot(t_eval, tau1_lmi_cal, color="#002060", lw=1.4, ls="--", label=r"LMI-Full ($\mathbf{W}_{b2}$ calibrated)")
    ax2.plot(t_eval, tau1_rsih, color="#ff0000", lw=1.5, label=r"RSIH ($\bar{\mathbf{W}}_b$ EDS)")
    ax2.set_title(r"Fig. 7(b): Tilted Base with Calibration ($\mathbf{W}_{b2}$ vs $\bar{\mathbf{W}}_b$)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("(b) Time (s)")
    ax2.set_ylabel("Torque_1 (Nm)")
    ax2.legend(loc="lower right", fontsize=8.2)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_case3_fig8(
    t: np.ndarray,
    tau_meas_j4: np.ndarray,
    tau_ols_j4: np.ndarray,
    tau_wls_j4: np.ndarray,
    tau_rsih_j4: np.ndarray,
    rel_err_ols_pct: np.ndarray,
    rel_err_wls_pct: np.ndarray,
    rel_err_rsih_pct: np.ndarray,
    save_path: str | Path,
) -> None:
    """
    Reproduce Paper Fig. 8(a)-(b):
      (a) Torque prediction evaluation on Joint 4 after 40x/200x gross outlier corruption
      (b) Percentage bar diagram of RMSE relative to rated torque for Joints 1..6 (< 5% for RSIH)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

    ax1.plot(t, tau_meas_j4, color="#00b050", lw=0.85, alpha=0.85, label="Measured")
    ax1.plot(t, tau_ols_j4, color="#0000cc", lw=1.25, label="OLS")
    ax1.plot(t, tau_wls_j4, color="#00b0f0", lw=1.25, label="WLS")
    ax1.plot(t, tau_rsih_j4, color="#ff0000", lw=1.35, label="RSIH")
    ax1.set_xlim(float(t[0]), float(t[-1]))
    ax1.set_xlabel("(a) Time (s)")
    ax1.set_ylabel("Torque_4 (Nm)")
    ax1.set_title("Fig. 8(a): Joint 4 Prediction under 40x/200x Outliers", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Zoom inset on Joint 4 around [1.60, 1.78] s
    mask = (t >= 1.60) & (t <= 1.78)
    if np.any(mask):
        axins = inset_axes(ax1, width="33%", height="34%", loc="lower left", borderpad=1.8)
        axins.plot(t[mask], tau_meas_j4[mask], color="#00b050", lw=0.85)
        axins.plot(t[mask], tau_ols_j4[mask], color="#0000cc", lw=1.2)
        axins.plot(t[mask], tau_wls_j4[mask], color="#00b0f0", lw=1.2)
        axins.plot(t[mask], tau_rsih_j4[mask], color="#ff0000", lw=1.3)
        axins.set_xlim(1.60, 1.78)
        axins.tick_params(labelsize=6.5)
        axins.grid(True, linestyle=":", alpha=0.4)

    x = np.arange(6)
    width = 0.25
    ax2.bar(x - width, rel_err_ols_pct, width=width, color="#0020a0", label="OLS")
    ax2.bar(x, rel_err_wls_pct, width=width, color="#00c8d8", label="WLS")
    ax2.bar(x + width, rel_err_rsih_pct, width=width, color="#e61919", label="RSIH")
    ax2.axhline(5.0, color="#d62728", ls="--", lw=1.1, label="5% Rated Threshold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Joint{i + 1}" for i in range(6)])
    ax2.set_ylabel("Relative error ratio (%)")
    ax2.set_xlabel("(b) Joint Index")
    ax2.set_title("Fig. 8(b): RMSE Relative to Joint Rated Torque (%)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_case4_fig9(
    t: np.ndarray,
    tau1_meas: np.ndarray,
    tau1_rsih: np.ndarray,
    tau1_comrsih: np.ndarray,
    save_path: str | Path,
) -> None:
    """
    Reproduce Paper Fig. 9(a)-(b):
      (a) Torque prediction performance of RSIH and ComRSIH (D=60) for Joint 1 on VT2
      (b) Residual plot of the predicted torque sequence highlighting start-up static friction compensation
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

    ax1.plot(t, tau1_meas, color="#111111", lw=0.85, alpha=0.8, label="Measured")
    ax1.plot(t, tau1_rsih, color="#ff0000", lw=1.2, label="RSIH")
    ax1.plot(t, tau1_comrsih, color="#c000c0", lw=1.2, ls="--", label="ComRSIH")
    ax1.set_xlim(float(t[0]), float(t[-1]))
    ax1.set_xlabel("(a) Time (s)")
    ax1.set_ylabel("Torque_1 (Nm)")
    ax1.set_title("Fig. 9(a): Joint 1 Torque Prediction (RSIH vs ComRSIH)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.8)
    ax1.grid(True, linestyle=":", alpha=0.5)

    mask_start = (t >= 0.0) & (t <= 0.5)
    if np.any(mask_start):
        axins = inset_axes(ax1, width="35%", height="34%", loc="upper left", borderpad=1.8)
        axins.plot(t[mask_start], tau1_meas[mask_start], color="#111111", lw=0.85)
        axins.plot(t[mask_start], tau1_rsih[mask_start], color="#ff0000", lw=1.2)
        axins.plot(t[mask_start], tau1_comrsih[mask_start], color="#c000c0", lw=1.2, ls="--")
        axins.set_xlim(0.0, 0.5)
        axins.tick_params(labelsize=6.5)
        axins.grid(True, linestyle=":", alpha=0.4)

    res_rsih = tau1_meas - tau1_rsih
    res_com = tau1_meas - tau1_comrsih
    ax2.plot(t[mask_start], res_rsih[mask_start], color="#1f4e79", lw=1.1, label="RSIH Residual")
    ax2.plot(t[mask_start], res_com[mask_start], color="#d800d8", lw=1.1, label="ComRSIH Residual")
    ax2.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax2.set_xlim(0.0, 0.5)
    ax2.set_xlabel("(b) Time (s)")
    ax2.set_ylabel("Residual_Torque_1 (Nm)")
    ax2.set_title("Fig. 9(b): Start-Up Phase Residual Sequence (Joint 1)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_case4_fig10(
    t: np.ndarray,
    tau4_meas: np.ndarray,
    tau4_comrsih: np.ndarray,
    tau4_d60: np.ndarray,
    tau4_d200: np.ndarray,
    tau5_meas_dist: np.ndarray,
    tau5_model: np.ndarray,
    tau5_comrsih_dist: np.ndarray,
    tau5_d200_dist: np.ndarray,
    threshold_j5: float,
    lambda_5: float,
    sigma_e_5: float,
    save_path: str | Path,
) -> None:
    """
    Reproduce Paper Fig. 10(a)-(b):
      (a) Entire dynamic learning (D60 and D200) vs ComRSIH (D=60) on Joint 4
      (b) Anti-disturbance test on Joint 5 showing ComRSIH bounded by +-lambda_5 * sigma_hat_e^5
          while pure D200 produces out-of-control spikes
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)

    ax1.plot(t, tau4_meas, color="#00b050", lw=0.8, alpha=0.85, label="Measured")
    ax1.plot(t, tau4_d60, color="#00b0f0", lw=1.05, alpha=0.9, label="I-SSGPR (D60)")
    ax1.plot(t, tau4_d200, color="#002060", lw=1.1, ls="--", label="I-SSGPR (D200)")
    ax1.plot(t, tau4_comrsih, color="#ff0000", lw=1.2, label="ComRSIH (D=60)")
    ax1.set_xlim(float(t[0]), float(t[-1]))
    ax1.set_xlabel("(a) Time (s)")
    ax1.set_ylabel("Torque_4 (Nm)")
    ax1.set_title("Fig. 10(a): Entire Dynamics Learning (D60/D200) vs ComRSIH", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.grid(True, linestyle=":", alpha=0.5)

    mask_z4 = (t >= 1.50) & (t <= 1.85)
    if np.any(mask_z4):
        axins = inset_axes(ax1, width="34%", height="34%", loc="upper left", borderpad=1.8)
        axins.plot(t[mask_z4], tau4_meas[mask_z4], color="#00b050", lw=0.8)
        axins.plot(t[mask_z4], tau4_d60[mask_z4], color="#00b0f0", lw=1.05)
        axins.plot(t[mask_z4], tau4_d200[mask_z4], color="#002060", lw=1.1, ls="--")
        axins.plot(t[mask_z4], tau4_comrsih[mask_z4], color="#ff0000", lw=1.2)
        axins.set_xlim(1.50, 1.85)
        axins.tick_params(labelsize=6.5)
        axins.grid(True, linestyle=":", alpha=0.4)

    upper_env = tau5_model + threshold_j5
    lower_env = tau5_model - threshold_j5

    ax2.plot(t, tau5_meas_dist, color="#111111", lw=0.8, alpha=0.75, label="Measured (with Disturbance)")
    ax2.plot(t, tau5_d200_dist, color="#0020a0", lw=1.15, label="D200 (Unconstrained)")
    ax2.plot(t, tau5_comrsih_dist, color="#ff0000", lw=1.25, label="ComRSIH (Limited)")
    ax2.plot(t, upper_env, color="#ff8c00", lw=0.95, ls="--", label=rf"Thresholds ($\pm\lambda_5\hat{{\sigma}}_e^5$)")
    ax2.plot(t, lower_env, color="#ff8c00", lw=0.95, ls="--")

    ax2.set_xlim(float(t[0]), float(t[-1]))
    ax2.set_xlabel("(b) Time (s)")
    ax2.set_ylabel("Torque_5 (Nm)")
    ax2.set_title(
        rf"Fig. 10(b): Anti-Disturbance Test ($\lambda_5={lambda_5:.1f},\;\hat{{\sigma}}_e^5={sigma_e_5:.3f}$ Nm)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.grid(True, linestyle=":", alpha=0.5)

    mask_z5 = (t >= 1.75) & (t <= 2.30)
    if np.any(mask_z5):
        axins2 = inset_axes(ax2, width="36%", height="35%", loc="upper left", borderpad=1.8)
        axins2.plot(t[mask_z5], tau5_meas_dist[mask_z5], color="#111111", lw=0.8, alpha=0.75)
        axins2.plot(t[mask_z5], tau5_d200_dist[mask_z5], color="#0020a0", lw=1.15)
        axins2.plot(t[mask_z5], tau5_comrsih_dist[mask_z5], color="#ff0000", lw=1.25)
        axins2.plot(t[mask_z5], upper_env[mask_z5], color="#ff8c00", lw=0.95, ls="--")
        axins2.plot(t[mask_z5], lower_env[mask_z5], color="#ff8c00", lw=0.95, ls="--")
        axins2.set_xlim(1.75, 2.30)
        axins2.tick_params(labelsize=6.5)
        axins2.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
