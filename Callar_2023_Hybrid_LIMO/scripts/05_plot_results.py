"""Step 5 Script: Generate all publication figures (Fig. 1, Fig. 3, Fig. 5 & 6, Fig. 7) from saved datasets and traces."""

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, ExperimentConfig
from src.dataset import prepare_all_raw_datasets
from src.features import compute_rotational_history_encoding
from src.visualization import (
    plot_fig1_joint_hysteresis,
    plot_fig3_excitation_trajectory,
    plot_fig5_6_limopa_overview,
    plot_fig7_torque_predictions,
)


def run_all_plots(cfg: ExperimentConfig) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = prepare_all_raw_datasets(cfg, force_regenerate=False)

    print("[05_plot] Generating Fig. 1 (joint torque hysteresis loops & reversal backlash)...")
    plot_fig1_joint_hysteresis(paths["hysteresis"], RESULTS_DIR / "fig1_joint_hysteresis.png")

    print("[05_plot] Generating Fig. 3 (optimized RBD excitation trajectory)...")
    plot_fig3_excitation_trajectory(paths["excitation"], RESULTS_DIR / "fig3_excitation_trajectory.png")

    print("[05_plot] Generating Fig. 5 & Fig. 6 (LIMOPA workspace path & dynamic state-space coverage)...")
    limo = np.load(paths["limopa"])
    r_deg = compute_rotational_history_encoding(
        limo["q_filt"], clip_deg=cfg.r_clip_deg, deadband_rad=cfg.r_deadband_rad, output_degrees=True
    )
    plot_fig5_6_limopa_overview(paths["limopa"], r_deg=r_deg, out_path=RESULTS_DIR / "fig5_6_limopa_overview.png")

    traces_npz = RESULTS_DIR / "fig7_prediction_traces.npz"
    if traces_npz.exists():
        print("[05_plot] Generating Fig. 7 (Joint 2 & Joint 7 continuous torque predictions + reversal zoom)...")
        raw_tr = np.load(traces_npz, allow_pickle=True)
        t = raw_tr["t"]
        tau_filt = raw_tr["tau_filt"]
        labels = [str(x) for x in raw_tr["labels"]]
        traces = {}
        for lbl in labels:
            key = f"pred__{lbl}"
            if key in raw_tr:
                traces[lbl] = {"t": t, "tau_filt": tau_filt, "tau_pred": raw_tr[key]}
        plot_fig7_torque_predictions(traces, RESULTS_DIR / "fig7_torque_predictions_j2_j7.png")


def main():
    parser = argparse.ArgumentParser(description="Render all reproduction plots.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_mode(args.mode, seed=args.seed)
    run_all_plots(cfg)


if __name__ == "__main__":
    main()
