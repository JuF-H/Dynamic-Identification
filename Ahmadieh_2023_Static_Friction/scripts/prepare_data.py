"""Entry script 1: Verify UR5 static CSV dataset (or generate high-fidelity synthetic
static dataset), summarize pose clusters, and plot Fig. 3.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import generate_synthetic_ur5_static_data, load_nottingham_ur5_csv
from src.evaluation_plotting import plot_fig3_joint_angles


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify UR5 static datasets.")
    parser.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Also generate and save synthetic_ur5_static.npz for closed-loop validation.",
    )
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    fig_dir = PROJECT_ROOT / "results" / "figures"

    if (data_dir / "Positions_reduced.csv").exists():
        ds = load_nottingham_ur5_csv(data_dir)
        unique_poses, counts = np.unique(ds.pose_ids, return_counts=True)
        print(f"[Real UR5 Dataset] Loaded from {data_dir}")
        print(f"  Total static samples : {ds.positions.shape[0]}")
        print(f"  Detected static poses: {len(unique_poses)} (median samples/pose = {np.median(counts):.0f})")
        print(f"  Max |velocity|       : {np.max(np.abs(ds.velocities)):.6f} rad/s")
        plot_fig3_joint_angles(ds.positions, fig_dir / "fig3_joint_angles.png")
        print(f"  Saved Fig. 3 -> {fig_dir / 'fig3_joint_angles.png'}")
    else:
        print("[Info] Official UR5 CSV not found in data/; generating synthetic dataset.")
        args.generate_synthetic = True

    if args.generate_synthetic:
        syn = generate_synthetic_ur5_static_data(n_waypoints=650, samples_per_pose=10, seed=42)
        out_npz = data_dir / "synthetic_ur5_static.npz"
        np.savez_compressed(
            out_npz,
            positions=syn.positions,
            velocities=syn.velocities,
            currents=syn.currents,
            pose_ids=syn.pose_ids,
            true_gravity_currents=syn.true_gravity_currents,
            true_friction_currents=syn.true_friction_currents,
        )
        print(f"[Synthetic UR5 Dataset] Saved {syn.positions.shape[0]} samples -> {out_npz}")


if __name__ == "__main__":
    main()
