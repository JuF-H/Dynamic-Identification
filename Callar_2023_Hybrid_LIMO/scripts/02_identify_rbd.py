"""Step 2 Script: Upstream parametric Rigid Body Dynamics (RBD) identification via QR rank-57 reduction & OLS."""

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, ExperimentConfig
from src.dataset import prepare_all_raw_datasets
from src.rbd_identification import UpstreamRBDModel


def run_rbd_identification(cfg: ExperimentConfig) -> UpstreamRBDModel:
    paths = prepare_all_raw_datasets(cfg, force_regenerate=False)
    exc = np.load(paths["excitation"])

    rbd = UpstreamRBDModel()
    res = rbd.fit(
        q=exc["q_filt"],
        dq=exc["dq_filt"],
        ddq=exc["ddq_filt"],
        tau_meas=exc["tau_filt"],
    )

    model_path = RESULTS_DIR / "upstream_rbd_model.npz"
    rbd.save(model_path)

    print(
        f"[02_rbd] QR Base Rank = {res.rank} (expected 57) | "
        f"Equilibrated cond(K_b) = {res.cond_kb_equilibrated:.2f} | "
        f"Raw cond(K_b) = {res.cond_kb:.2f} | "
        f"Excitation Avg MSE = {res.train_mse_avg:.4f} Nm^2"
    )
    return rbd


def main():
    parser = argparse.ArgumentParser(description="Identify upstream RBD base parameters.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_mode(args.mode, seed=args.seed)
    run_rbd_identification(cfg)


if __name__ == "__main__":
    main()
