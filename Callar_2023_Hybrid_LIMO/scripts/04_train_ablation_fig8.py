"""Step 4 Script: LSTM-FCL 500 (with tau_RBD, r) topological hyperparameter ablation (Fig. 8: Layers 1/2 x Width 15/35/55)."""

import argparse
import sys
import time
from pathlib import Path
from typing import List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, ExperimentConfig
from src.dataset import build_feature_bundle, prepare_all_raw_datasets
from src.rbd_identification import UpstreamRBDModel
from src.trainer import ModelEvalSummary, get_compute_device, train_and_evaluate_variant
from src.visualization import plot_fig8_hyperparam_ablation


def run_fig8_ablation(cfg: ExperimentConfig) -> List[ModelEvalSummary]:
    device = get_compute_device()
    print(f"[04_fig8] Running LSTM-FCL 500 (with tau_RBD, r) layer/width grid on device={device}...")

    paths = prepare_all_raw_datasets(cfg, force_regenerate=False)
    rbd_path = RESULTS_DIR / "upstream_rbd_model.npz"
    if rbd_path.exists():
        rbd_model = UpstreamRBDModel.load(rbd_path)
    else:
        exc = np.load(paths["excitation"])
        rbd_model = UpstreamRBDModel()
        rbd_model.fit(exc["q_filt"], exc["dq_filt"], exc["ddq_filt"], exc["tau_filt"])
        rbd_model.save(rbd_path)

    bundle = build_feature_bundle(
        limopa_npz_path=paths["limopa"],
        non_limo_npz_path=paths["non_limo"],
        rbd_model=rbd_model,
        cfg=cfg,
        max_seq_len=500,
    )

    summaries: List[ModelEvalSummary] = []
    grid = [(layers, width) for layers in (1, 2) for width in (15, 35, 55)]

    for idx, (layers, width) in enumerate(grid, start=1):
        t0 = time.perf_counter()
        summary = train_and_evaluate_variant(
            arch_spec="LSTM-FCL 500",
            ablation_mode="with_rbd_r",
            bundle=bundle,
            cfg=cfg,
            lstm_layers=layers,
            lstm_width=width,
            device=device,
            return_best_model=False,
        )
        dt_sec = time.perf_counter() - t0
        summaries.append(summary)
        print(
            f"  [{idx}/6] Layers={layers}, Width={width:2d} | "
            f"Train={summary.train_mse_avg:.4f} | Test={summary.test_mse_avg:.4f} | "
            f"Val={summary.val_mse_avg:.4f} ({dt_sec:4.1f}s)"
        )

    plot_fig8_hyperparam_ablation(summaries, RESULTS_DIR)
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Run Fig. 8 LSTM-FCL-500 layer & width ablation.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_mode(args.mode, seed=args.seed)
    run_fig8_ablation(cfg)


if __name__ == "__main__":
    main()
