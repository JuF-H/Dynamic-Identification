"""Step 3 Script: Full factorial downstream architecture & feature ablation (Table I + Fig. 7 continuous traces)."""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, ExperimentConfig
from src.dataset import build_feature_bundle, prepare_all_raw_datasets
from src.features import ABLATION_MODES
from src.rbd_identification import UpstreamRBDModel
from src.trainer import (
    ModelEvalSummary,
    evaluate_rbd_baseline,
    get_compute_device,
    predict_continuous_test_window,
    train_and_evaluate_variant,
)
from src.visualization import export_ablation_tables


ARCHITECTURES = [
    "MLP-7",
    "LSTM-2 100",
    "LSTM-2 500",
    "LSTM-FCL 100",
    "LSTM-FCL 500",
    "Transformer 500",
]


def run_table1_ablation(cfg: ExperimentConfig) -> Tuple[List[ModelEvalSummary], Dict[str, Dict[str, np.ndarray]]]:
    device = get_compute_device()
    print(f"[03_table1] Running full 25-configuration ablation on device={device} (mode={cfg.mode}, epochs={cfg.epochs})...")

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
    fig7_traces: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Upstream RBD baseline
    rbd_summary = evaluate_rbd_baseline(bundle)
    summaries.append(rbd_summary)
    print(
        f"  [ 1/25] {'RBD':34s} | Train={rbd_summary.train_mse_avg:8.4f} | "
        f"Test={rbd_summary.test_mse_avg:8.4f} | Val={rbd_summary.val_mse_avg:8.4f}"
    )

    # Record RBD trace for Fig. 7 on the reserved contiguous 20s test block (50 Hz plot stride = 5)
    plot_stride = 5
    n_needed = int(round(20.0 / bundle.dt))
    b_fig7 = int(bundle.test_blocks[0])
    s_f7, e_f7 = int(bundle.block_slices[b_fig7, 0]), int(bundle.block_slices[b_fig7, 1])
    rbd_targets = np.arange(s_f7 + 499, min(e_f7, s_f7 + 499 + n_needed), plot_stride, dtype=np.int64)
    fig7_traces["RBD"] = {
        "t": (rbd_targets - rbd_targets[0]).astype(np.float64) * bundle.dt,
        "target_indices": rbd_targets,
        "tau_filt": bundle.tau_filt[rbd_targets],
        "tau_rbd": bundle.tau_rbd[rbd_targets],
        "tau_pred": bundle.tau_rbd[rbd_targets],
    }

    # 2. All 6 architectures x 4 feature/hybrid ablation modes = 24 NN configurations
    counter = 1
    for arch_spec in ARCHITECTURES:
        for mode in ABLATION_MODES:
            counter += 1
            t0 = time.perf_counter()
            summary, best_model = train_and_evaluate_variant(
                arch_spec=arch_spec,
                ablation_mode=mode,
                bundle=bundle,
                cfg=cfg,
                device=device,
                return_best_model=True,
            )
            dt_sec = time.perf_counter() - t0
            summaries.append(summary)
            print(
                f"  [{counter:2d}/25] {summary.label:34s} | Train={summary.train_mse_avg:8.4f} | "
                f"Test={summary.test_mse_avg:8.4f} | Val={summary.val_mse_avg:8.4f} ({dt_sec:4.1f}s)"
            )

            fig7_traces[summary.label] = predict_continuous_test_window(
                model=best_model,
                bundle=bundle,
                ablation_mode=mode,
                seq_len=summary.seq_len,
                duration_s=20.0,
                device=device,
            )

    export_ablation_tables(summaries, RESULTS_DIR)
    np.savez_compressed(
        RESULTS_DIR / "fig7_prediction_traces.npz",
        t=fig7_traces["RBD"]["t"],
        tau_filt=fig7_traces["RBD"]["tau_filt"],
        labels=np.array(list(fig7_traces.keys()), dtype=object),
        **{f"pred__{k}": v["tau_pred"] for k, v in fig7_traces.items()},
    )
    return summaries, fig7_traces


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate full Table I ablation matrix.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_mode(args.mode, seed=args.seed)
    run_table1_ablation(cfg)


if __name__ == "__main__":
    main()
