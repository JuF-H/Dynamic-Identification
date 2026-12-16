"""End-to-end master pipeline script reproducing Callar & Bottger (IEEE RA-L, 2023)."""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, ExperimentConfig
from src.dataset import prepare_all_raw_datasets


def _load_script_module(script_name: str):
    path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end reproduction of Callar & Bottger (2023).")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast", help="'fast' (~3-5 min) or 'full' paper scale.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-regenerate", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cfg = ExperimentConfig.from_mode(args.mode, seed=args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print(f"Callar & Bottger (2023) Hybrid Time-Series IDM for LIMO — End-to-End Pipeline [{cfg.mode.upper()}]")
    print("=" * 88)

    # Step 1: Data generation / loading
    prepare_all_raw_datasets(cfg, force_regenerate=args.force_regenerate)

    # Step 2: Upstream RBD identification
    mod_rbd = _load_script_module("02_identify_rbd.py")
    mod_rbd.run_rbd_identification(cfg)

    # Step 3: Full 25-row Table I ablation + Fig. 7 continuous traces
    mod_t1 = _load_script_module("03_train_ablation_table1.py")
    mod_t1.run_table1_ablation(cfg)

    # Step 4: Fig. 8 LSTM-FCL-500 layer & width hyperparameter ablation
    mod_f8 = _load_script_module("04_train_ablation_fig8.py")
    mod_f8.run_fig8_ablation(cfg)

    # Step 5: Render all figures
    mod_plot = _load_script_module("05_plot_results.py")
    mod_plot.run_all_plots(cfg)

    elapsed = time.perf_counter() - t_start
    print("=" * 88)
    print(f"All experiments and figures completed successfully in {elapsed:.1f} s.")
    print(f"Outputs saved under: {RESULTS_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()
