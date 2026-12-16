"""Step 1 Script: Load external KUKA iiwa 14 LIMODyn data if available, or synthesize high-fidelity LIMO & non-LIMO datasets."""

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ExperimentConfig
from src.dataset import prepare_all_raw_datasets


def main():
    parser = argparse.ArgumentParser(description="Prepare or load LIMO and validation datasets.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast", help="Experiment scale preset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-regenerate", action="store_true", help="Regenerate synthetic datasets from scratch.")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_mode(args.mode, seed=args.seed)
    print(f"[01_data] Preparing datasets in mode='{cfg.mode}' (seed={cfg.seed})...")
    paths = prepare_all_raw_datasets(cfg, force_regenerate=args.force_regenerate)

    for key, p in paths.items():
        data = np.load(p)
        n_samples = len(data["t"])
        dur = float(data["t"][-1] - data["t"][0])
        print(f"  - {key:12s}: {p.name} | N={n_samples:7d} samples | duration={dur:6.1f} s")


if __name__ == "__main__":
    main()
