"""End-to-end reproduction runner for Zhuang et al. (2022) CNN-based Semi-Parametric Dynamic Model."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.step1_generate_or_load_data import run_step1
from scripts.step2_identify_rbd import run_step2
from scripts.step3_train_ablation import run_step3
from scripts.step4_eval_speeds_and_baselines import run_step4
from scripts.step5_eval_payload import run_step5


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run complete Zhuang et al. (2022) CNN-SPD reproduction pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=["full", "fast"],
        default="full",
        help="'full' uses paper-scale 208,000-point spliced training set; 'fast' uses 30,000 points for quick debug.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override CNN training epochs (< 200).")
    parser.add_argument("--force-data", action="store_true", help="Force regeneration of synthetic data.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    epochs = args.epochs if args.epochs is not None else (9 if args.mode == "full" else 25)
    batch_size = 1024 if args.mode == "full" else 512

    print("=" * 78)
    print(f"Zhuang et al. (2022) CNN-SPD Reproduction Pipeline [mode={args.mode}, epochs={epochs}]")
    print("=" * 78)

    run_step1(mode=args.mode, force_regen=args.force_data)
    run_step2()
    run_step3(epochs=epochs, batch_size=batch_size)
    run_step4(mlp_epochs=12 if args.mode == "full" else 20)
    run_step5()

    elapsed = time.perf_counter() - t0
    print("=" * 78)
    print(f"All reproduction steps completed successfully in {elapsed:.1f} s.")
    print(f"Results saved to: {PROJECT_ROOT / 'results'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
