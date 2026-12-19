"""End-to-end reproduction runner for Huang et al. (IEEE T-RO 2023):
Runs both UR5 (6-DOF) and Franka Emika Panda (7-DOF) pipelines and writes a consolidated summary report
in `results/RESULTS_SUMMARY.md`.
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_ur5_experiments import run_ur5_pipeline
from scripts.run_panda_experiments import run_panda_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all UR5 & Panda reproduction experiments.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Number of trajectory repetitions (default: 10).")
    parser.add_argument("--force-regen", action="store_true", help="Force regeneration of synthetic databases.")
    args = parser.parse_args()

    ur5_res = run_ur5_pipeline(n_repeats=args.n_repeats, force_regen=args.force_regen)
    panda_res = run_panda_pipeline(n_repeats=args.n_repeats, force_regen=args.force_regen)

    tables_dir = PROJECT_ROOT / "results" / "tables"
    summary_parts = [
        "# Reproduction Summary: Huang et al. (IEEE T-RO 2023)",
        "",
        "## 1. UR5 Validation & Test Results (6-DOF)",
        "",
        (tables_dir / "table_II_ur5_vt_rmse.md").read_text(encoding="utf-8"),
        (tables_dir / "table_III_ur5_vt_relative_error.md").read_text(encoding="utf-8"),
        (tables_dir / "table_IV_ur5_test_relative_error.md").read_text(encoding="utf-8"),
        "## 2. Franka Emika Panda Validation & Test Results (7-DOF)",
        "",
        (tables_dir / "table_V_panda_vt_rmse.md").read_text(encoding="utf-8"),
        (tables_dir / "table_VI_panda_vt_relative_error.md").read_text(encoding="utf-8"),
        (tables_dir / "table_VII_panda_test_relative_error.md").read_text(encoding="utf-8"),
    ]
    summary_path = PROJECT_ROOT / "results" / "RESULTS_SUMMARY.md"
    summary_path.write_text("\n".join(summary_parts), encoding="utf-8")
    print(f"Consolidated summary written to: {summary_path}")


if __name__ == "__main__":
    main()
