"""Entry script 2: Run Stage 1 linear regression benchmark (LS, Ridge, LASSO,
Elastic Net, WLS) and WLS parameter uncertainty analysis (Table II, Fig. 4, Fig. 5).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import generate_synthetic_ur5_static_data, load_nottingham_ur5_csv
from src.evaluation_plotting import (
    plot_fig4_wls_theta2_uncertainty,
    plot_fig5_stage1_comparison,
    save_table2,
)
from src.stage1_linear_regression import extract_wls_theta2_for_fig4, run_stage1_all_methods


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 UR5 gravitational regression benchmark.")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic UR5 data.")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    figures_dir = PROJECT_ROOT / "results" / "figures"

    if args.synthetic or not (data_dir / "Positions_reduced.csv").exists():
        ds = generate_synthetic_ur5_static_data()
        prefix = "synthetic_"
    else:
        ds = load_nottingham_ur5_csv(data_dir)
        prefix = ""

    print(f"Running Stage 1 (5 linear regression methods, alpha=0.001, tol=1e-8) on {ds.source_name}...")
    stage1_res = run_stage1_all_methods(
        positions=ds.positions,
        currents=ds.currents,
        pose_ids=ds.pose_ids,
        alpha=0.001,
        tol=1e-8,
        include_gravity_const=False,
    )

    df_t2 = save_table2(stage1_res, tables_dir, prefix=prefix)
    print("\n=== Table II: Stage 1 Linear Regression Performance ===")
    print(df_t2.to_string(index=False))

    theta2, theta2_std = extract_wls_theta2_for_fig4(
        positions=ds.positions,
        currents=ds.currents,
        pose_ids=ds.pose_ids,
    )
    plot_fig4_wls_theta2_uncertainty(
        theta2, theta2_std, figures_dir / f"{prefix}fig4_wls_theta2_uncertainty.png"
    )
    plot_fig5_stage1_comparison(
        ds.currents, stage1_res, figures_dir / f"{prefix}fig5_stage1_current_comparison.png"
    )
    print(f"\nSaved Table II and Figs. 4-5 to {PROJECT_ROOT / 'results'}")


if __name__ == "__main__":
    main()
