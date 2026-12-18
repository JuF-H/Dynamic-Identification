"""
Master reproduction pipeline executing:
  1. Unit tests (tests/test_*.py)
  2. Synthetic benchmark dataset generation (Horizontal & Tilted base)
  3. Case 1: Horizontal base comparison (Fig. 4, Fig. 5, Table II, Table III)
  4. Case 2: Tilted base comparison without/with calibration (Fig. 6/7, Table IV)
  5. Case 3: Robustness against 40x/200x gross outliers (Fig. 8)
  6. Case 4: Online unmodeled dynamics compensation & anti-disturbance limit test (Fig. 9, Fig. 10, Table V)
"""

from __future__ import annotations
import sys
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_datasets import generate_all_datasets
from scripts.run_case1_horizontal import run_case1
from scripts.run_case2_tilted import run_case2
from scripts.run_case3_robustness import run_case3
from scripts.run_case4_compensation import run_case4


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("Huang et al. (2022) IEEE/ASME TMECH Reproduction Suite")
    print("=" * 76)

    print("\n[Step 1/6] Running Unit Test Suite...")
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Unit tests failed!")

    print("\n[Step 2/6] Preparing Synthetic Closed-Loop Benchmark Datasets...")
    generate_all_datasets(force=False)

    print("\n[Step 3/6] Running Case 1 (Horizontal Base Plate: DS1..DS20 on VT1..VT4)...")
    c1 = run_case1()

    print("\n[Step 4/6] Running Case 2 (Tilted Base Plate [-0.2200, 0, -0.9755]^T g)...")
    c2 = run_case2()

    print("\n[Step 5/6] Running Case 3 (40x/200x Gross Outliers Robustness Test)...")
    c3 = run_case3()

    print("\n[Step 6/6] Running Case 4 (ComRSIH Online Compensation & Anti-Disturbance Test)...")
    c4 = run_case4()

    total_s = time.perf_counter() - t0
    print("\n" + "=" * 76)
    print(f"All 4 experimental cases & unit tests completed successfully in {total_s:.1f} s!")
    print("=" * 76)


if __name__ == "__main__":
    main()
