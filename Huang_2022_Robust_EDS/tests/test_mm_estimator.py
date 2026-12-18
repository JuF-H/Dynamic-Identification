"""
Unit tests for the Tukey Bisquare MM-Estimator (c0=1.547, K=0.199):
  - Robust residual scale estimation under severe 40x / 200x gross outliers
  - Exact parameter recovery compared to catastrophic OLS failure
"""

from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mm_estimator import TUKEY_C0, TUKEY_K, compute_m_scale, mm_estimate, tukey_psi, tukey_rho


class TestMMEstimator(unittest.TestCase):
    def test_tukey_rho_and_psi_properties(self) -> None:
        # Beyond threshold c, rho saturates at c^2 / 6 and psi is strictly 0
        u_far = np.array([-10.0, -TUKEY_C0 - 0.01, TUKEY_C0 + 0.01, 50.0])
        np.testing.assert_allclose(tukey_rho(u_far, c=TUKEY_C0), (TUKEY_C0**2) / 6.0)
        np.testing.assert_allclose(tukey_psi(u_far, c=TUKEY_C0), 0.0)

        # Finite-difference check of derivative psi(u) = rho'(u) inside (-c, c)
        u_in = np.linspace(-1.2, 1.2, 15)
        eps = 1e-6
        num_deriv = (tukey_rho(u_in + eps, c=TUKEY_C0) - tukey_rho(u_in - eps, c=TUKEY_C0)) / (2 * eps)
        np.testing.assert_allclose(tukey_psi(u_in, c=TUKEY_C0), num_deriv, atol=1e-6)

    def test_robust_scale_and_regression_under_200x_outliers(self) -> None:
        rng = np.random.default_rng(2022)
        n, p = 800, 8
        X = rng.normal(size=(n, p))
        eta_true = np.array([3.5, -2.0, 1.2, 0.8, -4.1, 2.7, -0.9, 1.6])
        noise_std = 0.40
        y_clean = X @ eta_true + rng.normal(0.0, noise_std, size=n)

        # Corrupt 20% of observations with 40x and 200x gross outliers
        y_corrupt = y_clean.copy()
        outlier_idx = rng.choice(n, size=int(0.20 * n), replace=False)
        for idx_pos, k in enumerate(outlier_idx):
            y_corrupt[k] *= 200.0 if (idx_pos % 2 == 0) else 40.0

        eta_ols, _, _, _ = np.linalg.lstsq(X, y_corrupt, rcond=None)
        eta_mm, sigma_e = mm_estimate(
            X, y_corrupt, c0=TUKEY_C0, K=TUKEY_K, n_subsamples=60, seed=2022, return_scale=True
        )

        err_ols = float(np.linalg.norm(eta_ols - eta_true))
        err_mm = float(np.linalg.norm(eta_mm - eta_true))
        std_naive = float(np.std(y_corrupt - X @ eta_ols))

        self.assertGreater(err_ols, 15.0, "OLS should be severely distorted by 200x outliers")
        self.assertLess(err_mm, 0.12, f"MM estimator error too large: {err_mm:.4f}")
        self.assertGreater(std_naive, 50.0)
        # Robust scale sigma_e remains bounded near clean noise level (only mildly inflated by 20% tail)
        self.assertLess(sigma_e, 1.0)
        self.assertGreater(sigma_e, 0.25)

    def test_m_scale_consistency_on_gaussian(self) -> None:
        rng = np.random.default_rng(101)
        samples = rng.normal(0.0, 2.5, size=20000)
        s_est = compute_m_scale(samples, c=TUKEY_C0, K=TUKEY_K)
        self.assertAlmostEqual(s_est, 2.5, delta=0.08)


if __name__ == "__main__":
    unittest.main()
