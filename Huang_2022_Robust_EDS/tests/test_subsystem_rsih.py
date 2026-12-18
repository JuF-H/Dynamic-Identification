"""
Unit tests for Dynamic Subsystems upper-triangularity and SVD kernel-space
recursion (V_{n2}) in RSIH under rank-deficient diagonal subregressors,
contrasted against naive generalized-inverse sequential estimation.
"""

from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.regressor_eds_bds import build_base_reduction, compute_eds_regressor
from src.robot_kinematics import (
    GRAVITY_DIR_TILTED,
    build_extended_parameter_vector,
    build_hsr_br609_config,
)
from src.rsih_identifier import rsih_identify


class TestSubsystemAndKernelRecursion(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = build_hsr_br609_config()

    def test_upper_triangular_block_structure(self) -> None:
        red = build_base_reduction(self.cfg, mode="EDS", selection_strategy="right_to_left_pivoted")
        rng = np.random.default_rng(7)
        q = rng.uniform(-2.0, 2.0, size=(30, 6))
        dq = rng.uniform(-2.0, 2.0, size=(30, 6))
        ddq = rng.uniform(-5.0, 5.0, size=(30, 6))
        W_b = red.reduce_regressor(compute_eds_regressor(self.cfg, q, dq, ddq))

        # Joint k row (0-based) must have strictly zero entries for all parameters of links > k?
        # Wait: in serial manipulators, link i parameters affect joints j <= i,
        # so joint k row has ZERO entries for all upstream links i < k (Eq. 16: [0_{N x (d_k-1)}, H_hat_b^k])!
        for k in range(1, 6):
            d_k = red.link_col_slices[k].start
            upstream_block = W_b[:, k, :d_k]
            self.assertLess(
                float(np.max(np.abs(upstream_block))),
                1e-13,
                msg=f"Joint {k + 1} violated upper-triangular zero block for upstream links < {k + 1}",
            )

    def test_rank_deficient_subsystems_kernel_recursion_exact_recovery(self) -> None:
        """
        With 'right_to_left_pivoted' base column selection, distal link mass/axial-moment
        parameters remain assigned to subsystem k (k > 1) even though they exert zero or
        collinear torque on joint k itself. Verify:
          1. Diagonal subregressors indeed have positive nullity (nu_k > 0).
          2. RSIH SVD kernel-space recursion recovers exact beta_true (error < 1e-8).
          3. Naive sequential Moore-Penrose pseudoinverse without kernel propagation fails.
        """
        red = build_base_reduction(self.cfg, mode="EDS", selection_strategy="right_to_left_pivoted")
        sigma_bar_true = build_extended_parameter_vector(self.cfg.sigma_true, GRAVITY_DIR_TILTED)
        beta_true = red.project_parameters(sigma_bar_true)

        rng = np.random.default_rng(99)
        N = 220
        q = rng.uniform(-2.5, 2.5, size=(N, 6))
        dq = rng.uniform(-2.5, 2.5, size=(N, 6))
        ddq = rng.uniform(-6.0, 6.0, size=(N, 6))

        W_b = red.reduce_regressor(compute_eds_regressor(self.cfg, q, dq, ddq))
        tau = np.einsum("njb,b->nj", W_b, beta_true)

        res_rsih = rsih_identify(W_b, tau, red.link_col_slices, n_subsamples=25, seed=99)

        # Ensure rank deficiency actually occurred in distal subsystems and was resolved at root
        self.assertGreater(
            sum(res_rsih.subsystem_nullities[1:]),
            0,
            msg="Expected rank-deficient distal subregressors in right_to_left_pivoted reduction",
        )
        self.assertEqual(
            res_rsih.subsystem_nullities[0],
            0,
            msg="Root hybrid subsystem must resolve all remaining kernel degrees of freedom",
        )
        np.testing.assert_allclose(res_rsih.beta_hat, beta_true, atol=1e-7, rtol=1e-7)

        # Contrast with naive sequential Moore-Penrose pseudoinverse (no kernel basis V_n2)
        beta_pinv = np.zeros_like(beta_true)
        for k in range(5, -1, -1):
            sl = red.link_col_slices[k]
            rhs = tau[:, k].copy()
            if sl.stop < red.n_base:
                rhs -= W_b[:, k, sl.stop :] @ beta_pinv[sl.stop :]
            beta_pinv[sl] = np.linalg.pinv(W_b[:, k, sl]) @ rhs

        pinv_err = float(np.linalg.norm(beta_pinv - beta_true))
        rsih_err = float(np.linalg.norm(res_rsih.beta_hat - beta_true))
        self.assertGreater(pinv_err, 1.0, "Naive pseudoinverse should fail on rank-deficient subsystems")
        self.assertLess(rsih_err, 1e-7, "RSIH kernel recursion must recover exact true parameters")


if __name__ == "__main__":
    unittest.main()
