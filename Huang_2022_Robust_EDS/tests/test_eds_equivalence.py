"""
Unit tests for Extended Dynamic Parameter Set (EDS) equivalence across arbitrary
3D gravity orientations, minimal base dimensions (53 / 55 / 83), and physical LMI consistency.
"""

from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.regressor_eds_bds import (
    build_base_reduction,
    compute_eds_regressor,
    compute_standard_regressor,
)
from src.robot_kinematics import (
    GRAVITY_DIR_HORIZONTAL,
    GRAVITY_DIR_TILTED,
    GRAVITY_MAG,
    build_extended_parameter_vector,
    build_hsr_br609_config,
    check_pseudo_inertia_lmi,
)


class TestEDSEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = build_hsr_br609_config()

    def test_ground_truth_pseudo_inertia_positive_definite(self) -> None:
        min_eigs = check_pseudo_inertia_lmi(self.cfg.sigma_true)
        for idx, eig_val in enumerate(min_eigs):
            self.assertGreater(
                eig_val,
                1e-3,
                msg=f"Link {idx + 1} pseudo-inertia matrix D_i is not strictly PD",
            )

    def test_exact_paper_minimal_parameter_dimensions(self) -> None:
        red_bds_h = build_base_reduction(
            self.cfg, mode="BDS", gravity_dir=GRAVITY_DIR_HORIZONTAL
        )
        red_bds_t = build_base_reduction(
            self.cfg, mode="BDS", gravity_dir=GRAVITY_DIR_TILTED
        )
        red_eds = build_base_reduction(self.cfg, mode="EDS")

        self.assertEqual(red_bds_h.n_base, 53, "Horizontal BDS W_b1 must have 53 columns")
        self.assertEqual(red_bds_t.n_base, 55, "Tilted BDS W_b2 must have 55 columns")
        self.assertEqual(red_eds.n_base, 83, "EDS minimal regressor W_bar_b must have 83 columns")

    def test_eds_arbitrary_gravity_linear_equivalence(self) -> None:
        rng = np.random.default_rng(1234)
        N = 40
        q = rng.uniform(-2.5, 2.5, size=(N, 6))
        dq = rng.uniform(-3.0, 3.0, size=(N, 6))
        ddq = rng.uniform(-8.0, 8.0, size=(N, 6))

        # W_bar and W_bar_b are computed ONCE without any knowledge of gravity direction
        W_bar = compute_eds_regressor(self.cfg, q, dq, ddq)
        red_eds = build_base_reduction(self.cfg, mode="EDS")
        W_bar_b = red_eds.reduce_regressor(W_bar)

        gravity_directions = [
            GRAVITY_DIR_HORIZONTAL,
            GRAVITY_DIR_TILTED / np.linalg.norm(GRAVITY_DIR_TILTED),
            np.array([1.0, 0.0, 0.0]),   # Wall-mounted vertical X
            np.array([0.0, -1.0, 0.0]),  # Side wall-mounted Y
            np.array([0.0, 0.0, 1.0]),   # Ceiling-mounted inverted
        ]
        # Plus 5 random 3D unit orientations
        for _ in range(5):
            v = rng.normal(size=3)
            gravity_directions.append(v / np.linalg.norm(v))

        for g_dir in gravity_directions:
            tau_ne = np.einsum(
                "njb,b->nj",
                compute_standard_regressor(self.cfg, q, dq, ddq, g_dir * GRAVITY_MAG),
                self.cfg.sigma_true,
            )
            sigma_bar = build_extended_parameter_vector(self.cfg.sigma_true, g_dir)
            tau_eds_full = np.einsum("njb,b->nj", W_bar, sigma_bar)

            beta_bar = red_eds.project_parameters(sigma_bar)
            tau_eds_red = np.einsum("njb,b->nj", W_bar_b, beta_bar)

            np.testing.assert_allclose(tau_eds_full, tau_ne, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(tau_eds_red, tau_ne, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
