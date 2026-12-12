"""Unit tests for UR5 DH kinematics, numerical potential energy partial derivatives,
and augmented gravity-motor regressor matrices (Eqs. 2-20).
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import extract_steady_state_samples
from src.ur5_kinematics_gravity import (
    UR5PhysicalParams,
    build_all_augmented_regressors,
    compute_gravity_regressors,
    forward_kinematics_all_links,
    numerical_gravity_vector,
)


def test_dh_transforms_are_valid_se3() -> None:
    rng = np.random.default_rng(123)
    q = rng.uniform(-np.pi, np.pi, size=6)
    transforms = forward_kinematics_all_links(q)
    assert len(transforms) == 6
    for T in transforms:
        assert T.shape == (4, 4)
        R = T[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
        np.testing.assert_allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12)


def test_exact_gravity_vector_spans_eq15_regressors_and_g1_g6_zero() -> None:
    """Verify that dP/dq from UR5 DH potential energy satisfies G_1 = G_6 = 0
    and G_2..G_5 lie strictly in the column span of phi_2..phi_5 (Eq. 15)!
    """
    rng = np.random.default_rng(7)
    N = 80
    qs = rng.uniform(-np.pi, np.pi, size=(N, 6))
    params = UR5PhysicalParams()

    # Arbitrary CoM satisfying Eq. (2) sparsity
    com = np.array(
        [
            [0.0, -0.025, 0.015],
            [0.212, 0.0, 0.115],
            [0.185, 0.0, 0.025],
            [0.0, 0.018, 0.022],
            [0.0, -0.014, 0.019],
            [0.0, 0.0, -0.020],
        ],
        dtype=np.float64,
    )

    G_mat = np.array([numerical_gravity_vector(qs[k], com, params) for k in range(N)])

    # G_1(q) == 0 and G_6(q) == 0 identically
    np.testing.assert_allclose(G_mat[:, 0], 0.0, atol=1e-9)
    np.testing.assert_allclose(G_mat[:, 5], 0.0, atol=1e-9)

    phis = compute_gravity_regressors(qs, include_gravity_const=True)
    expected_cols = {0: 0, 1: 6, 2: 3, 3: 2, 4: 1, 5: 0}
    for j in range(6):
        assert phis[j].shape == (N, expected_cols[j])

    # Check that phi_2..phi_5 reconstruct numerical dP/dq_2..dP/dq_5 to machine precision!
    for j in [1, 2, 3, 4]:
        theta_j, _, _, _ = np.linalg.lstsq(phis[j], G_mat[:, j], rcond=None)
        recon = phis[j] @ theta_j
        np.testing.assert_allclose(recon, G_mat[:, j], atol=1e-7)


def test_augmented_regressor_dimensions_and_formula() -> None:
    N = 25
    rng = np.random.default_rng(99)
    q = rng.uniform(-1.5, 1.5, size=(N, 6))
    currents = rng.uniform(-3.0, 3.0, size=(N, 6))
    R_all = build_all_augmented_regressors(q, currents)

    expected_aug_cols = {0: 2, 1: 8, 2: 5, 3: 4, 4: 3, 5: 2}
    for j, exp_c in expected_aug_cols.items():
        assert R_all[j].shape == (N, exp_c)
        # Second-to-last column must be i_j^2 * sign(i_j)
        np.testing.assert_allclose(
            R_all[j][:, -2], (currents[:, j] ** 2) * np.sign(currents[:, j])
        )
        # Last column must be ones
        np.testing.assert_allclose(R_all[j][:, -1], np.ones(N))


def test_125hz_steady_state_extractor() -> None:
    """Verify 125 Hz continuous log extraction picks 10 samples per stationary waypoint."""
    fs = 125.0
    # Build 3 stationary dwells of 14 samples (>95 ms) separated by moving ramps of 20 samples
    pos_blocks, vel_blocks, cur_blocks = [], [], []
    for k in range(3):
        q_pose = np.full((14, 6), 0.5 * (k + 1))
        v_pose = np.zeros((14, 6))
        i_pose = np.full((14, 6), -0.3 * (k + 1))
        pos_blocks.append(q_pose)
        vel_blocks.append(v_pose)
        cur_blocks.append(i_pose)
        if k < 2:
            pos_blocks.append(np.linspace(0.5 * (k + 1), 0.5 * (k + 2), 20)[:, None] * np.ones(6))
            vel_blocks.append(np.full((20, 6), 0.8))
            cur_blocks.append(np.full((20, 6), -1.0))

    ds = extract_steady_state_samples(
        np.vstack(pos_blocks),
        np.vstack(vel_blocks),
        np.vstack(cur_blocks),
        fs_hz=fs,
        samples_per_pose=10,
    )
    assert ds.positions.shape == (30, 6)
    assert len(np.unique(ds.pose_ids)) == 3
    np.testing.assert_allclose(ds.velocities, 0.0, atol=1e-12)
