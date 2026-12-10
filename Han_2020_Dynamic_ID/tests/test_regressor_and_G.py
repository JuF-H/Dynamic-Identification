"""Unit tests for Foxbot A-05-2 regressor W_s, minimal regressor Y, and bijective map G."""

from __future__ import annotations

import numpy as np

from src.dynamics_regressor import (
    G_B_MATRIX,
    G_INV_B,
    G_INV_D,
    G_INV_MATRIX,
    G_MATRIX,
    N_BASE_INERTIAL,
    N_BASE_TOTAL,
    N_FRICTION,
    N_NONBASE_INERTIAL,
    N_STD_INERTIAL,
    SUBREGRESSOR_IDX_FRICTION,
    SUBREGRESSOR_IDX_GRAVITY,
    SUBREGRESSOR_IDX_INERTIA,
    compute_minimal_regressor,
    compute_standard_inertial_regressor,
)


def test_mapping_matrix_G_is_exact_bijection() -> None:
    """Verify G is 66x66, full rank, and G @ G^{-1} == I_66 to machine precision."""
    assert G_MATRIX.shape == (N_STD_INERTIAL, N_STD_INERTIAL)
    assert np.linalg.matrix_rank(G_MATRIX) == N_STD_INERTIAL
    ident = G_MATRIX @ G_INV_MATRIX
    assert np.allclose(ident, np.eye(N_STD_INERTIAL), atol=1e-13)


def test_nullspace_of_nonbase_parameters_and_torque_identity() -> None:
    """Verify the fundamental identity:
        1. W_s(q, dq, ddq) @ G_inv_d == 0 identically (Appendix grouping spans the exact observable space!)
        2. W_s @ pi_s == Y_inertial @ (G_b @ pi_s) for ANY arbitrary 66-D pi_s and ANY motion (q, dq, ddq)!
    """
    rng = np.random.default_rng(12345)
    m = 50
    q = rng.uniform(-2.5, 2.5, size=(m, 6))
    dq = rng.uniform(-3.0, 3.0, size=(m, 6))
    ddq = rng.uniform(-8.0, 8.0, size=(m, 6))

    W_s = compute_standard_inertial_regressor(q, dq, ddq)
    assert W_s.shape == (m, 6, N_STD_INERTIAL)

    # 1. Non-base columns must lie in the exact nullspace of W_s!
    null_proj = np.einsum("mjp,pd->mjd", W_s, G_INV_D)
    max_null_err = float(np.max(np.abs(null_proj)))
    assert max_null_err < 1e-11, f"Non-base parameters leaked into torque! max_err={max_null_err}"

    # 2. Torque invariance W_s @ pi_s + Y_f @ pi_f == Y @ [pi_b; pi_f]
    pi_s_rand = rng.normal(0.0, 5.0, size=N_STD_INERTIAL)
    pi_f_rand = rng.uniform(0.1, 10.0, size=N_FRICTION)
    alpha_rand = rng.uniform(0.3, 1.2, size=6)

    pi_b = G_B_MATRIX @ pi_s_rand
    pi_full = np.concatenate([pi_b, pi_f_rand])

    Y = compute_minimal_regressor(q, dq, ddq, alpha=alpha_rand)
    assert Y.shape == (m, 6, N_BASE_TOTAL)

    tau_from_Y = np.einsum("mjp,p->mj", Y, pi_full)
    tau_inertial_std = np.einsum("mjp,p->mj", W_s, pi_s_rand)
    tau_fric = np.einsum("mjp,p->mj", Y[:, :, N_BASE_INERTIAL:], pi_f_rand)
    assert np.allclose(tau_from_Y, tau_inertial_std + tau_fric, atol=1e-11)


def test_minimal_regressor_full_column_rank_and_subregressors() -> None:
    """Verify Y has full rank 58 on random excitation and subregressors partition all 58 columns."""
    rng = np.random.default_rng(99)
    m = 80
    q = rng.uniform(-2.0, 2.0, size=(m, 6))
    dq = rng.uniform(-2.5, 2.5, size=(m, 6))
    ddq = rng.uniform(-6.0, 6.0, size=(m, 6))

    Y = compute_minimal_regressor(q, dq, ddq, alpha=np.ones(6)).reshape(m * 6, N_BASE_TOTAL)
    assert np.linalg.matrix_rank(Y) == N_BASE_TOTAL == 58

    all_cols = sorted(
        list(SUBREGRESSOR_IDX_INERTIA)
        + list(SUBREGRESSOR_IDX_GRAVITY)
        + list(SUBREGRESSOR_IDX_FRICTION)
    )
    assert all_cols == list(range(58))
    assert len(SUBREGRESSOR_IDX_INERTIA) == 30
    assert len(SUBREGRESSOR_IDX_GRAVITY) == 10
    assert len(SUBREGRESSOR_IDX_FRICTION) == 18
