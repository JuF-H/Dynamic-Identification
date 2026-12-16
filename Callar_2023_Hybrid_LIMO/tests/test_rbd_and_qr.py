"""Unit tests verifying KUKA iiwa 14 RNE regressor linearity, power-energy consistency, and QR rank-57 base parameters."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kinematics_iiwa14 import (
    IIWA14_DDQ_MAX,
    IIWA14_DQ_MAX,
    IIWA14_Q_MAX,
    forward_kinematics_all_links,
    get_true_iiwa14_standard_parameters,
)
from src.rbd_identification import UpstreamRBDModel, qr_base_parameter_reduction
from src.rbd_regressor import rne_inverse_dynamics, rne_regressor


def test_upright_zero_pose_kinematics():
    origins, _ = forward_kinematics_all_links(np.zeros(7))
    # Total upright flange height of KUKA LBR iiwa 14 R820: 0.36 + 0.42 + 0.40 + 0.126 = 1.306 m
    np.testing.assert_allclose(origins[7], np.array([0.0, 0.0, 1.306]), atol=1e-12)


def test_rne_regressor_matches_direct_rne():
    rng = np.random.default_rng(101)
    q = rng.uniform(-0.9 * IIWA14_Q_MAX, 0.9 * IIWA14_Q_MAX, size=(64, 7))
    dq = rng.uniform(-0.9 * IIWA14_DQ_MAX, 0.9 * IIWA14_DQ_MAX, size=(64, 7))
    ddq = rng.uniform(-0.9 * IIWA14_DDQ_MAX, 0.9 * IIWA14_DDQ_MAX, size=(64, 7))
    phi = get_true_iiwa14_standard_parameters()

    tau_direct = rne_inverse_dynamics(q, dq, ddq, phi)
    K = rne_regressor(q, dq, ddq)
    assert K.shape == (64, 7, 84)

    tau_reg = np.einsum("njm,m->nj", K, phi)
    np.testing.assert_allclose(tau_reg, tau_direct, atol=1e-11, rtol=1e-11)


def test_kinetic_energy_power_conservation():
    """Gold-standard Lagrangian check: with g=0 and friction=0, dq^T * tau == d/dt (0.5 * dq^T * H(q) * dq)."""
    rng = np.random.default_rng(202)
    phi = get_true_iiwa14_standard_parameters().copy()
    for j in range(7):
        phi[12 * j + 10] = 0.0
        phi[12 * j + 11] = 0.0
    zero_g = np.zeros(3)

    q0 = rng.uniform(-1.0, 1.0, size=7)
    dq0 = rng.uniform(-0.8, 0.8, size=7)
    ddq0 = rng.uniform(-1.2, 1.2, size=7)

    def kinetic_energy(q_val, dq_val):
        # Column j of H(q) is RNE(q, dq=0, ddq=e_j, g=0)
        H = np.zeros((7, 7), dtype=np.float64)
        for j in range(7):
            e_j = np.zeros(7)
            e_j[j] = 1.0
            H[:, j] = rne_inverse_dynamics(q_val, np.zeros(7), e_j, phi, gravity=zero_g)
        # H(q) must be symmetric positive-definite
        np.testing.assert_allclose(H, H.T, atol=1e-11)
        eigvals = np.linalg.eigvalsh(H)
        assert np.all(eigvals > 0.0)
        return 0.5 * float(dq_val @ H @ dq_val)

    eps = 1e-7
    ke_plus = kinetic_energy(q0 + 0.5 * eps * dq0, dq0 + 0.5 * eps * ddq0)
    ke_minus = kinetic_energy(q0 - 0.5 * eps * dq0, dq0 - 0.5 * eps * ddq0)
    dke_dt = (ke_plus - ke_minus) / eps

    tau0 = rne_inverse_dynamics(q0, dq0, ddq0, phi, gravity=zero_g)
    power = float(np.dot(dq0, tau0))
    np.testing.assert_allclose(power, dke_dt, rtol=1e-6, atol=1e-7)


def test_qr_decomposition_extracts_exact_57_base_parameters():
    """Verify Khalil & Dombre QR reduction yields rank(K_b) == 57 on 7-DoF KUKA LBR iiwa 14 (Section III-A)."""
    rng = np.random.default_rng(303)
    n_obs = 200
    q = rng.uniform(-0.9 * IIWA14_Q_MAX, 0.9 * IIWA14_Q_MAX, size=(n_obs, 7))
    dq = rng.uniform(-0.9 * IIWA14_DQ_MAX, 0.9 * IIWA14_DQ_MAX, size=(n_obs, 7))
    ddq = rng.uniform(-0.9 * IIWA14_DDQ_MAX, 0.9 * IIWA14_DDQ_MAX, size=(n_obs, 7))

    K_bar = rne_regressor(q, dq, ddq).reshape(-1, 84)
    pivot_indep, pivot_dep, regroup_matrix, rank = qr_base_parameter_reduction(K_bar)

    assert rank == 57, f"Expected exact base parameter rank 57, got {rank}"
    assert len(pivot_indep) == 57
    assert len(pivot_dep) == 27
    assert regroup_matrix.shape == (57, 27)

    # Verify OLS noiseless recovery reproduces exact torques on unseen random states
    phi = get_true_iiwa14_standard_parameters()
    tau_train = rne_inverse_dynamics(q, dq, ddq, phi)

    model = UpstreamRBDModel()
    res = model.fit(q, dq, ddq, tau_train, ridge_lambda=0.0)
    assert res.rank == 57
    assert res.train_mse_avg < 1e-20

    phi_b_true = model.theoretical_base_parameters(phi)
    np.testing.assert_allclose(res.phi_base_ls, phi_b_true, atol=1e-9, rtol=1e-9)

    q_te = rng.uniform(-0.9 * IIWA14_Q_MAX, 0.9 * IIWA14_Q_MAX, size=(40, 7))
    dq_te = rng.uniform(-0.9 * IIWA14_DQ_MAX, 0.9 * IIWA14_DQ_MAX, size=(40, 7))
    ddq_te = rng.uniform(-0.9 * IIWA14_DDQ_MAX, 0.9 * IIWA14_DDQ_MAX, size=(40, 7))
    np.testing.assert_allclose(model.predict(q_te, dq_te, ddq_te), rne_inverse_dynamics(q_te, dq_te, ddq_te, phi), atol=1e-10)
