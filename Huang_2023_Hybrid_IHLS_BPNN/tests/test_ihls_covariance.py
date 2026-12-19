"""Unit tests for IHLS covariance matrix C_j update, weight matrix W_j normalization, and convergence."""

import numpy as np
from src.identifiers import symmetric_matrix_powers, compute_error_covariance, update_ihls_covariance, identify_ihls
from src.robots import get_ur5_config
from src.base_parameters import build_base_parameter_structure
from src.stribeck import evaluate_stribeck_all


def test_covariance_and_weight_fixed_point_update():
    """Verify Eq. (14)-(15) and Eq. (24)-(25):
    When raw residual R_raw has true covariance Sigma_true, and weighted residual is R_j = R_raw @ C_{j-1}^{-1/2},
    then C_j = C_{j-1}^{1/2} cov(R_j) C_{j-1}^{1/2} recovers Sigma_true and converges to delta_C < 1e-12 in 1 step!
    """
    rng = np.random.default_rng(42)
    n = 6
    m = 5000

    a_mat = rng.normal(0.0, 1.0, size=(n, n))
    sigma_true = a_mat @ a_mat.T + 0.5 * np.eye(n)
    r_raw = rng.multivariate_normal(np.zeros(n), sigma_true, size=m)
    sample_cov = compute_error_covariance(r_raw)

    # Start from an arbitrary wrong initial covariance C_0
    c_prev = np.diag([2.0, 0.5, 3.0, 0.2, 1.0, 0.4])
    _, c_inv_sqrt = symmetric_matrix_powers(c_prev)

    # Weighted residual R_1 = R_raw @ C_0^{-1/2} (since each row r_k^T is left-multiplied as C_0^{-1/2} r_k)
    r_weighted_1 = (c_inv_sqrt @ r_raw.T).T
    c_1, delta_c1 = update_ihls_covariance(c_prev, r_weighted_1)

    assert np.allclose(c_1, sample_cov, atol=1e-10)
    assert delta_c1 > 0.1

    # Next iteration with C_1 gives identity covariance on weighted residual and delta_C == 0
    _, c1_inv_sqrt = symmetric_matrix_powers(c_1)
    r_weighted_2 = (c1_inv_sqrt @ r_raw.T).T
    assert np.allclose(compute_error_covariance(r_weighted_2), np.eye(n), atol=1e-10)

    c_2, delta_c2 = update_ihls_covariance(c_1, r_weighted_2)
    assert delta_c2 < 1e-12


def test_ihls_two_loop_convergence():
    """Verify Algorithm 1 outer & inner loops converge cleanly on correlated-noise Stribeck robot data."""
    ur5 = get_ur5_config()
    bs = build_base_parameter_structure(ur5)
    rng = np.random.default_rng(303)

    m = 300
    q = rng.uniform(-2.0, 2.0, size=(m, ur5.dof))
    dq = rng.uniform(-1.5, 1.5, size=(m, ur5.dof))
    ddq = rng.uniform(-4.0, 4.0, size=(m, ur5.dof))

    beta_ib_true = bs.map_standard_to_base_inertial(ur5.build_true_standard_inertial_params())
    phi_ib = bs.compute_inertial_base_regressor(ur5, q, dq, ddq)
    tau_ib = np.einsum("mip,p->mi", phi_ib, beta_ib_true)
    tau_fr = evaluate_stribeck_all(dq, ur5.true_fc, ur5.true_fv, ur5.true_fd, ur5.true_gamma)

    cov_noise = np.diag([0.5, 1.2, 0.8, 0.15, 0.15, 0.10])
    cov_noise[0, 1] = cov_noise[1, 0] = 0.35
    tau_meas = tau_ib + tau_fr + rng.multivariate_normal(np.zeros(ur5.dof), cov_noise, size=m)

    ihls = identify_ihls(ur5, bs, q, dq, ddq, tau_meas, tol_c=0.001, tol_gamma=0.001, i_max_iter=8, j_max_iter=10)
    assert ihls.gamma_s is not None
    assert np.all(ihls.gamma_s > 0.0)
    assert ihls.history["inner_delta_c"][-1][-1] < 0.001
    assert ihls.history["outer_delta_gamma"][-1] < 0.001
