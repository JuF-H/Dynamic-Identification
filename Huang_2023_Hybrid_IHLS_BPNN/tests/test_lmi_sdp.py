"""Unit tests for LMI-SDP physical feasibility solver (Eq. 11-12 & Eq. 17)."""

import numpy as np
from src.robots import get_ur5_config
from src.base_parameters import build_base_parameter_structure
from src.lmi_sdp import build_pseudo_inertia_matrix_np, solve_lmi_sdp
from src.identifiers import identify_ls, identify_fbpe_ols


def test_ground_truth_satisfies_pseudo_inertia_lmi():
    ur5 = get_ur5_config()
    beta_is = ur5.build_true_standard_inertial_params().reshape(ur5.dof, 11)
    for i in range(ur5.dof):
        j_mat = build_pseudo_inertia_matrix_np(beta_is[i])
        eigvals = np.linalg.eigvalsh(j_mat)
        assert np.all(eigvals > 0.0), f"Link {i+1} pseudo-inertia not positive definite: {eigvals}"
        assert beta_is[i, 10] > 0.0


def test_lmi_sdp_enforces_physical_feasibility_under_high_noise():
    ur5 = get_ur5_config()
    bs = build_base_parameter_structure(ur5)

    rng = np.random.default_rng(77)
    m = 250
    q = rng.uniform(-2.0, 2.0, size=(m, ur5.dof))
    dq = rng.uniform(-2.0, 2.0, size=(m, ur5.dof))
    ddq = rng.uniform(-5.0, 5.0, size=(m, ur5.dof))

    beta_is_true = ur5.build_true_standard_inertial_params()
    beta_ib_true = bs.map_standard_to_base_inertial(beta_is_true)
    beta_f_true = np.concatenate([ur5.true_fc, ur5.true_fv, ur5.true_bias])
    beta_b_true = np.concatenate([beta_ib_true, beta_f_true])

    phi_b = bs.compute_full_base_regressor(ur5, q, dq, ddq, friction_mode="linear")
    tau_clean = np.einsum("mip,p->mi", phi_b, beta_b_true)
    # Strong noise on wrist joints so unconstrained LS can violate Ia > 0, while FBPE-OLS strictly enforces J > 0, Ia > 0
    tau_noisy = tau_clean + rng.normal(0.0, 1.5, size=tau_clean.shape)

    fbpe = identify_fbpe_ols(ur5, bs, q, dq, ddq, tau_noisy, eps_sdp=1e-5)
    assert fbpe.beta_is is not None

    beta_is_est = fbpe.beta_is.reshape(ur5.dof, 11)
    for i in range(ur5.dof):
        j_mat = build_pseudo_inertia_matrix_np(beta_is_est[i])
        min_eig = float(np.min(np.linalg.eigvalsh(j_mat)))
        assert min_eig >= 1e-6, f"Link {i+1} violated J(beta_i) > 0: min_eig={min_eig}"
        assert beta_is_est[i, 10] >= 1e-6, f"Link {i+1} violated Ia > 0: {beta_is_est[i, 10]}"

    # Explicit Ia3..Ia6 in base vector must also be strictly positive
    assert np.all(fbpe.beta_ib[-4:] >= 1e-6)
    # Fc and Fv must be strictly positive
    assert np.all(fbpe.beta_f[: 2 * ur5.dof] >= 1e-6)
