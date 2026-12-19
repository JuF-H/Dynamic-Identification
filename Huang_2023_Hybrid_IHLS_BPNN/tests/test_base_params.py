"""Unit tests for minimal base parameter mapping (UR5 6-DOF & Panda 7-DOF)."""

import numpy as np
from src.robots import get_ur5_config, get_panda_config
from src.kinematics_dynamics import compute_inertial_standard_regressor, compute_friction_regressor
from src.base_parameters import build_base_parameter_structure


def test_ur5_base_parameter_dimension_and_equivalence():
    ur5 = get_ur5_config()
    bs = build_base_parameter_structure(ur5)

    # Table VIII & Appendix A: 36 link base params + 4 rotor inertias (Ia3..Ia6) = 40 inertial base params
    assert bs.n_ib == 40
    assert bs.ib_names[:3] == ["beta_1", "beta_2", "beta_3"]
    assert bs.ib_names[35] == "beta_36"
    assert bs.ib_names[36:] == ["Ia3", "Ia4", "Ia5", "Ia6"]

    rng = np.random.default_rng(101)
    m = 80
    q = rng.uniform(-2.0, 2.0, size=(m, ur5.dof))
    dq = rng.uniform(-2.0, 2.0, size=(m, ur5.dof))
    ddq = rng.uniform(-4.0, 4.0, size=(m, ur5.dof))

    beta_is = ur5.build_true_standard_inertial_params()
    beta_ib = bs.map_standard_to_base_inertial(beta_is)

    phi_is = compute_inertial_standard_regressor(ur5, q, dq, ddq)
    phi_ib = bs.compute_inertial_base_regressor(ur5, q, dq, ddq)

    tau_std = np.einsum("mip,p->mi", phi_is, beta_is)
    tau_base = np.einsum("mip,p->mi", phi_ib, beta_ib)

    assert np.allclose(tau_std, tau_base, atol=1e-11, rtol=1e-11)

    # Check full column rank of full base regressor [Phi_ib, Phi_f] (40 + 18 = 58 columns)
    phi_full = bs.compute_full_base_regressor(ur5, q, dq, ddq, friction_mode="linear").reshape(m * ur5.dof, -1)
    assert phi_full.shape[1] == 58
    assert np.linalg.matrix_rank(phi_full) == 58


def test_panda_base_parameter_dimension_and_equivalence():
    panda = get_panda_config()
    bs = build_base_parameter_structure(panda)

    # Table IX & Appendix B: 43 link base params + 5 rotor inertias (Ia3..Ia7) = 48 inertial base params
    assert bs.n_ib == 48
    assert bs.ib_names[42] == "beta_43"
    assert bs.ib_names[43:] == ["Ia3", "Ia4", "Ia5", "Ia6", "Ia7"]

    rng = np.random.default_rng(202)
    m = 90
    q = rng.uniform(-2.0, 2.0, size=(m, panda.dof))
    dq = rng.uniform(-2.0, 2.0, size=(m, panda.dof))
    ddq = rng.uniform(-4.0, 4.0, size=(m, panda.dof))

    beta_is = panda.build_true_standard_inertial_params()
    beta_ib = bs.map_standard_to_base_inertial(beta_is)

    phi_is = compute_inertial_standard_regressor(panda, q, dq, ddq)
    phi_ib = bs.compute_inertial_base_regressor(panda, q, dq, ddq)

    tau_std = np.einsum("mip,p->mi", phi_is, beta_is)
    tau_base = np.einsum("mip,p->mi", phi_ib, beta_ib)

    assert np.allclose(tau_std, tau_base, atol=1e-11, rtol=1e-11)

    # Full column rank check (48 + 21 = 69 columns)
    phi_full = bs.compute_full_base_regressor(panda, q, dq, ddq, friction_mode="stribeck", gamma_s=panda.true_gamma)
    phi_2d = phi_full.reshape(m * panda.dof, -1)
    assert phi_2d.shape[1] == 69
    assert np.linalg.matrix_rank(phi_2d) == 69
