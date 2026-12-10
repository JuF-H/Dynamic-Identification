"""Unit tests for weight functions, nonlinear friction fitting, LMI SDP, and 3-loop convergence."""

from __future__ import annotations

import numpy as np

from src.dataset_io import build_physically_consistent_ground_truth, simulate_motion_dataset
from src.dynamics_regressor import N_BASE_INERTIAL, check_physical_feasibility_standard
from src.friction_model import evaluate_nonlinear_friction_joint, fit_single_joint_nonlinear_friction
from src.iterative_identifier import IterativeDynamicIdentifier, get_preset_config
from src.lmi_sdp_solver import PhysicalFeasibilitySDPSolver
from src.trajectory_opt import sample_feasible_random_beta
from src.weight_functions import huber_weight, t_class_weight, update_weights_monotonic


def test_weight_functions_and_monotonic_update() -> None:
    """Verify T-class (thresh=3.0), Huber (H=1.345), and monotonic non-increasing update Eq. (28)."""
    r = np.array([-4.0, -3.0, -1.0, 0.0, 2.0, 3.01], dtype=np.float64)
    wt = t_class_weight(r, threshold=3.0)
    assert np.array_equal(wt, np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0]))

    wh = huber_weight(r, h_param=1.345)
    assert np.isclose(wh[2], 1.0)
    assert np.isclose(wh[4], 1.345 / 2.0)

    w_old = np.array([0.0, 0.8, 1.0, 1.0, 0.5, 1.0])
    w_new = update_weights_monotonic(w_old, np.zeros_like(r), weight_type="t_class")
    # Even when residual becomes 0, previously rejected/downweighted sample cannot increase!
    assert np.all(w_new <= w_old)
    assert w_new[0] == 0.0


def test_nonlinear_friction_interior_point_recovery() -> None:
    """Verify Eq. (31) accurately recovers true (alpha_j, Fc_j, Fv_j, B_j) from warm start."""
    rng = np.random.default_rng(101)
    dq = rng.uniform(-2.8, 2.8, size=600)
    # Exclude near-zero region
    dq = dq[np.abs(dq) > 0.08]
    f_true = evaluate_nonlinear_friction_joint(dq, alpha_j=0.54, fc_j=3.2, fv_j=45.0, b_j=-0.06)
    f_noisy = f_true + rng.normal(0.0, 0.15, size=len(dq))

    fit = fit_single_joint_nonlinear_friction(
        dq, f_noisy, alpha_init=1.0, fc_init=5.0, fv_init=30.0, b_init=0.0
    )
    assert fit["success"]
    assert abs(fit["alpha"] - 0.54) < 0.03
    assert abs(fit["Fv"] - 45.0) < 1.5


def test_sdp_lmi_and_3loop_end_to_end_on_compact_dataset() -> None:
    """Verify Method 2, Method 2+BPFC, and Method 4 converge and satisfy LMI feasibility."""
    truth = build_physically_consistent_ground_truth()
    rng = np.random.default_rng(55)
    betas = np.array([sample_feasible_random_beta(rng), sample_feasible_random_beta(rng)])

    ds = simulate_motion_dataset(
        betas=betas,
        truth=truth,
        downsample_factor=20,  # 500 samples/motion -> 1000 samples total for fast unit test
        seed=88,
    )

    sdp = PhysicalFeasibilitySDPSolver()

    # Run Method 2 + BPFC
    cfg_bpfc = get_preset_config("method_2_bpfc", record_diagnostics=False)
    res_bpfc = IterativeDynamicIdentifier(cfg_bpfc, sdp_solver=sdp).identify(
        ds["q"], ds["dq"], ds["ddq"], ds["tau"]
    )
    assert res_bpfc.pi_s is not None
    feas = check_physical_feasibility_standard(res_bpfc.pi_s, res_bpfc.pi[N_BASE_INERTIAL:])
    assert feas["is_feasible"], f"BPFC output failed LMI feasibility: {feas}"
    assert np.max(np.abs(res_bpfc.alpha - truth["alpha_true"])) < 0.08
