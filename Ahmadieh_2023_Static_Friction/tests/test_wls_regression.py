"""Unit tests for Stage 1 five linear regression estimators, WLS heteroscedastic
variance weights, and parameter uncertainty covariance calculation.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_linear_regression import (
    estimate_sample_variances_ols,
    fit_single_joint_regression,
    run_stage1_all_methods,
)


def test_wls_weights_and_parameter_recovery_under_heteroscedastic_noise() -> None:
    rng = np.random.default_rng(2023)
    n_poses = 120
    samples_per_pose = 10
    N = n_poses * samples_per_pose
    pose_ids = np.repeat(np.arange(n_poses), samples_per_pose)

    X_pose = rng.uniform(-1.0, 1.0, size=(n_poses, 3))
    X = np.repeat(X_pose, samples_per_pose, axis=0)
    R = np.column_stack([X, np.ones(N)])
    true_theta = np.array([-0.25, 0.40, -1.50, 0.12])

    # Half the poses have very low noise (std=0.002), half have large noise (std=0.20)
    pose_stds = np.where(np.arange(n_poses) % 2 == 0, 0.002, 0.20)
    sample_stds = np.repeat(pose_stds, samples_per_pose)
    noise = rng.normal(0.0, sample_stds)
    y = R @ true_theta + noise

    sigma2_est = estimate_sample_variances_ols(R, y, pose_ids=pose_ids)
    # Low-noise poses must receive strictly higher weights (smaller estimated variance)
    low_mask = (pose_ids % 2) == 0
    assert np.median(sigma2_est[low_mask]) < 0.05 * np.median(sigma2_est[~low_mask])

    ls_res = fit_single_joint_regression(R, y, method="LS", pose_ids=pose_ids)
    wls_res = fit_single_joint_regression(R, y, method="WLS", pose_ids=pose_ids)

    # WLS parameter estimate must be significantly closer to true_theta than unweighted LS
    err_ls = np.linalg.norm(ls_res.theta - true_theta)
    err_wls = np.linalg.norm(wls_res.theta - true_theta)
    assert err_wls < err_ls
    assert wls_res.param_std is not None
    assert wls_res.param_std.shape == true_theta.shape
    assert np.all(wls_res.param_std > 0.0)


def test_all_five_methods_execute_cleanly() -> None:
    rng = np.random.default_rng(11)
    N = 100
    positions = rng.uniform(-np.pi, np.pi, size=(N, 6))
    currents = rng.uniform(-2.0, 2.0, size=(N, 6))
    pose_ids = np.repeat(np.arange(10), 10)

    comp = run_stage1_all_methods(positions, currents, pose_ids=pose_ids, alpha=0.001, tol=1e-8)
    assert set(comp.methods) == {
        "Least Squares",
        "Ridge Regression",
        "LASSO",
        "Elastic Net",
        "WLS",
    }
    for m in comp.methods:
        assert np.isfinite(comp.mean_rmse[m])
        assert len(comp.per_method_joints[m]) == 6
