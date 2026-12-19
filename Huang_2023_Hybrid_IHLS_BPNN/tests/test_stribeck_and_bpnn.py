"""Unit tests for Stribeck nonlinear friction fitting and 4-10-1 BPNN friction mapping."""

import numpy as np
from src.stribeck import evaluate_stribeck_joint, fit_stribeck_single_joint
from src.bpnn_friction import SingleJointBPNN, build_joint_bpnn_features


def test_stribeck_nonlinear_parameter_recovery():
    rng = np.random.default_rng(99)
    dq = np.concatenate([
        rng.uniform(-0.15, 0.15, size=600),
        rng.uniform(-2.0, 2.0, size=900),
    ])
    fc_true, fv_true, fd_true, gamma_true = 7.15, 6.32, -4.77, 51.9
    y_clean = evaluate_stribeck_joint(dq, fc_true, fv_true, fd_true, gamma_true)
    y_noisy = y_clean + rng.normal(0.0, 0.04, size=dq.shape)

    fc_est, fv_est, fd_est, _, gamma_est = fit_stribeck_single_joint(dq, y_noisy, include_bias=False, method="SLSQP")
    assert abs(fc_est - fc_true) < 0.15
    assert abs(fv_est - fv_true) < 0.15
    assert abs(fd_est - fd_true) < 0.20
    assert abs(gamma_est - gamma_true) / gamma_true < 0.15


def test_bpnn_4_10_1_forward_and_lm_convergence():
    rng = np.random.default_rng(123)
    m = 1500
    dq = rng.uniform(-2.0, 2.0, size=m)
    ddq = rng.uniform(-5.0, 5.0, size=m)
    fri = evaluate_stribeck_joint(dq, 4.0, 2.5, -2.2, 30.0)

    # True residual has smooth nonlinear coupling in dq^2 and ddq
    y_target = fri + 0.35 * (dq ** 2) * np.tanh(2.0 * dq) + 0.08 * ddq * np.tanh(dq) + rng.normal(0.0, 0.03, size=m)
    x_feat = build_joint_bpnn_features(dq, ddq, fri)
    assert x_feat.shape == (m, 4)

    net = SingleJointBPNN(n_input=4, n_hidden=10, seed=42)
    assert net.num_params == 61  # 4*10 + 10 + 10*1 + 1

    net.fit(x_feat, y_target, val_ratio=0.1, max_epochs=50)
    y_pred = net.predict(x_feat)

    rmse_stribeck_only = float(np.sqrt(np.mean((y_target - fri) ** 2)))
    rmse_bpnn = float(np.sqrt(np.mean((y_target - y_pred) ** 2)))

    assert rmse_bpnn < 0.35 * rmse_stribeck_only, (
        f"Expected BPNN RMSE ({rmse_bpnn:.4f}) << Stribeck-only RMSE ({rmse_stribeck_only:.4f})"
    )
