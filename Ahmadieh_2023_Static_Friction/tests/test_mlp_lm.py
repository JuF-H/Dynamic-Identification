"""Unit tests for Stage 2 LM-MLPNN static friction model:
- Exact parameter count & forward pass with TanSig (tanh) activation;
- Analytical Jacobian accuracy against finite differences;
- Monotonic decrease of LM cost function and nonlinear function approximation;
- Compatibility with pyrenn backend.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage2_mlp_friction import (
    HAS_PYRENN,
    OPTIMAL_ARCHITECTURE,
    _forward_and_jacobian,
    _forward_only_sse,
    train_mlp_lm,
)


def test_mlp_4_20_20_10_1_parameter_count_and_analytical_jacobian() -> None:
    rng = np.random.default_rng(55)
    arch = OPTIMAL_ARCHITECTURE  # (4, 20, 20, 10, 1)
    expected_params = (4 * 20 + 20) + (20 * 20 + 20) + (20 * 10 + 10) + (10 * 1 + 1)
    assert expected_params == 741

    X_norm = rng.uniform(-1.0, 1.0, size=(12, 4))
    y_norm = rng.uniform(-1.0, 1.0, size=(12,))
    flat_w = rng.normal(0.0, 0.25, size=expected_params)

    e, sse, J = _forward_and_jacobian(X_norm, y_norm, flat_w, arch)
    assert J.shape == (12, 741)
    np.testing.assert_allclose(sse, _forward_only_sse(X_norm, y_norm, flat_w, arch), atol=1e-12)

    # Verify analytical Jacobian gradient 2 * J^T e against central finite differences of SSE
    grad_analytic = 2.0 * (J.T @ e)
    eps = 1e-6
    for idx in [0, 17, 103, 412, 730, 740]:
        dw = np.zeros_like(flat_w)
        dw[idx] = eps
        fd_grad = (
            _forward_only_sse(X_norm, y_norm, flat_w + dw, arch)
            - _forward_only_sse(X_norm, y_norm, flat_w - dw, arch)
        ) / (2.0 * eps)
        np.testing.assert_allclose(grad_analytic[idx], fd_grad, rtol=1e-5, atol=1e-6)


def test_lm_monotonic_convergence_on_nonlinear_coupled_friction() -> None:
    rng = np.random.default_rng(77)
    X = rng.uniform(-2.0, 2.0, size=(240, 4))
    # Smooth multi-joint coupled static friction target
    y = 0.45 * np.tanh(0.8 * X[:, 0] - 0.6 * X[:, 1]) + 0.25 * np.sin(X[:, 2] + X[:, 3])

    mdl = train_mlp_lm(
        X_train=X[:180],
        y_train=y[:180],
        layer_sizes=(4, 12, 8, 1),
        epochs=150,
        seed=42,
    )
    assert len(mdl.loss_history) > 5
    # LM guarantees strictly non-increasing error history at every accepted iteration
    diffs = np.diff(mdl.loss_history)
    assert np.all(diffs <= 1e-12)

    pred_test = mdl.predict(X[180:])
    test_rmse = float(np.sqrt(np.mean((y[180:] - pred_test) ** 2)))
    assert test_rmse < 0.015


def test_pyrenn_backend_integration() -> None:
    if not HAS_PYRENN:
        return
    rng = np.random.default_rng(101)
    X = rng.uniform(-1.5, 1.5, size=(80, 4))
    y = 0.3 * np.sin(X[:, 0] + X[:, 1]) - 0.2 * np.cos(X[:, 2] - X[:, 3])
    mdl = train_mlp_lm(
        X_train=X,
        y_train=y,
        layer_sizes=(4, 8, 1),
        epochs=30,
        seed=42,
        use_pyrenn_backend=True,
    )
    preds = mdl.predict(X)
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    assert rmse < 0.05
