"""Unit tests for 5 Hz Butterworth filtering, numerical differentiation, and 10x3 / 10x2 front-padded sliding windows."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    build_sliding_windows_single_joint,
    butterworth_lowpass_filter,
    compute_first_order_numerical_acceleration,
)


def test_butterworth_filter_and_first_order_diff() -> None:
    dt = 0.001
    t = np.arange(0.0, 4.0, dt)
    clean_vel = np.sin(2.0 * np.pi * 0.5 * t)  # 0.5 Hz signal
    high_freq_noise = 0.8 * np.sin(2.0 * np.pi * 60.0 * t)  # 60 Hz noise

    filtered = butterworth_lowpass_filter(clean_vel + high_freq_noise, cutoff_hz=5.0, fs_hz=1000.0, order=3)
    # Trim edges and assert 60 Hz noise is heavily suppressed (> 40 dB)
    mid = slice(200, 3800)
    assert np.max(np.abs(filtered[mid] - clean_vel[mid])) < 0.02

    ddq = compute_first_order_numerical_acceleration(clean_vel, dt=dt)
    ddq_true = 2.0 * np.pi * 0.5 * np.cos(2.0 * np.pi * 0.5 * t)
    assert np.max(np.abs(ddq[10:] - ddq_true[10:])) < 0.01


def test_sliding_window_10x3_and_10x2_front_zero_padding_and_mean_target() -> None:
    n = 25
    q = np.arange(1, n + 1, dtype=np.float64)
    dq = q * 10.0
    ddq = q * 100.0
    res = np.arange(1, n + 1, dtype=np.float64) * 2.0

    # 1. Test 10x3x1 (CNNSPD, Fig. 2)
    X3, y3 = build_sliding_windows_single_joint(q, dq, ddq, residual_j=res, window_size=10, include_acc=True)
    assert X3.shape == (n, 1, 10, 3)
    assert y3 is not None and y3.shape == (n, 1)

    # Window 0 (t=1): first 9 rows must be zeros, 10th row is [q_1, dq_1, ddq_1]
    np.testing.assert_allclose(X3[0, 0, :9, :], 0.0)
    np.testing.assert_allclose(X3[0, 0, 9, :], [1.0, 10.0, 100.0])
    np.testing.assert_allclose(y3[0, 0], 2.0 / 10.0)

    # Window 1 (t=2): first 8 rows zeros, rows 8..9 are samples 1..2
    np.testing.assert_allclose(X3[1, 0, :8, :], 0.0)
    np.testing.assert_allclose(X3[1, 0, 8, :], [1.0, 10.0, 100.0])
    np.testing.assert_allclose(X3[1, 0, 9, :], [2.0, 20.0, 200.0])
    np.testing.assert_allclose(y3[1, 0], (2.0 + 4.0) / 10.0)

    # Window 9 (t=10): zero padding completely shifted out; contains samples 1..10
    expected_w9 = np.column_stack([q[:10], dq[:10], ddq[:10]])
    np.testing.assert_allclose(X3[9, 0, :, :], expected_w9)
    np.testing.assert_allclose(y3[9, 0], np.mean(res[:10]))

    # Last window (t=N): contains samples N-9..N
    expected_last = np.column_stack([q[-10:], dq[-10:], ddq[-10:]])
    np.testing.assert_allclose(X3[-1, 0, :, :], expected_last)
    np.testing.assert_allclose(y3[-1, 0], np.mean(res[-10:]))

    # 2. Test 10x2x1 (CNNSPDa without angular acceleration, Fig. 7)
    X2, y2 = build_sliding_windows_single_joint(q, dq, ddq_j=None, residual_j=res, window_size=10, include_acc=False)
    assert X2.shape == (n, 1, 10, 2)
    assert y2 is not None and y2.shape == (n, 1)
    np.testing.assert_allclose(X2[0, 0, :9, :], 0.0)
    np.testing.assert_allclose(X2[0, 0, 9, :], [1.0, 10.0])
    np.testing.assert_allclose(X2[9, 0, :, :], np.column_stack([q[:10], dq[:10]]))
    np.testing.assert_allclose(y2, y3)
