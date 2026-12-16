"""Unit tests for rotational history encoding r (reversal reset, deadband hold, +/-10 deg clamping, vectorized equivalence)."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    build_full_feature_matrix,
    compute_rotational_history_encoding,
    select_ablation_features,
)


def _reference_sequential_r(q: np.ndarray, clip_deg: float = 10.0, deadband_rad: float = 1e-5) -> np.ndarray:
    """Explicit step-by-step state machine reference implementation for cross-checking."""
    n_steps, n_joints = q.shape
    r_max = np.deg2rad(clip_deg)
    r = np.zeros_like(q)
    for j in range(n_joints):
        d = 0.0
        q_rev = q[0, j]
        for t in range(1, n_steps):
            dq = q[t, j] - q[t - 1, j]
            if abs(dq) > deadband_rad:
                s = 1.0 if dq > 0 else -1.0
                if d != 0.0 and s != d:
                    q_rev = q[t - 1, j]
                d = s
            r[t, j] = np.clip(q[t, j] - q_rev, -r_max, r_max)
    return r


def test_reversal_reset_and_clamping_boundaries():
    # Angles in degrees for Joint 1, replicated across 7 joints
    deg_trace = np.array([0.0, 4.0, 9.0, 14.0, 14.0, 12.0, 6.0, 1.0, 3.5], dtype=np.float64)
    q = np.deg2rad(np.tile(deg_trace[:, None], (1, 7)))

    r_deg = compute_rotational_history_encoding(q, clip_deg=10.0, deadband_rad=1e-5, output_degrees=True)

    # Expected:
    # 0 -> +4 -> +9 -> +14 (clamped to +10) -> +14 (paused, stays +10)
    # -> 12 (reversal from 14: 12-14 = -2) -> 6 (6-14 = -8) -> 1 (1-14 = -13 -> clamped to -10)
    # -> 3.5 (reversal from 1: 3.5-1 = +2.5)
    expected = np.array([0.0, 4.0, 9.0, 10.0, 10.0, -2.0, -8.0, -10.0, 2.5], dtype=np.float64)
    for j in range(7):
        np.testing.assert_allclose(r_deg[:, j], expected, atol=1e-10)


def test_vectorized_matches_sequential_reference():
    rng = np.random.default_rng(42)
    # Random walk with reversals and stationary intervals
    steps = rng.choice([-0.03, -0.008, 0.0, 0.008, 0.03], size=(1500, 7))
    q = np.cumsum(steps, axis=0)

    r_vec = compute_rotational_history_encoding(q, clip_deg=10.0, deadband_rad=1e-5, output_degrees=False)
    r_ref = _reference_sequential_r(q, clip_deg=10.0, deadband_rad=1e-5)

    np.testing.assert_allclose(r_vec, r_ref, atol=1e-14)
    assert np.all(np.abs(np.rad2deg(r_vec)) <= 10.0 + 1e-12)


def test_feature_ablation_dimensions():
    n = 20
    q = np.ones((n, 7))
    dq = 2 * np.ones((n, 7))
    ddq = 3 * np.ones((n, 7))
    r = 4 * np.ones((n, 7))
    tau_rbd = 5 * np.ones((n, 7))

    x35 = build_full_feature_matrix(q, dq, ddq, r, tau_rbd)
    assert x35.shape == (n, 35)
    assert select_ablation_features(x35, "standalone").shape == (n, 21)
    assert select_ablation_features(x35, "with_r").shape == (n, 28)
    assert select_ablation_features(x35, "with_rbd").shape == (n, 28)
    assert select_ablation_features(x35, "with_rbd_r").shape == (n, 35)
    np.testing.assert_allclose(select_ablation_features(x35, "with_rbd")[:, 21:], 5.0)
