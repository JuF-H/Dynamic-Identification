"""Unit tests for trajectory constraints, zero-phase Butterworth filtering, and central difference."""

from __future__ import annotations

import numpy as np

from src.signal_processing import preprocess_periodic_motion_segment
from src.trajectory_opt import (
    TRAJ_PERIOD_SEC,
    check_trajectory_constraints,
    evaluate_fourier_trajectory,
    sample_feasible_random_beta,
)


def test_sampled_trajectory_constraints_and_zero_initial_velocity() -> None:
    """Verify generated Fourier trajectories satisfy dq(0)=0 and kinematic bounds."""
    rng = np.random.default_rng(7)
    for _ in range(10):
        beta = sample_feasible_random_beta(rng)
        chk = check_trajectory_constraints(beta)
        assert chk["is_valid"], f"Constraint violated: {chk}"

        t = np.linspace(0.0, TRAJ_PERIOD_SEC, 100, endpoint=False)
        q, dq, ddq = evaluate_fourier_trajectory(beta, t)
        assert np.allclose(dq[0], 0.0, atol=1e-12)


def test_zero_phase_butterworth_and_central_diff_accuracy() -> None:
    """Verify 6 Hz 4th-order zero-lag Butterworth + central diff preserves 0.1-0.4 Hz harmonics without lag."""
    rng = np.random.default_rng(21)
    beta = sample_feasible_random_beta(rng)

    fs = 1000.0
    pad_samples = 1000  # 1 s padding on each end
    n_period = 10000
    t_padded = np.arange(-pad_samples, n_period + pad_samples, dtype=np.float64) / fs

    q_true, dq_true, ddq_true = evaluate_fourier_trajectory(beta, t_padded)
    # Add realistic high-frequency encoder noise
    q_noisy = q_true + rng.normal(0.0, 2e-5, size=q_true.shape)
    tau_dummy = np.zeros_like(q_true)

    proc = preprocess_periodic_motion_segment(
        q_raw_1khz=q_noisy,
        tau_raw_1khz=tau_dummy,
        fs_hz=fs,
        cutoff_hz=6.0,
        butter_order=4,
        downsample_factor=10,
        pad_samples=pad_samples,
    )

    sl = slice(pad_samples, pad_samples + n_period, 10)
    assert proc["q"].shape == (1000, 6)
    # Zero phase lag means filtered & differentiated 0.1-0.4 Hz signals match exact derivatives tightly
    assert np.max(np.abs(proc["q"] - q_true[sl])) < 5e-4
    assert np.max(np.abs(proc["dq"] - dq_true[sl])) < 5e-3
    assert np.max(np.abs(proc["ddq"] - ddq_true[sl])) < 5e-2
