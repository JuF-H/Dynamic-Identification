"""Unit tests for LMI physical feasibility equivalence (BPFC == single-step Eq. 23) and CSV I/O."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.dataset_io import (
    build_physically_consistent_ground_truth,
    load_csv_dataset,
    save_raw_1khz_csv_template,
)
from src.dynamics_regressor import N_BASE_TOTAL, check_physical_feasibility_standard
from src.lmi_sdp_solver import PhysicalFeasibilitySDPSolver


def test_bpfc_matches_direct_sdp_eq23_identically() -> None:
    """Prove numerically that BPFC on LS solution pi_hat equals solving Eq. (23) directly."""
    rng = np.random.default_rng(321)
    Y_hash = rng.normal(0.0, 1.0, size=(300, N_BASE_TOTAL))
    # Perturb ground-truth base parameters so unconstrained LS violates at least one LMI constraint
    truth = build_physically_consistent_ground_truth()
    pi_unphys = truth["pi_true"].copy()
    pi_unphys[25] = -0.5  # ZZ6 < 0 -> physically impossible!
    pi_unphys[47] = -0.2  # Fc2 < 0 -> physically impossible!
    T_hash = Y_hash @ pi_unphys + rng.normal(0.0, 0.05, size=300)

    sdp = PhysicalFeasibilitySDPSolver(eps_feas=1e-5)
    sol_direct = sdp.solve(Y_hash, T_hash)

    R_qr, z_qr = sdp.qr_compress(Y_hash, T_hash)
    pi_ls = np.linalg.solve(R_qr, z_qr)
    sol_bpfc = sdp.solve_bpfc(pi_ls, R_qr)

    assert np.allclose(sol_direct["pi"], sol_bpfc["pi"], atol=1e-5)
    feas = check_physical_feasibility_standard(sol_bpfc["pi_s"], sol_bpfc["pi_f"], tol=0.0)
    assert feas["is_feasible"]


def test_raw_1khz_csv_roundtrip(tmp_path: Path) -> None:
    """Verify external 1 kHz hardware CSV loader converts motor currents and downsamples to 100 Hz."""
    t_1khz = np.arange(2000, dtype=np.float64) * 0.001
    q_1khz = np.sin(2.0 * np.pi * 0.2 * t_1khz)[:, None] * np.ones((1, 6))
    tau_1khz = np.cos(2.0 * np.pi * 0.2 * t_1khz)[:, None] * np.array([10.0, 8.0, 5.0, 2.0, 1.0, 0.5])

    csv_file = save_raw_1khz_csv_template(t_1khz, q_1khz, tau_1khz, tmp_path / "hw_1khz.csv")
    loaded = load_csv_dataset(csv_file, is_raw_1khz=True)
    assert loaded["q"].shape == (200, 6)
    assert loaded["tau"].shape == (200, 6)
    assert np.allclose(loaded["tau"], tau_1khz[::10], atol=1e-4)
