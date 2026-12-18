"""
Unit tests for I-SSGPR Rank-1 Cholesky incremental update numerical accuracy,
ComRSIH compensation limit criterion under abnormal disturbances, and CSV loader.
"""

from __future__ import annotations
import sys
import tempfile
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import load_csv_trajectory
from src.issgpr_compensator import IncrementalSSGPR, apply_compensation_limit, run_comrsih_online


class TestISSGPRAndComRSIH(unittest.TestCase):
    def test_rank1_cholesky_matches_exact_batch_posterior(self) -> None:
        rng = np.random.default_rng(555)
        d_in, D, N = 18, 40, 120
        sigma_f, sigma_n = 4.5, 0.6

        model = IncrementalSSGPR(
            input_dim=d_in,
            num_features=D,
            sigma_f=sigma_f,
            sigma_n=sigma_n,
            length_scales=1.2,
            seed=555,
        )

        X = rng.normal(size=(N, d_in))
        y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 3]) + rng.normal(0.0, 0.1, size=N)

        Phi = np.vstack([model.transform(X[k]) for k in range(N)])  # (N, 2D)
        for k in range(N):
            model.update(X[k], float(y[k]))

        # Exact batch normal equation matrix A = Phi^T Phi + sigma_n^2 I
        A_exact = Phi.T @ Phi + (sigma_n**2) * np.eye(2 * D)
        w_exact = np.linalg.solve(A_exact, Phi.T @ y)

        np.testing.assert_allclose(model.R.T @ model.R, A_exact, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(model.w, w_exact, atol=1e-10, rtol=1e-10)

        x_test = rng.normal(size=d_in)
        pred_inc = model.predict(x_test)
        pred_exact = float(np.dot(w_exact, model.transform(x_test)))
        self.assertAlmostEqual(pred_inc, pred_exact, places=10)

    def test_comrsih_limit_criterion_clamps_extreme_disturbance(self) -> None:
        self.assertAlmostEqual(apply_compensation_limit(1.5, 2.8), 1.5)
        self.assertAlmostEqual(apply_compensation_limit(19.0, 2.8), 2.8)
        self.assertAlmostEqual(apply_compensation_limit(-25.0, 2.8), -2.8)

        rng = np.random.default_rng(88)
        N, n_dof, n_b = 150, 6, 12
        W_seq = rng.normal(size=(N, n_dof, n_b))
        beta = rng.normal(size=n_b)
        q = rng.normal(size=(N, n_dof))
        dq = rng.normal(size=(N, n_dof))
        ddq = rng.normal(size=(N, n_dof))
        tau_model = np.einsum("njb,b->nj", W_seq, beta)
        tau_meas = tau_model + 0.3 * np.sin(q)
        # Inject massive 500 Nm fault spike at k = 60..65
        tau_meas[60:66, :] += 500.0

        sigma_e = np.full(n_dof, 0.40)
        lam = 7.5
        res = run_comrsih_online(
            W_seq, q, dq, ddq, tau_meas, beta, sigma_e, lambda_factors=lam, num_features=30
        )
        max_bound = lam * 0.40  # 3.0 Nm
        self.assertLessEqual(float(np.max(np.abs(res.delta_tau_limited))), max_bound + 1e-12)
        np.testing.assert_allclose(
            res.tau_compensated - res.tau_model, res.delta_tau_limited, atol=1e-12
        )

    def test_external_csv_loader_roundtrip(self) -> None:
        t = np.linspace(0.0, 0.20, 201)
        q = np.column_stack([0.2 * np.sin(2.0 * np.pi * t + 0.1 * i) for i in range(6)])
        tau = np.column_stack([5.0 * np.cos(2.0 * np.pi * t + 0.2 * i) for i in range(6)])

        header = ",".join(["time"] + [f"q{i}" for i in range(1, 7)] + [f"tau{i}" for i in range(1, 7)])
        data = np.column_stack([t, q, tau])

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "sample_val.csv"
            np.savetxt(csv_file, data, delimiter=",", header=header, comments="")
            grp = load_csv_trajectory(csv_file, n_dof=6, is_training=False)
            self.assertEqual(grp.q_recon.shape, (201, 6))
            self.assertEqual(grp.dq_recon.shape, (201, 6))
            self.assertEqual(grp.tau_used.shape, (201, 6))


if __name__ == "__main__":
    unittest.main()
