"""Point-to-point (1x3 -> 1x1) semi-parametric baseline compensators: GPR, SVMR, and MLP (p. 3691, p. 3694, Fig. 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch
import torch.nn as nn


class PointwiseMLP(nn.Module):
    """Classical feedforward MLP mapping 1x3 [q, dq, ddq] -> 1x1 torque residual (p. 3694).

    Hidden layer widths (5 -> 10 -> 1) match the FC head capacity of SingleJointCNN for a fair
    comparison between 10-point temporal convolution features and 1x3 instantaneous inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 5),
            nn.ReLU(),
            nn.Linear(5, 10),
            nn.ReLU(),
            nn.Linear(10, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _uniform_subsample_indices(n_total: int, max_samples: int, seed: int = 42) -> np.ndarray:
    """Select deterministic evenly-spaced + jittered indices covering the entire multi-speed trajectory."""
    if n_total <= max_samples:
        return np.arange(n_total, dtype=int)
    # Uniform stride guarantees every speed segment in F_i(t) is proportionally represented
    return np.linspace(0, n_total - 1, max_samples, dtype=int)


@dataclass
class PointwiseBaselineCompensator:
    """6-joint independent 1x3 -> 1x1 non-parametric residual compensator (GPR, SVMR, or MLP)."""

    method: str  # 'GPR', 'SVMR', or 'MLP'
    x_scalers: list[StandardScaler] = field(default_factory=list)
    y_scalers: list[StandardScaler] = field(default_factory=list)
    estimators: list[object] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        method: str,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        residual: np.ndarray,
        gpr_max_samples: int = 1200,
        svmr_max_samples: int = 6000,
        mlp_epochs: int = 60,
        mlp_batch_size: int = 1024,
        seed: int = 42,
    ) -> "PointwiseBaselineCompensator":
        """Fit 6 independent 1x3 -> 1x1 models on instantaneous residual e = tau_act - tau_RBD."""
        method_up = method.upper()
        if method_up not in ("GPR", "SVMR", "MLP"):
            raise ValueError(f"Unsupported baseline method: {method}")

        x_scalers: list[StandardScaler] = []
        y_scalers: list[StandardScaler] = []
        estimators: list[object] = []

        n_total = q.shape[0]

        for j in range(6):
            X_j = np.column_stack([q[:, j], dq[:, j], ddq[:, j]]).astype(np.float64)
            y_j = residual[:, j : j + 1].astype(np.float64)

            xs = StandardScaler().fit(X_j)
            ys = StandardScaler().fit(y_j)

            X_norm = xs.transform(X_j)
            y_norm = ys.transform(y_j).ravel()

            if method_up == "GPR":
                idx = _uniform_subsample_indices(n_total, gpr_max_samples, seed=seed + j)
                kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(
                    length_scale=[1.0, 1.0, 1.0],
                    length_scale_bounds=(5e-2, 5e1),
                ) + WhiteKernel(noise_level=0.25, noise_level_bounds=(1e-3, 5.0))
                gpr = GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=0,
                    random_state=seed + j,
                )
                gpr.fit(X_norm[idx], y_norm[idx])
                estimators.append(gpr)

            elif method_up == "SVMR":
                idx = _uniform_subsample_indices(n_total, svmr_max_samples, seed=seed + j)
                svr = SVR(kernel="rbf", C=2.0, epsilon=0.1, gamma="scale")
                svr.fit(X_norm[idx], y_norm[idx])
                estimators.append(svr)

            elif method_up == "MLP":
                torch.manual_seed(seed + j)
                mlp = PointwiseMLP()
                opt = torch.optim.Adam(mlp.parameters(), lr=0.005)
                loss_fn = nn.MSELoss()

                X_t = torch.from_numpy(X_norm.astype(np.float32))
                y_t = torch.from_numpy(y_norm.astype(np.float32)).unsqueeze(-1)
                bs = min(mlp_batch_size, n_total)

                mlp.train()
                for _ in range(mlp_epochs):
                    perm = torch.randperm(n_total)
                    for start in range(0, n_total, bs):
                        b_idx = perm[start : start + bs]
                        opt.zero_grad(set_to_none=True)
                        loss = loss_fn(mlp(X_t[b_idx]), y_t[b_idx])
                        loss.backward()
                        opt.step()
                mlp.eval()
                estimators.append(mlp)

            x_scalers.append(xs)
            y_scalers.append(ys)

        return cls(
            method=method_up,
            x_scalers=x_scalers,
            y_scalers=y_scalers,
            estimators=estimators,
        )

    def predict_compensation(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """Predict point-by-point residual compensation (N, 6)."""
        n = q.shape[0]
        pred = np.zeros((n, 6), dtype=np.float64)

        for j in range(6):
            X_j = np.column_stack([q[:, j], dq[:, j], ddq[:, j]]).astype(np.float64)
            X_norm = self.x_scalers[j].transform(X_j)
            est = self.estimators[j]

            if self.method in ("GPR", "SVMR"):
                # Predict in chunks for memory efficiency on long trajectories
                y_norm_pred = np.empty(n, dtype=np.float64)
                chunk = 8192
                for s in range(0, n, chunk):
                    e = min(s + chunk, n)
                    y_norm_pred[s:e] = est.predict(X_norm[s:e])  # type: ignore[union-attr]
            else:
                assert isinstance(est, PointwiseMLP)
                with torch.no_grad():
                    xt = torch.from_numpy(X_norm.astype(np.float32))
                    y_norm_pred = est(xt).squeeze(-1).numpy().astype(np.float64)

            pred[:, j] = self.y_scalers[j].inverse_transform(y_norm_pred.reshape(-1, 1)).ravel()

        return pred

    def predict_total_torque(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        tau_rbd: np.ndarray,
    ) -> np.ndarray:
        """Compute semi-parametric torque prediction tau = tau_RBD + tau_baseline."""
        return tau_rbd + self.predict_compensation(q, dq, ddq)
