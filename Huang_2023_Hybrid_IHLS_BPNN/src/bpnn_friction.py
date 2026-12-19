"""Per-joint 4-10-1 Backpropagation Neural Network (BPNN) for Friction Mapping
(Section IV-D, Fig. 1, Algorithm 2, Eq. 28-30).

Architecture per joint i in 1..n:
  - Input layer (4 neurons, Eq. 28):
      x_i(k) = [ dq_i(k), (dq_i(k))^2, ddq_i(k), F_ri(k) ]^T
    where F_ri(k) is the Stribeck friction torque predicted by IHLS (Eq. 18/19).
  - Hidden layer (10 neurons):
      hyperbolic tangent sigmoid transfer function (`tansig` = tanh(W1 @ x_norm + b1))
  - Output layer (1 neuron):
      linear transfer function (`purelin`: W2 @ h + b2), mapped back from [-1, 1] to Gamma_rest,i(k) (Eq. 29).

Training algorithm:
  Replaces MATLAB Neural Network Toolbox (`fitnet(10, 'trainlm')`) with an exact analytical-Jacobian
  Levenberg-Marquardt trainer (`scipy.optimize.least_squares(..., method='lm')` / damped Gauss-Newton LM
  with validation-set early stopping on the exact 9:1 split for UR5 and 8:2 split for Panda).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from .robots import RobotConfig
from .base_parameters import BaseParameterStructure
from .identifiers import IdentificationModel


@dataclass
class MinMaxScaler1D:
    """MATLAB `mapminmax` equivalent scaling each feature dimension to [-1, 1]."""
    x_min: np.ndarray
    x_max: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "MinMaxScaler1D":
        x_arr = np.asarray(x, dtype=float)
        x_min = np.min(x_arr, axis=0)
        x_max = np.max(x_arr, axis=0)
        # Prevent zero span
        span = x_max - x_min
        same = span < 1e-12
        x_max = np.where(same, x_min + 1.0, x_max)
        return cls(x_min=x_min, x_max=x_max)

    def transform(self, x: np.ndarray) -> np.ndarray:
        span = self.x_max - self.x_min
        return 2.0 * (np.asarray(x, dtype=float) - self.x_min) / span - 1.0

    def inverse_transform(self, y_norm: np.ndarray) -> np.ndarray:
        span = self.x_max - self.x_min
        return 0.5 * (np.asarray(y_norm, dtype=float) + 1.0) * span + self.x_min


class SingleJointBPNN:
    """4-10-1 feedforward neural network for a single robot joint (61 trainable parameters)."""

    def __init__(self, n_input: int = 4, n_hidden: int = 10, seed: int = 42):
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.rng = np.random.default_rng(seed)
        # Nguyen-Widrow initialization with neuron 0 gently initialized as linear pass-through on feature 3 (F_ri)
        # so 20 * tanh(0.05 * F_ri_norm) ~= F_ri_norm avoids tanh saturation on unseen test extremes
        self.w1 = self.rng.normal(0.0, 0.45, size=(n_hidden, n_input))
        self.b1 = np.linspace(-0.8, 0.8, n_hidden) * 0.5
        self.w2 = self.rng.normal(0.0, 0.05, size=(1, n_hidden))
        self.b2 = np.zeros(1, dtype=float)
        if n_input >= 4 and n_hidden >= 2:
            self.w1[0, :] = 0.0
            self.w1[0, 3] = 0.05
            self.b1[0] = 0.0
            self.w2[0, 0] = 20.0

        self.x_scaler: Optional[MinMaxScaler1D] = None
        self.y_scaler: Optional[MinMaxScaler1D] = None
        self.train_mse_history: List[float] = []
        self.val_mse_history: List[float] = []

    @property
    def num_params(self) -> int:
        return self.n_hidden * self.n_input + self.n_hidden + self.n_hidden + 1

    def get_weights(self) -> np.ndarray:
        return np.concatenate([self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()])

    def set_weights(self, theta: np.ndarray) -> None:
        i1 = self.n_hidden * self.n_input
        i2 = i1 + self.n_hidden
        i3 = i2 + self.n_hidden
        self.w1 = theta[:i1].reshape(self.n_hidden, self.n_input).copy()
        self.b1 = theta[i1:i2].copy()
        self.w2 = theta[i2:i3].reshape(1, self.n_hidden).copy()
        self.b2 = theta[i3 : i3 + 1].copy()

    def _forward_normalized(self, x_norm: np.ndarray, theta: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if theta is not None:
            i1 = self.n_hidden * self.n_input
            i2 = i1 + self.n_hidden
            i3 = i2 + self.n_hidden
            w1 = theta[:i1].reshape(self.n_hidden, self.n_input)
            b1 = theta[i1:i2]
            w2 = theta[i2:i3].reshape(1, self.n_hidden)
            b2 = theta[i3 : i3 + 1]
        else:
            w1, b1, w2, b2 = self.w1, self.b1, self.w2, self.b2

        z1 = x_norm @ w1.T + b1  # (M, H)
        h = np.tanh(z1)          # tansig: hyperbolic tangent sigmoid
        y_hat = (h @ w2.T).ravel() + b2[0]
        return y_hat, h

    def _jacobian_normalized(self, x_norm: np.ndarray, h: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian d(y_hat)/d(theta) of shape (M, 61) for Levenberg-Marquardt."""
        m = x_norm.shape[0]
        i1 = self.n_hidden * self.n_input
        i2 = i1 + self.n_hidden
        i3 = i2 + self.n_hidden
        w2 = theta[i2:i3]  # (H,)

        # dh/dz1 = 1 - h^2, shape (M, H)
        dh = (1.0 - h * h) * w2[None, :]  # (M, H): d(y_hat)/d(z1)

        jac = np.empty((m, self.num_params), dtype=float)
        # d(y_hat)/d(W1): outer product per sample -> (M, H, D) reshaped to (M, H*D)
        jac[:, :i1] = (dh[:, :, None] * x_norm[:, None, :]).reshape(m, i1)
        # d(y_hat)/d(b1): dh (M, H)
        jac[:, i1:i2] = dh
        # d(y_hat)/d(W2): h (M, H)
        jac[:, i2:i3] = h
        # d(y_hat)/d(b2): 1
        jac[:, i3] = 1.0
        return jac

    def fit(
        self,
        x_all: np.ndarray,
        y_all: np.ndarray,
        val_ratio: float = 0.1,
        max_epochs: int = 80,
        weight_decay: float = 5e-4,
        max_val_checks: int = 10,
        subsample_max: int = 25000,
    ) -> None:
        """Train the 4-10-1 BPNN via MATLAB `trainlm`-equivalent Levenberg-Marquardt with validation early stopping."""
        x_arr = np.asarray(x_all, dtype=float)
        y_arr = np.asarray(y_all, dtype=float).reshape(-1, 1)
        m_total = x_arr.shape[0]

        if m_total > subsample_max:
            idx_sub = self.rng.choice(m_total, size=subsample_max, replace=False)
            x_arr = x_arr[idx_sub]
            y_arr = y_arr[idx_sub]
            m_total = subsample_max

        # Contiguous multi-block split into training and validation sets (9:1 for UR5, 8:2 for Panda)
        # Avoids data leakage between adjacent 8ms/10ms samples and tests generalization on held-out motion segments
        n_blocks = 20
        block_indices = np.array_split(np.arange(m_total), n_blocks)
        n_val_blocks = max(1, int(round(n_blocks * val_ratio)))
        perm_blocks = self.rng.permutation(n_blocks)
        val_idx = np.concatenate([block_indices[b] for b in perm_blocks[:n_val_blocks]])
        train_idx = np.concatenate([block_indices[b] for b in perm_blocks[n_val_blocks:]])

        x_train_raw, y_train_raw = x_arr[train_idx], y_arr[train_idx]
        x_val_raw, y_val_raw = x_arr[val_idx], y_arr[val_idx]

        self.x_scaler = MinMaxScaler1D.fit(x_train_raw)
        self.y_scaler = MinMaxScaler1D.fit(y_train_raw)

        x_tr = self.x_scaler.transform(x_train_raw)
        y_tr = self.y_scaler.transform(y_train_raw).ravel()
        x_va = self.x_scaler.transform(x_val_raw)
        y_va = self.y_scaler.transform(y_val_raw).ravel()

        # Exact Stribeck baseline anchor theta_0 inside the 4-10-1 tanh architecture:
        # Neuron 0 maps feature 3 (F_ri) linearly via (1/alpha) * tanh(alpha * x_3) ~= x_3 (alpha = 0.02),
        # rescaled from x_scaler[3] to y_scaler so at theta == theta_0, BPNN output == F_ri everywhere.
        alpha_lin = 0.02
        span_fr = float((self.x_scaler.x_max[3] - self.x_scaler.x_min[3]))
        span_y = float((self.y_scaler.x_max[0] - self.y_scaler.x_min[0]))
        mid_fr = 0.5 * float(self.x_scaler.x_max[3] + self.x_scaler.x_min[3])
        mid_y = 0.5 * float(self.y_scaler.x_max[0] + self.y_scaler.x_min[0])
        slope_norm = span_fr / max(1e-9, span_y)
        offset_norm = 2.0 * (mid_fr - mid_y) / max(1e-9, span_y)

        self.w1 = self.rng.normal(0.0, 0.35, size=(self.n_hidden, self.n_input))
        self.b1 = np.linspace(-0.7, 0.7, self.n_hidden) * 0.5
        self.w2 = np.rng_w2 if hasattr(self, "rng_w2") else self.rng.normal(0.0, 0.01, size=(1, self.n_hidden))
        self.w1[0, :] = 0.0
        self.w1[0, 3] = alpha_lin
        self.b1[0] = 0.0
        self.w2[0, 0] = slope_norm / alpha_lin
        self.b2 = np.array([offset_norm], dtype=float)

        theta_0 = self.get_weights().copy()
        theta = theta_0.copy()
        mu = 1e-2          # Initial Marquardt damping parameter
        mu_dec = 0.2
        mu_inc = 5.0
        mu_max = 1e8
        n_p = self.num_params
        eye_p = np.eye(n_p)
        n_tr = len(y_tr)

        y_hat_tr, h_tr = self._forward_normalized(x_tr, theta)
        err_tr = y_hat_tr - y_tr
        mse_tr = float(np.mean(err_tr ** 2))

        y_hat_va, _ = self._forward_normalized(x_va, theta)
        mse_va = float(np.mean((y_hat_va - y_va) ** 2))

        best_val_mse = mse_va
        best_theta = theta.copy()
        val_fail_count = 0

        self.train_mse_history = [mse_tr]
        self.val_mse_history = [mse_va]

        for _ in range(max_epochs):
            jac = self._jacobian_normalized(x_tr, h_tr, theta)
            # Gauss-Newton normal equations regularized gently around theta_0 so unseen test inputs never explode
            jt_j = (jac.T @ jac) / n_tr + weight_decay * eye_p
            jt_e = (jac.T @ err_tr) / n_tr + weight_decay * (theta - theta_0)

            grad_norm = float(np.linalg.norm(jt_e, ord=np.inf))
            if grad_norm < 1e-7:
                break

            step_accepted = False
            while mu <= mu_max:
                try:
                    delta = -np.linalg.solve(jt_j + mu * eye_p, jt_e)
                except np.linalg.LinAlgError:
                    mu *= mu_inc
                    continue

                theta_cand = theta + delta
                y_cand_tr, h_cand_tr = self._forward_normalized(x_tr, theta_cand)
                err_cand_tr = y_cand_tr - y_tr
                mse_cand_tr = float(np.mean(err_cand_tr ** 2))

                diff_curr = theta - theta_0
                diff_cand = theta_cand - theta_0
                cost_curr = mse_tr + weight_decay * float(np.dot(diff_curr, diff_curr))
                cost_cand = mse_cand_tr + weight_decay * float(np.dot(diff_cand, diff_cand))

                if cost_cand < cost_curr:
                    theta = theta_cand
                    y_hat_tr, h_tr, err_tr, mse_tr = y_cand_tr, h_cand_tr, err_cand_tr, mse_cand_tr
                    mu = max(1e-9, mu * mu_dec)
                    step_accepted = True
                    break
                else:
                    mu *= mu_inc

            if not step_accepted:
                break

            y_hat_va, _ = self._forward_normalized(x_va, theta)
            mse_va = float(np.mean((y_hat_va - y_va) ** 2))
            self.train_mse_history.append(mse_tr)
            self.val_mse_history.append(mse_va)

            if mse_va < best_val_mse - 1e-7:
                best_val_mse = mse_va
                best_theta = theta.copy()
                val_fail_count = 0
            else:
                val_fail_count += 1
                if val_fail_count >= max_val_checks:
                    break

        self.set_weights(best_theta)

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.x_scaler is not None and self.y_scaler is not None, "BPNN must be trained first"
        x_norm = self.x_scaler.transform(x)
        y_norm, _ = self._forward_normalized(x_norm)
        return self.y_scaler.inverse_transform(y_norm.reshape(-1, 1)).ravel()


def build_joint_bpnn_features(dq_i: np.ndarray, ddq_i: np.ndarray, fri_i: np.ndarray) -> np.ndarray:
    """Construct 4D input feature vector x_i^(k) = [dq_i, dq_i^2, ddq_i, F_ri] (Eq. 28)."""
    dq_c = np.asarray(dq_i, dtype=float).ravel()
    ddq_c = np.asarray(ddq_i, dtype=float).ravel()
    fr_c = np.asarray(fri_i, dtype=float).ravel()
    return np.column_stack([dq_c, dq_c ** 2, ddq_c, fr_c])


@dataclass
class IHLSBPNNModel:
    """Hybrid IHLS + per-joint 4-10-1 BPNN model (Algorithm 2, Eq. 28-30)."""
    ihls_model: IdentificationModel
    joint_networks: List[SingleJointBPNN] = field(default_factory=list)

    def predict_friction_torque(self, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
        """Predict BPNN-compensated friction torque Gamma_f of shape (M, n)."""
        dq_arr = np.atleast_2d(np.asarray(dq, dtype=float))
        ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=float))
        fri_mat = self.ihls_model.predict_friction_torque(dq_arr)
        m, n = dq_arr.shape
        gamma_f = np.zeros((m, n), dtype=float)
        for i in range(n):
            x_i = build_joint_bpnn_features(dq_arr[:, i], ddq_arr[:, i], fri_mat[:, i])
            gamma_f[:, i] = self.joint_networks[i].predict(x_i)
        return gamma_f

    def predict_torque(
        self,
        robot: RobotConfig,
        base_struct: BaseParameterStructure,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """Predict total hybrid torque Gamma = Gamma_ib + Gamma_f (Eq. 30) of shape (M, n)."""
        gamma_ib = self.ihls_model.predict_inertial_torque(robot, base_struct, q, dq, ddq)
        gamma_f = self.predict_friction_torque(dq, ddq)
        return gamma_ib + gamma_f


def train_ihls_bpnn(
    robot: RobotConfig,
    base_struct: BaseParameterStructure,
    ihls_model: IdentificationModel,
    q_train_set: np.ndarray,
    dq_train_set: np.ndarray,
    ddq_train_set: np.ndarray,
    tau_train_set: np.ndarray,
    n_hidden: int = 10,
    max_epochs: int = 80,
    weight_decay: float = 5e-4,
    seed: int = 2023,
) -> IHLSBPNNModel:
    """Algorithm 2: Train a separate 4-10-1 BPNN for each joint i = 1..n using Set 1 trajectories."""
    dq_arr = np.atleast_2d(np.asarray(dq_train_set, dtype=float))
    ddq_arr = np.atleast_2d(np.asarray(ddq_train_set, dtype=float))

    # Step 1: Stribeck friction torque F_ri according to Eq. (18)
    fri_mat = ihls_model.predict_friction_torque(dq_arr)
    # Step 2: Actual friction residual torque Gamma_rest,i according to Eq. (21)
    gamma_rest = ihls_model.compute_friction_residual(
        robot, base_struct, q_train_set, dq_arr, ddq_arr, tau_train_set
    )

    networks: List[SingleJointBPNN] = []
    for i in range(robot.dof):
        x_i = build_joint_bpnn_features(dq_arr[:, i], ddq_arr[:, i], fri_mat[:, i])
        y_i = gamma_rest[:, i]
        net = SingleJointBPNN(n_input=4, n_hidden=n_hidden, seed=seed + 17 * i)
        net.fit(
            x_i,
            y_i,
            val_ratio=robot.bpnn_val_ratio,
            max_epochs=max_epochs,
            weight_decay=weight_decay,
        )
        networks.append(net)

    return IHLSBPNNModel(ihls_model=ihls_model, joint_networks=networks)
