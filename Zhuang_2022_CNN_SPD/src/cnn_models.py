"""PyTorch CNN non-parametric error compensators: CNNSPD (Fig. 1) and CNNSPDa (Fig. 7)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn

from .preprocessing import build_sliding_windows_single_joint


class SingleJointCNN(nn.Module):
    """Lightweight CNN architecture from Figure 1 (CNNSPD, 10x3x1) and Figure 7 (CNNSPDa, 10x2x1).

    Topology with angular acceleration (include_acc=True, Fig. 1):
        Input:  (B, 1, 10, 3)   [paper: 10 x 3 x 1]
        Conv1:  20 kernels of 3x2 + ReLU + BatchNorm2d -> (B, 20, 8, 2)  [paper: 8 x 2 x 20]
        Conv2:  30 kernels of 4x1 + ReLU + BatchNorm2d -> (B, 30, 5, 2)  [paper: 5 x 2 x 30]
        Conv3:  40 kernels of 5x2 + ReLU + BatchNorm2d -> (B, 40, 1, 1)  [paper: 1 x 1 x 40]
        Flat:   (B, 40)
        FC1:    40 -> 5 + ReLU
        FC2:    5  -> 10 + ReLU
        Drop:   Dropout(p=0.3)
        FC3:    10 -> 1

    Topology without angular acceleration (include_acc=False, Fig. 7):
        Input:  (B, 1, 10, 2)   [paper: 10 x 2 x 1]
        Conv1:  20 kernels of 5x1 + ReLU + BatchNorm2d -> (B, 20, 6, 2)  [paper: 6 x 2 x 20]
        Conv2:  30 kernels of 3x1 + ReLU + BatchNorm2d -> (B, 30, 4, 2)  [paper: 4 x 2 x 30]
        Conv3:  40 kernels of 4x2 + ReLU + BatchNorm2d -> (B, 40, 1, 1)  [paper: 1 x 1 x 40]
        Flat + FC1(5) + FC2(10) + Dropout(0.3) + FC3(1) identical to Fig. 1.
    """

    def __init__(self, include_acc: bool = True, dropout_rate: float = 0.3) -> None:
        super().__init__()
        self.include_acc = include_acc
        self.n_features = 3 if include_acc else 2

        if include_acc:
            k1, k2, k3 = (3, 2), (4, 1), (5, 2)
        else:
            k1, k2, k3 = (5, 1), (3, 1), (4, 2)

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 20, kernel_size=k1, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm2d(20),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(20, 30, kernel_size=k2, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm2d(30),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(30, 40, kernel_size=k3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm2d(40),
        )

        self.fc1 = nn.Sequential(
            nn.Linear(40, 5),
            nn.ReLU(),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(5, 10),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc3 = nn.Linear(10, 1)
        self._init_weights()

        # Normalization buffers fitted purely on training set (default identity so raw forward tests work)
        self.register_buffer("x_scale", torch.ones(1, 1, 1, self.n_features, dtype=torch.float32))
        self.register_buffer("y_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("y_std", torch.ones(1, dtype=torch.float32))

    def _init_weights(self) -> None:
        """Initialize conv/FC weights cleanly so the narrow 5-unit FC1 ReLU bottleneck avoids dead neurons."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.05)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def set_normalization(
        self,
        x_scale: np.ndarray,
        y_mean: float,
        y_std: float,
    ) -> None:
        """Store feature and target scaling factors (keeps 0.0 zero-padding invariant via scale-only X)."""
        scale_arr = np.maximum(np.asarray(x_scale, dtype=np.float32).reshape(1, 1, 1, self.n_features), 1e-6)
        self.x_scale.copy_(torch.from_numpy(scale_arr))
        self.y_mean.fill_(float(y_mean))
        self.y_std.fill_(max(float(y_std), 1e-6))

    def forward_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Forward pass expecting normalized input tensor (B, 1, 10, W), returning normalized target (B, 1)."""
        h1 = self.conv1(x_norm)
        h2 = self.conv2(h1)
        h3 = self.conv3(h2)
        flat = h3.view(h3.size(0), -1)  # (B, 40)
        f1 = self.fc1(flat)
        f2 = self.fc2(f1)
        f2_drop = self.dropout(f2)
        out = self.fc3(f2_drop)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """End-to-end physical-unit forward pass: raw window (B, 1, 10, W) -> torque residual (B, 1) in Nm."""
        if x.ndim == 4 and x.shape[1] == 10 and x.shape[3] == 1:
            # Also accept paper's HWC layout (B, 10, W, 1) seamlessly
            x = x.permute(0, 3, 1, 2).contiguous()
        x_norm = x / self.x_scale
        out_norm = self.forward_normalized(x_norm)
        return out_norm * self.y_std + self.y_mean

    def forward_with_intermediates(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Inspect intermediate tensor shapes across all layers (used for architecture unit verification)."""
        if x.ndim == 4 and x.shape[1] == 10 and x.shape[3] == 1:
            x = x.permute(0, 3, 1, 2).contiguous()
        x_norm = x / self.x_scale
        h1 = self.conv1(x_norm)
        h2 = self.conv2(h1)
        h3 = self.conv3(h2)
        flat = h3.view(h3.size(0), -1)
        f1 = self.fc1(flat)
        f2 = self.fc2(f1)
        drop = self.dropout(f2)
        out_norm = self.fc3(drop)
        out = out_norm * self.y_std + self.y_mean
        return {
            "input": x,
            "conv1": h1,
            "conv2": h2,
            "conv3": h3,
            "flatten": flat,
            "fc1": f1,
            "fc2": f2,
            "dropout": drop,
            "output": out,
        }


@dataclass
class CNNTrainingConfig:
    """Hyperparameters aligned with Zhuang et al. (2022) p. 3690."""

    lr: float = 0.005  # Initial learning rate = 0.005 (p. 3690)
    epochs: int = 12  # Strictly < 200 (p. 3690, p. 3694)
    batch_size: int = 512
    dropout_rate: float = 0.3  # Around 0.3 (p. 3690)
    weight_decay: float = 1e-5
    normalize_target: bool = True
    seed: int = 42


def train_single_joint_cnn(
    q_j: np.ndarray,
    dq_j: np.ndarray,
    ddq_j: np.ndarray | None,
    residual_j: np.ndarray,
    include_acc: bool = True,
    config: CNNTrainingConfig | None = None,
    device: str = "cpu",
) -> tuple[SingleJointCNN, list[float]]:
    """Train an independent CNN compensator for one robot joint using fast contiguous tensor slicing."""
    if config is None:
        config = CNNTrainingConfig()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(config.seed)

    X_win, y_win = build_sliding_windows_single_joint(
        q_j=q_j,
        dq_j=dq_j,
        ddq_j=ddq_j,
        residual_j=residual_j,
        window_size=10,
        include_acc=include_acc,
    )
    assert y_win is not None

    # Compute RMS feature scale on non-padded raw signals so zero-padding stays 0.0
    if include_acc:
        assert ddq_j is not None
        raw_cols = np.column_stack([q_j, dq_j, ddq_j])
    else:
        raw_cols = np.column_stack([q_j, dq_j])
    x_scale = np.std(raw_cols, axis=0)
    x_scale = np.where(x_scale < 1e-6, 1.0, x_scale)

    if config.normalize_target:
        y_mean = float(np.mean(y_win))
        y_std = float(np.std(y_win))
        if y_std < 1e-6:
            y_std = 1.0
    else:
        # Direct physical Nm output without target rescaling (as in Fig. 1 raw torque error regression)
        y_mean = 0.0
        y_std = 1.0

    model = SingleJointCNN(include_acc=include_acc, dropout_rate=config.dropout_rate).to(device)
    model.set_normalization(x_scale=x_scale, y_mean=y_mean, y_std=y_std)

    X_norm_np = (X_win / x_scale.reshape(1, 1, 1, -1)).astype(np.float32)
    y_norm_np = ((y_win - y_mean) / y_std).astype(np.float32)

    X_t = torch.from_numpy(X_norm_np).to(device)
    y_t = torch.from_numpy(y_norm_np).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(config.epochs, 1),
        eta_min=config.lr * 0.1,
    )
    criterion = nn.MSELoss()

    n_samples = X_t.shape[0]
    bs = min(config.batch_size, n_samples)
    loss_history: list[float] = []

    model.train()
    for _ in range(config.epochs):
        perm = torch.randperm(n_samples, generator=gen, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, bs):
            idx = perm[start : start + bs]
            # BatchNorm2d requires batch size > 1 during training
            if idx.numel() < 2:
                continue
            xb = X_t[idx]
            yb = y_t[idx]

            optimizer.zero_grad(set_to_none=True)
            pred_norm = model.forward_normalized(xb)
            loss = criterion(pred_norm, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        loss_history.append(epoch_loss / max(n_batches, 1))

    model.eval()
    return model, loss_history


def predict_single_joint_cnn(
    model: SingleJointCNN,
    q_j: np.ndarray,
    dq_j: np.ndarray,
    ddq_j: np.ndarray | None = None,
    batch_size: int = 4096,
    device: str = "cpu",
) -> np.ndarray:
    """Predict non-parametric torque compensation tau_CNN,j for a trajectory of length N."""
    X_win, _ = build_sliding_windows_single_joint(
        q_j=q_j,
        dq_j=dq_j,
        ddq_j=ddq_j,
        residual_j=None,
        window_size=10,
        include_acc=model.include_acc,
    )
    model.eval()
    n_samples = X_win.shape[0]
    preds = np.empty(n_samples, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = torch.from_numpy(X_win[start:end]).to(device)
            out = model(xb).squeeze(-1).cpu().numpy()
            preds[start:end] = out

    return preds


@dataclass
class MultiJointCNNCompensator:
    """6 independent joint CNN compensators implementing tau = tau_RBD + tau_CNN (Eq. 19)."""

    models: list[SingleJointCNN] = field(default_factory=list)
    include_acc: bool = True
    remove_rbd_friction: bool = False  # True for CNNSPDf (Eq. 24), False for CNNSPD / CNNSPDa
    loss_histories: list[list[float]] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        tau_act: np.ndarray,
        tau_rbd_full: np.ndarray,
        rbd_friction: np.ndarray | None = None,
        include_acc: bool = True,
        remove_rbd_friction: bool = False,
        config: CNNTrainingConfig | None = None,
        device: str = "cpu",
    ) -> "MultiJointCNNCompensator":
        """Train 6 independent joint CNN models for CNNSPD, CNNSPDa, or CNNSPDf."""
        if config is None:
            config = CNNTrainingConfig()

        if remove_rbd_friction:
            if rbd_friction is None:
                raise ValueError("rbd_friction must be supplied for CNNSPDf (Eq. 24).")
            # Eq. (24): e_tilde = tau_act - tau_RBD + F(dq)
            target_residuals = tau_act - tau_rbd_full + rbd_friction
        else:
            # Eq. (21): e = tau_act - tau_RBD
            target_residuals = tau_act - tau_rbd_full

        if device == "cpu":
            torch.set_num_threads(2)

        models: list[SingleJointCNN] = []
        histories: list[list[float]] = []

        for j in range(6):
            # When remove_rbd_friction=True (CNNSPDf), use direct physical Nm target scale (normalize_target=False)
            # so the exact same lightweight CNN capacity & lr=0.005 is tested against large unmodeled friction + error.
            norm_y = config.normalize_target and (not remove_rbd_friction)
            joint_cfg = CNNTrainingConfig(
                lr=config.lr,
                epochs=config.epochs,
                batch_size=config.batch_size,
                dropout_rate=config.dropout_rate,
                weight_decay=config.weight_decay,
                normalize_target=norm_y,
                seed=config.seed + j,
            )
            m_j, hist_j = train_single_joint_cnn(
                q_j=q[:, j],
                dq_j=dq[:, j],
                ddq_j=ddq[:, j] if include_acc else None,
                residual_j=target_residuals[:, j],
                include_acc=include_acc,
                config=joint_cfg,
                device=device,
            )
            models.append(m_j)
            histories.append(hist_j)
            if q.shape[0] >= 5000:
                print(f"    - Joint {j+1}/6 trained (final norm MSE = {hist_j[-1]:.4f})", flush=True)

        return cls(
            models=models,
            include_acc=include_acc,
            remove_rbd_friction=remove_rbd_friction,
            loss_histories=histories,
        )

    def predict_compensation(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray | None = None,
        device: str = "cpu",
    ) -> np.ndarray:
        """Predict (N, 6) non-parametric torque compensation tau_CNN."""
        n = q.shape[0]
        tau_cnn = np.zeros((n, 6), dtype=np.float64)
        for j in range(6):
            tau_cnn[:, j] = predict_single_joint_cnn(
                self.models[j],
                q_j=q[:, j],
                dq_j=dq[:, j],
                ddq_j=ddq[:, j] if (self.include_acc and ddq is not None) else None,
                device=device,
            )
        return tau_cnn

    def predict_total_torque(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        tau_rbd_full: np.ndarray,
        rbd_friction: np.ndarray | None = None,
        device: str = "cpu",
    ) -> np.ndarray:
        """Compute semi-parametric total torque tau = tau_parametric + tau_CNN (Eq. 19 / Eq. 24)."""
        tau_cnn = self.predict_compensation(q, dq, ddq, device=device)
        if self.remove_rbd_friction:
            if rbd_friction is None:
                raise ValueError("rbd_friction is required to evaluate CNNSPDf total torque.")
            return (tau_rbd_full - rbd_friction) + tau_cnn
        return tau_rbd_full + tau_cnn
