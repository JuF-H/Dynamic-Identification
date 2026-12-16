"""Unified Hybrid Model Base Architecture F_HYB = F_RBD + F_NN with Xavier/zero initialization."""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from .lstm_models import LSTM2Core, LSTMFCLCore
from .mlp7 import MLP7Core
from .normalization import ZScoreInputNorm, ZScoreOutputDenorm
from .transformer_model import TransformerIDMCore


def apply_xavier_and_zero_init(module: nn.Module) -> None:
    """Initialize all weight matrices with Xavier uniform and all biases with zeros (Section III-D)."""
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if "weight" in name and param.ndim >= 2:
            nn.init.xavier_uniform_(param)
        elif "bias" in name:
            nn.init.zeros_(param)


class HybridIDMModel(nn.Module):
    """Wraps a downstream neural network F_NN with integral I/O Z-score normalization and optional F_RBD addition."""

    def __init__(
        self,
        core_net: nn.Module,
        input_dim: int,
        use_rbd_residual: bool = True,
        num_joints: int = 7,
    ):
        super().__init__()
        self.input_norm = ZScoreInputNorm(input_dim)
        self.core_net = core_net
        self.output_denorm = ZScoreOutputDenorm(num_joints)
        self.use_rbd_residual = use_rbd_residual
        apply_xavier_and_zero_init(self.core_net)

    def set_normalization_stats(
        self,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        y_mean: np.ndarray,
        y_std: np.ndarray,
    ) -> None:
        self.input_norm.set_stats(x_mean, x_std)
        self.output_denorm.set_stats(y_mean, y_std)

    def forward(self, x: torch.Tensor, tau_rbd: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm = self.input_norm(x)
        y_norm = self.core_net(x_norm)
        tau_nn = self.output_denorm(y_norm)
        if self.use_rbd_residual:
            if tau_rbd is None:
                raise ValueError("tau_rbd tensor is required when use_rbd_residual=True.")
            return tau_rbd + tau_nn
        return tau_nn


def build_hybrid_model(
    arch_name: str,
    input_dim: int,
    use_rbd_residual: bool,
    lstm_layers: int = 1,
    lstm_width: int = 35,
) -> HybridIDMModel:
    """Factory building MLP-7, LSTM-2, LSTM-FCL, or Transformer wrapped in HybridIDMModel."""
    key = arch_name.upper().strip()
    if key == "MLP-7":
        core = MLP7Core(input_dim=input_dim, hidden_dim=100, num_joints=7)
    elif key.startswith("LSTM-2"):
        core = LSTM2Core(input_dim=input_dim, hidden_dim=35, num_joints=7)
    elif key.startswith("LSTM-FCL"):
        core = LSTMFCLCore(input_dim=input_dim, hidden_dim=lstm_width, num_layers=lstm_layers, num_joints=7)
    elif key.startswith("TRANSFORMER"):
        core = TransformerIDMCore(input_dim=input_dim, d_model=64, nhead=4, num_joints=7)
    else:
        raise ValueError(f"Unsupported architecture '{arch_name}'.")

    return HybridIDMModel(core_net=core, input_dim=input_dim, use_rbd_residual=use_rbd_residual, num_joints=7)
