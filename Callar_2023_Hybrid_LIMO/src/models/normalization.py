"""Integral input Z-score normalization and output Z-score denormalization layers (Section III-B5)."""

import numpy as np
import torch
import torch.nn as nn


class ZScoreInputNorm(nn.Module):
    """Normalizes input features x_i^norm = (x_i - mean_i) / std_i using training set statistics."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("std", torch.ones(dim, dtype=torch.float32))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device)
        std_t = torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32, device=self.std.device)
        self.mean.copy_(mean_t)
        self.std.copy_(std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class ZScoreOutputDenorm(nn.Module):
    """Denormalizes network predictions tau_j = std_j * tau_j^norm + mean_j using training set statistics."""

    def __init__(self, dim: int = 7):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("std", torch.ones(dim, dtype=torch.float32))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device)
        std_t = torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32, device=self.std.device)
        self.mean.copy_(mean_t)
        self.std.copy_(std_t)

    def forward(self, y_norm: torch.Tensor) -> torch.Tensor:
        return y_norm * self.std + self.mean
