"""MLP-7 topology: 7 independent per-joint MLPs (d_in -> 100 ReLU -> 1) trained jointly (Section III-B2)."""

import torch
import torch.nn as nn


class MLP7Core(nn.Module):
    """Shared network topology of 7 single-joint MLPs concatenated at output."""

    def __init__(self, input_dim: int = 35, hidden_dim: int = 100, num_joints: int = 7):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_joints = num_joints
        self.joint_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_joints)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x[:, -1, :]
        preds = [mlp(x) for mlp in self.joint_mlps]
        return torch.cat(preds, dim=-1)
