"""LSTM-2 and LSTM-FCL time-series topologies (Section III-B3 & Fig. 8 topological grid)."""

import torch
import torch.nn as nn


class LSTM2Core(nn.Module):
    """Two consecutive LSTM layers: (d_in -> 35) followed by (35 -> 7) outputting last hidden state."""

    def __init__(self, input_dim: int = 35, hidden_dim: int = 35, num_joints: int = 7):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=hidden_dim, hidden_size=num_joints, num_layers=1, batch_first=True)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim == 2:
            x_seq = x_seq.unsqueeze(1)
        h1, _ = self.lstm1(x_seq)
        h2, _ = self.lstm2(h1)
        return h2[:, -1, :]


class LSTMFCLCore(nn.Module):
    """LSTM hidden stack (1 or 2 layers of width W) + linear fully connected output layer (W -> 7)."""

    def __init__(
        self,
        input_dim: int = 35,
        hidden_dim: int = 35,
        num_layers: int = 1,
        num_joints: int = 7,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, num_joints)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim == 2:
            x_seq = x_seq.unsqueeze(1)
        h, _ = self.lstm(x_seq)
        return self.fc(h[:, -1, :])
