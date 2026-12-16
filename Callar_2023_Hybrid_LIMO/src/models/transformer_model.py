"""Vanilla Encoder-Decoder Transformer topology with concatenated sinusoidal encoding (Section III-B4)."""

import math
import torch
import torch.nn as nn


class ConcatSinusoidalEncoding(nn.Module):
    """Concatenates a sinusoidal positional encoding of width pe_dim to input sequences (B, T, d_in)."""

    def __init__(self, pe_dim: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, pe_dim, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        n_even = (pe_dim + 1) // 2
        div_term = torch.exp(torch.arange(0, n_even, dtype=torch.float32) * (-math.log(10000.0) / max(pe_dim, 1)))
        pe[:, 0::2] = torch.sin(position * div_term)
        if pe_dim > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe_dim // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, pe_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        seq_len = x_seq.size(1)
        pe_slice = self.pe[:, :seq_len, :].expand(x_seq.size(0), -1, -1)
        return torch.cat([x_seq, pe_slice], dim=-1)


class TransformerIDMCore(nn.Module):
    """Encoder-Decoder Transformer mapping kinematic history (B, T, d_in) -> torque prediction at t=T."""

    def __init__(
        self,
        input_dim: int = 35,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 1,
        num_decoder_layers: int = 1,
        dim_feedforward: int = 64,
        decoder_query_len: int = 4,
        dropout: float = 0.0,
        num_joints: int = 7,
    ):
        super().__init__()
        if d_model <= input_dim or d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must exceed input_dim ({input_dim}) and be divisible by nhead ({nhead}).")

        self.pe_concat = ConcatSinusoidalEncoding(pe_dim=d_model - input_dim, max_len=2048)
        self.decoder_query_len = decoder_query_len

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.out_proj = nn.Linear(d_model, num_joints)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim == 2:
            x_seq = x_seq.unsqueeze(1)
        x_enc_in = self.pe_concat(x_seq)  # (B, T, d_model)
        memory = self.encoder(x_enc_in)   # (B, T, d_model)

        # Causal decoder query tail (no ground-truth torque label leakage at inference)
        q_len = min(self.decoder_query_len, x_enc_in.size(1))
        tgt = x_enc_in[:, -q_len:, :]
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(q_len, device=x_seq.device)
        dec_out = self.decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask)
        return self.out_proj(dec_out[:, -1, :])
