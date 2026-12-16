"""Unit tests for MLP-7, LSTM-2, LSTM-FCL, Transformer forward shapes, Xavier/zero init, and I/O Z-score normalization."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import ZScoreInputNorm, ZScoreOutputDenorm, build_hybrid_model


def test_zscore_input_output_invertibility():
    rng = np.random.default_rng(7)
    mean = rng.uniform(-20.0, 20.0, size=7).astype(np.float32)
    std = rng.uniform(0.5, 15.0, size=7).astype(np.float32)

    in_norm = ZScoreInputNorm(7)
    out_denorm = ZScoreOutputDenorm(7)
    in_norm.set_stats(mean, std)
    out_denorm.set_stats(mean, std)

    x = torch.randn(32, 7) * 10.0 + 3.0
    x_rec = out_denorm(in_norm(x))
    torch.testing.assert_close(x_rec, x, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch_name,seq_len", [("MLP-7", 1), ("LSTM-2", 20), ("LSTM-FCL", 20), ("Transformer", 20)])
@pytest.mark.parametrize("d_in,use_rbd", [(21, False), (28, False), (28, True), (35, True)])
def test_all_architectures_forward_and_bias_zero_init(arch_name, seq_len, d_in, use_rbd):
    model = build_hybrid_model(arch_name=arch_name, input_dim=d_in, use_rbd_residual=use_rbd)

    # Verify biases in core_net were zero-initialized
    for name, param in model.core_net.named_parameters():
        if "bias" in name:
            assert torch.all(param == 0.0), f"Bias {name} in {arch_name} was not zero-initialized!"

    x_mean = np.zeros(d_in, dtype=np.float32)
    x_std = np.ones(d_in, dtype=np.float32)
    y_mean = np.full(7, 2.0, dtype=np.float32)
    y_std = np.full(7, 3.0, dtype=np.float32)
    model.set_normalization_stats(x_mean, x_std, y_mean, y_std)

    batch = 8
    x = torch.randn(batch, d_in) if seq_len == 1 else torch.randn(batch, seq_len, d_in)
    tau_rbd = torch.full((batch, 7), 10.0)

    out = model(x, tau_rbd)
    assert out.shape == (batch, 7)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("width", [15, 35, 55])
def test_lstm_fcl_fig8_topological_grid(layers, width):
    model = build_hybrid_model(
        arch_name="LSTM-FCL",
        input_dim=35,
        use_rbd_residual=True,
        lstm_layers=layers,
        lstm_width=width,
    )
    x = torch.randn(4, 30, 35)
    rbd = torch.randn(4, 7)
    out = model(x, rbd)
    assert out.shape == (4, 7)
