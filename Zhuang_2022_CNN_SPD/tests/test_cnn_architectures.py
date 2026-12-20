"""Unit tests verifying exact convolutional kernel and feature-map tensor shapes for CNNSPD (Fig. 1) and CNNSPDa (Fig. 7)."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn_models import SingleJointCNN


def test_cnn_spd_fig1_tensor_dimensions() -> None:
    """Verify Fig. 1 topology: 10x3x1 -> 8x2x20 -> 5x2x30 -> 1x1x40 -> 40 -> 5 -> 10 -> Dropout -> 1."""
    model = SingleJointCNN(include_acc=True, dropout_rate=0.3)
    batch_size = 16

    # Test both NCHW (B, 1, 10, 3) and paper's HWC (B, 10, 3, 1) input layouts
    x_nchw = torch.randn(batch_size, 1, 10, 3)
    inter = model.forward_with_intermediates(x_nchw)

    assert inter["input"].shape == (batch_size, 1, 10, 3)
    assert inter["conv1"].shape == (batch_size, 20, 8, 2)   # 8 x 2 x 20
    assert inter["conv2"].shape == (batch_size, 30, 5, 2)   # 5 x 2 x 30
    assert inter["conv3"].shape == (batch_size, 40, 1, 1)   # 1 x 1 x 40
    assert inter["flatten"].shape == (batch_size, 40)       # 40
    assert inter["fc1"].shape == (batch_size, 5)            # 5
    assert inter["fc2"].shape == (batch_size, 10)           # 10
    assert inter["dropout"].shape == (batch_size, 10)       # Dropout between FC2 and FC3
    assert inter["output"].shape == (batch_size, 1)         # 1 x 1 x 1

    # Also verify HWC layout compatibility
    model.eval()
    x_hwc = x_nchw.permute(0, 2, 3, 1).contiguous()  # (B, 10, 3, 1)
    with torch.no_grad():
        torch.testing.assert_close(model(x_nchw), model(x_hwc))


def test_cnn_spda_fig7_tensor_dimensions() -> None:
    """Verify Fig. 7 topology: 10x2x1 -> 6x2x20 -> 4x2x30 -> 1x1x40 -> 40 -> 5 -> 10 -> Dropout -> 1."""
    model = SingleJointCNN(include_acc=False, dropout_rate=0.3)
    batch_size = 16

    x_nchw = torch.randn(batch_size, 1, 10, 2)
    inter = model.forward_with_intermediates(x_nchw)

    assert inter["input"].shape == (batch_size, 1, 10, 2)
    assert inter["conv1"].shape == (batch_size, 20, 6, 2)   # 6 x 2 x 20
    assert inter["conv2"].shape == (batch_size, 30, 4, 2)   # 4 x 2 x 30
    assert inter["conv3"].shape == (batch_size, 40, 1, 1)   # 1 x 1 x 40
    assert inter["flatten"].shape == (batch_size, 40)       # 40
    assert inter["fc1"].shape == (batch_size, 5)            # 5
    assert inter["fc2"].shape == (batch_size, 10)           # 10
    assert inter["dropout"].shape == (batch_size, 10)       # Dropout between FC2 and FC3
    assert inter["output"].shape == (batch_size, 1)         # 1 x 1 x 1
