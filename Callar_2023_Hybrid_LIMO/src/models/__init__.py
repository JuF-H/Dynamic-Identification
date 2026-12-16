"""Downstream neural network topologies and hybrid wrapper for Callar & Bottger (2023)."""

from .hybrid_wrapper import HybridIDMModel, apply_xavier_and_zero_init, build_hybrid_model
from .lstm_models import LSTM2Core, LSTMFCLCore
from .mlp7 import MLP7Core
from .normalization import ZScoreInputNorm, ZScoreOutputDenorm
from .transformer_model import TransformerIDMCore

__all__ = [
    "ZScoreInputNorm",
    "ZScoreOutputDenorm",
    "MLP7Core",
    "LSTM2Core",
    "LSTMFCLCore",
    "TransformerIDMCore",
    "HybridIDMModel",
    "apply_xavier_and_zero_init",
    "build_hybrid_model",
]
