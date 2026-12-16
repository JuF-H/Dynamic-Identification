"""Centralized experiment and model configurations for Callar & Bottger (2023)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"


@dataclass
class ExperimentConfig:
    """Configuration supporting both full paper scale and fast end-to-end verification."""

    mode: str = "fast"  # "fast" or "full"
    seed: int = 42
    num_joints: int = 7
    dt: float = 0.004  # 250 Hz proprioceptive sampling (~804,205 samples in ~1h in paper)
    filter_cutoff_hz: float = 15.0
    filter_order: int = 4

    # Upstream RBD excitation trajectory parameters
    excitation_duration_s: float = 20.0
    excitation_harmonics: int = 4
    excitation_opt_iters: int = 120

    # LIMOPA parameters (Algorithm 1)
    num_scaffold_configs: int = 150
    explore_len_range: Tuple[int, int] = (2000, 2500)
    reach_vel_ratio_range: Tuple[float, float] = (0.60, 0.90)
    explore_vel_ratio_range: Tuple[float, float] = (0.10, 0.30)
    fourier_order: int = 3
    fourier_amp_deg_range: Tuple[float, float] = (0.5, 3.0)
    fourier_freq_range: Tuple[float, float] = (-4.0, 4.0)
    workspace_radius_m: float = 0.80

    # Rotational history encoding r
    r_clip_deg: float = 10.0
    r_deadband_rad: float = 1e-5

    # Training parameters (Section III-D)
    train_ratio: float = 0.80
    batch_size: int = 50
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_patience: int = 4
    lr_factor: float = 0.5
    num_runs: int = 1
    window_stride_train: int = 5
    window_stride_eval: int = 5

    # Non-LIMO validation trajectory duration
    non_limo_duration_s: float = 40.0

    @classmethod
    def from_mode(cls, mode: str = "fast", seed: int = 42) -> "ExperimentConfig":
        mode = mode.lower().strip()
        if mode == "full":
            return cls(
                mode="full",
                seed=seed,
                num_scaffold_configs=150,
                explore_len_range=(2000, 2500),
                excitation_opt_iters=160,
                epochs=100,
                num_runs=3,
                window_stride_train=10,
                window_stride_eval=10,
                non_limo_duration_s=60.0,
            )
        if mode == "fast":
            return cls(
                mode="fast",
                seed=seed,
                num_scaffold_configs=80,
                explore_len_range=(3200, 3600),
                excitation_duration_s=20.0,
                excitation_opt_iters=60,
                batch_size=50,
                epochs=30,
                learning_rate=2.0e-3,
                weight_decay=5e-3,
                lr_patience=3,
                num_runs=1,
                window_stride_train=110,
                window_stride_eval=90,
                non_limo_duration_s=28.0,
            )
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'fast' or 'full'.")
