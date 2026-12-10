"""IRLS Weight Functions and Monotonic Weight Update (Section III-B, Fig. 1, Eq. 28).

Implements:
    - T-class hard redescender weight function Psi_T(r; threshold=3.0) (Method 1, 2, 4)
    - Huber weight function Psi_H(r; H=1.345) (Method 3, Section IV-D footnote 2)
    - Elementwise monotonic weight update: W_new = Min(W_old, Psi(r)) (Eq. 28)
"""

from __future__ import annotations

import numpy as np


def t_class_weight(residual_norm: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """T-class hard redescender weight function Psi(r) shown in Fig. 1.

    Psi_T(r) = 1.0 if |r| <= threshold else 0.0.
    """
    r = np.asarray(residual_norm, dtype=np.float64)
    return np.where(np.abs(r) <= threshold, 1.0, 0.0)


def huber_weight(residual_norm: np.ndarray, h_param: float = 1.345) -> np.ndarray:
    """Huber weight function Psi_H(r) used in Method 3 (Janot et al. [25], H=1.345).

    For normalized residual r:
        Psi_H(r) = 1.0          if |r| <= H
                 = H / |r|      if |r| >  H
    """
    r = np.abs(np.asarray(residual_norm, dtype=np.float64))
    w = np.ones_like(r, dtype=np.float64)
    mask = r > h_param
    w[mask] = h_param / r[mask]
    return w


def evaluate_weight_function(
    residual_norm: np.ndarray,
    weight_type: str = "t_class",
    t_threshold: float = 3.0,
    huber_h: float = 1.345,
) -> np.ndarray:
    """Dispatch weight function evaluation by name ('t_class' or 'huber')."""
    wtype = weight_type.lower()
    if wtype in ("t_class", "t", "hard_redescender"):
        return t_class_weight(residual_norm, threshold=t_threshold)
    if wtype in ("huber",):
        return huber_weight(residual_norm, h_param=huber_h)
    raise ValueError(f"Unsupported weight_type: {weight_type!r}")


def update_weights_monotonic(
    w_old: np.ndarray,
    residual_norm: np.ndarray,
    weight_type: str = "t_class",
    t_threshold: float = 3.0,
    huber_h: float = 1.345,
) -> np.ndarray:
    """Update sample weights monotonically per Eq. (28): W_new = Min(W_old, Psi(R))."""
    psi_val = evaluate_weight_function(
        residual_norm,
        weight_type=weight_type,
        t_threshold=t_threshold,
        huber_h=huber_h,
    )
    return np.minimum(np.asarray(w_old, dtype=np.float64), psi_val)
