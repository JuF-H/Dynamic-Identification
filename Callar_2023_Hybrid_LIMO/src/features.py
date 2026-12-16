"""Rotational history encoding r (Section III-B1) and 35-dim feature assembly with ablation modes."""

from typing import List, Optional, Tuple
import numpy as np


ABLATION_MODES = ("standalone", "with_r", "with_rbd", "with_rbd_r")


def _compute_r_segment_vectorized(
    q_seg: np.ndarray,
    r_max_rad: float,
    deadband_rad: float,
) -> np.ndarray:
    """Exact vectorized computation of signed rotation since last direction reversal for a contiguous segment."""
    n_steps, n_joints = q_seg.shape
    if n_steps == 0:
        return np.zeros_like(q_seg)
    if n_steps == 1:
        return np.zeros((1, n_joints), dtype=np.float64)

    dq = np.diff(q_seg, axis=0)  # (N-1, J)
    active = np.abs(dq) > deadband_rad
    step_sign = np.where(active, np.sign(dq), 0.0)  # in {-1, 0, +1}, shape (N-1, J)

    # Forward-fill non-zero movement directions across stationary deadband intervals
    r_out = np.zeros((n_steps, n_joints), dtype=np.float64)
    idx_grid = np.arange(1, n_steps, dtype=np.int64)

    for j in range(n_joints):
        s = step_sign[:, j]  # length N-1, corresponds to t = 1..N-1
        act_mask = s != 0.0
        act_pos = np.where(act_mask, idx_grid, 0)
        last_act_t = np.maximum.accumulate(act_pos)  # 0 if never moved yet, else t_last in 1..N-1

        d = np.zeros(n_steps, dtype=np.float64)
        moved = last_act_t > 0
        d[1:][moved] = s[last_act_t[moved] - 1]

        # Reversal at step t (1..N-1) iff d[t] != 0 and d[t-1] != 0 and d[t] != d[t-1]
        rev = (d[1:] != 0.0) & (d[:-1] != 0.0) & (d[1:] != d[:-1])
        # Anchor index resets to t - 1 at a reversal at step t; initially anchor is 0
        anchor_candidates = np.zeros(n_steps, dtype=np.int64)
        anchor_candidates[1:] = np.where(rev, idx_grid - 1, 0)
        anchor_idx = np.maximum.accumulate(anchor_candidates)

        raw_rot = q_seg[:, j] - q_seg[anchor_idx, j]
        r_out[:, j] = np.clip(raw_rot, -r_max_rad, r_max_rad)

    return r_out


def compute_rotational_history_encoding(
    q: np.ndarray,
    clip_deg: float = 10.0,
    deadband_rad: float = 1e-5,
    segment_slices: Optional[List[Tuple[int, int]]] = None,
    output_degrees: bool = False,
) -> np.ndarray:
    """Compute joint-wise rotational history encoding r = [r_1, ..., r_7], r_j in [-10 deg, 10 deg].

    Args:
        q: Joint positions in radians of shape (N, 7).
        clip_deg: Saturation threshold in degrees (paper Eq. 9: 10.0 deg).
        deadband_rad: Minimum step increment |Delta q| (rad) to register active motion and avoid noise resets.
        segment_slices: Optional list of (start, end) contiguous trajectory slices.
        output_degrees: If True, return values in [-10, 10] degrees; otherwise radians (default).

    Returns:
        r: Rotational history encoding of shape (N, 7).
    """
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.ndim != 2:
        raise ValueError(f"Expected 2D joint array (N, J), got shape {q_arr.shape}.")

    r_max_rad = np.deg2rad(clip_deg)
    if segment_slices is None:
        segment_slices = [(0, q_arr.shape[0])]

    r_rad = np.zeros_like(q_arr)
    for start, end in segment_slices:
        r_rad[start:end] = _compute_r_segment_vectorized(
            q_arr[start:end], r_max_rad=r_max_rad, deadband_rad=deadband_rad
        )

    if output_degrees:
        return np.rad2deg(r_rad)
    return r_rad


def build_full_feature_matrix(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    r: np.ndarray,
    tau_rbd: np.ndarray,
) -> np.ndarray:
    """Assemble full 35-dim input space x = vec(q, dq, ddq, r, tau_RBD) in R^{N x 35} (Eq. 10)."""
    return np.concatenate([q, dq, ddq, r, tau_rbd], axis=-1).astype(np.float32)


def select_ablation_features(x_full_35: np.ndarray, ablation_mode: str) -> np.ndarray:
    """Slice active input features from full 35-dim feature vector [q(0:7), dq(7:14), ddq(14:21), r(21:28), tau_rbd(28:35)].

    Modes:
        - 'standalone':  vec(q, dq, ddq)              -> 21 dims
        - 'with_r':      vec(q, dq, ddq, r)           -> 28 dims
        - 'with_rbd':    vec(q, dq, ddq, tau_RBD)     -> 28 dims
        - 'with_rbd_r':  vec(q, dq, ddq, r, tau_RBD)  -> 35 dims
    """
    mode = ablation_mode.lower().strip()
    if mode == "standalone":
        return x_full_35[..., :21]
    if mode == "with_r":
        return x_full_35[..., :28]
    if mode == "with_rbd":
        return np.concatenate([x_full_35[..., :21], x_full_35[..., 28:35]], axis=-1)
    if mode == "with_rbd_r":
        return x_full_35[..., :35]
    raise ValueError(f"Unknown ablation_mode '{ablation_mode}'. Expected one of {ABLATION_MODES}.")


def uses_rbd_residual(ablation_mode: str) -> bool:
    """Return True iff the model operates as F_HYB = F_RBD + F_NN ('with tau_RBD')."""
    mode = ablation_mode.lower().strip()
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation_mode '{ablation_mode}'.")
    return mode in ("with_rbd", "with_rbd_r")


def format_architecture_label(base_name: str, ablation_mode: str) -> str:
    """Return paper Table I display label for (base_name, ablation_mode)."""
    mode = ablation_mode.lower().strip()
    if mode == "standalone":
        return base_name
    if mode == "with_r":
        return f"{base_name} with r"
    if mode == "with_rbd":
        return f"{base_name} with tau_RBD"
    if mode == "with_rbd_r":
        return f"{base_name} with tau_RBD, r"
    raise ValueError(f"Unknown ablation_mode '{ablation_mode}'.")
