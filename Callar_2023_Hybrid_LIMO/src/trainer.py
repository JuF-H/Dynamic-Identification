"""Vectorized training and evaluation pipeline for upstream RBD and downstream hybrid neural network variants."""

from dataclasses import dataclass
import os
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn

from .config import ExperimentConfig
from .dataset import SplitFeatureBundle, compute_training_normalization_stats
from .features import format_architecture_label, select_ablation_features, uses_rbd_residual
from .models import HybridIDMModel, build_hybrid_model


# Enable x86 FTZ/DAZ subnormal flush (prevents 30x denormal trap slowdown in T=500 RNN gates on CPU)
# and set optimal CPU BLAS thread count for batch_size=50 without OpenMP spin-lock contention.
if not torch.cuda.is_available():
    torch.set_flush_denormal(True)
    torch.set_num_threads(2)


def get_compute_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelEvalSummary:
    """Per-joint (7,) and joint-average MSE across Training, LIMO Test, and Non-LIMO Validation sets."""

    label: str
    base_arch: str
    ablation_mode: str
    seq_len: int
    lstm_layers: int
    lstm_width: int
    train_mse_joints: np.ndarray
    train_mse_avg: float
    test_mse_joints: np.ndarray
    test_mse_avg: float
    val_mse_joints: np.ndarray
    val_mse_avg: float


def evaluate_rbd_baseline(bundle: SplitFeatureBundle) -> ModelEvalSummary:
    """Evaluate upstream RBD model on exact aligned target indices of Train, LIMO Test, and Non-LIMO Val."""
    tr_idx = bundle.eval_train_target_indices
    te_idx = bundle.eval_test_target_indices
    va_idx = bundle.eval_val_target_indices

    tr_mse = np.mean((bundle.tau_rbd[tr_idx] - bundle.tau_filt[tr_idx]) ** 2, axis=0).astype(np.float64)
    te_mse = np.mean((bundle.tau_rbd[te_idx] - bundle.tau_filt[te_idx]) ** 2, axis=0).astype(np.float64)
    va_mse = np.mean((bundle.val_tau_rbd[va_idx] - bundle.val_tau_filt[va_idx]) ** 2, axis=0).astype(np.float64)

    return ModelEvalSummary(
        label="RBD",
        base_arch="RBD",
        ablation_mode="rbd_only",
        seq_len=1,
        lstm_layers=0,
        lstm_width=0,
        train_mse_joints=tr_mse,
        train_mse_avg=float(np.mean(tr_mse)),
        test_mse_joints=te_mse,
        test_mse_avg=float(np.mean(te_mse)),
        val_mse_joints=va_mse,
        val_mse_avg=float(np.mean(va_mse)),
    )


def _gather_batch(
    x_tensor: torch.Tensor,
    rbd_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_targets: torch.Tensor,
    seq_len: int,
    offsets: Optional[torch.Tensor],
    device: torch.device,
):
    """Fast C++ ATen batch gather without per-sample Python DataLoader collation overhead."""
    if seq_len == 1:
        xb = x_tensor[batch_targets]
    else:
        idx_2d = batch_targets.unsqueeze(1) + offsets  # (B, T)
        xb = x_tensor[idx_2d]  # (B, T, d_in)
    rb = rbd_tensor[batch_targets]
    yb = y_tensor[batch_targets]
    if xb.device != device:
        xb = xb.to(device, non_blocking=True)
        rb = rb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
    return xb, rb, yb


@torch.no_grad()
def evaluate_fast_tensors(
    model: HybridIDMModel,
    x_tensor: torch.Tensor,
    rbd_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    target_indices: np.ndarray,
    seq_len: int,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute per-joint MSE (shape (7,)) in physical Nm^2 via vectorized batch gather."""
    model.eval()
    t_all = torch.as_tensor(target_indices, dtype=torch.long)
    offsets = torch.arange(-seq_len + 1, 1, dtype=torch.long).unsqueeze(0) if seq_len > 1 else None

    sq_err_sum = np.zeros(7, dtype=np.float64)
    n_total = int(t_all.numel())

    for start in range(0, n_total, batch_size):
        bt = t_all[start : start + batch_size]
        xb, rb, yb = _gather_batch(x_tensor, rbd_tensor, y_tensor, bt, seq_len, offsets, device)
        pred = model(xb, rb)
        diff_sq = ((pred - yb) ** 2).cpu().numpy()
        sq_err_sum += np.sum(diff_sq, axis=0)

    return sq_err_sum / max(n_total, 1)


def parse_arch_and_seq_len(arch_spec: str):
    """Parse specs like 'MLP-7', 'LSTM-2 100', 'LSTM-FCL 500', 'Transformer 500' -> (arch_type, seq_len)."""
    spec = arch_spec.strip()
    if spec.upper() == "MLP-7":
        return "MLP-7", 1
    parts = spec.split()
    arch_type = parts[0]
    seq_len = int(parts[1])
    return arch_type, seq_len


def train_and_evaluate_variant(
    arch_spec: str,
    ablation_mode: str,
    bundle: SplitFeatureBundle,
    cfg: ExperimentConfig,
    lstm_layers: int = 1,
    lstm_width: int = 35,
    device: Optional[torch.device] = None,
    return_best_model: bool = False,
):
    """Train a specific architecture + ablation configuration over cfg.num_runs runs (Section III-D)."""
    if device is None:
        device = get_compute_device()

    arch_type, seq_len = parse_arch_and_seq_len(arch_spec)
    is_hybrid = uses_rbd_residual(ablation_mode)

    x_limo_sel = np.ascontiguousarray(select_ablation_features(bundle.x_full_35, ablation_mode), dtype=np.float32)
    x_val_sel = np.ascontiguousarray(select_ablation_features(bundle.val_x_full_35, ablation_mode), dtype=np.float32)
    input_dim = x_limo_sel.shape[1]

    x_mean, x_std, y_mean, y_std = compute_training_normalization_stats(
        bundle, ablation_mode=ablation_mode, use_residual_target=is_hybrid
    )

    x_limo_t = torch.from_numpy(x_limo_sel)
    rbd_limo_t = torch.from_numpy(np.ascontiguousarray(bundle.tau_rbd, dtype=np.float32))
    y_limo_t = torch.from_numpy(np.ascontiguousarray(bundle.tau_filt, dtype=np.float32))

    x_val_t = torch.from_numpy(x_val_sel)
    rbd_val_t = torch.from_numpy(np.ascontiguousarray(bundle.val_tau_rbd, dtype=np.float32))
    y_val_t = torch.from_numpy(np.ascontiguousarray(bundle.val_tau_filt, dtype=np.float32))

    train_targets_base = torch.as_tensor(bundle.train_target_indices, dtype=torch.long)
    n_train = int(train_targets_base.numel())
    offsets = torch.arange(-seq_len + 1, 1, dtype=torch.long).unsqueeze(0) if seq_len > 1 else None

    tr_runs, te_runs, va_runs = [], [], []
    best_model = None
    best_te_avg = float("inf")

    for run_idx in range(cfg.num_runs):
        run_seed = cfg.seed + 1000 * run_idx
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)

        model = build_hybrid_model(
            arch_name=arch_type,
            input_dim=input_dim,
            use_rbd_residual=is_hybrid,
            lstm_layers=lstm_layers,
            lstm_width=lstm_width,
        )
        model.set_normalization_stats(x_mean, x_std, y_mean, y_std)
        model.to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg.lr_factor,
            patience=cfg.lr_patience,
            min_lr=1e-6,
        )
        criterion = nn.MSELoss()

        gen = torch.Generator()
        gen.manual_seed(run_seed)

        best_epoch_loss = float("inf")
        best_state = None

        for _epoch in range(cfg.epochs):
            model.train()
            perm = torch.randperm(n_train, generator=gen)
            shuffled_targets = train_targets_base[perm]

            running_loss = 0.0
            n_batches = 0

            for start in range(0, n_train, cfg.batch_size):
                bt = shuffled_targets[start : start + cfg.batch_size]
                xb, rb, yb = _gather_batch(x_limo_t, rbd_limo_t, y_limo_t, bt, seq_len, offsets, device)

                optimizer.zero_grad(set_to_none=True)
                pred = model(xb, rb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

                running_loss += float(loss.item())
                n_batches += 1

            epoch_loss = running_loss / max(n_batches, 1)
            scheduler.step(epoch_loss)

            if epoch_loss < best_epoch_loss:
                best_epoch_loss = epoch_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
            model.to(device)

        tr_mse = evaluate_fast_tensors(
            model, x_limo_t, rbd_limo_t, y_limo_t, bundle.eval_train_target_indices, seq_len, device
        )
        te_mse = evaluate_fast_tensors(
            model, x_limo_t, rbd_limo_t, y_limo_t, bundle.eval_test_target_indices, seq_len, device
        )
        va_mse = evaluate_fast_tensors(
            model, x_val_t, rbd_val_t, y_val_t, bundle.eval_val_target_indices, seq_len, device
        )

        tr_runs.append(tr_mse)
        te_runs.append(te_mse)
        va_runs.append(va_mse)

        if float(np.mean(te_mse)) < best_te_avg:
            best_te_avg = float(np.mean(te_mse))
            best_model = model

    tr_mean = np.mean(tr_runs, axis=0)
    te_mean = np.mean(te_runs, axis=0)
    va_mean = np.mean(va_runs, axis=0)

    summary = ModelEvalSummary(
        label=format_architecture_label(arch_spec, ablation_mode),
        base_arch=arch_spec,
        ablation_mode=ablation_mode,
        seq_len=seq_len,
        lstm_layers=lstm_layers,
        lstm_width=lstm_width,
        train_mse_joints=tr_mean,
        train_mse_avg=float(np.mean(tr_mean)),
        test_mse_joints=te_mean,
        test_mse_avg=float(np.mean(te_mean)),
        val_mse_joints=va_mean,
        val_mse_avg=float(np.mean(va_mean)),
    )

    if return_best_model:
        return summary, best_model
    return summary


@torch.no_grad()
def predict_continuous_test_window(
    model: HybridIDMModel,
    bundle: SplitFeatureBundle,
    ablation_mode: str,
    seq_len: int,
    duration_s: float = 20.0,
    max_seq_len: int = 500,
    plot_stride: int = 5,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Predict continuous time-series torques on the reserved contiguous test block for Fig. 7."""
    if device is None:
        device = get_compute_device()

    n_needed = int(round(duration_s / bundle.dt))
    # First test block is the reserved 5500-step contiguous test block
    b_idx = int(bundle.test_blocks[0])
    s, e = int(bundle.block_slices[b_idx, 0]), int(bundle.block_slices[b_idx, 1])
    targets = np.arange(s + max_seq_len - 1, min(e, s + max_seq_len - 1 + n_needed), plot_stride, dtype=np.int64)
    t_rel = (targets - targets[0]).astype(np.float64) * bundle.dt

    x_sel = torch.from_numpy(np.ascontiguousarray(select_ablation_features(bundle.x_full_35, ablation_mode), dtype=np.float32))
    rbd_t = torch.from_numpy(np.ascontiguousarray(bundle.tau_rbd, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(bundle.tau_filt, dtype=np.float32))

    t_all = torch.as_tensor(targets, dtype=torch.long)
    offsets = torch.arange(-seq_len + 1, 1, dtype=torch.long).unsqueeze(0) if seq_len > 1 else None

    model.eval()
    preds = []
    for start in range(0, int(t_all.numel()), 256):
        bt = t_all[start : start + 256]
        xb, rb, _ = _gather_batch(x_sel, rbd_t, y_t, bt, seq_len, offsets, device)
        preds.append(model(xb, rb).cpu().numpy())

    tau_pred = np.concatenate(preds, axis=0)
    return {
        "t": t_rel,
        "target_indices": targets,
        "tau_filt": bundle.tau_filt[targets],
        "tau_rbd": bundle.tau_rbd[targets],
        "tau_pred": tau_pred,
    }
