"""Stage 2: Multilayer Perceptron Neural Network (MLPNN) static friction identification
trained via Levenberg-Marquardt (LM) algorithm (Section III-D, Section IV-C, Table III,
Fig. 6, Fig. 7, and Table IV).

Supports both `pyrenn.train_LM` (the exact library cited in Section IV-C of the paper)
and a fast, numerically safeguarded vectorized analytical-Jacobian LM solver with
identical network topology (linear input -> TanSig/tanh hidden layers -> linear output).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor
import os
# Prevent OpenBLAS/MKL thread oversubscription BEFORE importing numpy/scipy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.linalg as sla

try:
    import pyrenn as prn
    HAS_PYRENN = True
except ImportError:
    prn = None
    HAS_PYRENN = False


# All 8 candidate MLPNN architectures evaluated in Table III of the paper
TABLE3_ARCHITECTURES: List[Tuple[int, ...]] = [
    (4, 20, 10, 10, 1),
    (4, 10, 10, 1),
    (4, 20, 10, 1),
    (4, 15, 10, 1),
    (4, 20, 15, 10, 1),
    (4, 15, 15, 10, 1),
    (4, 10, 10, 10, 1),
    (4, 20, 20, 10, 1),  # Optimal structure selected in paper
]

OPTIMAL_ARCHITECTURE: Tuple[int, ...] = (4, 20, 20, 10, 1)


@dataclass
class MLPFrictionModel:
    """Feedforward MLPNN with TanSig (tanh) hidden layers and linear input/output layers."""

    layer_sizes: Tuple[int, ...]
    weights: List[np.ndarray]          # W_l of shape (n_{l}, n_{l-1}) or (n_{l-1}, n_l) -> stored (in, out)
    biases: List[np.ndarray]           # b_l of shape (out,)
    x_min: np.ndarray                  # (4,) min-max scaling to [-1, 1] (matches pyrenn.prepare_data)
    x_max: np.ndarray                  # (4,)
    y_min: float
    y_max: float
    loss_history: List[float] = field(default_factory=list)
    backend_used: str = "vectorized_lm"

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_sizes) - 2

    @property
    def num_parameters(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))

    def _scale_x(self, X: np.ndarray) -> np.ndarray:
        span = np.where((self.x_max - self.x_min) > 1e-12, self.x_max - self.x_min, 1.0)
        return 2.0 * (X - self.x_min) / span - 1.0

    def _unscale_y(self, y_norm: np.ndarray) -> np.ndarray:
        span = self.y_max - self.y_min
        if abs(span) <= 1e-12:
            return np.full_like(y_norm, self.y_min)
        return 0.5 * (y_norm + 1.0) * span + self.y_min

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forward pass: linear input -> tanh hidden layers -> linear output."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        a = self._scale_x(X_arr)
        n_layers = len(self.weights)
        for idx in range(n_layers):
            z = a @ self.weights[idx] + self.biases[idx]
            if idx < n_layers - 1:
                a = np.tanh(z)
            else:
                a = z
        return self._unscale_y(a.ravel())


def _unpack_flat_params(
    flat_w: np.ndarray, layer_sizes: Sequence[int]
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    weights, biases = [], []
    offset = 0
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        w_sz = n_in * n_out
        weights.append(flat_w[offset : offset + w_sz].reshape(n_in, n_out))
        offset += w_sz
        biases.append(flat_w[offset : offset + n_out])
        offset += n_out
    return weights, biases


def _forward_and_jacobian(
    X_norm: np.ndarray,
    y_norm: np.ndarray,
    flat_w: np.ndarray,
    layer_sizes: Sequence[int],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute normalized error vector e = y_norm - y_hat, SSE cost E = e^T e,
    and analytical Jacobian J = de / dw of shape (N, n_params) in vectorized NumPy.
    """
    weights, biases = _unpack_flat_params(flat_w, layer_sizes)
    L = len(weights)
    N = X_norm.shape[0]

    activations = [X_norm]
    a = X_norm
    for idx in range(L):
        z = a @ weights[idx] + biases[idx]
        a = np.tanh(z) if idx < L - 1 else z
        activations.append(a)

    y_hat = activations[-1].ravel()
    e = y_norm - y_hat
    sse = float(np.dot(e, e))

    # Backpropagate sensitivity of (-y_hat) w.r.t. each layer's pre-activation z_l
    # Since e = y_norm - y_hat, de/dz_L = -1
    deltas: List[Optional[np.ndarray]] = [None] * L
    deltas[L - 1] = -np.ones((N, layer_sizes[-1]), dtype=np.float64)
    for idx in range(L - 2, -1, -1):
        # tanh'(z) = 1 - tanh^2(z) = 1 - a_{idx+1}^2
        dtanh = 1.0 - activations[idx + 1] ** 2
        deltas[idx] = (deltas[idx + 1] @ weights[idx + 1].T) * dtanh

    # Assemble per-sample Jacobian blocks: d e_n / d W_idx = a_idx[n]^T (x) delta_idx[n]
    n_params = flat_w.size
    J = np.empty((N, n_params), dtype=np.float64)
    offset = 0
    for idx in range(L):
        a_prev = activations[idx]         # (N, n_in)
        d_curr = deltas[idx]              # (N, n_out)
        n_in, n_out = a_prev.shape[1], d_curr.shape[1]
        w_sz = n_in * n_out
        # Outer product per sample: (N, n_in, 1) * (N, 1, n_out) -> (N, n_in * n_out)
        J[:, offset : offset + w_sz] = (a_prev[:, :, None] * d_curr[:, None, :]).reshape(N, w_sz)
        offset += w_sz
        J[:, offset : offset + n_out] = d_curr
        offset += n_out

    return e, sse, J


def _compute_jtj_and_gradient(
    X_norm: np.ndarray,
    y_norm: np.ndarray,
    flat_w: np.ndarray,
    layer_sizes: Sequence[int],
    batch_size: int = 1024,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute SSE = e^T e, normal matrix J^T J, and gradient g = J^T e in cache-friendly
    L2-resident chunks without allocating a giant (N, n_params) dense Jacobian matrix.
    Mathematically 100% identical to full-batch J^T J and J^T e.
    """
    weights, biases = _unpack_flat_params(flat_w, layer_sizes)
    L = len(weights)
    N = X_norm.shape[0]
    n_params = flat_w.size

    jtj = np.zeros((n_params, n_params), dtype=np.float64)
    grad = np.zeros(n_params, dtype=np.float64)
    sse = 0.0

    # Pre-allocate reusable chunk Jacobian buffer
    b_max = min(batch_size, N)
    J_buf = np.empty((b_max, n_params), dtype=np.float64)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        bsz = end - start
        Xb = X_norm[start:end]
        yb = y_norm[start:end]

        activations = [Xb]
        a = Xb
        for idx in range(L):
            z = a @ weights[idx] + biases[idx]
            a = np.tanh(z) if idx < L - 1 else z
            activations.append(a)

        eb = yb - activations[-1].ravel()
        sse += float(np.dot(eb, eb))

        deltas: List[Optional[np.ndarray]] = [None] * L
        deltas[L - 1] = -np.ones((bsz, layer_sizes[-1]), dtype=np.float64)
        for idx in range(L - 2, -1, -1):
            dtanh = 1.0 - activations[idx + 1] ** 2
            deltas[idx] = (deltas[idx + 1] @ weights[idx + 1].T) * dtanh

        Jb = J_buf[:bsz]
        offset = 0
        for idx in range(L):
            a_prev = activations[idx]
            d_curr = deltas[idx]
            n_in, n_out = a_prev.shape[1], d_curr.shape[1]
            w_sz = n_in * n_out
            Jb[:, offset : offset + w_sz] = (a_prev[:, :, None] * d_curr[:, None, :]).reshape(
                bsz, w_sz
            )
            offset += w_sz
            Jb[:, offset : offset + n_out] = d_curr
            offset += n_out

        # BLAS dgemm / dgemv accumulation
        jtj += Jb.T @ Jb
        grad += Jb.T @ eb

    return sse, jtj, grad


def _forward_only_sse(
    X_norm: np.ndarray,
    y_norm: np.ndarray,
    flat_w: np.ndarray,
    layer_sizes: Sequence[int],
) -> float:
    weights, biases = _unpack_flat_params(flat_w, layer_sizes)
    L = len(weights)
    a = X_norm
    for idx in range(L):
        z = a @ weights[idx] + biases[idx]
        a = np.tanh(z) if idx < L - 1 else z
    e = y_norm - a.ravel()
    return float(np.dot(e, e))


def train_mlp_lm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    layer_sizes: Sequence[int] = OPTIMAL_ARCHITECTURE,
    epochs: int = 1000,
    e_stop: float = 1e-10,
    dampfac: float = 3.0,
    dampconst: float = 10.0,
    max_damp: float = 1e12,
    min_damp: float = 1e-12,
    seed: int = 42,
    use_pyrenn_backend: bool = False,
) -> MLPFrictionModel:
    """Train a static-friction MLPNN with the Levenberg-Marquardt (LM) algorithm.

    Follows the exact LM adaptive damping rule described in Section IV-C (Refs. [55], [58])
    and implemented in `pyrenn.train_LM`:
        - Data normalized to [-1, 1] (matching `pyrenn.prepare_data`);
        - Damping factor decreased (`mu /= dampconst`) after every successful step that
          strictly decreases the cost function, and increased (`mu *= dampconst`) whenever
          a tentative step fails to reduce the cost;
        - Safeguarded against singular/stalled inner loops when `mu > max_damp`.

    Args:
        X_train: (N_train, 4) joint angles [q_2, q_3, q_4, q_5].
        y_train: (N_train,) Stage 1 WLS residual current r_i.
        layer_sizes: Network topology tuple, e.g. (4, 20, 20, 10, 1).
        epochs: Maximum LM epochs (paper uses 1000).
        use_pyrenn_backend: If True and pyrenn is installed, delegates directly to
            `pyrenn.CreateNN` + `pyrenn.train_LM` (useful for cross-checking small runs).
    """
    X_arr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    y_arr = np.asarray(y_train, dtype=np.float64).ravel()
    arch = tuple(int(x) for x in layer_sizes)

    if X_arr.shape[1] != arch[0]:
        raise ValueError(f"Input feature count {X_arr.shape[1]} != arch[0] ({arch[0]})")

    if use_pyrenn_backend:
        if not HAS_PYRENN:
            raise RuntimeError("pyrenn is not installed in current Python environment.")
        np.random.seed(seed)
        net = prn.CreateNN(list(arch))
        net = prn.train_LM(
            X_arr.T,
            y_arr.reshape(1, -1),
            net,
            k_max=epochs,
            E_stop=e_stop,
            dampfac=dampfac,
            dampconst=dampconst,
            verbose=False,
        )
        # Wrap pyrenn network into a predictor adapter via its weight matrices
        Wb = prn.w2Wb(net)
        # Use direct pyrenn wrapper model
        return _PyrennAdapterModel(
            layer_sizes=arch,
            pyrenn_net=net,
            loss_history=list(np.asarray(net.get("ErrorHistory", []), dtype=float)),
        )

    # Min-max scaling to [-1, 1] identical to pyrenn.prepare_data
    x_min = np.min(X_arr, axis=0)
    x_max = np.max(X_arr, axis=0)
    x_span = np.where((x_max - x_min) > 1e-12, x_max - x_min, 1.0)
    X_norm = 2.0 * (X_arr - x_min) / x_span - 1.0

    y_min = float(np.min(y_arr))
    y_max = float(np.max(y_arr))
    y_span = y_max - y_min if abs(y_max - y_min) > 1e-12 else 1.0
    y_norm = 2.0 * (y_arr - y_min) / y_span - 1.0

    # Nguyen-Widrow / Xavier initialization for tanh layers
    rng = np.random.default_rng(seed)
    init_chunks: List[np.ndarray] = []
    for n_in, n_out in zip(arch[:-1], arch[1:]):
        limit = np.sqrt(6.0 / (n_in + n_out))
        w0 = rng.uniform(-limit, limit, size=(n_in * n_out,))
        b0 = rng.uniform(-0.2, 0.2, size=(n_out,))
        init_chunks.extend([w0, b0])
    flat_w = np.concatenate(init_chunks)
    n_params = flat_w.size
    eye_p = np.eye(n_params, dtype=np.float64)

    mu = float(dampfac)
    E_curr, JJ, g = _compute_jtj_and_gradient(X_norm, y_norm, flat_w, arch)
    history = [E_curr]

    for _epoch in range(epochs):
        if E_curr <= e_stop:
            break

        step_accepted = False
        rel_plateau = False

        while mu <= max_damp:
            A_damped = JJ + mu * eye_p
            try:
                c_fac, low = sla.cho_factor(A_damped, overwrite_a=True, check_finite=False)
                delta_w = sla.cho_solve((c_fac, low), -g, check_finite=False)
            except sla.LinAlgError:
                delta_w, _, _, _ = np.linalg.lstsq(JJ + mu * eye_p, -g, rcond=None)

            w_cand = flat_w + delta_w
            E_new = _forward_only_sse(X_norm, y_norm, w_cand, arch)

            if E_new < E_curr:
                rel_impr = (E_curr - E_new) / max(E_curr, 1e-15)
                flat_w = w_cand
                mu = max(mu / dampconst, min_damp)
                step_accepted = True
                if rel_impr < 1e-9 and np.linalg.norm(delta_w) < 1e-9:
                    rel_plateau = True
                break
            else:
                mu *= dampconst

        if not step_accepted:
            break

        E_curr, JJ, g = _compute_jtj_and_gradient(X_norm, y_norm, flat_w, arch)
        history.append(E_curr)
        if rel_plateau:
            break

    weights, biases = _unpack_flat_params(flat_w, arch)
    return MLPFrictionModel(
        layer_sizes=arch,
        weights=weights,
        biases=biases,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        loss_history=history,
        backend_used="vectorized_lm",
    )


class _PyrennAdapterModel(MLPFrictionModel):
    """Thin wrapper around a trained `pyrenn` dictionary network satisfying `MLPFrictionModel`."""

    def __init__(self, layer_sizes: Tuple[int, ...], pyrenn_net: dict, loss_history: List[float]):
        super().__init__(
            layer_sizes=layer_sizes,
            weights=[],
            biases=[],
            x_min=np.zeros(layer_sizes[0]),
            x_max=np.ones(layer_sizes[0]),
            y_min=0.0,
            y_max=1.0,
            loss_history=loss_history,
            backend_used="pyrenn",
        )
        self._pyrenn_net = pyrenn_net

    @property
    def num_parameters(self) -> int:
        return int(self._pyrenn_net["N"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        out = prn.NNOut(X_arr.T, self._pyrenn_net)
        return np.asarray(out, dtype=np.float64).ravel()


@dataclass
class ArchitectureEvalRow:
    """One row of Table III comparing MLPNN structures."""

    architecture: Tuple[int, ...]
    num_hidden_layers: int
    train_rmse: float
    test_rmse: float
    val_rmse: float
    elapsed_sec: float


@dataclass
class FullSeparationJointResult:
    """End-to-end (Stage 1 WLS Gravity + Stage 2 LM-MLPNN Static Friction) result for one joint."""

    joint_index: int
    mlp_model: MLPFrictionModel
    pred_friction_all: np.ndarray     # (N,) MLPNN predicted static friction current
    pred_total_all: np.ndarray        # (N,) Stage 1 WLS gravity + Stage 2 MLPNN friction
    train_rmse: float
    test_rmse: float
    val_rmse: float
    train_r: float
    test_r: float


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson correlation coefficient R (as displayed in Fig. 6)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return 0.0
    return float(np.corrcoef(yt, yp)[0, 1])


def extract_mlp_inputs(positions: np.ndarray) -> np.ndarray:
    """Extract joint angles J2, J3, J4, J5 (columns 1..4) as MLPNN inputs (Section IV-C)."""
    pos = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    return pos[:, 1:5].copy()


def _train_single_arch_worker(args: tuple) -> ArchitectureEvalRow:
    idx_a, arch, X_all, y_all, train_idx, test_idx, val_idx, epochs, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    mdl = train_mlp_lm(
        X_train=X_all[train_idx],
        y_train=y_all[train_idx],
        layer_sizes=arch,
        epochs=epochs,
        seed=seed + idx_a,
        use_pyrenn_backend=False,
    )
    pred_all = mdl.predict(X_all)
    tr_rmse = float(np.sqrt(np.mean((y_all[train_idx] - pred_all[train_idx]) ** 2)))
    te_rmse = float(np.sqrt(np.mean((y_all[test_idx] - pred_all[test_idx]) ** 2)))
    va_rmse = float(np.sqrt(np.mean((y_all[val_idx] - pred_all[val_idx]) ** 2)))
    dt = time.perf_counter() - t0
    return ArchitectureEvalRow(
        architecture=tuple(arch),
        num_hidden_layers=len(arch) - 2,
        train_rmse=tr_rmse,
        test_rmse=te_rmse,
        val_rmse=va_rmse,
        elapsed_sec=dt,
    )


def evaluate_table3_architectures(
    positions: np.ndarray,
    wls_residual_target: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    val_idx: np.ndarray,
    architectures: Sequence[Tuple[int, ...]] = TABLE3_ARCHITECTURES,
    epochs: int = 1000,
    seed: int = 42,
    max_workers: Optional[int] = None,
) -> List[ArchitectureEvalRow]:
    """Run Table III structure selection benchmark across all 8 candidate MLPNN topologies."""
    X_all = extract_mlp_inputs(positions)
    y_all = np.asarray(wls_residual_target, dtype=np.float64).ravel()

    tasks = [
        (idx_a, tuple(arch), X_all, y_all, train_idx, test_idx, val_idx, epochs, seed)
        for idx_a, arch in enumerate(architectures)
    ]
    n_workers = max_workers or min(len(tasks), 4)
    if n_workers > 1 and epochs >= 100:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            rows = list(pool.map(_train_single_arch_worker, tasks))
    else:
        rows = [_train_single_arch_worker(t) for t in tasks]

    for idx_a, r in enumerate(rows):
        print(
            f"  [Table III {idx_a+1}/{len(rows)}] arch={r.architecture} | "
            f"Train={r.train_rmse:.4f}, Test={r.test_rmse:.4f}, Val={r.val_rmse:.4f} ({r.elapsed_sec:.1f}s)",
            flush=True,
        )
    return rows


def _train_single_joint_worker(args: tuple) -> Tuple[int, FullSeparationJointResult]:
    j, X_all, i_true, i_grav, train_idx, test_idx, val_idx, architecture, epochs, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    residual_j = i_true - i_grav
    mdl = train_mlp_lm(
        X_train=X_all[train_idx],
        y_train=residual_j[train_idx],
        layer_sizes=architecture,
        epochs=epochs,
        seed=seed + 100 * j,
        use_pyrenn_backend=False,
    )
    r_hat = mdl.predict(X_all)
    i_tot_hat = i_grav + r_hat

    tr_rmse = float(np.sqrt(np.mean((i_true[train_idx] - i_tot_hat[train_idx]) ** 2)))
    te_rmse = float(np.sqrt(np.mean((i_true[test_idx] - i_tot_hat[test_idx]) ** 2)))
    va_rmse = float(np.sqrt(np.mean((i_true[val_idx] - i_tot_hat[val_idx]) ** 2)))
    tr_r = pearson_r(i_true[train_idx], i_tot_hat[train_idx])
    te_r = pearson_r(i_true[test_idx], i_tot_hat[test_idx])

    return j, FullSeparationJointResult(
        joint_index=j,
        mlp_model=mdl,
        pred_friction_all=r_hat,
        pred_total_all=i_tot_hat,
        train_rmse=tr_rmse,
        test_rmse=te_rmse,
        val_rmse=va_rmse,
        train_r=tr_r,
        test_r=te_r,
    )


def run_stage2_all_joints(
    positions: np.ndarray,
    currents: np.ndarray,
    wls_gravity_predictions: Dict[int, np.ndarray],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    val_idx: np.ndarray,
    architecture: Tuple[int, ...] = OPTIMAL_ARCHITECTURE,
    epochs: int = 1000,
    seed: int = 42,
    max_workers: Optional[int] = None,
) -> Dict[int, FullSeparationJointResult]:
    """Train optimal 4-20-20-10-1 LM-MLPNN static friction models for all 6 joints (Table IV & Fig. 6/7)."""
    X_all = extract_mlp_inputs(positions)
    tasks = [
        (
            j,
            X_all,
            currents[:, j].copy(),
            wls_gravity_predictions[j].copy(),
            train_idx,
            test_idx,
            val_idx,
            architecture,
            epochs,
            seed,
        )
        for j in range(6)
    ]
    n_workers = max_workers or min(6, 3)
    results: Dict[int, FullSeparationJointResult] = {}
    if n_workers > 1 and epochs >= 100:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for j, res_j in pool.map(_train_single_joint_worker, tasks):
                results[j] = res_j
    else:
        for t in tasks:
            j, res_j = _train_single_joint_worker(t)
            results[j] = res_j

    for j in range(6):
        res_j = results[j]
        print(
            f"  [Stage 2 Joint #{j+1}] Train RMSE={res_j.train_rmse:.4f}, Test RMSE={res_j.test_rmse:.4f}, "
            f"Val RMSE={res_j.val_rmse:.4f}, R_test={res_j.test_r:.5f} "
            f"(iters={len(res_j.mlp_model.loss_history)-1})",
            flush=True,
        )
    return results
