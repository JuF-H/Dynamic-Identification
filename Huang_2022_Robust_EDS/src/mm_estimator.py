"""
Tukey Bisquare MM-Estimator (Fast-S initial scale & regression + IRLS M-estimation).
Implements Section IV.A, Equations (29)-(32) of Huang et al. (2022) and Andersen [28].
"""

from __future__ import annotations
import numpy as np


# Paper Section IV.A Eq. (30)-(31) constants for 50% breakdown point S-estimator
TUKEY_C0: float = 1.547
TUKEY_K: float = 0.199
# Standard 95% Gaussian asymptotic efficiency constant for MM Step-2 M-estimation (Andersen [28])
TUKEY_C1: float = 4.685


def tukey_rho(u: np.ndarray, c: float = TUKEY_C0) -> np.ndarray:
    """Tukey bisquare objective function rho(u) (Paper Eq. 31)."""
    u_arr = np.asarray(u, dtype=float)
    c2_6 = (c * c) / 6.0
    t = u_arr / c
    inside = np.abs(u_arr) <= c
    t_in = np.where(inside, t, 1.0)
    return np.where(inside, c2_6 * (1.0 - (1.0 - t_in * t_in) ** 3), c2_6)


def tukey_psi(u: np.ndarray, c: float = TUKEY_C1) -> np.ndarray:
    """Derivative psi(u) = rho'(u) of Tukey bisquare objective (Paper Eq. 32)."""
    u_arr = np.asarray(u, dtype=float)
    inside = np.abs(u_arr) <= c
    t_in = np.where(inside, u_arr / c, 1.0)
    return np.where(inside, u_arr * ((1.0 - t_in * t_in) ** 2), 0.0)


def tukey_s_weights(u: np.ndarray, c: float = TUKEY_C0) -> np.ndarray:
    """Weights w_i = rho(u_i) / u_i^2 appearing in Paper Eq. (30)."""
    u_arr = np.asarray(u, dtype=float)
    rho_val = tukey_rho(u_arr, c=c)
    u2 = u_arr * u_arr
    # Limit as u -> 0 of rho(u)/u^2 is 0.5
    return np.where(u2 > 1e-16, rho_val / np.maximum(u2, 1e-16), 0.5)


def tukey_m_weights(u: np.ndarray, c: float = TUKEY_C1) -> np.ndarray:
    """IRLS weights w_M(u) = psi(u) / u = (1 - (u/c)^2)^2 for |u| <= c else 0."""
    u_arr = np.asarray(u, dtype=float)
    inside = np.abs(u_arr) <= c
    t_in = np.where(inside, u_arr / c, 1.0)
    return np.where(inside, (1.0 - t_in * t_in) ** 2, 0.0)


def compute_m_scale(
    residuals: np.ndarray,
    c: float = TUKEY_C0,
    K: float = TUKEY_K,
    sigma_init: float | None = None,
    max_iter: int = 80,
    tol: float = 1e-7,
) -> float:
    """
    Solve the robust M-scale implicit equation (Paper Eq. 30):
        sigma_e = sqrt( (1 / (n * K)) * sum_{i=1}^n w_i * eps_i^2 )
    which is algebraically equivalent to (1/n) * sum_{i=1}^n rho(eps_i / sigma_e; c) = K.
    """
    eps = np.asarray(residuals, dtype=float).ravel()
    n = eps.size
    if n == 0:
        return 0.0

    abs_eps = np.abs(eps)
    med = float(np.median(abs_eps))
    if sigma_init is not None and sigma_init > 1e-14:
        sigma = float(sigma_init)
    elif med > 1e-14:
        sigma = med / 0.6744897501960817
    else:
        # More than 50% of residuals are near zero (e.g. exact noiseless synthetic test)
        max_val = float(np.max(abs_eps))
        if max_val <= 1e-14:
            return 0.0
        nonzero = abs_eps[abs_eps > 1e-14]
        if nonzero.size / n <= (K / ((c * c) / 6.0)):
            return 0.0
        sigma = float(np.median(nonzero)) / 0.6744897501960817

    for _ in range(max_iter):
        u = eps / sigma
        # Using w_i * eps_i^2 = sigma^2 * rho(u_i) directly avoids 0/0 at u_i = 0
        mean_rho = float(np.mean(tukey_rho(u, c=c)))
        if mean_rho <= 1e-20:
            return 0.0
        sigma_new = sigma * np.sqrt(mean_rho / K)
        if abs(sigma_new - sigma) <= tol * max(sigma, 1e-12):
            return float(sigma_new)
        sigma = float(sigma_new)

    return float(sigma)


def _weighted_lstsq(X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Solve weighted least squares min_eta sum_i weights[i] * (y_i - x_i eta)^2 stably and fast."""
    w = np.maximum(weights, 0.0)
    wx = X * w[:, None]
    gram = X.T @ wx
    rhs = wx.T @ y
    try:
        # Fast normal-equation Cholesky (X in RSIH is orthonormal U_{k1} with p <= 25)
        L = np.linalg.cholesky(gram)
        u = np.linalg.solve(L, rhs)
        return np.linalg.solve(L.T, u)
    except np.linalg.LinAlgError:
        sw = np.sqrt(w)
        eta, _, _, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        return eta


def fast_s_estimator(
    X: np.ndarray,
    y: np.ndarray,
    c0: float = TUKEY_C0,
    K: float = TUKEY_K,
    n_subsamples: int = 60,
    local_steps: int = 2,
    top_k: int = 3,
    max_refine_iter: int = 50,
    tol: float = 1e-6,
    seed: int = 2022,
) -> tuple[np.ndarray, float]:
    """
    Step 1 of MM-Estimator (Paper Eq. 30): Fast-S algorithm (Salibian-Barrera & Yohai 2006)
    to find initial regression estimate eta^(0) and minimum robust residual scale sigma_e.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape

    rng = np.random.default_rng(seed)
    candidates: list[np.ndarray] = []

    # Candidate 1: Standard OLS (optimal if clean)
    eta_ols, _, _, _ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
    candidates.append(eta_ols)

    # Candidate 2: Quantile-trimmed y candidate (fast deterministic outlier resistance)
    y_med = np.median(y_arr)
    y_mad = np.median(np.abs(y_arr - y_med)) / 0.6745 + 1e-12
    inlier_mask = np.abs(y_arr - y_med) <= 3.5 * y_mad
    if np.sum(inlier_mask) >= max(p + 2, int(0.4 * n)):
        eta_trim, _, _, _ = np.linalg.lstsq(X_arr[inlier_mask], y_arr[inlier_mask], rcond=None)
        candidates.append(eta_trim)

    # Fast-S screening pool (Salibian-Barrera & Yohai 2006): screen candidates on up to 2500 rows,
    # then refine top_k candidates to full precision on ALL n observations.
    if n > 2500:
        screen_idx = rng.choice(n, size=2500, replace=False)
        X_scr = X_arr[screen_idx]
        y_scr = y_arr[screen_idx]
    else:
        X_scr = X_arr
        y_scr = y_arr
    n_scr = X_scr.shape[0]

    # Random subsamples for high breakdown point (up to 50% gross outliers)
    sub_size = min(n_scr, max(p + 2, 2 * p + 2))
    for _ in range(n_subsamples):
        idx = rng.choice(n_scr, size=sub_size, replace=False)
        Xs = X_scr[idx]
        ys = y_scr[idx]
        eta_sub, _, rank_s, _ = np.linalg.lstsq(Xs, ys, rcond=None)
        if rank_s == p:
            candidates.append(eta_sub)

    # Fast local I-steps on screening set
    scored_candidates: list[tuple[float, np.ndarray]] = []
    for eta_c in candidates:
        eta_cur = eta_c
        res = y_scr - X_scr @ eta_cur
        sig = compute_m_scale(res, c=c0, K=K, max_iter=10, tol=1e-4)
        if sig <= 1e-13:
            # Verify on full dataset
            full_sig = compute_m_scale(y_arr - X_arr @ eta_cur, c=c0, K=K, max_iter=10, tol=1e-5)
            if full_sig <= 1e-13:
                return eta_cur, 0.0
        for _ in range(local_steps):
            if sig <= 1e-13:
                break
            w = tukey_m_weights(res / sig, c=c0)
            if np.count_nonzero(w > 1e-8) < p:
                break
            eta_next = _weighted_lstsq(X_scr, y_scr, w)
            res_next = y_scr - X_scr @ eta_next
            if float(np.mean(tukey_rho(res_next / sig, c=c0))) < K:
                sig = compute_m_scale(res_next, c=c0, K=K, sigma_init=sig, max_iter=10, tol=1e-4)
                eta_cur = eta_next
                res = res_next
            else:
                break
        scored_candidates.append((sig, eta_cur))

    scored_candidates.sort(key=lambda item: item[0])

    # Full refinement on top_k candidates
    best_sigma = float("inf")
    best_eta = eta_ols
    for sig_init, eta_init in scored_candidates[: max(1, top_k)]:
        eta_cur = eta_init.copy()
        sig_cur = compute_m_scale(y_arr - X_arr @ eta_cur, c=c0, K=K, sigma_init=sig_init)
        if sig_cur <= 1e-13:
            return eta_cur, 0.0
        for _ in range(max_refine_iter):
            res = y_arr - X_arr @ eta_cur
            w = tukey_m_weights(res / sig_cur, c=c0)
            if np.count_nonzero(w > 1e-8) < p:
                break
            eta_new = _weighted_lstsq(X_arr, y_arr, w)
            res_new = y_arr - X_arr @ eta_new
            sig_new = compute_m_scale(res_new, c=c0, K=K, sigma_init=sig_cur)
            if sig_new > sig_cur * (1.0 + 1e-7):
                break
            rel_change = np.linalg.norm(eta_new - eta_cur) / (np.linalg.norm(eta_cur) + 1e-12)
            eta_cur = eta_new
            sig_cur = sig_new
            if sig_cur <= 1e-13 or rel_change < tol:
                break

        if sig_cur < best_sigma:
            best_sigma = sig_cur
            best_eta = eta_cur

    return best_eta, float(best_sigma)


def mm_estimate(
    X: np.ndarray,
    y: np.ndarray,
    c0: float = TUKEY_C0,
    K: float = TUKEY_K,
    c1: float = TUKEY_C1,
    n_subsamples: int = 60,
    max_iter: int = 100,
    tol: float = 1e-6,
    seed: int = 2022,
    return_scale: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """
    MM_EST(X, Y) (Paper Section IV.A, Eq. 29-32):
      Step 1: High-breakdown S-estimator with Tukey bisquare (c0=1.547, K=0.199)
              yielding initial estimate eta^(0) and minimum robust scale sigma_e.
      Step 2: IRLS M-estimation keeping sigma_e fixed until percentage change converges.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    _, p = X_arr.shape

    eta_cur, sigma_e = fast_s_estimator(
        X_arr, y_arr, c0=c0, K=K, n_subsamples=n_subsamples, tol=tol, seed=seed
    )

    if sigma_e > 1e-13:
        c_m = max(c1, c0)
        obj_cur = float(np.sum(tukey_rho((y_arr - X_arr @ eta_cur) / sigma_e, c=c_m)))
        for _ in range(max_iter):
            res = y_arr - X_arr @ eta_cur
            w = tukey_m_weights(res / sigma_e, c=c_m)
            if np.count_nonzero(w > 1e-8) < p:
                break
            eta_next = _weighted_lstsq(X_arr, y_arr, w)
            obj_next = float(np.sum(tukey_rho((y_arr - X_arr @ eta_next) / sigma_e, c=c_m)))
            if obj_next > obj_cur * (1.0 + 1e-8):
                # Damped step if numerical roundoff occurs
                eta_next = 0.5 * (eta_cur + eta_next)
                obj_next = float(np.sum(tukey_rho((y_arr - X_arr @ eta_next) / sigma_e, c=c_m)))
                if obj_next > obj_cur:
                    break
            rel_diff = np.linalg.norm(eta_next - eta_cur) / (np.linalg.norm(eta_cur) + 1e-12)
            eta_cur = eta_next
            obj_cur = obj_next
            if rel_diff < tol:
                break

    if return_scale:
        return eta_cur, sigma_e
    return eta_cur
