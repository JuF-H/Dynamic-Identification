"""Standard & Base Dynamic Parameters, Bijective Mapping G, and Regressors W & Y.

Implements:
    - 66-D standard inertial parameter vector pi_s (11 per link: XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M, Ia)
    - 18-D friction parameter vector pi_f (Fv_1..6, Fc_1..6, B_1..6)
    - 58-D minimal base parameter set pi = [pi_b^T (40), pi_f^T (18)]^T matching Appendix Eq. (35)-(53)
    - 26-D complementary non-base inertial parameters pi_d and bijective 66x66 linear map G:
          [pi_b^T, pi_d^T]^T = G * pi_s,   pi_s = G^{-1} * [pi_b^T, pi_d^T]^T
    - Exact vectorized computation of standard inertial regressor W_s (M, 6, 66)
      and minimal regressor Y(q, dq, ddq; alpha) (M, 6, 58)
    - Subregressor column indices by physical quantity type (inertial Y_i, gravity Y_g, friction Y_f)
"""

from __future__ import annotations

import numpy as np
from .kinematics_dh import FOXBOT_SPEC, FoxbotSpecification, forward_kinematics_kinematic_state

# Per-link 11 standard inertial parameters ordering
LINK_INERTIAL_PARAM_NAMES = (
    "XX",
    "XY",
    "XZ",
    "YY",
    "YZ",
    "ZZ",
    "MX",
    "MY",
    "MZ",
    "M",
    "Ia",
)

N_LINKS = 6
N_STD_PER_LINK = 11
N_STD_INERTIAL = N_LINKS * N_STD_PER_LINK  # 66
N_BASE_INERTIAL = 40
N_NONBASE_INERTIAL = N_STD_INERTIAL - N_BASE_INERTIAL  # 26
N_FRICTION = 18
N_BASE_TOTAL = N_BASE_INERTIAL + N_FRICTION  # 58

# Subregressor column indices in Y (58 columns, 0-indexed) per Section IV-B (Eq. 34):
# - Y_i: links' 2nd-order inertia (pi_1..pi_26 -> idx 0..25) + rotors' inertia (pi_37..pi_40 -> idx 36..39)
# - Y_g: gravity / links' 1st moment components (pi_27..pi_36 -> idx 26..35)
# - Y_f: friction components (pi_41..pi_58 -> idx 40..57)
SUBREGRESSOR_IDX_INERTIA = np.array(list(range(0, 26)) + list(range(36, 40)), dtype=int)
SUBREGRESSOR_IDX_GRAVITY = np.array(list(range(26, 36)), dtype=int)
SUBREGRESSOR_IDX_FRICTION = np.array(list(range(40, 58)), dtype=int)


def std_idx(link_1based: int, param_name: str) -> int:
    """Return 0-based index into the 66-D standard inertial parameter vector pi_s."""
    assert 1 <= link_1based <= N_LINKS
    offset = LINK_INERTIAL_PARAM_NAMES.index(param_name)
    return (link_1based - 1) * N_STD_PER_LINK + offset


def get_standard_inertial_names() -> list[str]:
    """Return list of 66 standard inertial parameter names."""
    return [
        f"{name}{j}"
        for j in range(1, N_LINKS + 1)
        for name in LINK_INERTIAL_PARAM_NAMES
    ]


def get_base_parameter_names() -> list[str]:
    """Return list of 58 minimal parameter names pi_1 .. pi_58."""
    return [f"pi_{k}" for k in range(1, N_BASE_TOTAL + 1)]


def build_bijective_mapping_G(
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Construct the 66x66 bijective mapping matrix G and its inverse G_inv.

    Follows Appendix Eq. (35)-(53) of Han et al. (2020) for the first 40 rows (G_b),
    and selects 26 linearly independent complementary standard coordinates for G_d
    such that [pi_b^T, pi_d^T]^T = G @ pi_s is an exact invertible linear bijection.

    Returns:
        G: (66, 66) mapping matrix where G[:40] = G_b and G[40:] = G_d.
        G_inv: (66, 66) exact inverse of G.
        nonbase_names: List of 26 standard parameter names chosen as pi_d.
    """
    a2 = spec.a_mdh[1]  # 0.075
    a3 = spec.a_mdh[2]  # 0.270
    a4 = spec.a_mdh[3]  # 0.110
    d4 = spec.d_mdh[3]  # 0.306

    G_b = np.zeros((N_BASE_INERTIAL, N_STD_INERTIAL), dtype=np.float64)

    # pi_1 = sum_{2..6} M_j a2^2 + sum_{3..6} M_j a3^2 + sum_{4..6} M_j a4^2 + YY2 + YY3 + Ia1 + ZZ1
    for j in range(2, 7):
        G_b[0, std_idx(j, "M")] += a2**2
    for j in range(3, 7):
        G_b[0, std_idx(j, "M")] += a3**2
    for j in range(4, 7):
        G_b[0, std_idx(j, "M")] += a4**2
    G_b[0, std_idx(2, "YY")] = 1.0
    G_b[0, std_idx(3, "YY")] = 1.0
    G_b[0, std_idx(1, "Ia")] = 1.0
    G_b[0, std_idx(1, "ZZ")] = 1.0

    # pi_2 = -sum_{3..6} M_j a3^2 + XX2 - YY2
    for j in range(3, 7):
        G_b[1, std_idx(j, "M")] = -(a3**2)
    G_b[1, std_idx(2, "XX")] = 1.0
    G_b[1, std_idx(2, "YY")] = -1.0

    # pi_3 = XY2
    G_b[2, std_idx(2, "XY")] = 1.0

    # pi_4 = XZ2 - MZ3 * a3
    G_b[3, std_idx(2, "XZ")] = 1.0
    G_b[3, std_idx(3, "MZ")] = -a3

    # pi_5 = YZ2
    G_b[4, std_idx(2, "YZ")] = 1.0

    # pi_6 = sum_{3..6} M_j a3^2 + Ia2 + ZZ2
    for j in range(3, 7):
        G_b[5, std_idx(j, "M")] = a3**2
    G_b[5, std_idx(2, "Ia")] = 1.0
    G_b[5, std_idx(2, "ZZ")] = 1.0

    # pi_7 = 2*MZ4*d4 + sum_{4..6} M_j*(d4^2 - a4^2) + XX3 - YY3 + YY4
    G_b[6, std_idx(4, "MZ")] = 2.0 * d4
    for j in range(4, 7):
        G_b[6, std_idx(j, "M")] = d4**2 - a4**2
    G_b[6, std_idx(3, "XX")] = 1.0
    G_b[6, std_idx(3, "YY")] = -1.0
    G_b[6, std_idx(4, "YY")] = 1.0

    # pi_8 = XY3 - MZ4*a4 - sum_{4..6} M_j*a4*d4
    G_b[7, std_idx(3, "XY")] = 1.0
    G_b[7, std_idx(4, "MZ")] = -a4
    for j in range(4, 7):
        G_b[7, std_idx(j, "M")] = -a4 * d4

    # pi_9 = XZ3, pi_10 = YZ3
    G_b[8, std_idx(3, "XZ")] = 1.0
    G_b[9, std_idx(3, "YZ")] = 1.0

    # pi_11 = YY4 + ZZ3 + 2*MZ4*d4 + sum_{4..6} M_j*(a4^2 + d4^2)
    G_b[10, std_idx(4, "YY")] = 1.0
    G_b[10, std_idx(3, "ZZ")] = 1.0
    G_b[10, std_idx(4, "MZ")] = 2.0 * d4
    for j in range(4, 7):
        G_b[10, std_idx(j, "M")] = a4**2 + d4**2

    # pi_12 = XX4 - YY4 + YY5
    G_b[11, std_idx(4, "XX")] = 1.0
    G_b[11, std_idx(4, "YY")] = -1.0
    G_b[11, std_idx(5, "YY")] = 1.0

    # pi_13 = XY4, pi_14 = XZ4, pi_15 = YZ4
    G_b[12, std_idx(4, "XY")] = 1.0
    G_b[13, std_idx(4, "XZ")] = 1.0
    G_b[14, std_idx(4, "YZ")] = 1.0

    # pi_16 = YY5 + ZZ4
    G_b[15, std_idx(5, "YY")] = 1.0
    G_b[15, std_idx(4, "ZZ")] = 1.0

    # pi_17 = XX5 - YY5 + YY6
    G_b[16, std_idx(5, "XX")] = 1.0
    G_b[16, std_idx(5, "YY")] = -1.0
    G_b[16, std_idx(6, "YY")] = 1.0

    # pi_18 = XY5, pi_19 = XZ5, pi_20 = YZ5
    G_b[17, std_idx(5, "XY")] = 1.0
    G_b[18, std_idx(5, "XZ")] = 1.0
    G_b[19, std_idx(5, "YZ")] = 1.0

    # pi_21 = ZZ5 + YY6
    G_b[20, std_idx(5, "ZZ")] = 1.0
    G_b[20, std_idx(6, "YY")] = 1.0

    # pi_22 = XX6 - YY6
    G_b[21, std_idx(6, "XX")] = 1.0
    G_b[21, std_idx(6, "YY")] = -1.0

    # pi_23 = XY6, pi_24 = XZ6, pi_25 = YZ6, pi_26 = ZZ6
    G_b[22, std_idx(6, "XY")] = 1.0
    G_b[23, std_idx(6, "XZ")] = 1.0
    G_b[24, std_idx(6, "YZ")] = 1.0
    G_b[25, std_idx(6, "ZZ")] = 1.0

    # pi_27 = MX2 + sum_{3..6} M_j * a3
    G_b[26, std_idx(2, "MX")] = 1.0
    for j in range(3, 7):
        G_b[26, std_idx(j, "M")] = a3

    # pi_28 = MY2
    G_b[27, std_idx(2, "MY")] = 1.0

    # pi_29 = MX3 + sum_{4..6} M_j * a4
    G_b[28, std_idx(3, "MX")] = 1.0
    for j in range(4, 7):
        G_b[28, std_idx(j, "M")] = a4

    # pi_30 = MY3 + MZ4 + sum_{4..6} M_j * d4
    G_b[29, std_idx(3, "MY")] = 1.0
    G_b[29, std_idx(4, "MZ")] = 1.0
    for j in range(4, 7):
        G_b[29, std_idx(j, "M")] = d4

    # pi_31 = MX4
    G_b[30, std_idx(4, "MX")] = 1.0

    # pi_32 = MY4 - MZ5
    G_b[31, std_idx(4, "MY")] = 1.0
    G_b[31, std_idx(5, "MZ")] = -1.0

    # pi_33 = MX5
    G_b[32, std_idx(5, "MX")] = 1.0

    # pi_34 = MY5 + MZ6
    G_b[33, std_idx(5, "MY")] = 1.0
    G_b[33, std_idx(6, "MZ")] = 1.0

    # pi_35 = MX6, pi_36 = MY6
    G_b[34, std_idx(6, "MX")] = 1.0
    G_b[35, std_idx(6, "MY")] = 1.0

    # pi_37 = Ia3, pi_38 = Ia4, pi_39 = Ia5, pi_40 = Ia6
    G_b[36, std_idx(3, "Ia")] = 1.0
    G_b[37, std_idx(4, "Ia")] = 1.0
    G_b[38, std_idx(5, "Ia")] = 1.0
    G_b[39, std_idx(6, "Ia")] = 1.0

    # 26 complementary non-base inertial parameters pi_d
    nonbase_specs = [
        # Link 1 (10 params: all except ZZ1, since Ia1 + ZZ1 = pi_1)
        (1, "XX"), (1, "XY"), (1, "XZ"), (1, "YY"), (1, "YZ"),
        (1, "MX"), (1, "MY"), (1, "MZ"), (1, "M"), (1, "Ia"),
        # Link 2..6 masses (5 params)
        (2, "M"), (3, "M"), (4, "M"), (5, "M"), (6, "M"),
        # Link 2..6 axial first moments MZ (5 params)
        (2, "MZ"), (3, "MZ"), (4, "MZ"), (5, "MZ"), (6, "MZ"),
        # Link 2..6 grouped YY and Ia2 (6 params)
        (2, "YY"), (2, "Ia"), (3, "YY"), (4, "YY"), (5, "YY"), (6, "YY"),
    ]
    assert len(nonbase_specs) == N_NONBASE_INERTIAL == 26

    G_d = np.zeros((N_NONBASE_INERTIAL, N_STD_INERTIAL), dtype=np.float64)
    nonbase_names = []
    for row_i, (link_j, pname) in enumerate(nonbase_specs):
        G_d[row_i, std_idx(link_j, pname)] = 1.0
        nonbase_names.append(f"{pname}{link_j}")

    G = np.vstack([G_b, G_d])
    G_inv = np.linalg.inv(G)
    return G, G_inv, nonbase_names


# Precompute singleton mapping matrices for fast reuse
G_MATRIX, G_INV_MATRIX, NONBASE_PARAM_NAMES = build_bijective_mapping_G(FOXBOT_SPEC)
G_B_MATRIX = G_MATRIX[:N_BASE_INERTIAL, :]
G_INV_B = G_INV_MATRIX[:, :N_BASE_INERTIAL]  # (66, 40)
G_INV_D = G_INV_MATRIX[:, N_BASE_INERTIAL:]  # (66, 26)


def _dot_L_operator(v: np.ndarray) -> np.ndarray:
    """Linear operator B(v) of shape (M, 3, 6) such that L @ v == B(v) @ [XX, XY, XZ, YY, YZ, ZZ]^T."""
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    m = v.shape[0]
    B = np.zeros((m, 3, 6), dtype=np.float64)
    # Row 0: XX*vx + XY*vy + XZ*vz
    B[:, 0, 0] = vx
    B[:, 0, 1] = vy
    B[:, 0, 2] = vz
    # Row 1: XY*vx + YY*vy + YZ*vz
    B[:, 1, 1] = vx
    B[:, 1, 3] = vy
    B[:, 1, 4] = vz
    # Row 2: XZ*vx + YZ*vy + ZZ*vz
    B[:, 2, 2] = vx
    B[:, 2, 4] = vy
    B[:, 2, 5] = vz
    return B


def _skew_batch(v: np.ndarray) -> np.ndarray:
    """Batch skew-symmetric cross-product matrix [v]_x of shape (M, 3, 3) where [v]_x @ u = v x u."""
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    m = v.shape[0]
    S = np.zeros((m, 3, 3), dtype=np.float64)
    S[:, 0, 1] = -vz
    S[:, 0, 2] = vy
    S[:, 1, 0] = vz
    S[:, 1, 2] = -vx
    S[:, 2, 0] = -vy
    S[:, 2, 1] = vx
    return S


def compute_standard_inertial_regressor(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> np.ndarray:
    """Compute exact standard inertial regressor W_s(q, dq, ddq) of shape (M, 6, 66).

    For each link k in {1..6}, its rigid-body wrench expressed in frame {k} about origin O_k is linear
    in the 10 rigid-body parameters [XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M]^T:
        F_k = M_k * dv_k + domega_k x l_k + omega_k x (omega_k x l_k)
            = M_k * dv_k + ([domega_k]_x + [omega_k]_x^2) @ l_k
        N_k = L_k @ domega_k + omega_k x (L_k @ omega_k) + l_k x dv_k
            = (B(domega_k) + [omega_k]_x @ B(omega_k)) @ vec6(L_k) - [dv_k]_x @ l_k
    Backward wrench propagation from link k down to joint i <= k projects the Z-component of torque
    onto joint i, plus decoupled rotor/gear inertia torque Ia_k * ddq_k on joint k.

    Args:
        q: Joint positions of shape (M, 6) or (6,).
        dq: Joint velocities of shape (M, 6) or (6,).
        ddq: Joint accelerations of shape (M, 6) or (6,).
        spec: Robot kinematic specification.

    Returns:
        W_s: Array of shape (M, 6, 66) such that tau_inertial = W_s @ pi_s.
    """
    single_sample = np.ndim(q) == 1
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=np.float64))
    m, n = q_arr.shape

    kin = forward_kinematics_kinematic_state(q_arr, dq_arr, ddq_arr, spec)
    R_list = kin["R_prev_curr"]  # (6, M, 3, 3)
    p_list = kin["p_prev_curr"]  # (6, 3)
    omega = kin["omega"]         # (6, M, 3)
    domega = kin["domega"]       # (6, M, 3)
    dv = kin["dv"]               # (6, M, 3)

    W_s = np.zeros((m, n, N_STD_INERTIAL), dtype=np.float64)

    for k in range(n):
        col_start = k * N_STD_PER_LINK
        wk = omega[k]
        dwk = domega[k]
        dvk = dv[k]

        Sw = _skew_batch(wk)
        Sdw = _skew_batch(dwk)
        Sdv = _skew_batch(dvk)

        # Local force operator F_op: (M, 3, 11) and moment operator N_op: (M, 3, 11)
        F_op = np.zeros((m, 3, N_STD_PER_LINK), dtype=np.float64)
        N_op = np.zeros((m, 3, N_STD_PER_LINK), dtype=np.float64)

        # Columns 0..5: [XX, XY, XZ, YY, YZ, ZZ]
        Bw = _dot_L_operator(wk)
        Bdw = _dot_L_operator(dwk)
        N_op[:, :, 0:6] = Bdw + np.einsum("mij,mjk->mik", Sw, Bw)

        # Columns 6..8: [MX, MY, MZ]
        Sw2 = np.einsum("mij,mjk->mik", Sw, Sw)
        F_op[:, :, 6:9] = Sdw + Sw2
        N_op[:, :, 6:9] = -Sdv  # l_k x dv_k = - dv_k x l_k

        # Column 9: Mass M_k
        F_op[:, :, 9] = dvk

        # Project onto joint k directly: Z-axis component of N_op + rotor inertia Ia_k * ddq_k
        W_s[:, k, col_start : col_start + 10] += N_op[:, 2, :10]
        # Column 10: Rotor/gear total inertia Ia_k (decoupled motor-side approximation, Eq. 3)
        W_s[:, k, col_start + 10] += ddq_arr[:, k]

        # Propagate wrench of link k backward to ancestor joints i = k-1, ..., 0
        f_curr = F_op[:, :, :10]  # (M, 3, 10)
        n_curr = N_op[:, :, :10]  # (M, 3, 10)
        for i in range(k - 1, -1, -1):
            # Transform from frame {i+1} to frame {i} using R_{i, i+1} = R_list[i+1] and p_{i, i+1} = p_list[i+1]
            R_i_next = R_list[i + 1]  # (M, 3, 3)
            p_i_next = p_list[i + 1]  # (3,)

            f_prev = np.einsum("mab,mbp->map", R_i_next, f_curr)
            n_rot = np.einsum("mab,mbp->map", R_i_next, n_curr)
            # p x f_prev
            px, py, pz = p_i_next[0], p_i_next[1], p_i_next[2]
            p_skew = np.array(
                [[0.0, -pz, py], [pz, 0.0, -px], [-py, px, 0.0]], dtype=np.float64
            )
            p_cross_f = np.einsum("ab,mbp->map", p_skew, f_prev)
            n_prev = n_rot + p_cross_f

            W_s[:, i, col_start : col_start + 10] += n_prev[:, 2, :]
            f_curr = f_prev
            n_curr = n_prev

    if single_sample:
        return W_s[0]
    return W_s


def compute_friction_regressor(
    dq: np.ndarray,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 18-column friction regressor Y_f(dq; alpha) of shape (M, 6, 18).

    Follows Appendix ordering pi_{41..46} = Fv_{1..6}, pi_{47..52} = Fc_{1..6}, pi_{53..58} = B_{1..6}
    and Eq. (30):
        f_j = Fv_j * |dq_j|^{alpha_j} * sign(dq_j) + Fc_j * sign(dq_j) + B_j
    Note: When alpha_j == 1, |dq_j|^1 * sign(dq_j) == dq_j, degenerating smoothly to Eq. (2).
    """
    single_sample = np.ndim(dq) == 1
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    m, n = dq_arr.shape
    assert n == N_LINKS

    if alpha is None:
        alpha_arr = np.ones(n, dtype=np.float64)
    else:
        alpha_arr = np.asarray(alpha, dtype=np.float64).reshape(n)

    Y_f = np.zeros((m, n, N_FRICTION), dtype=np.float64)
    sgn = np.sign(dq_arr)
    abs_dq = np.abs(dq_arr)

    for j in range(n):
        # Fv_j column (pi_{41+j} -> local index j)
        if alpha_arr[j] == 1.0:
            Y_f[:, j, j] = dq_arr[:, j]
        else:
            Y_f[:, j, j] = (abs_dq[:, j] ** alpha_arr[j]) * sgn[:, j]
        # Fc_j column (pi_{47+j} -> local index 6 + j)
        Y_f[:, j, 6 + j] = sgn[:, j]
        # B_j column (pi_{53+j} -> local index 12 + j)
        Y_f[:, j, 12 + j] = 1.0

    if single_sample:
        return Y_f[0]
    return Y_f


def compute_minimal_regressor(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    alpha: np.ndarray | None = None,
    spec: FoxbotSpecification = FOXBOT_SPEC,
    G_inv_b: np.ndarray = G_INV_B,
) -> np.ndarray:
    """Compute minimal 58-column regressor Y(q, dq, ddq; alpha) of shape (M, 6, 58) or (6, 58)."""
    single_sample = np.ndim(q) == 1
    W_s = compute_standard_inertial_regressor(
        np.atleast_2d(q), np.atleast_2d(dq), np.atleast_2d(ddq), spec
    )
    # Y_inertial = W_s @ G_inv_b -> (M, 6, 40)
    Y_inertial = np.einsum("mjp,pb->mjb", W_s, G_inv_b)
    Y_f = compute_friction_regressor(np.atleast_2d(dq), alpha=alpha)
    Y = np.concatenate([Y_inertial, Y_f], axis=2)
    if single_sample:
        return Y[0]
    return Y


def stack_observation_matrix(
    Y_batch: np.ndarray,
    tau_batch: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Stack batched regressors (M, 6, 58) into observation matrix Y_obs (6M, 58) and T_obs (6M,).

    Matches Eq. (7) and Eq. (8): sample-major ordering [Y_1^T, Y_2^T, ..., Y_m^T]^T.
    """
    m, n, p = Y_batch.shape
    Y_obs = Y_batch.reshape(m * n, p)
    if tau_batch is None:
        return Y_obs, None
    T_obs = np.asarray(tau_batch, dtype=np.float64).reshape(m * n)
    return Y_obs, T_obs


def pseudo_inertia_matrix_from_link_std(pi_s_link: np.ndarray) -> np.ndarray:
    """Construct the 4x4 pseudo-inertia LMI matrix D_j(pi_s) in Eq. (15) & Eq. (23) for one link.

    Args:
        pi_s_link: 11-D standard inertial parameter vector for link j:
                   [XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M, Ia].

    Returns:
        D_j: 4x4 symmetric matrix [[0.5*tr(L)*I_3 - L, l], [l^T, M]].
    """
    XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M, _ = pi_s_link
    L = np.array([[XX, XY, XZ], [XY, YY, YZ], [XZ, YZ, ZZ]], dtype=np.float64)
    l_vec = np.array([[MX], [MY], [MZ]], dtype=np.float64)
    half_tr = 0.5 * (XX + YY + ZZ)
    top_left = half_tr * np.eye(3) - L
    D = np.block([[top_left, l_vec], [l_vec.T, np.array([[M]])]])
    return D


def check_physical_feasibility_standard(
    pi_s: np.ndarray,
    pi_f: np.ndarray | None = None,
    tol: float = 0.0,
) -> dict[str, object]:
    """Check physical feasibility of standard parameters pi_s (66,) and friction pi_f (18,)."""
    min_lmi_eigs = []
    ia_vals = []
    for j in range(N_LINKS):
        sub = pi_s[j * N_STD_PER_LINK : (j + 1) * N_STD_PER_LINK]
        D_j = pseudo_inertia_matrix_from_link_std(sub)
        eigs = np.linalg.eigvalsh(D_j)
        min_lmi_eigs.append(float(np.min(eigs)))
        ia_vals.append(float(sub[10]))

    feasible = all(ev > tol for ev in min_lmi_eigs) and all(ia > tol for ia in ia_vals)
    fric_ok = True
    if pi_f is not None:
        fv = pi_f[0:6]
        fc = pi_f[6:12]
        fric_ok = bool(np.all(fv > tol) and np.all(fc > tol))
        feasible = feasible and fric_ok

    return {
        "is_feasible": feasible,
        "min_lmi_eig_per_link": min_lmi_eigs,
        "global_min_lmi_eig": float(min(min_lmi_eigs)),
        "rotor_inertias": ia_vals,
        "friction_positive": fric_ok,
    }
