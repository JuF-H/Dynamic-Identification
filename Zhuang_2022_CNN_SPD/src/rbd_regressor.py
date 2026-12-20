"""6-DoF rigid-body dynamics (RBD) full regressor Y and minimal base parameter reduction (Eqs. 1-8)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import qr

from .kinematics import RobotDHConfig, sdh_transform_batch

GRAVITY_MPS2 = 9.81


def _link_wrench_basis_batch(
    omega: np.ndarray,
    domega: np.ndarray,
    acc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build linear operators mapping 10 link barycentric parameters to net force and moment at O_i.

    Parameter order per link (Eq. 7):
        delta_im = [m, l_x, l_y, l_z, L_xx, L_xy, L_xz, L_yy, L_yz, L_zz]^T
        where l = m * r_C and L is inertia tensor about link frame origin O_i.

    For batch size N:
        f_net = m * acc + domega x l + omega x (omega x l) -> F_op @ delta_im, F_op: (N, 3, 10)
        n_net = L * domega + omega x (L * omega) + l x acc -> N_op @ delta_im, N_op: (N, 3, 10)
    """
    n = omega.shape[0]
    wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
    dwx, dwy, dwz = domega[:, 0], domega[:, 1], domega[:, 2]
    ax, ay, az = acc[:, 0], acc[:, 1], acc[:, 2]

    F_op = np.zeros((n, 3, 10), dtype=np.float64)
    # Column 0: m * acc
    F_op[:, :, 0] = acc

    # Columns 1..3: [domega]_x + [omega]_x [omega]_x applied to [l_x, l_y, l_z]^T
    F_op[:, 0, 1] = -(wy * wy + wz * wz)
    F_op[:, 0, 2] = -dwz + wx * wy
    F_op[:, 0, 3] = dwy + wx * wz

    F_op[:, 1, 1] = dwz + wx * wy
    F_op[:, 1, 2] = -(wx * wx + wz * wz)
    F_op[:, 1, 3] = -dwx + wy * wz

    F_op[:, 2, 1] = -dwy + wx * wz
    F_op[:, 2, 2] = dwx + wy * wz
    F_op[:, 2, 3] = -(wx * wx + wy * wy)

    N_op = np.zeros((n, 3, 10), dtype=np.float64)
    # Columns 1..3: l x acc = -[acc]_x * l
    N_op[:, 0, 2] = az
    N_op[:, 0, 3] = -ay
    N_op[:, 1, 1] = -az
    N_op[:, 1, 3] = ax
    N_op[:, 2, 1] = ay
    N_op[:, 2, 2] = -ax

    # Columns 4..9: [L_xx, L_xy, L_xz, L_yy, L_yz, L_zz]
    # L * domega:
    #   x: dwx*Lxx + dwy*Lxy + dwz*Lxz
    #   y: dwx*Lxy + dwy*Lyy + dwz*Lyz
    #   z: dwx*Lxz + dwy*Lyz + dwz*Lzz
    # omega x (L * omega):
    #   Let u = L * omega = [wx*Lxx + wy*Lxy + wz*Lxz, wx*Lxy + wy*Lyy + wz*Lyz, wx*Lxz + wy*Lyz + wz*Lzz]
    #   (omega x u)_x = wy*u_z - wz*u_y
    #   (omega x u)_y = wz*u_x - wx*u_z
    #   (omega x u)_z = wx*u_y - wy*u_x
    N_op[:, 0, 4] = dwx
    N_op[:, 0, 5] = dwy - wx * wz
    N_op[:, 0, 6] = dwz + wx * wy
    N_op[:, 0, 7] = -wy * wz
    N_op[:, 0, 8] = wy * wy - wz * wz
    N_op[:, 0, 9] = wy * wz

    N_op[:, 1, 4] = wx * wz
    N_op[:, 1, 5] = dwx + wy * wz
    N_op[:, 1, 6] = wz * wz - wx * wx
    N_op[:, 1, 7] = dwy
    N_op[:, 1, 8] = dwz - wx * wy
    N_op[:, 1, 9] = -wx * wz

    N_op[:, 2, 4] = -wx * wy
    N_op[:, 2, 5] = wx * wx - wy * wy
    N_op[:, 2, 6] = dwx - wy * wz
    N_op[:, 2, 7] = wx * wy
    N_op[:, 2, 8] = dwy + wx * wz
    N_op[:, 2, 9] = dwz

    return F_op, N_op


def compute_full_regressor(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    dh: RobotDHConfig | None = None,
    gravity: float = GRAVITY_MPS2,
    include_friction: bool = True,
    sign_smooth_eps: float | None = None,
) -> np.ndarray:
    """Compute full standard dynamic regressor matrix Y(q, dq, ddq) in vectorized batch mode.

    Parameter ordering per link i = 1..6 (Eqs. 5-8):
        If include_friction=True (12 params/link -> 72 total):
            [m_i, l_ix, l_iy, l_iz, L_ixx, L_ixy, L_ixz, L_iyy, L_iyz, L_izz, k_i1(Coulomb), k_i2(viscous)]
        If include_friction=False (10 params/link -> 60 total):
            [m_i, l_ix, l_iy, l_iz, L_ixx, L_ixy, L_ixz, L_iyy, L_iyz, L_izz]

    Args:
        q, dq, ddq: (N, 6) or (6,) arrays.
        sign_smooth_eps: if None, uses exact np.sign(dq) as in Eq. (2); otherwise tanh(dq / eps).

    Returns:
        Y: (N, 6, 72) [or (6, 72) if 1D input] when include_friction=True; 60 cols if False.
    """
    if dh is None:
        dh = RobotDHConfig.zhuang2022_6dof()

    q_arr = np.asarray(q, dtype=np.float64)
    dq_arr = np.asarray(dq, dtype=np.float64)
    ddq_arr = np.asarray(ddq, dtype=np.float64)
    single = q_arr.ndim == 1
    if single:
        q_arr = q_arr[None, :]
        dq_arr = dq_arr[None, :]
        ddq_arr = ddq_arr[None, :]

    n = q_arr.shape[0]
    stride = 12 if include_friction else 10
    total_params = 6 * stride

    R_rel_list: list[np.ndarray] = []
    p_rel_list: list[np.ndarray] = []
    omega_list: list[np.ndarray] = []
    domega_list: list[np.ndarray] = []
    acc_list: list[np.ndarray] = []

    omega_prev = np.zeros((n, 3), dtype=np.float64)
    domega_prev = np.zeros((n, 3), dtype=np.float64)
    acc_prev = np.zeros((n, 3), dtype=np.float64)
    acc_prev[:, 2] = gravity  # Base acceleration upward (+Z_0) accounts for downward gravity -g

    z0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Forward kinematics recursion i = 0..5
    for i in range(6):
        R_rel, p_rel = sdh_transform_batch(
            q_arr[:, i],
            dh.alpha_rad[i],
            dh.a_m[i],
            dh.d_m[i],
            dh.theta0_rad[i],
        )
        R_T = np.swapaxes(R_rel, 1, 2)  # {}^{i}R_{i-1}

        dq_z = dq_arr[:, i : i + 1] * z0
        ddq_z = ddq_arr[:, i : i + 1] * z0

        omega_in_prev = omega_prev + dq_z
        domega_in_prev = domega_prev + ddq_z + np.cross(omega_prev, dq_z)

        omega_i = np.einsum("nij,nj->ni", R_T, omega_in_prev)
        domega_i = np.einsum("nij,nj->ni", R_T, domega_in_prev)

        # Constant displacement from O_{i-1} to O_i expressed in frame O_i
        r_fixed_i = np.array(
            [
                dh.a_m[i],
                dh.d_m[i] * np.sin(dh.alpha_rad[i]),
                dh.d_m[i] * np.cos(dh.alpha_rad[i]),
            ],
            dtype=np.float64,
        )
        acc_base_i = np.einsum("nij,nj->ni", R_T, acc_prev)
        acc_i = (
            acc_base_i
            + np.cross(domega_i, r_fixed_i)
            + np.cross(omega_i, np.cross(omega_i, r_fixed_i))
        )

        R_rel_list.append(R_rel)
        p_rel_list.append(p_rel)
        omega_list.append(omega_i)
        domega_list.append(domega_i)
        acc_list.append(acc_i)

        omega_prev = omega_i
        domega_prev = domega_i
        acc_prev = acc_i

    # Build regressor columns by propagating each link's 10-parameter basis backward to upstream joints
    Y = np.zeros((n, 6, total_params), dtype=np.float64)

    for j in range(6):
        col_start = j * stride
        F_op, N_op = _link_wrench_basis_batch(omega_list[j], domega_list[j], acc_list[j])
        # Propagate wrench operator from frame O_j upstream to O_{i-1} for i = j down to 0
        F_curr = F_op  # at O_j in frame O_j, shape (N, 3, 10)
        N_curr = N_op  # at O_j in frame O_j, shape (N, 3, 10)

        for i in range(j, -1, -1):
            R_rel = R_rel_list[i]  # {}^{i-1}R_i, (N, 3, 3)
            p_rel = p_rel_list[i]  # {}^{i-1}p_i, (N, 3)

            F_prev = np.einsum("nab,nbp->nap", R_rel, F_curr)
            N_rot = np.einsum("nab,nbp->nap", R_rel, N_curr)
            # p_rel x F_prev for each of the 10 parameter columns
            pxF = np.empty_like(F_prev)
            pxF[:, 0, :] = p_rel[:, 1:2] * F_prev[:, 2, :] - p_rel[:, 2:3] * F_prev[:, 1, :]
            pxF[:, 1, :] = p_rel[:, 2:3] * F_prev[:, 0, :] - p_rel[:, 0:1] * F_prev[:, 2, :]
            pxF[:, 2, :] = p_rel[:, 0:1] * F_prev[:, 1, :] - p_rel[:, 1:2] * F_prev[:, 0, :]

            N_prev = N_rot + pxF
            # Joint i torque is projection onto z_{i-1} = [0, 0, 1]^T
            Y[:, i, col_start : col_start + 10] = N_prev[:, 2, :]

            F_curr = F_prev
            N_curr = N_prev

        if include_friction:
            if sign_smooth_eps is None:
                Y[:, j, col_start + 10] = np.sign(dq_arr[:, j])
            else:
                Y[:, j, col_start + 10] = np.tanh(dq_arr[:, j] / sign_smooth_eps)
            Y[:, j, col_start + 11] = dq_arr[:, j]

    if single:
        return Y[0]
    return Y


def compute_rbd_torque_from_full_params(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    delta_full: np.ndarray,
    dh: RobotDHConfig | None = None,
    gravity: float = GRAVITY_MPS2,
    include_friction: bool = True,
) -> np.ndarray:
    """Compute RBD joint torques tau = Y(q, dq, ddq) @ delta_full."""
    Y = compute_full_regressor(
        q,
        dq,
        ddq,
        dh=dh,
        gravity=gravity,
        include_friction=include_friction,
    )
    if Y.ndim == 2:
        return Y @ delta_full
    return np.einsum("nij,j->ni", Y, delta_full)


@dataclass
class BaseParameterReducer:
    """Numerical QR base parameter reduction (Gautier 1990) mapping full delta (72) -> minimal pi_tilde (n_b).

    Attributes:
        n_full: dimension of full parameter vector (72 with friction, 60 without).
        n_base: dimension of minimal base parameter vector (48 with friction, 36 without).
        indep_cols: indices of independent columns selected from Y.
        K_b: (n_base, n_full) projection matrix such that pi_tilde = K_b @ delta and Y = Y_tilde @ K_b.
        include_friction: whether friction parameters are included.
    """

    n_full: int
    n_base: int
    indep_cols: np.ndarray
    K_b: np.ndarray
    include_friction: bool = True

    @classmethod
    def build(
        cls,
        dh: RobotDHConfig | None = None,
        include_friction: bool = True,
        n_samples: int = 400,
        tol: float = 1e-8,
        seed: int = 42,
    ) -> "BaseParameterReducer":
        """Construct minimal base parameter mapping via column-pivoted QR on random robot states."""
        if dh is None:
            dh = RobotDHConfig.zhuang2022_6dof()

        rng = np.random.default_rng(seed)
        q_rand = rng.uniform(-np.pi, np.pi, size=(n_samples, 6))
        dq_rand = rng.uniform(-2.0, 2.0, size=(n_samples, 6))
        ddq_rand = rng.uniform(-5.0, 5.0, size=(n_samples, 6))

        Y_samples = compute_full_regressor(
            q_rand,
            dq_rand,
            ddq_rand,
            dh=dh,
            include_friction=include_friction,
        )
        n_full = Y_samples.shape[2]
        W = Y_samples.reshape(-1, n_full)

        # Column-pivoted QR decomposition: W[:, piv] = Q @ R
        _, R, piv = qr(W, mode="economic", pivoting=True)
        diag_abs = np.abs(np.diag(R))
        rank = int(np.sum(diag_abs > tol * diag_abs[0]))

        R1 = R[:rank, :rank]
        R2 = R[:rank, rank:]
        beta = np.linalg.solve(R1, R2)  # (rank, n_full - rank)

        # Zero out numerical noise below 1e-12
        beta[np.abs(beta) < 1e-12] = 0.0

        indep_cols = piv[:rank]
        dep_cols = piv[rank:]

        K_b = np.zeros((rank, n_full), dtype=np.float64)
        K_b[np.arange(rank), indep_cols] = 1.0
        K_b[:, dep_cols] = beta

        return cls(
            n_full=n_full,
            n_base=rank,
            indep_cols=indep_cols,
            K_b=K_b,
            include_friction=include_friction,
        )

    def reduce_regressor(self, Y_full: np.ndarray) -> np.ndarray:
        """Extract minimal base regressor Y_tilde from full regressor Y_full."""
        return Y_full[..., self.indep_cols]

    def compute_base_regressor(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        dh: RobotDHConfig | None = None,
    ) -> np.ndarray:
        """Directly compute minimal base regressor Y_tilde(q, dq, ddq)."""
        Y_full = compute_full_regressor(
            q,
            dq,
            ddq,
            dh=dh,
            include_friction=self.include_friction,
        )
        return self.reduce_regressor(Y_full)

    def project_full_to_base(self, delta_full: np.ndarray) -> np.ndarray:
        """Compute pi_tilde = K_b @ delta_full."""
        return self.K_b @ np.asarray(delta_full, dtype=np.float64)

    def friction_column_indices_in_full(self) -> tuple[np.ndarray, np.ndarray]:
        """Return indices of Coulomb (k_i1) and viscous (k_i2) friction parameters in 72-dim delta."""
        if not self.include_friction:
            raise ValueError("Reducer was built without friction parameters.")
        coulomb_idx = np.array([12 * i + 10 for i in range(6)], dtype=int)
        viscous_idx = np.array([12 * i + 11 for i in range(6)], dtype=int)
        return coulomb_idx, viscous_idx
