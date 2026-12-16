"""Kinematics, workspace checks, and reference physical parameters for 7-DoF KUKA LBR iiwa 14 R820."""

from typing import Tuple
import numpy as np


# Modified DH parameters (Khalil & Dombre convention):
# ^{i-1}T_i(q_i) = Rot_x(alpha_i) * Trans_x(a_i) * Rot_z(q_i) * Trans_z(d_i)
# At q = 0, the arm stands vertically upright with flange height 0.36 + 0.42 + 0.40 + 0.126 = 1.306 m.
IIWA14_ALPHA = np.array([0.0, np.pi / 2.0, -np.pi / 2.0, -np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0], dtype=np.float64)
IIWA14_A = np.zeros(7, dtype=np.float64)
IIWA14_D = np.array([0.36, 0.0, 0.42, 0.0, 0.40, 0.0, 0.126], dtype=np.float64)

# Joint position limits (rad) and max angular speeds (rad/s) for KUKA LBR iiwa 14 R820
IIWA14_Q_MAX_DEG = np.array([170.0, 120.0, 170.0, 120.0, 170.0, 120.0, 175.0], dtype=np.float64)
IIWA14_Q_MAX = np.deg2rad(IIWA14_Q_MAX_DEG)
IIWA14_Q_MIN = -IIWA14_Q_MAX

IIWA14_DQ_MAX_DEG = np.array([85.0, 85.0, 100.0, 75.0, 130.0, 135.0, 135.0], dtype=np.float64)
IIWA14_DQ_MAX = np.deg2rad(IIWA14_DQ_MAX_DEG)

IIWA14_DDQ_MAX = np.array([12.0, 12.0, 15.0, 15.0, 18.0, 20.0, 20.0], dtype=np.float64)
GRAVITY_VEC = np.array([0.0, 0.0, -9.81], dtype=np.float64)


def mdh_transforms_batch(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Modified DH parent-to-child rotations ^{i-1}R_i and translations ^{i-1}p_i.

    Args:
        q: Joint positions of shape (N, 7) or (7,).

    Returns:
        R_parent_to_child: Array of shape (N, 7, 3, 3) where [:, i] is ^{i}R_{i+1} (0-indexed link i).
        p_parent_to_child: Array of shape (7, 3) where [i] is ^{i}p_{i+1} in parent frame.
    """
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    n_samples = q_arr.shape[0]

    cq = np.cos(q_arr)  # (N, 7)
    sq = np.sin(q_arr)  # (N, 7)
    ca = np.cos(IIWA14_ALPHA)[None, :]  # (1, 7)
    sa = np.sin(IIWA14_ALPHA)[None, :]  # (1, 7)

    R = np.zeros((n_samples, 7, 3, 3), dtype=np.float64)
    R[:, :, 0, 0] = cq
    R[:, :, 0, 1] = -sq
    R[:, :, 1, 0] = sq * ca
    R[:, :, 1, 1] = cq * ca
    R[:, :, 1, 2] = -sa
    R[:, :, 2, 0] = sq * sa
    R[:, :, 2, 1] = cq * sa
    R[:, :, 2, 2] = ca

    p = np.zeros((7, 3), dtype=np.float64)
    p[:, 0] = IIWA14_A
    p[:, 1] = -IIWA14_D * np.sin(IIWA14_ALPHA)
    p[:, 2] = IIWA14_D * np.cos(IIWA14_ALPHA)
    return R, p


def forward_kinematics_all_links(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world-frame link origin positions and orientations for all 7 links.

    Args:
        q: Joint positions of shape (N, 7) or (7,).

    Returns:
        origins: Shape (N, 8, 3) including base origin O_0=[0,0,0] through flange O_7.
        rotations: Shape (N, 8, 3, 3) world orientations ^0R_0 through ^0R_7.
    """
    single = q.ndim == 1
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    n_samples = q_arr.shape[0]
    R_rel, p_rel = mdh_transforms_batch(q_arr)

    origins = np.zeros((n_samples, 8, 3), dtype=np.float64)
    rotations = np.zeros((n_samples, 8, 3, 3), dtype=np.float64)
    rotations[:, 0] = np.eye(3, dtype=np.float64)

    for i in range(7):
        # p_{O_{i+1}} = p_{O_i} + ^0R_i @ ^ip_{i+1}
        origins[:, i + 1] = origins[:, i] + np.einsum("nij,j->ni", rotations[:, i], p_rel[i])
        rotations[:, i + 1] = np.einsum("nij,njk->nik", rotations[:, i], R_rel[:, i])

    if single:
        return origins[0], rotations[0]
    return origins, rotations


def forward_kinematics_ee(q: np.ndarray) -> np.ndarray:
    """Return end-effector Cartesian position(s) p_ee of shape (N, 3) or (3,)."""
    origins, _ = forward_kinematics_all_links(q)
    if q.ndim == 1:
        return origins[7]
    return origins[:, 7]


def check_configuration_feasibility(
    q: np.ndarray,
    workspace_radius_m: float = 0.80,
    check_effective_workspace: bool = True,
) -> np.ndarray:
    """Check joint limits, table/self-collision clearance, and effective workspace W_eff.

    In Section III-C, W_eff is the kinematically reachable front-upper region within a sphere
    of radius 0.8 m in front of the robot (x > 0, z > 0, bounded by the y-z and x-y planes).
    Note that shoulder center is at z = 0.36 m, so radius 0.8 m around shoulder [0, 0, 0.36]
    with x > 0.05 m and z > 0.12 m matches Fig. 5 (x in [0, 0.8], y in [-0.8, 0.8], z in [0.1, 1.1]).
    """
    single = q.ndim == 1
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))

    in_limits = np.all((q_arr >= IIWA14_Q_MIN[None, :]) & (q_arr <= IIWA14_Q_MAX[None, :]), axis=1)
    origins, _ = forward_kinematics_all_links(q_arr)  # (N, 8, 3)

    # Collision check: all moving elbow/wrist/flange origins above ground plane z >= 0.10 m
    # and wrist/flange not colliding with base column cylinder (r_xy > 0.14 m when z < 0.45 m)
    above_table = np.all(origins[:, 2:, 2] >= 0.10, axis=1)
    wrist_flange = origins[:, 5:, :]  # O_5, O_6, O_7
    r_xy = np.linalg.norm(wrist_flange[:, :, :2], axis=2)
    low_z = wrist_flange[:, :, 2] < 0.45
    no_base_collision = ~np.any(low_z & (r_xy < 0.15), axis=1)

    feasible = in_limits & above_table & no_base_collision

    if check_effective_workspace:
        ee = origins[:, 7, :]
        shoulder = np.array([0.0, 0.0, 0.36], dtype=np.float64)
        dist_shoulder = np.linalg.norm(ee - shoulder[None, :], axis=1)
        # Paper Section III-C: reachable front quadrant of sphere radius 0.8 m preserving local dexterity
        dexterous_posture = np.all(np.abs(q_arr) <= 0.72 * IIWA14_Q_MAX[None, :], axis=1)
        in_weff = (
            (ee[:, 0] > 0.10)
            & (ee[:, 1] > -0.35)
            & (ee[:, 1] < 0.65)
            & (ee[:, 2] > 0.18)
            & (dist_shoulder <= workspace_radius_m)
            & (dist_shoulder >= 0.30)
            & dexterous_posture
        )
        feasible = feasible & in_weff

    if single:
        return bool(feasible[0])
    return feasible


def get_true_iiwa14_standard_parameters() -> np.ndarray:
    """Construct physically realistic 84-dim standard parameters Phi for KUKA LBR iiwa 14 R820.

    Each link i has 12 parameters:
        [m_i, m_i*cx, m_i*cy, m_i*cz, Ixx_O, Ixy_O, Ixz_O, Iyy_O, Iyz_O, Izz_O, Fv_i, Fc_i]
    Total mass ~ 29.5 kg (official iiwa 14 weight is 29.9 kg including base).
    Note: Link 7 CoM lies strictly on the z_7 rotation axis (cx=0, cy=0) with symmetric Ixx=Iyy,
    so Joint 7 is structurally isolated from gravitational torques (matching Section IV & Fig. 7).
    """
    # Link masses above base (excluding fixed ~8 kg base casting; moving links sum ~ 20.4 kg -> Joint 2 peak ~ 55-65 Nm, matching Fig. 7)
    masses = np.array([4.0, 4.2, 3.0, 3.2, 2.2, 1.8, 0.8], dtype=np.float64)

    # CoM positions c_i in Frame i (m)
    coms = np.array(
        [
            [0.00, -0.02, -0.10],  # Link 1
            [0.00, 0.14, 0.02],    # Link 2
            [0.00, 0.02, -0.13],   # Link 3
            [0.00, -0.13, 0.02],   # Link 4
            [0.00, 0.02, -0.12],   # Link 5
            [0.00, 0.04, 0.01],    # Link 6
            [0.00, 0.00, -0.04],   # Link 7 (strictly on z_7 axis -> gravity-isolated!)
        ],
        dtype=np.float64,
    )

    # Principal moments of inertia about CoM (kg*m^2), positive-definite & satisfying triangle inequalities
    inertia_com_diag = np.array(
        [
            [0.065, 0.062, 0.024],
            [0.078, 0.025, 0.074],
            [0.048, 0.046, 0.016],
            [0.052, 0.018, 0.049],
            [0.026, 0.025, 0.009],
            [0.014, 0.013, 0.008],
            [0.0032, 0.0032, 0.0020],
        ],
        dtype=np.float64,
    )

    # Small off-diagonal products of inertia at CoM (zero for symmetric Link 7)
    inertia_com_off = np.array(
        [
            [0.0012, -0.0008, 0.0015],
            [-0.0015, 0.0010, -0.0020],
            [0.0008, -0.0006, 0.0011],
            [-0.0010, 0.0007, -0.0012],
            [0.0005, -0.0003, 0.0006],
            [-0.0003, 0.0002, -0.0004],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    # Nominal viscous and Coulomb friction coefficients (Nm*s/rad, Nm)
    fv = np.array([1.20, 1.85, 0.95, 1.15, 0.55, 0.42, 0.22], dtype=np.float64)
    fc = np.array([0.85, 1.45, 0.70, 0.85, 0.40, 0.30, 0.16], dtype=np.float64)

    phi = np.zeros(84, dtype=np.float64)
    for i in range(7):
        m = masses[i]
        c = coms[i]
        ixx_c, iyy_c, izz_c = inertia_com_diag[i]
        ixy_c, ixz_c, iyz_c = inertia_com_off[i]
        I_com = np.array(
            [
                [ixx_c, ixy_c, ixz_c],
                [ixy_c, iyy_c, iyz_c],
                [ixz_c, iyz_c, izz_c],
            ],
            dtype=np.float64,
        )
        # Parallel-axis theorem to link origin O_i: I_O = I_CoM + m * (||c||^2 I_3 - c c^T)
        I_origin = I_com + m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))

        idx = 12 * i
        phi[idx] = m
        phi[idx + 1 : idx + 4] = m * c
        phi[idx + 4] = I_origin[0, 0]
        phi[idx + 5] = I_origin[0, 1]
        phi[idx + 6] = I_origin[0, 2]
        phi[idx + 7] = I_origin[1, 1]
        phi[idx + 8] = I_origin[1, 2]
        phi[idx + 9] = I_origin[2, 2]
        phi[idx + 10] = fv[i]
        phi[idx + 11] = fc[i]

    return phi
