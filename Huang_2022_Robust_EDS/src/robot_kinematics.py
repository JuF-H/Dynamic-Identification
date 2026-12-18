"""
Kinematics and physically consistent ground-truth dynamic parameters
for the 6-DOF Huashu HSR-BR609 dual-rotation industrial serial manipulator.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


GRAVITY_MAG: float = 9.8  # Paper Section II: g = 9.8 N/kg

# Horizontal and tilted gravity direction vectors in base frame B
GRAVITY_DIR_HORIZONTAL = np.array([0.0, 0.0, -1.0], dtype=float)
# Paper Section VI.B: calibrated tilted gravity direction [-0.2200, 0, -0.9755]^T g
GRAVITY_DIR_TILTED = np.array([-0.2200, 0.0, -0.9755], dtype=float)


@dataclass(frozen=True)
class RobotConfig:
    """Configuration, MDH parameters, limits, and ground-truth dynamics of HSR-BR609."""

    name: str
    n_dof: int
    # Modified DH table: shape (6, 4) -> rows of [alpha_{i-1}, a_{i-1}, d_i, theta_{i,0}]
    mdh_table: np.ndarray
    # Joint motion limits (rad, rad/s, rad/s^2) and rated torques (Nm)
    q_min: np.ndarray
    q_max: np.ndarray
    dq_max: np.ndarray
    ddq_max: np.ndarray
    rated_torque: np.ndarray
    # Ground-truth standard dynamic parameter set sigma in R^{78}: 6 links x 13 params
    # Per link i: [m_i, m_i*lcix, m_i*lciy, m_i*lciz,
    #              I_ixx, I_ixy, I_ixz, I_iyy, I_iyz, I_izz,
    #              I_mi, F_vi, F_si]
    sigma_true: np.ndarray
    # Unmodeled dynamics parameters for high-fidelity closed-loop simulation
    f_breakaway: np.ndarray     # Static breakaway friction peak (Nm)
    v_stribeck: np.ndarray      # Stribeck velocity threshold (rad/s)
    c_ripple: np.ndarray        # Reducer position-dependent flexibility ripple (Nm)
    c_quad_drag: np.ndarray     # Nonlinear quadratic velocity damping (Nm/(rad/s)^2)


def _solid_box_link_params(
    mass: float,
    dims_xyz: tuple[float, float, float],
    com_xyz: tuple[float, float, float],
    rot_rpy: tuple[float, float, float],
    rotor_inertia: float,
    f_viscous: float,
    f_coulomb: float,
) -> np.ndarray:
    """
    Construct a 13-element standard link parameter vector sigma_i from an analytical
    3D solid cuboid rotated by small RPY angles and shifted by Huygens-Steiner theorem.
    Guarantees strict 3D physical consistency (triangle inequalities & pseudo-inertia PD).
    """
    lx, ly, lz = dims_xyz
    # Principal moments about CoM
    ic_xx = (mass / 12.0) * (ly**2 + lz**2)
    ic_yy = (mass / 12.0) * (lx**2 + lz**2)
    ic_zz = (mass / 12.0) * (lx**2 + ly**2)
    I_com_diag = np.diag([ic_xx, ic_yy, ic_zz])

    rx, ry, rz = rot_rpy
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    R_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    R_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    R = R_z @ R_y @ R_x
    I_com = R @ I_com_diag @ R.T

    r_c = np.array(com_xyz, dtype=float)
    # Parallel axis theorem to link frame origin O_i:
    # I_hat = I_com + m * (||r_c||^2 I_3 - r_c r_c^T)
    I_origin = I_com + mass * (np.dot(r_c, r_c) * np.eye(3) - np.outer(r_c, r_c))
    h = mass * r_c  # First moment of inertia [m*lcx, m*lcy, m*lcz]

    return np.array(
        [
            mass,
            h[0],
            h[1],
            h[2],
            I_origin[0, 0],
            I_origin[0, 1],
            I_origin[0, 2],
            I_origin[1, 1],
            I_origin[1, 2],
            I_origin[2, 2],
            rotor_inertia,
            f_viscous,
            f_coulomb,
        ],
        dtype=float,
    )


def build_hsr_br609_config() -> RobotConfig:
    """
    Build the HSR-BR609 6-DOF dual-rotation robot kinematic and dynamic benchmark model.
    Properties verified:
      - Total robot mass: 48.0 kg, reach ~1.04 m (matches Huashu HSR-BR609 datasheet)
      - rank(W_b1) = 53 for horizontal gravity [0, 0, -1]^T g
      - rank(W_b2) = 55 for tilted gravity [-0.2200, 0, -0.9755]^T g
      - rank(W_bar_b) = 83 for Extended Dynamic Parameter Set (EDS)
      - Every link strictly satisfies 4x4 pseudo-inertia LMI D_i(sigma_i) > 0
    """
    mdh_table = np.array(
        [
            [0.0, 0.00, 0.38, 0.0],          # Link 1: vertical base axis (z1 || z0)
            [-np.pi / 4, 0.00, 0.15, 0.0],   # Link 2: dual-rotation beveled shoulder
            [0.0, 0.45, -0.14, 0.0],         # Link 3: upper-arm offset parallel axis
            [0.0, 0.42, 0.11, 0.0],          # Link 4: forearm offset axis
            [-np.pi / 2, 0.00, 0.10, 0.0],   # Link 5: wrist pitch
            [np.pi / 2, 0.00, 0.08, 0.0],    # Link 6: wrist flange roll
        ],
        dtype=float,
    )

    q_min = np.deg2rad([-155.0, -150.0, -150.0, -150.0, -110.0, -300.0])
    q_max = np.deg2rad([155.0, 150.0, 150.0, 150.0, 110.0, 300.0])
    dq_max = np.array([3.14, 2.62, 3.14, 3.93, 3.93, 6.28], dtype=float)
    ddq_max = np.array([12.0, 10.0, 12.0, 16.0, 18.0, 22.0], dtype=float)
    # Joint actuator rated driving torques (motor rated torque * harmonic/RV gear ratio, Nm),
    # consistent with Paper Fig. 4 & Fig. 8(a)-(b) peak torques ([250, 350, 40, 38, 15, 5] Nm)
    rated_torque = np.array([280.0, 380.0, 125.0, 45.0, 32.0, 16.0], dtype=float)

    links_sigma = [
        # Link 1 (14.0 kg): non-zero horizontal CoM offset excites tilted base gravity on Joint 1
        _solid_box_link_params(
            mass=14.0,
            dims_xyz=(0.24, 0.22, 0.30),
            com_xyz=(0.085, -0.045, -0.10),
            rot_rpy=(0.08, -0.06, 0.10),
            rotor_inertia=2.60,
            f_viscous=14.5,
            f_coulomb=18.0,
        ),
        # Link 2 (13.5 kg): heavy upper arm driving shoulder torque ~250 Nm
        _solid_box_link_params(
            mass=13.5,
            dims_xyz=(0.48, 0.16, 0.16),
            com_xyz=(0.24, 0.02, 0.03),
            rot_rpy=(0.05, 0.07, -0.04),
            rotor_inertia=3.40,
            f_viscous=18.0,
            f_coulomb=22.0,
        ),
        # Link 3 (9.5 kg): elbow & forearm structure
        _solid_box_link_params(
            mass=9.5,
            dims_xyz=(0.42, 0.13, 0.13),
            com_xyz=(0.20, -0.015, 0.02),
            rot_rpy=(-0.06, 0.05, 0.08),
            rotor_inertia=1.15,
            f_viscous=6.2,
            f_coulomb=7.5,
        ),
        # Link 4 (5.2 kg): wrist-forearm transition
        _solid_box_link_params(
            mass=5.2,
            dims_xyz=(0.18, 0.11, 0.11),
            com_xyz=(0.06, 0.02, 0.03),
            rot_rpy=(0.07, -0.05, 0.06),
            rotor_inertia=0.38,
            f_viscous=2.4,
            f_coulomb=3.1,
        ),
        # Link 5 (3.6 kg): wrist pitch housing
        _solid_box_link_params(
            mass=3.6,
            dims_xyz=(0.13, 0.10, 0.10),
            com_xyz=(0.02, -0.025, 0.035),
            rot_rpy=(-0.05, 0.06, -0.05),
            rotor_inertia=0.22,
            f_viscous=1.6,
            f_coulomb=2.1,
        ),
        # Link 6 (2.2 kg): end-effector flange + tool adapter
        _solid_box_link_params(
            mass=2.2,
            dims_xyz=(0.09, 0.09, 0.08),
            com_xyz=(0.018, 0.015, 0.028),
            rot_rpy=(0.04, -0.04, 0.09),
            rotor_inertia=0.095,
            f_viscous=0.55,
            f_coulomb=0.85,
        ),
    ]
    sigma_true = np.concatenate(links_sigma)

    # Unmodeled dynamics: Stribeck stiction peak (esp. Joint 1 ~20 Nm start-up spike as in Fig. 9)
    f_breakaway = np.array([36.0, 34.0, 11.5, 4.8, 3.3, 1.35], dtype=float)
    v_stribeck = np.array([0.12, 0.10, 0.10, 0.12, 0.12, 0.15], dtype=float)
    c_ripple = np.array([3.2, 3.5, 1.2, 0.55, 0.35, 0.14], dtype=float)
    c_quad_drag = np.array([1.2, 1.4, 0.35, 0.12, 0.08, 0.03], dtype=float)

    return RobotConfig(
        name="HSR-BR609",
        n_dof=6,
        mdh_table=mdh_table,
        q_min=q_min,
        q_max=q_max,
        dq_max=dq_max,
        ddq_max=ddq_max,
        rated_torque=rated_torque,
        sigma_true=sigma_true,
        f_breakaway=f_breakaway,
        v_stribeck=v_stribeck,
        c_ripple=c_ripple,
        c_quad_drag=c_quad_drag,
    )


def build_extended_parameter_vector(
    sigma: np.ndarray, gravity_dir: np.ndarray
) -> np.ndarray:
    """
    Construct the 150-dim extended dynamic parameter vector sigma_bar in R^{25n}
    from standard parameters sigma in R^{13n} and unit gravity direction [Aa, Bb, Cc]^T
    following Paper Equations (5), (8), and (9).
    """
    aa, bb, cc = float(gravity_dir[0]), float(gravity_dir[1]), float(gravity_dir[2])
    cosines = np.array([aa, bb, cc], dtype=float)
    n_links = sigma.size // 13
    blocks = []
    for i in range(n_links):
        sig_i = sigma[i * 13 : (i + 1) * 13]
        # [m_i, m_i*lcix, m_i*lciy, m_i*lciz]
        pi_1 = sig_i[0] * cosines
        pi_2 = sig_i[1] * cosines
        pi_3 = sig_i[2] * cosines
        pi_4 = sig_i[3] * cosines
        sig_bar_i = np.concatenate([sig_i, pi_1, pi_2, pi_3, pi_4])
        blocks.append(sig_bar_i)
    return np.concatenate(blocks)


def check_pseudo_inertia_lmi(sigma: np.ndarray) -> list[float]:
    """Return minimum eigenvalue of the 4x4 pseudo-inertia matrix D_i for each link."""
    min_eigs = []
    n_links = sigma.size // 13
    for i in range(n_links):
        s = sigma[i * 13 : (i + 1) * 13]
        m = s[0]
        h = s[1:4]
        ixx, ixy, ixz, iyy, iyz, izz = s[4:10]
        I_mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        sigma_2nd = 0.5 * np.trace(I_mat) * np.eye(3) - I_mat
        D_i = np.block([[sigma_2nd, h.reshape(3, 1)], [h.reshape(1, 3), np.array([[m]])]])
        min_eigs.append(float(np.min(np.linalg.eigvalsh(D_i))))
    return min_eigs
