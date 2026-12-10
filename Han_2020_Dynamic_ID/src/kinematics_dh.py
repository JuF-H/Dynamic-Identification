"""Foxbot A-05-2 Modified DH Kinematics and Robot Specification (Table I & Table III).

Reference:
    Yong Han et al., "An Iterative Approach for Accurate Dynamic Model Identification
    of Industrial Robots," IEEE Trans. Robotics, vol. 36, no. 5, pp. 1577-1594, Oct. 2020.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FoxbotSpecification:
    """Kinematic, transmission, and joint-limit parameters of Foxbot A-05-2."""

    n_dof: int = 6

    # Modified DH parameters (Craig convention), Table I (converted from mm to m)
    # T_{j-1, j} = Rot_x(alpha_j) * Trans_x(a_j) * Rot_z(theta_j) * Trans_z(d_j)
    alpha_mdh: tuple[float, ...] = (
        0.0,
        -np.pi / 2.0,
        0.0,
        -np.pi / 2.0,
        np.pi / 2.0,
        -np.pi / 2.0,
    )
    a_mdh: tuple[float, ...] = (0.0, 0.075, 0.270, 0.110, 0.0, 0.0)
    d_mdh: tuple[float, ...] = (0.360, 0.0, 0.0, 0.306, 0.0, 0.0)
    theta_offset: tuple[float, ...] = (0.0, -np.pi / 2.0, 0.0, 0.0, 0.0, 0.0)

    # Motor gains and gear transmission ratios, Table III
    motor_gains: tuple[float, ...] = (4.75, 4.75, 4.75, 1.1875, 1.1875, 1.1875)
    gear_ratios: tuple[float, ...] = (120.0, 120.0, 120.0, 80.0, 80.0, 50.0)

    # Gravity acceleration in base frame {0} (Z0 points vertically upward, Fig. 6)
    gravity_base: tuple[float, float, float] = (0.0, 0.0, -9.81)

    # Safe workspace & kinematic limits for 6-DoF 5kg desktop/industrial arm (Foxbot A-05-2)
    q_min: tuple[float, ...] = (-2.60, -1.65, -2.00, -2.70, -1.85, -3.00)
    q_max: tuple[float, ...] = (2.60, 1.65, 2.00, 2.70, 1.85, 3.00)
    dq_max: tuple[float, ...] = (3.00, 3.00, 3.20, 3.80, 3.80, 4.50)
    ddq_max: tuple[float, ...] = (8.00, 8.00, 9.00, 11.0, 11.0, 14.0)


FOXBOT_SPEC = FoxbotSpecification()


def mdh_transform_batch(
    alpha: float,
    a: float,
    d: float,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Modified DH rotation R_{j-1, j} and translation p_{j-1, j} for batch samples.

    Under Craig's Modified DH convention:
        T_{j-1, j} = Rot_x(alpha) * Trans_x(a) * Rot_z(theta) * Trans_z(d)
        R = [[ cos(th),           -sin(th),           0          ],
             [ sin(th)*cos(al),    cos(th)*cos(al),  -sin(al)    ],
             [ sin(th)*sin(al),    cos(th)*sin(al),   cos(al)    ]]
        p = [a, -d * sin(al), d * cos(al)]^T

    Args:
        alpha: Link twist alpha_j (rad).
        a: Link length a_j (m).
        d: Link offset d_j (m).
        theta: Array of shape (M,) of joint angles including offset (rad).

    Returns:
        R: Rotation matrices R_{j-1, j} of shape (M, 3, 3) mapping frame j vectors to j-1.
        p: Origin position p_{j-1, j} of frame j expressed in frame j-1, shape (3,).
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = float(np.cos(alpha))
    sa = float(np.sin(alpha))

    m = theta.shape[0]
    R = np.zeros((m, 3, 3), dtype=np.float64)
    R[:, 0, 0] = ct
    R[:, 0, 1] = -st
    R[:, 0, 2] = 0.0

    R[:, 1, 0] = st * ca
    R[:, 1, 1] = ct * ca
    R[:, 1, 2] = -sa

    R[:, 2, 0] = st * sa
    R[:, 2, 1] = ct * sa
    R[:, 2, 2] = ca

    p = np.array([a, -d * sa, d * ca], dtype=np.float64)
    return R, p


def forward_kinematics_kinematic_state(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    spec: FoxbotSpecification = FOXBOT_SPEC,
) -> dict[str, np.ndarray]:
    """Vectorized forward Newton-Euler kinematic recursion across M samples.

    Computes link angular velocity omega_j, angular acceleration domega_j,
    and linear acceleration dv_j (including upward base acceleration -g) in each link frame {j}.

    Args:
        q: Joint positions of shape (M, 6).
        dq: Joint velocities of shape (M, 6).
        ddq: Joint accelerations of shape (M, 6).
        spec: Robot kinematic specification.

    Returns:
        Dictionary containing batched arrays across M samples and 6 links:
            R_prev_curr: (6, M, 3, 3) where R_prev_curr[j] is {}^{j}_{j+1}R (0-indexed link j+1)
            p_prev_curr: (6, 3) where p_prev_curr[j] is {}^{j}p_{j+1}
            omega: (6, M, 3) angular velocity of link j+1 in frame {j+1}
            domega: (6, M, 3) angular acceleration of link j+1 in frame {j+1}
            dv: (6, M, 3) proper linear acceleration of origin O_{j+1} in frame {j+1}
    """
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    dq_arr = np.atleast_2d(np.asarray(dq, dtype=np.float64))
    ddq_arr = np.atleast_2d(np.asarray(ddq, dtype=np.float64))
    m, n = q_arr.shape
    assert n == spec.n_dof == 6

    R_list = np.zeros((n, m, 3, 3), dtype=np.float64)
    p_list = np.zeros((n, 3), dtype=np.float64)
    omega = np.zeros((n, m, 3), dtype=np.float64)
    domega = np.zeros((n, m, 3), dtype=np.float64)
    dv = np.zeros((n, m, 3), dtype=np.float64)

    # Base frame {0} kinematic boundary conditions
    w_prev = np.zeros((m, 3), dtype=np.float64)
    dw_prev = np.zeros((m, 3), dtype=np.float64)
    # Upward proper acceleration of base = -g = [0, 0, +9.81]^T
    dv_prev = np.broadcast_to(-np.asarray(spec.gravity_base, dtype=np.float64), (m, 3)).copy()

    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for j in range(n):
        theta_j = q_arr[:, j] + spec.theta_offset[j]
        R_prev_j, p_prev_j = mdh_transform_batch(
            spec.alpha_mdh[j], spec.a_mdh[j], spec.d_mdh[j], theta_j
        )
        R_list[j] = R_prev_j
        p_list[j] = p_prev_j

        # R_{j, prev} = R_{prev, j}^T: Premultiply vector v_prev by R^T -> einsum('mji,mj->mi', R, v)
        # Linear acceleration of origin O_j expressed in frame {prev}:
        # dv_O_in_prev = dv_prev + dw_prev x p + w_prev x (w_prev x p)
        dw_cross_p = np.cross(dw_prev, p_prev_j)
        w_cross_p = np.cross(w_prev, p_prev_j)
        w_cross_w_cross_p = np.cross(w_prev, w_cross_p)
        dv_O_prev = dv_prev + dw_cross_p + w_cross_w_cross_p
        dv_curr = np.einsum("mji,mj->mi", R_prev_j, dv_O_prev)

        # Angular velocity and angular acceleration in frame {j}:
        w_rot = np.einsum("mji,mj->mi", R_prev_j, w_prev)
        dw_rot = np.einsum("mji,mj->mi", R_prev_j, dw_prev)

        dq_z = dq_arr[:, j : j + 1] * z_axis
        ddq_z = ddq_arr[:, j : j + 1] * z_axis

        w_curr = w_rot + dq_z
        dw_curr = dw_rot + np.cross(w_rot, dq_z) + ddq_z

        omega[j] = w_curr
        domega[j] = dw_curr
        dv[j] = dv_curr

        w_prev = w_curr
        dw_prev = dw_curr
        dv_prev = dv_curr

    return {
        "R_prev_curr": R_list,
        "p_prev_curr": p_list,
        "omega": omega,
        "domega": domega,
        "dv": dv,
    }
