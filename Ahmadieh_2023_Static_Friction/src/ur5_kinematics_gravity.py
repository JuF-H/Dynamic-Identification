"""UR5 DH kinematics, symbolic/numerical potential energy gravity vector,
and augmented gravity-motor regressor matrices (Table I & Eqs. 1-20).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class UR5PhysicalParams:
    """Nominal UR5 DH parameters and link masses from Table I of the paper."""

    # Link masses M_1 .. M_6 (kg)
    masses_kg: Tuple[float, ...] = (3.7, 8.393, 2.275, 1.219, 1.219, 0.1879)
    # DH parameter a_i (m), converted from mm in Table I: [0, -425, -392, 0, 0, 0]
    a_m: Tuple[float, ...] = (0.0, -0.425, -0.392, 0.0, 0.0, 0.0)
    # DH parameter d_i (m), converted from mm in Table I: [89.16, 0, 0, 109.15, 94.65, 82.3]
    d_m: Tuple[float, ...] = (0.08916, 0.0, 0.0, 0.10915, 0.09465, 0.0823)
    # DH parameter alpha_i (rad): [pi/2, 0, 0, pi/2, -pi/2, 0]
    alpha_rad: Tuple[float, ...] = (
        float(np.pi / 2.0),
        0.0,
        0.0,
        float(np.pi / 2.0),
        float(-np.pi / 2.0),
        0.0,
    )
    gravity_mps2: float = 9.81


JOINT_NAMES: Tuple[str, ...] = (
    "shoulder pan joint / #1",
    "shoulder lift joint / #2",
    "shoulder elbow joint / #3",
    "wrist 1 joint / #4",
    "wrist 2 joint / #5",
    "wrist 3 joint / #6",
)


def dh_transform(q_i: float, d_i: float, a_i: float, alpha_i: float) -> np.ndarray:
    """Standard DH homogeneous transformation matrix T_i^{i-1} (Eq. 4)."""
    cq, sq = float(np.cos(q_i)), float(np.sin(q_i))
    ca, sa = float(np.cos(alpha_i)), float(np.sin(alpha_i))
    return np.array(
        [
            [cq, -sq * ca, sq * sa, a_i * cq],
            [sq, cq * ca, -cq * sa, a_i * sq],
            [0.0, sa, ca, d_i],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def forward_kinematics_all_links(
    q: np.ndarray, params: UR5PhysicalParams = UR5PhysicalParams()
) -> List[np.ndarray]:
    """Return list of base-to-link transforms [T_1^0, T_2^0, ..., T_6^0] for a 6-vector q."""
    q = np.asarray(q, dtype=np.float64).ravel()
    if q.shape[0] != 6:
        raise ValueError(f"Expected 6 joint angles, got shape {q.shape}")
    transforms: List[np.ndarray] = []
    T_curr = np.eye(4, dtype=np.float64)
    for i in range(6):
        T_step = dh_transform(q[i], params.d_m[i], params.a_m[i], params.alpha_rad[i])
        T_curr = T_curr @ T_step
        transforms.append(T_curr.copy())
    return transforms


def potential_energy_ur5(
    q: np.ndarray,
    com_local_m: np.ndarray,
    params: UR5PhysicalParams = UR5PhysicalParams(),
) -> float:
    """Compute gravitational potential energy P(q) = sum_{i=1}^6 m_i g^T p_{ci} (Eqs. 8-9).

    Args:
        q: Joint angles (6,).
        com_local_m: (6, 3) link centers of mass r_{Mk}^k obeying Eq. (2) constraints.
        params: UR5 physical parameters.
    """
    transforms = forward_kinematics_all_links(q, params)
    g_vec = np.array([0.0, 0.0, params.gravity_mps2], dtype=np.float64)
    P = 0.0
    for i in range(6):
        r_hom = np.array(
            [com_local_m[i, 0], com_local_m[i, 1], com_local_m[i, 2], 1.0],
            dtype=np.float64,
        )
        p_ci = (transforms[i] @ r_hom)[:3]
        P += params.masses_kg[i] * float(np.dot(g_vec, p_ci))
    return P


def numerical_gravity_vector(
    q: np.ndarray,
    com_local_m: np.ndarray,
    params: UR5PhysicalParams = UR5PhysicalParams(),
    eps: float = 1e-7,
) -> np.ndarray:
    """Compute exact static gravity torque vector G(q) = dP(q)/dq via central differences (Eq. 13)."""
    q = np.asarray(q, dtype=np.float64).ravel()
    grad = np.zeros(6, dtype=np.float64)
    for j in range(6):
        dq = np.zeros(6, dtype=np.float64)
        dq[j] = eps
        p_plus = potential_energy_ur5(q + dq, com_local_m, params)
        p_minus = potential_energy_ur5(q - dq, com_local_m, params)
        grad[j] = (p_plus - p_minus) / (2.0 * eps)
    return grad


def compute_gravity_regressors(
    q: np.ndarray,
    include_gravity_const: bool = True,
    g_mps2: float = 9.81,
) -> Dict[int, np.ndarray]:
    """Construct gravitational regressor matrices phi_1(q) .. phi_6(q) (Eqs. 14-15).

    Args:
        q: Array of joint angles of shape (N, 6) or (6,).
        include_gravity_const: If True, scales phi_i by g_mps2 = 9.81 so that estimated
            gravity parameters align directly with Fig. 4 units.
        g_mps2: Gravitational acceleration constant.

    Returns:
        Dictionary mapping 0-based joint index j in {0..5} to regressor matrix phi_{j+1}
        of shape (N, d_j), where d = [0, 6, 3, 2, 1, 0].
    """
    q_arr = np.atleast_2d(np.asarray(q, dtype=np.float64))
    if q_arr.shape[1] != 6:
        raise ValueError(f"Expected q with 6 columns, got shape {q_arr.shape}")

    N = q_arr.shape[0]
    scale = float(g_mps2) if include_gravity_const else 1.0

    q2 = q_arr[:, 1]
    q3 = q_arr[:, 2]
    q4 = q_arr[:, 3]
    q5 = q_arr[:, 4]

    q23 = q2 + q3
    q234 = q2 + q3 + q4

    # G_1(q) = 0 -> empty regressor (N, 0)
    phi1 = np.empty((N, 0), dtype=np.float64)

    # Eq. (15): phi_2 has 6 trigonometric basis functions
    phi2 = scale * np.column_stack(
        [
            np.cos(q23) * np.cos(q4) * np.sin(q5),
            np.cos(q23) * np.sin(q4),
            np.cos(q23),
            np.cos(q2),
            np.sin(q23) * np.sin(q4) * np.sin(q5),
            np.sin(q23) * np.cos(q4),
        ]
    )

    # Eq. (15): phi_3 has 3 trigonometric basis functions
    phi3 = scale * np.column_stack(
        [
            np.sin(q234),
            np.cos(q23),
            np.cos(q234) * np.sin(q5),
        ]
    )

    # Eq. (15): phi_4 has 2 trigonometric basis functions
    phi4 = scale * np.column_stack(
        [
            np.sin(q234),
            np.cos(q234) * np.sin(q5),
        ]
    )

    # Eq. (15): phi_5 has 1 trigonometric basis function
    phi5 = scale * np.column_stack(
        [
            np.sin(q234) * np.cos(q5),
        ]
    )

    # G_6(q) = 0 -> empty regressor (N, 0)
    phi6 = np.empty((N, 0), dtype=np.float64)

    return {0: phi1, 1: phi2, 2: phi3, 3: phi4, 4: phi5, 5: phi6}


def build_augmented_regressor(
    phi_i: np.ndarray,
    current_i: np.ndarray,
    include_bias: bool = True,
) -> np.ndarray:
    """Build augmented regressor R_i(q) = [phi_i(q), i_i^2 * sign(i_i), 1] (Eq. 20).

    Args:
        phi_i: Gravity regressor matrix of shape (N, d_i).
        current_i: Joint motor current vector i_i of shape (N,).
        include_bias: If True, appends the constant 1 column as in Eq. (20).

    Returns:
        Augmented regressor matrix R_i of shape (N, d_i + 2) (or d_i + 1 if include_bias=False).
    """
    curr = np.asarray(current_i, dtype=np.float64).ravel()
    if phi_i.shape[0] != curr.shape[0]:
        raise ValueError(
            f"Row mismatch between phi_i ({phi_i.shape[0]}) and current_i ({curr.shape[0]})"
        )
    nonlinear_current = (curr ** 2) * np.sign(curr)
    cols = [phi_i, nonlinear_current[:, None]]
    if include_bias:
        cols.append(np.ones((curr.shape[0], 1), dtype=np.float64))
    return np.hstack(cols)


def build_all_augmented_regressors(
    q: np.ndarray,
    currents: np.ndarray,
    include_gravity_const: bool = True,
    include_bias: bool = True,
) -> Dict[int, np.ndarray]:
    """Construct augmented regressors R_1 .. R_6 for all 6 UR5 joints."""
    currents_arr = np.atleast_2d(np.asarray(currents, dtype=np.float64))
    phis = compute_gravity_regressors(q, include_gravity_const=include_gravity_const)
    return {
        j: build_augmented_regressor(phis[j], currents_arr[:, j], include_bias=include_bias)
        for j in range(6)
    }
