"""Unit tests for 6-DoF Standard DH kinematics, RNEA regressor (vs Lagrangian), base reduction, and LMI-SDP."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import (
    RobotDHConfig,
    forward_kinematics_all_frames,
    forward_kinematics_tcp,
    geometric_jacobian,
    tcp_kinematics_state,
)
from src.lmi_sdp import build_spatial_inertia_matrix_np, solve_lmi_sdp_identification
from src.rbd_regressor import (
    GRAVITY_MPS2,
    BaseParameterReducer,
    compute_full_regressor,
    compute_rbd_torque_from_full_params,
)
from src.synthetic_plant import build_ground_truth_72_params


def test_jacobian_and_tcp_acceleration_match_finite_differences() -> None:
    dh = RobotDHConfig.zhuang2022_6dof()
    rng = np.random.default_rng(123)
    q = rng.uniform(-1.0, 1.0, size=6)
    dq = rng.uniform(-0.8, 0.8, size=6)
    ddq = rng.uniform(-1.5, 1.5, size=6)

    dt = 1e-7
    q_plus = q + dq * dt + 0.5 * ddq * (dt * dt)
    dq_plus = dq + ddq * dt

    _, p0 = forward_kinematics_tcp(q, dh)
    _, p1 = forward_kinematics_tcp(q_plus, dh)
    v_fd = (p1 - p0) / dt

    J0 = geometric_jacobian(q, dh)
    J1 = geometric_jacobian(q_plus, dh)
    v_jac0 = J0[:3] @ dq
    v_jac1 = J1[:3] @ dq_plus
    a_fd = (v_jac1 - v_jac0) / dt

    p_exact, v_exact, a_exact = tcp_kinematics_state(q, dq, ddq, dh)
    np.testing.assert_allclose(p_exact, p0, atol=1e-12)
    np.testing.assert_allclose(v_exact, v_fd, atol=1e-5)
    np.testing.assert_allclose(a_exact, a_fd, atol=1e-5)


def _lagrangian_torque_independent(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    delta_full: np.ndarray,
    dh: RobotDHConfig,
) -> np.ndarray:
    """Compute rigid-body torque directly from Euler-Lagrange numerical derivatives of T(q,dq) - V(q)."""

    def kinetic_and_potential(q_eval: np.ndarray, dq_eval: np.ndarray) -> tuple[float, float]:
        R_all, p_all = forward_kinematics_all_frames(q_eval, dh)
        w_world = np.zeros(3, dtype=np.float64)
        v_origin_prev = np.zeros(3, dtype=np.float64)

        T_sum = 0.0
        V_sum = 0.0
        for i in range(6):
            z_prev = R_all[i, :, 2]
            w_world = w_world + dq_eval[i] * z_prev
            dp_world = p_all[i + 1] - p_all[i]
            v_origin_i = v_origin_prev + np.cross(w_world, dp_world)

            off = 12 * i
            m_i = delta_full[off + 0]
            l_i = delta_full[off + 1 : off + 4]
            Lxx, Lxy, Lxz, Lyy, Lyz, Lzz = delta_full[off + 4 : off + 10]
            L_mat = np.array([[Lxx, Lxy, Lxz], [Lxy, Lyy, Lyz], [Lxz, Lyz, Lzz]], dtype=np.float64)

            R_0i = R_all[i + 1]
            w_body = R_0i.T @ w_world
            v_body = R_0i.T @ v_origin_i

            # Kinetic energy wrt link origin O_i: 0.5*m*||v_O||^2 + v_O^T (w x l) + 0.5*w^T L_O w
            T_i = (
                0.5 * m_i * float(np.dot(v_body, v_body))
                + float(np.dot(v_body, np.cross(w_body, l_i)))
                + 0.5 * float(w_body @ L_mat @ w_body)
            )
            T_sum += T_i

            # Potential energy: m_i * g * p_Ci,z = g * (m_i * p_Oi,z + (R_0i @ l_i)_z)
            l_world = R_0i @ l_i
            V_sum += GRAVITY_MPS2 * (m_i * p_all[i + 1, 2] + l_world[2])

            v_origin_prev = v_origin_i
        return T_sum, V_sum

    eps = 1e-6

    def dL_ddq(q_e: np.ndarray, dq_e: np.ndarray) -> np.ndarray:
        grad = np.zeros(6, dtype=np.float64)
        for j in range(6):
            e_j = np.zeros(6)
            e_j[j] = eps
            Tp, _ = kinetic_and_potential(q_e, dq_e + e_j)
            Tm, _ = kinetic_and_potential(q_e, dq_e - e_j)
            grad[j] = (Tp - Tm) / (2.0 * eps)
        return grad

    dL_dq = np.zeros(6, dtype=np.float64)
    for j in range(6):
        e_j = np.zeros(6)
        e_j[j] = eps
        Tp, Vp = kinetic_and_potential(q + e_j, dq)
        Tm, Vm = kinetic_and_potential(q - e_j, dq)
        dL_dq[j] = ((Tp - Vp) - (Tm - Vm)) / (2.0 * eps)

    dt = 1e-6
    p_plus = dL_ddq(q + 0.5 * dt * dq, dq + 0.5 * dt * ddq)
    p_minus = dL_ddq(q - 0.5 * dt * dq, dq - 0.5 * dt * ddq)
    ddt_dL_ddq = (p_plus - p_minus) / dt

    tau_inertial = ddt_dL_ddq - dL_dq
    # Add friction k1*sgn(dq) + k2*dq
    k1 = np.array([delta_full[12 * i + 10] for i in range(6)])
    k2 = np.array([delta_full[12 * i + 11] for i in range(6)])
    return tau_inertial + k1 * np.sign(dq) + k2 * dq


def test_rnea_regressor_matches_euler_lagrange_and_base_reduction_is_lossless() -> None:
    dh = RobotDHConfig.zhuang2022_6dof()
    delta_true = build_ground_truth_72_params()
    rng = np.random.default_rng(99)

    q = rng.uniform(-1.2, 1.2, size=6)
    dq = np.array([0.45, -0.62, 0.53, -0.71, 0.38, -0.84])  # away from zero-crossing discontinuity
    ddq = rng.uniform(-2.0, 2.0, size=6)

    tau_rnea = compute_rbd_torque_from_full_params(q, dq, ddq, delta_true, dh=dh)
    tau_lagrange = _lagrangian_torque_independent(q, dq, ddq, delta_true, dh=dh)
    np.testing.assert_allclose(tau_rnea, tau_lagrange, atol=1e-5, rtol=1e-5)

    # Test minimal base parameter reduction lossless property across 50 random states
    reducer = BaseParameterReducer.build(dh=dh, include_friction=True)
    assert reducer.n_full == 72
    assert reducer.n_base == 48  # 36 base inertial + 12 joint friction parameters

    q_b = rng.uniform(-1.5, 1.5, size=(50, 6))
    dq_b = rng.uniform(-1.5, 1.5, size=(50, 6))
    ddq_b = rng.uniform(-3.0, 3.0, size=(50, 6))

    Y_full = compute_full_regressor(q_b, dq_b, ddq_b, dh=dh)
    Y_tilde = reducer.reduce_regressor(Y_full)
    pi_tilde = reducer.project_full_to_base(delta_true)

    tau_from_full = np.einsum("nij,j->ni", Y_full, delta_true)
    tau_from_base = np.einsum("nij,j->ni", Y_tilde, pi_tilde)
    np.testing.assert_allclose(tau_from_base, tau_from_full, atol=1e-10)


def test_lmi_sdp_enforces_positive_definite_inertia_and_friction() -> None:
    dh = RobotDHConfig.zhuang2022_6dof()
    delta_true = build_ground_truth_72_params()
    reducer = BaseParameterReducer.build(dh=dh, include_friction=True)

    rng = np.random.default_rng(777)
    n_pts = 300
    q = rng.uniform(-1.2, 1.2, size=(n_pts, 6))
    dq = rng.uniform(-1.0, 1.0, size=(n_pts, 6))
    ddq = rng.uniform(-2.5, 2.5, size=(n_pts, 6))

    # Add heavy torque noise to challenge physical feasibility
    tau_clean = compute_rbd_torque_from_full_params(q, dq, ddq, delta_true, dh=dh)
    tau_noisy = tau_clean + rng.normal(0.0, 2.0, size=tau_clean.shape)

    res = solve_lmi_sdp_identification(
        q=q,
        dq=dq,
        ddq=ddq,
        tau_act=tau_noisy,
        reducer=reducer,
        dh=dh,
        eps_inertia=1e-4,
        eps_friction=1e-4,
    )

    assert res.min_inertia_eig >= 1e-4 - 1e-6
    assert res.min_friction_coeff >= 1e-4 - 1e-6

    for i in range(6):
        D_i = build_spatial_inertia_matrix_np(res.delta_full[12 * i : 12 * i + 10])
        eigs = np.linalg.eigvalsh(D_i)
        assert np.all(eigs > 0.0), f"Link {i+1} spatial inertia is not positive definite: {eigs}"
        assert res.delta_full[12 * i + 10] > 0.0
        assert res.delta_full[12 * i + 11] > 0.0

    # Identified RBD torque should accurately match clean underlying torque
    tau_pred = res.predict_torque(q, dq, ddq, dh=dh)
    rmse = np.sqrt(np.mean((tau_clean - tau_pred) ** 2))
    assert rmse < 0.8
