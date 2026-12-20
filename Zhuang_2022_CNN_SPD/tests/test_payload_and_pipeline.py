"""Unit tests for forward semi-parametric prediction pipeline and virtual-force-sensor payload identification."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import PointwiseBaselineCompensator
from src.cnn_models import CNNTrainingConfig, MultiJointCNNCompensator
from src.kinematics import RobotDHConfig
from src.payload_estimator import estimate_payload_mass
from src.rbd_regressor import compute_rbd_torque_from_full_params
from src.synthetic_plant import SyntheticRobotPlant
from src.trajectory import generate_cartesian_z_payload_trajectory


def test_virtual_force_sensor_payload_exact_recovery() -> None:
    """Verify Eqs. (25)-(27) recover 0.568 kg and 1.581 kg payloads accurately along Cartesian Z trajectory."""
    dh = RobotDHConfig.zhuang2022_6dof()
    plant = SyntheticRobotPlant.create_default()

    _, q, dq, ddq = generate_cartesian_z_payload_trajectory(duration_s=4.0, dt=0.005, dh=dh)
    tau_nominal = compute_rbd_torque_from_full_params(q, dq, ddq, plant.delta_true, dh=dh)

    for true_mass in (0.568, 1.581):
        delta_loaded = plant.delta_with_payload(true_mass)
        tau_loaded = compute_rbd_torque_from_full_params(q, dq, ddq, delta_loaded, dh=dh)

        est = estimate_payload_mass(
            q=q,
            dq=dq,
            ddq=ddq,
            tau_actual_loaded=tau_loaded,
            tau_predicted_nominal=tau_nominal,
            dh=dh,
            trim_edge_samples=10,
        )
        assert abs(est.mass_mean - true_mass) < 1e-3, f"Expected {true_mass}, got {est.mass_mean}"


def test_semiparametric_cnn_and_baseline_forward_interfaces() -> None:
    """Verify MultiJointCNNCompensator (CNNSPD, CNNSPDa, CNNSPDf) and PointwiseBaselineCompensator interfaces."""
    rng = np.random.default_rng(2022)
    n = 160
    q = rng.uniform(-0.8, 0.8, size=(n, 6))
    dq = rng.uniform(-0.6, 0.6, size=(n, 6))
    ddq = rng.uniform(-1.5, 1.5, size=(n, 6))

    tau_rbd = 5.0 * np.sin(q) + 2.0 * dq
    rbd_fric = 2.0 * dq + 1.0 * np.sign(dq)
    true_err = 0.8 * np.cos(2.0 * q) + 0.3 * np.tanh(dq / 0.05)
    tau_act = tau_rbd + true_err

    fast_cfg = CNNTrainingConfig(lr=0.005, epochs=5, batch_size=32, seed=42)

    for inc_acc, rem_fric in [(True, False), (False, False), (True, True)]:
        comp = MultiJointCNNCompensator.fit(
            q=q,
            dq=dq,
            ddq=ddq,
            tau_act=tau_act,
            tau_rbd_full=tau_rbd,
            rbd_friction=rbd_fric,
            include_acc=inc_acc,
            remove_rbd_friction=rem_fric,
            config=fast_cfg,
        )
        pred_tau = comp.predict_total_torque(q, dq, ddq, tau_rbd_full=tau_rbd, rbd_friction=rbd_fric)
        assert pred_tau.shape == (n, 6)
        assert np.all(np.isfinite(pred_tau))

    for method in ("GPR", "SVMR", "MLP"):
        base_comp = PointwiseBaselineCompensator.fit(
            method=method,
            q=q,
            dq=dq,
            ddq=ddq,
            residual=true_err,
            gpr_max_samples=80,
            svmr_max_samples=100,
            mlp_epochs=5,
            mlp_batch_size=32,
        )
        pred_base = base_comp.predict_total_torque(q, dq, ddq, tau_rbd=tau_rbd)
        assert pred_base.shape == (n, 6)
        assert np.all(np.isfinite(pred_base))
