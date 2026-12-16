"""High-fidelity 7-DoF KUKA LBR iiwa 14 dynamics simulator with LuGre friction, joint elasticity hysteresis, and backlash."""

from typing import Dict, List, Optional, Tuple
import numpy as np

from .kinematics_iiwa14 import get_true_iiwa14_standard_parameters
from .rbd_regressor import rne_inverse_dynamics


class KukaIIWA14LimoSimulator:
    """Composite robot dynamics simulator D(q, dq, ddq, *) = tau_RBD_inert + tau_ADD (Eq. 1).

    Models:
      1. Exact 7-DoF rigid body dynamics (inertia, Coriolis/centripetal, gravity) via RNE;
      2. Dynamic LuGre + Stribeck low-velocity bristle friction (Bona & Indri [5]);
      3. Harmonic-drive joint elasticity & load-modulated Dahl hysteresis saturating within ~6-8 deg
         plus multi-reversal viscoelastic relaxation memory (~0.9 s horizon) (Chawda & Niemeyer [2], Allgeier & Evans [6]);
      4. Directional-reversal backlash torque transient (Fig. 1);
      5. High-frequency actuator transmission ripple and proprioceptive sensor noise.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.phi_true_84 = get_true_iiwa14_standard_parameters()

        # Pure rigid-body inertial parameters (zeroing nominal viscous/Coulomb slots so friction comes from LuGre)
        self.phi_inert_only = self.phi_true_84.copy()
        for j in range(7):
            self.phi_inert_only[12 * j + 10] = 0.0
            self.phi_inert_only[12 * j + 11] = 0.0

        # LuGre + Stribeck parameters per joint j = 1..7
        self.fc = np.array([0.42, 0.75, 0.35, 0.48, 0.20, 0.16, 0.14], dtype=np.float64)
        self.fs = np.array([0.68, 1.15, 0.56, 0.78, 0.33, 0.26, 0.22], dtype=np.float64)
        self.fv = np.array([0.95, 1.45, 0.78, 0.92, 0.44, 0.32, 0.18], dtype=np.float64)
        self.vs = np.deg2rad(np.array([4.5, 4.5, 5.0, 4.5, 6.0, 6.5, 6.5], dtype=np.float64))
        # Bristle stiffness sigma_0 chosen so pre-sliding transition spans ~1.5-2.5 deg
        self.sigma0 = self.fc / np.deg2rad(1.8)
        self.sigma1 = 0.015 * np.sqrt(self.sigma0)

        # Harmonic-drive joint flexibility & load-coupled hysteresis amplitude (Nm) and saturation angle (rad)
        self.hyst_amp_base = np.array([0.80, 1.30, 0.55, 0.85, 0.34, 0.20, 0.18], dtype=np.float64)
        self.hyst_load_gain = np.array([0.025, 0.040, 0.020, 0.032, 0.015, 0.012, 0.004], dtype=np.float64)
        self.theta_h_rad = np.deg2rad(np.array([5.5, 6.0, 5.2, 5.8, 5.0, 4.8, 5.0], dtype=np.float64))

        # Longer-term viscoelastic memory state (~0.85 s = ~212 steps at 250 Hz -> rewards T=500 over T=100)
        self.tau_relax_s = 0.85
        self.relax_gain = np.array([0.38, 0.72, 0.26, 0.42, 0.16, 0.11, 0.08], dtype=np.float64)

        # Backlash deflection amplitude at directional reversals (decays over ~1.0 deg after turnaround)
        self.backlash_amp = np.array([0.22, 0.45, 0.16, 0.26, 0.11, 0.09, 0.08], dtype=np.float64)
        self.theta_bl_rad = np.deg2rad(0.85)

        # High-frequency harmonic-drive transmission ripple & sensor Gaussian noise std
        # KUKA iiwa 14 high-resolution joint encoders after harmonic-drive reduction have ~1e-6 rad precision
        self.ripple_amp = np.array([0.14, 0.25, 0.11, 0.16, 0.07, 0.06, 0.045], dtype=np.float64)
        self.q_noise_std = np.deg2rad(0.0002)
        self.tau_noise_std = np.array([0.04, 0.06, 0.03, 0.04, 0.02, 0.015, 0.012], dtype=np.float64)

    def _simulate_hysteretic_states_segment(
        self,
        q_seg: np.ndarray,
        dq_seg: np.ndarray,
        tau_inert_seg: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate LuGre, elastic Dahl hysteresis, viscoelastic relaxation, and backlash over a contiguous segment."""
        n_steps = q_seg.shape[0]
        tau_add_clean = np.zeros((n_steps, 7), dtype=np.float64)

        z = np.zeros(7, dtype=np.float64)       # LuGre bristle deflection (rad)
        h = np.zeros(7, dtype=np.float64)       # Normalized Dahl elastic hysteresis state in [-1, 1]
        w_mem = np.zeros(7, dtype=np.float64)   # Viscoelastic relaxation memory state in [-1, 1]
        bl = np.zeros(7, dtype=np.float64)      # Backlash transient state
        prev_dir = np.zeros(7, dtype=np.float64)

        decay_mem = float(np.exp(-dt / self.tau_relax_s))

        for t in range(n_steps):
            v = dq_seg[t]
            abs_v = np.abs(v)
            sgn_v = np.sign(v)

            # Detect directional reversal for backlash deflection pulse
            active = abs_v > 1e-3
            reversed_mask = active & (prev_dir != 0.0) & (sgn_v != prev_dir)
            if np.any(reversed_mask):
                # Trigger reversal backlash deflection opposing previous saturation
                bl[reversed_mask] = -sgn_v[reversed_mask] * self.backlash_amp[reversed_mask]
            prev_dir = np.where(active, sgn_v, prev_dir)

            # 1. Exact exponential step for LuGre bristle state z
            g_v = self.fc + (self.fs - self.fc) * np.exp(-((abs_v / self.vs) ** 2))
            alpha_z = (abs_v / np.maximum(g_v, 1e-8)) * self.sigma0
            exp_z = np.exp(-alpha_z * dt)
            # Safe (1 - exp(-a*dt)) / a
            phi_z = np.where(alpha_z > 1e-6, (1.0 - exp_z) / np.maximum(alpha_z, 1e-12), dt)
            z_next = exp_z * z + phi_z * v
            dz = (z_next - z) / dt
            tau_lugre = self.sigma0 * z_next + self.sigma1 * dz + self.fv * v
            z = z_next

            # 2. Exact exponential step for Dahl joint-elasticity hysteresis state h in [-1, 1]
            alpha_h = abs_v / self.theta_h_rad
            exp_h = np.exp(-alpha_h * dt)
            h = exp_h * h + sgn_v * (1.0 - exp_h)

            # 3. Multi-step viscoelastic relaxation memory state w_mem
            w_mem = decay_mem * w_mem + (1.0 - decay_mem) * h

            # 4. Backlash transient decay with angular travel |v|*dt / theta_bl
            bl = bl * np.exp(-(abs_v * dt) / self.theta_bl_rad)

            load_factor = 1.0 + self.hyst_load_gain * np.abs(tau_inert_seg[t])
            tau_hyst = self.hyst_amp_base * load_factor * h + self.relax_gain * (h - w_mem)
            tau_add_clean[t] = tau_lugre + tau_hyst + bl

        # High-frequency harmonic-drive transmission ripple (gear harmonic ~ 80x joint angle)
        tau_ripple = self.ripple_amp[None, :] * np.sin(80.0 * q_seg)
        return tau_add_clean, tau_ripple

    def simulate(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        dt: float,
        segment_slices: Optional[List[Tuple[int, int]]] = None,
        add_noise: bool = True,
        seed_offset: int = 0,
    ) -> Dict[str, np.ndarray]:
        """Simulate true clean torques and noisy proprioceptive observations (q_meas, tau_meas)."""
        rng = np.random.default_rng(self.seed + seed_offset)
        q_arr = np.asarray(q, dtype=np.float64)
        dq_arr = np.asarray(dq, dtype=np.float64)
        ddq_arr = np.asarray(ddq, dtype=np.float64)

        if segment_slices is None:
            segment_slices = [(0, q_arr.shape[0])]

        tau_inert = rne_inverse_dynamics(q_arr, dq_arr, ddq_arr, self.phi_inert_only)
        tau_add_clean = np.zeros_like(tau_inert)
        tau_ripple = np.zeros_like(tau_inert)

        for start, end in segment_slices:
            add_seg, rip_seg = self._simulate_hysteretic_states_segment(
                q_arr[start:end], dq_arr[start:end], tau_inert[start:end], dt=dt
            )
            tau_add_clean[start:end] = add_seg
            tau_ripple[start:end] = rip_seg

        tau_true_clean = tau_inert + tau_add_clean

        if add_noise:
            q_meas = q_arr + rng.normal(0.0, self.q_noise_std, size=q_arr.shape)
            tau_noise = rng.normal(0.0, 1.0, size=q_arr.shape) * self.tau_noise_std[None, :]
            tau_meas = tau_true_clean + tau_ripple + tau_noise
        else:
            q_meas = q_arr.copy()
            tau_meas = tau_true_clean.copy()

        return {
            "q_meas": q_meas,
            "tau_meas": tau_meas,
            "tau_true_clean": tau_true_clean,
            "tau_inert": tau_inert,
            "tau_add_clean": tau_add_clean,
        }
