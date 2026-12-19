"""Robot configurations (M-DH parameters, actuator specs, joint limits, and physical ground-truth parameters)
for UR5 (6-DOF) and Franka Emika Panda (7-DOF).

Conventions:
- Modified Denavit-Hartenberg (M-DH, Craig convention):
  T_{i-1}^i = Rot_x(alpha_i) * Trans_x(a_i) * Rot_z(theta_i) * Trans_z(d_i)
  where theta_i = q_i + theta_offset_i.
- Each link i has 14 standard dynamic parameters:
  [M_i, MX_i, MY_i, MZ_i, XX_i, XY_i, XZ_i, YY_i, YZ_i, ZZ_i, Ia_i, Fc_i, Fv_i, B_i]
  where I_i = [[XX_i, XY_i, XZ_i], [XY_i, YY_i, YZ_i], [XZ_i, YZ_i, ZZ_i]] is the inertia tensor
  expressed at link frame i origin, and MS_i = [MX_i, MY_i, MZ_i]^T = M_i * c_i.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class RobotConfig:
    name: str
    dof: int
    # M-DH parameters of length `dof`: alpha_i, a_i, d_i, theta_offset_i
    alpha: np.ndarray
    a: np.ndarray
    d: np.ndarray
    theta_offset: np.ndarray
    gravity: np.ndarray  # base frame gravity acceleration vector g0 (so gravity torque comes from a_0 = -g0)
    # Sampling and signal processing settings from Section V
    dt: float
    duration: float
    cutoff_hz: float
    filter_order: int
    bpnn_val_ratio: float
    # UR5 current-to-torque constants (Table I); None if direct link-side torque sensor (Panda)
    gear_ratio: Optional[np.ndarray] = None
    motor_constant: Optional[np.ndarray] = None
    # Joint kinematic bounds for trajectory generation (Eq. 32)
    q_min: np.ndarray = field(default_factory=lambda: np.array([]))
    q_max: np.ndarray = field(default_factory=lambda: np.array([]))
    dq_max: np.ndarray = field(default_factory=lambda: np.array([]))
    ddq_max: np.ndarray = field(default_factory=lambda: np.array([]))
    # Physically feasible ground-truth parameters for high-fidelity synthetic benchmark generation
    true_link_masses: np.ndarray = field(default_factory=lambda: np.array([]))
    true_link_com: np.ndarray = field(default_factory=lambda: np.array([]))       # shape (dof, 3)
    true_link_ic_diag: np.ndarray = field(default_factory=lambda: np.array([]))   # principal/CoM inertia (dof, 3)
    true_link_ic_off: np.ndarray = field(default_factory=lambda: np.array([]))    # [Ixy_c, Ixz_c, Iyz_c] (dof, 3)
    true_ia: np.ndarray = field(default_factory=lambda: np.array([]))
    true_fc: np.ndarray = field(default_factory=lambda: np.array([]))
    true_fv: np.ndarray = field(default_factory=lambda: np.array([]))
    true_fd: np.ndarray = field(default_factory=lambda: np.array([]))             # Fd_i = Fs_i - Fc_i
    true_gamma: np.ndarray = field(default_factory=lambda: np.array([]))          # gamma_si = 1 / q_si
    true_bias: np.ndarray = field(default_factory=lambda: np.array([]))           # B_i

    def build_true_standard_inertial_params(self) -> np.ndarray:
        """Construct the 11*dof standard inertial parameters [M, MX, MY, MZ, XX, XY, XZ, YY, YZ, ZZ, Ia]
        strictly satisfying J(beta_i) > 0 via parallel-axis theorem from CoM inertia tensor I_c.
        """
        params = []
        for i in range(self.dof):
            m = float(self.true_link_masses[i])
            c = self.true_link_com[i].astype(float)
            ms = m * c
            ixx_c, iyy_c, izz_c = self.true_link_ic_diag[i]
            ixy_c, ixz_c, iyz_c = self.true_link_ic_off[i]
            ic = np.array([
                [ixx_c, ixy_c, ixz_c],
                [ixy_c, iyy_c, iyz_c],
                [ixz_c, iyz_c, izz_c],
            ], dtype=float)
            # Parallel-axis theorem to link origin: I_i = I_c + m * (||c||^2 E_3 - c c^T)
            i_origin = ic + m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
            xx = i_origin[0, 0]
            xy = i_origin[0, 1]
            xz = i_origin[0, 2]
            yy = i_origin[1, 1]
            yz = i_origin[1, 2]
            zz = i_origin[2, 2]
            ia = float(self.true_ia[i])
            params.extend([m, ms[0], ms[1], ms[2], xx, xy, xz, yy, yz, zz, ia])
        return np.array(params, dtype=float)

    def build_true_linear_standard_params(self) -> np.ndarray:
        """Return 14*dof standard parameters (using linear Fc, Fv, B slots)."""
        ib_all = self.build_true_standard_inertial_params().reshape(self.dof, 11)
        full = []
        for i in range(self.dof):
            full.extend(ib_all[i].tolist())
            full.extend([float(self.true_fc[i]), float(self.true_fv[i]), float(self.true_bias[i])])
        return np.array(full, dtype=float)


def get_ur5_config() -> RobotConfig:
    """Return UR5 6-DOF configuration aligned with Appendix A, Table I, and Table VIII of Huang et al. (2023).

    Note on M-DH indexing in Appendix A:
    In Appendix A:
      a3 = -0.425 m (distance between joint 2 and joint 3 axes),
      a4 = -0.39225 m (distance between joint 3 and joint 4 axes),
      d4 = 0.10915 m, d5 = 0.09465 m, d6 = 0.0823 m.
    In Craig M-DH (i = 1..6):
      alpha = [0, pi/2, 0, 0, pi/2, -pi/2]
      a     = [0, 0, -0.425, -0.39225, 0, 0]
      d     = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]
    """
    dof = 6
    alpha = np.array([0.0, np.pi / 2.0, 0.0, 0.0, np.pi / 2.0, -np.pi / 2.0])
    a = np.array([0.0, 0.0, -0.425, -0.39225, 0.0, 0.0])
    d = np.array([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823])
    theta_offset = np.zeros(dof)

    # Table I: Gear ratio and motor torque constant of UR5
    gear_ratio = np.array([101.0, 101.0, 101.0, 101.0, 101.0, 101.0])
    motor_constant = np.array([0.125, 0.125, 0.125, 0.0922, 0.0922, 0.0922])

    # Physically feasible UR5 link inertial parameters calibrated to UR5 specs & Table VIII magnitudes
    masses = np.array([3.70, 8.393, 2.33, 1.219, 1.219, 0.1879])
    com = np.array([
        [0.0, -0.02561, 0.00193],
        [-0.2125, 0.0, 0.11336],
        [-0.150, 0.0, 0.0265],
        [0.0, -0.0018, 0.01634],
        [0.0, 0.0018, 0.01634],
        [0.0, 0.0, -0.00116],
    ])
    ic_diag = np.array([
        [0.010267, 0.010267, 0.00666],
        [0.0228, 0.22689, 0.2238],
        [0.0051, 0.04944, 0.0475],
        [0.00255, 0.00255, 0.00219],
        [0.00255, 0.00255, 0.00219],
        [0.00018, 0.00018, 0.00014],
    ])
    ic_off = np.array([
        [0.0, 0.0, 0.0],
        [0.0008, -0.0012, 0.0005],
        [0.0004, -0.0006, 0.0003],
        [0.0001, 0.0, 0.0],
        [0.0, 0.0001, 0.0],
        [0.0, 0.0, 0.0],
    ])
    # Rotor inertias (note: small values on wrist joints 4-6 so unconstrained noisy LS can yield slight negative Ia,
    # reproducing Table VIII where LS gives Ia4..Ia6 < 0 while FBPE-OLS and IHLS guarantee Ia > 0)
    ia = np.array([0.085, 0.095, 0.0256, 0.0008, 0.0008, 0.0006])

    # Stribeck and linear friction ground truth directly aligned with Table VIII (IHLS column)
    fc = np.array([7.158, 8.435, 8.349, 2.131, 2.024, 2.336])
    fv = np.array([6.316, 4.822, 7.784, 1.034, 1.611, 1.109])
    fd = np.array([-4.769, -5.833, -5.488, -1.667, -1.380, -1.947])
    gamma = np.array([51.97, 21.51, 33.80, 21.24, 21.38, 13.82])
    bias = np.array([0.003, -0.008, 0.005, -0.006, 0.006, -0.004])

    return RobotConfig(
        name="UR5",
        dof=dof,
        alpha=alpha,
        a=a,
        d=d,
        theta_offset=theta_offset,
        gravity=np.array([0.0, 0.0, -9.81]),
        dt=0.008,          # 8 ms (125 Hz)
        duration=20.0,     # 20 s -> 2500 samples per repetition
        cutoff_hz=20.0,    # 20 Hz 3rd-order zero-phase Butterworth
        filter_order=3,
        bpnn_val_ratio=0.1,  # 9:1 train/val split (Section V-B3)
        gear_ratio=gear_ratio,
        motor_constant=motor_constant,
        q_min=np.array([-2.6, -2.4, -2.4, -2.6, -2.6, -2.8]),
        q_max=np.array([2.6, 0.4, 2.4, 2.6, 2.6, 2.8]),
        dq_max=np.array([2.2, 2.2, 2.5, 2.8, 2.8, 3.0]),
        ddq_max=np.array([6.0, 6.0, 7.0, 8.0, 8.0, 9.0]),
        true_link_masses=masses,
        true_link_com=com,
        true_link_ic_diag=ic_diag,
        true_link_ic_off=ic_off,
        true_ia=ia,
        true_fc=fc,
        true_fv=fv,
        true_fd=fd,
        true_gamma=gamma,
        true_bias=bias,
    )


def get_panda_config() -> RobotConfig:
    """Return Franka Emika Panda 7-DOF configuration aligned with Gaz et al. (2019) [25],
    Appendix B, and Table IX of Huang et al. (2023).
    """
    dof = 7
    alpha = np.array([0.0, -np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0, np.pi / 2.0, np.pi / 2.0])
    a = np.array([0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088])
    d = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.107])
    theta_offset = np.zeros(dof)

    # Physically feasible Panda link parameters adapted from Gaz et al. (2019) & Table IX
    masses = np.array([4.970, 0.646, 3.228, 3.587, 1.225, 1.666, 0.735])
    com = np.array([
        [0.00387, 0.00208, -0.04762],
        [-0.00314, -0.02872, 0.00349],
        [0.02751, 0.03925, -0.06650],
        [-0.05317, 0.10441, 0.02745],
        [-0.01195, 0.04106, -0.03843],
        [0.06014, -0.01411, -0.01051],
        [0.01051, -0.00425, 0.06159],
    ])
    ic_diag = np.array([
        [0.0703, 0.0706, 0.0091],
        [0.0079, 0.0281, 0.0259],
        [0.0372, 0.0361, 0.0108],
        [0.0258, 0.0195, 0.0283],
        [0.0355, 0.0294, 0.0086],
        [0.0020, 0.0043, 0.0054],
        [0.0125, 0.0100, 0.0048],
    ])
    ic_off = np.array([
        [-0.0001, 0.0006, 0.0003],
        [-0.0003, 0.0002, 0.0001],
        [-0.0004, -0.0011, -0.0012],
        [0.0007, -0.0002, 0.0008],
        [-0.0002, -0.0004, 0.0002],
        [0.0001, -0.0001, 0.0001],
        [-0.0001, -0.0001, -0.0001],
    ])
    # Small reflected rotor inertias on Panda joints 3..7 (Table IX shows LS gets slightly negative Ia3..7 while IHLS ~1e-5..1e-3)
    ia = np.array([0.0020, 0.0025, 0.0004, 0.0004, 0.0003, 0.0003, 0.0002])

    # Stribeck and linear friction ground truth aligned with Table IX (IHLS column)
    fc = np.array([0.393, 0.496, 0.208, 0.234, 0.414, 0.320, 0.219])
    fv = np.array([0.089, 0.339, 0.065, 0.045, 0.102, 0.030, 0.049])
    fd = np.array([-0.423, -0.415, -0.232, -0.246, -0.378, -0.281, -0.150])
    gamma = np.array([127.25, 104.42, 174.98, 104.68, 108.81, 237.08, 49.53])
    bias = np.array([0.002, -0.005, 0.003, -0.004, 0.003, -0.002, 0.001])

    return RobotConfig(
        name="Panda",
        dof=dof,
        alpha=alpha,
        a=a,
        d=d,
        theta_offset=theta_offset,
        gravity=np.array([0.0, 0.0, -9.81]),
        dt=0.010,          # 10 ms (100 Hz)
        duration=30.0,     # 30 s -> 3000 samples per repetition
        cutoff_hz=4.0,     # 4 Hz 3rd-order zero-phase Butterworth
        filter_order=3,
        bpnn_val_ratio=0.2,  # 8:2 train/val split (Section V-C3)
        gear_ratio=None,
        motor_constant=None,
        q_min=np.array([-2.6, -1.6, -2.6, -2.9, -2.6, 0.1, -2.6]),
        q_max=np.array([2.6, 1.6, 2.6, -0.2, 2.6, 3.5, 2.6]),
        dq_max=np.array([1.9, 1.9, 1.9, 1.9, 2.3, 2.3, 2.3]),
        ddq_max=np.array([5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0]),
        true_link_masses=masses,
        true_link_com=com,
        true_link_ic_diag=ic_diag,
        true_link_ic_off=ic_off,
        true_ia=ia,
        true_fc=fc,
        true_fv=fv,
        true_fd=fd,
        true_gamma=gamma,
        true_bias=bias,
    )
