"""Unified Robot Configuration Model (YAML/JSON) and Torque <-> Current Bijective Conversions."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, List
import numpy as np
import yaml


@dataclass
class DHJointParam:
    """Single joint DH parameter entry."""

    joint: int
    name: str
    alpha_rad: float
    a_m: float
    d_m: float
    theta_offset_rad: float = 0.0
    joint_type: str = "revolute"


@dataclass
class DriveParameters:
    """Motor current <-> Joint torque conversion coefficients.

    Unified model:
        tau_j(i_j) = k2_j * i_j^2 * sign(i_j) + k1_j * i_j + k0_j
    """

    mode: str  # "linear_gain_gear" | "quadratic_polynomial"
    motor_gain_nm_per_a: List[float]
    gear_ratio: List[float]
    k1_nm_per_a: List[float]
    k2_nm_per_a2: List[float]
    k0_nm: List[float]

    def sync_linear_k1_if_needed(self) -> None:
        """When mode == 'linear_gain_gear', synchronize k1 = motor_gain * gear_ratio, k2 = 0."""
        if self.mode == "linear_gain_gear":
            self.k1_nm_per_a = [
                float(g) * float(r)
                for g, r in zip(self.motor_gain_nm_per_a, self.gear_ratio)
            ]
            self.k2_nm_per_a2 = [0.0 for _ in self.k1_nm_per_a]


@dataclass
class JointLimits:
    """Kinematic joint safety limits."""

    q_min_rad: List[float]
    q_max_rad: List[float]
    dq_max_rad_s: List[float]
    ddq_max_rad_s2: List[float]


@dataclass
class LinkInertialPrior:
    """Nominal CAD/datasheet link mass, CoM, inertia tensor, and rotor inertia."""

    link: int
    mass_kg: float = 0.0
    com_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    inertia_origin_kgm2: List[float] = field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    rotor_inertia_kgm2: float = 0.0


@dataclass
class RobotConfig:
    """Standardized robot kinematic, drive, limit, and inertial configuration."""

    robot_id: str
    robot_name: str
    dof: int
    dh_convention: str = "modified"  # "modified" (Craig MDH) | "standard" (Classic SDH)
    sampling_rate_hz: float = 1000.0
    gravity_vec_mps2: List[float] = field(default_factory=lambda: [0.0, 0.0, -9.81])
    description: str = ""
    schema_version: str = "1.0"
    dh_parameters: List[DHJointParam] = field(default_factory=list)
    drive_parameters: DriveParameters = field(
        default_factory=lambda: DriveParameters(
            mode="linear_gain_gear",
            motor_gain_nm_per_a=[1.0] * 6,
            gear_ratio=[100.0] * 6,
            k1_nm_per_a=[100.0] * 6,
            k2_nm_per_a2=[0.0] * 6,
            k0_nm=[0.0] * 6,
        )
    )
    joint_limits: JointLimits = field(
        default_factory=lambda: JointLimits(
            q_min_rad=[-3.1415927] * 6,
            q_max_rad=[3.1415927] * 6,
            dq_max_rad_s=[3.14] * 6,
            ddq_max_rad_s2=[10.0] * 6,
        )
    )
    has_inertial_prior: bool = False
    nominal_links: List[LinkInertialPrior] = field(default_factory=list)

    def validate(self) -> None:
        """Validate dimensions and monotonic current-torque coefficients."""
        if self.dof < 1:
            raise ValueError(f"dof must be >= 1, got {self.dof}")
        if self.dh_convention not in ("modified", "standard"):
            raise ValueError(
                f"dh_convention must be 'modified' or 'standard', got {self.dh_convention!r}"
            )
        if len(self.dh_parameters) != self.dof:
            raise ValueError(
                f"Expected {self.dof} dh_parameters rows, got {len(self.dh_parameters)}"
            )
        dp = self.drive_parameters
        for field_name, arr in [
            ("motor_gain_nm_per_a", dp.motor_gain_nm_per_a),
            ("gear_ratio", dp.gear_ratio),
            ("k1_nm_per_a", dp.k1_nm_per_a),
            ("k2_nm_per_a2", dp.k2_nm_per_a2),
            ("k0_nm", dp.k0_nm),
        ]:
            if len(arr) != self.dof:
                raise ValueError(
                    f"drive_parameters.{field_name} length ({len(arr)}) != dof ({self.dof})"
                )
        for j, (k1, k2) in enumerate(zip(dp.k1_nm_per_a, dp.k2_nm_per_a2)):
            if k1 <= 0.0:
                raise ValueError(
                    f"Joint {j+1} k1_nm_per_a must be strictly positive for monotonic inversion, got {k1}"
                )
            if k2 < 0.0:
                raise ValueError(
                    f"Joint {j+1} k2_nm_per_a2 must be >= 0 for monotonic inversion, got {k2}"
                )

    @property
    def alpha_rad(self) -> np.ndarray:
        return np.array([p.alpha_rad for p in self.dh_parameters], dtype=np.float64)

    @property
    def a_m(self) -> np.ndarray:
        return np.array([p.a_m for p in self.dh_parameters], dtype=np.float64)

    @property
    def d_m(self) -> np.ndarray:
        return np.array([p.d_m for p in self.dh_parameters], dtype=np.float64)

    @property
    def theta_offset_rad(self) -> np.ndarray:
        return np.array([p.theta_offset_rad for p in self.dh_parameters], dtype=np.float64)

    @property
    def nominal_masses_kg(self) -> np.ndarray:
        if len(self.nominal_links) == self.dof:
            return np.array([lk.mass_kg for lk in self.nominal_links], dtype=np.float64)
        return np.ones(self.dof, dtype=np.float64)

    def current_to_torque(self, current: np.ndarray) -> np.ndarray:
        """Forward electromechanical conversion: tau_j = k2_j * i_j^2 * sign(i_j) + k1_j * i_j + k0_j."""
        i_arr = np.asarray(current, dtype=np.float64)
        single = i_arr.ndim == 1
        i_2d = np.atleast_2d(i_arr)
        if i_2d.shape[1] != self.dof:
            raise ValueError(f"Expected current with {self.dof} columns, got {i_2d.shape}")

        k1 = np.asarray(self.drive_parameters.k1_nm_per_a, dtype=np.float64)[None, :]
        k2 = np.asarray(self.drive_parameters.k2_nm_per_a2, dtype=np.float64)[None, :]
        k0 = np.asarray(self.drive_parameters.k0_nm, dtype=np.float64)[None, :]

        tau_2d = k2 * (i_2d**2) * np.sign(i_2d) + k1 * i_2d + k0
        return tau_2d[0] if single else tau_2d

    def torque_to_current(self, torque: np.ndarray) -> np.ndarray:
        """Exact monotonic inverse conversion: tau_j -> i_j."""
        t_arr = np.asarray(torque, dtype=np.float64)
        single = t_arr.ndim == 1
        t_2d = np.atleast_2d(t_arr)
        if t_2d.shape[1] != self.dof:
            raise ValueError(f"Expected torque with {self.dof} columns, got {t_2d.shape}")

        k1 = np.asarray(self.drive_parameters.k1_nm_per_a, dtype=np.float64)
        k2 = np.asarray(self.drive_parameters.k2_nm_per_a2, dtype=np.float64)
        k0 = np.asarray(self.drive_parameters.k0_nm, dtype=np.float64)

        i_2d = np.zeros_like(t_2d)
        for j in range(self.dof):
            rhs = t_2d[:, j] - k0[j]
            if abs(k2[j]) < 1e-12:
                i_2d[:, j] = rhs / k1[j]
            else:
                sgn = np.sign(rhs)
                abs_rhs = np.abs(rhs)
                disc = k1[j] ** 2 + 4.0 * k2[j] * abs_rhs
                abs_i = (-k1[j] + np.sqrt(np.maximum(disc, 0.0))) / (2.0 * k2[j])
                i_2d[:, j] = sgn * abs_i
        return i_2d[0] if single else i_2d

    def to_dict(self) -> dict[str, Any]:
        """Serialize RobotConfig to standard YAML/JSON dictionary."""
        return {
            "schema_version": self.schema_version,
            "robot_id": self.robot_id,
            "robot_name": self.robot_name,
            "description": self.description,
            "dof": int(self.dof),
            "dh_convention": self.dh_convention,
            "sampling_rate_hz": float(self.sampling_rate_hz),
            "gravity_vec_mps2": [float(x) for x in self.gravity_vec_mps2],
            "dh_parameters": [
                {
                    "joint": int(p.joint),
                    "name": p.name,
                    "alpha_rad": float(p.alpha_rad),
                    "a_m": float(p.a_m),
                    "d_m": float(p.d_m),
                    "theta_offset_rad": float(p.theta_offset_rad),
                    "joint_type": p.joint_type,
                }
                for p in self.dh_parameters
            ],
            "drive_parameters": {
                "mode": self.drive_parameters.mode,
                "motor_gain_nm_per_a": [float(x) for x in self.drive_parameters.motor_gain_nm_per_a],
                "gear_ratio": [float(x) for x in self.drive_parameters.gear_ratio],
                "k1_nm_per_a": [float(x) for x in self.drive_parameters.k1_nm_per_a],
                "k2_nm_per_a2": [float(x) for x in self.drive_parameters.k2_nm_per_a2],
                "k0_nm": [float(x) for x in self.drive_parameters.k0_nm],
            },
            "joint_limits": {
                "q_min_rad": [float(x) for x in self.joint_limits.q_min_rad],
                "q_max_rad": [float(x) for x in self.joint_limits.q_max_rad],
                "dq_max_rad_s": [float(x) for x in self.joint_limits.dq_max_rad_s],
                "ddq_max_rad_s2": [float(x) for x in self.joint_limits.ddq_max_rad_s2],
            },
            "nominal_inertials": {
                "has_prior": bool(self.has_inertial_prior),
                "links": [
                    {
                        "link": int(lk.link),
                        "mass_kg": float(lk.mass_kg),
                        "com_m": [float(x) for x in lk.com_m],
                        "inertia_origin_kgm2": [float(x) for x in lk.inertia_origin_kgm2],
                        "rotor_inertia_kgm2": float(lk.rotor_inertia_kgm2),
                    }
                    for lk in self.nominal_links
                ],
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RobotConfig:
        """Deserialize RobotConfig from standard dictionary."""
        dof = int(raw["dof"])
        dh_list = [
            DHJointParam(
                joint=int(item.get("joint", idx + 1)),
                name=str(item.get("name", f"joint_{idx + 1}")),
                alpha_rad=float(item["alpha_rad"]),
                a_m=float(item["a_m"]),
                d_m=float(item["d_m"]),
                theta_offset_rad=float(item.get("theta_offset_rad", 0.0)),
                joint_type=str(item.get("joint_type", "revolute")),
            )
            for idx, item in enumerate(raw["dh_parameters"])
        ]

        dp_raw = raw.get("drive_parameters", {})
        mode = str(dp_raw.get("mode", "linear_gain_gear"))
        gains = [float(x) for x in dp_raw.get("motor_gain_nm_per_a", [1.0] * dof)]
        ratios = [float(x) for x in dp_raw.get("gear_ratio", [100.0] * dof)]
        default_k1 = [g * r for g, r in zip(gains, ratios)]
        k1 = [float(x) for x in dp_raw.get("k1_nm_per_a", default_k1)]
        k2 = [float(x) for x in dp_raw.get("k2_nm_per_a2", [0.0] * dof)]
        k0 = [float(x) for x in dp_raw.get("k0_nm", [0.0] * dof)]
        drive = DriveParameters(
            mode=mode,
            motor_gain_nm_per_a=gains,
            gear_ratio=ratios,
            k1_nm_per_a=k1,
            k2_nm_per_a2=k2,
            k0_nm=k0,
        )

        jl_raw = raw.get("joint_limits", {})
        limits = JointLimits(
            q_min_rad=[float(x) for x in jl_raw.get("q_min_rad", [-3.1415927] * dof)],
            q_max_rad=[float(x) for x in jl_raw.get("q_max_rad", [3.1415927] * dof)],
            dq_max_rad_s=[float(x) for x in jl_raw.get("dq_max_rad_s", [3.14] * dof)],
            ddq_max_rad_s2=[float(x) for x in jl_raw.get("ddq_max_rad_s2", [10.0] * dof)],
        )

        ni_raw = raw.get("nominal_inertials", {})
        has_prior = bool(ni_raw.get("has_prior", False))
        links_raw = ni_raw.get("links", [])
        links = []
        for idx in range(dof):
            if idx < len(links_raw):
                lk = links_raw[idx]
                inertia_val = lk.get(
                    "inertia_origin_kgm2",
                    lk.get("inertia_ origin_kgm2", [0.0] * 6),
                )
                links.append(
                    LinkInertialPrior(
                        link=int(lk.get("link", idx + 1)),
                        mass_kg=float(lk.get("mass_kg", 0.0)),
                        com_m=[float(x) for x in lk.get("com_m", [0.0, 0.0, 0.0])],
                        inertia_origin_kgm2=[float(x) for x in inertia_val],
                        rotor_inertia_kgm2=float(lk.get("rotor_inertia_kgm2", 0.0)),
                    )
                )
            else:
                links.append(LinkInertialPrior(link=idx + 1))

        cfg = cls(
            schema_version=str(raw.get("schema_version", "1.0")),
            robot_id=str(raw["robot_id"]),
            robot_name=str(raw.get("robot_name", raw["robot_id"])),
            description=str(raw.get("description", "")),
            dof=dof,
            dh_convention=str(raw.get("dh_convention", "modified")),
            sampling_rate_hz=float(raw.get("sampling_rate_hz", 1000.0)),
            gravity_vec_mps2=[float(x) for x in raw.get("gravity_vec_mps2", [0.0, 0.0, -9.81])],
            dh_parameters=dh_list,
            drive_parameters=drive,
            joint_limits=limits,
            has_inertial_prior=has_prior,
            nominal_links=links,
        )
        cfg.validate()
        return cfg

    @classmethod
    def load_file(cls, path: str | Path) -> RobotConfig:
        """Load RobotConfig from a .yaml, .yml, or .json file."""
        fpath = Path(path)
        text = fpath.read_text(encoding="utf-8")
        if fpath.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            raw = yaml.safe_load(text)
        return cls.from_dict(raw)

    def save_file(self, path: str | Path) -> Path:
        """Save RobotConfig to a .yaml or .json file."""
        self.validate()
        fpath = Path(path)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if fpath.suffix.lower() == ".json":
            fpath.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            fpath.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        return fpath


def load_all_builtin_robot_configs(configs_dir: str | Path) -> dict[str, RobotConfig]:
    """Scan configs directory and return {robot_id: RobotConfig} for all valid robot YAML/JSON files."""
    cdir = Path(configs_dir)
    out: dict[str, RobotConfig] = {}
    for p in sorted(list(cdir.glob("*.yaml")) + list(cdir.glob("*.yml")) + list(cdir.glob("*.json"))):
        if p.name == "algorithm_registry.yaml":
            continue
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "robot_id" in raw and "dh_parameters" in raw:
                cfg = RobotConfig.from_dict(raw)
                out[cfg.robot_id] = cfg
        except Exception:
            continue
    return out
