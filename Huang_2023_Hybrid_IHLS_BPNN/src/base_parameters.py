"""Minimal base parameter mapping (Gautier 1990 QR method) strictly aligned with
Appendix A/B and Table VIII/IX of Huang et al. (2023).

Given the 11*n standard inertial parameters:
    beta_is = [M_1, MX_1, MY_1, MZ_1, XX_1, XY_1, XZ_1, YY_1, YZ_1, ZZ_1, Ia_1, ..., Ia_n]^T,
we compute:
  1) independent column indices `indep_std_indices` (length n_ib) so that
     Phi_ib = Phi_is[:, indep_std_indices]
  2) full linear regrouping matrix `P_ib` of shape (n_ib, 11*n) so that
     beta_ib = P_ib @ beta_is
     and Phi_is @ beta_is == Phi_ib @ beta_ib identically to machine precision (~1e-15).

Parameter ordering matches Table VIII (UR5: beta_1..beta_36, Ia3..Ia6 -> 40 inertial params)
and Table IX (Panda: beta_1..beta_43, Ia3..Ia7 -> 48 inertial params).
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from .robots import RobotConfig
from .kinematics_dynamics import compute_inertial_standard_regressor, compute_friction_regressor


@dataclass
class BaseParameterStructure:
    robot_name: str
    dof: int
    n_ib: int
    indep_std_indices: np.ndarray   # shape (n_ib,), column indices into Phi_is (11*dof)
    p_ib: np.ndarray                # shape (n_ib, 11*dof), maps beta_is -> beta_ib
    ib_names: List[str]             # ['beta_1', ..., 'beta_36', 'Ia3', ..., 'Ia6']
    std_names: List[str]            # length 11*dof names of standard inertial parameters
    symbolic_expressions: List[str] # human-readable linear combination expressions

    def compute_inertial_base_regressor(
        self,
        robot: RobotConfig,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """Compute Phi_ib of shape (M, dof, n_ib)."""
        phi_is = compute_inertial_standard_regressor(robot, q, dq, ddq)
        return phi_is[:, :, self.indep_std_indices]

    def compute_full_base_regressor(
        self,
        robot: RobotConfig,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
        friction_mode: str = "linear",
        gamma_s: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute full base regressor Phi_b = [Phi_ib, Phi_f] of shape (M, dof, n_ib + 3*dof)."""
        phi_ib = self.compute_inertial_base_regressor(robot, q, dq, ddq)
        phi_f = compute_friction_regressor(dq, mode=friction_mode, gamma_s=gamma_s)
        return np.concatenate([phi_ib, phi_f], axis=2)

    def map_standard_to_base_inertial(self, beta_is: np.ndarray) -> np.ndarray:
        """Map 11*dof standard inertial parameters to n_ib minimal inertial base parameters."""
        return self.p_ib @ np.asarray(beta_is, dtype=float)


def build_base_parameter_structure(robot: RobotConfig, seed: int = 12345, n_samples: int = 800) -> BaseParameterStructure:
    """Construct the minimal base parameter mapping via Gautier's QR decomposition."""
    rng = np.random.default_rng(seed)
    n = robot.dof
    q = rng.uniform(-np.pi, np.pi, size=(n_samples, n))
    dq = rng.uniform(-2.5, 2.5, size=(n_samples, n))
    ddq = rng.uniform(-6.0, 6.0, size=(n_samples, n))

    phi_is = compute_inertial_standard_regressor(robot, q, dq, ddq).reshape(n_samples * n, 11 * n)

    names_11 = ["M", "MX", "MY", "MZ", "XX", "XY", "XZ", "YY", "YZ", "ZZ", "Ia"]
    std_names = [f"{names_11[p]}{j + 1}" for j in range(n) for p in range(11)]

    # Gautier canonical ordering per link: [XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M] (+ Ia for links 1 & 2,
    # while Ia3..Ian are appended after link parameters so they appear explicitly as Ia3..Ian as in Table VIII/IX)
    gautier_perm = [4, 5, 6, 7, 8, 9, 1, 2, 3, 0, 10]
    ordered_cols: List[int] = []
    for j in range(n):
        for p in gautier_perm:
            if p == 10 and j >= 2:
                continue
            ordered_cols.append(11 * j + p)
    for j in range(2, n):
        ordered_cols.append(11 * j + 10)

    phi_ord = phi_is[:, ordered_cols]
    _, r_mat = np.linalg.qr(phi_ord, mode="reduced")

    col_norms = np.linalg.norm(phi_ord, axis=0)
    diag_r = np.abs(np.diag(r_mat))
    tol = 1e-7 * np.maximum(1.0, col_norms)
    indep_ord_pos = np.where(diag_r > tol)[0]

    r1 = r_mat[np.ix_(indep_ord_pos, indep_ord_pos)]
    p_ord = np.linalg.solve(r1, r_mat[indep_ord_pos, :])
    p_ord[np.abs(p_ord) < 1e-10] = 0.0

    # Map back to original 11*n standard inertial parameter ordering
    n_ib = len(indep_ord_pos)
    p_ib = np.zeros((n_ib, 11 * n), dtype=float)
    for row_idx in range(n_ib):
        for ord_col_idx, orig_col_idx in enumerate(ordered_cols):
            p_ib[row_idx, orig_col_idx] = p_ord[row_idx, ord_col_idx]

    indep_std_indices = np.array([ordered_cols[pos] for pos in indep_ord_pos], dtype=int)

    # Naming aligned with Table VIII (beta_1..beta_36, Ia3..Ia6) and Table IX (beta_1..beta_43, Ia3..Ia7)
    n_ia_explicit = max(0, n - 2)
    n_link_base = n_ib - n_ia_explicit
    ib_names: List[str] = []
    for k in range(n_link_base):
        ib_names.append(f"beta_{k + 1}")
    for j in range(2, n):
        ib_names.append(f"Ia{j + 1}")

    symbolic_expressions: List[str] = []
    for row_idx in range(n_ib):
        terms = []
        for col_idx in range(11 * n):
            val = p_ib[row_idx, col_idx]
            if abs(val) > 1e-8:
                if abs(val - 1.0) < 1e-7:
                    terms.append(f"+ {std_names[col_idx]}")
                elif abs(val + 1.0) < 1e-7:
                    terms.append(f"- {std_names[col_idx]}")
                else:
                    terms.append(f"{val:+.6g}*{std_names[col_idx]}")
        expr = " ".join(terms).lstrip("+ ").strip()
        symbolic_expressions.append(f"{ib_names[row_idx]} = {expr}")

    return BaseParameterStructure(
        robot_name=robot.name,
        dof=n,
        n_ib=n_ib,
        indep_std_indices=indep_std_indices,
        p_ib=p_ib,
        ib_names=ib_names,
        std_names=std_names,
        symbolic_expressions=symbolic_expressions,
    )
