# Upstream RBD Parametric Model (RBDPD) LMI-SDP Identification Summary

- **SDP Solver**: `CLARABEL` (via `cvxpy`)
- **Full Standard Parameters**: `72` (10 inertial + 2 friction per link)
- **Minimal Base Parameters**: `48`
- **Minimum Spatial Inertia Eigenvalue** $\min_i \lambda_{\min}(D_i(\delta_i))$: `0.000100` (> 0, physically feasible)
- **Minimum Friction Coefficient**: `0.961654` (> 0, physically feasible)

## Per-Link Identified Physical Feasibility Diagnostics

| Link | Mass $m_i$ (kg) | $\lambda_{\min}(D_i)$ | Coulomb $k_{i1}$ (Nm) | Viscous $k_{i2}$ (Nm·s/rad) | Excitation Fit RMSE (Nm) |
| --- | --- | --- | --- | --- | --- |
| Joint 1 | 0.0366 | 0.000100 | 18.8738 | 17.7305 | 3.9447 |
| Joint 2 | 9.4081 | 0.000100 | 24.2942 | 27.3996 | 4.3727 |
| Joint 3 | 10.2273 | 0.000100 | 11.3178 | 11.5217 | 2.9811 |
| Joint 4 | 10.5353 | 0.000100 | 3.2415 | 3.5677 | 1.1603 |
| Joint 5 | 0.5708 | 0.000100 | 4.0837 | 2.9989 | 1.0870 |
| Joint 6 | 0.1654 | 0.000100 | 1.7690 | 0.9617 | 0.5506 |
