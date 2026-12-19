# Reproduction Summary: Huang et al. (IEEE T-RO 2023)

## 1. UR5 Validation & Test Results (6-DOF)

### Table II: RMSE of UR5-VT1 to UR5-VT4 (Nm)

| Trajectory | Method | joint1 | joint2 | joint3 | joint4 | joint5 | joint6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UR5-VT1 | LS | 1.1017 | 1.6307 | 1.0948 | 0.6499 | 0.4404 | 0.3600 |
| UR5-VT1 | FBPE-OLS | 0.8793 | 1.6233 | 1.0725 | 0.6123 | 0.3980 | 0.3344 |
| UR5-VT1 | IHLS | 0.4645 | 0.8750 | 0.5663 | 0.2107 | 0.2376 | 0.1730 |
| UR5-VT2 | LS | 1.0276 | 1.7352 | 1.2896 | 0.6164 | 0.3839 | 0.3321 |
| UR5-VT2 | FBPE-OLS | 0.8651 | 1.6810 | 1.2626 | 0.5286 | 0.3236 | 0.3573 |
| UR5-VT2 | IHLS | 0.4829 | 0.8792 | 0.6108 | 0.2768 | 0.2230 | 0.1846 |
| UR5-VT3 | LS | 1.1440 | 1.9290 | 1.0447 | 0.6430 | 0.4509 | 0.4316 |
| UR5-VT3 | FBPE-OLS | 0.9090 | 1.8151 | 0.9708 | 0.5715 | 0.4168 | 0.4213 |
| UR5-VT3 | IHLS | 0.5159 | 0.9050 | 0.5753 | 0.2594 | 0.2325 | 0.1762 |
| UR5-VT4 | LS | 1.0932 | 1.9191 | 1.2618 | 0.4626 | 0.4131 | 0.3683 |
| UR5-VT4 | FBPE-OLS | 0.9331 | 1.8472 | 1.2142 | 0.4368 | 0.3610 | 0.3593 |
| UR5-VT4 | IHLS | 0.4884 | 0.8852 | 0.6287 | 0.2438 | 0.2458 | 0.1887 |

### Table III: Overall Percentage of the Relative Torque Error of UR5-VT1 to UR5-VT4 (%)

| Method | VT1 | VT2 | VT3 | VT4 |
| --- | --- | --- | --- | --- |
| LS | 7.24 | 6.37 | 6.35 | 7.74 |
| FBPE-OLS | 6.85 | 6.01 | 5.78 | 7.29 |
| IHLS | 3.59 | 3.13 | 3.02 | 3.67 |

### Table IV: Overall Percentage of the Relative Torque Error of UR5 Testing Set (%)

| Method | UR5-Test1 | UR5-Test2 | UR5-Test3 | UR5-Test4 |
| --- | --- | --- | --- | --- |
| LS | 6.92 | 6.63 | 6.55 | 7.59 |
| FBPE-OLS | 6.35 | 6.17 | 6.29 | 7.08 |
| IHLS | 3.61 | 3.39 | 2.99 | 3.48 |
| IHLS-BPNN | 3.40 | 3.34 | 2.90 | 3.38 |

## 2. Franka Emika Panda Validation & Test Results (7-DOF)

### Table V: RMSE of Panda-VT1 to Panda-VT4 (Nm)

| Trajectory | Method | joint1 | joint2 | joint3 | joint4 | joint5 | joint6 | joint7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Panda-VT1 | LS | 0.0625 | 0.1161 | 0.0563 | 0.0658 | 0.0672 | 0.0383 | 0.0271 |
| Panda-VT1 | FBPE-OLS | 0.0633 | 0.1134 | 0.0508 | 0.0629 | 0.0663 | 0.0375 | 0.0259 |
| Panda-VT1 | IHLS | 0.0584 | 0.0963 | 0.0412 | 0.0582 | 0.0441 | 0.0334 | 0.0185 |
| Panda-VT2 | LS | 0.0812 | 0.0988 | 0.0650 | 0.0669 | 0.0484 | 0.0426 | 0.0227 |
| Panda-VT2 | FBPE-OLS | 0.0806 | 0.0982 | 0.0600 | 0.0632 | 0.0479 | 0.0420 | 0.0223 |
| Panda-VT2 | IHLS | 0.0587 | 0.0929 | 0.0434 | 0.0530 | 0.0375 | 0.0342 | 0.0192 |
| Panda-VT3 | LS | 0.0821 | 0.1041 | 0.0521 | 0.0657 | 0.0508 | 0.0434 | 0.0273 |
| Panda-VT3 | FBPE-OLS | 0.0790 | 0.1025 | 0.0483 | 0.0631 | 0.0508 | 0.0421 | 0.0275 |
| Panda-VT3 | IHLS | 0.0590 | 0.1145 | 0.0428 | 0.0568 | 0.0342 | 0.0375 | 0.0182 |
| Panda-VT4 | LS | 0.0719 | 0.1171 | 0.0505 | 0.0662 | 0.0557 | 0.0417 | 0.0305 |
| Panda-VT4 | FBPE-OLS | 0.0717 | 0.1140 | 0.0485 | 0.0625 | 0.0535 | 0.0416 | 0.0301 |
| Panda-VT4 | IHLS | 0.0612 | 0.1061 | 0.0417 | 0.0546 | 0.0397 | 0.0339 | 0.0209 |

### Table VI: Overall Percentage of the Relative Torque Error of Panda-VT1 to Panda-VT4 (%)

| Method | Panda-VT1 | Panda-VT2 | Panda-VT3 | Panda-VT4 |
| --- | --- | --- | --- | --- |
| LS | 0.64 | 0.56 | 0.56 | 0.68 |
| FBPE-OLS | 0.62 | 0.55 | 0.55 | 0.66 |
| IHLS | 0.52 | 0.46 | 0.51 | 0.58 |

### Table VII: Overall Percentage of the Relative Torque Error of Panda Testing Set (%)

| Method | Panda-Test1 | Panda-Test2 | Panda-Test3 | Panda-Test4 |
| --- | --- | --- | --- | --- |
| LS | 0.52 | 0.55 | 0.52 | 0.71 |
| FBPE-OLS | 0.51 | 0.53 | 0.51 | 0.70 |
| IHLS | 0.46 | 0.44 | 0.45 | 0.56 |
| IHLS-BPNN | 0.41 | 0.42 | 0.40 | 0.53 |
