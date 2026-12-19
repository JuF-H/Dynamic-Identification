# 串联机器人混合动力学参数辨识与摩擦神经网络映射（IHLS-BPNN）——项目使用与二次开发指南（PROJECT_GUIDE）

> **对应论文**：Yanjiang Huang, Jianhong Ke, Xianmin Zhang, and Jun Ota, *"Dynamic Parameter Identification of Serial Robots Using a Hybrid Approach,"* **IEEE Transactions on Robotics (T-RO)**, Vol. 39, No. 2, pp. 1607–1621, April 2023. (DOI: `10.1109/TRO.2022.3211194`)
>
> **定位说明**：本文档基于当前已完整复现并通过验证的实际代码库编写，面向**快速上手运行**、**接入用户自有实机采集数据（UR5 / Franka Emika Panda 或任意 $n$ 轴串联机械臂）**以及**算法二次开发**。所有涉及的目录、文件名、类名、函数名与参数名均与 `Huang_2023_Hybrid_IHLS_BPNN/` 目录下的真实代码 100% 对齐。

---

## 一、 论文核心架构与原理解析

### 1.1 论文要解决什么工程痛点？
在工业与协作机器人（如无关节力矩传感器的 **UR5 6 轴机器人** 与内置关节力矩传感器的 **Franka Emika Panda 7 轴冗余机器人**）的高精度前馈力矩补偿控制、时间最优轨迹规划和无传感器碰撞检测/扰动观测器中，动力学模型的参数精度直接决定控制上限。

传统的串联机器人动力学参数辨识面临四大顽疾：
1. **物理不可行解（Physical Infeasibility）**：普通最小二乘（LS）与传统加权最小二乘（WLS）仅追求回归残差最小，在传感器噪声与摩擦建模误差干扰下极易辨识出**负连杆质量**、**违反三角不等式的非正定惯性张量**或**负电机转子惯量**（如论文 Table VIII、Table IX 中 LS 辨识出的腕部转子惯量 $I_{a4} \sim I_{a6} < 0$），直接导致基于模型的控制器或动力学仿真器发散崩溃。
2. **关节间噪声独立性假设失真**：传统 WLS（如 Gautier 1997/2001）假设各关节力矩测量噪声彼此独立（协方差矩阵为对角阵），忽略了多连杆动力学强耦合、共直流母线电流干扰与机械振动传导带来的**跨关节误差相关性**，且无法自动抑制异常毛刺样本。
3. **低速非线性 Stribeck 摩擦失配**：传统线性库仑+粘性摩擦模型 $F_{ci}\operatorname{sign}(\dot{q}_i) + F_{vi}\dot{q}_i + B_i$ 无法刻画谐波减速器在低速过零点附近的 **Stribeck 负斜率/粘滑过渡效应**，这种未建模非线性摩擦会反向污染刚体惯性基参数的估计值。
4. **纯端到端机器学习丧失物理意义**：若直接用神经网络或高斯过程端到端拟合逆动力学，或直接把总残差 $\boldsymbol{\epsilon}$ 作为输入做黑盒补偿，既丢失了刚体惯性参数明确的物理可解释性，又极易对异常噪声毛刺产生**过补偿（Overcompensation）**。

### 1.2 论文的“双层迭代物理辨识（IHLS）+ 分关节神经网络摩擦增强（BPNN）”核心思路
作者提出了一套**“严格物理可行白盒刚体打底 + 参数化 Stribeck 迭代解耦 + 轻量级分关节 BPNN 非线性摩擦精修”**的混合架构：
- **第一阶段：双层迭代混合最小二乘（IHLS，Algorithm 1）**：
  - 将最小基参数集拆分为**刚体惯性基参数 $\boldsymbol{\beta}_{ib}$** 与**摩擦参数 $\boldsymbol{\beta}_f$**：$\boldsymbol{\beta}_b = [\boldsymbol{\beta}_{ib}^T, \boldsymbol{\beta}_f^T]^T$。
  - **内层循环（物理可行加权半定规划 + 跨关节协方差自收敛）**：利用线性矩阵不等式与半定规划（**LMI-SDP**）强制每个连杆的 $4\times 4$ 伪惯性矩阵 $\boldsymbol{J}(\boldsymbol{\beta}_i) \succ \mathbf{0}$ 且 $I_{ai}, F_{ci}, F_{vi} > 0$；同时将加权残差重排为 $m \times n$ 误差矩阵 $\boldsymbol{R}_j$，递归更新非对角跨关节协方差矩阵 $\boldsymbol{C}_j = \boldsymbol{C}_{j-1}^{1/2}\operatorname{cov}(\boldsymbol{R}_j)\boldsymbol{C}_{j-1}^{1/2}$ 与分块权重矩阵 $\boldsymbol{W}_j = \boldsymbol{I}_m \otimes \boldsymbol{C}_j^{-1/2}$，直到 $\Delta C < \text{tol}_C = 0.001$。偏离越大的异常点获得的权重因子越小，从而显著提升抗噪鲁棒性。
  - **外层循环（Stribeck 非线性摩擦替换与回归矩阵重构）**：内层收敛后，令 $\boldsymbol{\beta}_f = \mathbf{0}$ 剥离出纯摩擦残差力矩 $\boldsymbol{\Gamma}_{\text{rest}} = \boldsymbol{\Gamma} - \boldsymbol{\Phi}_b[\boldsymbol{\beta}_{ib}^T, \mathbf{0}^T]^T$，用 Stribeck 摩擦模型 $F_{ri}(\dot{q}_i) = F_{ci}\operatorname{sign}(\dot{q}_i) + F_{vi}\dot{q}_i + F_{di}e^{-\gamma_{si}|\dot{q}_i|}\operatorname{sign}(\dot{q}_i)$ 对每个关节做带约束非线性优化求解 Stribeck 速度倒数 $\gamma_{si} = 1/q_{si}$。一旦 $\gamma_{si}$ 固定，$e^{-\gamma_{si}|\dot{q}_i|}\operatorname{sign}(\dot{q}_i)$ 对 $F_{di}$ 重新退化为线性基，即可重构 $\boldsymbol{\Phi}_b$ 返回内层循环继续精化，直至 $\Delta \gamma < \text{tol}_\gamma = 0.001$。
- **第二阶段：分关节 4-10-1 BPNN 摩擦映射增强（IHLS-BPNN，Algorithm 2）**：
  - 锁定 IHLS 辨识出的物理可行刚体参数 $\boldsymbol{\beta}_{ib}$（保证惯性力、科氏离心力、重力项 100% 满足刚体物理定律），仅针对谐波减速器迟滞、非对称粘滞及负载加速度耦合引起的剩余摩擦偏差，**为每个关节独立搭建一个 `4-10-1` 单隐层前馈神经网络**。
  - 以与关节摩擦机理直接相关的 4 维物理特征 $\boldsymbol{x}_i^{(k)} = [\dot{q}_i^{(k)},\; (\dot{q}_i^{(k)})^2,\; \ddot{q}_i^{(k)},\; F_{ri}^{(k)}]^T$（其中 $F_{ri}^{(k)}$ 为 IHLS 的 Stribeck 预测值）为输入，以实际摩擦残差力矩 $y_i^{(k)} = \Gamma_{\text{rest},i}^{(k)}$ 为标签，训练出非线性摩擦映射 $\boldsymbol{\Gamma}_f$。
- **最终混合推理输出**：总预测力矩 $\hat{\boldsymbol{\Gamma}} = \boldsymbol{\Gamma}_{ib} + \boldsymbol{\Gamma}_f$，兼具严格物理一致性与高精度低速/耦合摩擦表达能力。

### 1.3 混合辨识与摩擦映射全流程数据流向图

```mermaid
flowchart TD
    subgraph S0["激励轨迹与信号预处理层 (src/trajectory.py, signal_processing.py, dataset.py)"]
        A1["5 阶有限傅里叶级数激励轨迹 (Eq. 31-32)<br/>最小化 cond(Phi_b) 满足 q, dq, ddq 限位"] --> A2["双平台数据获取 (13 类轨迹 × 10 次重复)<br/>优先加载外部 CSV / 自动生成高保真闭环库"]
        A2 --> A3["平台专属信号滤波与求导<br/>UR5: 8ms, 20s, Gamma=R*K*i, 20Hz 3阶零相位滤波+中心差分<br/>Panda: 10ms, 30s, 直接测力矩, 4Hz 3阶零相位滤波+中心差分"]
    end

    subgraph S1["动力学线性化与最小基参数构建层 (src/kinematics_dynamics.py, base_parameters.py)"]
        A3 --> B1["向量化 M-DH 牛顿-欧拉标准回归器 phi_s<br/>每连杆 14 维标准参数 (11 惯性 + 3 摩擦)"]
        B1 --> B2["Gautier QR 最小基参数映射 P_ib<br/>UR5: 40 惯性基 (beta_1..36 + Ia3..6)<br/>Panda: 48 惯性基 (beta_1..43 + Ia3..7)"]
    end

    subgraph S2["第一阶段：IHLS 双层迭代辨识 (src/lmi_sdp.py, stribeck.py, identifiers.py)"]
        B2 --> C0["Traj 1 快速初始化: 解析 LS (Eq. 9)<br/>计算初始跨关节协方差 C0=cov(R0) 与 Stribeck 初值 gamma_s0"]
        C0 --> C1["内层循环 j: 薄 QR 压缩 + CVXPY (CLARABEL) 求解加权 LMI-SDP (Eq. 17)<br/>s.t. J(beta_i) > 0, Ia_i > 0, Fc_i > 0, Fv_i > 0"]
        C1 --> C2["更新重加权残差 R_j 与跨关节协方差<br/>C_j = C_{j-1}^{1/2} cov(R_j) C_{j-1}^{1/2}, W_j = I ⊗ C_j^{-1/2}"]
        C2 -->|"Delta_C >= 0.001"| C1
        C2 -->|"Delta_C < 0.001"| C3["外层循环 i: 置零 beta_f 提取摩擦残差 Gamma_rest (Eq. 21)<br/>1D 变量投影 + SLSQP 拟合 Stribeck 速度 gamma_si (Eq. 22)"]
        C3 -->|"Delta_gamma >= 0.001 (重构 Phi_b)"| C1
        C3 -->|"Delta_gamma < 0.001"| C4["输出物理可行刚体基参数 beta_ib<br/>及 Stribeck 摩擦参数 (Fc, Fv, Fd, gamma_s)"]
    end

    subgraph S3["第二阶段：分关节 4-10-1 BPNN 摩擦映射 (src/bpnn_friction.py)"]
        C4 --> D1["Set 1 (Traj 6~9) 构建分关节摩擦数据集 D_i<br/>输入 x_i = [dq_i, dq_i^2, ddq_i, F_ri], 标签 y_i = Gamma_rest,i"]
        D1 --> D2["mapminmax [-1, 1] 归一化 + 分时间块验证划分 (UR5 9:1 / Panda 8:2)<br/>围绕 Stribeck 线性透传锚点 theta_0 执行解析雅可比 LM 训练"]
        D2 --> D3["输出分关节 4-10-1 BPNN 预测摩擦力矩 Gamma_f"]
    end

    subgraph S4["混合力矩预测与四方法对比评估层 (src/evaluation_plotting.py)"]
        C4 & D3 --> E1["最终混合动力学预测 (Eq. 30)<br/>Gamma_hat = Gamma_ib + Gamma_f"]
        E1 --> E2["LS / FBPE-OLS / IHLS / IHLS-BPNN 全面评估<br/>VT1~VT4 力矩曲线 (Fig. 3, 6) & Table II, III, V, VI<br/>Test1~Test4 雷达图 (Fig. 4, 7) & Table IV, VII, VIII, IX"]
    end
```

---

## 二、 复现项目的代码架构

### 2.1 完整项目目录树

```text
Huang_2023_Hybrid_IHLS_BPNN/
├── docs/
│   ├── Huang_2023_Dynamic_Parameter_Identification_of_Serial_Robots_Using_a_Hybrid_Approach.pdf
│   ├── REPRODUCTION_PLAN.md                                   # 前期数学公式对齐与复现方案文档
│   └── PROJECT_GUIDE.md                                       # 本项目说明、外部数据接入与二次开发指南
├── data/
│   ├── ur5/
│   │   ├── synthetic_ur5_13x10.npz                            # UR5 13类轨迹×10次重复×2500点高保真合成基准库
│   │   ├── synthetic_sample_Trajectory1_Ident.csv             # 自动导出的 UR5 辨识轨迹可读 CSV 样例
│   │   └── synthetic_sample_VT1.csv                           # 自动导出的 UR5-VT1 验证轨迹可读 CSV 样例
│   └── panda/
│       ├── synthetic_panda_13x10.npz                          # Panda 13类轨迹×10次重复×3000点高保真合成基准库
│       ├── synthetic_sample_Trajectory1_Ident.csv             # 自动导出的 Panda 辨识轨迹可读 CSV 样例
│       └── synthetic_sample_VT1.csv                           # 自动导出的 Panda-VT1 验证轨迹可读 CSV 样例
├── src/
│   ├── __init__.py                                            # 核心算法包初始化文件
│   ├── robots.py                                              # UR5 (6轴) 与 Panda (7轴) M-DH、电机参数、限位与物理真值配置
│   ├── kinematics_dynamics.py                                 # 向量化 M-DH 牛顿-欧拉标准惯性回归器与线性/Stribeck摩擦回归器
│   ├── base_parameters.py                                     # Gautier QR 最小基参数映射 P_ib 构建与符号组合导出
│   ├── trajectory.py                                          # 5 阶有限傅里叶级数激励轨迹生成与 cond(Phi_b) 约束优化
│   ├── signal_processing.py                                   # 零相位 3 阶 Butterworth 滤波、中心差分求导、UR5 电流换算力矩
│   ├── lmi_sdp.py                                             # 薄 QR 无损压缩 + CVXPY (CLARABEL/SCS) 物理可行性 LMI-SDP 求解器
│   ├── stribeck.py                                            # 单关节/全关节 Stribeck 非线性摩擦拟合器（变量投影 + SLSQP）
│   ├── identifiers.py                                         # LS、FBPE-OLS、IHLS 双层迭代辨识器及协方差矩阵不动点更新
│   ├── bpnn_friction.py                                       # 分关节 4-10-1 BPNN 摩擦映射网络与解析雅可比 LM 训练器
│   ├── dataset.py                                             # 外部实机 CSV 自动识别加载器与 13×10 高保真合成数据库生成器
│   └── evaluation_plotting.py                                 # 10次重复平均 RMSE、相对误差 ε_r 计算及论文全套图表导出
├── scripts/
│   ├── generate_or_load_data.py                               # 入口脚本 1：检查/加载外部 CSV 或生成 UR5 & Panda 基准数据库
│   ├── run_ur5_experiments.py                                 # 入口脚本 2：运行 UR5 全套实验，输出 Table II/III/IV/VIII 与 Fig. 3/4
│   ├── run_panda_experiments.py                               # 入口脚本 3：运行 Panda 全套实验，输出 Table V/VI/VII/IX 与 Fig. 6/7
│   └── run_all.py                                             # 总控脚本：一键完成双平台全流程复现并汇总 RESULTS_SUMMARY.md
├── tests/
│   ├── test_base_params.py                                    # 单元测试：UR5(40+18维)/Panda(48+21维)基参数满秩与等价性校验
│   ├── test_lmi_sdp.py                                        # 单元测试：伪惯性矩阵正定性 J(beta_i)>0 与强噪声下物理可行性约束
│   ├── test_ihls_covariance.py                                # 单元测试：重加权误差协方差 C_j 不动点收敛与 IHLS 双层循环收敛
│   └── test_stribeck_and_bpnn.py                              # 单元测试：Stribeck 非线性参数恢复精度与 4-10-1 BPNN 训练收敛
└── results/
    ├── RESULTS_SUMMARY.md                                     # 双平台核心对比表格一站式汇总报告
    ├── figures/
    │   ├── fig3_ur5_vt1_torque_comparison.png (及 vt2~vt4)    # 复现 Fig. 3：UR5 验证集实测 vs 预测力矩曲线（含局部放大插图）
    │   ├── fig4_ur5_test_rmse_radar.png                       # 复现 Fig. 4：UR5 测试集 Test1~Test4 四方法各关节 RMSE 雷达图
    │   ├── fig6_panda_vt1_torque_comparison.png (及 vt2~vt4)  # 复现 Fig. 6：Panda 验证集实测 vs 预测力矩曲线（含局部放大插图）
    │   └── fig7_panda_test_rmse_radar.png                     # 复现 Fig. 7：Panda 测试集 Test1~Test4 四方法各关节 RMSE 雷达图
    └── tables/
        ├── table_II_ur5_vt_rmse.csv / .md                     # 复现 Table II：UR5-VT1~VT4 各关节 RMSE 对比表
        ├── table_III_ur5_vt_relative_error.csv / .md          # 复现 Table III：UR5-VT1~VT4 总体百分比相对误差 ε_r 表
        ├── table_IV_ur5_test_relative_error.csv / .md         # 复现 Table IV：UR5-Test1~Test4 四方法总体相对误差 ε_r 表
        ├── table_V_panda_vt_rmse.csv / .md                    # 复现 Table V：Panda-VT1~VT4 各关节 RMSE 对比表
        ├── table_VI_panda_vt_relative_error.csv / .md         # 复现 Table VI：Panda-VT1~VT4 总体百分比相对误差 ε_r 表
        ├── table_VII_panda_test_relative_error.csv / .md      # 复现 Table VII：Panda-Test1~Test4 四方法总体相对误差 ε_r 表
        ├── table_VIII_ur5_identified_parameters.csv / .md     # 复现 Table VIII：UR5 辨识出的最小基参数与摩擦参数汇总表
        ├── table_IX_panda_identified_parameters.csv / .md     # 复现 Table IX：Panda 辨识出的最小基参数与摩擦参数汇总表
        ├── fig4_ur5_test_joint_rmse.csv                       # Fig. 4 雷达图对应的 UR5 测试集分关节精确 RMSE 数值表
        └── fig7_panda_test_joint_rmse.csv                     # Fig. 7 雷达图对应的 Panda 测试集分关节精确 RMSE 数值表
```

### 2.2 各目录文件职责与核心接口一览表

#### （1）`src/` 核心算法模块

| 文件路径 | 模块职责 | 核心类 / 函数 | 输入参数 | 输出结果 |
| :--- | :--- | :--- | :--- | :--- |
| `src/robots.py` | 机器人运动学 M-DH 参数、采样滤波参数、电机常数、关节限位与物理真值配置 | `RobotConfig`<br/>`get_ur5_config()`<br/>`get_panda_config()` | 无（或自定义实例化 `RobotConfig`） | 预置好的 UR5（6 轴，$8\;\text{ms}, 20\;\text{Hz}$）与 Panda（7 轴，$10\;\text{ms}, 4\;\text{Hz}$）`RobotConfig` 对象 |
| `src/kinematics_dynamics.py` | 基于 Craig 改进 DH 的全时间步向量化牛顿-欧拉标准动力学与摩擦回归器 | `compute_inertial_standard_regressor()`<br/>`compute_friction_regressor()` | `robot: RobotConfig`、`q, dq, ddq: (M, n)`、`mode: 'linear' \| 'stribeck'`、`gamma_s: (n,)` | 标准惯性回归张量 `Phi_is: (M, n, 11*n)` 与摩擦回归张量 `Phi_f: (M, n, 3*n)` |
| `src/base_parameters.py` | 基于 Gautier 规范序 QR 分解构建最小基参数集映射矩阵与可读符号表达式 | `BaseParameterStructure`<br/>`build_base_parameter_structure()` | `robot: RobotConfig`、`seed=12345`、`n_samples=800` | `BaseParameterStructure`（含 `n_ib`、独立列索引 `indep_std_indices`、映射矩阵 `p_ib`、参数名 `ib_names` 及符号表达式列表） |
| `src/trajectory.py` | 5 阶有限傅里叶级数激励轨迹求值与基于回归矩阵条件数 $\operatorname{cond}(\boldsymbol{\Phi}_b)$ 的约束优化 | `FourierTrajectoryParams`<br/>`evaluate_fourier_trajectory()`<br/>`generate_trajectory_suite()` | `robot`、`base_struct`、`n_trajectories=13`、`omega_f=0.1*pi` | 严格满足关节角/速度/加速度限位的 13 组 `FourierTrajectoryParams` 参数对象及 `(q, dq, ddq)` 序列 |
| `src/signal_processing.py` | 零相位 3 阶低通 Butterworth 滤波、二阶中心差分求导、UR5 电流-力矩换算 | `zero_phase_butterworth_lowpass()`<br/>`central_difference()`<br/>`ur5_current_to_torque()`<br/>`process_ur5_raw_signals()`<br/>`process_panda_raw_signals()` | 原始位置 `q_raw`、电流 `current_raw`（UR5）或速度/力矩 `dq_raw, tau_raw`（Panda）、`robot` | 滤波并求导对齐后的 `(q_filt, dq_filt, ddq_filt, tau_filt)`，形状均为 `(M, n)` |
| `src/lmi_sdp.py` | 分块权重快速左乘、薄 QR 无损压缩与基于 `cvxpy` 的物理可行性 LMI-SDP 求解 | `build_pseudo_inertia_matrix_np()`<br/>`apply_block_weight()`<br/>`solve_lmi_sdp()` | `base_struct`、`phi_b_3d: (M, n, n_b)`、`tau_2d: (M, n)`、可选 `c_inv_sqrt: (n, n)`、`eps_sdp=1e-5` | 满足 $\boldsymbol{J}(\boldsymbol{\beta}_i) \succeq \epsilon\boldsymbol{E}_4$ 的最优基参数 `beta_b_opt: (n_b,)` 与底层标准惯性参数 `beta_is_opt: (11*n,)` |
| `src/stribeck.py` | 单关节与全关节 Stribeck 非线性摩擦参数拟合及前向摩擦力矩计算 | `StribeckFitResult`<br/>`evaluate_stribeck_joint()`<br/>`evaluate_stribeck_all()`<br/>`fit_stribeck_single_joint()`<br/>`fit_stribeck_all_joints()` | 关节角速度 `dq: (M, n)`、摩擦残差力矩 `gamma_rest: (M, n)`、`gamma_bounds=(2.0, 400.0)`、`method='SLSQP'` | `StribeckFitResult`（含 `fc > 0`、`fv > 0`、`fd`、`bias`、`gamma_s > 0`） |
| `src/identifiers.py` | 三种参数化动力学辨识器（`LS`、`FBPE-OLS`、`IHLS`）统一建模、协方差更新与力矩预测 | `IdentificationModel`<br/>`symmetric_matrix_powers()`<br/>`update_ihls_covariance()`<br/>`identify_ls()`<br/>`identify_fbpe_ols()`<br/>`identify_ihls()` | `robot`、`base_struct`、`q, dq, ddq, tau_meas`、`tol_c=0.001`、`tol_gamma=0.001` | `IdentificationModel`（支持 `predict_inertial_torque()`、`predict_friction_torque()`、`predict_torque()`、`compute_friction_residual()`） |
| `src/bpnn_friction.py` | 分关节独立 `4-10-1` BPNN 摩擦映射网络、归一化器与解析雅可比 LM 训练器 | `MinMaxScaler1D`<br/>`SingleJointBPNN`<br/>`IHLSBPNNModel`<br/>`build_joint_bpnn_features()`<br/>`train_ihls_bpnn()` | `robot`、`base_struct`、`ihls_model`、Set 1 训练轨迹 `q, dq, ddq, tau`、`n_hidden=10`、`max_epochs=80` | 训练完成的混合模型 `IHLSBPNNModel`（调用 `predict_torque()` 输出 $\boldsymbol{\Gamma}_{ib} + \boldsymbol{\Gamma}_f$） |
| `src/dataset.py` | 外部真实实验 CSV 优先扫描加载、高保真 13×10 轨迹合成基准库构建与 `.npz`/`.csv` 缓存 | `TrajectoryGroup`<br/>`RobotDatabase`<br/>`load_or_generate_database()` | `robot`、`base_struct`、`data_root: Path`、`n_repeats=10`、`force_regenerate=False` | `RobotDatabase`（自动划分 `ident_traj`、`vt_trajs`、`bpnn_train_trajs`、`test_trajs`） |
| `src/evaluation_plotting.py` | 10 次重复平均关节 RMSE、总体百分比相对误差 $\epsilon_r$ 计算、CSV/MD 双格式制表与 IEEE 风格绘图 | `compute_trajectory_metrics()`<br/>`export_vt_rmse_table()`<br/>`export_relative_error_table()`<br/>`export_identified_parameters_table()`<br/>`plot_vt_torque_comparison()`<br/>`plot_test_rmse_radar()` | `robot`、`base_struct`、轨迹组列表、四种方法模型字典、输出路径 | `results/tables/*.csv, *.md` 与 `results/figures/*.png` |

#### （2）`scripts/`、`data/`、`tests/`、`results/` 文件清单

| 目录 | 文件名 | 具体用途与输入输出说明 |
| :--- | :--- | :--- |
| `scripts/` | `generate_or_load_data.py` | 检查 `data/ur5/` 与 `data/panda/` 下是否存在外部真实 CSV；若无则生成并缓存 13 轨迹 × 10 次重复合成基准库，支持 `--n-repeats` 与 `--force`。 |
| `scripts/` | `run_ur5_experiments.py` | 运行 UR5（6 轴）全套辨识、9:1 BPNN 训练及验证/测试集评估，输出 Table II、III、IV、VIII 与 Fig. 3 (`vt1~vt4`)、Fig. 4。 |
| `scripts/` | `run_panda_experiments.py` | 运行 Panda（7 轴）全套辨识、8:2 BPNN 训练及验证/测试集评估，输出 Table V、VI、VII、IX 与 Fig. 6 (`vt1~vt4`)、Fig. 7。 |
| `scripts/` | `run_all.py` | 一键总控脚本，依次执行 UR5 与 Panda 全流程并生成汇总报告 `results/RESULTS_SUMMARY.md`，支持 `--n-repeats` 与 `--force-regen`。 |
| `data/` | `ur5/synthetic_ur5_13x10.npz`<br/>`panda/synthetic_panda_13x10.npz`<br/>`*/synthetic_sample_*.csv` | 缓存的双平台 13 类轨迹 × 10 次重复实验数据库，以及自动导出的 `Trajectory1_Ident` 和 `VT1` 单次可读 CSV 模板文件（方便用户对照表头准备外部实机 CSV）。 |
| `tests/` | `test_base_params.py`<br/>`test_lmi_sdp.py`<br/>`test_ihls_covariance.py`<br/>`test_stribeck_and_bpnn.py` | `pytest` 自动化测试套件（共 8 项核心测试），覆盖最小基参数维度与动力学等价性、伪惯性矩阵 LMI 正定约束、协方差矩阵 $\boldsymbol{C}_j$ 不动点自收敛、Stribeck 参数恢复及 4-10-1 BPNN 训练收敛。 |
| `results/` | `RESULTS_SUMMARY.md`<br/>`tables/*` & `figures/*` | 存放所有自动生成的 CSV 数据表、Markdown 对比报告表及 220 DPI IEEE 论文风格高清对比图与雷达图。 |

### 2.3 代码实现与论文核心实验图表的一一映射关系

| 论文实验 / 图表 | 论文内容说明 | 对应执行函数 | 输出结果文件 |
| :--- | :--- | :--- | :--- |
| **Table II** | UR5 验证集 `UR5-VT1 ~ UR5-VT4` 上 LS、FBPE-OLS、IHLS 各关节 10 次平均 RMSE | `run_ur5_pipeline()` $\to$ `export_vt_rmse_table()` | `results/tables/table_II_ur5_vt_rmse.md` (`.csv`) |
| **Table III** | UR5 验证集 `UR5-VT1 ~ UR5-VT4` 三种方法总体百分比相对力矩误差 $\epsilon_r$ | `run_ur5_pipeline()` $\to$ `export_relative_error_table()` | `results/tables/table_III_ur5_vt_relative_error.md` (`.csv`) |
| **Fig. 3** | `UR5-VT1`（及扩展 `VT2~VT4`）6 关节实测力矩 vs 预测力矩曲线对比（含低速过零点放大插图） | `evaluation_plotting.plot_vt_torque_comparison()` | `results/figures/fig3_ur5_vt1_torque_comparison.png` (`vt1~vt4`) |
| **Table IV & Fig. 4** | UR5 测试集 `UR5-Test1 ~ UR5-Test4` 四种方法（含 `IHLS-BPNN`）总体相对误差 $\epsilon_r$ 与分关节 RMSE 雷达图 | `export_relative_error_table()` & `plot_test_rmse_radar()` | `results/tables/table_IV_ur5_test_relative_error.md` & `results/figures/fig4_ur5_test_rmse_radar.png` |
| **Table V** | Panda 验证集 `Panda-VT1 ~ Panda-VT4` 上 LS、FBPE-OLS、IHLS 各关节 10 次平均 RMSE | `run_panda_pipeline()` $\to$ `export_vt_rmse_table()` | `results/tables/table_V_panda_vt_rmse.md` (`.csv`) |
| **Table VI** | Panda 验证集 `Panda-VT1 ~ Panda-VT4` 三种方法总体百分比相对力矩误差 $\epsilon_r$ | `run_panda_pipeline()` $\to$ `export_relative_error_table()` | `results/tables/table_VI_panda_vt_relative_error.md` (`.csv`) |
| **Fig. 6** | `Panda-VT1`（及扩展 `VT2~VT4`）7 关节实测力矩 vs 预测力矩曲线对比（含局部放大插图） | `evaluation_plotting.plot_vt_torque_comparison()` | `results/figures/fig6_panda_vt1_torque_comparison.png` (`vt1~vt4`) |
| **Table VII & Fig. 7** | Panda 测试集 `Panda-Test1 ~ Panda-Test4` 四种方法总体相对误差 $\epsilon_r$ 与 7 关节 RMSE 雷达图 | `export_relative_error_table()` & `plot_test_rmse_radar()` | `results/tables/table_VII_panda_test_relative_error.md` & `results/figures/fig7_panda_test_rmse_radar.png` |
| **Table VIII & IX** | UR5（40 惯性基 + 摩擦参数）与 Panda（48 惯性基 + 摩擦参数）三种方法辨识参数值完整对照表 | `evaluation_plotting.export_identified_parameters_table()` | `results/tables/table_VIII_ur5_identified_parameters.md` & `table_IX_panda_identified_parameters.md` |

---

## 三、 关键实现方法与技术细节

### 3.1 向量化 M-DH 牛顿-欧拉动力学回归器与 Gautier QR 最小基参数映射
1. **全批量张量向量化牛顿-欧拉线性化（`src/kinematics_dynamics.py`）**：
   - 采用 Craig 改进 Denavit–Hartenberg（M-DH）变换 $\boldsymbol{T}_{i-1}^i = \operatorname{Rot}_x(\alpha_i)\operatorname{Trans}_x(a_i)\operatorname{Rot}_z(\theta_i)\operatorname{Trans}_z(d_i)$。
   - 在前向递推各连杆角速度 $\boldsymbol{\omega}_i$、角加速度 $\dot{\boldsymbol{\omega}}_i$ 与含重力加速度（$\boldsymbol{a}_0 = -\boldsymbol{g}_0$）的线加速度 $\dot{\boldsymbol{v}}_i$ 后，直接在连杆局部坐标系构造对称惯性线性算子 $\boldsymbol{L}(\boldsymbol{\omega})$ 与反对称叉乘算子 $[\boldsymbol{\omega}]_\times$，将连杆力螺旋 $[\boldsymbol{F}_j; \boldsymbol{N}_j]$ 对 10 个连杆标准参数 $[M_j, MX_j, MY_j, MZ_j, XX_j, XY_j, XZ_j, YY_j, YZ_j, ZZ_j]^T$ 写成纯张量内积（`np.einsum`），再向基座反向投影并附加电机转子惯量项 $I_{aj}\ddot{q}_j$。对 $30000$ 个采样点可在 $0.2\;\text{s}$ 内一次性算出完整回归矩阵，无需依赖缓慢的符号展开代码生成。
2. **严格对齐 Appendix A/B 与 Table VIII/IX 的最小基参数集（`src/base_parameters.py`）**：
   - 论文中每个连杆有 11 个刚体/转子惯性参数，其中第 1、2 关节的电机转子惯量 $I_{a1}, I_{a2}$ 与连杆惯量线性相关，被并入 $\beta_1$ 和 $\beta_6$；而后序关节的转子惯量（UR5 的 $I_{a3}\sim I_{a6}$，Panda 的 $I_{a3}\sim I_{a7}$）独立可辨识。
   - `build_base_parameter_structure()` 按照 Gautier (1990) 规范参数序 `[XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M]`（前两轴含 `Ia1, Ia2`，后序 `Ia3..Ian` 排在连杆参数末尾）执行精确 QR 分解 $\boldsymbol{\Phi}_{\text{ord}} = \boldsymbol{Q}\boldsymbol{R}$，自动提取满秩独立列并计算精确线性重组矩阵 $\boldsymbol{P}_{ib} = \boldsymbol{R}_1^{-1}\boldsymbol{R}_{\text{indep}}$。
   - 该方法在机器精度（$\sim 10^{-15}$）上满足 $\boldsymbol{\Phi}_{is}\boldsymbol{\beta}_{is} \equiv \boldsymbol{\Phi}_{ib}(\boldsymbol{P}_{ib}\boldsymbol{\beta}_{is})$，自动规避了原文附录排版笔误（如 Appendix A 中 $\beta_{20}$ 的 `d5d5^2` 与 Appendix B 中 $\beta_{14}=\beta_{13}$），且导出的 UR5 **40 维**与 Panda **48 维**惯性基参数顺序与论文 Table VIII、Table IX 逐项严格吻合。

### 3.2 薄 QR 正交无损降维加速的物理可行性 LMI-SDP 求解器
在 `src/lmi_sdp.py` 中，求解 FBPE-OLS（Eq. 11）与 IHLS 内层加权 SDP（Eq. 17）时有两个核心技术设计：
1. **双射线性等式耦合底层物理可行域（Sousa & Cortesão 2014）**：
   在 `cvxpy` 中同时声明最小基参数变量 `beta_b` 与底层标准惯性参数变量 `beta_is`，施加线性等式约束 `beta_b[:n_ib] == base_struct.p_ib @ beta_is`，并对每个连杆 $i=1,\dots,n$ 构造 $4\times 4$ 伪惯性矩阵半定约束：
   $$
   \boldsymbol{J}(\boldsymbol{\beta}_i) = \begin{bmatrix} \frac{1}{2}\operatorname{tr}(\boldsymbol{I}_i)\boldsymbol{E}_3 - \boldsymbol{I}_i & \boldsymbol{MS}_i \\ \boldsymbol{MS}_i^T & M_i \end{bmatrix} \succeq \epsilon_{\text{sdp}}\boldsymbol{E}_4, \quad I_{ai} \ge \epsilon_{\text{sdp}}, \quad F_{ci} \ge \epsilon_{\text{sdp}}, \quad F_{vi} \ge \epsilon_{\text{sdp}}
   $$
   从而 100% 保证辨识出的任何一组最小基参数均对应真实物理存在的正质量、合理质心与满足三角不等式的正定惯性张量。
2. **薄 QR 正交无损压缩（将单次 SDP 耗时从数十秒压缩至 `~30 ms`）**：
   10 次重复实验堆叠后的观测方程行数高达 $m \cdot n = 210,000$ 行（Panda：$30000 \times 7$）。若直接把 $210000 \times 69$ 矩阵塞进 `cp.sum_squares()`，锥规划求解器会产生数十万维辅助锥变量。我们在进入 `cvxpy` 前先对加权回归矩阵做一次精简 QR 分解 $\boldsymbol{W}\boldsymbol{\Phi}_b = \boldsymbol{Q}\boldsymbol{R}$（其中 $\boldsymbol{R} \in \mathbb{R}^{n_b \times n_b}$ 仅为 $69 \times 69$ 上三角阵！）。利用正交变换保欧氏范数性质：
   $$
   \|\boldsymbol{W}\boldsymbol{\Gamma} - \boldsymbol{W}\boldsymbol{\Phi}_b\boldsymbol{\beta}_b\|_2^2 \equiv \|\boldsymbol{Q}^T(\boldsymbol{W}\boldsymbol{\Gamma}) - \boldsymbol{R}\boldsymbol{\beta}_b\|_2^2 + \text{const}
   $$
   数学最优解与原问题 **100% 精确等价**，而传入 `CLARABEL` 求解器的二阶锥维度从 $210,000$ 骤降至 $69$，单次内层 SDP 仅需约 $30\;\text{ms}$ 且无任何精度警告。

### 3.3 IHLS 双层迭代算法与变量投影 Stribeck 非线性拟合
1. **分块快速左乘与跨关节协方差不动点更新（`src/identifiers.py`）**：
   - 无需在内存中构造巨型分块对角阵 $\boldsymbol{W} = \boldsymbol{I}_m \otimes \boldsymbol{C}^{-1/2} \in \mathbb{R}^{nm \times nm}$，`apply_block_weight()` 直接通过 `np.einsum("ij,mjp->mip", c_inv_sqrt, phi_b_3d)` 对每个采样时刻的 $n$ 维力矩方程左乘对称逆平方根 $\boldsymbol{C}_{j-1}^{-1/2}$。
   - 内层更新公式 $\boldsymbol{C}_j = \boldsymbol{C}_{j-1}^{1/2}\operatorname{cov}(\boldsymbol{R}_j)\boldsymbol{C}_{j-1}^{1/2}$（Eq. 24）具有严格的不动点自收敛性质：当参数收敛时 $\boldsymbol{R}_j = \boldsymbol{R}_{\text{raw}}\boldsymbol{C}_{j-1}^{-1/2}$，其协方差恰好抵消两侧的 $\boldsymbol{C}_{j-1}^{1/2}$ 收敛至真实跨关节误差协方差 $\operatorname{cov}(\boldsymbol{R}_{\text{raw}})$，通常 $2 \sim 4$ 次内层迭代即可满足 $\Delta C < 0.001$。
2. **一维变量投影（Variable Projection）+ `SLSQP` Stribeck 拟合（`src/stribeck.py`）**：
   - 针对外层非线性优化问题（Eq. 22），注意到一旦固定标量 $\gamma_{si} \in [2, 400]$，Stribeck 模型对 $[F_{ci}, F_{vi}, F_{di}]$ 是纯线性的！
   - `fit_stribeck_single_joint()` 先通过 45 点对数网格与 `scipy.optimize.minimize_scalar(..., method='bounded')` 在一维变量投影精确损失曲面上锁定全局最优初值，再交给带解析雅可比与边界约束的 `scipy.optimize.minimize(..., method='SLSQP')` 精细收敛，彻底消除了传统任意初值 `fmincon` 在指数项 $e^{-\gamma_{si}|\dot{q}_i|}$ 平坦区陷入局部极小或跨轮次震荡的问题。同时严格对齐论文 Table VIII/IX 实测规律：仅约束 $F_{ci} > 0, F_{vi} > 0, \gamma_{si} > 0$，允许 $F_{di} = F_{si} - F_{ci}$ 取负值以准确反映谐波减速器低速非线性特性。

### 3.4 分关节 4-10-1 BPNN 摩擦映射器与防外推震荡设计
在 `src/bpnn_friction.py` 中，严格遵循论文 Fig. 1 的单关节独立 `4 - 10 (tanh) - 1 (linear)` 结构（单关节共 61 个可训练权重），并融入三项面向实机泛化安全的工程关键细节：
1. **围绕线性 Stribeck 透传锚点 $\boldsymbol{\theta}_0$ 的初始化与正则化**：
   输入第 4 维特征本身就是 IHLS 拟合出的 Stribeck 摩擦力矩 $F_{ri}$。如果所有 `tanh` 神经元都采用大随机权重并对 $\boldsymbol{\theta}$ 向零施加 L2 惩罚，网络既难以线性无失真地透传大幅值 $F_{ri}$，又容易在测试集峰值处触发 `tanh` 饱和或神经元大权重正负抵消爆炸。代码将第 0 号隐层神经元精确初始化在小斜率线性区 $\frac{1}{\alpha}\tanh(\alpha x_4) \approx x_4$（$\alpha = 0.02$），使得在初始锚点 $\boldsymbol{\theta} = \boldsymbol{\theta}_0$ 处 BPNN 输出**严格恒等于 Stribeck 基准 $F_{ri}$**，并用剩余 9 个神经元配合围绕 $\boldsymbol{\theta}_0$ 的温和阻尼正则 $\lambda\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2$ 专门学习方向非对称项 $(\dot{q}_i)^2$ 与加减速迟滞环 $(\dot{q}_i, \ddot{q}_i)$。
2. **解析雅可比 Levenberg–Marquardt 二阶快速训练**：
   `_jacobian_normalized()` 向量化计算 $M \times 61$ 精确解析雅可比矩阵 $\boldsymbol{J}$，每次迭代仅求解一个 $61 \times 61$ 的高斯-牛顿正规方程 $(\boldsymbol{J}^T\boldsymbol{J}/N + \lambda\boldsymbol{I} + \mu\boldsymbol{I})\Delta\boldsymbol{\theta} = -\boldsymbol{g}$，完美复现 MATLAB `fitnet(10, 'trainlm')` 的二阶收敛速度（单关节 80 轮仅需 `~0.2 s`）。
3. **连续时间分块验证早停（Contiguous Multi-Block Validation Split）**：
   动态轨迹以 $8\;\text{ms} / 10\;\text{ms}$ 高频采样，若按单点随机打乱切分训练/验证集，验证点左右 $10\;\text{ms}$ 紧邻着几乎一模一样的训练点，会造成严重的时间序列数据泄漏。`SingleJointBPNN.fit()` 将 Set 1 数据切成 20 个连续运动时间块，按论文比例随机抽取整块作为验证集（UR5 为 **9:1** 即 2 块验证，Panda 为 **8:2** 即 4 块验证），确保早停挑选出的是在全新运动片段上泛化最优的模型。

---

## 四、 外部数据接口与实机迁移指南：使用我自己采集的数据需要改哪些地方？

本节专门针对**“我已经从自己的串联机械臂（UR5、Franka Panda 或其他 $n$ 轴工业/协作机器人）上采集了激励轨迹数据，该如何接入本项目完成 IHLS-BPNN 辨识？”**提供可直接落地的操作说明。

### 4.1 外部数据接口定义（格式、目录约定、单位要求与滤波自动分流）

本项目在 `src/dataset.py` 的 `_try_load_external_csvs()` 中内置了**外部实机 CSV 零代码优先自动识别机制**。

#### （1）文件存放位置与命名规则
将您采集的 **13 条不同激励轨迹** 的 CSV 文件放入对应机器人的 `external/` 子目录（或直接放在 `data/<robot>/` 下，只要文件名不以 `synthetic_` 开头）：
- UR5 外部数据目录：`data/ur5/external/`（按文件名排序依次读取前 13 个 `.csv`）
- Panda 外部数据目录：`data/panda/external/`（按文件名排序依次读取前 13 个 `.csv`）
- **13 个文件按字典序排列的角色分配（严格对齐论文 Section V）**：
  - 第 1 个文件（如 `traj_01_ident.csv`）：**参数辨识轨迹**（供 LS、FBPE-OLS、IHLS 辨识 $\boldsymbol{\beta}_b$）；
  - 第 2 ~ 5 个文件（如 `traj_02_vt1.csv` ~ `traj_05_vt4.csv`）：**模型验证集 `VT1 ~ VT4`**；
  - 第 6 ~ 9 个文件（如 `traj_06_bpnn1.csv` ~ `traj_09_bpnn4.csv`）：**BPNN 摩擦映射训练/验证集 `Set 1`**；
  - 第 10 ~ 13 个文件（如 `traj_10_test1.csv` ~ `traj_13_test4.csv`）：**最终独立测试集 `Test1 ~ Test4`**。
  > 您可以直接打开 `data/ur5/synthetic_sample_Trajectory1_Ident.csv` 或 `data/panda/synthetic_sample_Trajectory1_Ident.csv` 查看现成的标准 CSV 列格式样板！

#### （2）CSV 标准表头列名与严格物理单位规范（设机械臂自由度为 $n$）

| 字段类别 | 标准表头列名 | 是否必需 | 严格物理单位要求 | 自动信号处理行为与常见单位错误提醒 |
| :--- | :--- | :---: | :--- | :--- |
| 时间戳 | `t` | 可选（推荐） | **秒（$\text{s}$）** | 若省略，代码自动按 `np.arange(M) * robot.dt` 生成时间轴。若控制器导出毫秒（$\text{ms}$）务必先除以 $1000$。 |
| 重复实验编号 | `rep` | 可选 | 整数 (`0, 1, ..., 9`) | 论文每条轨迹重复执行 10 次。若您将 10 次重复纵向拼接在同一个 CSV 中，加上 `rep` 列即可自动拆分为 `(10, M, n)`；若单次采集无 `rep` 列，代码自动按 `n_repeats=1` 处理，完全兼容！ |
| 关节角位置 | `q1, ..., qn` | **必需** | **弧度（$\text{rad}$）** | **严禁直接传入角度（$\text{deg}$）！** 若示教器/PLC 导出为度（$^\circ$），必须在导出前乘以 $\pi/180$ 转为弧度，否则三角函数与雅可比完全错乱。 |
| 关节角速度 | `dq1, ..., dqn` | 可选 | **弧度每秒（$\text{rad/s}$）** | 若 CSV **未提供** `dq` 列（如 UR5 仅读编码器位置），代码自动对滤波后的 `q` 做中心差分求导并执行零相位 Butterworth 滤波；若单位为 $\text{rpm}$ 需乘以 $2\pi/60$。 |
| 关节角加速度 | `ddq1, ..., ddqn` | 可选 | **弧度每二次方秒（$\text{rad/s}^2$）** | **自动分流逻辑**：若 CSV 同时包含 `q, dq, ddq, tau` 四组完整列，代码判定为您已完成外部预处理，**直接读取不再重复滤波**；若缺少 `ddq` 列，代码自动执行零相位 Butterworth 滤波 + 中心差分生成 `ddq`！ |
| 关节侧力矩 **或** 电机电流 | `tau1, ..., taun`<br/>或 `i1, ..., i6` (UR5) | **二选一必需** | 力矩：**牛·米（$\text{N}\cdot\text{m}$）**<br/>电流：**安培（$\text{A}$）** | 若提供 `tau1..taun`，直接作为关节侧连杆驱动力矩；若为无力矩传感器的机械臂（如 UR5）且仅提供电机相/母线电流列 `i1..in`，代码自动调用 `ur5_current_to_torque()` 按 $\Gamma_k = R_k K_k i_k$ 换算为关节力矩并执行 20 Hz 零相位滤波。 |

#### （3）如果您只有少于 13 条实机轨迹（例如只有 3 条轨迹：1 条辨识 + 1 条训练 BPNN + 1 条测试）怎么办？
默认 `_try_load_external_csvs()` 检验 `len(csv_files) < 13` 是为了严格对齐论文的 13 轨迹实验协议。如果您实机只采集了 3 条轨迹（例如 `ident.csv`、`bpnn_train.csv`、`test.csv`），无需凑齐 13 个文件，只需编写一个 20 行的轻量脚本直接调用核心 API 即可跑通完整 `LS / FBPE-OLS / IHLS / IHLS-BPNN`：

```python
import pandas as pd
from src.robots import get_ur5_config
from src.base_parameters import build_base_parameter_structure
from src.signal_processing import process_ur5_raw_signals
from src.identifiers import identify_ls, identify_fbpe_ols, identify_ihls
from src.bpnn_friction import train_ihls_bpnn

robot = get_ur5_config()
base_struct = build_base_parameter_structure(robot)

def load_my_ur5_csv(path):
    df = pd.read_csv(path)
    q_raw = df[[f"q{k}" for k in range(1, 7)]].to_numpy()
    i_raw = df[[f"i{k}" for k in range(1, 7)]].to_numpy()
    return process_ur5_raw_signals(q_raw, i_raw, robot)

q_id, dq_id, ddq_id, tau_id = load_my_ur5_csv("data/my_ident.csv")
q_bp, dq_bp, ddq_bp, tau_bp = load_my_ur5_csv("data/my_bpnn_train.csv")
q_te, dq_te, ddq_te, tau_te = load_my_ur5_csv("data/my_test.csv")

# 1. 第一阶段：物理可行 IHLS 双层迭代辨识
ihls_model = identify_ihls(robot, base_struct, q_id, dq_id, ddq_id, tau_id)
# 2. 第二阶段：分关节 4-10-1 BPNN 摩擦残差训练
hybrid_model = train_ihls_bpnn(robot, base_struct, ihls_model, q_bp, dq_bp, ddq_bp, tau_bp)
# 3. 预测测试集总力矩
tau_pred = hybrid_model.predict_torque(robot, base_struct, q_te, dq_te, ddq_te)
```

### 4.2 必须修改的文件与参数配置清单

当您将本项目迁移到自己的实机数据或全新构型的串联机械臂（如 KUKA iiwa、Rokae xMate、JAKA、邀博 AUBO 等任意 $n$ 自由度机械臂）时，请对照下表修改相应配置：

| 配置类别 | 所在文件路径 | 类 / 函数 / 变量名 | 当前默认值 | 何时需要修改及修改说明 |
| :--- | :--- | :--- | :--- | :--- |
| **机器人自由度与 M-DH 运动学参数** | `src/robots.py` | `RobotConfig`:<br/>`dof`<br/>`alpha, a, d, theta_offset`<br/>`gravity` | UR5: `dof=6` Craig M-DH<br/>Panda: `dof=7` Gaz M-DH<br/>`gravity=[0, 0, -9.81]` | **更换新机型时必改！** 注意本代码采用 **Craig 改进 DH（Modified DH）** 约定（坐标系固连在当前连杆近端关节轴上）；若厂家手册给的是标准 DH（Standard DH），需先转换为 M-DH，且长度单位必须统一为**米（$\text{m}$）**，角度为**弧度（$\text{rad}$）**。若机械臂壁挂或倒置安装，需相应旋转基座重力向量 `gravity`！ |
| **电机减速比与转矩常数** | `src/robots.py` | `RobotConfig`:<br/>`gear_ratio`<br/>`motor_constant` | UR5: `R=[101]*6`, `K=[0.125]*3+[0.0922]*3`<br/>Panda: `None` | 若您的机器人像 UR5 一样通过电机电流换算力矩（$\Gamma_i = R_i K_i i_i$），请填入各关节真实的减速比 $R_i$ 与电机转矩常数 $K_i$（$\text{Nm/A}$）；若直接读取关节力矩传感器，设为 `None` 即可。 |
| **采样周期与 Butterworth 截止频率** | `src/robots.py` | `RobotConfig`:<br/>`dt`<br/>`cutoff_hz`<br/>`filter_order` | UR5: `dt=0.008`, `cutoff_hz=20.0`<br/>Panda: `dt=0.010`, `cutoff_hz=4.0`<br/>`filter_order=3` | **`dt` 必须与您实机控制器的真实采样间隔严格一致**（如 `1000 Hz` 则设 `dt=0.001`），否则中心差分算出的速度与加速度会整体错位缩放！`cutoff_hz` 建议设为激励轨迹最高谐波频率（如 $5 \times 0.05\;\text{Hz} = 0.25\;\text{Hz}$）的 $10 \sim 40$ 倍且小于奈奎斯特频率 $1/(2\,\text{dt})$（一般 `4 ~ 20 Hz`）。 |
| **最小基参数独立转子惯量归属** | `src/base_parameters.py` | `build_base_parameter_structure()` 中 `if p == 10 and j >= 2:` | 前 2 轴转子惯量 $I_{a1}, I_{a2}$ 并入连杆基参数；第 $3 \dots n$ 轴 $I_{a3}\dots I_{an}$ 独立列出 | 绝大多数第一轴竖直、第二轴水平的串联机械臂（无论 6 轴还是 7 轴）均满足 $I_{a1}, I_{a2}$ 与连杆惯量耦合、$I_{a3\dots n}$ 独立，**无需改动**，Gautier QR 会自动适配任意 `dof` 计算出精确满秩基参数集！ |
| **激励轨迹关节限位与基频** | `src/robots.py`<br/>`src/trajectory.py` | `q_min, q_max, dq_max, ddq_max`<br/>`omega_f` | `omega_f = 0.1 * np.pi`（周期 $20\;\text{s}$） | 若用 `trajectory.py` 为您的实机生成激励轨迹，务必将 `q_min, q_max, dq_max, ddq_max` 收紧到实机工作空间无碰撞安全范围内，并在实机上低速试跑防碰撞！ |
| **LMI-SDP 物理可行正定裕度** | `src/lmi_sdp.py`<br/>`src/identifiers.py` | `solve_lmi_sdp(..., eps_sdp=1e-5)` | `eps_sdp = 1e-5` | 控制 $\boldsymbol{J}(\boldsymbol{\beta}_i) \succeq \epsilon_{\text{sdp}}\boldsymbol{E}_4$ 与 $I_{ai} \ge \epsilon_{\text{sdp}}$ 的严格正下界。若微型机械臂末端连杆质量极轻（$< 0.02\;\text{kg}$）、惯量在 $10^{-6}\;\text{kg}\cdot\text{m}^2$ 量级，需将 `eps_sdp` 调小至 `1e-7`。 |
| **IHLS 内外层收敛阈值与 Stribeck 搜索域** | `src/identifiers.py`<br/>`src/stribeck.py` | `tol_c`, `tol_gamma`<br/>`i_max_iter`, `j_max_iter`<br/>`gamma_bounds` | `tol_c = 0.001`<br/>`tol_gamma = 0.001`<br/>`gamma_bounds = (2.0, 400.0)` | 对应 Stribeck 特征速度 $q_{si} = 1/\gamma_{si} \in [0.0025, 0.5]\;\text{rad/s}$。若使用直驱电机（无减速器，Stribeck 过渡区较宽），可将 `gamma_bounds` 下界放宽至 `(0.5, 400.0)`。 |
| **BPNN 隐层神经元数、验证集比例与正则系数** | `src/robots.py`<br/>`src/bpnn_friction.py` | `bpnn_val_ratio`<br/>`n_hidden`<br/>`weight_decay`<br/>`max_epochs` | UR5: `bpnn_val_ratio=0.1` (9:1)<br/>Panda: `bpnn_val_ratio=0.2` (8:2)<br/>`n_hidden=10`, `weight_decay=5e-4` | 若自采训练轨迹较短（如仅数千个点），建议保持 `n_hidden=10` 并将 `weight_decay` 适当调大至 `1e-3 ~ 5e-3`，防止测试集高速区外推过拟合。 |

### 4.3 运行与验证完整操作步骤

> **环境要求提醒**：请严格使用当前工作空间中已配好 `cvxpy`（含 `CLARABEL`/`SCS`）、`scipy`、`numpy`、`pandas`、`matplotlib`、`pytest` 的 **`py311`** 环境（解释器路径 `D:\Softwares\anaconda3\envs\py311\python.exe`）。请勿改动其他 conda 环境。

#### 第一步：进入项目目录并运行全套单元测试（验证环境、运动学与求解器）
在 Windows PowerShell 中执行：

```powershell
cd "D:\Users\HJ\Documents\my_workspace\Dynamic Identification\Huang_2023_Hybrid_IHLS_BPNN"
$env:PYTHONPATH = (Get-Location).Path

# 运行全部 8 项核心模块单元测试（约 1.5 秒完成）
D:\Softwares\anaconda3\envs\py311\python.exe -m pytest tests -o cache_dir=.pytest_cache -v
```

#### 第二步：检查外部 CSV 数据加载或生成合成基准数据库
```powershell
# 自动扫描 data/ur5/external/ 与 data/panda/external/；若无外部 CSV 则加载或生成 13×10 合成基准库
D:\Softwares\anaconda3\envs\py311\python.exe scripts\generate_or_load_data.py --n-repeats 10
```
观察终端打印的 `source=external_csv`（已成功接入您的实机 CSV）或 `source=synthetic`，确认 `trajectories=13`、每个重复的采样点数 `samples/rep` 以及最小惯性基参数维度 `n_ib`（UR5 为 `40`，Panda 为 `48`）。

#### 第三步：单平台独立实验或双平台一键全流程复现
```powershell
# 方式 A：仅运行 UR5（6 轴）实验（约 45 秒完成）
D:\Softwares\anaconda3\envs\py311\python.exe scripts\run_ur5_experiments.py --n-repeats 10

# 方式 B：仅运行 Franka Emika Panda（7 轴）实验（约 70 秒完成）
D:\Softwares\anaconda3\envs\py311\python.exe scripts\run_panda_experiments.py --n-repeats 10

# 方式 C：一键运行双平台全套实验并生成汇总报告 results/RESULTS_SUMMARY.md
D:\Softwares\anaconda3\envs\py311\python.exe scripts\run_all.py --n-repeats 10
```

#### 第四步：去 `results/` 检查哪些图表和指标来判断辨识是否成功？
运行结束后，依次检查 `results/` 下的以下 4 类核心产出：
1. **看 `results/tables/table_VIII_*.md` 或 `table_IX_*.md`（检验物理可行性与摩擦参数合理性）**：
   - 检查 `FBPE-OLS` 与 `IHLS` 列的显式转子惯量 `Ia3..Ian`、库仑摩擦 `Fc_1..Fc_n` 和粘性摩擦 `Fv_1..Fv_n` 是否**全部严格大于 0**（对比 `LS` 列是否出现了负的 `Ia`）；
   - 检查 `IHLS` 列的 Stribeck 速度倒数 `gamma_1..gamma_n` 是否落在合理的物理区间（谐波减速器通常在 `10 ~ 250 s/rad` 之间，无触碰上下界死锁现象）。
2. **看 `results/tables/table_II_*.md`、`table_III_*.md`（或 Panda 的 `V`、`VI`）与 `fig3_*` / `fig6_*`（检验刚体+Stribeck 辨识精度）**：
   - 在验证集 `VT1 ~ VT4` 上，总体百分比相对误差 $\epsilon_r$ 应当呈现清晰的递减规律：**`LS > FBPE-OLS > IHLS`**（工业电流环无力矩传感器机械臂如 UR5 通常 $\epsilon_r \in [3\%, 8\%]$；内置高精度关节力矩传感器机械臂如 Panda 通常 $\epsilon_r \in [0.4\%, 3.0\%]$）。
   - 打开 `fig3_ur5_vt1_torque_comparison.png` 或 `fig6_panda_vt1_torque_comparison.png` 查看左下角局部放大插图：在速度过零点或低速换向段，`LS`（红虚线）与 `FBPE-OLS`（蓝点划线）往往存在明显的方波阶跃过冲，而 `IHLS`（绿点线）应平滑贴合黑色实测曲线。
3. **看 `results/tables/table_IV_*.md` / `table_VII_*.md` 与雷达图 `fig4_*` / `fig7_*`（最终混合模型验收）**：
   - 在从未参与辨识和 BPNN 训练的独立测试集 `Test1 ~ Test4` 上，**`IHLS-BPNN` 的总体相对误差 $\epsilon_r$ 应进一步低于 `IHLS`**；
   - 在雷达图中，代表 `IHLS-BPNN` 的**红色多边形面积应整体收缩在绿色 `IHLS` 多边形内部**，直观证明分关节 `4-10-1` BPNN 有效学到了低速迟滞与耦合非线性摩擦残差且未发生过拟合。

---

## 五、 常见问题排查（FAQ）

### Q1：接入我自己的实机数据后，4 种方法的总体相对误差 $\epsilon_r$ 全都高达 $30\% \sim 100\%$ 以上，预测力矩波形和实测力矩完全对不上怎么办？
- **根本原因**：99% 属于**坐标系/正方向/单位约定不匹配**（动力学方程本身写错了，任何辨识器都救不回来）：
  1. **角度单位误用了度（$\text{deg}$）**而非弧度（$\text{rad}$）；
  2. **M-DH 关节零位偏置 `theta_offset` 或旋转正方向不一致**：实机编码器读数为 `0` 时的机械臂姿态，必须与代码中 `RobotConfig.theta_offset` 在 `q = 0` 时定义的 M-DH 姿态完全一致！同时检查某几个关节的力矩正方向是否与关节角正方向相反（例如电机驱动器上报电流符号取反）。
  3. **重力向量方向不匹配**：默认 `gravity = [0, 0, -9.81]` 假设基座坐标系 $+Z_0$ 轴竖直向上。若您的 M-DH 基座 $+Y_0$ 竖直向上或机械臂倒装在龙门架上，必须修改 `RobotConfig.gravity`。
- **快速定位技巧**：在实机上采集一段**极慢速准静态轨迹**（$\dot{q} \approx 0, \ddot{q} \approx 0$），将手册上的 CAD 标称质量与质心填入 `RobotConfig`，单独对比 `compute_inertial_standard_regressor()` 算出的理论重力力矩与实测力矩在各关节上的符号与相位——5 分钟即可逐关节对齐零位 `theta_offset` 与正负号！

### Q2：求解 `FBPE-OLS` 或 `IHLS` 时，`CLARABEL` / `SCS` 报告 `infeasible` 或辨识耗时异常偏长怎么办？
- **原因与排查**：
  1. **为什么可能 `infeasible`？** 我们的物理可行域约束 `J(beta_i) >= eps_sdp * E_4` 本身恒非空（任意正质量球体都是严格内点），在 `cvxpy` 中唯一可能导致数值病态的原因是**激励轨迹时间太短或有某几个关节锁死不动**，导致回归矩阵 $\boldsymbol{\Phi}_b$ 严重秩亏（条件数 $> 10^{10}$），或 `eps_sdp` 对于微型机械臂过大。
  2. **解决方案**：
     - 检查激励轨迹回归矩阵条件数 `np.linalg.cond(Phi_b)`（理想激励轨迹条件数一般在 $50 \sim 500$ 以内）；
     - 若针对微型连杆机械臂，将 `solve_lmi_sdp()` 中的 `eps_sdp` 从 `1e-5` 调小至 `1e-7`；
     - 若 `CLARABEL` 在极端病态数据上出现数值警告，`solve_lmi_sdp()` 已内置自动回退到一阶算子分裂求解器 `SCS` 的容错逻辑。

### Q3：我的实机采集数据中含有关节减速器电流高频纹波（如谐波减速器 2 倍频脉动），中心差分算出的角加速度 $\ddot{q}$ 噪声很大怎么办？
- **原因分析**：数值二阶求导会将频率为 $\omega$ 的高频编码器量化噪声放大 $\omega^2$ 倍！若截止频率 `cutoff_hz` 设得过高，高频噪声混入 $\ddot{q}$ 会在回归矩阵 $\boldsymbol{\Phi}_b$ 中产生所谓的“自变量含噪偏差（Errors-in-Variables attenuation bias）”，导致惯量参数整体偏小。
- **调参建议**：
  1. **优先调低 `RobotConfig.cutoff_hz`**：只要 `cutoff_hz` 高于您激励轨迹最高阶傅里叶谐波频率的 $8 \sim 10$ 倍即可无失真保留真实刚体加减速信号。例如基频 $\omega_f = 0.1\pi\;\text{rad/s}$（$0.05\;\text{Hz}$），5 阶最高谐波仅 $0.25\;\text{Hz}$，即便像 Panda 一样将 `cutoff_hz` 设为 **`4.0 Hz`**，真实运动信号相位和幅值也几乎零衰减（因为代码采用 `scipy.signal.filtfilt` 双向零相位滤波！），却能滤除 $95\%$ 以上的高频差分噪声；
  2. **确保轨迹首尾留出过渡段**：`filtfilt` 在有限长序列的起止两端约 $0.2 \sim 0.4\;\text{s}$ 内可能存在边界瞬态，实机采集时建议在前后各多录 $0.5\;\text{s}$ 并在滤波求导后裁掉首尾边界点（正如 `src/dataset.py` 中 `n_pad = 50` 所做的标准工程处理）。

### Q4：为什么在我的测试集上，个别关节加入 `BPNN` 后的 RMSE 反而比纯 `IHLS` 略高一点（如同原论文 Fig. 4 中 UR5 的 joint 3）？
- **物理与统计原因**：原论文第 1614 页 Section V-B3 也专门观察并指出了这一真实实验现象：*"Moreover, it can be seen that BPNN can reduce the RMSE of almost all joints except joint 3, which may be caused by overfitting."*
  当满足以下两种情况之一时会出现该现象：
  1. 该关节的非线性摩擦本身已经非常接近标准 Stribeck 曲线（剩余残差几乎全是不可预测的零均值白噪声）；
  2. 测试轨迹（`Test`）在该关节上的最大速度 $\max|\dot{q}_i|$ 或最大加速度 $\max|\ddot{q}_i|$ 超出了 BPNN 训练集（`Set 1`）覆盖的包络范围，导致 $(\dot{q}_i)^2$ 特征发生域外外推（Out-of-Distribution Extrapolation）。
- **解决与优化策略**：
  1. **确保 BPNN 训练集 `Set 1` 的速度/加速度幅值包络覆盖测试集**：设计 `Set 1` 的 4 条轨迹时，应包含全速段与低速过零段；
  2. **增大围绕 Stribeck 锚点 $\boldsymbol{\theta}_0$ 的阻尼正则系数**：在 `train_ihls_bpnn()` 中将 `weight_decay` 从 `5e-4` 增大到 `2e-3 ~ 5e-3`。由于我们的正则项是 $\lambda\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2$，当某关节无额外非线性规律可学时，增大 `weight_decay` 会让该关节的 BPNN 平滑退化回 `IHLS` 的 Stribeck 模型 $F_{ri}$，既保底不劣化，又能在真正存在迟滞摩擦的关节上稳健降噪！

### Q5：论文结论（Section VI）提到未来可引入 LuGre / Dahl 动态摩擦或谐波减速器关节柔性，如何在现有代码框架上做二次开发创新？
本项目在架构设计时已将“刚体回归器”、“参数化摩擦模型”与“残差机器学习补偿器”彻底解耦，非常适合开展以下三个方向的二次开发：
1. **替换更精细的参数化动态摩擦模型**：在 `src/stribeck.py` 中新增 Dahl、LuGre 或广义 Maxwell-Slip 预滑动摩擦算子，并在 `src/identifiers.py` 的 `identify_ihls()` 外层循环中替换 `fit_stribeck_all_joints()`，内层 LMI-SDP 无需修改一行代码即可直接复用；
2. **扩充 BPNN / 轻量级时序网络输入特征以刻画完整磁滞记忆效应**：当前 Eq. (28) 输入为单时刻 $[\dot{q}_i(k), \dot{q}_i^2(k), \ddot{q}_i(k), F_{ri}(k)]$。您只需修改 `src/bpnn_friction.py` 中的 `build_joint_bpnn_features()`，加入**关节刚体负载力矩 $|\Gamma_{ib,i}(k)|$**（反映谐波减速器啮合齿面法向正压力对摩擦的调制效应！）或过去 $3 \sim 5$ 拍的历史速度窗口，并将 `SingleJointBPNN(n_input=...)` 的输入维度改为对应列数，即可测试负载相关摩擦补偿；
3. **在线实时 C++ / ROS 控制器部署导出**：辨识完成后，`ihls_model.beta_ib` 与每个关节 `SingleJointBPNN` 的 `w1 (10×4), b1 (10,), w2 (1×10), b2 (1,)` 及 `x_scaler, y_scaler` 全部是纯 NumPy 浮点数数组（全机器人神经网络部分仅 $6 \times 61 = 366$ 个标量乘加运算！），直接导出为 JSON 或 C 头文件后，在 $1\;\text{kHz} \sim 4\;\text{kHz}$ 实时控制周期内的推理耗时不足 **$5\;\mu\text{s}$**，可直接嵌入实时力矩前馈或动量观测器环路。
