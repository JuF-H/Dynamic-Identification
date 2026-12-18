# 串联机械臂扩展动力学参数集（EDS）鲁棒辨识与未建模动力学在线补偿——项目使用与二次开发指南（PROJECT_GUIDE）

> **对应论文**：Shifeng Huang, Jihong Chen, Jianwei Zhang, Zhihong Zhu, Huicheng Zhou, Fan Li, and Xing Zhou, *"Robust Estimation for an Extended Dynamic Parameter Set of Serial Manipulators and Unmodeled Dynamics Compensation,"* **IEEE/ASME Transactions on Mechatronics**, Vol. 27, No. 2, pp. 962–973, April 2022.
>
> **定位说明**：本文档基于当前已完整复现并通过全部验证的实际代码库编写，面向**快速上手运行**、**接入用户自有实机采集数据**以及**算法二次开发**。所有涉及的目录、文件名、类名、函数名与参数名均与 `Huang_2022_Robust_EDS/` 目录下的真实代码 100% 对齐。

---

## 一、 论文核心架构与原理解析

### 1.1 论文要解决什么工程痛点？
在工业串联机械臂的前馈力矩控制（Computed Torque Feedforward Control）、无力矩传感器碰撞检测与时间最优轨迹规划中，高精度逆动力学模型是核心基础。然而，传统工业机器人在实际产线部署时面临三大突出瓶颈：

1. **安装倾角依赖与重力方向先验局限（BDS 的固有缺陷）**：
   传统最小惯性参数集（Base Dynamic Parameter Set, **BDS**）默认基坐标系竖直向上（重力矢量 $\boldsymbol{g}_0 = [0, 0, -g]^T$）在出厂前完成辨识。但在柔性制造产线中，机械臂常需倾斜底座、壁挂、龙门倒置安装，甚至普通车间地面的微小水平度安装误差（$0.5^\circ \sim 1.5^\circ$）都会改变重力在基坐标系中的投影。使用传统 BDS 时，一旦安装倾角改变，用户必须借助外部 IMU 传感器测量重力方向（存在传感器安装与分辨率误差），并在控制器中重新执行复杂的符号动力学推导与最小参数集重构。
2. **工业现场无人化辨识对粗大异常值（Outliers）极度脆弱**：
   在加工单元实现免人工干预的全自动参数辨识时，电流环采样极易混入通信传输毛刺、机械振动脉冲或低速换向静摩擦尖峰等粗大误差。工业界常用的普通最小二乘（**OLS**）、加权最小二乘（**WLS**）以及学术界先进的半正定规划全物理一致性方法（**LMI-Full**）均以 $L_2$ 残差平方和为基础目标，面对 `40x / 200x` 恶意或突发粗大异常值时会发生严重参数扭曲，甚至导致 `LMI-Full` 违背严格物理约束而求解无解（Dual/Primal Infeasible）。
3. **纯机器学习与常规增量半参数补偿的“失控输出”风险**：
   刚体解析模型难以刻画谐波/RV 减速器柔顺性、非对称预紧与 Stribeck 启动静摩擦等未建模动力学；而纯数据驱动学习缺乏物理可解释性且计算开销大。即便采用增量式半参数学习（如物理模型 + 在线高斯过程残差学习），一旦在线学习阶段遭遇单个异常测量扰动样本，机器学习模块可能输出极端失控补偿力矩，危及工业现场安全。

### 1.2 论文的“EDS 免重力建模 + RSIH 鲁棒逆序混合辨识 + ComRSIH 限幅增量补偿”核心思路
作者提出了一套物理机理与增量机器学习深度融合的高精度、高鲁棒逆动力学完整框架：

- **第一步：扩展动力学参数集（EDS）免重力先验建模（Section II）**：
  注意到重力加速度 $\boldsymbol{g}_0 = [A_a, B_b, C_c]^T g$ 仅出现在系统势能中，作者将三个方向余弦 $(A_a, B_b, C_c)$ 直接并入每个连杆的质量 $m_i$ 与质心一阶惯性矩 $(m_i l_{cix}, m_i l_{ciy}, m_i l_{ciz})$，构造出 4 组重力增广参数子集 $\boldsymbol{\pi}_i^1 \sim \boldsymbol{\pi}_i^4$（12 维），与原本 13 维标准连杆参数 $\boldsymbol{\sigma}_i$（10 维刚体惯性 + 1 维转子惯量 $I_{mi}$ + 2 维双曲正切连续摩擦系数 $F_{\nu i}, F_{si}$）拼接为每连杆 **25 维扩展参数 $\bar{\boldsymbol{\sigma}}_i \in \mathbb{R}^{25 \times 1}$**（6 轴共 150 维）。经列满秩线性无关约简后得到 **83 维最小扩展参数集 $\bar{W}_b \in \mathbb{R}^{6 \times 83}$**（对比水平 BDS $W_{b1}$ 的 53 维与倾斜 BDS $W_{b2}$ 的 55 维）。$\bar{W}_b$ **完全不含重力方向参数**，一套固定回归矩阵即可自适应任意空间安装倾角！
- **第二步：RSIH 鲁棒动态子系统逆序混合辨识（Section III–IV）**：
  引入 EDS 后待辨识参数增至 83 维，直接全局求解规模大且病态性升高。作者严格定义了串联臂的 $n$ 个**动态子系统**，证明了在整体回归矩阵满秩前提下，末端对角子回归矩阵 $\tilde{H}_{b\_k}^k$（$k > 1$）仍可能秩亏（Proposition 1 & 2）。为此设计了 **RSIH**（Robust; Dynamic Subsystems; Inverse Iteration; Hybrid）算法：
  1. 从末端第 $6$ 个子系统逆序递推至第 $3$ 个子系统；对每个子系统利用紧凑 SVD 提取标准正交列空间基 $U_{k1}$（条件数恒为 1！）调用基于 **Tukey Bisquare（$c_0=1.547, K=0.199$，50% 崩溃点）的 MM 鲁棒估计器**求特解；若子系统秩亏（$\nu_k > 0$），**不使用广义伪逆**（避免过拟合），而是通过核空间（零空间）标准正交基 $V_{k2}$ 将未定自由度精确传递至上游子系统消解；
  2. 在近基座端将第 $1, 2$ 关节联立为混合矩阵 $G_{\tilde{H}_{b\_(1,2)}^{(1,2)}}$ 一次性鲁棒求解，抑制逆序累积误差，同时自动产出各关节的**鲁棒残差尺度 $\hat{\sigma}_e^i$**。
- **第三步：ComRSIH 鲁棒尺度限幅在线未建模动力学补偿（Section V / Algorithm 1）**：
  采用具有硬实时特性的**增量式稀疏谱高斯过程回归（I-SSGPR，特征数 $D=60$）**配合 **Givens 平面旋转 Rank-1 Cholesky 原地更新**（避免显式矩阵求逆，单步耗时 $< 1\;\text{ms}$）在线学习机理模型残差 $\Delta\tau^i(k-1)$；并直接利用 RSIH 辨识阶段产出的鲁棒残差尺度 $\hat{\sigma}_e^i$ 构建自动限幅准则 $|\Delta\tau_{\text{pre}}^i(k)| \le \lambda_i \hat{\sigma}_e^i$，既将静摩擦等非随机建模残差均值降低约一个数量级，又彻底杜绝了异常扰动下的失控输出。

### 1.3 全流程数据流向图

```mermaid
flowchart TD
    subgraph S0["信号采集、滤波与数据集构建层 (src/signal_processing.py & data_generator.py)"]
        A1["4阶傅里叶激励轨迹 (Tf=6s, Ts=1ms)<br/>6组×10周期原始采样或外部实机 CSV"] --> A2["训练集处理：<br/>10周期同步平均 (Eq. 44)<br/>频域傅里叶滤波求 Qn, dQn, ddQn<br/>80Hz 四阶零相位 Butterworth 力矩滤波"]
        A1 --> A3["验证集处理 (VT1~VT4 & 倾斜匀速轨迹)：<br/>力矩不滤波保留伺服高频脉动<br/>位置二阶中心差分求速度与加速度"]
        A2 --> A4["按 Table I 组合生成 20 组训练集<br/>DS1 ~ DS20 (每组 18003 采样步)"]
    end

    subgraph S1["EDS / BDS 动力学回归与列满秩约简层 (src/robot_kinematics.py & regressor_eds_bds.py)"]
        B1["HSR-BR609 6轴双旋构型 MDH 参数<br/>动能回归块 W_kin(g=0) + 三轴单位重力块 W_gx, W_gy, W_gz"] --> B2["构建全扩展回归矩阵 W_bar (6×150)<br/>无需任何重力方向先验"]
        B2 --> B3["保持连杆块上三角结构的列主元 QR 约简<br/>生成最小扩展参数集 W_bar_b (6×83) 及重组矩阵 K_b"]
        B1 --> B4["对照 BDS 约简：<br/>水平默认重力 W_b1 (6×53)<br/>倾斜 IMU 标定重力 W_b2 (6×55)"]
    end

    subgraph S2["RSIH 鲁棒逆序混合辨识与基线对比层 (src/mm_estimator.py, rsih_identifier.py & baselines.py)"]
        A4 & B3 --> C1["按关节行重排拆分为 6 个动态子系统<br/>末端逆序迭代 k = 6 → 3"]
        C1 --> C2["紧凑 SVD 分解 Ak = Uk1 Σk Vk1^T (及核空间基 Vk2)<br/>正交列空间 MM_EST (Fast-S c0=1.547, K=0.199 + IRLS)"]
        C2 --> C3["秩亏自由度经正交核空间基 Vk2 向根部无损传递<br/>根部 (1, 2) 关节混合矩阵联合 MM_EST 求解"]
        C3 --> C4["输出扩展参数估计 β̄_RSIH (83维)<br/>及各关节鲁棒残差尺度 σ̂_e^1 ~ σ̂_e^6"]
        A4 & B4 --> C5["对照基线辨识：<br/>OLS / WLS (关节方差加权)<br/>LMI-Full (4×4 伪惯量三角不等式 SDP)"]
    end

    subgraph S3["ComRSIH 在线未建模补偿与抗扰评估层 (src/issgpr_compensator.py & metrics_plotting.py)"]
        A3 & C4 --> D1["物理机理模型实时前馈预测<br/>τ_pre_model(k) = W_bar_b(qc, dqc, ddqc) · β̄_RSIH"]
        D1 --> D2["I-SSGPR (D=60) 在线残差学习<br/>Givens 旋转 Rank-1 Cholesky 增量更新 Δτ(k-1)"]
        D2 --> D3["鲁棒尺度限幅保护准则 (Algorithm 1)<br/>|Δτ_pre^i(k)| ≤ λ_i · σ̂_e^i"]
        D1 & D3 --> D4["合成补偿力矩 τ_pre(k) = τ_pre_model(k) + Δτ_pre(k)<br/>输出 Case 1~4 全套对比图表 (Fig. 4~10, Table II~V)"]
    end
```

---

## 二、 复现项目的代码架构

### 2.1 完整项目目录树

```text
Huang_2022_Robust_EDS/
├── docs/
│   ├── Huang_2022_Robust_EDS.pdf                          # 论文原文 PDF 备份
│   ├── REPRODUCTION_PLAN.md                               # 前期数学公式对齐与复现方案文档
│   └── PROJECT_GUIDE.md                                   # 本项目说明、外部数据接入与二次开发指南
├── data/
│   ├── synthetic/
│   │   ├── horizontal_suite.npz                           # 水平基座高保真闭环数据集 (6组×10周期训练 + VT1~VT4验证)
│   │   └── tilted_suite.npz                               # 倾斜基座 [-0.2200, 0, -0.9755]^T g 数据集与 J1 匀速验证集
│   └── external_csv/
│       ├── README_CSV_FORMAT.md                           # 外部实机 CSV 数据接入列名与物理单位规范
│       └── vt1_sample_template.csv                        # 标准带表头实机 CSV 格式示例文件
├── src/
│   ├── __init__.py                                        # 核心算法包初始化文件
│   ├── robot_kinematics.py                                # HSR-BR609 双旋构型 MDH、物理自洽惯性真值与伪惯量 LMI 校验
│   ├── regressor_eds_bds.py                               # 向量化牛顿-欧拉标准回归、EDS (150维) 构建与 53/55/83 维约简
│   ├── mm_estimator.py                                    # Tukey Bisquare 目标/权重、M-scale 求解、Fast-S 与 IRLS MM 估计器
│   ├── rsih_identifier.py                                 # 动态子系统分解、SVD 核空间正交基逆序递推与 (1,2) 混合辨识器 RSIH
│   ├── baselines.py                                       # 对照基线算法：OLS、WLS、LMI-Full (CLARABEL/SCS 半正定锥规划)
│   ├── issgpr_compensator.py                              # Givens Rank-1 Cholesky 更新 I-SSGPR 与鲁棒限幅补偿器 ComRSIH
│   ├── signal_processing.py                               # 4阶傅里叶轨迹设计、周期平均、频域滤波、80Hz 零相位滤波、中心差分
│   ├── data_generator.py                                  # Stribeck/柔顺未建模闭环仿真、40x/200x 异常值注入、CSV 数据加载器
│   └── metrics_plotting.py                                # RMSE/R^2 评估及论文 Fig. 4/5/6/7/8/9/10 高清图表绘制
├── scripts/
│   ├── generate_datasets.py                               # 入口脚本 0：生成并缓存水平/倾斜基座合成数据集及 CSV 模板
│   ├── run_case1_horizontal.py                            # 入口脚本 1：Case 1 水平基座 20 组数据集 × 4 组验证集对比
│   ├── run_case2_tilted.py                                # 入口脚本 2：Case 2 倾斜基座免标定 EDS vs 未标定/标定重力 BDS
│   ├── run_case3_robustness.py                            # 入口脚本 3：Case 3 注入 40x/200x 粗大异常值鲁棒性测试
│   ├── run_case4_compensation.py                          # 入口脚本 4：Case 4 ComRSIH 在线未建模补偿、耗时与抗扰限幅测试
│   └── run_all.py                                         # 总控脚本：一键顺序执行单元测试、数据准备与 Case 1~4 全套实验
├── tests/
│   ├── test_eds_equivalence.py                            # 单元测试：伪惯量正定性、53/55/83 维秩校验、任意重力方向线性等价性
│   ├── test_subsystem_rsih.py                             # 单元测试：分块上三角结构、秩亏子回归矩阵 SVD 核空间递推精确恢复
│   ├── test_mm_estimator.py                               # 单元测试：Tukey 函数性质、高斯尺度无偏性、抗 200x 粗大异常值能力
│   └── test_issgpr_comrsih.py                             # 单元测试：Rank-1 Cholesky 与批求逆等价性、500Nm 故障限幅、CSV 加载
└── results/
    ├── REPRODUCTION_REPORT.md                             # 全套复现定量指标与论文结论对照汇总报告
    ├── figures/
    │   ├── case1_fig4_vt4_torques.png                     # 复现 Fig. 4：VT4 上 6 关节实测与 WLS/LMI-Full/RSIH 预测曲线及放大图
    │   ├── case1_fig5_rmse_radar.png                      # 复现 Fig. 5：DS1~DS20 在 VT1~VT4 上的 20 轴整体 RMSE 雷达图
    │   ├── case2_fig7_joint1_tilted.png                   # 复现 Fig. 6(b) & Fig. 7(a)(b)：倾斜基座 J1 匀速速度与标定前后力矩预测
    │   ├── case3_fig8_robustness.png                      # 复现 Fig. 8(a)(b)：40x/200x 异常值下 J4 预测曲线与 6 关节相对误差柱状图
    │   ├── case4_fig9_comrsih_joint1.png                  # 复现 Fig. 9(a)(b)：J1 启动静摩擦段 RSIH vs ComRSIH 跟踪与残差序列
    │   └── case4_fig10_learning_and_antidisturbance.png   # 复现 Fig. 10(a)(b)：ComRSIH vs 纯学习 D60/D200 及 J5 抗扰限幅包络
    └── tables/
        ├── case1_table2_vt4_metrics.csv                   # 复现 Table II：DS2 在 VT4 上各关节及整体 Model 的 RMSE 与 R^2
        ├── case1_table3_optimal_counts.csv                # 复现 Table III：三种方法在 VT1~VT4 (各20组) 上获最优 RMSE 的频次
        ├── case2_table4_joint1_rmse.csv                   # 复现 Table IV：倾斜基座重力标定前后 J1 力矩预测 RMSE 对比
        ├── case3_fig8_relative_rmse.csv                   # 复现 Fig. 8(b) 数据：40x/200x 污染后各关节 RMSE 及占额定力矩百分比
        ├── case3_lmi_infeasibility_log.md                 # 记录 Case 3 中 LMI-Full 在 20 组污染数据集上的物理约束失效状态
        └── case4_table5_residual_means_and_timing.csv     # 复现 Table V 及耗时：6 关节残差均值改善与单样本微秒级推理耗时对比
```

### 2.2 各目录文件职责与核心接口一览表

#### （1）`src/` 核心算法模块

| 文件路径 | 模块职责 | 核心类 / 函数 | 输入参数 | 输出结果 |
| :--- | :--- | :--- | :--- | :--- |
| `src/robot_kinematics.py` | HSR-BR609 双旋构型 MDH 定义、三维实体平行轴定理生成真值参数、扩展向量构造与伪惯量 LMI 检查 | `RobotConfig`<br/>`build_hsr_br609_config()`<br/>`build_extended_parameter_vector()`<br/>`check_pseudo_inertia_lmi()` | 标准参数 `sigma: (78,)`、重力方向余弦 `gravity_dir: (3,)` | `RobotConfig` 实例（含 `mdh_table`、限位、`rated_torque`、`sigma_true`、未建模摩擦参数）、150 维扩展真值 `sigma_bar` 及各连杆 $4\times 4$ 伪惯量最小特征值 |
| `src/regressor_eds_bds.py` | 批量向量化牛顿-欧拉标准回归矩阵、免重力 EDS 全回归矩阵构建及保上三角结构的列满秩约简 | `BaseParameterReduction`<br/>`compute_standard_regressor()`<br/>`compute_eds_regressor()`<br/>`build_base_reduction()` | `config`、`q, dq, ddq: (N, 6)` 或 `(6,)`、`g0_vec: (3,)`、`mode='EDS'\|'BDS'`、`selection_strategy` | 标准回归矩阵 `(N, 6, 78)`、扩展回归矩阵 `(N, 6, 150)`，以及含 `selected_cols`、重组矩阵 `K_b` 与子系统列切片 `link_col_slices` 的 `BaseParameterReduction` 对象 |
| `src/mm_estimator.py` | Tukey Bisquare 损失/导数/权重函数、M-scale 隐式尺度迭代、Fast-S 初始估计与 IRLS 多步 M 估计 | `tukey_rho()`, `tukey_psi()`<br/>`tukey_s_weights()`, `tukey_m_weights()`<br/>`compute_m_scale()`<br/>`fast_s_estimator()`<br/>`mm_estimate()` | 设计矩阵 `X: (M, p)`、响应向量 `y: (M,)`、`c0=1.547`、`K=0.199`、`c1=4.685`、`n_subsamples`、`return_scale` | 抗 50% 粗大异常值的回归系数估计 `eta_hat: (p,)` 及最小鲁棒残差尺度 `sigma_e: float` |
| `src/rsih_identifier.py` | 动态子系统行重排、紧凑 SVD 列空间正交投影、秩亏核空间正交基 $V_{k2}$ 逆序递推与根部混合辨识 | `RSIHResult`<br/>`_solve_subsystem_svd_mm()`<br/>`rsih_identify()` | 约简回归序列 `W_b_batch: (N, 6, n_b)`、力矩 `tau_batch: (N, 6)`、`link_col_slices`、`hybrid_root_joints=2`、`svd_tol=1e-8` | `RSIHResult`（含 `beta_hat: (n_b,)`、6 关节鲁棒尺度 `sigma_e_joints: (6,)`、各子系统有效秩 `subsystem_ranks` 与零空间维数 `subsystem_nullities`） |
| `src/baselines.py` | 工业与学术界三大对照基线辨识器：QR-OLS、两阶段关节方差 WLS、三角不等式全物理一致性 SDP (`LMI-Full`) | `LMIFullResult`<br/>`ols_identify()`<br/>`wls_identify()`<br/>`lmi_full_identify()` | `W_b_batch: (N, 6, n_b)`、`tau_batch: (N, 6)`、`bds_reduction`、物理包络参数 `total_mass_nominal`、`max_friction_bound` | `beta_ols`、`(beta_wls, joint_std)`，以及含可行性标志 `feasible`、`status`、`beta_hat`、全物理参数 `sigma_hat` 的 `LMIFullResult` |
| `src/issgpr_compensator.py` | Givens 旋转原地 Rank-1 Cholesky 更新、ARD 随机傅里叶特征 I-SSGPR 与鲁棒尺度限幅在线补偿器 `ComRSIH` | `cholesky_rank1_update_inplace()`<br/>`IncrementalSSGPR`<br/>`build_joint_ard_length_scales()`<br/>`apply_compensation_limit()`<br/>`run_comrsih_online()`<br/>`run_pure_issgpr_online()` | 期望运动 `q_seq, dq_seq, ddq_seq`、实测力矩 `tau_meas_seq`、`beta_rsih`、`sigma_e_joints`、`lambda_factors=7.5`、`num_features=60\|200` | `ComRSIHRunResult`（含 `tau_model`、未限幅/限幅补偿量 `delta_tau_limited`、最终预测 `tau_compensated`、限幅阈值 `thresholds` 及微秒级单步耗时统计） |
| `src/signal_processing.py` | 4 阶傅里叶激励轨迹条件数优选、10 周期平均、频域傅里叶滤波与解析求导、80Hz 零相位滤波、中心差分 | `TABLE_I_COMBINATIONS`<br/>`FourierTrajectorySpec`<br/>`evaluate_fourier_trajectory()`<br/>`design_fourier_trajectories()`<br/>`average_cycles()`<br/>`frequency_domain_reconstruct()`<br/>`filter_torques_butterworth()`<br/>`central_difference_kinematics()` | 位置/力矩多周期序列 `(10, N, 6)` 或单周期序列 `(N, 6)`、`dt=0.001`、`period_tf=6.0`、`cutoff_hz=80.0` | 优化后的 `FourierTrajectorySpec` 列表，以及滤波重构后的 `(Qn, dQn, ddQn)`、零相位滤波力矩 `tau_filt` 或中心差分 `(dq_cd, ddq_cd)` |
| `src/data_generator.py` | 含 Stribeck 静摩擦/柔顺脉动/电流毛刺的高保真闭环仿真、Table I 20 组数据集拼装、40x/200x 异常值注入与外部 CSV 加载 | `ProcessedTrajectoryGroup`<br/>`compute_unmodeled_dynamics_torque()`<br/>`simulate_closed_loop_trajectory()`<br/>`generate_excitation_and_validation_suite()`<br/>`assemble_20_datasets()`<br/>`inject_case3_gross_outliers()`<br/>`generate_case2_tilted_constant_vel_validation()`<br/>`inject_case4_online_disturbance()`<br/>`load_csv_trajectory()` | `config`、`eds_reduction`、`gravity_dir`、采样参数或外部 CSV 路径 `csv_path` | 6 组训练轨迹与 4 组验证轨迹的 `ProcessedTrajectoryGroup` 列表、20 组 `(W_comb, tau_comb)` 元组列表及异常污染数据集 |
| `src/metrics_plotting.py` | 单关节与整体 Model 的 RMSE/$R^2$ 计算，以及论文 Fig. 4~10 全套 300 DPI 图表绘制（含局部放大子图与雷达图） | `compute_rmse()`, `compute_r2()`<br/>`evaluate_model_predictions()`<br/>`plot_case1_fig4()`, `plot_case1_fig5_radar()`<br/>`plot_case2_fig6_fig7()`<br/>`plot_case3_fig8()`<br/>`plot_case4_fig9()`, `plot_case4_fig10()` | 时间轴 `t`、实测与各算法预测力矩序列、输出图片路径 `save_path` | 指标字典 `{'joint_rmse', 'joint_r2', 'model_rmse', 'model_r2'}` 及 `results/figures/*.png` |

#### （2）`scripts/`、`data/`、`tests/`、`results/` 文件清单

| 目录 | 文件名 | 具体用途与输入输出说明 |
| :--- | :--- | :--- |
| `scripts/` | `generate_datasets.py` | 设计 6 组低条件数傅里叶激励轨迹与 4 组零初速验证轨迹，生成水平与倾斜基座 `.npz` 归档包，并在 `data/external_csv/` 下导出实机 CSV 标准模板。 |
| `scripts/` | `run_case1_horizontal.py` | 运行水平基座 20 组组合数据集（$DS_1 \sim DS_{20}$）上的 `RSIH`、`WLS`、`LMI-Full` 辨识，在 $VT_1 \sim VT_4$ 上评估并导出 Fig. 4、Fig. 5、Table II、Table III。 |
| `scripts/` | `run_case2_tilted.py` | 运行倾斜基座 $[-0.2200, 0, -0.9755]^T g$ 实验，对比免标定 `EDS-RSIH`、未标定 `BDS`（$W_{b1}$）与外部 IMU 标定 `BDS`（$W_{b2}$），导出 Fig. 6/7 与 Table IV。 |
| `scripts/` | `run_case3_robustness.py` | 按 Eq. (45) 注入 `40x/200x` 随机粗大异常值，检验并记录 `LMI-Full` 的 20/20 物理约束失效日志，对比 `OLS`、`WLS`、`RSIH` 并导出 Fig. 8 与相对误差表。 |
| `scripts/` | `run_case4_compensation.py` | 基于 `DS1` 辨识的 $\bar{\boldsymbol{\beta}}_{\text{RSIH}}$ 与鲁棒尺度 $\hat{\sigma}_e^i$，在 `VT2` 上运行 `ComRSIH (D=60)` 与纯学习 `D60/D200` 及关节 5 突发扰动测试，导出 Fig. 9、Fig. 10、Table V。 |
| `scripts/` | `run_all.py` | 一键总控入口：依次自动运行 11 项单元测试 $\to$ 数据检查/生成 $\to$ Case 1 $\to$ Case 2 $\to$ Case 3 $\to$ Case 4。 |
| `data/` | `synthetic/*.npz`<br/>`external_csv/*` | `synthetic/` 存放缓存好的水平与倾斜闭环基准数据；`external_csv/` 存放外部实机 CSV 接入规范与模板。 |
| `tests/` | `test_eds_equivalence.py`<br/>`test_subsystem_rsih.py`<br/>`test_mm_estimator.py`<br/>`test_issgpr_comrsih.py` | 共 11 项自动化单元测试（同时兼容 `unittest` 与 `pytest`），约 2.7 秒跑完，全方位锁死核心数学性质。 |
| `results/` | `REPRODUCTION_REPORT.md`<br/>`figures/*.png`<br/>`tables/*.csv, *.md` | 存放所有自动生成的 300 DPI 论文对照图、CSV 定量数据表及完整复现实验报告。 |

### 2.3 代码实现与论文核心实验图表的一一映射关系

| 论文实验 / 图表 | 论文内容说明 | 对应执行脚本与核心函数 | 输出结果文件 |
| :--- | :--- | :--- | :--- |
| **Table I** | 6 组傅里叶激励轨迹的三三组合生成 20 组数据集 $DS_1 \sim DS_{20}$ | `signal_processing.TABLE_I_COMBINATIONS` $\to$ `data_generator.assemble_20_datasets()` | 内存拼装供 Case 1 / 3 调用 |
| **Fig. 4 & Table II** | 水平基座 `DS2` 辨识模型在验证轨迹 `VT4` 上 6 关节预测曲线及单关节/整体 `Model` 的 RMSE 与 $R^2$ | `run_case1_horizontal.run_case1()` $\to$ `metrics_plotting.plot_case1_fig4()` | `results/figures/case1_fig4_vt4_torques.png`<br/>`results/tables/case1_table2_vt4_metrics.csv` |
| **Fig. 5 & Table III** | 20 组数据集在 `VT1~VT4` 上的整体 RMSE 20 轴雷达图及最优频次统计 | `run_case1_horizontal.run_case1()` $\to$ `metrics_plotting.plot_case1_fig5_radar()` | `results/figures/case1_fig5_rmse_radar.png`<br/>`results/tables/case1_table3_optimal_counts.csv` |
| **Fig. 6, Fig. 7 & Table IV** | 倾斜基座下关节 1 匀速旋转速度曲线、重力标定前后力矩预测对比及 RMSE 统计 | `run_case2_tilted.run_case2()` $\to$ `metrics_plotting.plot_case2_fig6_fig7()` | `results/figures/case2_fig7_joint1_tilted.png`<br/>`results/tables/case2_table4_joint1_rmse.csv` |
| **Fig. 8 (a)(b)** | 40x/200x 粗大异常值污染后 `LMI-Full` 不可行回退 `OLS`，关节 4 力矩曲线与 6 关节相对额定力矩 RMSE 柱状图（`< 5%`） | `run_case3_robustness.run_case3()` $\to$ `metrics_plotting.plot_case3_fig8()` | `results/figures/case3_fig8_robustness.png`<br/>`results/tables/case3_fig8_relative_rmse.csv`<br/>`results/tables/case3_lmi_infeasibility_log.md` |
| **Fig. 9 & Table V** | 验证集 `VT2` 上关节 1 启动/换向静摩擦段 `RSIH` vs `ComRSIH` 力矩与残差对比，及 6 关节残差均值改善表 | `run_case4_compensation.run_case4()` $\to$ `issgpr_compensator.run_comrsih_online()` & `plot_case4_fig9()` | `results/figures/case4_fig9_comrsih_joint1.png`<br/>`results/tables/case4_table5_residual_means_and_timing.csv` |
| **Fig. 10 (a)(b)** | `ComRSIH (D=60)` 与纯学习 `D60/D200` 精度及单步耗时对比；关节 5 在线异常扰动下 $\pm \lambda_5 \hat{\sigma}_e^5$ 限幅保护 | `run_case4_compensation.run_case4()` $\to$ `run_pure_issgpr_online()` & `plot_case4_fig10()` | `results/figures/case4_fig10_learning_and_antidisturbance.png`<br/>`results/tables/case4_table5_residual_means_and_timing.csv` |

---

## 三、 关键实现方法与技术细节

### 3.1 HSR-BR609 双旋构型 MDH、向量化 EDS 回归矩阵与 53/55/83 维满秩约简
1. **为什么 HSR-BR609 的最小参数维度恰好是 `53 / 55 / 83`？**
   - 论文实验对象为华数 6 轴双旋工业机器人 **HSR-BR609**（臂展 $1042\;\text{mm}$，整机自重 $48\;\text{kg}$）。与传统正交球腕 6R 构型不同，双旋构型采用第 2 轴斜置（$\alpha_1 = -\pi/4$）配合大臂/小臂外部偏置平行轴（$\alpha_2 = \alpha_3 = 0, d_2, d_3, d_4 \neq 0$），使小臂可向内旋转穿过奇异区。
   - 在 `src/robot_kinematics.py` 的 `build_hsr_br609_config()` 中，该双旋 MDH 参数在数值秩上精确产生：水平默认重力 $[0,0,-1]^T g$（与 $z_1$ 平行，连杆 1 质心无重力矩）下 $\operatorname{rank}(W_{b1}) = \mathbf{53}$；倾斜基座 $[-0.2200, 0, -0.9755]^T g$（重力不平行于 $z_1$，新激励出连杆 1 两个水平一阶惯性矩组合）下 $\operatorname{rank}(W_{b2}) = \mathbf{55}$；免重力先验扩展动力学参数集下 $\operatorname{rank}(\bar{W}_b) = \mathbf{83}$，与论文正文的三个核心维度一字不差！
   - 同时，`_solid_box_link_params()` 通过旋转三维实心长方体解析惯量并经 Huygens–Steiner 平行轴定理平移至连杆坐标系原点生成 `sigma_true`，从物理源头上保证了每个连杆的 $4 \times 4$ 伪惯量矩阵 $D_i(\boldsymbol{\sigma}_i) \succ 0$ 严格位于 `LMI-Full` 半正定锥内部。
2. **零符号推导的向量化 EDS 解耦构造法（`compute_eds_regressor`）**：
   - 无需依赖耗时的 SymPy 符号拉格朗日求导，`src/regressor_eds_bds.py` 将递归牛顿-欧拉线性回归算子 `compute_standard_regressor()` 沿样本维 $N$ 完全向量化（单次计算 $6001$ 步仅需约 $0.03\;\text{s}$）。
   - 利用动力学对重力的严格线性可加性：先令 $\boldsymbol{g}_0 = \boldsymbol{0}$ 算出纯动能+转子+摩擦回归块 $W_{\text{kin}} \in \mathbb{R}^{N \times 6 \times 78}$；再令 $\dot{\boldsymbol{q}} = \ddot{\boldsymbol{q}} = \boldsymbol{0}$，分别代入基坐标系三轴重力 $[g,0,0]^T, [0,g,0]^T, [0,0,g]^T$ 算出三维势能基函数块 $W_{gx}, W_{gy}, W_{gz}$，提取各连杆前 4 列（对应 $m_i, m_i l_{cix}, m_i l_{ciy}, m_i l_{ciz}$）按 $(x,y,z)$ 交错排入每连杆后 12 列，即得双精度零截断误差的 $\bar{W} \in \mathbb{R}^{N \times 6 \times 150}$！
3. **保分块上三角结构的满秩约简（`build_base_reduction`）**：
   - 通过在持续激励随机状态探针上做列归一化与列主元 QR 分解，筛选出极大线性无关列索引并**按升序排列**存入 `selected_cols`，从而严格保证约简后的 $\bar{W}_b$ 仍满足串联臂的分块上三角性质（Eq. 16：第 $k$ 关节行对上游连杆 $1 \dots k-1$ 的参数列恒为 0），同时通过最小二乘投影算得精确重组矩阵 $K_b$（满足 $\bar{\boldsymbol{\beta}} = K_b \bar{\boldsymbol{\sigma}}$）。
   - 代码内置三种列选择策略：`pivoted_within_link`（默认生产模式，连杆内列主元优选，使各子系统规模最小、条件数最优，契合论文 Remark 1）、`sequential`（严格左至右贪心选列）以及 `right_to_left_pivoted`（优先保留末端连杆质量/轴向质心矩列，天然构造出对角块 $\tilde{H}_{b\_k}^k$ 秩亏场景，专门用于在 `test_subsystem_rsih.py` 中检验 SVD 核空间递推的完备性）。

### 3.2 Tukey Bisquare MM 估计器与 RSIH 动态子系统 SVD 核空间逆序混合求解
1. **高崩溃点 Fast-S + 正交空间 Cholesky-IRLS 加速（`src/mm_estimator.py`）**：
   - **Step 1（S 估计）**：采用论文给定的 $c_0 = 1.547, K = 0.199$（满足 $K / (c_0^2/6) \approx 0.5$，即最高 **50% 崩溃点**）。`compute_m_scale()` 利用代数恒等式 $w_S(u_i)\varepsilon_i^2 = \sigma^2 \rho(u_i)$ 化简 Eq. (30) 为单调不动点迭代，彻底规避了 $\varepsilon_i = 0$ 处的 $0/0$ 奇异性。当样本行数 $M > 2500$（如 `DS_i` 含 $18003$ 步、混合块含 $36006$ 行）时，`fast_s_estimator()` 按 Salibian-Barrera & Yohai (2006) 标准流程先在 $2500$ 行随机分层子集上快速初筛 35~80 组随机微子集候选，再将最优 Top-K 候选置于**全量样本**上精炼至收敛。
   - **Step 2（M 估计）**：固定 Step 1 得到的鲁棒残差尺度 $\hat{\sigma}_e$，采用 $c_1 = 4.685$（兼顾高斯噪声下 95% 渐近效率与 $|u| > c_1$ 硬零权截断）执行加权最小二乘迭代（IRLS），并在每步检查目标函数单调不增。由于 RSIH 传入的设计矩阵是标准正交基 $U_{k1}$（列数 $p \le 25$），`_weighted_lstsq()` 直接对 $p \times p$ 对称正定正规矩阵 $U_{k1}^T W U_{k1}$ 做高速 Cholesky 分解，单次 IRLS 仅需约 $0.1\;\text{ms}$。
2. **任意步秩亏兼容的 SVD 核空间仿射通解递推（`src/rsih_identifier.py`）**：
   - 在 `_solve_subsystem_svd_mm()` 中，当样本数 $N \ge p_k$ 时调用 `np.linalg.svd(A_k, full_matrices=False)`：既避免了分配 $18003 \times 18003$ 巨型左奇异矩阵（节省 > 2.5 GB 内存），又完整获得了全尺寸 $p_k \times p_k$ 右奇异矩阵 $V_k = [V_{k1} \mid V_{k2}]$！
   - **无论当前增广子回归矩阵 $A_k$ 满秩还是秩亏，统一先在标准正交列空间 $U_{k1}$ 上调用 `mm_estimate(U_k1, y_k)`（Eq. 37）**：因为 $\operatorname{cond}(U_{k1}) \equiv 1$，彻底消除了动力学回归列量纲差异与共线性对鲁棒回归的影响。
   - 若零空间维数 $\nu_k = p_k - r_k > 0$，严格按 Eq. (38)–(40) 用列主元 QR 选出 $r_k$ 个独立基列 $A_k^*$，由 $C_k = U_{k1}^T A_k^*$ 解出基列坐标 $\boldsymbol{\beta}^\dagger = C_k^{-1}\boldsymbol{\gamma}^*$、其余列补零构成特解 $\boldsymbol{z}^*$，并将通解 $\boldsymbol{z}^* + V_{k2}\boldsymbol{\xi}_k$ 提升为扩展尾部仿射形式 $\boldsymbol{\beta}_{\text{tail}, k}^* + L_k \boldsymbol{\xi}_k$（其中 $L_k = \operatorname{diag}(I, L_{k+1}) V_{k2}$ 严格保持 $L_k^T L_k = I_{\nu_k}$ 标准正交性），直至在根部 $(1,2)$ 关节混合矩阵 $G_{\tilde{H}_{b\_(1,2)}^{(1,2)}}$（Eq. 41）中一次性唯一锁定所有参数！

### 3.3 对照基线（WLS / LMI-Full）与 Rank-1 Cholesky 增量补偿器 ComRSIH
1. **QR 压缩与有界零空间正则化的 `LMI-Full` 实现（`src/baselines.py`）**：
   - 将 $108018 \times 53$ 的最小二乘目标经经济型 QR 分解 $H_b = Q_1 R_1$ 无损压缩为 $53$ 维残差项 $\|R_1 \boldsymbol{\beta} - Q_1^T \boldsymbol{\tau}_\tau\|_2^2 / (6N)$。
   - 对全 78 维标准参数 $\boldsymbol{\sigma}$ 施加线性重组约束 $\boldsymbol{\beta} = K_b \boldsymbol{\sigma}$、6 个连杆的 $4 \times 4$ 伪惯量三角不等式半正定约束 $D_i(\boldsymbol{\sigma}_i) \succeq 10^{-4} I_4$（Sousa & Cortesão 2019）、转子惯量与摩擦非负约束、整机质量包络约束 $(1 \pm 0.25) M_{\text{nom}}$，以及对 $K_b$ 不可辨识零空间的宽松物理迹上界 $\operatorname{tr}(\hat{\mathbf{I}}_i) \le 30$ 与 $10^{-9}\|\boldsymbol{\sigma}\|_2^2$ 微正则化，保证内点求解器 `CLARABEL` 在紧致有界凸集上快速收敛。
2. **Givens 旋转 Rank-1 Cholesky 增量更新与 ARD 尺度设计（`src/issgpr_compensator.py`）**：
   - 遵循论文 Remark 4，`cholesky_rank1_update_inplace(R, phi)` 使用 Givens 平面旋转在 $\mathcal{O}((2D)^2)$ 时间内原地更新上三角因子 $R \in \mathbb{R}^{2D \times 2D}$（满足 $R_{\text{new}}^T R_{\text{new}} = R_{\text{old}}^T R_{\text{old}} + \boldsymbol{\phi}\boldsymbol{\phi}^T$），再通过两次 `scipy.linalg.solve_triangular` 三角回代更新后验权值 $\boldsymbol{w}$，全程**零矩阵求逆**，对于 $D=60$（$2D=120$）单关节单样本耗时仅约 **`808 µs`（`< 1 ms`）**。
   - `build_joint_ard_length_scales(n_dof, joint_idx, mode="residual")` 为 18 维输入 $[\boldsymbol{q}_c, \dot{\boldsymbol{q}}_c, \ddot{\boldsymbol{q}}_c]$ 设计了物理自适应相关性确定（ARD）核长度尺度：对当前关节自身的速度赋予细尺度 $\ell_{\dot{q}_i} = 0.22\;\text{rad/s}$ 以敏锐捕捉 $\dot{q}_i \approx 0$ 附近的 Stribeck 静摩擦尖峰，对角度赋予 $\ell_{q_i} = 0.45\;\text{rad}$ 以捕捉减速器谐波柔顺脉动，对耦合关节赋予宽平滑尺度以兼顾泛化性。

### 3.4 信号处理流水线与高保真闭环基准验收指标
- **训练与验证严格区分处理（`src/signal_processing.py`）**：训练集严格执行“10 周期时域平均 $\to$ 整数基波周期 $1\sim 4$ 阶傅里叶正交投影重构位置与解析频域求导 $\to$ 80 Hz 四阶零相位 `filtfilt` 力矩低通滤波”；验证集则**保留未滤波原始力矩**，并对含编码器噪声的位置采用 $O(\Delta t^2)$ **中心差分法**（边界点采用二阶单侧有限差分避免端点跳变）求取速度与加速度。
- **高保真物理扰动建模（`src/data_generator.py`）**：正向仿真闭环同时包含了经 $1:100$ 减速比折算的 23 位伺服编码器关节侧抖动（$\sigma_q = 1.5 \times 10^{-7}\;\text{rad}$）、车间地面轻微水平度偏差（$\sim 1.1^\circ$）、伺服电流环偶发脉冲毛刺、Stribeck 启动静摩擦尖峰及减速器非对称预紧偏移，使得 Case 1–4 的所有数值现象（如 Table II 的 `~7.0 Nm` 整体 RMSE、Table IV 未标定 `26.6 Nm` vs 标定/RSIH `~9 Nm`、Case 3 中 RSIH 全关节 `< 5%` 相对误差、Table V 残差均值降低一个数量级）均由底层物理闭环自然涌现。

---

## 四、 外部数据接口与实机迁移指南：使用我自己采集的数据需要改哪些地方？

本节专门针对**“我已经从自己的 6 轴串联机械臂上采集了位置和力矩（或电机电流）数据，该如何接入本项目完成 EDS-RSIH 参数辨识与 ComRSIH 在线补偿？”**提供可直接落地的操作指南。

### 4.1 外部数据接口定义（格式、单位与采样要求）

本项目在 `src/data_generator.py` 中已内置标准外部 CSV 加载函数 `load_csv_trajectory()`，并在 `data/external_csv/vt1_sample_template.csv` 提供了标准表头样板文件。

#### 标准单表 CSV 字段与严格物理单位要求

| 字段类别 | 标准表头列名 | 是否必需 | 维度 | 严格物理单位要求 | 常见实机单位换算与防错提醒 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| 时间戳 | `time` | **必需** | `1` 列 | **秒（$\text{s}$）** | 建议等间隔采样（如 $1\;\text{ms}$ 即 `0.000, 0.001, 0.002, ...`）。若实机导出为毫秒（$\text{ms}$），须先除以 `1000.0`。 |
| 关节角度 | `q1, q2, q3, q4, q5, q6` | **必需** | `6` 列 | **弧度（$\text{rad}$）** | **严禁直接传入角度（$\text{deg}$）！** 若控制器导出为度（$^\circ$），必须先执行 `np.deg2rad()`，且注意实机零位与 MDH 建模零位 $\theta_{i,0}$ 对齐。 |
| 关节驱动力矩 | `tau1, tau2, tau3, tau4, tau5, tau6` | **必需** | `6` 列 | **牛·米（$\text{N}\cdot\text{m}$，关节输出侧）** | 若实机采集的是**电机相电流/交轴电流 $I_{q,i}$（$\text{A}$）**，必须乘以电机转矩常数 $K_{t,i}$（$\text{N}\cdot\text{m/A}$）和**减速机传动比 $N_{\text{gear}, i}$** 换算到关节侧：$\tau_i = K_{t,i} N_{\text{gear}, i} I_{q,i}$！ |
| 关节角速度 | `dq1, dq2, dq3, dq4, dq5, dq6` | 可选 | `6` 列 | **弧度每秒（$\text{rad/s}$）** | 若 CSV 中**不提供**该列，`load_csv_trajectory()` 会根据 `is_training` 标志自动用频域傅里叶求导（训练集）或中心差分（验证集）生成！若自行提供，注意将电机转速 `rpm` 除以减速比并乘以 $\frac{2\pi}{60}$。 |
| 关节角加速度 | `ddq1, ddq2, ddq3, ddq4, ddq5, ddq6` | 可选 | `6` 列 | **弧度每二次方秒（$\text{rad/s}^2$）** | 同上，通常实机无直接角加速度传感器，**推荐省略该列**交由本项目的频域解析求导或中心差分自动重构。 |
| 机器人 MDH 几何长度 | 代码 `mdh_table` 中的 `a_{i-1}, d_i` | 更换机型时配置 | `(6, 4)` | 扭角 **弧度（$\text{rad}$）**；长度 **米（$\text{m}$）** | 机械图纸通常以毫米（$\text{mm}$）标注连杆长度，填入 `mdh_table` 时必须除以 `1000.0` 转为米（例如 `450 mm -> 0.45`）！ |

#### 采样与轨迹规划要求详解
1. **训练集（`is_training=True`）**：
   - 如果使用论文同款**周期性有限傅里叶级数激励轨迹**（如周期 $T_f = 6.0\;\text{s}$，$1\sim 4$ 阶谐波，采样率 $f_s = 1000\;\text{Hz}$），建议每组激励轨迹连续运行 $5 \sim 10$ 个完整周期。先将各周期对齐求均值（调用 `average_cycles()`）存为单周期 CSV（时长恰好等于 $T_f$），再调用 `load_csv_trajectory(csv_path, is_training=True, period_tf=6.0)`，代码会自动滤除所有高于 4 阶基波的编码器噪声并施加 80 Hz 零相位 Butterworth 力矩滤波。
   - **重要提示**：如果您的实机训练轨迹**不是周期傅里叶轨迹**（例如示教器规划的普通点到点多段样条轨迹），切勿对非周期信号做傅里叶投影！此时应在加载后调用 `filter_torques_butterworth()` 对位置和力矩做同截止频率（如 $20 \sim 50\;\text{Hz}$）的零相位 `filtfilt` 低通滤波，再调用 `central_difference_kinematics(q_filt, dt)` 求取无相位延迟的速度与加速度。
2. **验证集与在线补偿测试集（`is_training=False`）**：
   - 直接传入任意单次运行轨迹 CSV：`load_csv_trajectory(csv_path, is_training=False)`。代码会自动保持原始力矩不滤波，并用二阶中心差分重构 `dq_recon, ddq_recon`。

#### 接入自有实机 CSV 完成辨识与在线补偿的最小完整示例
假设您已将实机训练轨迹 `data/external_csv/my_train_1.csv`、`my_train_2.csv` 和验证轨迹 `my_val.csv` 按标准表头放好，可直接新建 `scripts/run_my_robot.py` 运行：

```python
from pathlib import Path
import numpy as np

from src.robot_kinematics import build_hsr_br609_config
from src.regressor_eds_bds import build_base_reduction, compute_eds_regressor
from src.data_generator import load_csv_trajectory
from src.rsih_identifier import rsih_identify
from src.issgpr_compensator import run_comrsih_online
from src.metrics_plotting import evaluate_model_predictions

# 1. 加载机器人配置与任意安装倾角通用的 EDS 约简器
cfg = build_hsr_br609_config()  # 若更换机器人型号，修改此处的 mdh_table 与 rated_torque
red_eds = build_base_reduction(cfg, mode="EDS", selection_strategy="pivoted_within_link")

# 2. 加载实机训练 CSV（周期傅里叶激励轨迹，period_tf 按实机轨迹周期填写）
csv_dir = Path("data/external_csv")
train_files = [csv_dir / "my_train_1.csv", csv_dir / "my_train_2.csv"]
W_list, tau_list = [], []
for f in train_files:
    grp = load_csv_trajectory(f, n_dof=cfg.n_dof, is_training=True, period_tf=6.0)
    W_bar = compute_eds_regressor(cfg, grp.q_recon, grp.dq_recon, grp.ddq_recon)
    W_list.append(red_eds.reduce_regressor(W_bar))
    tau_list.append(grp.tau_used)

W_train = np.concatenate(W_list, axis=0)
tau_train = np.concatenate(tau_list, axis=0)

# 3. 执行 RSIH 鲁棒逆序混合辨识（自动适应任意基座安装角，无需测重力方向！）
rsih_res = rsih_identify(W_train, tau_train, red_eds.link_col_slices, n_subsamples=60)
print("辨识完成！参数维度:", rsih_res.beta_hat.shape, "各关节鲁棒尺度 σ̂_e [Nm]:", rsih_res.sigma_e_joints)

# 4. 在实机验证轨迹上评估机理模型 + ComRSIH (D=60) 在线未建模动力学补偿
val_grp = load_csv_trajectory(csv_dir / "my_val.csv", n_dof=cfg.n_dof, is_training=False)
W_val = red_eds.reduce_regressor(
    compute_eds_regressor(cfg, val_grp.q_recon, val_grp.dq_recon, val_grp.ddq_recon)
)
com_res = run_comrsih_online(
    W_bar_b_seq=W_val,
    q_seq=val_grp.q_recon,
    dq_seq=val_grp.dq_recon,
    ddq_seq=val_grp.ddq_recon,
    tau_meas_seq=val_grp.tau_used,
    beta_rsih=rsih_res.beta_hat,
    sigma_e_joints=rsih_res.sigma_e_joints,
    lambda_factors=7.5,
    num_features=60,
)

print("纯 RSIH 评估:", evaluate_model_predictions(val_grp.tau_used, com_res.tau_model))
print("ComRSIH 补偿后评估:", evaluate_model_predictions(val_grp.tau_used, com_res.tau_compensated))
```

### 4.2 必须修改的文件与参数配置清单

当您将本项目迁移到**另一台型号的串联机械臂**或**自定义采样工况**时，请对照下表检查需修改的配置项：

| 配置类别 | 所在文件路径 | 类 / 函数 / 变量名 | 当前默认值 | 何时需要修改及修改准则 |
| :--- | :--- | :--- | :--- | :--- |
| **机器人改进型 DH 表与自由度** | `src/robot_kinematics.py` | `build_hsr_br609_config()`:<br/>`n_dof`<br/>`mdh_table` | `n_dof = 6`<br/>HSR-BR609 双旋 `(6, 4)` MDH 表 `[alpha_{i-1}, a_{i-1}, d_i, theta_{i,0}]` | **更换机器人型号时必改！** 注意本项目采用 **Craig 改进型 DH（Modified DH）** 约定：变换顺序为 $\operatorname{Rot}_x(\alpha_{i-1})\operatorname{Trans}_x(a_{i-1})\operatorname{Rot}_z(\theta_i)\operatorname{Trans}_z(d_i)$，关节 $i$ 绕第 $i$ 坐标系自身的 $z_i$ 轴旋转。若您的手册给出的是标准 DH（Standard DH），请先转换为 MDH 再填入！ |
| **关节运动限位与额定驱动转矩** | `src/robot_kinematics.py` | `q_min, q_max`<br/>`dq_max, ddq_max`<br/>`rated_torque` | HSR-BR609 限位与关节额定驱动力矩 `[280, 380, 125, 45, 32, 16] Nm` | 更换机型时修改：`q/dq/ddq` 限位用于 `design_fourier_trajectories()` 生成安全激励轨迹；`rated_torque` 用于计算 Case 3 Fig. 8(b) 的相对额定力矩误差百分比（注意填**电机额定转矩 × 减速比**，而非末端法兰静态容许负载力矩）。 |
| **摩擦模型平滑过渡系数** | `src/regressor_eds_bds.py` | `compute_standard_regressor()` 中的 `np.tanh(20.0 * dq_b[:, i])` | `20.0`（论文 Eq. 4 经验值） | 若您的机械臂长期工作在极低速微动区间（$|\dot{q}| < 0.02\;\text{rad/s}$）或库仑摩擦换向非常陡峭，可将该斜率因子从 `20.0` 调高至 `40.0 ~ 60.0`。 |
| **傅里叶激励周期、阶数与采样率** | `src/signal_processing.py` | `design_fourier_trajectories()`<br/>`frequency_domain_reconstruct()`:<br/>`order` / `max_harmonic`<br/>`period_tf`, `dt` | `order = 4`<br/>`period_tf = 6.0` ($\text{s}$)<br/>`dt = 0.001` ($\text{s}$, 即 $1000\;\text{Hz}$) | 必须与实机控制器发送/采集激励轨迹时的周期 $T_f$、最高谐波阶数与采样间隔 $T_s$ 严格一致！大型重载机械臂速度较慢时，通常将 `period_tf` 放宽至 `10.0 ~ 15.0 s`，`order` 设为 `4` 或 `5`。 |
| **训练集力矩低通滤波截止频率** | `src/signal_processing.py`<br/>`src/data_generator.py` | `filter_torques_butterworth()`:<br/>`cutoff_hz`, `fs_hz`, `order` | `cutoff_hz = 80.0` ($\text{Hz}$)<br/>`fs_hz = 1000.0`<br/>`order = 4` | `fs_hz` 必须等于 `1.0 / dt`（且需满足奈奎斯特条件 `cutoff_hz < 0.5 * fs_hz`）。若实机采样率仅为 `100 Hz`（`dt=0.01s`），**必须**将 `cutoff_hz` 调低（例如 `15.0 ~ 25.0 Hz`），否则 `scipy.signal.butter` 会报频率越界错误！ |
| **RSIH 根部混合联立关节数与 SVD 秩阈值** | `src/rsih_identifier.py` | `rsih_identify()`:<br/>`hybrid_root_joints`<br/>`svd_tol`<br/>`n_subsamples` | `hybrid_root_joints = 2`<br/>`svd_tol = 1e-8`<br/>`n_subsamples = 35 ~ 80` | 6 轴/7 轴串联臂保持 `hybrid_root_joints = 2`（联立第 1, 2 关节）即可；若训练数据疑似存在重度脉冲异常值污染，建议将 `n_subsamples` 设为 `60 ~ 100` 以确保 Fast-S 抽中纯净子集。 |
| **LMI-Full 物理包络参数** | `src/baselines.py` | `lmi_full_identify()`:<br/>`total_mass_nominal`<br/>`total_mass_rel_tol`<br/>`max_com_radius`<br/>`max_friction_bound` | `total_mass_nominal = 48.0` ($\text{kg}$)<br/>`total_mass_rel_tol = 0.25`<br/>`max_com_radius = 0.60` ($\text{m}$)<br/>`max_friction_bound = 120.0` | **更换机型跑 LMI-Full 对照实验时必改！** 若您测试的是重达 $200\;\text{kg}$ 的大负载机器人而未修改 `total_mass_nominal=48.0`，`LMI-Full` 会因为总质量上限 $60\;\text{kg}$ 过低而报不可行或严重欠拟合！ |
| **ComRSIH 在线补偿特征数、限幅系数与 ARD 尺度** | `src/issgpr_compensator.py` | `run_comrsih_online()`:<br/>`lambda_factors`<br/>`num_features`<br/>`build_joint_ard_length_scales()` | `lambda_factors = 7.5`<br/>`num_features = 60` ($D=60$) | `lambda_factors` 支持传入标量或长度为 `n_dof` 的数组 $[\lambda_1, \dots, \lambda_n]$：若某关节静摩擦尖峰特别大（达 $10\,\hat{\sigma}_e^i$）且希望全额补偿，可将对应 $\lambda_i$ 调大至 `10.0 ~ 12.0`；若现场振动干扰剧烈追求极致稳健，可收紧至 `3.0 ~ 5.0`。 |

### 4.3 运行与验证完整操作步骤

> **环境要求提醒**：本项目严格在工作空间现有的 **`py311`** conda 环境中测试通过（解释器路径 `D:\Softwares\anaconda3\envs\py311\python.exe`，已配备 `numpy`、`scipy`、`matplotlib`、`cvxpy` + `CLARABEL`/`SCS` 求解器）。请勿改动其他无关环境。

#### 第一步：进入项目目录并运行全套单元测试（验证数学核心与环境）
在 Windows PowerShell 中执行：

```powershell
cd "D:\Users\HJ\Documents\my_workspace\Dynamic Identification\Huang_2022_Robust_EDS"

# 运行全部 11 项单元测试（约 2.7 秒完成，验证 EDS 任意重力等价性、秩亏核空间递推、MM 抗差与 Rank-1 Cholesky 更新）
D:\Softwares\anaconda3\envs\py311\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

#### 第二步：生成或更新基准数据集与外部 CSV 样板
```powershell
D:\Softwares\anaconda3\envs\py311\python.exe -u scripts/generate_datasets.py
```
运行后检查 `data/synthetic/` 下是否生成 `horizontal_suite.npz`、`tilted_suite.npz`，以及 `data/external_csv/` 下是否生成 `vt1_sample_template.csv`。

#### 第三步：按需单独运行某一实验工况，或一键执行全流程复现
```powershell
# 单独运行 Case 2（倾斜基座免重力标定对比，约 5 秒完成，最适合快速验证 EDS 建模）
D:\Softwares\anaconda3\envs\py311\python.exe -u scripts/run_case2_tilted.py

# 单独运行 Case 3（40x/200x 粗大异常值鲁棒性测试，约 10 秒完成）
D:\Softwares\anaconda3\envs\py311\python.exe -u scripts/run_case3_robustness.py

# 单独运行 Case 4（ComRSIH 在线未建模补偿、单步耗时与抗扰限幅测试）
D:\Softwares\anaconda3\envs\py311\python.exe -u scripts/run_case4_compensation.py

# 或运行一键总控脚本（完整串行执行单元测试 + 数据准备 + Case 1 ~ Case 4）
D:\Softwares\anaconda3\envs\py311\python.exe -u scripts/run_all.py
```

#### 第四步：去 `results/` 检查哪些图表和指标来判断辨识与补偿是否成功？
完成运行后，打开 `results/REPRODUCTION_REPORT.md` 或按以下 4 个核心准则逐项验收：

1. **检查基础动力学拟合优度（`tables/case1_table2_vt4_metrics.csv` & `figures/case1_fig4_vt4_torques.png`）**：
   - 各关节决定系数 $R^2$ 均应高于 `0.90`（大关节及整体 `Model` 的 $R^2$ 应达到 **`0.97 ~ 0.995`**），红色 `RSIH` 预测曲线应精准穿过绿色未滤波实测力矩高频脉动带的中心线。若某关节预测曲线与实测力矩呈镜像反相，说明该关节实机电机旋转正方向或力矩符号与 MDH $z_i$ 轴定义相反（将该关节的 `q_i` 与 `tau_i` 同时取反即可修正）。
2. **检查任意安装倾角免标定自适应能力（`figures/case2_fig7_joint1_tilted.png` & `tables/case2_table4_joint1_rmse.csv`）**：
   - 在倾斜安装且第 1 关节匀速旋转时，未标定 BDS 模型（$W_{b1}$）只能画出一条水平直线（仅含摩擦力矩），而无需传入任何倾角信息的 **EDS-RSIH** 红色曲线应完整贴合随 $q_1$ 变化的重力正弦波形。
3. **检查抗粗大异常值能力与鲁棒尺度合理性（`figures/case3_fig8_robustness.png` & 终端打印的 `sigma_hat_e`）**：
   - 在 40x/200x 异常值测试中，Fig. 8(b) 的 6 根红色 `RSIH` 相对误差柱应全部低于 **`5%` 红色虚线阈值**。同时观察终端输出的各关节鲁棒残差尺度 `sigma_hat_e`：它应当反映干净数据下的正常建模+噪声底（如手腕小关节 `0.1 ~ 0.5 Nm`、基座大关节 `1.5 ~ 3.5 Nm`），而绝不会被异常值拉高到几十 Nm。
4. **检查在线补偿精度、硬实时耗时与防失控包络（`figures/case4_fig9_comrsih_joint1.png`, `case4_fig10_learning_and_antidisturbance.png` & `tables/case4_table5_residual_means_and_timing.csv`）**：
   - **Fig. 9**：在启动/换向（$\dot{q} \approx 0$）局部放大窗口内，紫红色虚线 `ComRSIH` 应迅速跟上静摩擦台阶，且 Table V 中主承重关节的残差均值较纯 `RSIH` 下降接近一个数量级（趋近 `0 Nm`）；
   - **Table V 耗时列**：`ComRSIH (D=60)` 的 `Step_Time_us` 应控制在 **`< 1000 µs`（`< 1 ms`）** 量级；
   - **Fig. 10(b)**：在异常扰动脉冲处，无约束 `D200` 蓝色曲线大幅越界尖峰失控，而红色 `ComRSIH` 曲线必须**严丝合缝地被卡在橙色虚线阈值包络 $\tau_{\text{model}} \pm \lambda_i \hat{\sigma}_e^i$ 内部**！

---

## 五、 常见问题排查（FAQ）

### Q1：用我自己的实机 CSV 训练数据运行 `load_csv_trajectory(..., is_training=True)` 时，重构出的速度/加速度在轨迹首尾剧烈跳变，导致辨识误差极大怎么办？
- **根本原因**：**非周期轨迹误用了周期傅里叶频域滤波！** `frequency_domain_reconstruct()` 的数学前提是采集的轨迹本身是由基频 $\omega_f = 2\pi / T_f$ 的 $1 \sim 4$ 阶正余弦谐波生成的**严格周期运动**（满足 $q(0) = q(T_f), \dot{q}(0) = \dot{q}(T_f)$），且传入的时间长度恰好包含整数个周期 $T_f$。如果您采集的是一段起点和终点位置/速度不相等的普通点到点（PTP）非周期轨迹，强行投影到周期傅里叶基上会产生严重的吉布斯（Gibbs）端点振铃效应！
- **解决方法**：
  1. **若采用傅里叶激励轨迹**：确保传入 `period_tf` 与实机激励周期完全一致，且截取整周期样本（例如 $T_f=6\;\text{s}, \Delta t=1\;\text{ms}$ 对应 `6000` 或含端点 `6001` 行，代码内部已自动按 `N_period = int(round(period_tf / dt))` 截取整周期做正交内积消除首尾重复点偏差）；
  2. **若实机只能跑非周期轨迹**：加载时先对关节角 `q` 和力矩 `tau` 使用**相同截止频率**（如 `30 Hz`）的 `filter_torques_butterworth()` 做零相位低通滤波，再调用 `central_difference_kinematics(q_filtered, dt)` 计算速度与加速度，构造 `ProcessedTrajectoryGroup` 送入 `rsih_identify()`。

### Q2：我将 `mdh_table` 换成了另一台 6 轴机械臂（如 PUMA 560、UR5 或 KUKA），为什么 `build_base_reduction()` 算出的 EDS 基参数个数不是 83（例如变成了 82 或 84）？会影响后续代码吗？
- **完全正常，且代码 100% 自动适配，无需修改任何后续代码！**
- **物理原因**：最小可辨识参数集（BDS 与 EDS）的维数取决于机械臂相邻关节轴之间的几何平行/正交关系（即扭角 $\alpha_{i-1}$ 与偏距 $a_{i-1}, d_i$ 是否为零）：
  - 标准正交球腕 6R 机械臂（如 PUMA / ABB：$J_2 \parallel J_3$，$\alpha_1 = -\pi/2$）的水平 BDS 为 **52 维**、倾斜 BDS 为 **54 维**、EDS 为 **84 维**；
  - 连续三平行轴机械臂（如 UR5：$J_2 \parallel J_3 \parallel J_4$，$\alpha_1 = -\pi/2, \alpha_2 = \alpha_3 = 0$）的水平 BDS 为 **52 维**、倾斜 BDS 为 **54 维**、EDS 为 **82 维**；
  - 华数 HSR-BR609 双旋机械臂（斜置肩轴 $\alpha_1 = -\pi/4$ + 平行偏置臂 $\alpha_2 = \alpha_3 = 0$）恰好为 **53 / 55 / 83 维**。
- `build_base_reduction()` 通过数值秩自动探测真实满秩维数 `n_base` 并动态生成各子系统切片 `link_col_slices`，`rsih_identify()` 与 `lmi_full_identify()` 均按动态切片运行，没有任何写死 `83` 或 `53` 的硬编码。

### Q3：为什么在验证集上预测出的力矩曲线抖动比我预想的大（甚至超过了实测力矩本身的噪声）？
- **根本原因**：**验证集编码器量化噪声经二阶中心差分被放大了 $1 / T_s^2$ 倍！** 论文第 970 页专门总结了这一物理现象（Reason 1: *"distortion of joint velocity and acceleration, especially joint acceleration"*）。在采样间隔 $T_s = 1\;\text{ms}$ 下，二阶中心差分 $\ddot{q}(k) = \frac{q(k+1) - 2q(k) + q(k-1)}{T_s^2}$ 的噪声标准差放大倍数为 $\frac{\sqrt{6}}{T_s^2} \approx 2.45 \times 10^6$！如果您的实机编码器分辨率较低（例如仅 16~17 位且未折算减速比，$\sigma_q \sim 10^{-5}\;\text{rad}$），直接按 $1\;\text{ms}$ 中心差分会产生高达 $25\;\text{rad/s}^2$ 的伪角加速度白噪声，乘以大臂惯量 $M_{22} \approx 15\;\text{kg}\cdot\text{m}^2$ 就会在预测力矩上叠加上百 Nm 的虚假毛刺！
- **工程解决建议**：
  1. 若用于**离线模型精度验证**且实机编码器位数较低，可在调用 `central_difference_kinematics()` 之前，先对验证集位置 `q` 施加一个高频段（如 `80 ~ 100 Hz`）零相位 Butterworth 预滤波，滤除编码器最低有效位（LSB）量化台阶；
  2. 若用于**实机在线前馈控制**（如论文 Section V Eq. 42 所述），直接将轨迹规划器生成的**解析光滑期望运动 $(\boldsymbol{q}_c(k), \dot{\boldsymbol{q}}_c(k), \ddot{\boldsymbol{q}}_c(k))$** 作为 `W_bar_b` 与 `ComRSIH` 的输入，即可从源头上彻底消除差分噪声！

### Q4：运行 `LMI-Full` 时偶发 `UserWarning: Solution may be inaccurate` 或返回 `feasible=False` 是什么原因？该如何处理？
- **分两种情况判断**：
  1. **在 Case 3（含 40x/200x 粗大异常值）或 `total_mass_nominal` 配置错误时返回 `feasible=False`**：这是**预期内的正确物理拒绝现象**（论文 Section VI.C 明确报告了 20 组异常值数据集在 CVX SeDuMi/SDPT3 下全部不可行）。因为极端异常力矩迫使最小二乘解冲撞摩擦上界 `max_friction_bound` 或质量包络约束。
  2. **在干净数据上出现 `CLARABEL` 精度警告**：通常是因为激励轨迹未充分激励某些弱耦合腕部惯量，导致标准参数空间 $\boldsymbol{\sigma} \in \mathbb{R}^{78}$ 中不可辨识零空间方向趋于平坦。可检查 `src/baselines.py` 中 `lmi_full_identify()` 的 `total_mass_nominal` 是否与您机器人的真实总质量匹配，或将目标函数中的零空间微正则项系数从 `1e-9` 微调至 `1e-7`，即可消除锥规划病态警告而几乎不影响基参数 $\boldsymbol{\beta}$ 的精度。

### Q5：在线部署 `ComRSIH` 时，如何针对具体机器人工况整定特征数 $D$、噪声超参数 $\sigma_f, \sigma_n$ 与限幅系数 $\lambda_i$？
- **工程整定三步法**：
  1. **先定稀疏谱特征数 $D$（平衡实时周期与拟合自由度）**：I-SSGPR 单步 Rank-1 Cholesky 更新复杂度为 $\mathcal{O}((2D)^2)$。在 Python/NumPy 下 $D=60$ 单关节耗时约 $0.8\;\text{ms}$；若移植至 C++（Eigen 库，如论文 Remark 4 在华数控制器中的部署），$D=60$ 全 6 轴总耗时低于 $857\;\mu\text{s}$，完美装入 $1\;\text{ms}$ EtherCAT 伺服周期。一般无需超过 $D=80$。
  2. **再定核幅值 $\sigma_f$、观测噪声 $\sigma_n$ 与 ARD 长度尺度 $\boldsymbol{\ell}$**：本项目在 `run_comrsih_online()` 中已实现基于 RSIH 鲁棒尺度 $\hat{\sigma}_e^i$ 的自适应初始化（$\sigma_f = 3.5\,\hat{\sigma}_e^i, \sigma_n = 0.85\,\hat{\sigma}_e^i$）。若发现补偿曲线跟随实测高频噪声抖动（过拟合），可增大 $\sigma_n$（如 $1.5\,\hat{\sigma}_e^i$）；若发现低速换向处的静摩擦尖峰补偿幅度不足（欠拟合），可将 `build_joint_ard_length_scales()` 中当前关节的速度尺度 `ell_dq[joint_idx]` 从 `0.22` 进一步缩小至 `0.10 ~ 0.15 rad/s`。
  3. **最后定限幅安全系数 $\lambda_i$**：观察正常无故障工况下纯机理模型残差 $\Delta\tau^i = \tau^i - \tau_{\text{model}}^i$ 的最大确定性偏差（通常出现在静摩擦启动瞬间，约为 $5\,\hat{\sigma}_e^i \sim 9\,\hat{\sigma}_e^i$）。将 $\lambda_i$ 设为略大于正常静摩擦峰值与 $\hat{\sigma}_e^i$ 的比值（如默认 `7.5`），即可做到**“正常未建模摩擦全额放行补偿，突发通信/碰撞异常尖峰瞬时硬截断保护”**。
