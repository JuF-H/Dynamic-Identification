# 工业机器人高精度动力学参数辨识与力矩预测工程指南（Han et al., 2020 复现项目）

> **适用范围**：本文档面向实际工程使用、算法二次开发以及**真实机器人实测数据迁移**。文档中涉及的所有目录、文件名、类名、函数签名与配置项均与当前工作空间 `Han_2020_Dynamic_ID/` 中的 Python 实现 100% 严格对应。  
> **配套数学推导文档**：若需查阅逐公式的论文数学符号对齐，请参见同目录下的 [REPRODUCTION_PLAN.md](./REPRODUCTION_PLAN.md)。

---

## 一、 论文核心架构与原理解析

### 1.1 为什么传统的机器人动力学辨识在实机上往往“算不准”？

工业机器人动力学辨识的本质，是通过让机器人跑一段运动轨迹，采集各关节的角度 $q$ 和驱动力矩 $\tau$，利用逆动力学线性回归方程 $\boldsymbol{\tau} = \mathbf{Y}(\mathbf{q}, \dot{\mathbf{q}}, \ddot{\mathbf{q}}) \cdot \boldsymbol{\pi}$ 反推出机器人的质量、质心、转动惯量和关节摩擦系数（统称最小参数集 $\boldsymbol{\pi}$）。

传统的最小二乘法（LS）或普通加权最小二乘法（WLS）在实际工业机器人（尤其是带谐波减速器/RV 减速器的六轴机械臂）上会遇到 **四大痛点**：

1. **不同关节噪声量级悬殊且相互耦合**：大关节（1～2 轴）力矩高达上百 $\text{N}\cdot\text{m}$，噪声标准差达数个 $\text{N}\cdot\text{m}$；腕部小关节（5～6 轴）力矩仅几 $\text{N}\cdot\text{m}$，噪声极小，且多轴耦合运动使各轴力矩误差存在相关性。普通最小二乘会被大关节误差完全主导，导致小关节参数失真。
2. **异常值（Outliers）严重污染估计结果**：机器人在**速度过零点（换向瞬间）**会出现预滑动静摩擦跳变/迟滞（Stribeck 效应与静动摩擦切换），在高速运动中还会偶发结构谐振或电流毛刺。传统最小二乘对异常值的平方惩罚极度敏感，少量异常点就会把整套惯性参数“拉偏”。
3. **无约束求解会算出“违背物理常识”的参数**：在噪声和欠激励影响下，算出来的某个连杆质量可能是负数、转子惯量可能为负，或者转动惯量张量不满足正定性与三角不等式（即 $I_{xx} + I_{yy} \le I_{zz}$）。一旦把这种物理不可行的模型用于前馈控制或碰撞检测观测器，极易引发控制系统发散。
4. **减速器粘滞摩擦并非线性**：传统模型假设粘滞摩擦力与角速度成正比（$Fv_j \dot{q}_j$），但谐波/RV 减速器润滑脂具有明显的剪切稀化非牛顿流体特性，真实摩擦力与速度呈**幂次非线性关系**（$Fv_j |\dot{q}_j|^{\alpha_j}\operatorname{sign}(\dot{q}_j)$，指数 $\alpha_j$ 通常在 $0.35 \sim 0.88$ 之间）。若强行用线性摩擦拟合，未建模的摩擦非线性就会“串扰”进连杆惯性参数的估计中。
5. **激励轨迹设计忽略了传感器噪声差异**：传统轨迹优化只最小化回归矩阵 $\mathbb{Y}$ 的条件数，忽略了实际辨识使用的是按噪声协方差加权后的矩阵 $\mathbb{Y}^*$。

### 1.2 Han et al. (2020) 的整体解决思路

论文提出了一套**“含噪声先验的轨迹优化 + 零相移预处理 + 三层嵌套迭代（WLS + IRLS + LMI 物理约束 + 非线性摩擦解耦）”**的一体化框架，把上述五个痛点一次性闭环解决：

- **前端（激励与采集）**：在优化 0.1 / 0.2 / 0.4 Hz 正弦叠加激励轨迹时，不仅按物理量纲（惯量类 $\mathbb{Y}_i$、重力一阶矩类 $\mathbb{Y}_g$、摩擦类 $\mathbb{Y}_f$）拆分约束子矩阵条件数，还直接引入关节噪声协方差先验 $\boldsymbol{\Omega}_0$ 优化白化后的观测矩阵 $\mathbb{Y}^*$；采集到的 1 kHz 位置信号通过 **6 Hz 四阶双向零相位 Butterworth 滤波**与**二阶中心差分**提取无相位滞后的角速度与角加速度。
- **后端（三层嵌套迭代求解器）**：不把非线性指数 $\boldsymbol{\alpha}$ 与惯性参数混在一起做大规模非凸优化（那样既慢又无法保证全局收敛），而是**拆分为各司其职的三层循环**：
  - **内层循环 $L_1$（噪声协方差白化 + LMI 物理可行性约束）**：固定当前摩擦指数 $\boldsymbol{\alpha}$ 和样本权重 $\mathbf{W}$，迭代估计 $6\times 6$ 关节间稠密噪声协方差矩阵 $\boldsymbol{\Omega}$，用 $\boldsymbol{\Omega}^{-1/2}$ 对多关节方程做白化归一化（平衡大小关节权重），并在半定规划（SDP）中强制每个连杆的 $4\times 4$ 伪惯量矩阵正定（LMI 约束），保证解 100% 物理可行。
  - **中层循环 $L_2$（IRLS 迭代重加权剔除异常值）**：利用 $L_1$ 收敛后的归一化残差 $\mathbb{R}^{\#}$，通过阈值为 $3.0$ 的 **T 类硬下降权重函数**（超过 $3\sigma$ 直接置权重为 $0$，且通过 $\min(W_{\text{old}}, \Psi(\mathbb{R}^{\#}))$ 保证权重单调不增），自动把换向零速区的摩擦失配点和突发振动毛刺点剥离出去，只留干净的高信噪比“内点”参与回归。
  - **外层循环 $L_3$（非线性摩擦指数 $\boldsymbol{\alpha}$ 解耦更新）**：固定 $L_2$ 算出的高精度惯性基参数 $\hat{\boldsymbol{\pi}}_b$，从实测总力矩中减去纯刚体惯性/重力力矩，剥离出纯净的关节摩擦力矩观测值 $\mathbb{F}_{\text{est}}$；再用信赖域内点法单独拟合每个关节的幂次指数 $\alpha_j$，然后用新 $\boldsymbol{\alpha}$ 重构回归矩阵 $\mathbb{Y}(\boldsymbol{\alpha})$ 进入下一轮，直至 $\boldsymbol{\alpha}$ 收敛。

### 1.3 全链路数据流向与三层嵌套架构图

```mermaid
flowchart TD
    subgraph Stage1["阶段一：激励轨迹优化 (trajectory_opt.py)"]
        A1["先验噪声协方差 Omega_0<br/>与关节限位 q/dq/ddq_max"] --> A2["序贯优化 0.1/0.2/0.4 Hz 傅里叶参数 beta<br/>最小化 Criterion 3: 10*cond(Y*) + 5*cond(Y*_i) + cond(Y*_g) + cond(Y*_f)"]
        A2 --> A3["输出 5 段辨识轨迹 & 4 段验证轨迹"]
    end

    subgraph Stage2["阶段二：数据采集与信号预处理 (signal_processing.py)"]
        A3 --> B1["1 kHz 原始采样数据<br/>关节角 q_raw, 电机电流 current / 力矩 tau_raw"]
        B1 --> B2["6 Hz 四阶零相位 Butterworth 滤波 (filtfilt)<br/>+ 二阶中心差分求导 dq, ddq"]
        B2 --> B3["电流×增益×减速比换算力矩<br/>+ 10 倍降采样至 100 Hz (M=5000 点)"]
    end

    subgraph Stage3["阶段三：三层嵌套迭代辨识 (iterative_identifier.py)"]
        B3 --> C0["预计算与 alpha 无关的惯性回归子块 Y_inertial (M, 6, 40)<br/>初始化摩擦指数 alpha = [1,1,1,1,1,1]^T"]
        C0 --> L3_Start["【外层 L3 开始】重置样本权重 W = 1_(6M×1)<br/>拼接当前摩擦子块得到 Y(alpha) (6M×58)"]
        
        L3_Start --> L2_Start["【中层 L2 开始】重置通道协方差 Omega = I_6"]
        
        L2_Start --> L1_Step["【内层 L1】用 Omega^(-1/2) 白化得到 Y*, T*<br/>乘以样本权重 W 得到 Y#, T#"]
        L1_Step --> Solver{"求解模式?"}
        Solver -- "Method 1/2/3 (解析解)" --> LS["Cholesky 正规方程求解 Eq.(24)"]
        Solver -- "Method 4 (物理约束)" --> SDP["CVXPY 半定规划求解 LMI 约束 Eq.(23)"]
        LS --> L1_Update["计算加权归一化残差 R#, E#<br/>更新协方差 Omega_new = Omega^(1/2) E# E#^T Omega^(1/2) / (m-p)"]
        SDP --> L1_Update
        L1_Update --> L1_Check{"max|Omega_new - Omega_old| <= 1e-7 ?"}
        L1_Check -- "否 (继续 L1)" --> L1_Step
        
        L1_Check -- "是 (L1 收敛)" --> L2_Update["【中层 L2】按 T类(阈值3.0) 或 Huber(1.345) 计算权重<br/>单调更新 W_new = min(W_old, Psi(R#))"]
        L2_Update --> L2_Check{"max|W_new - W_old| <= 1e-5 ?"}
        L2_Check -- "否 (继续 L2)" --> L2_Start
        
        L2_Check -- "是 (L2 收敛)" --> L3_Fric["【外层 L3】剥离刚体动力学力矩: F_est = T - Y*[pi_b; 0]<br/>如果是 Method 1 (线性摩擦) 则直接结束"]
        L3_Fric --> L3_Opt["信赖域内点法 (trust-constr) 拟合各关节非线性摩擦 Eq.(31)<br/>仅提取更新后的指数 alpha_new"]
        L3_Opt --> L3_Check{"max|alpha_new - alpha_old| <= 1e-3 ?"}
        L3_Check -- "否 (继续 L3)" --> L3_Start
        L3_Check -- "是 (用最终 alpha 重跑一轮 L2/L1 定型)" --> BPFC_Check{"开启末轮 BPFC 加速?"}
        BPFC_Check -- "是 (Method 2 + BPFC)" --> BPFC["执行 1 次马氏距离 LMI 物理可行性投影"]
        BPFC_Check -- "否" --> Out["输出最终辨识结果 IdentificationResult<br/>(pi, sigma_pi, alpha, Omega, W, pi_s)"]
        BPFC --> Out
    end

    subgraph Stage4["阶段四：残差检验与交叉验证 (residual_analysis.py)"]
        Out --> D1["正态概率图 Q-Q / 自相关图 ACF / 残差-响应线性度检验<br/>全速度段与剔除低速段 (|dq|>0.05 rad/s) 力矩预测 RMS 评估"]
    end
```

---

## 二、 复现项目的代码架构

### 2.1 完整项目目录树

```text
Han_2020_Dynamic_ID/
├── docs/
│   ├── Han_2020_Dynamic_Model_Identification.pdf   # 原论文 PDF 文献归档
│   ├── REPRODUCTION_PLAN.md                        # 论文公式对齐与复现设计方案
│   └── PROJECT_GUIDE.md                            # 项目架构解析与实机数据迁移指南（本文档）
├── src/
│   ├── __init__.py                                 # Python 包初始化标识
│   ├── kinematics_dh.py                            # 机器人 MDH 运动学参数配置类与空间速度/加速度前向递推
│   ├── dynamics_regressor.py                       # 标准惯性回归矩阵 W_s、最小参数映射矩阵 G、最小回归矩阵 Y 与物理可行性校验
│   ├── trajectory_opt.py                           # 三频傅里叶激励轨迹参数化、子回归矩阵条件数指标与多起点 SLSQP 优化
│   ├── signal_processing.py                        # 6 Hz 四阶零相位 Butterworth 滤波、二阶中心差分、降采样与电流-力矩换算
│   ├── weight_functions.py                         # T 类硬下降权重函数、Huber 权重函数及单调不增更新算子
│   ├── friction_model.py                           # 摩擦力矩剥离估计与基于信赖域内点法 (trust-constr) 的幂次指数 alpha 拟合
│   ├── lmi_sdp_solver.py                           # 基于 CVXPY 的参数化半定规划 (SDP) 物理可行性求解器与 BPFC 修正器
│   ├── iterative_identifier.py                     # L1-L2-L3 三层嵌套迭代辨识主引擎（统一支持 Method 1~4 与 Method 2+BPFC）
│   ├── residual_analysis.py                        # 力矩预测、全速度/非低速 RMS 统计、正态概率图 (Q-Q) 与自相关 (ACF) 计算
│   └── dataset_io.py                               # 高保真合成数据闭环仿真器与外部 1 kHz / 100 Hz 标准 CSV 加载接口
├── scripts/
│   ├── generate_dataset.py                         # 步骤1入口：运行 Criterion 1~3 轨迹优化，生成合成训练/验证集及 1 kHz 模板 CSV
│   ├── run_identification.py                       # 步骤2入口：运行 Method 1~4 及 Method 2+BPFC 辨识，导出缓存与 Table IV~IX 表格
│   └── evaluate_and_plot.py                        # 步骤3入口：生成对标论文 Fig. 2~15 的 10 张诊断图与 EXPERIMENTAL_SUMMARY.md
├── data/
│   ├── synthetic/
│   │   ├── ground_truth.json                       # 物理一致的 66 维标准参数真值、58 维基参数真值、alpha 真值与噪声协方差真值
│   │   ├── optimized_trajectories.json             # Criterion 1/2/3 优化出的傅里叶轨迹系数矩阵 beta
│   │   ├── train_criterion3_5000pts.csv            # 辨识训练集（5 段 10s 轨迹，100 Hz 共 5000 点，对应 30000×58 观测矩阵）
│   │   └── val_criterion2_4000pts.csv              # 交叉验证集（4 段 10s 轨迹，100 Hz 共 4000 点，对应 24000×58 观测矩阵）
│   └── external_csv_template/
│       ├── README_CSV_FORMAT.md                    # 外部实机 CSV 数据列名规范简明说明
│       └── sample_raw_1khz.csv                     # 1 kHz 原始位置编码器 + 电机电流标准 CSV 示例文件（10000 行）
├── results/
│   ├── EXPERIMENTAL_SUMMARY.md                     # 自动汇总生成的完整实验定量对比报告
│   ├── identification_cache.pkl                    # 各方法辨识结果对象 IdentificationResult 的序列化缓存
│   ├── figures/                                    # 自动生成的 10 张高分辨率 PNG 诊断与对比图（fig02 ~ fig15 + summary）
│   └── tables/                                     # 自动导出的 6 张标准 CSV 结果数据表（table02, 04, 05, 06, 07, 08, 09）
└── tests/
    ├── test_regressor_and_G.py                     # 校验 G 矩阵双射可逆性、不可辨识零空间 W_s*G_inv_d==0 及力矩恒等式
    ├── test_signal_and_traj.py                     # 校验轨迹初速度为 0 约束、运动学边界约束及 6 Hz 零相位滤波导数精度
    ├── test_weights_and_loops.py                   # 校验权重单调不增性、内点法摩擦参数恢复精度及三层循环端到端收敛
    └── test_lmi_feasibility.py                     # 校验 BPFC 与直接求解 Eq.(23) 的数学等价性及 1 kHz 原始 CSV 加载闭环
```

### 2.2 核心模块、脚本、数据与测试文件职责一览表

#### （1）`src/` 核心算法层

| 文件路径 | 核心类 / 函数 | 主要输入 | 主要输出 | 模块职责说明 |
| :--- | :--- | :--- | :--- | :--- |
| `src/kinematics_dh.py` | `FoxbotSpecification`, `FOXBOT_SPEC`, `mdh_transform_batch()`, `forward_kinematics_kinematic_state()` | `q, dq, ddq` `(M, 6)` 及机器人配置 `spec` | 各连杆旋转矩阵 `R_prev_curr`、平移向量 `p_prev_curr`、角速度 `omega`、角加速度 `domega`、含重力的线加速度 `dv` | 封装机器人改进 DH 参数、电机增益/减速比、重力矢量与关节限位；批量向量化执行前向牛顿-欧拉运动学递推 |
| `src/dynamics_regressor.py` | `build_bijective_mapping_G()`, `compute_standard_inertial_regressor()`, `compute_friction_regressor()`, `compute_minimal_regressor()`, `check_physical_feasibility_standard()` | `q, dq, ddq` `(M, 6)`，摩擦指数 `alpha` `(6,)`，或标准参数 `pi_s` `(66,)` | 映射矩阵 `G, G_inv` `(66, 66)`；标准回归矩阵 `W_s` `(M, 6, 66)`；最小回归矩阵 `Y` `(M, 6, 58)`；LMI 特征值可行性字典 | 构建标准参数与最小基参数间的双射映射 $\mathbf{G}$；精确计算刚体+转子惯量+幂次摩擦回归矩阵；检验 $4\times 4$ 伪惯量矩阵正定性 |
| `src/trajectory_opt.py` | `evaluate_fourier_trajectory()`, `compute_trajectory_condition_metrics()`, `sample_feasible_random_beta()`, `optimize_sequential_trajectories()` | 优化准则 `criterion` (`1`/`2`/`3`)、轨迹段数 `n_motions`、先验噪声协方差 `omega_0` `(6, 6)` | 优化后的傅里叶系数 `betas` `(K, 42)`、各轮次子回归矩阵条件数历史 `history_metrics` | 实现 0.1/0.2/0.4 Hz 激励轨迹参数化；用消元法精确满足零初速等式约束，利用增量 Gram 矩阵加速 SLSQP 多起点条件数优化 |
| `src/signal_processing.py` | `motor_to_joint_torque()`, `zero_phase_butterworth_filter()`, `central_difference_derivatives()`, `preprocess_periodic_motion_segment()` | 1 kHz 原始位置 `q_raw_1khz` `(N, 6)`、原始力矩/电流 `tau_raw_1khz`、采样率 `fs_hz`、截止频率 `cutoff_hz` | 降采样并切去边界过渡段后的字典 `{"t", "q", "dq", "ddq", "tau"}` `(M, 6)` | 执行四阶零相位双向 Butterworth 低通滤波、二阶中心差分求导、电机电流至关节力矩换算及 10 倍降采样 |
| `src/weight_functions.py` | `t_class_weight()`, `huber_weight()`, `update_weights_monotonic()` | 旧权重 `w_old` `(6M,)`、归一化残差 `residual_norm` `(6M,)`、权重类型与阈值 | 单调不增更新后的新样本权重 `W_new` `(6M,)` | 实现阈值为 `3.0` 的 T 类硬下降权重与 `H=1.345` 的 Huber 软权重，并执行逐元素 $\min(W_{\text{old}}, \Psi(\mathbb{R}^{\#}))$ 更新 |
| `src/friction_model.py` | `estimate_friction_from_inertial_subtraction()`, `fit_single_joint_nonlinear_friction()`, `update_all_joints_alpha()` | 关节速度 `dq_batch` `(M, 6)`、剥离摩擦力矩 `F_est_batch` `(M, 6)`、上一轮 `alpha_old` 与摩擦初值 `pi_f_current`、内点权重 `W` | 更新后的 6 关节幂次指数 `alpha_new` `(6,)` 及各关节拟合详情 `(alpha, Fc, Fv, B)` | 从实测力矩中减去刚体惯性力矩得到纯摩擦观测值，并调用带解析梯度的 `trust-constr` 内点法更新非线性摩擦指数 $\alpha_j$ |
| `src/lmi_sdp_solver.py` | `PhysicalFeasibilitySDPSolver`（含 `qr_compress()`, `solve()`, `solve_from_qr()`, `solve_bpfc()`） | 加权白化后的 `Y_hash` `(6M, 58)` 与 `T_hash` `(6M,)`（或无约束解 `pi_unconstrained` 与信息因子 `R`） | 包含物理可行解的字典 `{"pi", "pi_b", "pi_f", "pi_d", "pi_s"}` | 通过 Gram/Cholesky 将 $30000\times 58$ 目标无损压缩为 $58\times 58$，利用参数化 CVXPY + CLARABEL/SCS 求解半定规划 LMI 约束及末轮 BPFC 投影 |
| `src/iterative_identifier.py` | `IdentificationConfig`, `IdentificationResult`, `get_preset_config()`, `IterativeDynamicIdentifier.identify()` | 预处理后的 `q, dq, ddq, tau` `(M, 6)` 及配置对象 `IdentificationConfig` | `IdentificationResult`（含 58 维 `pi`、标准差 `sigma_pi`、`alpha`、`omega`、`weights`、`pi_s`、耗时及三层收敛日志） | 串联 $L_1 / L_2 / L_3$ 三层嵌套循环的核心调度器，通过配置开关统一驱动 Method 1～4 及 `Method 2 + BPFC` |
| `src/residual_analysis.py` | `predict_torques_and_residuals()`, `compute_rms_errors()`, `compute_normal_probability_curve()`, `compute_autocorrelation()` | 运动状态、实测力矩及辨识出的 `pi_est, alpha_est, omega_est, weights` | 完整预测力矩、无摩擦预测力矩、全速度段与 `$|\dot{q}|>0.05$` 的 RMS 误差、Q-Q 分位数曲线与 FFT 自相关序列 | 提供模型检验与交叉验证所需的全部残差统计计算 |
| `src/dataset_io.py` | `build_physically_consistent_ground_truth()`, `simulate_motion_dataset()`, `load_csv_dataset()`, `save_dataset_to_csv()` | 轨迹参数 `betas` 或外部 CSV 文件路径 `csv_path`、`is_raw_1khz` 标志 | 统一格式的数据集字典 `{"t", "q", "dq", "ddq", "tau"}` | 构造严格物理可行的仿真真值、模拟 1 kHz 含相关噪声与低速/振动异常值的数据采集，并提供实机 CSV 通用加载器 |

#### （2）`scripts/`、`data/`、`results/` 与 `tests/` 层

| 目录/文件 | 作用与输入输出说明 |
| :--- | :--- |
| `scripts/generate_dataset.py` | **数据生成脚本**：调用 `build_physically_consistent_ground_truth()` 和 `optimize_sequential_trajectories()`，生成 `data/synthetic/` 下的真值 JSON、5000 点训练集 CSV、4000 点验证集 CSV、`data/external_csv_template/sample_raw_1khz.csv` 硬件模板以及 `results/tables/table02_trajectory_optimization.csv` |
| `scripts/run_identification.py` | **辨识实验主脚本**：加载训练与验证 CSV，依次运行 `method_1`、`method_2`、`method_3`、`method_4`、`method_2_bpfc`（以及用于对比重尾效应的阈值 3.5 对照组），输出 `results/identification_cache.pkl` 和 `table04`～`table09` 共 6 张定量对比 CSV 表 |
| `scripts/evaluate_and_plot.py` | **绘图与报告生成脚本**：读取 `identification_cache.pkl` 与 CSV 表，在 `results/figures/` 下绘制复现原论文 Fig. 2、3、8、9、10、11、12、13、14、15 及综合耗时-精度柱状图共 10 张高清图表，并编译生成 `results/EXPERIMENTAL_SUMMARY.md` |
| `tests/test_*.py`（共 4 个文件） | **Pytest 自动化测试套件**：共 10 个单元测试用例，覆盖 $\mathbf{G}$ 双射性、$\mathbf{W}_s \mathbf{G}_{\text{inv}, d} \equiv \mathbf{0}$ 零空间性质、零相位滤波精度、权重单调性、摩擦内点法拟合、BPFC 等价性与 1 kHz CSV 读写闭环 |

### 2.3 代码如何对应论文中的 Method 1～4 与快速修正模式？

在 `src/iterative_identifier.py` 中，所有方法共用同一个 `IterativeDynamicIdentifier` 引擎，仅通过 `get_preset_config(method_key)` 返回的 `IdentificationConfig` 布尔/枚举开关组合实现精确切换：

| 预设标识 `method_key` | 对应方法名称 | `nonlinear_friction` ($L_3$ 循环) | `weight_type` ($L_2$ 权重函数) | `use_lmi_every_step` ($L_1$ 求解器) | `apply_final_bpfc` (末轮修正) | 工程定位与推荐场景 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `"method_1"` | **Method 1** | `False` ($\alpha_j \equiv 1$) | `"t_class"` (阈值 `3.0`) | `False` (Cholesky 解析解) | `False` | 传统线性粘滞摩擦基线，仅跑 1 轮 $L_2$，速度最快（~2s），用于对比展示摩擦非线性失配 |
| `"method_2"` | **Method 2** | `True` (内点法更新 $\alpha_j$) | `"t_class"` (阈值 `3.0`) | `False` (Cholesky 解析解) | `False` | 非线性摩擦 + 硬阈值去异常，力矩预测精度极高，但弱激励惯量参数可能不满足物理正定约束 |
| `"method_3"` | **Method 3** | `True` (内点法更新 $\alpha_j$) | `"huber"` ($H = 1.345$) | `False` (Cholesky 解析解) | `False` | Huber 软权重对照，收敛步数少，但因对低速异常点保留了非零权重，非低速段真实精度略逊于 Method 2 |
| `"method_4"` | **Method 4** | `True` (内点法更新 $\alpha_j$) | `"t_class"` (阈值 `3.0`) | `True` (每步 $L_1$ 解 CVXPY SDP) | `False` | 论文完整形态：每步内循环均强制施加 LMI 物理可行性约束，精度最高且 100% 物理可行，计算量最大 |
| `"method_2_bpfc"` | **Method 2 + BPFC** | `True` (内点法更新 $\alpha_j$) | `"t_class"` (阈值 `3.0`) | `False` (迭代过程用解析解) | `True` (收敛后做 1 次 SDP 投影) | **实机首选工程加速模式**：先用 Method 2 快速迭代至 $\boldsymbol{\alpha}, \mathbf{W}, \boldsymbol{\Omega}$ 收敛，最后仅调用 1 次 `solve_bpfc()` 完成物理可行性修正，兼顾 Method 2 的速度与 Method 4 的物理一致性 |

---

## 三、 关键实现方法与技术细节

### 3.1 改进 DH 参数、最小参数集与双射映射矩阵 $\mathbf{G}$ 的构建

1. **Craig 改进 DH（Modified DH）与空间递推（`src/kinematics_dh.py`）**：
   - 遵循论文 Fig. 6 与 Table I，相邻连杆坐标系变换定义为 ${}^{j-1}_j\mathbf{T}(q_j) = \operatorname{Rot}_x(\alpha_j)\operatorname{Trans}_x(a_j)\operatorname{Rot}_z(q_j + \theta_{\text{offset}, j})\operatorname{Trans}_z(d_j)$（见 `mdh_transform_batch()`）。
   - 在 `forward_kinematics_kinematic_state()` 中，没有使用低效的逐样本 `for` 循环，而是将全部 $M$ 个采样点打包为 `(M, 3, 3)` 张量一次性完成空间角速度 $\boldsymbol{\omega}_j$、角加速度 $\dot{\boldsymbol{\omega}}_j$ 和线加速度 $\dot{\mathbf{v}}_j$ 的前向递推。重力加速度通过在基座坐标系赋予向上的等效线加速度 $-\mathbf{g}_0 = [0, 0, +9.81]^T\ \text{m/s}^2$ 自然融入牛顿-欧拉方程。

2. **标准惯性回归矩阵 $\mathbf{W}_s$ 与双射映射矩阵 $\mathbf{G}$（`src/dynamics_regressor.py`）**：
   - 每个连杆有 11 个标准惯性参数：`[XX, XY, XZ, YY, YZ, ZZ, MX, MY, MZ, M, Ia]`（其中 `XX..ZZ` 是关于**连杆坐标系原点 $O_j$** 的惯性张量分量，`MX..MZ` 是一阶矩 $M_j \mathbf{c}_j$，`M` 是质量，`Ia` 是电机转子与减速器折算到关节侧的等效轴向转动惯量），6 个连杆共计 $66$ 维标准惯性参数 $\boldsymbol{\pi}_s \in \mathbb{R}^{66}$。
   - `compute_standard_inertial_regressor()` 利用线性算子 `_dot_L_operator()` 和反对称叉乘算子 `_skew_batch()` 直接构造每个连杆单位惯性参数对各祖先关节 $Z$ 轴力矩的投影，输出精确的 $\mathbf{W}_s \in \mathbb{R}^{M \times 6 \times 66}$。
   - 由于串联机械臂存在结构运动学耦合（例如连杆 1 绕竖直轴旋转，重力对其不做功且仅 $ZZ_1 + Ia_1$ 可被激励），$\mathbf{W}_s$ 列秩亏，最大线性无关列数为 **40 列**。`build_bijective_mapping_G()` 严格按照论文 Appendix Eq. (35)–(53) 构造前 40 行重组矩阵 $\mathbf{G}_b \in \mathbb{R}^{40 \times 66}$（得到 $\boldsymbol{\pi}_b = \mathbf{G}_b \boldsymbol{\pi}_s$），并挑选 26 个线性无关的互补标准参数（连杆 1 其余 10 个参数 + 连杆 2～6 的 `M`, `MZ`, `YY` 及 `Ia2`）构成后 26 行 $\mathbf{G}_d \in \mathbb{R}^{26 \times 66}$，拼成满秩可逆的 $66 \times 66$ 矩阵 $\mathbf{G} = \begin{bmatrix}\mathbf{G}_b \\ \mathbf{G}_d\end{bmatrix}$。
   - **极其关键的数学性质**：求逆得到 $\mathbf{G}^{-1} = [\mathbf{G}_{\text{inv}, b},\ \mathbf{G}_{\text{inv}, d}]$ 后，必然满足不可辨识子空间零投影恒等式 $\mathbf{W}_s \cdot \mathbf{G}_{\text{inv}, d} \equiv \mathbf{0}$！因此，40 列惯性最小回归矩阵直接由矩阵乘法 $\mathbf{Y}_{\text{inertial}} = \mathbf{W}_s \cdot \mathbf{G}_{\text{inv}, b}$ 精确获得（误差 $< 10^{-12}$，无需手写几百行容易出错的符号回归表达式），再拼上 18 列摩擦回归子块 $\mathbf{Y}_f$ 即得 58 列最小回归矩阵 $\mathbf{Y}$。

3. **CVXPY 半定规划（LMI）的十倍加速技巧（`src/lmi_sdp_solver.py`）**：
   - 在 Method 4 中，内层 $L_1$ 需要求解数百次带 $4\times 4$ 伪惯量矩阵正定约束 $\mathbf{D}_j(\boldsymbol{\pi}_s) \succeq \epsilon \mathbf{I}_4$ 的凸优化问题（Eq. 23）。如果直接把 $30000 \times 58$ 的大矩阵 $\mathbb{Y}^{\#}$ 塞进 CVXPY 目标函数 $\|\mathbb{Y}^{\#}\boldsymbol{\pi} - \mathbb{T}^{\#}\|_2$，每次建模和圆锥标准化耗时极长。
   - `PhysicalFeasibilitySDPSolver.qr_compress()` 利用数值代数恒等式 $\|\mathbb{Y}^{\#}\boldsymbol{\pi} - \mathbb{T}^{\#}\|_2^2 = \|\mathbf{R}\boldsymbol{\pi} - \mathbf{z}\|_2^2 + \text{const}$，先通过 $58\times 58$ Gram 矩阵的 Cholesky 分解（退化时自动回退至薄 QR 分解）将 30000 行压缩为 $58\times 58$ 的上三角因子 $\mathbf{R}$ 与 $58$ 维向量 $\mathbf{z}$，并使用 `cp.Parameter` 参数化复用编译好的锥规划结构，使单次 SDP 求解仅需 **30～45 毫秒**，整套 Method 4（816 次 SDP）不到 40 秒即可跑完。

### 3.2 6 Hz 零相位 Butterworth 滤波与中心差分求导（`src/signal_processing.py`）

实机通常只能通过光电/磁编码器测量关节位置 $q_j[k]$，没有直接的角加速度传感器；若直接对含编码器量化噪声的位置做二阶差分，高频噪声会被放大 $\omega^2$ 倍并彻底淹没真实加速度。

1. **为什么必须用“双向零相位”滤波（`zero_phase_butterworth_filter`）？**
   - 普通单向 IIR 低通滤波器（`lfilter`）会引入随频率变化的**相位滞后（Phase Lag）**。一旦位置信号滞后了几毫秒，求导算出的速度 $\dot{q}$、加速度 $\ddot{q}$ 与同一时刻采集的电流/力矩 $\tau$ 在时间轴上就错位了（尤其在换向过零点会产生严重的系统性伪残差）。
   - 代码调用 `scipy.signal.butter(order=4, wn=cutoff_hz/(0.5*fs_hz), btype='low')` 设计四阶滤波器，并用 `scipy.signal.filtfilt(..., padtype='odd')` 对整段轨迹**正向滤波一次、反向再滤波一次**，实现**严格零相移（Zero-Lag）**且等效具备八阶幅频滚降特性。截止频率默认设为 $6.0\ \text{Hz}$（激励最高频率 $0.4\ \text{Hz}$ 的 15 倍），既能完整保留有效动力学谐波，又能滤除高频编码器量化噪声与机械结构高频杂波。
2. **二阶中心差分与周期延拓消边界（`central_difference_derivatives` & `preprocess_periodic_motion_segment`）**：
   - 速度采用 `np.gradient(q_arr, dt, edge_order=2)`（内部点精确等价于 $\frac{\tilde{q}[k+1] - \tilde{q}[k-1]}{2\Delta t}$）；
   - 加速度内部点采用精确二阶中心差分 $\frac{\tilde{q}[k+1] - 2\tilde{q}[k] + \tilde{q}[k-1]}{\Delta t^2}$，首尾端点提供二阶单侧差分兜底；
   - 若采集周期激励信号时前后多录了过渡段（如 `pad_samples = 1000` 即前后各 1 秒），先在含过渡段的完整序列上做 `filtfilt` 和中心差分，再切取中间完整单周期并按 `downsample_factor = 10` 降采样（1 kHz $\to$ 100 Hz），即可彻底消除滤波器首尾瞬态效应。

### 3.3 非线性摩擦模型的拆解与内点法更新逻辑（`src/friction_model.py`）

论文采用的非线性摩擦模型为（Eq. 30）：

$$
f_j(\dot{q}_j) = \big(Fc_j + Fv_j |\dot{q}_j|^{\alpha_j}\big)\operatorname{sign}(\dot{q}_j) + B_j = \begin{bmatrix} |\dot{q}_j|^{\alpha_j}\operatorname{sign}(\dot{q}_j) & \operatorname{sign}(\dot{q}_j) & 1 \end{bmatrix} \begin{bmatrix} Fv_j \\ Fc_j \\ B_j \end{bmatrix}
$$

- **“半线性”拆解技巧**：观察上式可以发现，只要幂次指数 $\alpha_j$ 已知，摩擦力对 $[Fv_j, Fc_j, B_j]^T$ 依然是**严格线性的**！在 `IterativeDynamicIdentifier.identify()` 中：
  1. 进入三层循环前，**只计算一次** 40 列的刚体惯性回归子块 `Y_inertial_3d`（因为它与 $\boldsymbol{\alpha}$ 完全无关，避免在外层循环重复做牛顿-欧拉递推）；
  2. 每次外层 $L_3$ 更新 $\boldsymbol{\alpha}$ 后，仅调用 `compute_friction_regressor(dq_arr, alpha=alpha)` 重新生成后 18 列摩擦回归子块，并与 `Y_inertial_3d` 拼接。
- **剥离惯性力矩与内点法拟合（`update_all_joints_alpha`）**：
  1. 当中层 $L_2$ 收敛后，调用 `estimate_friction_from_inertial_subtraction()`，将摩擦参数置零，计算 $\mathbb{F}_{\text{est}} = \mathbb{T} - \mathbb{Y}\cdot[\hat{\boldsymbol{\pi}}_b^T,\ \mathbf{0}_{18}^T]^T$，从而把每个采样时刻各关节的真实摩擦力矩单独剥离出来。
  2. 对每个关节 $j=1,\dots,6$，在 `fit_single_joint_nonlinear_friction()` 中剔除已被 $L_2$ 判定为异常值的点（`w_arr > 0.0`），以当前线性回归算出的 $(\alpha_j^{\text{old}}, \hat{Fc}_j, \hat{Fv}_j, \hat{B}_j)$ 作为高质量热启动初值，提供**解析梯度**（避免 `abs_dq == 0` 处对数奇异），调用 `scipy.optimize.minimize(..., method='trust-constr')` 在正值边界约束 $\alpha_j \in [10^{-5}, 3.0],\ Fc_j \ge 10^{-5},\ Fv_j \ge 10^{-5}$ 下求解非线性最小二乘。
  3. **只取 $\alpha_j^{\text{new}}$ 传回外层循环**，而把 $Fc_j, Fv_j, B_j$ 留给下一轮线性回归与惯性参数一起全局重估（保证线性最小二乘的统计兼容性），同时按论文要求在进入新一轮 $L_3$ 时**将样本权重 $\mathbf{W}$ 重置为全 $1$**（因为更准确的 $\alpha_j$ 能让原本拟合不上的数据点重新变成合格的内点）。

### 3.4 合成数据闭环与验收指标（`src/dataset_io.py`）

为了在没有原论文未公开实机原始波形的情况下严格检验代码正确性，`dataset_io.py` 构建了完整的高保真合成数据验证闭环：

1. **严格物理一致的真值锚定（`build_physically_consistent_ground_truth`）**：以原论文 Table VI（Method 4）发表的 58 个基参数辨识值与 6 个摩擦指数 $\boldsymbol{\alpha}^{\text{true}} = [0.5385, 0.3649, 0.6432, 0.4246, 0.8628, 0.7263]^T$ 为锚点，通过 `eps_margin = 2e-3` 的 SDP 投影反演出一套满足全部 6 连杆伪惯量矩阵严格正定的 66 维标准惯性参数真值 `pi_s_true`。
2. **三类实机物理干扰注入（`simulate_motion_dataset`，在 1 kHz 采样率下模拟）**：
   - **编码器量化白噪声**：在 1 kHz 理想位置上叠加标准差 `1.5e-5 rad` 的高斯白噪声，随后走完完整的 6 Hz `filtfilt` + 中心差分 + 10 倍降采样链路；
   - **关节间耦合高斯力矩噪声**：按非对角正定协方差矩阵 `omega_true`（$\operatorname{cond}(\boldsymbol{\Omega}_{\text{true}}) \approx 27.4$，相邻关节相关系数 $0.18 \sim 0.28$）注入多通道相关高斯噪声；
   - **低速换向摩擦失配 + 偶发高频振动突发**：在 $|\dot{q}_j| < 0.045\ \text{rad/s}$ 的过零区间注入与加速度方向相关的静摩擦跳变尖峰（模拟 Stribeck/预滑动迟滞），并在约 `1.8%` 的时段随机注入 35 Hz 短时振动突发脉冲。
3. **闭环验收达成情况**：
   - 58 维基参数真值还原误差 `pi_RMSE_vs_truth` 从 Method 1 的 `4.008` 降至 Method 2 / Method 4 / Method 2+BPFC 的 **`0.066`**；
   - 非线性摩擦指数还原误差 `alpha_MAE_vs_truth` 仅为 **`0.0085`**（平均误差不到 $0.01$）；
   - 交叉验证集（$|\dot{q}_j| > 0.05\ \text{rad/s}$）上的无噪真实力矩预测均方根误差仅为 **`0.072 N·m`**。

---

## 四、 实机迁移指南：使用我自己采集的数据需要改哪些地方？

> [!IMPORTANT]
> 将本项目迁移到您自己的机器人实测数据时，分成两种场景：  
> - **场景 A（同构六轴串联机械臂，但连杆尺寸/减速比不同，例如 UR5、ABB IRB120、Fanuc LR Mate、珞石/埃斯顿六轴臂等）**：只需修改运动学参数、转换系数和 CSV 路径。  
> - **场景 B（关节数不是 6 轴，如 4 轴 SCARA 或 7 轴协作臂，或关节轴线垂直/平行关系与传统六轴工业臂不同）**：除了修改 DH 参数外，还需重新生成最小参数映射矩阵 $\mathbf{G}$（详见下方 4.2 节说明）。

### 4.1 数据格式与单位要求

项目内置的 `src.dataset_io.load_csv_dataset()` 原生支持 **两种标准 CSV 格式**（UTF-8 编码，逗号分隔，第一行为表头，不能含 NaN 空值）。您可以参考 `data/external_csv_template/sample_raw_1khz.csv` 和 `data/synthetic/train_criterion3_5000pts.csv`。

#### 模式一：原始高频采集日志（推荐，`is_raw_1khz=True`）
直接导出控制器/驱动器在周期运动下的原始位置与电机电流（或关节力矩），程序会自动帮您完成 **电流转力矩 $\to$ 6 Hz 零相位滤波 $\to$ 中心差分求速度/加速度 $\to$ 降采样**。

- **必填表头列名**（以 6 轴为例）：
  - 时间列：`time`
  - 6 个关节角度列：`q1, q2, q3, q4, q5, q6`
  - 6 个关节驱动信号列（**二选一**）：
    - 若采集的是**电机侧相电流/转矩电流指令**：列名为 `current1, current2, current3, current4, current5, current6`（程序会自动按 `tau_j = current_j * motor_gains[j] * gear_ratios[j]` 换算为关节侧输出力矩）；
    - 若控制器已直接输出**关节侧（减速器输出端）力矩**：列名为 `tau1, tau2, tau3, tau4, tau5, tau6`（此时不会再重复乘增益和减速比）。

#### 模式二：已预处理完毕的 100 Hz 数据（`is_raw_1khz=False`）
如果您已经在外部（如 MATLAB / TwinCAT / ROS）自己做好了零相位滤波和差分求导：

- **必填表头列名**：
  `time, q1, q2, q3, q4, q5, q6, dq1, dq2, dq3, dq4, dq5, dq6, ddq1, ddq2, ddq3, ddq4, ddq5, ddq6, tau1, tau2, tau3, tau4, tau5, tau6`

#### 物理量单位与常见踩坑点检查表（必查！）

| 物理量 | 强制要求单位（国际单位制 SI） | 实机常见原始单位与高频踩坑点 |
| :--- | :--- | :--- |
| **时间 `time`** | **秒（`s`）** | 很多 PLC / EtherCAT 控制器导出的是毫秒（`ms`）或微秒时间戳（`us`），必须先除以 `1000` 或 `1e6` 转为秒，且**采样间隔必须均匀恒定**（不能丢包跳帧，否则中心差分求二阶导会产生巨大假尖峰！） |
| **关节角度 `q1..q6`** | **弧度（`rad`）** | 示教器或驱动器常导出**角度（`deg`）**或**编码器脉冲数（`counts`）**！若是角度务必先乘 $\pi / 180$；若是电机端编码器脉冲，别忘了还要**除以减速比**转换到关节输出端角度！ |
| **角速度 `dq` / 角加速度 `ddq`** | **`rad/s`** 与 **`rad/s^2`** | 若使用模式一（`is_raw_1khz=True`）则无需提供；若自行提供，切忌使用单向滤波后差分的数据（相位滞后会导致惯量辨识严重偏大或偏小） |
| **关节力矩 `tau` / 电流 `current`** | 力矩：**`N·m`**；电流：**`A`** | 1. **正负号方向必须与关节角正方向一致**！检查方法：让关节朝正方向匀速转动，此时实测驱动力矩（克服摩擦）必须为**正值**；若为负值，说明电流/力矩符号反了，需乘 `-1`。<br/>2. **电机侧 vs 关节侧**：`tau1..tau6` 必须是放大了减速比之后的**关节输出端力矩**；若传入电机端力矩，辨识出的连杆质量和重力矩会缩小 $80\sim 120$ 倍！ |
| **DH 零位偏置 `theta_offset`** | **弧度（`rad`）** | 实机所有关节读数为 `0` 时的机械姿态，必须与改进 DH 模型中 `q = [0,0,0,0,0,0]` 加上 `theta_offset` 后的姿态**完全重合**（例如 Foxbot 第 2 轴竖直向上为零位时 `theta_offset[1] = -pi/2`）。零位差 $90^\circ$ 会导致重力项 $\sin/\cos$ 完全错乱！ |
| **多段轨迹拼接禁忌** | 严禁直接跨段滤波 | 如果您采集了 5 段不同的周期轨迹，**必须对每一段轨迹单独调用滤波和求导后再拼接**（切勿把 5 段不连续的 1 kHz CSV 首尾硬拼成一个文件传给 `is_raw_1khz=True`，否则拼接跳变处会产生上千 $\text{rad/s}^2$ 的爆炸假加速度！）。 |

### 4.2 必须修改的文件与参数清单

请对照下表检查并修改您的机器人专属参数：

| 序号 | 修改项 | 所在文件路径 | 类 / 函数 / 变量名 | 当前默认值（Foxbot A-05-2） | 实机修改说明 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **改进 DH 几何参数** | `src/kinematics_dh.py` | `FoxbotSpecification.alpha_mdh`<br/>`FoxbotSpecification.a_mdh`<br/>`FoxbotSpecification.d_mdh`<br/>`FoxbotSpecification.theta_offset` | `alpha_mdh = (0, -pi/2, 0, -pi/2, pi/2, -pi/2)`<br/>`a_mdh = (0, 0.075, 0.270, 0.110, 0, 0)` (m)<br/>`d_mdh = (0.360, 0, 0, 0.306, 0, 0)` (m)<br/>`theta_offset = (0, -pi/2, 0, 0, 0, 0)` | **注意必须使用 Craig 改进 DH（Modified DH）**，不要误填标准 DH（Standard DH）！长度单位必须从毫米换算为**米（m）**。修改后同步确认 `dynamics_regressor.py` 中 `build_bijective_mapping_G()` 是否适配您的构型（若同为肩-肘平行轴+球腕工业六轴臂，直接自动复用；若轴线结构不同，建议用 SVD/QR 自动数值提取或按 Khalil 规则更新 $\mathbf{G}_b$）。 |
| **2** | **基座重力方向** | `src/kinematics_dh.py` | `FoxbotSpecification.gravity_base` | `(0.0, 0.0, -9.81)` | 若机器人正装（$Z_0$ 竖直向上），保持 `(0, 0, -9.81)`；若机器人倒挂吊装或倾斜安装，请按基坐标系 $\{0\}$ 填写实际重力加速度矢量（$\text{m/s}^2$）。 |
| **3** | **电机力矩常数与减速比** | `src/kinematics_dh.py` | `FoxbotSpecification.motor_gains`<br/>`FoxbotSpecification.gear_ratios` | `motor_gains = (4.75, 4.75, 4.75, 1.1875, 1.1875, 1.1875)`<br/>`gear_ratios = (120, 120, 120, 80, 80, 50)` | 仅在使用电机电流列 `current1..6`（或需要下发关节力矩转电流指令）时生效。请填入驱动器手册中的转矩常数 $K_t\ (\text{N}\cdot\text{m/A})$ 与各轴减速器精确传动比。 |
| **4** | **关节位置/速度/加速度软限位** | `src/kinematics_dh.py` | `FoxbotSpecification.q_min`, `q_max`<br/>`FoxbotSpecification.dq_max`<br/>`FoxbotSpecification.ddq_max` | `q_max = (2.60, 1.65, 2.00, 2.70, 1.85, 3.00)` 等 | **仅在用本项目为实机生成激励轨迹时需要修改**。强烈建议在机械硬限位基础上向内留出 $10^\circ \sim 15^\circ$ 安全余量，并结合实验台周围障碍物缩小第 1、2、3 轴的摆幅上限以防碰撞！ |
| **5** | **激励轨迹频率与先验噪声协方差 $\boldsymbol{\Omega}_0$** | `src/trajectory_opt.py` & 您的轨迹生成脚本 | `EXCITING_FREQS_HZ`, `TRAJ_PERIOD_SEC`<br/>`optimize_sequential_trajectories(..., omega_0=...)` | `EXCITING_FREQS_HZ = [0.1, 0.2, 0.4]` Hz<br/>`TRAJ_PERIOD_SEC = 10.0` s | 若为重载大型机械臂（自振频率低），可将激励频率整体下调（如 `0.05, 0.1, 0.2` Hz，周期 `20.0` s）。先验协方差 `omega_0` 可让机器人静止抱闸/低速空载运行 2 秒，计算各关节实测力矩噪声方差填入 `np.diag([var1, ..., var6])`。 |
| **6** | **采样频率、滤波截止频率与降采样倍率** | `src/signal_processing.py` & `src/dataset_io.py` | `preprocess_periodic_motion_segment()` / `load_csv_dataset()` 中的 `fs_hz`, `cutoff_hz`, `downsample_factor` | `fs_hz = 1000.0` Hz<br/>`cutoff_hz = 6.0` Hz<br/>`downsample_factor = 10` | - `fs_hz` 必须改成您实机控制器的真实采样频率（例如 EtherCAT 周期 1ms 为 `1000.0`，4ms 为 `250.0`，ROS 常见 `500.0` 或 `125.0`）。<br/>- `cutoff_hz` 建议设为**激励轨迹最高频率的 $10 \sim 15$ 倍**（例如最高激励频率 0.4 Hz 对应 `6.0` Hz；若激励最高达 1.0 Hz，应相应调高至 `12.0 ~ 15.0` Hz，否则真实高次谐波会被滤掉！）。<br/>- `downsample_factor` 调整至降采样后有效频率在 `50 ~ 100 Hz` 左右、总采样点数 $M \in [3000, 10000]$ 即可。 |
| **7** | **异常值剔除阈值与物理可行性正定裕度** | `src/iterative_identifier.py` & `src/lmi_sdp_solver.py` | `IdentificationConfig.t_threshold`<br/>`PhysicalFeasibilitySDPSolver(eps_feas=...)` | `t_threshold = 3.0`<br/>`eps_feas = 1e-5` | - `t_threshold` 默认 `3.0`（保留约 99.7% 高斯内点）；若实机振动大、残差正态图两端仍有重尾，可微调至 `2.795`（保留 95% 高斯内点）。<br/>- `eps_feas` 为连杆伪惯量矩阵特征值与转子惯量的最小正下界，腕部极轻的小型机械臂若末端惯量极小（$< 10^{-4}\ \text{kg}\cdot\text{m}^2$），可将其设为 `1e-6`。 |
| **8** | **低速段评估阈值** | `src/residual_analysis.py` | `compute_rms_errors(..., low_vel_threshold=0.05)` | `0.05` (rad/s) | 评估非低速区力矩预测精度时的速度死区阈值，一般保持 `0.05 rad/s`（约 $2.86^\circ/\text{s}$）即可。 |

### 4.3 运行与验证步骤（实机数据接入实战）

假设您已经按 4.2 节修改好了 `src/kinematics_dh.py` 中的机器人参数，并将采集的多段实机原始 1 kHz CSV 放在了 `data/real_robot/` 目录下（例如 `train_seg1.csv` ~ `train_seg5.csv` 作为辨识集，`val_seg1.csv` ~ `val_seg2.csv` 作为独立交叉验证集）。

#### 第一步：将多段原始 1 kHz CSV 分别预处理后合并为标准训练/验证集

您可以在 `scripts/` 下新建一个简短的数据接入脚本（或直接在交互终端运行），**分段滤波求导后再垂直拼接**：

```python
# 示例：将多段实机 1 kHz 原始数据分段零相位滤波并保存为标准 100 Hz 辨识集与验证集
from pathlib import Path
import numpy as np
from src.dataset_io import load_csv_dataset, save_dataset_to_csv

def merge_real_segments(csv_files: list[str], out_csv: str, fs_hz: float = 1000.0) -> None:
    segs = [
        load_csv_dataset(f, is_raw_1khz=True, fs_hz=fs_hz, downsample_factor=10)
        for f in csv_files
    ]
    t_list, offset = [], 0.0
    for s in segs:
        dt = s["t"][1] - s["t"][0]
        t_list.append(s["t"] + offset)
        offset += s["t"][-1] + dt
    merged = {
        "t": np.concatenate(t_list),
        "q": np.vstack([s["q"] for s in segs]),
        "dq": np.vstack([s["dq"] for s in segs]),
        "ddq": np.vstack([s["ddq"] for s in segs]),
        "tau": np.vstack([s["tau"] for s in segs]),
    }
    save_dataset_to_csv(merged, out_csv)

# 转换实机训练集与验证集后，即可直接无缝对接 run_identification.py 与 evaluate_and_plot.py！
```

如果您只需编写一个轻量脚本直接对单个实机 CSV 调用最推荐的 **`Method 2 + BPFC`** 并拿到辨识结果，只需 **8 行核心代码**：

```python
from src.dataset_io import load_csv_dataset
from src.iterative_identifier import IterativeDynamicIdentifier, get_preset_config

ds = load_csv_dataset("data/external_csv_template/sample_raw_1khz.csv", is_raw_1khz=True, fs_hz=1000.0)
cfg = get_preset_config("method_2_bpfc")
result = IterativeDynamicIdentifier(cfg).identify(ds["q"], ds["dq"], ds["ddq"], ds["tau"])

print("辨识出的 58 维最小基参数 pi:", result.pi)
print("辨识出的 6 关节非线性摩擦指数 alpha:", result.alpha)
print("物理可行性校验报告:", result.feasibility_report)
```

#### 第二步：在终端运行完整验证与辨识流水线

打开 Windows PowerShell，进入 `Han_2020_Dynamic_ID` 项目目录，使用配置好的 `py311` 环境执行以下命令：

```powershell
# 1. 进入项目根目录
Set-Location "d:\Users\HJ\Documents\my_workspace\Dynamic Identification\Han_2020_Dynamic_ID"

# 2. 修改运动学/参数后，先跑一遍单元测试确认 G 矩阵与动力学模块无报错
& "D:\Softwares\anaconda3\envs\py311\python.exe" -m pytest tests/ -v

# 3. （可选，如需运行完整合成数据基线）生成优化轨迹与仿真数据
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/generate_dataset.py

# 4. 运行 Method 1~4 及 Method 2+BPFC 辨识与交叉验证表格导出
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/run_identification.py

# 5. 生成全套残差诊断图表与 EXPERIMENTAL_SUMMARY.md 汇总报告
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/evaluate_and_plot.py
```

> *提示：若在实机数据上使用 `scripts/run_identification.py`（实机没有 `ground_truth.json` 和 `tau_clean`），只需将脚本中读取的训练/验证 CSV 路径指向您的实机 CSV，并注释掉与 `truth` / `tau_clean` 真值作差的两行统计即可直接输出全部实机表格与图表。*

#### 第三步：如何查看 `results/` 中的图表和指标来判断实机辨识是否成功？

辨识跑完后，切勿只看训练集上的总误差，请按以下 **“五步体检法”** 检查 `results/` 目录下的输出：

1. **看三层循环与摩擦指数是否平稳收敛（`fig08_three_loops_convergence.png` & `fig11_alpha_convergence.png`）**：
   - **合格标准**：`fig08(a)` 中 $\operatorname{cond}(\boldsymbol{\Omega})$ 应在 $5 \sim 15$ 步内稳定成一条水平线；`fig08(b)` 中内点总数 `sum(W)` 应单调下降并收敛，最终保留的内点比例通常应在 **$88\% \sim 98\%$** 之间（例如总通道样本 30000，收敛后 `sum(W)` 在 26500～29500）；`fig11` 中各关节 $\alpha_1 \sim \alpha_6$ 应在 $5 \sim 15$ 步内平滑收敛至 **$0.3 \sim 1.1$** 之间的合理常数。
2. **看归一化残差的正态概率图是否消除了“重尾”（`fig02_threshold_qq_comparison.png` & `fig09_10_irls_progression.png`）**：
   - **合格标准**：在 `fig09(a)`（第 1 步迭代）中，6 个关节的 Q-Q 曲线两端通常有明显的向上/向下翘起（重尾离群点）；而在收敛后的 `fig09(c)` 和 `fig02(a)` 中，6 条曲线在 $[-2.8, +2.8]$ 区间内应**紧贴斜率为 1 的 $45^\circ$ 对角虚线**，并在 $\pm 3.0$ 处被整齐截断。这证明未被剔除的内点残差严格服从高斯白噪声假设。
3. **看剥离摩擦力矩散点与幂次曲线贴合度（`fig12_friction_fitting_joints1_6.png`）**：
   - **合格标准**：蓝色内点散点应紧密包裹在橙色拟合曲线周围；黑色空心圆圈（被 IRLS 自动剔除的异常点）应主要集中在横坐标 `joint velocity = 0` 竖线附近（换向静摩擦跳变区）以及个别孤立毛刺处。若蓝色散点呈现出巨大的“椭圆环状滞回圈”且开口很宽，说明关节存在强烈的负载相关摩擦或位置相关重力未对齐（检查 DH 零位偏置！）。
4. **看残差-拟合响应图是否呈“水平同方差带”（`fig14_residual_vs_fitted_response.png`）**：
   - **合格标准**：观察 `fig14(d)`，残差随预测力矩的变化应均匀分布在一条**上下对称、宽度恒定的水平带**内，不应出现 `fig14(b)` 那种明显的 S 形弯曲或倾斜趋势（若有明显倾斜直线趋势，说明电流-力矩增益或 DH 连杆长度比例有误）。
5. **看独立交叉验证集的力矩预测 RMS 与相对误差（`table08_val_rms_all_samples.csv`、`table09_val_rms_excl_low_vel.csv` & `fig15_cross_validation_torques.png`）**：
   - **合格标准**：
     - 对比 `table08`（全速度）和 `table09`（$|\dot{q}_j| > 0.05\ \text{rad/s}$），剔除低速过零点后 RMS 误差应有明显下降（通常下降 $20\% \sim 45\%$）；
     - Method 2 / Method 4 / Method 2+BPFC 的预测误差应显著小于 Method 1（线性摩擦）；
     - 在 `fig15` 时域波形中，绿/蓝残差曲线除了在黑线（速度）穿过 0 的瞬间有短暂尖峰外，其余高速加减速段应贴近 0 线，非低速段 RMS 误差一般应小于该关节峰值力矩的 **$2\% \sim 6\%$**；
     - 在 `table07_computation_cost_and_feasibility.csv` 中，`Method 4` 与 `Method 2 + BPFC` 的 `guaranteed_LMI_feasible` 列必须为 **`True`**，且每个参数的标准差 $\sigma$（见 `table06_identified_parameters.csv`）远小于重要基参数的绝对值（相对标准差 $\% \sigma < 5\%$）。

---

## 五、 常见问题排查（FAQ）

### Q1：运行实机数据时，中层循环 $L_2$ 把太多数据点都当成异常值剔除了（`sum(W)` 掉到 50% 以下），甚至报矩阵奇异 `LinAlgError` 怎么办？
- **原因分析**：通常是因为实机初期模型严重失配（比如第 1 轮迭代假定线性摩擦 $\alpha_j = 1$ 时残差波动很大，或者轨迹中某几个关节几乎没怎么动，导致初始协方差 $\boldsymbol{\Omega}$ 估计偏小，大量正常点算出的归一化残差 $|R^{\#}| > 3.0$ 被过早“一刀切”判死刑了，而单调算子 $\min(W_{\text{old}}, \cdot)$ 又不允许它们恢复）。
- **参数调整建议**：
  1. 将 `IdentificationConfig.t_threshold` 从 `3.0` 适度放宽到 **`3.5` 或 `4.0`** 先跑通前几轮查看 `fig12` 和 `fig14`，排查是否存在 DH 零位错误或力矩符号反相；
  2. 检查激励轨迹中是否所有 6 个关节都有充足的速度与加速度覆盖（避免某个腕部关节全程静止导致摩擦列共线）；
  3. 也可以先用软权重的 **`Method 3`（`weight_type="huber"`）** 跑出收敛的摩擦指数 $\boldsymbol{\alpha}^*$，再把 $\boldsymbol{\alpha}^*$ 作为 `IterativeDynamicIdentifier` 中 `alpha` 的初始值运行 `Method 2 + BPFC`。

### Q2：外层循环 $L_3$ 中摩擦指数 $\alpha_j$ 不收敛（在两个值之间来回震荡，或者撞到上界 `3.0` / 下界 `1e-5`）？
- **原因分析**：某个关节的最大运动速度太小（例如全程 $|\dot{q}_j| < 0.3\ \text{rad/s}$），在窄速度区间内幂函数 $|\dot{q}|^{\alpha}$ 与库仑摩擦常数 $Fc$ 高度共线，内点法无法区分幂次曲率；或者该关节含有显著的负载/温度漂移。
- **参数调整建议**：
  1. 在采集激励轨迹时，确保每个关节都能跑到 **$1.5 \sim 3.0\ \text{rad/s}$** 以上的宽速度范围（这也是看清幂次粘滞曲线弯曲度的关键）；
  2. 在 `src/friction_model.py` 的 `fit_single_joint_nonlinear_friction()`（第 115 行）中，将 `alpha_j` 的优化边界 `bounds[0]` 收紧到物理合理的工业减速器区间 **`(0.15, 1.5)`**；
  3. 若个别腕部轻载关节确实表现为纯线性粘滞摩擦，可将该关节的 $\alpha_j$ 固定为 `1.0`，或将 `IdentificationConfig.tol_l3_alpha` 从 `1e-3` 适度放宽至 **`5e-3`**。

### Q3：使用 `Method 4` 或 `Method 2 + BPFC` 时，CVXPY 报 `SolverError` 或 `SDP solver failed with status: infeasible / inaccurate`？
- **原因分析**：
  1. **单位或增益量级错误**：例如把电机端毫牛米或未乘减速比的电流当成了关节力矩，导致辨识出的惯量数值在 $10^{-6}$ 量级，比默认正定下界 `eps_feas = 1e-5` 还要小，从而触发约束冲突（Infeasible）；
  2. **双射映射矩阵 $\mathbf{G}$ 与您修改后的 DH 构型不匹配**：如果您改了 `alpha_mdh`（关节扭角）或把某个非零的 `a_mdh / d_mdh` 改成了 0，但没同步更新 `dynamics_regressor.py` 中的 `build_bijective_mapping_G()`，就会导致 $\boldsymbol{\pi}_b \neq \mathbf{G}_b \boldsymbol{\pi}_s$。
- **参数调整建议**：
  1. 先运行 `pytest tests/test_regressor_and_G.py`！只要 `test_nullspace_of_nonbase_parameters_and_torque_identity` 通过，就说明您的 DH 参数与 $\mathbf{G}$ 矩阵 100% 匹配；若不通过，说明您更改了机械臂拓扑轴线关系，需要调整 `build_bijective_mapping_G()` 中的重组公式；
  2. 检查力矩量级是否为真实的 $\text{N}\cdot\text{m}$；对于微型桌面机械臂（连杆质量仅几十克），实例化求解器时将正定裕度调小：`PhysicalFeasibilitySDPSolver(eps_feas=1e-7)`；
  3. 若采样点极多导致矩阵条件数偏大，可在实例化时指定高精度内点锥求解器 `PhysicalFeasibilitySDPSolver(solver_preference="CLARABEL")`（代码已默认优先选用 `CLARABEL` 并在异常时自动回退至 `SCS`）。

### Q4：实机采样数据量很大（比如录了 120 秒 1 kHz 共 12 万点），运行 `Method 4` 耗时过长怎么办？
- **参数调整建议**：
  1. **首选方案**：直接使用 **`get_preset_config("method_2_bpfc")`**！它在三层迭代全程使用 Cholesky 正规方程解析解，最后只调 1 次 SDP 做物理可行性修正，数学效果和预测精度与 `Method 4` 几乎完全一致，耗时可缩短至十秒级；
  2. **合理增大降采样倍率**：对于最高频率不超过 $0.5 \sim 1.0\ \text{Hz}$ 的激励轨迹，先在 1 kHz 下做完零相位滤波和中心差分（保证导数精度不损失），然后把 `downsample_factor` 从 `10` 调大到 **`20`（即 50 Hz）**，保持总样本数 $M \in [4000, 8000]$ 即可，更多高度冗余的相邻毫秒点并不会增加新的Fisher信息量；
  3. 在批量寻优调试时，将 `IdentificationConfig.record_diagnostics` 设为 **`False`**，省去保存中间迭代残差快照的内存拷贝开销。

### Q5：非低速段预测非常准，但低速换向瞬间（$|\dot{q}_j| < 0.05\ \text{rad/s}$）依然有明显的力矩预测尖峰误差，这是正常的吗？
- **原因解答与工程对策**：
  - **完全正常，且符合论文核心机理**！正如原论文 Section IV-D（Fig. 15）与 Section V 结论所指出的：静态摩擦模型 $f_j(\dot{q}_j)$（无论是线性还是幂次非线性）在 $\dot{q}_j = 0$ 处都是包含 $\operatorname{sign}(\dot{q}_j)$ 的阶跃不连续函数；而真实减速器在换向瞬间处于**预滑动（Presliding）弹性变形与滑动（Sliding）交替状态**，摩擦力不仅取决于当前速度，还取决于内部微观鬃毛变形状态和换向历史（迟滞效应）。
  - 本项目的 T 类权重函数**有意在辨识阶段屏蔽了零速失配点**，正是为了防止零速区的摩擦模型缺陷去污染连杆质量、质心和高速段粘滞摩擦参数的准确性。
  - **控制器落地建议**：当您把本项目辨识出的参数部署到机器人**前馈力矩补偿控制器**或**无传感器外力/碰撞观测器**时：
    1. 不要在控制器里直接使用硬阶跃 `np.sign(dq)`（会引起零速高频抖振），在实时控制律中用平滑双曲正切函数 $\tanh(\dot{q}_j / v_{\varepsilon})$（例如 $v_{\varepsilon} = 0.02\ \text{rad/s}$）或死区线性插值替代 $\operatorname{sign}(\dot{q}_j)$；
    2. 若需进一步补偿极低速区的预滑动迟滞力矩，可固定本项目辨识出的高精度刚体惯性参数 $\hat{\boldsymbol{\pi}}_b$ 不变，在此基础上单独对剥离出的残余低速摩擦力矩拟合动态摩擦模型（如 **LuGre 模型** 或 **GMS 广义麦克斯韦滑移模型**）。
