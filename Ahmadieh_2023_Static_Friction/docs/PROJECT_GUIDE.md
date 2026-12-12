# 工业机器人非线性静态重力与多关节耦合静摩擦分离建模——项目使用与二次开发指南（PROJECT_GUIDE）

> **对应论文**：Mojtaba Ahmadieh Khanesar, Minrui Yan, Wahyudin P. Syam, Samanta Piano, Richard K. Leach, and David T. Branson, *"A Neural Network Separation Approach for the Inclusion of Static Friction in Nonlinear Static Models of Industrial Robots,"* **IEEE/ASME Transactions on Mechatronics**, Vol. 28, No. 6, pp. 3294–3304, Dec. 2023.
>
> **定位说明**：本文档基于当前已完整复现并通过验证的实际代码库编写，面向**快速上手运行**、**接入用户自有实机采集数据**以及**算法二次开发**。所有涉及的目录、文件名、类名、函数名与参数名均与 `Ahmadieh_2023_Static_Friction/` 目录下的真实代码 100% 对齐。

---

## 一、 论文核心架构与原理解析

### 1.1 论文要解决什么工程痛点？
在工业机器人（特别是协作机器人 UR5 的**拖动示教 / Kinesthetic Teaching** 和**零力重力补偿控制**）中，控制器必须精准知道机器人在任意静止姿态下需要多大的电机电流来抵消**自身重力**和**关节静摩擦**。如果模型存在哪怕很小的误差，控制器就会出现“过补偿（自己乱飘）”或“欠补偿（推不动、手感沉重）”。

传统的建模思路存在两个极端困境：
1. **纯物理公式派**：重力项可以通过刚体运动学（Euler–Lagrange 方程）推导出清晰的三角函数结构；但**多自由度机器人的静摩擦（Stick-mode Static Friction）**不仅跟当前关节角度有关，还因为连杆之间的三维空间受力耦合，强烈依赖于其他多个关节的角度（例如 $J_2 \sim J_5$ 姿态改变会改变谐波减速器轴承的法向接触力与倾覆力矩），根本写不出精确的解析数学公式。
2. **纯黑盒神经网络派**：如果直接用一个大神经网络从关节角端到端预测总电流，就彻底丢掉了重力项明确的物理可解释性，在未采样的姿态区域泛化安全性差，也无法用于需要物理参数的模型控制器。

### 1.2 论文的“两阶段物理-神经网络分离建模（Separation Approach）”核心思路
作者提出了一种非常巧妙的**“白盒物理打底 + 黑盒神经网络补残差”**两阶段分离思想：
- 在**静止/粘滞状态（Stick Mode，$\dot{q}=0, \ddot{q}=0$）**下，惯性力 $M(q)\ddot{q}=0$，科氏力与离心力 $V(q,\dot{q})=0$，动力学方程 $M(q)\ddot{q} + V(q,\dot{q}) + G(q) = \tau - \tau_f$ 精确退化为**重力项与静摩擦项的可加和分离形式**：$\tau = G(q) + \tau_f(q)$。
- **第一阶段（物理重力项与电机非线性建模）**：先忽略静摩擦，利用 Euler–Lagrange 势能偏导提取出重力三角基函数 $\phi_i(q)$，并结合电机“力矩—电流”二次非线性关系 $\tau_i = K_{2i} i_i^2 \operatorname{sign}(i_i) + K_{1i} i_i + K_{0i}$，拼装成线性可辨识的**增广回归矩阵 $R_i(q, i_i)$**。通过**加权最小二乘法（WLS）**抑制不同姿态下的传感器异方差噪声，精准辨识出具有明确物理意义的重力与电机参数，同时给出每个参数的统计不确定性（标准差/置信区间）。
- **第二阶段（多关节耦合静摩擦神经网络建模）**：把真实测量电流减去第一阶段 WLS 预测的重力电流，剩下的**电流残差 $r_i = i_i - \hat{i}_{i,\text{grav}}$** 就是物理公式解释不了的多关节耦合静摩擦！以决定空间载荷分布的核心关节角 $[q_2, q_3, q_4, q_5]$ 为输入、残差 $r_i$ 为目标，使用收敛极快的二阶优化算法 **Levenberg–Marquardt (LM)** 训练一个 `4-20-20-10-1` 多层感知机神经网络（MLPNN）。
- **最终推理预测**：将第一阶段物理重力电流预测值与第二阶段 MLPNN 静摩擦补偿电流相加 $\hat{i}_{i,\text{total}} = \hat{i}_{i,\text{grav}} + \hat{r}_i$，既保留了物理主体结构，又把全关节静态电流预测误差从 `~0.086 A`（主承重关节高达 `0.209 A`）压低到 `0.002 ~ 0.010 A` 量级。

### 1.3 两阶段分离建模全流程数据流向图

```mermaid
flowchart TD
    subgraph S0["数据采集与稳态提取层 (src/data_loader.py)"]
        A1["125 Hz 实机原始轨迹日志<br/>或诺丁汉公开 CSV / 合成数据"] --> A2["稳态检测与位姿聚类<br/>dot_q = 0, ddot_q = 0<br/>每路点提取 10 个连续样本 & pose_ids"]
        A2 --> A3["静态数据集 StaticRobotDataset<br/>positions q (N×6, rad)<br/>currents i (N×6, A)<br/>pose_ids (N,)"]
    end

    subgraph S1["第一阶段：物理重力项与电机非线性辨识 (src/ur5_kinematics_gravity.py & stage1_linear_regression.py)"]
        A3 --> B1["Euler-Lagrange 静态重力基提取<br/>G1=G6=0, 构建 phi_2~phi_5(q)"]
        B1 --> B2["结合电机二次力矩-电流模型<br/>tau_i = K2*i^2*sign(i) + K1*i + K0<br/>构建增广矩阵 R_i = [phi_i(q), i_i^2*sign(i_i), 1]"]
        B2 --> B3["5 种线性回归对比 (Table II, Fig. 5)<br/>LS / Ridge / LASSO / Elastic Net / WLS<br/>(alpha=0.001, tol=1e-8)"]
        B3 --> B4["两步法 OLS 簇内方差估计 sigma_j^2<br/>WLS 权重 w_j = 1 / sigma_j^2<br/>输出重力参数 Theta_i,WLS 与不确定性 SE (Fig. 4)"]
        B4 --> B5["第一阶段重力电流预测<br/>i_hat_grav = R_i * Theta_i,WLS"]
    end

    subgraph S2["第二阶段：多关节耦合静摩擦神经网络补偿 (src/stage2_mlp_friction.py)"]
        A3 --> C0["提取核心姿态输入特征 X (N×4)<br/>关节角 [q2, q3, q4, q5]"]
        B5 --> C1["计算静摩擦电流残差目标 y_i<br/>r_i = i_i - i_hat_grav"]
        C0 & C1 --> C2["数据集划分 (75% 训练 / 20% 测试 / 5% 验证)<br/>输入输出 [-1, 1] 归一化"]
        C2 --> C3["8 种候选拓扑消融优选 (Table III)<br/>LM 二阶优化算法训练 1000 epochs<br/>隐藏层 TanSig (tanh) + 输出层 Linear"]
        C3 --> C4["全 6 关节独立训练最优 4-20-20-10-1 MLPNN<br/>输出静摩擦补偿电流预测 r_hat_i"]
    end

    subgraph S3["端到端叠加输出与评估层 (src/evaluation_plotting.py)"]
        B5 & C4 --> D1["分离模型叠加输出<br/>i_hat_total = i_hat_grav + r_hat_i"]
        D1 --> D2["全关节评估与可视化<br/>Table IV 各关节 RMSE<br/>Fig. 6 J3 相关性散点图 R≈0.99998<br/>Fig. 7 J1~J6 电流跟踪对比曲线"]
    end
```

---

## 二、 复现项目的代码架构

### 2.1 完整项目目录树

```text
Ahmadieh_2023_Static_Friction/
├── docs/
│   ├── Ahmadieh_2023_Static_Friction.pdf          # 论文原文 PDF 备份
│   ├── REPRODUCTION_PLAN.md                       # 前期数学公式对齐与复现方案文档
│   └── PROJECT_GUIDE.md                           # 本项目说明、外部数据接入与二次开发指南
├── data/
│   ├── Positions_reduced.csv                      # 诺丁汉大学官方 UR5 静态关节角度数据 (rad)
│   ├── Velocities_reduced.csv                     # 诺丁汉大学官方 UR5 静态关节角速度数据 (rad/s)
│   ├── Efforts_reduced.csv                        # 诺丁汉大学官方 UR5 静态关节电机电流数据 (A)
│   └── synthetic_ur5_static.npz                   # 高保真合成 UR5 静态闭环验证数据集 (含重力/摩擦真值)
├── src/
│   ├── __init__.py                                # 核心算法包初始化文件
│   ├── ur5_kinematics_gravity.py                  # UR5 DH 正运动学、势能偏导与增广回归矩阵构建
│   ├── data_loader.py                             # 实机 CSV 加载、125 Hz 稳态提取、位姿聚类与合成数据生成
│   ├── stage1_linear_regression.py                # 第一阶段：5 种线性回归对比、WLS 方差权重与参数不确定性
│   ├── stage2_mlp_friction.py                     # 第二阶段：LM 算法训练 MLPNN 静摩擦模型及多进程结构评估
│   └── evaluation_plotting.py                     # 指标汇总与论文 Table II~IV、Fig. 3~7 图表导出
├── scripts/
│   ├── prepare_data.py                            # 入口脚本 1：数据完整性校验、Fig. 3 绘制与合成数据生成
│   ├── run_stage1_gravity.py                      # 入口脚本 2：单独运行第一阶段 5 种线性回归对比与 Fig. 4/5
│   ├── run_stage2_friction.py                     # 入口脚本 3：运行第二阶段 Table III 消融与全关节端到端评估
│   └── run_all.py                                 # 总控脚本：一键执行全流程复现及合成数据闭环验证
├── tests/
│   ├── test_gravity_regressor.py                  # 单元测试：SE(3) 变换性质、G1=G6=0、回归基张成空间与稳态提取
│   ├── test_wls_regression.py                     # 单元测试：异方差噪声下 WLS 权重有效性、参数恢复精度与 5 种回归器
│   └── test_mlp_lm.py                             # 单元测试：4-20-20-10-1 参数量、解析雅可比有限差分校验、LM 单调收敛与 pyrenn 兼容
└── results/
    ├── figures/
    │   ├── fig3_joint_angles.png                  # 复现 Fig. 3：UR5 6 关节静态采样角度历程图
    │   ├── fig4_wls_theta2_uncertainty.png        # 复现 Fig. 4：J2 重力参数 WLS 估计柱状图与 95% CI 误差棒
    │   ├── fig5_stage1_current_comparison.png     # 复现 Fig. 5：第一阶段仅重力模型 5 种回归电流预测对比（含局部放大）
    │   ├── fig6_j3_regression_scatter.png         # 复现 Fig. 6：J3 训练集/测试集目标 vs 预测电流散点拟合与 R 值
    │   └── fig7_all_joints_static_model.png       # 复现 Fig. 7：J1~J6 全关节端到端预测电流与实测电流对比曲线
    └── tables/
        ├── table2_linear_regression_rmse.csv / .md        # 复现 Table II：5 种线性回归方法各关节与平均 RMSE
        ├── table3_mlp_architecture_comparison.csv / .md   # 复现 Table III：8 种 MLPNN 网络结构 Train/Test/Val RMSE
        ├── table4_all_joints_final_rmse.csv / .md         # 复现 Table IV：全 6 关节最终端到端 RMSE 与相关系数 R
        ├── synthetic_table2_linear_regression_rmse.csv / .md
        └── synthetic_table4_all_joints_final_rmse.csv / .md
```

### 2.2 各目录文件职责与核心接口一览表

#### （1）`src/` 核心算法模块

| 文件路径 | 模块职责 | 核心类 / 函数 | 输入参数 | 输出结果 |
| :--- | :--- | :--- | :--- | :--- |
| `src/ur5_kinematics_gravity.py` | UR5 DH 参数定义、齐次变换、重力势能数值偏导、增广回归矩阵构建 | `UR5PhysicalParams`<br/>`dh_transform()`<br/>`forward_kinematics_all_links()`<br/>`potential_energy_ur5()`<br/>`numerical_gravity_vector()`<br/>`compute_gravity_regressors()`<br/>`build_augmented_regressor()`<br/>`build_all_augmented_regressors()` | 关节角 `q: (N, 6)` ($\text{rad}$)、电机电流 `currents: (N, 6)` ($\text{A}$)、`include_gravity_const: bool`、`include_bias: bool` | 各关节重力回归基字典 `{0..5: phi_i}` 及增广回归矩阵字典 `{0..5: R_i}`（列数分别为 `2, 8, 5, 4, 3, 2`） |
| `src/data_loader.py` | 公开 UR5 CSV 加载、125 Hz 连续流稳态提取、位姿跳变聚类、数据集切分、合成数据闭环生成 | `StaticRobotDataset`<br/>`DataSplitIndices`<br/>`infer_pose_clusters()`<br/>`extract_steady_state_samples()`<br/>`load_nottingham_ur5_csv()`<br/>`solve_motor_current_from_torque()`<br/>`generate_synthetic_ur5_static_data()`<br/>`create_train_test_val_split()` | `data_dir` 或原始轨迹 `raw_positions, raw_velocities, raw_currents`、采样率 `fs_hz=125.0`、划分比例 `0.75/0.20/0.05` | `StaticRobotDataset` 实例（含 `positions, velocities, currents, pose_ids`）与 `DataSplitIndices`（`train_idx, test_idx, val_idx`） |
| `src/stage1_linear_regression.py` | 第一阶段 5 种线性回归求解、两步法 OLS 样本方差权重计算、WLS 参数协方差与标准差分析 | `JointRegressionResult`<br/>`Stage1ComparisonResult`<br/>`estimate_sample_variances_ols()`<br/>`fit_single_joint_regression()`<br/>`run_stage1_all_methods()`<br/>`extract_wls_theta2_for_fig4()` | `positions: (N,6)`、`currents: (N,6)`、`pose_ids: (N,)`、`alpha=0.001`、`tol=1e-8` | `Stage1ComparisonResult`（含 5 种方法在 6 个关节上的 $\hat{\Theta}_i$、预测电流、残差电流、平均 RMSE、耗时及 WLS 标准差 `param_std`） |
| `src/stage2_mlp_friction.py` | 第二阶段静摩擦 MLPNN 定义、L2 分块解析雅可比 Cholesky-LM 训练器、`pyrenn` 适配层、多进程并行评估 | `MLPFrictionModel`<br/>`ArchitectureEvalRow`<br/>`FullSeparationJointResult`<br/>`extract_mlp_inputs()`<br/>`train_mlp_lm()`<br/>`evaluate_table3_architectures()`<br/>`run_stage2_all_joints()` | 姿态角 `positions`（内部截取 `[:, 1:5]` 即 $J_2 \sim J_5$）、WLS 残差或预测字典、划分索引、`layer_sizes`、`epochs=1000` | 训练好的 `MLPFrictionModel`、Table III 的 8 行 `ArchitectureEvalRow` 列表、全 6 关节 `FullSeparationJointResult` 字典 |
| `src/evaluation_plotting.py` | 无外部依赖 Markdown/CSV 制表及论文级高清图表绘制 | `save_table2()`, `save_table3()`, `save_table4()`<br/>`plot_fig3_joint_angles()`<br/>`plot_fig4_wls_theta2_uncertainty()`<br/>`plot_fig5_stage1_comparison()`<br/>`plot_fig6_j3_regression_scatter()`<br/>`plot_fig7_all_joints_tracking()` | 第一阶段与第二阶段的结果对象、输出目录 `out_dir` / `out_path` | `results/tables/*.csv, *.md` 与 `results/figures/fig3~fig7.png` |

#### （2）`scripts/`、`data/`、`tests/`、`results/` 文件清单

| 目录 | 文件名 | 具体用途与输入输出说明 |
| :--- | :--- | :--- |
| `scripts/` | `prepare_data.py` | 校验 `data/` 下的实机 CSV，统计稳态位姿簇数并输出 `fig3_joint_angles.png`；加 `--generate-synthetic` 参数可生成 `synthetic_ur5_static.npz`。 |
| `scripts/` | `run_stage1_gravity.py` | 单独运行第一阶段实验（耗时 < 0.3 秒），输出 `table2_linear_regression_rmse.csv/.md`、`fig4_wls_theta2_uncertainty.png` 和 `fig5_stage1_current_comparison.png`；支持 `--synthetic` 切换合成数据。 |
| `scripts/` | `run_stage2_friction.py` | 运行第二阶段实验，支持 `--epochs`、`--skip-table3`、`--table3-joint`、`--synthetic` 参数，输出 `table3`、`table4` 及 `fig6`、`fig7`。 |
| `scripts/` | `run_all.py` | 一键总控脚本，依次执行数据准备、阶段一、阶段二（Table III + Table IV），加 `--also-run-synthetic` 同时产出合成数据闭环基准表。 |
| `data/` | `Positions_reduced.csv`<br/>`Velocities_reduced.csv`<br/>`Efforts_reduced.csv` | 论文作者公开于诺丁汉大学仓库（DOI: `10.17639/nott.7287`）的 UR5 真实静态实验数据（无表头，`6574×6`，剔除首行全零填充后为 `6573` 个有效静态样本、`656` 个稳态位姿）。 |
| `data/` | `synthetic_ur5_static.npz` | 由 `generate_synthetic_ur5_static_data()` 生成的 `6500` 样本合成静态归档包，内含精确的重力电流真值 `true_gravity_currents` 与摩擦电流真值 `true_friction_currents`。 |
| `tests/` | `test_gravity_regressor.py`<br/>`test_wls_regression.py`<br/>`test_mlp_lm.py` | `pytest` 自动化测试套件（共 9 项测试），分别验证 DH 旋转矩阵正交性、$G_1=G_6=0$ 及 Eq.(15) 回归基完备性、125 Hz 稳态提取、WLS 异方差参数恢复、741 维解析雅可比精度及 LM 严格单调收敛性。 |
| `results/` | `tables/*` & `figures/*` | 存放所有自动生成的 CSV 数据表、Markdown 对比报告表及 220 DPI 论文复现图片。 |

### 2.3 代码实现与论文核心实验图表的一一映射关系

| 论文实验 / 图表 | 论文内容说明 | 对应执行函数 | 输出结果文件 |
| :--- | :--- | :--- | :--- |
| **Table II** | 第一阶段 5 种线性回归方法（LS、Ridge、LASSO、Elastic Net、WLS）的平均电流 RMSE 对比 | `stage1_linear_regression.run_stage1_all_methods()` $\to$ `evaluation_plotting.save_table2()` | `results/tables/table2_linear_regression_rmse.md` (`.csv`) |
| **Fig. 3** | UR5 在 4782 秒内采集的全工作空间 6 关节角度变化曲线 | `evaluation_plotting.plot_fig3_joint_angles()` | `results/figures/fig3_joint_angles.png` |
| **Fig. 4** | 关节 $J_2$ 重力项参数 $\theta_{21}\sim\theta_{26}$ 的 WLS 估计值及不确定性误差棒 | `stage1_linear_regression.extract_wls_theta2_for_fig4()` $\to$ `evaluation_plotting.plot_fig4_wls_theta2_uncertainty()` | `results/figures/fig4_wls_theta2_uncertainty.png` |
| **Fig. 5** | 第一阶段（未加摩擦补偿前）5 种回归预测电流与实测电流对比及局部放大图 | `evaluation_plotting.plot_fig5_stage1_comparison()` | `results/figures/fig5_stage1_current_comparison.png` |
| **Table III** | 第二阶段 8 种候选 MLPNN 隐藏层拓扑结构的训练/测试/验证集 RMSE 消融对比 | `stage2_mlp_friction.evaluate_table3_architectures()` $\to$ `evaluation_plotting.save_table3()` | `results/tables/table3_mlp_architecture_comparison.md` (`.csv`) |
| **Fig. 6** | $J_3$ 关节端到端总模型在训练集与测试集上的线性拟合散点图及相关系数 $R$ | `evaluation_plotting.plot_fig6_j3_regression_scatter()` | `results/figures/fig6_j3_regression_scatter.png` |
| **Table IV & Fig. 7** | $J_1 \sim J_6$ 全 6 关节最终模型（WLS 重力 + `4-20-20-10-1` MLPNN 静摩擦）RMSE 汇总与 `3000~3250` 样本波形跟踪图 | `stage2_mlp_friction.run_stage2_all_joints()` $\to$ `save_table4()` & `plot_fig7_all_joints_tracking()` | `results/tables/table4_all_joints_final_rmse.md` & `results/figures/fig7_all_joints_static_model.png` |

---

## 三、 关键实现方法与技术细节

### 3.1 UR5 DH 参数、重力回归基 $\phi_i(q)$ 与增广回归矩阵 $R_i(q)$ 构建
在 `src/ur5_kinematics_gravity.py` 中：
1. **单位制统一（`UR5PhysicalParams`）**：论文 Table I 中的连杆长度 $a_i$ 和偏距 $d_i$ 是以毫米（$\text{mm}$）给出的（例如 $a_2 = -425\;\text{mm}, d_4 = 109.15\;\text{mm}$），代码在 `UR5PhysicalParams` 数据类中已统一转换为国际单位制**米（$\text{m}$）**，角度统一为**弧度（$\text{rad}$）**，质量为**千克（$\text{kg}$）**。
2. **重力回归基 $\phi_1 \sim \phi_6$ 与 $G_1=G_6=0$ 的优雅处理（`compute_gravity_regressors`）**：
   - 关节 $J_1$ 绕竖直基座轴 $z_0$ 旋转不改变任何连杆质心的高度（$G_1(q) \equiv 0$）；关节 $J_6$ 的连杆质心位于末端旋转轴上（Eq. 2 中 $r_{M_6}^6 = [0, 0, r_{M_6,3}^6]^T$），旋转 $q_6$ 也不改变势能（$G_6(q) \equiv 0$）。
   - 代码并没有对 $J_1, J_6$ 写死跳过，而是令 `phi1 = np.empty((N, 0))` 和 `phi6 = np.empty((N, 0))`。
   - 对 $J_2 \sim J_5$，严格按照论文 Eq. (15) 显式列出的三角基函数构造：`phi2` 为 `6` 列，`phi3` 为 `3` 列，`phi4` 为 `2` 列，`phi5` 为 `1` 列（已在 `tests/test_gravity_regressor.py` 中通过数值势能偏导 `numerical_gravity_vector` 验证：这组基函数精确张成 UR5 真实重力力矩空间，拟合误差 $< 10^{-7}$）。
   - 参数 `include_gravity_const`：当设为 `True` 时会将重力加速度 `g_mps2 = 9.81` 乘入 $\phi_i(q)$，使 `extract_wls_theta2_for_fig4()` 辨识出的 $\theta_{21}\sim\theta_{26}$ 量纲与论文 Fig. 4 纵坐标 `[-0.33, +0.05]` 完全对齐；当设为 `False` 时保持纯三角函数，两种缩放下的预测电流完全等价。
3. **二次电机模型与增广矩阵拼接（`build_augmented_regressor`）**：
   由 $\phi_i(q)\theta_i = K_{2i} i_i^2 \operatorname{sign}(i_i) + K_{1i} i_i + K_{0i}$ 两边同除以 $K_{1i}$，移项解出电流 $i_i$：
   $$
   R_i(q, i_i) = \begin{bmatrix} \phi_i(q) & i_i^2 \operatorname{sign}(i_i) & 1 \end{bmatrix}, \qquad \Theta_i = \begin{bmatrix} \theta_i / K_{1i} \\ -K_{2i}/K_{1i} \\ -K_{0i}/K_{1i} \end{bmatrix}
   $$
   即使是 $G_1=G_6=0$ 的 $J_1, J_6$，拼接后也会生成形状为 `(N, 2)` 的增广矩阵 `[i_i^2 * sign(i_i), 1]`，用来吸收电机二次非线性与零偏，剩余随姿态变化的耦合静摩擦则无缝交由第二阶段 MLPNN 建模。因此 $R_1 \sim R_6$ 的列数依次为 **`2, 8, 5, 4, 3, 2`**。

### 3.2 稳态数据提取、WLS 样本权重 $1/\sigma_j^2$ 与参数不确定性计算
1. **稳态提取与位姿聚类（`src/data_loader.py`）**：
   - 若输入是连续运动日志，`extract_steady_state_samples()` 先利用采样频率 `fs_hz=125.0` 对角速度做一阶差分求角加速度，筛选同时满足 $\max_k |\dot{q}_k| \le \text{vel\_tol\_rad\_s}$ 且 $\max_k |\ddot{q}_k| \le \text{acc\_tol\_rad\_s2}$ 的连续静止区间；当静止区间长度 $\ge \text{samples\_per\_pose}$（默认 `10`）时，自动截取**区间正中间最平稳的 10 个连续样本**（避开刚停下时的机械残余微振和刚起步前的预动作），并赋予递增的位姿簇编号 `pose_ids`。
   - 若输入是已筛除运动段的静态 CSV（如官方公开数据），`infer_pose_clusters()` 通过相邻样本关节角欧氏距离跳变 `||q[k] - q[k-1]||_2 > jump_threshold_rad`（默认 `1e-2 rad`）自动还原出每个静态路点的簇 ID `pose_ids`。
2. **两步法 OLS 样本方差与 WLS 权重（`estimate_sample_variances_ols`）**：
   - 第一步：对 $R_i$ 做正交 QR 分解（`np.linalg.qr`）求得正交最小二乘初值 $\hat{\Theta}_{i,\text{OLS}}$ 与初始残差 $e_{\text{OLS}} = i_i - R_i \hat{\Theta}_{i,\text{OLS}}$。
   - 第二步：按 `pose_ids` 对同一静止路点的重复样本分组，利用向量化 `np.bincount` 计算簇内测量方差 `within_var` 与簇均方残差 `pose_mse` 的加权组合 `0.5 * within_var + 0.5 * pose_mse`（若没有 `pose_ids` 则自动回退到窗口长度为 10 的滑动窗口局部方差），并用 `np.maximum(..., min_variance=1e-6)` 截断下界，彻底杜绝除零风险，最后得到样本权重 `weights = 1.0 / sigma2`。
3. **WLS 参数不确定性与 95% 置信区间（`fit_single_joint_regression` & `plot_fig4_wls_theta2_uncertainty`）**：
   利用加权残差平方和计算单位权重方差 $\hat{s}^2 = \frac{\sum_{j=1}^N w_j (i_{i,j} - \hat{i}_{i,j})^2}{N - p_i}$，再求参数协方差矩阵：
   $$
   \operatorname{Cov}(\hat{\Theta}_{i,\text{WLS}}) = \hat{s}^2 \big(R_i^T W_i R_i\big)^{+}
   $$
   取对角线平方根即得每个参数的标准误差 `param_std`（SE），在 Fig. 4 中以 `yerr = 1.96 * theta2_std` 绘制 95% 置信区间误差棒。

### 3.3 5 种线性回归与基于 LM 算法的 MLPNN 训练器实现
1. **第一阶段 5 种回归器（`src/stage1_linear_regression.py`）**：
   由于增广矩阵 $R_i$ 最后一列已经包含常数项 `1`，代码中所有 `sklearn.linear_model` 估计器均显式设置 `fit_intercept=False`：
   - **LS**：`LinearRegression(fit_intercept=False)`
   - **Ridge**：`Ridge(alpha=0.001, tol=1e-8, fit_intercept=False)`
   - **LASSO**：`Lasso(alpha=0.001, tol=1e-8, max_iter=50000, fit_intercept=False)`
   - **Elastic Net**：`ElasticNet(alpha=0.001, l1_ratio=0.5, tol=1e-8, max_iter=50000, fit_intercept=False)`
   - **WLS**：`LinearRegression(fit_intercept=False).fit(R_i, y, sample_weight=weights)`
2. **第二阶段双后端 LM-MLPNN 训练器（`src/stage2_mlp_friction.py`）**：
   - **数据划分与归一化**：`create_train_test_val_split()` 按 `75% / 20% / 5%` 随机划分索引（默认 `seed=42`）。训练前自动将输入 $X = [q_2, q_3, q_4, q_5]$ 和目标残差 $y = r_i$ 按训练集极值线性映射到 `[-1, 1]`（与 `pyrenn.prepare_data` 完全一致），预测时由 `MLPFrictionModel.predict()` 自动反归一化回安培（$\text{A}$）单位。
   - **网络结构与激活函数**：最优结构 `OPTIMAL_ARCHITECTURE = (4, 20, 20, 10, 1)`，共 3 个隐藏层（总参数量 `741` 个），隐藏层全部采用双曲正切 **TanSig (`np.tanh`)**，输出层为纯线性变换。
   - **高速数值稳定 LM 核心实现**：
     论文提及的原生 `pyrenn 0.1` 库在样本量 $N \approx 5000$、参数量 $P = 741$ 时，采用纯 Python 逐样本循环构建雅可比并对非正定矩阵做 `np.linalg.inv`，耗时极长且在平台期容易死循环。为此，我们的 `train_mlp_lm()` 同时提供了两种模式：
     - `use_pyrenn_backend=True`：直接调用 `pyrenn.CreateNN` 与 `pyrenn.train_LM`（封装为 `_PyrennAdapterModel`，便于小样本交叉核对）；
     - `use_pyrenn_backend=False`（**默认生产模式**）：在 `_compute_jtj_and_gradient()` 中通过 `batch_size=1024` 的 L2 缓存友好分块，用纯向量化矩阵乘法精确累加全批量正规矩阵 $J^T J$ 和梯度 $g = J^T e$（数学结果与全量雅可比 100% 等价，且零巨型内存分配），再通过 `scipy.linalg.cho_factor` / `cho_solve` 对称正定 Cholesky 分解求解阻尼步长 $(J^T J + \mu I)\Delta w = -g$。每当试探步使误差下降（$E_{\text{new}} < E_{\text{curr}}$）则接受更新并令阻尼因子 $\mu \leftarrow \max(\mu / 10, 10^{-12})$，否则拒绝更新并令 $\mu \leftarrow \mu \times 10$（直至达到上限 `max_damp=1e12` 安全退出），同时支持多进程并行训练 8 种结构与 6 个关节。

### 3.4 高保真合成数据闭环与验收指标
当用户在没有实机数据的环境下测试二次开发代码时，`generate_synthetic_ur5_static_data(n_waypoints=650, samples_per_pose=10, seed=42)` 构造了一套物理真值完全已知的仿真闭环：
1. 在 UR5 关节限位内随机生成 `650` 个高持续激励路点，每路点生成 `10` 个采样点（共 `6500` 样本）；
2. 调用 `numerical_gravity_vector()` 对真实 DH 势能函数做中心差分，得到精确重力力矩 $G_i(q)$；
3. 叠加依赖 $(q_2, q_3, q_4, q_5)$ 的多关节平滑非线性耦合静摩擦力矩 $\tau_{fi}$；
4. 调用 `solve_motor_current_from_torque()` 对二次电机方程 $\tau_i = K_{2i} i_i^2 \operatorname{sign}(i_i) + K_{1i} i_i + K_{0i}$ 解析求逆得到理论电流，并注入**随姿态负载 $\cos(q_2)$ 变化的异方差高斯测量噪声**（基准噪声标准差约 `0.006 ~ 0.010 A`）。
5. **闭环验收标准**：在合成数据集上运行整套两阶段分离流程后（见 `results/tables/synthetic_table4_all_joints_final_rmse.md`），6 个关节的测试集 RMSE 均收敛至 `0.0046 ~ 0.0097 A`，恰好贴合所注入的不可约测量噪声底（Noise Floor），证明重力与摩擦分离估计完全无偏！

---

## 四、 外部数据接口与实机迁移指南：使用我自己采集的数据需要改哪些地方？

本节专门针对**“我已经从自己的 6 轴机械臂（UR5 或其他型号工业机器人）上采集了数据，该如何接入本项目跑出辨识模型？”**提供可直接落地的操作指南。

### 4.1 外部数据接口定义（格式、单位与采样要求）

本项目在 `src/data_loader.py` 中支持**两种常见的数据形态接入**：

#### 形态 A：已经筛选好的纯静态数据（与官方公开数据一致的三文件无表头 CSV，或单文件带表头 CSV）
- **当前默认直接支持的文件格式**（放入 `data/` 目录即可零代码修改直接运行）：
  - `data/Positions_reduced.csv`：形状为 `(N, 6)`，纯数值逗号分隔（无表头），6 列依次对应关节角 $q_1, q_2, q_3, q_4, q_5, q_6$。
  - `data/Efforts_reduced.csv`：形状为 `(N, 6)`，纯数值逗号分隔（无表头），6 列依次对应关节电机电流 $i_1, i_2, i_3, i_4, i_5, i_6$。
  - `data/Velocities_reduced.csv`（可选）：形状为 `(N, 6)`，6 列依次对应关节角速度 $\dot{q}_1 \sim \dot{q}_6$；若缺失该文件，`load_nottingham_ur5_csv()` 会自动填充全零矩阵。

#### 形态 B：实机采集的“连续运动 + 路点静止停顿”原始单表 CSV 日志（推荐标准表头规范）
如果您从 ROS / 示教器 / PLC 导出的是一整张带表头的原始时间序列 CSV（例如 `data/my_robot_raw_log.csv`），建议统一整理为以下标准表头列名：

| 字段类别 | 推荐标准表头列名 | 是否必需 | 维度 | 严格物理单位要求 | 常见单位错误提醒 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| 时间戳 | `timestamp` | 可选（推荐） | `1` 列 | **秒（$\text{s}$）** | 若控制器导出为毫秒（$\text{ms}$）或微秒（$\mu\text{s}$），需先除以 $10^3$ 或 $10^6$，或直接确认固定采样频率 `fs_hz`。 |
| 6 关节角度 | `q1, q2, q3, q4, q5, q6` | **必需** | `6` 列 | **弧度（$\text{rad}$）** | **严禁直接传入角度（$\text{deg}$）！** 若实机导出为度（$^\circ$），必须在加载时执行 `np.deg2rad(q_deg)`，否则 $\sin(q), \cos(q)$ 三角基将完全错乱！ |
| 6 关节电机电流 | `i1, i2, i3, i4, i5, i6` | **必需** | `6` 列 | **安培（$\text{A}$）** | 若驱动器导出为毫安（$\text{mA}$）需除以 $1000$；若导出为额定电流百分比（$\%$）需乘以额定电流换算为 $\text{A}$。 |
| 6 关节角速度 | `qd1, qd2, qd3, qd4, qd5, qd6` | 原始连续日志**必需**；纯静态表可选 | `6` 列 | **弧度每秒（$\text{rad/s}$）** | 若实机导出为 $\text{deg/s}$ 或 $\text{rpm}$，需换算为 $\text{rad/s}$（$1\;\text{rpm} = \frac{2\pi}{60}\;\text{rad/s}$）；若未记录速度列，可用 `np.gradient(pos, 1/fs_hz, axis=0)` 数值差分生成。 |
| 路点/姿态编号 | `pose_id` | 可选 | `1` 列 | 整数 ID (`0, 1, 2, ...`) | 若控制器已打好路点标签可直接传入 `StaticRobotDataset.pose_ids`；若无标签，代码会自动生成。 |
| 机器人 DH 长度参数 | 代码 `UR5PhysicalParams.a_m, d_m` | 更换机型时配置 | 各 `6` 项 | **米（$\text{m}$）** | 机器人手册上的 DH 表通常写毫米（如 `-425 mm`），填入代码时必须除以 `1000` 转为米（`-0.425`）。 |

#### 采样频率与稳态提取机制详解（`extract_steady_state_samples` 是如何工作的？）
- **采样频率与驻留时间匹配关系**：论文实机使用 **125 Hz**（采样间隔 $\Delta t = 8\;\text{ms}$），示教程序走 650 个大跨度路点，每个路点运动指令之间至少停顿 **$95\;\text{ms}$**（约 $11 \sim 12$ 个采样点）。
- 当您把包含“加速 $\to$ 匀速 $\to$ 减速到位 $\to$ 静止停顿 $\to$ 下一段运动”的原始连续数组传入 `extract_steady_state_samples(raw_positions, raw_velocities, raw_currents, fs_hz=..., vel_tol_rad_s=..., acc_tol_rad_s2=..., samples_per_pose=10)` 时，代码内部执行三步筛选：
  1. **逐时刻静力学判据**：计算差分角加速度 `acc = np.diff(vel, axis=0) * fs_hz`，标记出全 6 个关节同时满足 $|\dot{q}| \le \text{vel\_tol\_rad\_s}$ **且** $|\ddot{q}| \le \text{acc\_tol\_rad\_s2}$ 的布尔掩码 `is_static`；
  2. **连通静止段定位与最短驻留过滤**：找出所有连续为 `True` 的静止平台段 `[s, e)`，剔除长度小于 `samples_per_pose`（默认 `10` 个点）的瞬时过零点（例如正反转切换瞬间速度过零但并未真正停稳的伪静态点）；
  3. **居中稳态窗口截取与簇编号分配**：对每个合格静止平台，自动计算居中偏移 `offset = (seg_len - samples_per_pose) // 2`，只取平台**最中间的 `10` 个连续样本**，并为这 10 个样本打上同一个 `pose_counter` 编号存入 `pose_ids`，供第一阶段 WLS 计算该姿态下的真实传感器采样方差 $\sigma_j^2$！
  > **提示**：如果您的实机采样率不是 125 Hz（例如 `500 Hz` 或 `50 Hz`），只需相应调整 `fs_hz` 与 `samples_per_pose`（满足 $\text{samples\_per\_pose} \le \text{停顿秒数} \times \text{fs\_hz}$；通常每个姿态提取 `10 ~ 20` 个样本即可稳健估计簇内方差）。

#### 接入单文件带表头实机 CSV 的扩展示例（仅需在 `src/data_loader.py` 新增一个加载函数）
如果您的数据是上述单张带表头 CSV `data/my_robot_raw_log.csv`，只需在 `src/data_loader.py` 末尾添加如下 20 行辅助函数，并在 `scripts/run_all.py` 第 62 行把 `load_nottingham_ur5_csv(data_dir)` 替换为调用它即可：

```python
import pandas as pd

def load_custom_raw_csv(
    csv_path: Path | str,
    fs_hz: float = 125.0,
    angle_in_deg: bool = False,
    is_already_static: bool = False,
    samples_per_pose: int = 10,
) -> StaticRobotDataset:
    df = pd.read_csv(csv_path)
    pos = df[["q1", "q2", "q3", "q4", "q5", "q6"]].to_numpy(dtype=np.float64)
    cur = df[["i1", "i2", "i3", "i4", "i5", "i6"]].to_numpy(dtype=np.float64)
    vel_cols = ["qd1", "qd2", "qd3", "qd4", "qd5", "qd6"]
    vel = df[vel_cols].to_numpy(dtype=np.float64) if all(c in df.columns for c in vel_cols) else np.zeros_like(pos)

    if angle_in_deg:
        pos = np.deg2rad(pos)
        vel = np.deg2rad(vel)

    if not is_already_static:
        return extract_steady_state_samples(
            raw_positions=pos,
            raw_velocities=vel,
            raw_currents=cur,
            fs_hz=fs_hz,
            vel_tol_rad_s=1e-3,
            acc_tol_rad_s2=1e-2,
            samples_per_pose=samples_per_pose,
        )

    pose_ids = (
        df["pose_id"].to_numpy(dtype=np.int64)
        if "pose_id" in df.columns
        else infer_pose_clusters(pos, jump_threshold_rad=1e-2)
    )
    return StaticRobotDataset(positions=pos, velocities=vel, currents=cur, pose_ids=pose_ids, source_name="custom_real")
```

### 4.2 必须修改的文件与参数配置清单

下表汇总了将本项目迁移到您自己的数据集或不同型号机械臂时，所有可能需要调整的文件、函数/变量名及修改准则：

| 配置类别 | 所在文件路径 | 类 / 函数 / 变量名 | 当前默认值 | 何时需要修改及修改说明 |
| :--- | :--- | :--- | :--- | :--- |
| **外部 CSV 数据源路径** | `src/data_loader.py`<br/>`scripts/run_all.py` | `load_nottingham_ur5_csv(data_dir)`<br/>`pos_file / vel_file / eff_file` | `data/Positions_reduced.csv`<br/>`Velocities_reduced.csv`<br/>`Efforts_reduced.csv` | 若您的静态数据整理成同名无表头 6 列 CSV 覆盖放入 `data/`，**无需改任何代码**；若使用自定义带表头 CSV，按 4.1 节接入并在 `scripts/run_all.py`（以及 `run_stage1_gravity.py`、`run_stage2_friction.py`）中替换加载调用。 |
| **机器人 DH 参数与连杆质量** | `src/ur5_kinematics_gravity.py` | `UR5PhysicalParams`:<br/>`masses_kg`<br/>`a_m`, `d_m`<br/>`alpha_rad`<br/>`gravity_mps2` | UR5 Table I 标称值（长度已折算为 $\text{m}$，$g=9.81$） | 若您使用的是 **UR3 / UR10 / UR16e**（同构串联构型，关节扭转角 $\alpha_i$ 相同），重力三角基 $\phi_2 \sim \phi_5$ 数学结构**完全通用**，实机辨识甚至无需改动！若更换为**非 UR 构型**（如 PUMA / KUKA / ABB 球腕 6 轴机械臂，$\alpha_i$ 排列不同），需修改 `UR5PhysicalParams` 并按符号势能偏导重写 `compute_gravity_regressors()` 中的三角基列。 |
| **关节名称显示标签** | `src/ur5_kinematics_gravity.py` | `JOINT_NAMES` | `("shoulder pan joint / #1", ...)` | 影响 Table IV 输出的关节名显示，可按您机器人的关节命名习惯修改。 |
| **原始连续日志稳态提取参数** | `src/data_loader.py` | `extract_steady_state_samples()`:<br/>`fs_hz`<br/>`vel_tol_rad_s`<br/>`acc_tol_rad_s2`<br/>`samples_per_pose` | `fs_hz = 125.0`<br/>`vel_tol_rad_s = 1e-4`<br/>`acc_tol_rad_s2 = 5e-3`<br/>`samples_per_pose = 10` | `fs_hz` 必须改成您实机日志的真实采样率（Hz）；实机编码器若存在微小抖动噪声导致速度不为纯 0，可将 `vel_tol_rad_s` 放宽至 `1e-3 ~ 5e-3 rad/s`，`acc_tol_rad_s2` 放宽至 `1e-2 ~ 5e-2 rad/s^2`。 |
| **纯静态 CSV 位姿分簇阈值** | `src/data_loader.py` | `infer_pose_clusters()`:<br/>`jump_threshold_rad` | `1e-2` ($\approx 0.57^\circ$) | 用于无 `pose_id` 静态表的路点边界识别。若您采集的相邻路点步进角非常密集（小于 $0.5^\circ$），请将其调小（如 `2e-3`）。 |
| **WLS 方差防除零下界** | `src/stage1_linear_regression.py` | `estimate_sample_variances_ols()`:<br/>`min_variance` | `1e-6` | 防止某静止路点电流读数完全恒定（方差为 0）导致权重爆炸，一般保持 `1e-6 ~ 1e-8` 即可。 |
| **第一阶段线性回归正则化与容差** | `src/stage1_linear_regression.py`<br/>`scripts/run_all.py` | `run_stage1_all_methods()`:<br/>`alpha`<br/>`tol` | `alpha = 0.001`<br/>`tol = 1e-8` | 对应 Ridge / LASSO / Elastic Net 的惩罚系数 $\alpha_1,\alpha_2,\alpha_3$。若自采数据量较少或多重共线性强，可适当增大 `alpha`（如 `0.01`）。 |
| **数据集划分比例** | `src/data_loader.py`<br/>`scripts/run_all.py` | `create_train_test_val_split()`:<br/>`train_ratio`, `test_ratio`, `val_ratio`, `seed` | `0.75 / 0.20 / 0.05`<br/>`seed = 42` | 严格对应论文设定，可按需调整随机种子或验证集比例。 |
| **MLPNN 输入关节索引** | `src/stage2_mlp_friction.py` | `extract_mlp_inputs(positions)` | `pos[:, 1:5]`（即 $J_2 \sim J_5$，共 4 维） | 若您的机械臂基座倾斜安装（$J_1$ 也承受重力变化），可改为 `pos[:, 0:5]`（5 维输入），并同步把网络首层节点数从 `4` 改为 `5`！ |
| **MLPNN 网络结构与 LM 训练轮数** | `src/stage2_mlp_friction.py`<br/>`scripts/run_all.py` | `OPTIMAL_ARCHITECTURE`<br/>`TABLE3_ARCHITECTURES`<br/>`train_mlp_lm(..., epochs, dampfac, dampconst)` | `(4, 20, 20, 10, 1)`<br/>`epochs = 1000`<br/>`dampfac = 3.0`<br/>`dampconst = 10.0` | 快速调试时可通过命令行 `--epochs 300` 及 `--skip-table3` 将运行时间缩短至 1 分钟以内；正式出图建议保持 `1000` epochs。 |
| **Fig. 3 时长与 Fig. 7 绘图样本窗口** | `src/evaluation_plotting.py` | `plot_fig3_joint_angles(total_time_sec)`<br/>`plot_fig7_all_joints_tracking(start_sample, end_sample)` | `total_time_sec = 4782.0`<br/>`start_sample = 3000`<br/>`end_sample = 3250` | 接入自有数据后，将 `total_time_sec` 改为您的实际采集时长，将 `start_sample / end_sample` 改为您想重点观察的样本区间。 |

### 4.3 运行与验证完整操作步骤

> **环境要求提醒**：本项目在当前工作空间的 **`py311`** conda 环境中配置并测试通过（解释器路径 `D:\Softwares\anaconda3\envs\py311\python.exe`；若您在自己的机器上使用的是 `py310` 等环境，请确保该环境中已安装 `numpy scipy pandas scikit-learn matplotlib pytest`，可选安装 `pyrenn`，并将下方命令中的环境名替换为您的目标环境）。

#### 第一步：进入项目根目录并运行单元测试（确认环境与代码无误）
在 Windows PowerShell 中执行：

```powershell
cd "D:\Users\HJ\Documents\my_workspace\Dynamic Identification\Ahmadieh_2023_Static_Friction"

# 使用指定的 conda 环境运行全部 9 项单元测试（约 2 秒完成）
D:\Softwares\anaconda3\envs\py311\python.exe -m pytest tests -v
# （若您在自己的机器上激活了 conda 环境，如 conda activate py311 或 conda activate py310，可直接运行 python -m pytest tests -v）
```

#### 第二步：校验外部数据与稳态位姿分簇
将您的 CSV 数据放入 `data/` 目录后，先运行数据校验脚本：

```powershell
D:\Softwares\anaconda3\envs\py311\python.exe scripts/prepare_data.py
```
检查终端打印的 `Total static samples`（总静态样本数）、`Detected static poses`（识别出的静态路点个数，建议 $\ge 200$ 个空间姿态）以及 `Max |velocity|`（应接近 `0 rad/s`）。

#### 第三步：分阶段快速调试或一键全流程辨识
```powershell
# 方式 A：先单独跑第一阶段物理重力回归（不到 1 秒出结果，快速检查 DH 回归基与单位是否正确！）
D:\Softwares\anaconda3\envs\py311\python.exe scripts/run_stage1_gravity.py

# 方式 B：跳过耗时的 8 结构对比（Table III），直接用最优 4-20-20-10-1 网络训练全 6 关节静摩擦模型
D:\Softwares\anaconda3\envs\py311\python.exe scripts/run_stage2_friction.py --skip-table3 --epochs 1000

# 方式 C：完整运行论文全套实验（含 Stage 1 + Table III 8 种结构消融 + Table IV 全 6 关节评估）
D:\Softwares\anaconda3\envs\py311\python.exe -u scripts/run_all.py --epochs 1000
```

#### 第四步：去 `results/` 检查哪些图表和指标来判断建模是否成功？
运行结束后，按以下 4 个维度逐项核验 `results/` 目录中的产出：
1. **看 `results/tables/table2_linear_regression_rmse.md` 与 `fig5_stage1_current_comparison.png`（验证物理重力模型是否正常）**：
   - 第一阶段仅靠重力公式就应当捕捉到电流变化的**主趋势台阶**（对于 UR5 量级的机械臂，第一阶段平均 RMSE 通常在 `0.05 ~ 0.15 A` 之间，主承重关节 $J_2$ 在 `0.15 ~ 0.25 A` 左右）。如果第一阶段 RMSE 高达 `1.0 A` 以上或曲线与真实数据完全反相，说明**关节角单位误用了角度（deg）**或**关节零位偏置/正方向定义与标准 UR5 DH 不一致**。
2. **看 `results/figures/fig4_wls_theta2_uncertainty.png`（验证激励充分性与参数可辨识性）**：
   - 检查柱状图顶部的橙色 95% 置信区间误差棒（$\pm 1.96\,\text{SE}$）。正常情况下，误差棒长度应当远小于柱高（一般占主要参数幅值的 $1\% \sim 5\%$ 以内）。如果某个参数的误差棒比柱子本身还长且跨越 0 点，说明采集轨迹没有充分激励该重力基函数（参见第五节 FAQ 1）。
3. **看 `results/tables/table3_mlp_architecture_comparison.md`（验证神经网络容量与过拟合情况）**：
   - 检查 `4,20,20,10,1` 结构的 `Train_RMSE`、`Test_RMSE` 和 `Val_RMSE` 是否处于同一量级（例如 `0.0090 / 0.0102 / 0.0101`）。若 `Train_RMSE` 很小但 `Test_RMSE` 和 `Val_RMSE` 飙升数倍，说明路点数量太少导致过拟合，应换用参数更少的 `4,15,15,10,1` 或 `4,20,10,1` 结构。
4. **看 `results/tables/table4_all_joints_final_rmse.md`、`fig6_j3_regression_scatter.png` 与 `fig7_all_joints_static_model.png`（最终端到端验收）**：
   - **Table IV**：叠加 MLPNN 静摩擦补偿后，各关节 `Test_RMSE` 应较第一阶段大幅下降 **85% ~ 95%**（理想情况下手腕/肘部关节降至 `< 0.005 A`，肩部主承重关节降至 `~ 0.010 A`）。
   - **Fig. 6**：散点应紧密排列在对角线 $Y = T$ 上，拟合斜率接近 `1.00`，截距接近 `0.0000`，相关系数 **`R > 0.999`**。
   - **Fig. 7**：蓝色虚线（`Estimated`）与黑色实线（`Real data`）在各个静态姿态台阶及簇内细节上应几乎完全重合，无明显系统性台阶偏差。

---

## 五、 常见问题排查（FAQ）

### Q1：第一阶段回归参数幅值异常巨大、矩阵接近奇异，或者 Fig. 4 误差棒极长怎么办？
- **根本原因**：**姿态覆盖不足（缺乏持续激励 / Persistency of Excitation）**。例如：采集数据时手腕关节 $J_4, J_5$ 一直保持固定角度没动，那么 Eq. (15) 中 $\phi_2(q)$ 的 $\cos(q_2+q_3)\cos(q_4)\sin(q_5)$ 与 $\cos(q_2+q_3)$ 就会退化成完全共线的两列，导致 $R_i^T R_i$ 秩亏奇异！
- **解决与调参建议**：
  1. **补采多轴联动路点**：规划采集轨迹时，务必让 $J_2, J_3, J_4, J_5$ 四个关节在各自工作空间内**同时发生大范围组合变化**（建议至少覆盖 $200 \sim 650$ 个随机或拉丁超立方采样的空间姿态）；
  2. **若无法补采数据**：先检查您的数据中是否有某几个关节全程锁定不动；若有，可在第一阶段改用带 $L_2$ 正则化的 **Ridge Regression**（将 `alpha` 从 `0.001` 调大到 `0.01 ~ 0.1`）替代无正则项的 OLS/WLS，防止共线列参数发散，或者在 `compute_gravity_regressors()` 中临时删去退化为常数的冗余列。

### Q2：实机某个静止姿态下传感器做了强滤波或量化死区，10 个连续样本读数一模一样（方差 $\sigma_j^2 = 0$），WLS 会不会报除零错误（`ZeroDivisionError / NaN`）？
- **代码内置防护**：**不会报错！** 我们在 `src/stage1_linear_regression.py` 的 `estimate_sample_variances_ols()` 中已经设计了双重保护：
  1. 簇方差不仅考虑簇内抖动方差 `within_var`，还融合了该姿态相对物理重力模型的局部残差均方值 `0.5 * within_var + 0.5 * pose_mse`；
  2. 最后通过 `sigma2 = np.maximum(pose_var[inverse_idx], min_variance)` 强制施加了方差下界（默认 `min_variance = 1e-6`）。
- **调参建议**：如果您的实机控制器对电流输出做了极强的滑动平均滤波，导致个别姿态的 `sigma2` 触底到 `1e-6` 从而获得过大的相对权重，您可以将 `estimate_sample_variances_ols()` 中的 `min_variance` 调高至实机电流传感器的固有底噪方差平方（例如传感器噪声约 $2\;\text{mA}$，则设 `min_variance = (2e-3)**2 = 4e-6`）。

### Q3：为什么接入我自己的连续采集日志后，第一阶段和第二阶段的拟合精度都很差，台阶边缘出现很多毛刺？
- **根本原因**：**稳态判定阈值过松，或者到位后停顿时间不足，导致运动加减速过渡段（$\dot{q} \neq 0$ 或机械臂末端仍在弹性余振）的数据混入了静态样本！** 一旦混入动态数据，动态惯性力矩 $M(q)\ddot{q}$ 和动摩擦力就会污染静态标签，而静态模型的输入里根本没有速度与加速度，任何神经网络都无法拟合同一姿态下因不同加减速产生的不同电流。
- **排查与调参建议**：
  1. **收紧稳态阈值**：在调用 `extract_steady_state_samples()` 时，逐步收紧 `vel_tol_rad_s`（如从 `5e-3` 收紧到 `5e-4 rad/s`）和 `acc_tol_rad_s2`（收紧到 `5e-3 rad/s^2`）；
  2. **丢弃到位初期的阻尼振荡段**：工业机械臂急停到位后的前 $50 \sim 150\;\text{ms}$ 往往存在谐波减速器柔性余振。实机示教编程时建议在每个路点设置 **`0.3 ~ 0.5 s` 的充足停顿时间**；由于我们的 `extract_steady_state_samples()` 采用 `offset = (seg_len - samples_per_pose) // 2` **取静止段正中间窗口**的策略，停顿时间越充裕，截取到的中间 10 个样本就越纯净！

### Q4：第二阶段 LM 算法训练 MLPNN 收敛慢、提前停止在较高的 RMSE，或者不同随机种子结果波动怎么办？
- **原因分析**：Levenberg–Marquardt (LM) 是强局部二阶优化算法，具有极快的局部二次收敛速度，但对初始权重（特别是深层 `tanh` 网络是否进入饱和区）较为敏感；若初始阻尼因子 `dampfac` 不合适或某次随机初始化落入平坦鞍点，阻尼因子 $\mu$ 连续乘以 `10` 触及 `max_damp` 就会提前终止。
- **解决与调参建议**：
  1. **尝试多随机种子重启（Multi-start）**：调用 `train_mlp_lm(..., seed=...)` 时尝试 2~3 个不同的 `seed`（如 `42, 100, 2023`），选取验证集 `Val_RMSE` 最低的模型；
  2. **调整初始阻尼系数**：在 `train_mlp_lm()` 中将 `dampfac` 从默认的 `3.0` 调小为 `0.1` 或 `1.0`，并可将 `dampconst` 从 `10.0` 调缓为 `5.0`，让阻尼自适应步长过渡更平滑；
  3. **检查进程并发数**：Windows 下多进程同时跑 BLAS 容易争抢 CPU 缓存，本项目已在 `src/stage2_mlp_friction.py` 顶部强制设置 `OMP_NUM_THREADS="1"` 并默认限制进程池 `max_workers <= 4`，请勿在外部将其改回多线程并发。

### Q5：为什么最终结果（Table IV）中，主承重关节（$J_1, J_2$）的 RMSE 明显比肘部与手腕关节（$J_3 \sim J_6$）高？这是正常的吗？
- **首先判断是否为正常物理现象**：
  - **如果是 `0.008 ~ 0.012 A` 对比 `0.002 ~ 0.004 A`，这是完全正常的物理规律！** 论文第 3301 页第 IV-C 节专门指出了这一现象：*"The training RMSEs for the first two joints $J_1$ and $J_2$ are slightly higher than for the remaining joints. This is mainly because they are acting as the main lifting joints and are, therefore, affected more by other joints' forces and torques."*
  - 从相对误差看，$J_2$ 的工作电流跨度高达 `7.0 A`（从 `-5.13 A` 到 `+1.89 A`），`0.009 A` 的 RMSE 相对满量程误差其实**不到 `0.15%`**（相关系数高达 $R = 0.99998$）！
- **什么情况下属于异常需要排查？**
  - **情况 1：$J_1$ 的误差异常偏大（例如 $> 0.03\;\text{A}$）**：在标准水平底座安装下 $G_1(q)=0$，且当前 MLPNN 输入仅用了 $[q_2, q_3, q_4, q_5]$。如果您的机械臂**底座存在安装倾角**（不是严格水平），或者基座线缆拖拽力与 $J_1$ 自身转角 $q_1$ 强相关，那么第一阶段既没有 $q_1$ 重力项、第二阶段输入也没有 $q_1$，就会导致 $J_1$ 欠拟合。**修复方法**：修改 `src/stage2_mlp_friction.py` 中的 `extract_mlp_inputs()`，将 $q_1$ 加入输入特征（即 `pos[:, 0:5]`），并将网络结构改为 `(5, 20, 20, 10, 1)`。
  - **情况 2：来回往返同一路点时 $J_2$ 出现成对的“正负双值分裂”误差**：静摩擦在静止粘滞区（Stick Zone）的大小和方向与**到达该路点前的运动接近方向（$\operatorname{sign}(\dot{q}_{\text{approach}})$，即磁滞/摩擦迟滞效应）**有关。如果您的示教程序从完全相反的方向多次进入同一个路点，同一角度 $q$ 会对应两个不同的静摩擦平衡电流。**改进思路（二次开发方向）**：在 `extract_steady_state_samples()` 提取静态段时，额外记录进入静止段前 $100\;\text{ms}$ 的各关节运动方向符号 $\operatorname{sign}(\dot{q}_{\text{prev}})$，拼接到 MLPNN 的输入层中，即可进一步消除方向迟滞误差！
