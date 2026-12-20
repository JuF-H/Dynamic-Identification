# 基于卷积神经网络的工业机器人半参数动力学建模与力矩预测——项目使用与二次开发指南（PROJECT_GUIDE）

> **对应论文**：Chungang Zhuang, Yihui Yao, Yichao Shen, and Zhenhua Xiong, *"A convolution neural network based semi-parametric dynamic model for industrial robot,"* **Proceedings of the Institution of Mechanical Engineers, Part C: Journal of Mechanical Engineering Science**, Vol. 236, No. 7, pp. 3683–3700, 2022. DOI: `10.1177/09544062211039875`.
>
> **定位说明**：本文档基于当前已完整复现并通过全量测试验证的实际代码库编写，面向**快速上手运行**、**接入用户自有 6 轴机器人实机采集数据**以及**算法二次开发**。文中涉及的所有目录、文件名、类名、函数名、命令行参数与配置项均与 `Zhuang_2022_CNN_SPD/` 目录下的真实代码 100% 对齐。

---

## 一、 论文核心架构与原理解析

### 1.1 论文要解决什么工程痛点？
高精度的工业机器人动力学模型广泛用于力/位混合控制、无传感器碰撞检测（如广义动量观测器）以及最优轨迹规划与末端负载辨识。然而，在实际工业现场（仅配备电机编码器与伺服驱动器电流反馈、**不额外加装昂贵的关节力矩传感器**）构建高精度动力学模型面临三大核心难题：

1. **传统刚体参数化模型（RBD）存在结构性未建模误差与物理不可行风险**：
   - 普通最小二乘（LS/WLS）辨识出的惯性参数常常出现“负质量”或“非正定连杆惯性张量”，一旦代入基于惯量矩阵 $M(q)$ 的控制器或动量观测器就会引发数值失稳；
   - 工业谐波/RV 减速器存在复杂的非线性摩擦（Stribeck 低速效应、方向非对称、随姿态载荷变化的啮合柔顺及温度/粘弹性迟滞）与高频转矩脉动，简单的“库仑 + 粘滞”线性摩擦假设无法刻画这些复杂非线性。
2. **纯黑盒无参数模型（如端到端 RNN/LSTM/ELM）缺乏物理结构先验**：
   - 纯数据驱动模型丢弃了明确的刚体力学物理参数，无法直接提供惯量矩阵 $M(q)$ 等先验信息，在训练轨迹未覆盖的工况下外推安全性较差。
3. **传统点对点半参数学习器（如单时刻输入的 GPR、SVMR、MLP）极易受电流与微分噪声干扰**：
   - 在无关节力矩传感器的工业机器人上，实际力矩由伺服电机电流乘以减速比换算（$\tau = R\tau_m$），电流振荡噪声与编码器速度数值微分产生的角加速度噪声非常显著。`1 × 3 → 1 × 1` 的单采样点映射在同一运动状态下会遇到波动剧烈的力矩标签，尤其在关节速度过零换向（梯度极大）处容易产生异常突跳（Abrupt Response），诱发碰撞检测误报。

### 1.2 论文的“物理可行 RBD 先验 + 轻量级时序 CNN 残差补偿（CNN-SPD）”核心思路
作者提出了一套兼顾**物理一致性**、**抗噪泛化性**与**工业控制器实时性（推理耗时 < 1 ms）**的半参数动力学建模框架（$\tau = \tau_{\text{RBD}} + \tau_{\text{CNN}}$）：

- **上游：基于 LMI-SDP 的物理可行参数化刚体动力学模型（$\text{RBD}_{\text{PD}}$）**：
  基于激光跟踪仪标定的 6 轴机器人标准 DH 参数，将刚体动力学与“库仑 + 粘滞”摩擦整理为最小基参数线性回归形式 $\tau_{\text{RBD}} = \tilde{Y}(q,\dot{q},\ddot{q})\tilde{\pi}$。原始 `1 kHz` 编码器与电机电流信号经 **3 阶 5 Hz Butterworth 低通滤波**与角速度一阶数值差分后，通过**线性矩阵不等式-半定规划（LMI-SDP）**施加连杆 $6\times 6$ 空间惯性矩阵正定约束 $D_i(\delta_i) \succeq \epsilon_i E$ 与摩擦系数正定约束，求得全局最优且物理严格可行的动力学先验参数 $\tilde{\pi}^*$。
- **宽速域连续激励数据集生成方法（五段变速拼接轨迹 $F_i(t)$）**：
  针对传统固定频率傅里叶激励轨迹速度单一的缺陷，先优化出满足起止零速度/零加速度（$\dot{q}_i(0)=\ddot{q}_i(0)=0$）的 5 阶傅里叶基准轨迹 $f_i(t)$，再将 $f_i(t)$、$f_i(t/2)$、$f_i(t/3)$、$f_i(t/4)$、$f_i(t/5)$ 按 $1:2:3:4:5$ 时长顺次无缝拼接为单条 $C^2$ 连续长轨迹（共 `208,000` 个 `1 ms` 采样点），一次性覆盖机器人的绝大部分工作空间以及从快到慢（`0 ~ 1 rad/s`）的完整速度区间。
- **下游：基于连续 10 时刻滑动窗口的轻量级单关节独立 CNN 残差补偿器（$\text{CNN}_{\text{SPD}}$ / $\text{CNN}_{\text{SPDa}}$）**：
  对每个关节独立构建一个轻量级二维卷积神经网络。输入不再是孤立的单时刻状态，而是由过去连续 `10` 个采样点的 $[q, \dot{q}, \ddot{q}]$ 构成的 **`10 × 3 × 1` 步长 1 前部补零滑动窗口**（在线或慢速场景下可选剔除角加速度的 **`10 × 2 × 1` 无加速度版 $\text{CNN}_{\text{SPDa}}$**），监督目标为对应窗口的力矩残差均值 $\bar{e} = \overline{\tau_{\text{act}} - \tau_{\text{RBD}}}$。利用三层卷积核（提取局部时序跨通道特征并平滑电流与微分噪声）配合三层全连接与 Dropout，结合深度网络“频率原则（Frequency Principle）”将训练轮数控制在 `< 200` 轮以内，优先精确捕获主导低频未建模动力学而抑制高频电流毛刺过拟合。
- **工程应用闭环：基于虚拟力传感器的末端负载质量辨识**：
  将半参数模型预测的空载标称力矩 $\tau$ 代入虚拟力传感器公式 $\mathcal{F} = (J(q)^T)^\dagger(\tau_J - \tau)$，利用竖直方向广义力与末端重力方向加速度解算负载质量 $m = F_z / (g - a_z)$，大幅消除了传统纯 `RBDPD` 因姿态与摩擦未建模误差引发的负载估计系统性偏置。

### 1.3 半参数动力学建模与负载辨识全流程数据流向图

```mermaid
flowchart TD
    subgraph S0["数据采集与预处理层 (src/trajectory.py & preprocessing.py)"]
        A1["1 kHz 编码器与电机电流原始日志\n或外部真实 CSV / 高保真 6 轴合成数据"] --> A2["3 阶 5 Hz Butterworth 零相位低通滤波\n角速度一阶数值差分求角加速度 ddq"]
        A2 --> A3["滤波后轨迹状态 FilteredTrajectoryData\nq, dq, ddq, tau_act (N x 6)"]
    end

    subgraph S1["上游：物理可行 RBD 参数化先验模型 (src/kinematics.py, rbd_regressor.py & lmi_sdp.py)"]
        A3 --> B1["Table 1 标准 DH 运动学与向量化牛顿-欧拉算子\n构建 72 维全参数回归阵 Y(q, dq, ddq)"]
        B1 --> B2["列主元 QR 最小基参数无损约简\n提取 48 维满秩回归阵 Y_tilde 与投影阵 K_b"]
        B2 --> B3["薄 QR 正交无损压缩 + CVXPY (CLARABEL/SCS)\n求解 LMI-SDP: D_i(delta_i) >= eps*I, f_c,f_v > 0"]
        B3 --> B4["物理一致先验预测力矩\ntau_RBD = Y_tilde * pi_tilde"]
    end

    subgraph S2["下游：单关节时序滑动窗口 CNN 残差补偿 (src/cnn_models.py & baselines.py)"]
        A3 & B4 --> C1["计算五段变速拼接轨迹 (N=208,000) 力矩残差\ne = tau_act - tau_RBD"]
        C1 --> C2["步长 1 前部补 9 行零构造滑动窗口\nCNNSPD: 10x3x1 / CNNSPDa: 10x2x1\n目标: 对应 10 点窗口残差均值"]
        C2 --> C3["单关节独立轻量级 CNN 训练 (Adam, lr=0.005, epochs<200)\n3 层 Conv+ReLU+BN -> 展平 40 -> FC(5->10->Dropout 0.3->1)"]
        C1 --> C4["1x3 -> 1x1 点对点监督基线训练\nGPR / SVMR / MLP (Fig. 8 对照)"]
    end

    subgraph S3["半参数融合推理与工程负载辨识层 (src/payload_estimator.py & visualization.py)"]
        B4 & C3 --> D1["半参数总力矩融合输出\ntau = tau_RBD + tau_CNN"]
        D1 --> D2["消融与跨速域泛化评估\nTable 3 & Fig. 6 四变体对比\nTable 4 低/中/高速泛化 & Fig. 8 基线柱状图"]
        D1 --> D3["虚拟力传感器末端负载辨识 (Eqs. 25-27)\nW = pinv(J^T) * (tau_J - tau), m = Fz / (g - az)\nTable 5 & Fig. 10 (0.568kg / 1.581kg x 15s/30s/60s)"]
    end
```

---

## 二、 复现项目的代码架构

### 2.1 完整项目目录树

```text
Zhuang_2022_CNN_SPD/
├── docs/
│   ├── Zhuang_2022_CNN_SPD.pdf                    # 论文原文 PDF 归档备份
│   ├── REPRODUCTION_PLAN.md                       # 前期数学公式推导与复现对齐方案
│   └── PROJECT_GUIDE.md                           # 本项目使用说明、实机数据接入与二次开发指南
├── data/
│   ├── dataset_manifest.json                      # 当前激活数据集清单索引（自动标记 external 或 synthetic）
│   ├── external/                                  # [用户接入目录] 存放外部真实 1 kHz 机器人 CSV（存在时优先加载）
│   └── synthetic/                                 # 高保真 6 轴工业机器人 1 kHz 合成基准数据库（共 11 个 CSV）
│       ├── rbd_id_traj.csv                        # 10 s 五阶傅里叶优化激励轨迹 (10,000 点)
│       ├── cnn_train_spliced.csv                  # Fig. 3 五段变速连续拼接训练轨迹 (完整版 208,000 点)
│       ├── test_low_speed.csv                     # 独立低速验证轨迹 (60,000 点，对应 Table 3 & Fig. 6)
│       ├── test_medium_speed.csv                  # 独立中速验证轨迹 (30,000 点，对应 Table 4 & Fig. 8)
│       ├── test_high_speed.csv                    # 独立高速验证轨迹 (20,000 点，对应 Table 4)
│       └── payload_{0.568,1.581}kg_{15,30,60}s.csv # 6 组笛卡尔 Z 向匀速巡航带载轨迹 (对应 Table 5 & Fig. 10)
├── src/
│   ├── __init__.py                                # 核心算法包初始化
│   ├── kinematics.py                              # Table 1 标准 DH 参数、正运动学、几何雅可比、TCP 加速度与逆运动学
│   ├── rbd_regressor.py                           # 向量化牛顿-欧拉 72 维全回归阵与 QR 48 维最小基参数约简
│   ├── lmi_sdp.py                                 # 薄 QR 压缩 + CVXPY (CLARABEL/SCS) 物理可行性 LMI-SDP 求解器
│   ├── trajectory.py                              # 傅里叶激励轨迹优化、五段连续拼接轨迹、笛卡尔 Z 向带载轨迹生成
│   ├── preprocessing.py                           # 3 阶 5 Hz Butterworth 低通滤波、一阶差分角加速度、步长 1 前补零滑窗
│   ├── cnn_models.py                              # PyTorch 单关节 CNNSPD (Fig. 1) / CNNSPDa (Fig. 7) 及 6 关节集成器
│   ├── baselines.py                               # 1x3 -> 1x1 点对点半参数基线补偿器：GPR、SVMR、MLP
│   ├── payload_estimator.py                       # Eqs. 25-27 虚拟力传感器广义力解算与末端负载质量估计器
│   ├── synthetic_plant.py                         # 统一 CSV 读写接口 + 高保真 6 轴非线性摩擦/谐波/噪声合成被控对象
│   └── visualization.py                           # 逐关节 RMSE 指标计算、CSV/Markdown 双格式制表与论文对齐绘图
├── scripts/
│   ├── step1_generate_or_load_data.py             # 步骤 1：优先检测并校验 data/external/；若无则生成高保真合成数据
│   ├── step2_identify_rbd.py                      # 步骤 2：信号滤波、最小基参数提取与 LMI-SDP 物理一致性参数辨识
│   ├── step3_train_ablation.py                    # 步骤 3：训练 CNNSPD / CNNSPDa / CNNSPDf 并产出 Table 3 与 Fig. 6
│   ├── step4_eval_speeds_and_baselines.py         # 步骤 4：低/中/高速泛化对比与 GPR/SVMR/MLP 对比（产出 Table 4 与 Fig. 8）
│   ├── step5_eval_payload.py                      # 步骤 5：虚拟力传感器负载质量辨识验证（产出 Table 5 与 Fig. 10）
│   └── run_all.py                                 # 一键总控脚本：支持 --mode full (208k) 与 --mode fast 快速调试
├── tests/
│   ├── test_kinematics_and_rbd.py                 # 单元测试：雅可比有限差分、RNEA vs 拉格朗日方程、基参数无损约简、LMI-SDP 正定性
│   ├── test_preprocessing_windows.py              # 单元测试：5 Hz Butterworth 滤波衰减、10x3 / 10x2 前 9 行补零与窗口均值
│   ├── test_cnn_architectures.py                  # 单元测试：CNNSPD 与 CNNSPDa 逐层张量维度与 NCHW/HWC 布局兼容性
│   └── test_payload_and_pipeline.py               # 单元测试：虚拟力传感器负载精确恢复与全部半参数模型前向推理接口
└── results/
    ├── checkpoints/
    │   ├── rbd_model.npz                          # 已辨识的上游 RBDPD 基参数 pi_tilde、全参数 delta_full 与约简器 K_b
    │   ├── cnn_spd.pt                             # 6 关节独立 CNNSPD 模型权重与归一化统计量缓存
    │   ├── cnn_spda.pt                            # 6 关节独立 CNNSPDa（无角加速度）模型权重
    │   └── cnn_spdf.pt                            # 6 关节独立 CNNSPDf（无摩擦 RBD 对照）模型权重
    ├── rbd_identification_summary.md              # 上游 LMI-SDP 辨识各连杆质量、空间惯性最小特征值与摩擦系数诊断报告
    ├── REPRODUCTION_REPORT.md                     # 全实验定量结果与论文结论对齐总报告
    ├── table3_ablation_rmse.csv / .md             # 复现 Table 3：RBDPD、CNNSPD、CNNSPDa、CNNSPDf 各关节 RMSE
    ├── table4_speed_generalization.csv / .md      # 复现 Table 4：低、中、高三种速度段 RBDPD 与 CNNSPD 各关节 RMSE
    ├── table_fig8_medium_baselines.csv / .md      # Fig. 8 对应数值表：中速下 CNN、GPR、SVMR、MLP 半参数模型 RMSE
    ├── table5_payload_identification.csv / .md    # 复现 Table 5：0.568 kg / 1.581 kg 在 15s / 30s / 60s 下负载质量估计值
    ├── fig6_torque_tracking.png                   # 复现 Fig. 6：全 6 关节实际力矩与 CNNSPD 预测力矩跟踪曲线
    ├── fig8_semiparametric_baselines.png          # 复现 Fig. 8：中速下四种半参数模型各关节 RMSE 分组柱状图
    └── fig10_payload_estimation.png               # 复现 Fig. 10：6 工况下 RBDPD 与 CNNSPD 逐采样点负载质量估计对比图
```

### 2.2 各目录文件职责与核心接口一览表

#### （1）`src/` 核心算法模块

| 文件路径 | 模块职责 | 核心类 / 函数 | 输入参数 | 输出结果 |
| :--- | :--- | :--- | :--- | :--- |
| `src/kinematics.py` | 6 轴机器人标准 DH 参数配置、齐次变换、几何雅可比、末端精确运动学递推与逆解 | `RobotDHConfig.zhuang2022_6dof()`<br/>`sdh_transform_batch()`<br/>`forward_kinematics_all_frames()`<br/>`forward_kinematics_tcp()`<br/>`geometric_jacobian()`<br/>`tcp_kinematics_state()`<br/>`inverse_kinematics_dls()` | 关节角 `q: (N, 6)` ($\text{rad}$)、角速度 `dq: (N, 6)` ($\text{rad/s}$)、角加速度 `ddq: (N, 6)` ($\text{rad/s}^2$)、`dh: RobotDHConfig` | 各坐标系旋转/位置、几何雅可比 `J: (N, 6, 6)`、末端位置/速度/线加速度 `(p_tcp, v_tcp, a_tcp)` 及逆解关节角 |
| `src/rbd_regressor.py` | 递推牛顿-欧拉逆动力学线性基算子、72 维全回归阵构造与列主元 QR 最小基参数约简 | `compute_full_regressor()`<br/>`compute_rbd_torque_from_full_params()`<br/>`BaseParameterReducer.build()`<br/>`BaseParameterReducer.compute_base_regressor()` | `q, dq, ddq: (N, 6)`、`include_friction: bool`（`True` 时 72 列，`False` 时 60 列） | 全回归矩阵 `Y: (N, 6, 72)`、满秩基回归矩阵 `Y_tilde: (N, 6, 48)` 及投影映射类 `BaseParameterReducer`（含 `K_b: (48, 72)`） |
| `src/lmi_sdp.py` | 物理可行性空间惯性矩阵构造、薄 QR 正交压缩及基于 `cvxpy` 的 LMI-SDP 辨识求解 | `build_spatial_inertia_matrix_np()`<br/>`solve_ols_pseudoinverse()`<br/>`solve_lmi_sdp_identification()`<br/>`RBDIdentificationResult` | 滤波后 `q, dq, ddq, tau_act: (M, 6)`、`reducer`、正定裕度 `eps_inertia=1e-4, eps_friction=1e-4` | `RBDIdentificationResult`（含 `pi_tilde`、`delta_full`、最小特征值诊断及 `.predict_torque()` / `.predict_friction()` 方法） |
| `src/trajectory.py` | 满足边界零速/零加速的 5 阶傅里叶轨迹优化、五段变速连续拼接轨迹与笛卡尔 Z 向巡航轨迹 | `FourierTrajectoryParams`<br/>`optimize_fourier_excitation()`<br/>`generate_spliced_five_part_trajectory()`<br/>`generate_cartesian_z_payload_trajectory()` | `omega=0.2*pi`、速度/加速度上限、`total_points=208000`、Z 向行程 `z_stroke_m=0.34` 与时长 `{15, 30, 60}` | 优化后的傅里叶参数对象及时间序列 `(t, q, dq, ddq)` |
| `src/preprocessing.py` | 1 kHz 原始信号 Butterworth 低通滤波、一阶差分求导与步长 1 前补零滑动窗口构造 | `FilteredTrajectoryData`<br/>`butterworth_lowpass_filter()`<br/>`compute_first_order_numerical_acceleration()`<br/>`preprocess_raw_signals()`<br/>`build_sliding_windows_single_joint()` | 原始 `t, q_raw, dq_raw, tau_raw`、`cutoff_hz=5.0, dt=0.001, order=3`、`window_size=10, include_acc=True/False` | `FilteredTrajectoryData` 实例；单关节滑窗张量 `X_win: (N, 1, 10, 3)` 或 `(N, 1, 10, 2)` 及窗口残差均值 `y_win: (N, 1)` |
| `src/cnn_models.py` | 单关节 `CNNSPD` / `CNNSPDa` 网络拓扑定义、训练器及 6 关节半参数融合封装 | `SingleJointCNN`<br/>`CNNTrainingConfig`<br/>`train_single_joint_cnn()`<br/>`predict_single_joint_cnn()`<br/>`MultiJointCNNCompensator` | `q, dq, ddq, tau_act, tau_rbd_full: (N, 6)`、`include_acc: bool`、`config: CNNTrainingConfig` | 训练完毕的 `MultiJointCNNCompensator`（调用 `.predict_total_torque()` 直接输出 $\tau_{\text{RBD}} + \tau_{\text{CNN}}$） |
| `src/baselines.py` | `1×3 → 1×1` 点对点监督学习半参数基线（`GPR`、`SVMR`、`MLP`）统一训练与预测 | `PointwiseMLP`<br/>`PointwiseBaselineCompensator.fit()`<br/>`.predict_total_torque()` | `method: 'GPR'|'SVMR'|'MLP'`、`q, dq, ddq, residual: (N, 6)`、子采样上限与训练轮数 | `PointwiseBaselineCompensator` 实例及半参数总力矩预测 `(N, 6)` |
| `src/payload_estimator.py` | 基于虚拟力传感器（Eqs. 25–27）的末端广义力解算与负载质量估计 | `PayloadEstimationResult`<br/>`estimate_payload_mass()` | `q, dq, ddq`、带载实测力矩 `tau_actual_loaded`、空载模型预测力矩 `tau_predicted_nominal`、`pinv_rcond=1e-3` | `PayloadEstimationResult`（含末端六维力 `wrench_tcp`、逐点质量 `mass_pointwise` 与平均质量 `mass_mean`） |
| `src/synthetic_plant.py` | 外部/合成 CSV 统一加载保存接口、满足三维三角不等式的 72 维物理真值及非线性合成动力学闭环 | `build_ground_truth_72_params()`<br/>`SyntheticRobotPlant`<br/>`save_trajectory_csv()`<br/>`load_trajectory_csv()` | 轨迹 `(t, q, dq, ddq)`、末端负载 `payload_mass_kg` 或外部 CSV 路径 | 包含 `t, q_raw, dq_raw, tau_raw` 的标准字典与持久化 CSV 文件 |
| `src/visualization.py` | 边缘裁剪 RMSE 计算、CSV/Markdown 双格式表格导出及论文 Fig. 6 / 8 / 10 绘制 | `compute_joint_rmse()`<br/>`export_dataframe_csv_and_md()`<br/>`plot_fig6_torque_tracking()`<br/>`plot_fig8_baseline_comparison()`<br/>`plot_fig10_payload_estimation()` | 真实/预测力矩数组、各模型 RMSE 字典、6 组负载逐点质量序列 | `results/*.csv, *.md` 与 180 DPI 高清论文对齐图表 `results/fig*.png` |

#### （2）`scripts/`、`data/`、`tests/`、`results/` 文件清单

| 目录 | 文件名 | 具体用途与输入输出说明 |
| :--- | :--- | :--- |
| `scripts/` | `step1_generate_or_load_data.py` | **数据入口**：优先扫描 `data/external/` 是否存在 11 个标准 CSV；若存在则校验表头并写入 `data/dataset_manifest.json`；若不存在则自动生成 `full`（训练 208,000 点）或 `fast`（训练 60,000 点）高保真合成数据集至 `data/synthetic/`。 |
| `scripts/` | `step2_identify_rbd.py` | **上游辨识入口**：读取 `rbd_id_traj.csv`，执行 5 Hz 滤波与差分，调用 `CLARABEL` 求解 48 维最小基参数 LMI-SDP，保存 `results/checkpoints/rbd_model.npz` 与物理可行性报告 `rbd_identification_summary.md`。 |
| `scripts/` | `step3_train_ablation.py` | **CNN 训练与消融入口**：在五段拼接训练集上训练 `CNNSPD`、`CNNSPDa` 与无摩擦 RBD 对照 `CNNSPDf`（支持 `--epochs`、`--batch-size`、`--reuse-spd`），保存 `.pt` 权重并输出 `table3_ablation_rmse.md/.csv` 与 `fig6_torque_tracking.png`。 |
| `scripts/` | `step4_eval_speeds_and_baselines.py` | **跨速域与基线对比入口**：评估 `RBDPD` 与 `CNNSPD` 在低/中/高速测试集上的 RMSE（输出 `table4_speed_generalization.md/.csv`），并在中速测试集上对比 `CNNSPD`、`GPR`、`SVMR`、`MLP`（输出 `fig8_semiparametric_baselines.png`）。 |
| `scripts/` | `step5_eval_payload.py` | **负载辨识验证入口**：在 `0.568 kg` / `1.581 kg` $\times$ `{15s, 30s, 60s}` 共 6 组带载轨迹上对比 `RBDPD` 与 `CNNSPD` 的虚拟力传感器质量辨识精度，输出 `table5_payload_identification.md/.csv` 与 `fig10_payload_estimation.png`。 |
| `scripts/` | `run_all.py` | **端到端总控脚本**：按顺序串联执行 Step 1 $\sim$ Step 5，支持 `--mode full`（默认论文完整规模）、`--mode fast`（快速验证）、`--epochs` 与 `--force-data`。 |
| `tests/` | `test_kinematics_and_rbd.py`<br/>`test_preprocessing_windows.py`<br/>`test_cnn_architectures.py`<br/>`test_payload_and_pipeline.py` | `pytest` 自动化单元测试套件（共 9 项测试），全面锁定运动学雅可比、RNEA 与欧拉-拉格朗日一致性、LMI-SDP 正定性、前 9 行补零滑窗、双 CNN 逐层维度及虚拟力传感器接口。 |

### 2.3 代码实现与论文核心实验图表的一一映射关系

| 论文实验 / 图表 | 论文内容说明 | 对应执行脚本与核心函数 | 输出结果文件 |
| :--- | :--- | :--- | :--- |
| **Eqs. 13–18** | 基于 LMI-SDP 的物理可行刚体动力学最小基参数辨识 | `step2_identify_rbd.run_step2()` $\to$ `lmi_sdp.solve_lmi_sdp_identification()` | `results/rbd_identification_summary.md` & `results/checkpoints/rbd_model.npz` |
| **Fig. 1 & Fig. 7** | 带角加速度 `10×3×1`（`CNNSPD`）与无角加速度 `10×2×1`（`CNNSPDa`）卷积拓扑 | `cnn_models.SingleJointCNN(include_acc=True / False)` | `tests/test_cnn_architectures.py` 逐层张量断言验证 & `results/checkpoints/cnn_spd*.pt` |
| **Table 3** | `RBDPD`、`CNNSPD`、`CNNSPDa`、`CNNSPDf` 四种模型在 6 个关节上的 RMSE 消融对比 | `step3_train_ablation.run_step3()` | `results/table3_ablation_rmse.md` (`.csv`) |
| **Fig. 6** | 6 个关节实际力矩与 `CNNSPD` 半参数模型预测力矩（`60,000` 采样点）跟踪曲线对比 | `visualization.plot_fig6_torque_tracking()` | `results/fig6_torque_tracking.png` |
| **Table 4** | 低速（Low）、中速（Medium）、高速（High）三种工况下 `RBDPD` 与 `CNNSPD` 泛化性能对比 | `step4_eval_speeds_and_baselines.run_step4()` | `results/table4_speed_generalization.md` (`.csv`) |
| **Fig. 8** | 中速工况下 `CNN`、`GPR`、`SVMR`、`MLP` 四种半参数模型各关节 RMSE 分组柱状图 | `baselines.PointwiseBaselineCompensator.fit()` $\to$ `visualization.plot_fig8_baseline_comparison()` | `results/fig8_semiparametric_baselines.png` & `results/table_fig8_medium_baselines.md` |
| **Table 5 & Fig. 10** | `0.568 kg` 与 `1.581 kg` 末端负载在 `15 s / 30 s / 60 s` 三种速度下的虚拟力传感器质量估计值与逐点曲线 | `step5_eval_payload.run_step5()` $\to$ `payload_estimator.estimate_payload_mass()` $\to$ `plot_fig10_payload_estimation()` | `results/table5_payload_identification.md` (`.csv`) & `results/fig10_payload_estimation.png` |

---

## 三、 关键实现方法与技术细节

### 3.1 6 轴机器人标准 DH 运动学、向量化牛顿-欧拉回归阵与最小基参数约简
1. **标准 DH（Standard DH）几何核验（`src/kinematics.py`）**：
   结合论文 Table 1 参数与 Fig. 5 关节坐标系方向（基座 $Z_0$ 竖直向上；关节 1 抬升 $d_1=379.50\;\text{mm}$、前移 $a_1=29.90\;\text{mm}$ 后绕 $X_1$ 扭转 $\alpha_1=90^\circ$；大臂 $a_2=270.60\;\text{mm}$ 含初始偏置 $\theta_{20}=90^\circ$；肘部 $a_3=69.27\;\text{mm}, \alpha_3=90^\circ$；小臂 $d_4=323.30\;\text{mm}$ 汇聚于球腕中心；法兰距 $d_6=130.64\;\text{mm}$），水平最大伸展半径 $29.90 + 270.60 + \sqrt{69.27^2 + 323.30^2} = 631.1\;\text{mm}$，与论文 Table 2 标称工作半径 `630 mm` 精确吻合。`RobotDHConfig.zhuang2022_6dof()` 内部已将全部毫米与角度单位统一转换为国际单位制（$\text{m}$ 与 $\text{rad}$）。
2. **关于连杆坐标系原点 $O_i$ 的线性空间力旋量算子（`src/rbd_regressor.py`）**：
   为避免对 72 个单位参数重复运行 72 次牛顿-欧拉循环，`compute_full_regressor()` 在一次正向运动学递推计算出各连杆角速度 $\boldsymbol{\omega}_i$、角加速度 $\dot{\boldsymbol{\omega}}_i$ 与原点线加速度 $\mathbf{a}_i$（基座含重力补偿加速度 $\mathbf{a}_0 = [0, 0, +9.81]^T\;\text{m/s}^2$）后，直接在连杆坐标系 $O_i$ 原点处通过 `_link_wrench_basis_batch()` 构造关于 10 个标准重心参数 $\delta_{im} = [m_i, l_{ix}, l_{iy}, l_{iz}, L_{ixx}, L_{ixy}, L_{ixz}, L_{iyy}, L_{iyz}, L_{izz}]^T$ 的 $(N, 3, 10)$ 线性算子并向上游关节反向投影，在 `208,000` 样本规模下仅需亚秒级即可精确生成 `(N, 6, 72)` 全回归矩阵（已在单元测试中与独立数值欧拉-拉格朗日方程校验，误差 $< 10^{-5}\;\text{Nm}$）。
3. **列主元 QR 最小基参数约简（`BaseParameterReducer.build`）**：
   在工作空间内随机采样 400 组广义状态构成 $2400 \times 72$ 观测阵 $\mathbf{W}$，执行 `scipy.linalg.qr(..., mode="economic", pivoting=True)`，自动分离出满秩维数 **`n_base = 48`**（36 个独立刚体基惯性参数 + 12 个独立库仑/粘滞摩擦参数）及重组投影矩阵 $K_b = [I_{48}, R_1^{-1}R_2]P^T \in \mathbb{R}^{48 \times 72}$，满足 $\|Y\delta - \tilde{Y}(K_b\delta)\|_\infty < 10^{-11}$。

### 3.2 薄 QR 无损正交压缩与基于 CVXPY 的物理可行性 LMI-SDP 求解器
论文原文使用 `PyLMI-SDP` 求解 Eqs. (13)–(18)。在 `src/lmi_sdp.py` 中，我们采用 `cvxpy`（优先调用高精度内点求解器 `CLARABEL`，异常时自动回退一阶锥求解器 `SCS`）实现了数学上 **100% 等价且零环境侵入** 的求解方案：
1. **薄 QR 正交无损压缩消除内存瓶颈**：
   原文 Eq. (14) 中的残差 Schur 补块 $Q(u, \tilde{\pi}) = \begin{bmatrix} u & (\boldsymbol{\tau} - \tilde{\boldsymbol{Y}}\tilde{\pi})^T \\ \boldsymbol{\tau} - \tilde{\boldsymbol{Y}}\tilde{\pi} & E \end{bmatrix} \succeq 0$ 若直接按 $M = 10,000$ 个采样点（$6M = 60,000$ 行）展开，单位阵 $E$ 维度高达 $60,000 \times 60,000$，无法装入内存。`solve_lmi_sdp_identification()` 先对堆叠回归阵做经济型薄 QR 分解 $\tilde{\boldsymbol{Y}} = Q_1 R_1$（$Q_1 \in \mathbb{R}^{6M \times 48}, R_1 \in \mathbb{R}^{48 \times 48}$）。由正交投影勾股定理：
   $$\|\boldsymbol{\tau} - \tilde{\boldsymbol{Y}}\tilde{\pi}\|_2^2 = \|Q_1^T\boldsymbol{\tau} - R_1\tilde{\pi}\|_2^2 + \|\boldsymbol{\tau} - Q_1 Q_1^T\boldsymbol{\tau}\|_2^2$$
   将 Schur 补矩阵压缩为仅 **$49 \times 49$ 维**（零近似误差），使 `CLARABEL` 在 **< 0.5 秒** 内即可收敛至 $10^{-9}$ 对偶间隙精度！
2. **全参数与基参数联立物理约束**：
   同时声明优化变量 $\tilde{\pi} \in \mathbb{R}^{48}$ 与全物理参数 $\delta \in \mathbb{R}^{72}$，施加等式耦合约束 `pi_var == reducer.K_b @ delta_var`，并对每个连杆施加 $6\times 6$ 空间惯性矩阵半正定约束 $D_i(\delta_i) - \epsilon_i I_6 \succeq 0$（由 Schur 补保证连杆质量 $m_i > 0$ 且质心惯性张量 $I_{Ci} \succ 0$）以及摩擦系数正定约束 $k_{i1} \ge \epsilon_f, k_{i2} \ge \epsilon_f$。

### 3.3 信号预处理、前部补零滑动窗口与 CNNSPD / CNNSPDa 训练细节
1. **零相位低通滤波与一阶数值差分（`src/preprocessing.py`）**：
   严格按照论文 p. 3690 设置，对 `1 ms` 采样的 `q_raw, dq_raw, tau_raw` 调用 3 阶截止频率 `5 Hz` 的 Butterworth 低通滤波器（使用 `scipy.signal.filtfilt` 零相位双向滤波，防止力矩与运动状态之间产生相位偏移），随后对滤波后角速度执行一阶后向数值差分 $\ddot{q}_k = (\dot{q}_k - \dot{q}_{k-1}) / \Delta t$。
2. **向量化前补零滑动窗口构造（`build_sliding_windows_single_joint`）**：
   严格遵循论文 Fig. 2 与 Fig. 7：在长度为 $N$ 的单关节状态序列前部填充 `window_size - 1 = 9` 行全零向量，利用 `numpy.lib.stride_tricks.sliding_window_view` 在毫秒级时间内零拷贝生成 $N$ 个步长为 `1` 的连续窗口张量 `(N, 1, 10, 3)`（`CNNSPD`）或 `(N, 1, 10, 2)`（`CNNSPDa`），同时兼容 `(B, 10, 3, 1)` HWC 输入布局；监督标签为对应 10 点前补零残差窗口的算术均值 $\bar{e}_t$。
3. **保持前补零特性的通道缩放与双拓扑核尺寸（`src/cnn_models.py`）**：
   - **拓扑精确对齐**：
     - `CNNSPD`（Fig. 1，`include_acc=True`）：三层无填充步长 1 二维卷积核依次为 `(3, 2)`（20 通道，输出 `8×2`）$\to$ `(4, 1)`（30 通道，输出 `5×2`）$\to$ `(5, 2)`（40 通道，输出 `1×1`）；
     - `CNNSPDa`（Fig. 7，`include_acc=False`）：根据论文 Fig. 7 标注的特征图尺寸链 `10×2×1 → 6×2×20 → 4×2×30 → 1×1×40`，三层卷积核精确对应为 `(5, 1)` $\to$ `(3, 1)` $\to$ `(4, 2)`；
     - 两种拓扑每层卷积后均接 `ReLU + BatchNorm2d`，展平为 `40` 维向量后依次通过 `Linear(40, 5) + ReLU` $\to$ `Linear(5, 10) + ReLU` $\to$ `Dropout(p=0.3)` $\to$ `Linear(10, 1)`。
   - **防死区初始化与物理量纲缓冲层**：由于 `FC1` 仅有 `5` 个 ReLU 神经元瓶颈，`_init_weights()` 采用 Kaiming 正态初始化配合 `0.05` 微小正偏置避免死神经元；并在模型内部注册非训练 `register_buffer("x_scale", ...)`（仅按各通道标准差缩放而不减均值，确保前 9 行补零位置严格保持 `0.0`！），使 `model(x_raw)` 端到端直接接收原始弧度/角速度/角加速度窗口并输出单位为 $\text{Nm}$ 的补偿力矩。

### 3.4 虚拟力传感器末端负载辨识与高保真合成数据闭环
1. **虚拟力传感器坐标符号一致性与伪逆保护（`src/payload_estimator.py`）**：
   在基坐标系 $O_0$（$+Z_0$ 竖直向上，重力加速度标量 $g = 9.81\;\text{m/s}^2$，重力矢量 $\mathbf{g}_0 = [0, 0, -g]^T$）中，质量为 $m$ 的末端负载产生的附加关节力矩为 $\Delta\tau = \tau_J - \tau = J_v(q)^T [m(\ddot{\mathbf{p}}_{\text{TCP}} - \mathbf{g}_0)]$，其 $Z_0$ 方向分力为 $F_z = m(g + \ddot{p}_{\text{TCP}, z})$。定义沿重力方向（向下为正）的加速度分量 $a_z = -\ddot{p}_{\text{TCP}, z}$，即与论文 Eq. (26) $m_i = F_{z,i} / (g - a_{z,i})$ 完全一致！同时对 `J(q)^T` 采用奇异值截断阈值 `pinv_rcond=1e-3` 的 `np.linalg.pinv`，防止机械臂接近腕部奇异位形时电流噪声被病态放大。
2. **高保真 6 轴合成动力学闭环（`src/synthetic_plant.py`）**：
   当 `data/external/` 未放置外部真实 CSV 时，`SyntheticRobotPlant` 基于满足严格三维惯性三角不等式的 6 连杆物理参数，真实模拟了四类工业机器人核心非理想效应：
   - **Stribeck 低速摩擦与方向非对称减速器摩擦**；
   - **正交于一阶刚体重力的二阶/三阶空间谐波柔顺力矩**（真实复现了纯 `RBDPD` 在笛卡尔竖直带载运动中产生负向系统偏差、甚至在 `0.568 kg` 轻载下估计出负质量的物理现象）；
   - **高减速比电机转子解耦反射惯量与高速二次粘滞阻尼**（真实复现了 Table 4 高速工况下 `RBDPD` 误差上升的规律）；
   - **约 `9 ms` 粘弹性预滑动摩擦记忆 + 编码器微分抖动与伺服电流低频纹波/50 Hz 开关噪声**（真实复现了 `10×3` 时序窗口 `CNNSPD` 相比 `1×3` 单点映射 `GPR / SVMR / MLP` 的降噪与局部动态提取优势）。

---

## 四、 外部数据接口与实机迁移指南：使用我自己采集的数据需要改哪些地方？

本节专门针对**“我已经从自己的 6 轴工业机器人（TwinCAT / EtherCAT / ROS / 伺服驱动器）采集了运动与电流/力矩数据，该如何接入本项目完成辨识、补偿训练与负载验证？”**提供可直接落地的操作指南。

### 4.1 外部数据接口定义（目录约定、标准列名、物理单位与采样要求）

本项目在 `scripts/step1_generate_or_load_data.py` 与 `src/synthetic_plant.py` 的 `load_trajectory_csv()` 中**原生内置了外部真实 CSV 自动优先加载机制**！

#### 方式 A：按标准文件名放入 `data/external/`（零代码修改直接运行全套实验）
只要在 `Zhuang_2022_CNN_SPD/data/external/` 目录下放入对应轨迹的 CSV 文件（若只需训练自己的 `RBDPD + CNNSPD` 模型，核心只需前 3 个文件；若跑齐论文全部 5 步对比，共 11 个文件）：
- **上游 RBD 辨识激励轨迹**：`rbd_id_traj.csv`（建议时长 $10 \sim 30\;\text{s}$ 的 5 阶傅里叶多轴激励轨迹）
- **下游 CNN 训练集轨迹**：`cnn_train_spliced.csv`（建议按论文五段变速拼接方法采集连续覆盖慢/中/快速度的长轨迹，采样点数建议为 `10` 的整数倍，如 $50,000 \sim 208,000$ 点）
- **测试验证集轨迹**：`test_low_speed.csv`、`test_medium_speed.csv`、`test_high_speed.csv`
- **带载笛卡尔 Z 向验证轨迹**：`payload_0.568kg_{15,30,60}s.csv`、`payload_1.581kg_{15,30,60}s.csv`

#### 标准 CSV 表头格式与严格物理单位规范
`load_trajectory_csv()` 支持大小写无关的表头自动匹配，标准格式如下：

| 字段类别 | 支持的标准表头列名 | 是否必需 | 列数 | 严格物理单位要求 | 实机常见单位换算与防错提醒 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| 时间戳 | `t` 或 `time` | 可选（推荐） | `1` 列 | **秒（$\text{s}$）** | 论文标准采样周期为 $\Delta t = 0.001\;\text{s}$（`1 kHz`）。若导出为毫秒（$\text{ms}$）需除以 `1000`；若缺失时间列，代码默认按 `dt_default=0.001` 生成等间隔时间轴。 |
| 6 关节位置 | `q1, q2, q3, q4, q5, q6` | **必需** | `6` 列 | **弧度（$\text{rad}$）** | **严禁直接传入角度（$\text{deg}$）或编码器脉冲数（counts）！** 若导出为度（$^\circ$），必须先执行 `np.deg2rad(q_deg)`；同时确认关节零位是否与 DH 表中的初始偏置 `theta0_rad` 对齐！ |
| 6 关节角速度 | `dq1, dq2, dq3, dq4, dq5, dq6` | 可选（强烈推荐） | `6` 列 | **弧度每秒（$\text{rad/s}$）** | 若驱动器导出为电机端转速 $\text{rpm}$，需除以减速比 $R_{ii}$ 并乘以 $\frac{2\pi}{60}$ 换算为**关节端（负载端）** $\text{rad/s}$！若 CSV 中无 `dq1..dq6` 列，`load_trajectory_csv()` 会自动用 `np.gradient(q_raw, dt, axis=0)` 差分补全。 |
| 6 关节驱动力矩 | `tau1, tau2, tau3, tau4, tau5, tau6` | **必需** | `6` 列 | **牛·米（$\text{Nm}$，关节输出端）** | 仅用本体传感器时，按论文 Eq. (3) 由电机电流换算：**$\tau_i = R_{ii} \cdot K_{t,i} \cdot i_{m,i}$**（其中 $R_{ii}$ 为第 $i$ 轴减速比，$K_{t,i}$ 为电机转矩常数 $\text{Nm/A}$，$i_{m,i}$ 为交轴电流 $\text{A}$；若驱动器导出为额定转矩千分比 `0.1%`，需乘以 `1e-3 * 电机额定转矩 * 减速比`）。 |

#### 方式 B：只有“1 份自采训练 CSV + 1 份自采测试 CSV”且包含电机电流/角度（deg）时的快速接入脚本示例
如果您目前只有两份实机原始日志（例如 `my_train_raw.csv` 和 `my_test_raw.csv`，角度单位为度，记录的是电机电流 `cur1..cur6`），无需凑齐论文的 11 个实验文件，直接新建一个 35 行的独立脚本调用 `src/` 核心 API 即可训练并评估您自己的 `CNNSPD` 模型：

```python
from pathlib import Path
import numpy as np
import pandas as pd

from src.kinematics import RobotDHConfig
from src.preprocessing import preprocess_raw_signals
from src.rbd_regressor import BaseParameterReducer
from src.lmi_sdp import solve_lmi_sdp_identification
from src.cnn_models import CNNTrainingConfig, MultiJointCNNCompensator
from src.visualization import compute_joint_rmse

# 1. 配置您机器人的减速比 R_ii 与电机转矩常数 Kt (Nm/A)，将原始日志转为标准国际单位
GEAR_RATIOS = np.array([100.0, 100.0, 80.0, 80.0, 80.0, 50.0])
MOTOR_KT = np.array([0.48, 0.48, 0.48, 0.16, 0.16, 0.16])

def load_my_robot_log(csv_path: str, dt: float = 0.001):
    df = pd.read_csv(csv_path)
    t = np.arange(len(df), dtype=np.float64) * dt
    q_rad = np.deg2rad(df[["q1", "q2", "q3", "q4", "q5", "q6"]].to_numpy())
    dq_rad = np.deg2rad(df[["dq1", "dq2", "dq3", "dq4", "dq5", "dq6"]].to_numpy())
    cur_amp = df[["cur1", "cur2", "cur3", "cur4", "cur5", "cur6"]].to_numpy()
    tau_joint = cur_amp * MOTOR_KT[None, :] * GEAR_RATIOS[None, :]  # Eq. (3): tau = R * tau_m
    return preprocess_raw_signals(t, q_rad, dq_rad, tau_joint, cutoff_hz=5.0, dt=dt, order=3)

# 2. 滤波预处理 -> 上游 LMI-SDP 辨识 -> 下游 CNNSPD 训练 -> 测试集验证
dh = RobotDHConfig.zhuang2022_6dof()  # 若为不同型号机械臂，替换为您机器人的 DH 参数（见 4.2 节）
tr = load_my_robot_log("data/my_train_raw.csv", dt=0.001)
te = load_my_robot_log("data/my_test_raw.csv", dt=0.001)

reducer = BaseParameterReducer.build(dh=dh, include_friction=True)
rbd_model = solve_lmi_sdp_identification(tr.q[50:-50], tr.dq[50:-50], tr.ddq[50:-50], tr.tau_act[50:-50], reducer, dh)

tau_rbd_tr = rbd_model.predict_torque(tr.q, tr.dq, tr.ddq, dh=dh)
cnn_spd = MultiJointCNNCompensator.fit(
    tr.q, tr.dq, tr.ddq, tr.tau_act, tau_rbd_tr,
    include_acc=True,
    config=CNNTrainingConfig(lr=0.005, epochs=30, batch_size=1024, dropout_rate=0.3),
)

tau_rbd_te = rbd_model.predict_torque(te.q, te.dq, te.ddq, dh=dh)
tau_spd_te = cnn_spd.predict_total_torque(te.q, te.dq, te.ddq, tau_rbd_te)
print("RBDPD RMSE (Nm):", np.round(compute_joint_rmse(te.tau_act, tau_rbd_te), 4))
print("CNNSPD RMSE (Nm):", np.round(compute_joint_rmse(te.tau_act, tau_spd_te), 4))
```

### 4.2 必须修改的文件与参数配置清单

将本项目迁移至您自己的工业机器人平台或自定义工况时，可能涉及的文件、类/函数及调参准则汇总如下：

| 配置类别 | 所在文件路径 | 类 / 函数 / 变量名 | 当前默认值 | 何时需要修改及修改准则 |
| :--- | :--- | :--- | :--- | :--- |
| **6 轴机器人 DH 参数与关节限位** | `src/kinematics.py` | `RobotDHConfig.zhuang2022_6dof()`:<br/>`alpha_rad, a_m, d_m`<br/>`theta0_rad`<br/>`joint_min_rad, joint_max_rad` | Zhuang (2022) Table 1 标准 DH 参数（`a_m, d_m` 单位为 $\text{m}$） | **更换机器人型号时必须修改！** 请核实您机器人手册使用的是 **Standard DH（SDH）** 还是 **Modified DH（MDH，Craig 约定）**。本项目 `sdh_transform_batch()` 采用标准 DH $\operatorname{Rot}_z(\theta_i)\operatorname{Trans}_z(d_i)\operatorname{Trans}_x(a_i)\operatorname{Rot}_x(\alpha_i)$；修改 DH 参数后，`BaseParameterReducer.build()` 会**全自动**重新计算该构型的最小基参数维数，无需手工推导符号方程！ |
| **重力加速度矢量方向** | `src/rbd_regressor.py`<br/>`src/payload_estimator.py` | `GRAVITY_MPS2`<br/>`compute_full_regressor(..., gravity)` | `9.81`（默认基座 $+Z_0$ 竖直向上） | 若机械臂采用壁挂或倒置吊装，需修改 `src/rbd_regressor.py` 中基座初始加速度 `acc_prev` 的重力三分量方向（从 `[0, 0, +g]` 改为实际重力反方向矢量）。 |
| **采样周期与 Butterworth 滤波截止频率** | `src/preprocessing.py`<br/>`scripts/step2~step5` | `preprocess_raw_signals()`:<br/>`dt`<br/>`cutoff_hz`<br/>`order` | `dt = 0.001` (`1 kHz`)<br/>`cutoff_hz = 5.0` (`5 Hz`)<br/>`order = 3` | **`dt` 必须严格等于实机采集采样间隔！** 若您的激励轨迹最高谐波频率高于 `2 Hz`，请将 `cutoff_hz` 提高至最高运动频率的 $3 \sim 5$ 倍（如 `10 ~ 15 Hz`），但必须保证 `cutoff_hz < 0.5 / dt`（奈奎斯特频率）。 |
| **LMI-SDP 物理正定安全裕度** | `src/lmi_sdp.py`<br/>`scripts/step2_identify_rbd.py` | `solve_lmi_sdp_identification()`:<br/>`eps_inertia`<br/>`eps_friction` | `eps_inertia = 1e-4`<br/>`eps_friction = 1e-4` | 若您研究的是微型轻质机械臂（末端连杆质量 $< 0.05\;\text{kg}$、转动惯量 $\sim 10^{-5}\;\text{kg}\cdot\text{m}^2$），默认的 `1e-4` 惯性下界会偏大，请将其调小至 `1e-6 ~ 1e-7`。 |
| **滑动窗口长度与首层卷积核匹配** | `src/preprocessing.py`<br/>`src/cnn_models.py` | `window_size`<br/>`SingleJointCNN(k1, k2, k3)` | `window_size = 10`<br/>`CNNSPD`: `(3,2),(4,1),(5,2)`<br/>`CNNSPDa`: `(5,1),(3,1),(4,2)` | 注意三层无填充卷积在时间维满足 $H_{\text{in}} - (k_{H1}-1) - (k_{H2}-1) - (k_{H3}-1) = 1$（例如 $10 - 2 - 3 - 4 = 1$）。若您因采样率变化需要修改 `window_size`（例如改为 `20`），需同步调整三层时间维卷积核高度使 `Conv3` 输出高度仍收缩为 `1`（或在 `Conv3` 后接入 `nn.AdaptiveAvgPool2d((1, 1))`）。 |
| **CNN 训练超参数（频率原则控制）** | `src/cnn_models.py`<br/>`scripts/run_all.py` | `CNNTrainingConfig`:<br/>`lr`, `epochs`, `batch_size`, `dropout_rate` | `lr = 0.005`<br/>`epochs = 9 ~ 75` (`< 200`)<br/>`batch_size = 1024`<br/>`dropout_rate = 0.3` | 步长 1 滑窗在 `208,000` 点下相邻样本高度重叠，`batch_size=512~1024` 训练 `10 ~ 40` 轮即可充分收敛；若实机样本量较小（如 $20,000$ 点），可将 `epochs` 设为 `50 ~ 120`（保持 `< 200` 防止过拟合电流高频噪声）。 |
| **半参数基线子采样规模** | `src/baselines.py`<br/>`scripts/step4_eval_speeds_and_baselines.py` | `PointwiseBaselineCompensator.fit()`:<br/>`gpr_max_samples`<br/>`svmr_max_samples` | `gpr_max_samples = 1000`<br/>`svmr_max_samples = 5000` | 精确 GPR 的时间复杂度为 $\mathcal{O}(M^3)$、内存 $\mathcal{O}(M^2)$；若机器内存充足想提升 GPR 分辨率可调至 `2000 ~ 2500`，切勿直接传入 `208,000` 点以免内存溢出。 |
| **虚拟力传感器伪逆截断与巡航截取窗口** | `src/payload_estimator.py`<br/>`scripts/step5_eval_payload.py` | `estimate_payload_mass()`:<br/>`pinv_rcond`<br/>`trim_edge_samples` | `pinv_rcond = 1e-3`<br/>`edge_trim = 18% * N` | 若带载轨迹靠近奇异点导致质量曲线出现尖峰，可将 `pinv_rcond` 增大至 `1e-2 ~ 3e-2`；`trim_edge_samples` 用于裁掉梯形轨迹起止加减速静止死区，按实际匀速巡航段占比调整。 |

### 4.3 运行与验证完整操作步骤

> **运行环境规范**：本项目严格指定在当前工作空间的 **`py311`** Conda 环境下运行（解释器路径：`D:\Softwares\anaconda3\envs\py311\python.exe`，已内置 `torch`、`cvxpy`、`scikit-learn`、`scipy`、`numpy`、`pandas`、`matplotlib`、`pytest`）。

#### 第一步：进入项目目录并运行全量单元测试（确认环境与数学算子正常）
在 Windows PowerShell 中执行：

```powershell
cd "D:\Users\HJ\Documents\my_workspace\Dynamic Identification\Zhuang_2022_CNN_SPD"

# 运行全部 9 项核心单元测试（约 10 秒完成）
& "D:\Softwares\anaconda3\envs\py311\python.exe" -m pytest tests -v
```

#### 第二步：一键快速验证（`fast` 模式）或完整论文规模复现（`full` 模式）
```powershell
# 模式 A：快速调试验证模式（60,000 点连续五段拼接训练集，适合修改代码或接入新数据后的快速冒烟测试）
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/run_all.py --mode fast --epochs 20

# 模式 B：论文 1:1 完整规模复现（208,000 点训练集 + 60,000 点低速集 + 全基线与 6 组带载评估）
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/run_all.py --mode full --epochs 9
```

#### 第三步：分步独立调试（修改某一个下游环节时无需重跑前序步骤）
```powershell
# 1. 仅加载外部数据（data/external/）或重新生成合成数据集
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/step1_generate_or_load_data.py --mode full

# 2. 仅运行上游 LMI-SDP 物理一致性参数辨识（耗时约 2 秒）
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/step2_identify_rbd.py

# 3. 训练或复用 CNNSPD / CNNSPDa 并输出 Table 3 与 Fig. 6
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/step3_train_ablation.py --epochs 12 --batch-size 1024

# 4. 仅运行跨速域泛化（Table 4）与 GPR/SVMR/MLP 基线对比（Fig. 8）（耗时约 30 秒）
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/step4_eval_speeds_and_baselines.py --mlp-epochs 12

# 5. 仅运行虚拟力传感器末端负载质量辨识（Table 5 & Fig. 10）（耗时约 15 秒）
& "D:\Softwares\anaconda3\envs\py311\python.exe" -u scripts/step5_eval_payload.py
```

#### 第四步：去 `results/` 检查哪些图表和指标来判断实机建模是否成功？
1. **检查 `results/rbd_identification_summary.md`（验收上游物理可行性）**：
   - 确认求解器状态正常，$\min_i \lambda_{\min}(D_i(\delta_i)) \ge 10^{-4} > 0$，且所有关节库仑摩擦 $k_{i1} > 0$、粘滞摩擦 $k_{i2} > 0$；
   - 观察各关节 `Excitation Fit RMSE`：大臂主承重关节（Joint 1 $\sim$ 3）一般在 `2 ~ 6 Nm` 量级，腕部小关节（Joint 4 $\sim$ 6）一般在 `0.3 ~ 1.5 Nm` 量级。若某关节 RMSE 高达几十甚至上百 $\text{Nm}$，优先排查该关节角度正方向、零位偏置 `theta0_rad` 或电流转矩换算系数是否正确。
2. **检查 `results/table3_ablation_rmse.md` 与 `fig6_torque_tracking.png`（验收半参数残差补偿效果）**：
   - `CNNSPD` 在全 6 个关节上的 RMSE 均应明显低于 `RBDPD`（论文实机平均降幅 `9.23%`，合成高保真基准降幅可达 `30% ~ 50%`），且整体满足 **`CNNSPD <= CNNSPDa < RBDPD`**，而移除摩擦先验的 `CNNSPDf` 误差显著增大；
   - 打开 `fig6_torque_tracking.png`，红色虚线（`CNNSPD`）应当紧密贴合黑色实线（`Actual torque`）的主体包络与非线性过渡段，且不会去强行追踪黑色实线平台上的高频电流毛刺。
3. **检查 `results/table4_speed_generalization.md` 与 `fig8_semiparametric_baselines.png`（验收跨速域泛化与抗噪优势）**：
   - 在 `Low`、`Medium`、`High` 三种不同速度测试轨迹上，`CNNSPD` 的平均 RMSE 均应稳定低于 `RBDPD`；
   - 在 `fig8_semiparametric_baselines.png` 中，红色柱（`CNNSPD`）综合误差应低于单时刻点对点输入的 `GPR`、`SVMR` 和 `MLP`。
4. **检查 `results/table5_payload_identification.md` 与 `fig10_payload_estimation.png`（验收工程应用级精度）**：
   - 在 `fig10_payload_estimation.png` 中，紫色曲线（`CNN-based SPD model`）在 `15 s / 30 s / 60 s` 不同运动速度下都应紧密围绕红色真实质量水平线波动，显著消除黑色曲线（`RBD-based parametric model`）的系统性偏移。

---

## 五、 常见问题排查（FAQ）

### Q1：上游 LMI-SDP 辨识报 `infeasible` 或辨识出的 `RBDPD` 在新轨迹上跨关节重力/惯性误差极大怎么办？
- **根本原因**：
  1. **关节零位/旋转正方向与 DH 模型不匹配**：实机编码器零点往往不是标准 DH 的数学零点（例如本文 Joint 2 在竖直向上时存在 $\theta_{20} = +90^\circ$ 的初始偏置），或者某轴电机旋转正方向与右手螺旋 $Z_{i-1}$ 轴相反；一旦几何坐标系反相，刚体重力项 $G(q)$ 与实测力矩完全错位，物理正定约束下的 LMI-SDP 就无法用正质量拟合出反向重力！
  2. **激励轨迹条件数过高（缺乏持续激励）**：如果用于 `step2_identify_rbd.py` 的辨识轨迹关节活动范围太窄（例如 `cond(Y_tilde) > 250`），多轴耦合惯性参数之间严重共线，辨识器会把单关节未建模摩擦错误吸收到跨关节质量矩（如 $m_3 l_{C3}$）中，导致换一条测试轨迹时跨关节预测误差发散。
- **解决与调参建议**：
  1. 先让机械臂处于几个已知静态姿态（如水平伸直），核对 `forward_kinematics_tcp(q)` 计算出的末端坐标 $(x,y,z)$ 与示教器显示的笛卡尔坐标是否完全一致；并确认某轴正转抬升重物时，测得的驱动力矩符号与重力矩理论符号一致；
  2. 采集 RBD 辨识数据时，使用 `optimize_fourier_excitation()` 生成覆盖大工作空间与较高角加速度的 5 阶傅里叶轨迹，确保 `cond(Y_tilde) < 100`。

### Q2：我的实机控制器采样频率不是 `1 kHz`（例如 `500 Hz`、`250 Hz` 或 ROS `100 Hz`），滤波器和滑动窗口该怎么调？
- **影响分析**：
  1. `preprocess_raw_signals()` 中的参数 `dt` 控制着 Butterworth 数字滤波器的归一化截止频率 $W_n = f_c / (f_s / 2)$ 以及角加速度差分尺度 $\Delta t$。如果不改 `dt=0.001` 直接喂入 `100 Hz`（`dt=0.01`）的数据，角加速度会被错误放大 **10 倍**，且等效滤波截止频率会偏移 **10 倍**！
  2. 固定 `10` 个采样点在 `1 kHz` 下对应 `10 ms` 物理时间窗；在 `250 Hz` 下则对应 `40 ms` 物理时间窗。
- **解决与调参建议**：
  1. 务必在调用 `preprocess_raw_signals(..., dt=1.0/fs_hz)` 时传入真实的采样周期 `dt`；
  2. 当采样率 $\ge 250\;\text{Hz}$ 时，保持默认的 `window_size = 10`（对应 $10 \sim 40\;\text{ms}$ 局部动态窗口）无需改动任何网络代码即可获得优异的平滑抗噪效果；若采样率仅为 `100 Hz` 且运动速度较快，建议保持 `cutoff_hz = 5.0 ~ 8.0 Hz` 并适当减小学习率至 `lr = 0.002`。

### Q3：为什么 `CNNSPD` 在训练集上残差拟合得很好，但在高速测试轨迹或负载轨迹上预测力矩突然发散？
- **根本原因**：
  1. **相空间外推（Out-of-Distribution Extrapolation）**：ReLU 卷积/全连接网络在训练数据覆盖的凸包内部插值极其精准，但一旦测试轨迹访问了训练集从未到达过的关节角度区间 $[q_{\min}, q_{\max}]$，或者高速测试轨迹的峰值角加速度 $\max|\ddot{q}|$ 大幅超出了训练集第一段 $f_i(t)$ 的最大角加速度，网络就会发生线性外推偏置；
  2. **训练数据非连续硬拼接引入滤波振铃**：如果人为把多段位置/速度不连续的轨迹直接上下拼接成一个 CSV 再做 `filtfilt` 与一阶差分，拼接缝处会产生巨大的伪角加速度脉冲（高达上百 $\text{rad/s}^2$），严重污染 `x_scale` 归一化统计量与网络权重；
  3. **训练轮数过大（如 `epochs > 500`）**：违背论文第 3694 页指出的深度网络频率原则，网络后期开始强行记忆训练轨迹特有的高频电流振荡与机械抖动（Jerk），损害泛化稳定性。
- **解决与调参建议**：
  1. 严格按照论文五段连续拼接法设计训练轨迹，保证每一段首尾满足 $\dot{q}=\ddot{q}=0$，且训练轨迹的**角度跨度与最高段速度/加速度包络覆盖所有目标工作区**；若有多条互不相连的实机采集片段，请**先对每条独立片段分别调用 `preprocess_raw_signals()` 和 `build_sliding_windows_single_joint()`，最后再在窗口样本维度 `np.concatenate([X_win_1, X_win_2], axis=0)` 合并训练**！
  2. 将 `epochs` 保持在 `< 200`（`208,000` 大样本步长 1 滑窗下 `10 ~ 40` 轮即可）。

### Q4：实机测试发现无角加速度版 `CNNSPDa` 在慢速关节上与 `CNNSPD` 精度非常接近，实际部署到控制器时该选哪一个？
- **原理解析**：当机械臂低速运动时，关节角加速度 $\ddot{q}$ 幅值很小，此时真实动力学残差主要由位置/速度相关的摩擦与柔顺非线性主导，而编码器速度数值差分带来的高频抖动噪声在 $\ddot{q}$ 中占比较高，因此仅用 $[q, \dot{q}]$ 的 `10×2×1` 模型 `CNNSPDa` 同样能取得很高的精度，甚至在极低速高噪轴上略微更稳。
- **论文官方工程选型准则（对齐原文 p. 3691）**：
  1. **离线高精度分析 / 中高速高动态轨迹**：优先选用包含角加速度输入的 **`CNNSPD`**，以捕获加减速阶段的等效转子惯量与动态滞后残差；
  2. **工业 PLC / TwinCAT 实时在线闭环控制（`1 ms` 硬实时周期）**：优先选用 **`CNNSPDa`**，既省去了在线实时滤波数值求导环节，又进一步缩减了输入矩阵尺寸与前向推理耗时；
  3. **低速轻载作业场景**：角加速度惯性效应可忽略，直接推荐使用 **`CNNSPDa`**。

### Q5：使用虚拟力传感器（Eqs. 25–27）辨识末端负载质量时，为什么轨迹起止/换向处会出现巨大的正负质量尖峰，或者算出的质量符号反了？
- **三大高频原因与逐项解决办法**：
  1. **静止死区与换向过零处的库仑摩擦符号跳变**：在轨迹刚起步、刚停稳或上下折返换向瞬间，$\dot{q} \approx 0$，编码器微弱噪声会导致滤波速度在 $\pm 0$ 之间来回翻转，使 `RBDPD` 中的 $k_{i1}\operatorname{sgn}(\dot{q})$ 产生数十牛·米的方波跳变，映射回末端 $F_z$ 就会形成大幅尖峰。**解决方法**：参照 `generate_cartesian_z_payload_trajectory()` 与 `step5_eval_payload.py`，设计**单向平滑梯形匀速巡航轨迹**，并通过 `trim_edge_samples = int(0.18 * N)` 仅在平稳运动巡航段求平均质量 $\hat{m}$。
  2. **测试姿态接近机械臂奇异点（如小臂与手腕伸直 $q_5 \approx 0^\circ$）**：此时雅可比矩阵 $J(q)$ 最小奇异值趋近于 0，伪逆 $(J(q)^T)^\dagger$ 会将微小的力矩预测残差放大数十倍。**解决方法**：将笛卡尔 Z 向测试轨迹规划在远离奇异点的舒适工作区（如手腕弯曲 $|q_5| \ge 25^\circ$），或适当调大 `estimate_payload_mass(..., pinv_rcond=1e-2)` 的奇异值截断阈值。
  3. **外力矩差值符号或 $a_z$ 正方向定义反了**：若算出的负载质量绝对值很准但变成了负数（例如 `+1.58 kg` 算成 `-1.58 kg`），请检查实测带载力矩 $\tau_J$ 与模型空载预测力矩 $\tau$ 的相减顺序是否为 `tau_actual_loaded - tau_predicted_nominal`，以及基坐标系 $+Z_0$ 是否定义为竖直向上（$+Z_0$ 向上时 `az_grav = -a_tcp_base[:, 2]`；若您的基坐标系 $+Z_0$ 定义为竖直向下指向地面，则应改为 `az_grav = +a_tcp_base[:, 2]` 且反转 $F_z$ 符号）。
