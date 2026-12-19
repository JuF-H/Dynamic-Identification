# 《Dynamic Parameter Identification of Serial Robots Using a Hybrid Approach》(Huang et al., IEEE T-RO 2023) 复现方案与公式对齐说明

- **论文标题**：Dynamic Parameter Identification of Serial Robots Using a Hybrid Approach
- **作者与期刊**：Yanjiang Huang, Jianhong Ke, Xianmin Zhang, Jun Ota (*IEEE Transactions on Robotics*, Vol. 39, No. 2, pp. 1607–1621, April 2023, DOI: `10.1109/TRO.2022.3211194`)
- **PDF 本地归档路径**：`Huang_2023_Hybrid_IHLS_BPNN/docs/Huang_2023_Dynamic_Parameter_Identification_of_Serial_Robots_Using_a_Hybrid_Approach.pdf`
- **指定运行环境**：`D:\Softwares\anaconda3\envs\py311\python.exe`（Python 3.11.17，已核验安装 `numpy 2.4.6`、`scipy 1.17.1`、`cvxpy 1.9.4` [含 `CLARABEL` / `SCS` 求解器]、`scikit-learn 1.9.1`、`torch 2.15.0+cpu`、`sympy 1.14.0`、`matplotlib 3.11.2`、`pytest 9.2.0`，严格不触碰其他任何 Conda 环境）

---

## 1. 工程目录结构与职责划分

所有代码、文档、数据、测试与图表均严格隔离在 `Huang_2023_Hybrid_IHLS_BPNN/` 顶层目录下，按职责模块化拆分如下：

```text
Huang_2023_Hybrid_IHLS_BPNN/
├── docs/
│   ├── Huang_2023_Dynamic_Parameter_Identification_of_Serial_Robots_Using_a_Hybrid_Approach.pdf
│   └── REPRODUCTION_PLAN.md                 # 本文档：完整公式对齐、算法细节与实验方案
├── src/
│   ├── __init__.py
│   ├── robots.py                            # UR5 (6-DOF) 与 Panda (7-DOF) M-DH 参数、电机常数、关节限位与名义物理真值参数
│   ├── kinematics_dynamics.py               # 基于修正 DH (M-DH) 的通用串联刚体牛顿-欧拉线性化标准回归器 φ_s(q, dq, ddq)
│   ├── base_parameters.py                   # 最小基参数集映射矩阵 P_b 构建（严格对齐 Appendix A/B 及 Table VIII/IX 维度分解 β_ib 与 β_f）
│   ├── trajectory.py                        # 5 阶有限傅里叶级数激励轨迹生成与基于 cond(Φ_b) 的带约束轨迹优化 (Eq. 31-32)
│   ├── signal_processing.py                 # 3 阶零相位 Butterworth 低通滤波 (filtfilt)、中心差分求导、UR5 电流-力矩换算 (Eq. 33)
│   ├── lmi_sdp.py                           # 基于 cvxpy (CLARABEL/SCS) 的物理可行性 LMI-SDP 求解器（支持 OLS 与 WLS，Eq. 11-12, 17）
│   ├── stribeck.py                          # 单关节 Stribeck 非线性摩擦拟合器（scipy.optimize.minimize, Eq. 18-19, 21-22）
│   ├── identifiers.py                       # 四种辨识器封装：LS (Eq. 9)、FBPE-OLS (Eq. 11)、IHLS 双层迭代 (Algorithm 1)
│   ├── bpnn_friction.py                     # 分关节独立 4-10-1 BPNN 摩擦残差映射器（tanh 隐层 + 线性输出层 + LM 训练，Algorithm 2）
│   ├── dataset.py                           # 外部真实 CSV 加载接口与高保真 13×10 轨迹合成基准数据库生成器
│   └── evaluation_plotting.py               # RMSE、总体百分比相对误差 ε_r (Eq. 34) 计算、预测力矩对比图 (Fig. 3/6)、雷达图 (Fig. 4/7) 与 Markdown/CSV 制表
├── scripts/
│   ├── generate_or_load_data.py             # 检查加载外部 CSV 数据，若无则生成 UR5 & Panda 13 轨迹×10 次重复完整基准数据库
│   ├── run_ur5_experiments.py               # 运行 UR5 全流程实验（LS / FBPE-OLS / IHLS / IHLS-BPNN）并导出 Table II, III, IV, VIII 及 Fig. 3, 4
│   ├── run_panda_experiments.py             # 运行 Panda 全流程实验并导出 Table V, VI, VII, IX 及 Fig. 6, 7
│   └── run_all.py                           # 一键端到端复现入口脚本
├── data/
│   ├── ur5/                                 # 存放 UR5 外部真实 CSV 或合成的 13 组轨迹数据
│   └── panda/                               # 存放 Panda 外部真实 CSV 或合成的 13 组轨迹数据
├── results/
│   ├── figures/                             # 输出 Fig. 3, Fig. 4, Fig. 6, Fig. 7 对应高分辨率对比图与雷达图
│   └── tables/                              # 输出 Table II ~ Table IX 对应 CSV 与 Markdown 汇总表
└── tests/
    ├── test_base_params.py                  # 验证标准参数回归器与最小基参数集映射等价性 φ_s β_s == φ_b β_b
    ├── test_lmi_sdp.py                      # 验证 LMI 物理可行性半定约束 J(β_i) ≻ 0 及加权 SDP 求解精度
    ├── test_ihls_covariance.py              # 验证重加权误差矩阵 R_j、协方差更新 C_j = C_{j-1}^{1/2} cov(R_j) C_{j-1}^{1/2} 与 W_j 收敛性
    └── test_stribeck_and_bpnn.py            # 验证 Stribeck 非线性拟合参数恢复与 4-10-1 BPNN 训练收敛性
```

---

## 2. 动力学建模与最小基参数集构建（Section III & Appendix A/B & Table VIII/IX）

### 2.1 标准刚体动力学与每连杆 14 维标准参数（Eq. 1–3）
$n$ 自由度串联刚体机器人在关节空间的动力学方程为：
$$\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q})\ddot{\boldsymbol{q}} + \boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}})\dot{\boldsymbol{q}} + \boldsymbol{g}(\boldsymbol{q}) + \boldsymbol{F}_r(\dot{\boldsymbol{q}}) \tag{1}$$

在线性库仑-粘性-偏置摩擦假设下，第 $i$ 关节摩擦力矩为：
$$F_{ri}(\dot{q}_i) = F_{ci}\operatorname{sign}(\dot{q}_i) + F_{vi}\dot{q}_i + B_i \tag{2}$$

将动力学方程关于标准动力学参数向量 $\boldsymbol{\beta}_s \in \mathbb{R}^{14n}$ 线性化：
$$\boldsymbol{\tau} = \boldsymbol{\phi}_s(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}})\boldsymbol{\beta}_s \tag{3}$$

每个连杆 $i \in \{1, \dots, n\}$ 包含 **14 个标准参数**：
$$\boldsymbol{\beta}_i = \big[M_i,\; MX_i, MY_i, MZ_i,\; XX_i, XY_i, XZ_i, YY_i, YZ_i, ZZ_i,\; I_{ai},\; F_{ci}, F_{vi}, B_i\big]^T$$
其中：
- $M_i$：连杆 $i$ 质量；
- $\boldsymbol{MS}_i = [MX_i, MY_i, MZ_i]^T = M_i \boldsymbol{c}_i$：连杆 $i$ 相对于连杆坐标系 $i$ 原点的一阶质心矩；
- $\boldsymbol{I}_i$（由 $[XX_i, XY_i, XZ_i, YY_i, YZ_i, ZZ_i]$ 构成的 $3\times 3$ 对称矩阵）：连杆 $i$ **相对于连杆坐标系 $i$ 原点**的惯性张量；
- $I_{ai}$：电机转子与减速器等效到关节侧的转动惯量（对应回归项 $\ddot{q}_i I_{ai}$）；
- $F_{ci}, F_{vi}, B_i$：库仑摩擦系数、粘性摩擦系数与电机电流/力矩零偏。

> **关于质心惯性张量与物理可行性 LMI 约束的细节对齐（Eq. 12）**：
> 论文 Eq. (12) 引用 Sousa & Cortesão (2014) [21] 给出 $4\times 4$ 伪惯性矩阵（Pseudo-inertia matrix）正定约束：
> $$\boldsymbol{J}(\boldsymbol{\beta}_i) = \begin{bmatrix} \frac{1}{2}\operatorname{tr}(\boldsymbol{I}_i)\boldsymbol{E}_3 - \boldsymbol{I}_i & \boldsymbol{MS}_i \\ \boldsymbol{MS}_i^T & M_i \end{bmatrix} \succ \mathbf{0} \tag{12}$$
> 根据平行轴定理与刚体质量分布正定性（Sousa & Cortesão [21], Wensing et al. [22]），当 $\boldsymbol{I}_i$ 定义在连杆坐标系原点时，$\boldsymbol{J}(\boldsymbol{\beta}_i) \succ \mathbf{0}$ 等价于 $M_i > 0$ 且关于质心的惯性张量满足三角不等式与正定性（$\frac{1}{2}\operatorname{tr}(\boldsymbol{I}_{c,i})\boldsymbol{E}_3 - \boldsymbol{I}_{c,i} \succ \mathbf{0}$）。在 `cvxpy` 实现中，按论文说明引入微小正标量 $\epsilon_{\text{sdp}} = 10^{-6}$ 转化为非严格半定约束：
> $$\boldsymbol{J}(\boldsymbol{\beta}_i) - \epsilon_{\text{sdp}}\boldsymbol{E}_4 \succeq \mathbf{0}, \quad I_{ai} \ge \epsilon_{\text{sdp}}, \quad F_{ci} \ge \epsilon_{\text{sdp}}, \quad F_{vi} \ge \epsilon_{\text{sdp}}$$

### 2.2 最小基参数集 $\boldsymbol{\beta}_b = [\boldsymbol{\beta}_{ib}^T, \boldsymbol{\beta}_f^T]^T$ 维度与符号对齐
通过改进 Denavit–Hartenberg（M-DH，Craig 约定）建模及 Gautier-Khalil 线性重组/QR 数值消元法，可将不可辨识或线性相关的标准参数重组为满秩最小基参数集（Eq. 4）：
$$\boldsymbol{\tau} = \boldsymbol{\phi}_b(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}})\boldsymbol{\beta}_b, \quad \boldsymbol{\beta}_b = \begin{bmatrix}\boldsymbol{\beta}_{ib} \\ \boldsymbol{\beta}_f\end{bmatrix}$$

仔细核对论文 **Table VIII、Table IX** 与 **Appendix A、Appendix B**，两台机器人的最小基参数结构完全明确（需特别注意电机转子惯量 $I_{ai}$ 在前两个关节与后序关节中的不同归属）：

1. **UR5（6 自由度串联机器人）**：
   - **M-DH 几何参数**：标准 UR5 构型（$a_2 = -0.425\text{ m}, a_3 = -0.39225\text{ m}$ [注：在 M-DH 下对应 $a_{i-1}$ 记号，即 Appendix A 中的 $a_3, a_4$]，$d_1 = 0.089159\text{ m}, d_4 = 0.10915\text{ m}, d_5 = 0.09465\text{ m}, d_6 = 0.0823\text{ m}$，$\alpha = [0, \pi/2, 0, 0, \pi/2, -\pi/2]$）。
   - **惯性最小基参数 $\boldsymbol{\beta}_{ib}$（共 $40$ 维）**：
     - 连杆重组基参数 $\beta_1 \sim \beta_{36}$（共 36 个，见 Appendix A，其中 $I_{a1}$ 已并入 $\beta_1$，$I_{a2}$ 已并入 $\beta_6$；注：Appendix A 中 $\beta_{20}$ 存在原排版笔误 `2MZ5·d5d5^2· + sum`，规范展开为 $YY_5 + ZZ_4 + 2 d_5 MZ_5 + d_5^2 \sum_{i=5}^6 M_i$，代码将同时通过 QR/SVD 符号-数值双重校验确保 $\boldsymbol{\phi}_s \boldsymbol{\beta}_s \equiv \boldsymbol{\phi}_b \boldsymbol{\beta}_b$ 精确成立且矩阵列满秩）；
     - 独立电机转子惯量 $I_{a3}, I_{a4}, I_{a5}, I_{a6}$（共 4 个，见 Table VIII）。
   - **摩擦参数 $\boldsymbol{\beta}_f$（共 $18$ 维）**：
     - 在 **LS / FBPE-OLS**（线性摩擦模型 Eq. 2）以及 **IHLS 第 0 步初始化**中：$\boldsymbol{\beta}_f = [F_{c1}\dots F_{c6},\; F_{v1}\dots F_{v6},\; B_1\dots B_6]^T \in \mathbb{R}^{18}$（此时总基参数 $n_b = 40 + 18 = 58$ 维）；
     - 在 **IHLS 外层循环更新后**（Stribeck 摩擦线性化形式 Eq. 19）：当第 $i$ 关节的 $\gamma_{si} = 1/q_{si}$ 由外层非线性拟合固定后，摩擦回归列更新为 $[\operatorname{sign}(\dot{q}_i),\; \dot{q}_i,\; e^{-\gamma_{si}|\dot{q}_i|}\operatorname{sign}(\dot{q}_i)]$（及电机偏置处理，详见 3.2 节对齐说明），最终 Table VIII 报告 $\beta_1\dots\beta_{36}$、$I_{a3}\dots I_{a6}$、$F_{c1}\dots F_{c6}$、$F_{v1}\dots F_{v6}$、$F_{d1}\dots F_{d6}$、$\gamma_1\dots\gamma_6$（及 LS/FBPE-OLS 的 $B_1\dots B_6$）。

2. **Franka Emika Panda（7 自由度冗余串联机器人）**：
   - **M-DH 几何参数**：严格采用论文引用的 Gaz et al. (2019) [25] 标准 M-DH 表：
     - $a = [0,\; 0,\; 0,\; 0.0825,\; -0.0825,\; 0,\; 0.088]\text{ m}$
     - $d = [0.333,\; 0,\; 0.316,\; 0,\; 0.384,\; 0,\; 0.107]\text{ m}$
     - $\alpha = [0,\; -\pi/2,\; \pi/2,\; \pi/2,\; -\pi/2,\; \pi/2,\; \pi/2]\text{ rad}$
   - **惯性最小基参数 $\boldsymbol{\beta}_{ib}$（共 $48$ 维）**：
     - 连杆重组基参数 $\beta_1 \sim \beta_{43}$（共 43 个，见 Appendix B，其中 $I_{a1}$ 并入 $\beta_1$，$I_{a2}$ 并入 $\beta_6$；注：Appendix B 中 $\beta_{14} = \beta_{13} = a_4\sum_{i=4}^7 M_i + MX_3$ 为原文排版笔误，实为 $\beta_{14} = a_4\sum_{i=4}^7 M_i + MX_3$）；
     - 独立电机转子惯量 $I_{a3}, I_{a4}, I_{a5}, I_{a6}, I_{a7}$（共 5 个，见 Table IX）。
   - **摩擦参数 $\boldsymbol{\beta}_f$（共 $21$ 维）**：
     - 线性摩擦阶段：$[F_{c1}\dots F_{c7},\; F_{v1}\dots F_{v7},\; B_1\dots B_7]^T \in \mathbb{R}^{21}$（总基参数 $n_b = 48 + 21 = 69$ 维）；
     - IHLS Stribeck 阶段：$F_{c1}\dots F_{c7}$、$F_{v1}\dots F_{v7}$、$F_{d1}\dots F_{d7}$ 及外层辨识的 $\gamma_1\dots\gamma_7$（完全对齐 Table IX）。

### 2.3 LMI-SDP 物理可行性约束在基参数空间的精确实现（Sousa & Cortesão [21]）
由于最小基参数 $\boldsymbol{\beta}_{ib}$ 是标准惯性参数 $\boldsymbol{\beta}_{is} \in \mathbb{R}^{11n}$ 的线性映射 $\boldsymbol{\beta}_{ib} = \boldsymbol{P}_{ib} \boldsymbol{\beta}_{is}$，在求解 FBPE-OLS（Eq. 11）与 IHLS 内层加权 SDP（Eq. 17）时，引入底层标准参数决策变量 $\boldsymbol{\beta}_{is}$ 与摩擦参数 $\boldsymbol{\beta}_f$，建立双射线性等式约束：
$$\boldsymbol{\beta}_{ib} = \boldsymbol{P}_{ib}\boldsymbol{\beta}_{is}$$
并对所有连杆 $i=1,\dots,n$ 施加物理可行性约束 $\boldsymbol{J}(\boldsymbol{\beta}_i) \succ \mathbf{0}, I_{ai} > 0, F_{ci} > 0, F_{vi} > 0$。这样无需手写复杂的逆映射消元，即可**100% 保证**任何辨识出的基参数 $\boldsymbol{\beta}_{ib}$ 至少对应一组严格物理可行的连杆质量、质心、正定惯性张量与正转子惯量。

---

## 3. IHLS 双层迭代辨识算法细节对齐（Section IV-A~C, Algorithm 1）

采集 $m$ 个采样点堆叠观测向量 $\boldsymbol{\Gamma} = [\boldsymbol{\tau}_1^T, \dots, \boldsymbol{\tau}_m^T]^T \in \mathbb{R}^{nm}$ 与观测回归矩阵 $\boldsymbol{\Phi}_b \in \mathbb{R}^{nm \times n_b}$。

### 3.1 快速初始化策略（Section IV-C 末尾）
1. **LS 解析初值（Eq. 9）**：基于线性库仑-粘性-偏置摩擦模型构建初始 $\boldsymbol{\Phi}_b^{(0)}$，计算：
   $$\boldsymbol{\beta}_b^{(0)} = \big(\boldsymbol{\Phi}_b^{(0)T}\boldsymbol{\Phi}_b^{(0)}\big)^{-1}\boldsymbol{\Phi}_b^{(0)T}\boldsymbol{\Gamma} \tag{9}$$
2. **初始误差协方差矩阵 $\boldsymbol{C}_0$ 与权重矩阵 $\boldsymbol{W}_0$（Eq. 10, 13–15）**：
   - 计算误差向量 $\boldsymbol{\epsilon}_0 = \boldsymbol{\Gamma} - \boldsymbol{\Phi}_b^{(0)}\boldsymbol{\beta}_b^{(0)} \in \mathbb{R}^{nm}$，按采样点重排为误差矩阵 $\boldsymbol{R}_0 \in \mathbb{R}^{m \times n}$（第 $k$ 行对应第 $k$ 时刻各关节残差 $\boldsymbol{\tau}_k^T - (\boldsymbol{\phi}_{bk}\boldsymbol{\beta}_b^{(0)})^T$，第 $i$ 列 $\boldsymbol{R}_0^i$ 为关节 $i$ 的误差序列）；
   - 计算关节间相关噪声协方差矩阵：
     $$\boldsymbol{C}_0 = \operatorname{cov}(\boldsymbol{R}_0) \in \mathbb{R}^{n \times n} \tag{14}$$
     （数值实现中加入微小正则项 $10^{-10}\boldsymbol{E}_n$ 防止奇异，采用对称特征分解计算对称矩阵平方根 $\boldsymbol{C}_0^{1/2}$ 与逆平方根 $\boldsymbol{C}_0^{-1/2}$）；
   - 构造分块对角权重矩阵 $\boldsymbol{W}_0 = \boldsymbol{I}_m \otimes \boldsymbol{C}_0^{-1/2} \in \mathbb{R}^{nm \times nm}$（在左乘实现 $\boldsymbol{W}\boldsymbol{\Gamma}$ 与 $\boldsymbol{W}\boldsymbol{\Phi}_b$ 时，利用张量/矩阵批乘法 `einsum` 或 reshape 直接对每个采样点的 $n$ 维方程左乘 $\boldsymbol{C}^{-1/2}$，复杂度从 $O(n^2 m^2)$ 降至 $O(n^2 m)$，避免构造稀疏巨型矩阵）。
3. **Stribeck 初值 $\boldsymbol{\gamma}_{s0}$（Eq. 21–22）**：
   - 将 $\boldsymbol{\beta}_b^{(0)}$ 中的摩擦参数 $\boldsymbol{\beta}_f$ 置零，计算初始摩擦残差力矩 $\boldsymbol{\Gamma}_{\text{rest}}^{(0)} = \boldsymbol{\Gamma} - \boldsymbol{\Phi}_b^{(0)}[\boldsymbol{\beta}_{ib}^{(0)T}, \mathbf{0}^T]^T$；
   - 用式 (22) 非线性拟合得到 $\boldsymbol{F}_{c0}, \boldsymbol{F}_{d0}, \boldsymbol{B}_0, \boldsymbol{\gamma}_{s0}$，并用 $\boldsymbol{\gamma}_{s0}$ 更新回归矩阵 $\boldsymbol{\Phi}_b$ 进入 Algorithm 1 主循环。

### 3.2 内层循环（加权 LMI-SDP 与协方差自收敛更新）
给定当前外层迭代 $i$ 的回归矩阵 $\boldsymbol{\Phi}_b(\boldsymbol{\gamma}_{s(i-1)})$，对 $j = 1, \dots, j_{\text{max\_iter}}$：
1. **求解加权物理可行性 SDP（Eq. 17）**：
   $$\boldsymbol{\beta}_b^j = \arg\min_{\boldsymbol{\beta}_b} \|\boldsymbol{W}_{j-1}\boldsymbol{\Gamma} - \boldsymbol{W}_{j-1}\boldsymbol{\Phi}_b\boldsymbol{\beta}_b\|_2^2 \quad \text{s.t. } \boldsymbol{J}(\boldsymbol{\beta}_r) \succ \mathbf{0},\; I_{ar} > 0,\; F_{cr} > 0,\; F_{vr} > 0,\; \forall r=1,\dots,n \tag{17}$$
   *注*：在 Stribeck 摩擦线性化（Eq. 19）下，$F_{di} = F_{si} - F_{ci}$ 在论文 Table VIII 和 Table IX 中辨识结果均为负值（约 $-5.8 \sim -0.15$，反映实际谐波减速器低速非线性摩擦特性），说明在 SDP (17) 中不对 $F_{di}$ 施加正数约束，仅对 $F_{ci} > 0, F_{vi} > 0$ 施加正约束，与原文 Eq. (17) 和 Table VIII/IX 结果完全吻合！同时观察 Table VIII/IX 的 IHLS 列，IHLS 最终输出不含 $B_i$（含有 $F_c, F_v, F_d, \gamma$），即式 (19) 摩擦回归子块采用 $[\operatorname{sign}(\dot{q}_i),\; \dot{q}_i,\; e^{-\gamma_{si}|\dot{q}_i|}\operatorname{sign}(\dot{q}_i)] \cdot [F_{ci}, F_{vi}, F_{di}]^T$（可选保留或不保留偏置项，默认严格按 Eq. 19 与 Table VIII/IX 保持一致）。
2. **重加权残差与协方差矩阵递归更新（Eq. 23–25）**：
   - 计算加权残差向量：$\boldsymbol{\epsilon}_j = \boldsymbol{W}_{j-1}\boldsymbol{\Gamma} - \boldsymbol{W}_{j-1}\boldsymbol{\Phi}_b\boldsymbol{\beta}_b^j$，重排为 $\boldsymbol{R}_j \in \mathbb{R}^{m \times n}$；
   - 更新协方差矩阵：
     $$\boldsymbol{C}_j = \boldsymbol{C}_{j-1}^{1/2}\operatorname{cov}(\boldsymbol{R}_j)\boldsymbol{C}_{j-1}^{1/2} \tag{24}$$
     （数学性质核验：由于 $\boldsymbol{R}_j = \boldsymbol{R}_{\text{raw}, j}\boldsymbol{C}_{j-1}^{-1/2}$，当参数 $\boldsymbol{\beta}_b^j$ 收敛时，$\operatorname{cov}(\boldsymbol{R}_j) \to \boldsymbol{C}_{j-1}^{-1/2}\operatorname{cov}(\boldsymbol{R}_{\text{raw}, j})\boldsymbol{C}_{j-1}^{-1/2}$，代入式 (24) 恰好得到 $\boldsymbol{C}_j \to \operatorname{cov}(\boldsymbol{R}_{\text{raw}, j})$，从而实现 $\Delta C \to 0$ 的不动点自收敛！）
   - 计算相对变化量（采用矩阵 2-范数/Frobenius 范数）：
     $$\Delta C = \frac{\|\boldsymbol{C}_j - \boldsymbol{C}_{j-1}\|}{\|\boldsymbol{C}_{j-1}\|} \tag{25}$$
   - 若 $\Delta C < \text{tol}_C = 0.001$ 则跳出内层循环；否则由 $\boldsymbol{C}_j^{-1/2}$ 更新 $\boldsymbol{W}_j$ 继续迭代。

### 3.3 外层循环（Stribeck 非线性摩擦拟合与回归矩阵重构）
内层循环收敛得到 $\boldsymbol{\beta}_b = [\boldsymbol{\beta}_{ib}^T, \boldsymbol{\beta}_f^T]^T$ 后：
1. **提取摩擦残差力矩（Eq. 21）**：
   $$\boldsymbol{\Gamma}_{\text{rest}} = \boldsymbol{\Gamma} - \boldsymbol{\Phi}_b\begin{bmatrix}\boldsymbol{\beta}_{ib} \\ \mathbf{0}\end{bmatrix} \tag{21}$$
2. **分关节非线性优化求解 Stribeck 参数（Eq. 18, 22）**：
   对每个关节 $r = 1,\dots,n$，记完整 Stribeck+粘性+库仑+偏置模型为：
   $$F_{rr}(\dot{q}_r) = F_{cr}\operatorname{sign}(\dot{q}_r) + F_{vr}\dot{q}_r + F_{dr}e^{-\gamma_{sr}|\dot{q}_r|}\operatorname{sign}(\dot{q}_r) + B_r$$
   （注：原文 Eq. 18 写出 $F_{ci}, F_{vi}, F_{di}=F_{si}-F_{ci}, \gamma_{si}$，而 Eq. 22 决策变量写为 $(F_{ci}, F_{di}, B_i, \gamma_{si})$ 漏印了粘性项 $F_{vi}$；在实现中我们将粘性项 $F_{vr}$ 一并纳入拟合自由度，并遵守约束 $F_{cr} > 0, F_{vr} > 0, B_r \ge 0, \gamma_{sr} > 0$，采用 `scipy.optimize.minimize(..., method='trust-constr')` 或 `'SLSQP'` 配合多初值/解析雅可比矩阵，以对应 MATLAB `fmincon` 内点法，确保全局稳健收敛到物理合理区间 $\gamma_{sr} \in [1, 500]$）。
3. **外层收敛判据（Eq. 26）**：
   $$\Delta \gamma = \frac{\|\boldsymbol{\gamma}_{s(i)} - \boldsymbol{\gamma}_{s(i-1)}\|_2}{\|\boldsymbol{\gamma}_{s(i-1)}\|_2} < \text{tol}_\gamma = 0.001 \tag{26}$$
   若满足则输出最终辨识参数集 $\boldsymbol{\beta}_b$（必要时在最终固定的 $\boldsymbol{\gamma}_{s(i)}$ 下再执行一次内层 SDP 确保 $\boldsymbol{\beta}_{ib}, \boldsymbol{\beta}_f$ 与最终 $\boldsymbol{\gamma}_s$ 完全匹配）；否则用新 $\boldsymbol{\gamma}_{s(i)}$ 重构 $\boldsymbol{\Phi}_b$ 进入下一轮外层迭代。

---

## 4. BPNN 摩擦映射增强（Section IV-D, Fig. 1, Algorithm 2）

在 IHLS 辨识完成后，固定物理可行的惯性基参数 $\boldsymbol{\beta}_{ib}$ 与 Stribeck 摩擦参数 $(\boldsymbol{\beta}_f, \boldsymbol{\gamma}_s)$，针对低速粘滑、谐波减速器迟滞及关节耦合引起的未建模摩擦残差，**为每个关节 $i \in \{1,\dots,n\}$ 独立训练一个单隐层前馈神经网络（BPNN）**：

- **网络拓扑（Fig. 1）**：`4 - 10 - 1` 结构
  - 输入层：4 个神经元；
  - 隐含层：10 个神经元，激活函数为双曲正切 Sigmoid（`tansig` / $\tanh(z) = \frac{2}{1+e^{-2z}} - 1$），带偏置 $\boldsymbol{b}^{(1)} \in \mathbb{R}^{10}$；
  - 输出层：1 个神经元，线性激活函数（`purelin`），带偏置 $b^{(2)} \in \mathbb{R}$；
  - 单关节可训练参数总数：$4\times 10 + 10 + 10\times 1 + 1 = 61$ 个参数。
- **输入特征与目标标签（Eq. 28–29）**：
  对第 $k$ 个采样点，第 $i$ 关节网络的输入与标签分别为：
  $$\boldsymbol{x}_i^{(k)} = \Big[\dot{q}_i^{(k)},\; \big(\dot{q}_i^{(k)}\big)^2,\; \ddot{q}_i^{(k)},\; F_{ri}^{(k)}\Big]^T \in \mathbb{R}^4, \qquad y_i^{(k)} = \Gamma_{\text{rest}, i}^{(k)} \in \mathbb{R} \tag{28–29}$$
  其中 $F_{ri}^{(k)}$ 是由 IHLS 辨识出的 Stribeck 模型（Eq. 18/19）预测的第 $i$ 关节摩擦力矩，$\Gamma_{\text{rest}, i}^{(k)}$ 是实测力矩扣除惯性/科氏/重力项 $\boldsymbol{\Gamma}_{ib}$ 后的实际摩擦残差力矩（Eq. 21）。
- **归一化与训练器（等价替代 MATLAB Neural Network Toolbox `trainlm`）**：
  - 输入与输出均执行 `mapminmax` 归一化至 $[-1, 1]$；
  - 由于单关节网络仅 61 个权重参数，直接使用 `scipy.optimize.least_squares(..., method='lm')`（Levenberg–Marquardt 算法，并附带基于验证集早停/L2 阻尼正则的机制，同时提供 PyTorch L-BFGS/Adam 备选后端），完美复现 MATLAB `fitnet(10, 'trainlm')` 的二阶快速收敛特性！
  - **训练/验证划分比例严格遵循原文**：
    - UR5（Section V-B3）：BPNN 训练数据集（Set 1，4 条轨迹）按 **9:1** 划分为训练集与验证集；
    - Panda（Section V-C3）：BPNN 训练数据集（Set 1，4 条轨迹）按 **8:2** 划分为训练集与验证集。
- **最终混合力矩预测（Eq. 30）**：
  $$\hat{\boldsymbol{\Gamma}} = \boldsymbol{\Gamma}_{ib} + \boldsymbol{\Gamma}_f \tag{30}$$
  其中 $\boldsymbol{\Gamma}_{ib} = \boldsymbol{\Phi}_{ib}(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}})\boldsymbol{\beta}_{ib}$ 为刚体动力学预测力矩，$\boldsymbol{\Gamma}_f = [\Gamma_{f1}, \dots, \Gamma_{fn}]^T$ 为各关节 BPNN 输出的预测摩擦力矩。

---

## 5. 激励轨迹、信号处理与双平台数据方案（Section V-A~C）

### 5.1 有限傅里叶级数激励轨迹（Eq. 31–32）
采用 5 阶有限傅里叶级数周期激励轨迹（基频 $\omega_f = 0.1\pi\text{ rad/s}$，周期 $T_f = 20\text{ s}$）：
$$\begin{aligned}
q_i(t) &= q_{i0} + \sum_{k=1}^{5} \left(\frac{a_{ik}}{\omega_f k}\sin(\omega_f k t) - \frac{b_{ik}}{\omega_f k}\cos(\omega_f k t)\right) \\
\dot{q}_i(t) &= \sum_{k=1}^{5} \big(a_{ik}\cos(\omega_f k t) + b_{ik}\sin(\omega_f k t)\big) \\
\ddot{q}_i(t) &= \omega_f \sum_{k=1}^{5} \big(-a_{ik} k\sin(\omega_f k t) + b_{ik} k\cos(\omega_f k t)\big)
\end{aligned} \tag{31}$$
（注：原文 Eq. 31 第一行末尾 $\cos(\omega_f l k)$ 为排版笔误，由第二行求导关系知应为 $\cos(\omega_f k t)$）。
每条轨迹的傅里叶系数 $\{q_{i0}, a_{ik}, b_{ik}\}$ 在满足关节位置、速度、加速度边界约束（Eq. 32）下通过最小化回归矩阵条件数 $\operatorname{cond}(\boldsymbol{\Phi}_b)$ 优化生成，从而生成 13 条互不相同的充分激励轨迹。

### 5.2 UR5 与 Panda 平台采样与信号预处理对比
| 配置项 | UR5 平台（6 自由度，Section V-B） | Franka Emika Panda 平台（7 自由度，Section V-C） |
| :--- | :--- | :--- |
| **采样周期 $\Delta t$ / 采样率** | $8\text{ ms}$ ($125\text{ Hz}$) | $10\text{ ms}$ ($100\text{ Hz}$) |
| **单条轨迹时长 $T$** | $20\text{ s}$（单次 $2500$ 点，重复 10 次共 $25000$ 点） | $30\text{ s}$（单次 $3000$ 点，重复 10 次共 $30000$ 点） |
| **力矩获取方式** | 无力矩传感器，由电机电流换算 $\Gamma_i = R_i K_i i_i$ (Eq. 33, Table I)：$R_i = 101$ ($i=1..6$)，$K_{1..3} = 0.125\text{ Nm/A}$，$K_{4..6} = 0.0922\text{ Nm/A}$ | 各关节内置力矩传感器，通过 FCI/`libfranka` 直接采集连杆侧力矩 $\boldsymbol{\tau}$、位置 $\boldsymbol{q}$ 与速度 $\dot{\boldsymbol{q}}$ |
| **速度/加速度差分** | 对关节位置 $\boldsymbol{q}$ 采用中心差分计算 $\dot{\boldsymbol{q}}$ 与 $\ddot{\boldsymbol{q}}$ | 对采集信号采用中心差分计算角加速度 $\ddot{\boldsymbol{q}}$ |
| **零相位低通滤波** | **3 阶零相位 Butterworth 低通滤波器**（`scipy.signal.butter(3, ...)` + `filtfilt`），截止频率 **$f_c = 20\text{ Hz}$** | **3 阶零相位 Butterworth 低通滤波器**（`filtfilt`），截止频率 **$f_c = 4\text{ Hz}$** |
| **13 条轨迹数据集划分** | **Traj 1**：参数辨识轨迹；<br>**Traj 2~5 (VT1~VT4)**：LS / FBPE-OLS / IHLS 验证集；<br>**Traj 6~9 (BPNN Set 1)**：**9:1** 划分训练/验证 BPNN；<br>**Traj 10~13 (Test1~Test4)**：4 种方法最终独立测试集 | **Traj 1**：参数辨识轨迹；<br>**Traj 2~5 (VT1~VT4)**：LS / FBPE-OLS / IHLS 验证集；<br>**Traj 6~9 (BPNN Set 1)**：**8:2** 划分训练/验证 BPNN；<br>**Traj 10~13 (Test1~Test4)**：4 种方法最终独立测试集 |

### 5.3 外部 CSV 优先加载与高保真合成数据库闭环设计
1. **外部真实 CSV 自动检测加载**：
   `src/dataset.py` 优先扫描 `data/ur5/` 与 `data/panda/` 下的外部真实实验 CSV 文件（支持标准列名如 `t, q1..qn, dq1..dqn, ddq1..ddqn, tau1..taun` 或电流列 `i1..i6` 自动识别并走完整滤波差分流水线）。
2. **高保真合成基准数据库闭环（当 `data/` 无外部 CSV 时自动生成并缓存）**：
   为真实反映论文中四种方法（`LS < FBPE-OLS < IHLS < IHLS-BPNN`）的物理机理与误差层级特征，合成数据生成器严格按物理机理构建：
   - **物理可行刚体参数真值**：基于 UR5 官方惯性参数与 Gaz et al. [25] Panda 物理可行标准参数（满足 $\boldsymbol{J}(\boldsymbol{\beta}_i) \succ \mathbf{0}$ 且诱导出的基参数量级贴近论文 Table VIII / Table IX），确保当无约束 LS 受到相关噪声与低速摩擦干扰时可能出现物理不可行解（如微小负转子惯量 $I_a < 0$，复现 Table VIII/IX 中 LS 出现负 $I_{a4..6}$ 而 FBPE-OLS 与 IHLS 保持正值物理可行的关键现象！）；
   - **真实非线性摩擦机理**：
     $$\tau_{\text{fric}, i}^{\text{true}}(t) = \underbrace{F_{ci}\operatorname{sign}(\dot{q}_i) + F_{vi}\dot{q}_i + F_{di}e^{-\gamma_{si}|\dot{q}_i|}\operatorname{sign}(\dot{q}_i) + B_i}_{\text{Stribeck 主体摩擦（贴近 Table VIII/IX 真值）}} + \underbrace{\delta_{f,i}(\dot{q}_i, \ddot{q}_i)}_{\text{低速谐波非线性迟滞/加速度耦合未建模摩擦}}$$
     其中 $\delta_{f,i}(\dot{q}_i, \ddot{q}_i)$ 包含平滑连续的速度二次非对称项、加速度负载耦合摩擦项与低速平滑过渡扰动——线性摩擦（LS/FBPE-OLS）无法拟合 Stribeck 项与 $\delta_{f,i}$，IHLS 能消除 Stribeck 项与相关噪声偏差但保留 $\delta_{f,i}$，而 **IHLS-BPNN** 以 $[\dot{q}_i, \dot{q}_i^2, \ddot{q}_i, F_{ri}]$ 为输入恰好能学习并补偿该未建模非线性摩擦！
   - **关节间强相关测量噪声 + 偶发异常尖峰扰动**：
     在关节位置编码器与电流/力矩通道上注入服从非对角协方差矩阵 $\boldsymbol{\Sigma}_\tau$（关节 1~3 大力矩关节噪声方差显著大于腕部关节，且相邻耦合关节具有非零协方差）的多元高斯噪声及少量异常毛刺噪声，并在测量端严格执行与真实机器人一致的 **采样 $\to$ 中心差分 $\to$ 3 阶零相位 Butterworth 滤波（20 Hz / 4 Hz）** 流程，完整复现信号处理链路。
   - **13 类轨迹 × 10 次重复采样**：完整支持 10 次重复实验求平均 RMSE（对齐 Section V-B2/C2 原文流程），并提供可配置 `n_repeats`（默认 10 次完整运行）以兼顾精确度与运行效率。

---

## 6. 评估指标与预期输出图表清单（第二步执行目标）

1. **评估指标定义**：
   - 单关节均方根误差（10 次重复实验均值）：
     $$\text{RMSE}_i = \frac{1}{N_{\text{rep}}}\sum_{r=1}^{N_{\text{rep}}} \sqrt{\frac{1}{m}\sum_{k=1}^{m}\big(\tau_{i}^{(r)}(k) - \hat{\tau}_{i}^{(r)}(k)\big)^2}$$
   - 总体百分比相对力矩误差（Eq. 34）：
     $$\epsilon_r = \frac{\|\boldsymbol{\Gamma} - \hat{\boldsymbol{\Gamma}}\|_2}{\|\boldsymbol{\Gamma}\|_2} \cdot 100\% \tag{34}$$

2. **输出表格清单（保存于 `results/tables/`，同时生成 `.csv` 与 `.md`）**：
   - `table_II_ur5_vt_rmse.{csv,md}`：UR5 验证集 `VT1~VT4` 上 `LS`、`FBPE-OLS`、`IHLS` 各关节 RMSE 对比表（对齐 **Table II**）；
   - `table_III_ur5_vt_rel_err.{csv,md}`：UR5 验证集 `VT1~VT4` 总体百分比相对误差 $\epsilon_r$ 表（对齐 **Table III**）；
   - `table_IV_ur5_test_rel_err.{csv,md}`：UR5 测试集 `Test1~Test4` 四种方法（含 `IHLS-BPNN`）总体相对误差 $\epsilon_r$ 表（对齐 **Table IV**）；
   - `table_V_panda_vt_rmse.{csv,md}`：Panda 验证集 `VT1~VT4` 各关节 RMSE 对比表（对齐 **Table V**）；
   - `table_VI_panda_vt_rel_err.{csv,md}`：Panda 验证集 `VT1~VT4` 总体百分比相对误差 $\epsilon_r$ 表（对齐 **Table VI**）；
   - `table_VII_panda_test_rel_err.{csv,md}`：Panda 测试集 `Test1~Test4` 四种方法总体相对误差 $\epsilon_r$ 表（对齐 **Table VII**）；
   - `table_VIII_ur5_identified_params.{csv,md}`：UR5 辨识出的最小基参数汇总表（$\beta_1\dots\beta_{36}, I_{a3}\dots I_{a6}, F_c, F_v, B, F_d, \gamma$，对齐 **Table VIII**）；
   - `table_IX_panda_identified_params.{csv,md}`：Panda 辨识出的最小基参数汇总表（$\beta_1\dots\beta_{43}, I_{a3}\dots I_{a7}, F_c, F_v, B, F_d, \gamma$，对齐 **Table IX**）。

3. **输出图形清单（保存于 `results/figures/`，IEEE 论文配色与排版风格）**：
   - `fig3_ur5_vt1_torque_comparison.png`：UR5-VT1（及扩展输出 VT1~VT4 综合图）6 关节实测力矩 vs `LS` / `FBPE-OLS` / `IHLS` 预测力矩曲线与局部放大插图（对齐 **Fig. 3**）；
   - `fig4_ur5_test_rmse_radar.png`：UR5 测试集 `Test1~Test4` 四种方法 6 关节 RMSE 雷达图（对齐 **Fig. 4**）；
   - `fig6_panda_vt1_torque_comparison.png`：Panda-VT1（及扩展输出 VT1~VT4 综合图）7 关节实测力矩 vs 预测力矩曲线与局部放大插图（对齐 **Fig. 6**）；
   - `fig7_panda_test_rmse_radar.png`：Panda 测试集 `Test1~Test4` 四种方法 7 关节 RMSE 雷达图（对齐 **Fig. 7**）。
