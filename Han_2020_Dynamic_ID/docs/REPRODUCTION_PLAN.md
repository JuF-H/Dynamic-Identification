# 《An Iterative Approach for Accurate Dynamic Model Identification of Industrial Robots》（Han et al., 2020）复现方案与公式对齐说明

> **对应原论文**：Yong Han, Jianhua Wu, Chao Liu, and Zhenhua Xiong, *"An Iterative Approach for Accurate Dynamic Model Identification of Industrial Robots,"* IEEE Transactions on Robotics (T-RO), Vol. 36, No. 5, pp. 1577–1594, Oct. 2020.  
> **本地归档路径**：`Han_2020_Dynamic_ID/docs/Han_2020_Dynamic_Model_Identification.pdf`

---

## 0. 工程架构与运行环境规划

### 0.1 目录与模块职责划分
所有文件严格限定在 `Han_2020_Dynamic_ID/` 顶层目录内，按职责模块化拆分如下：

```text
Han_2020_Dynamic_ID/
├── docs/
│   ├── Han_2020_Dynamic_Model_Identification.pdf  # 论文原文归档
│   └── REPRODUCTION_PLAN.md                       # 复现方案与数学公式对齐文档（本文档）
├── src/
│   ├── __init__.py
│   ├── kinematics_dh.py          # Foxbot A-05-2 改进 DH 运动学与重力/空间旋量递推
│   ├── dynamics_regressor.py     # 标准回归矩阵 W(q,dq,ddq)、最小回归矩阵 Y(q,dq,ddq; alpha)、映射矩阵 G 与参数投影
│   ├── trajectory_opt.py         # 多谐波激励轨迹参数化、子回归矩阵条件数目标 (Criterion 1~3) 与 SLSQP/内点法优化
│   ├── signal_processing.py      # 6 Hz 四阶零相位 Butterworth 滤波、中心差分求导、降采样与电流-力矩换算
│   ├── weight_functions.py       # T 类硬下降权重函数 (阈值=3.0) 与 Huber 权重函数 (H=1.345) 及单调更新算子
│   ├── friction_model.py         # 摩擦力矩剥离估计 (Eq. 29) 与非线性摩擦指数 alpha 内点法/信赖域拟合 (Eq. 30-31)
│   ├── lmi_sdp_solver.py         # 基于 CVXPY 的半定规划 (SDP) 物理可行性约束求解器 (Eq. 15, Eq. 23) 与末轮 BPFC 修正器
│   ├── iterative_identifier.py   # L1-L2-L3 三层嵌套辨识主框架（统一支持 Method 1, 2, 3, 4 与 Method 2+BPFC 加速模式）
│   ├── residual_analysis.py      # 残差统计检验：正态概率图 (Q-Q)、自相关函数 (ACF)、残差-拟合响应/速度散点分析
│   └── dataset_io.py             # 高保真合成数据闭环生成器与外部标准 CSV 实验数据加载/校验接口
├── scripts/
│   ├── generate_dataset.py       # 运行激励轨迹与验证轨迹优化，生成高保真合成训练/验证数据集并导出 CSV
│   ├── run_identification.py     # 运行 Method 1~4 及 Method 2+BPFC 加速模式对比实验，记录收敛轨迹与耗时
│   └── evaluate_and_plot.py      # 交叉验证评估（全速度段 vs |dq|>0.05 rad/s）并输出论文对齐图表与汇总表格
├── data/
│   ├── synthetic/                # 合成激励集 (5 段轨迹, 5000 点) 与交叉验证集 (4 段轨迹, 4000 点) 及真值参数 JSON/CSV
│   └── external_csv_template/    # 真实机器人采样数据标准 CSV 模板与字段说明
├── results/
│   ├── figures/                  # 收敛曲线、正态概率图、自相关图、摩擦拟合曲线、交叉验证残差对比图
│   └── tables/                   # Method 1~4 辨识参数表 (对齐 Table VI)、RMS 误差与耗时对比表 (对齐 Table IV, V, VII, VIII, IX)
└── tests/
    ├── test_regressor_and_G.py   # 验证 W*theta == Y*pi 恒等式、映射矩阵 G 双射可逆性及物理子块维度
    ├── test_signal_and_traj.py   # 验证轨迹初速度为零约束、边界约束及零相位滤波无相移特性
    ├── test_weights_and_loops.py # 验证 T 类/Huber 权重单调不增性、Omega 协方差归一化及摩擦拟合收敛性
    └── test_lmi_feasibility.py   # 验证 SDP/BPFC 解严格满足各连杆伪惯量矩阵正定 (LMI > 0) 与摩擦正值约束
```

### 0.2 Python 环境配置方案
经检测本地 Conda 环境，`py311`（`D:\Softwares\anaconda3\envs\py311`）已预装 `numpy 2.4.6`、`scipy 1.17.1`、`matplotlib 3.11.2`、`pytest 9.2.0`。
- **选用环境**：`py311`（不动 `base` 及其他业务环境）。
- **需补充安装的轻量纯科学计算包**：`cvxpy`（含默认开源锥规划/SDP 求解器 `scs` 与 `clarabel`，用于求解 LMI 半定规划）及 `pandas`（用于 CSV 数据读写与结果制表）。

---

## 1. 动力学建模与最小参数集（Section II & Appendix）

### 1.1 Foxbot A-05-2 改进 DH（Modified DH）运动学模型
根据论文 **Fig. 6** 与 **Table I**，6 自由度串联工业机器人 Foxbot A-05-2 采用 **Modified Denavit–Hartenberg (MDH, Craig 约定)** 建模，相邻连杆变换矩阵为：

$$
{}^{j-1}_{j}T(q_j) = \operatorname{Rot}_x(\alpha_{j-1}^{\text{MDH}}) \cdot \operatorname{Trans}_x(a_{j-1}^{\text{MDH}}) \cdot \operatorname{Rot}_z(\theta_j) \cdot \operatorname{Trans}_z(d_j)
$$

论文 Table I 给出的 6 个旋转关节 MDH 参数（单位统一转换为国际单位制 SI：$\text{m}, \text{rad}$）如下：

| 连杆 $j$ | $\alpha_j\ (\text{rad})$ | $a_j\ (\text{m})$ | $d_j\ (\text{m})$ | $\theta_j\ (\text{rad})$（含零位偏置） |
| :---: | :---: | :---: | :---: | :---: |
| 1 | $0$ | $0$ | $d_1 = 0.360$ | $q_1 + 0$ |
| 2 | $-\pi/2$ | $a_2 = 0.075$ | $0$ | $q_2 - \pi/2$ |
| 3 | $0$ | $a_3 = 0.270$ | $0$ | $q_3 + 0$ |
| 4 | $-\pi/2$ | $a_4 = 0.110$ | $d_4 = 0.306$ | $q_4 + 0$ |
| 5 | $\pi/2$ | $0$ | $0$ | $q_5 + 0$ |
| 6 | $-\pi/2$ | $0$ | $0$ | $q_6 + 0$ |

- **重力加速度设定**：基坐标系 $Z_0$ 轴竖直向上（见 Fig. 6），基座重力加速度矢量为 ${}^0\mathbf{g} = [0,\ 0,\ -9.81]^T\ \text{m/s}^2$（向上等效线加速度 ${}^0\dot{\mathbf{v}}_0 = [0,\ 0,\ +9.81]^T\ \text{m/s}^2$）。
- **电机增益与减速比（Table III）**：用于电机侧电流指令向关节侧力矩换算 $\tau_j = k_{m,j} \cdot N_j \cdot i_j$，以及转子等效转动惯量 $Ia_j$ 的量级标定：
  - 电机力矩常数 $[4.75,\ 4.75,\ 4.75,\ 1.1875,\ 1.1875,\ 1.1875]\ (\text{N}\cdot\text{m/A}$ 或对应标定增益$)$
  - 减速比 $[120,\ 120,\ 120,\ 80,\ 80,\ 50]$

### 1.2 标准动力学参数向量 $\boldsymbol{\theta}$ 与标准惯性参数 $\boldsymbol{\pi}_s$
逆动力学方程（Eq. 1 & Eq. 3）：

$$
\boldsymbol{\tau} = \mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} + \mathbf{C}(\mathbf{q},\dot{\mathbf{q}})\dot{\mathbf{q}} + \mathbf{g}(\mathbf{q}) + \mathbf{f}(\dot{\mathbf{q}}) = \mathbf{W}(\mathbf{q},\dot{\mathbf{q}},\ddot{\mathbf{q}})\cdot \boldsymbol{\theta}
$$

对每个连杆 $j \in \{1,\dots,6\}$，完整的 14 维标准参数为：

$$
\boldsymbol{\theta}^j = [\underbrace{XX_j,\ XY_j,\ XZ_j,\ YY_j,\ YZ_j,\ ZZ_j}_{\text{关于连杆坐标系原点 } O_j \text{ 的惯性张量 } \mathbf{L}_j},\ \underbrace{MX_j,\ MY_j,\ MZ_j}_{\text{一阶矩 } \mathbf{l}_j = M_j \mathbf{c}_j},\ M_j,\ Ia_j,\ \underbrace{Fv_j,\ Fc_j,\ B_j}_{\text{关节摩擦参数}}]^T \in \mathbb{R}^{14}
$$

6 个连杆共计 $14 \times 6 = 84$ 个标准参数。为与论文 **Eq. (23)** 中的线性双射映射 $\boldsymbol{\pi}_s = \mathbf{G}^{-1}[\boldsymbol{\pi}_b^T,\ \boldsymbol{\pi}_d^T]^T$ 完全对齐，我们将参数划分为**标准惯性参数 $\boldsymbol{\pi}_s$** 与**摩擦参数 $\boldsymbol{\pi}_f$**：
1. **标准惯性参数 $\boldsymbol{\pi}_s \in \mathbb{R}^{66}$**：每个连杆包含 11 个惯性相关参数（6 个惯量分量 + 3 个一阶矩 + 1 个质量 + 1 个转子/减速器等效轴向惯量 $Ia_j$）：
   $$\boldsymbol{\pi}_{s,j} = [XX_j,\ XY_j,\ XZ_j,\ YY_j,\ YZ_j,\ ZZ_j,\ MX_j,\ MY_j,\ MZ_j,\ M_j,\ Ia_j]^T \in \mathbb{R}^{11}, \quad \boldsymbol{\pi}_s = [\boldsymbol{\pi}_{s,1}^T,\dots,\boldsymbol{\pi}_{s,6}^T]^T \in \mathbb{R}^{66}$$
   > *注：连杆 1 绕竖直 $Z_1$ 轴旋转，重力不做功且基座固定，但其惯量矩阵 $\mathbf{L}_1$、一阶矩 $\mathbf{l}_1$、质量 $M_1$ 均完整纳入 $\boldsymbol{\pi}_s \in \mathbb{R}^{66}$ 中，以使每个连杆 $j=1,\dots,6$ 都能统一施加 Eq. (23) 的 $4\times 4$ 伪惯量 LMI 正定约束。*
2. **摩擦参数 $\boldsymbol{\pi}_f \in \mathbb{R}^{18}$**：对应最小参数集中的 $\pi_{41} \sim \pi_{58}$：
   $$\boldsymbol{\pi}_f = [Fv_1,\dots,Fv_6,\ Fc_1,\dots,Fc_6,\ B_1,\dots,B_6]^T \in \mathbb{R}^{18}$$

### 1.3 58 维最小参数集 $\boldsymbol{\pi} = [\boldsymbol{\pi}_b^T,\ \boldsymbol{\pi}_f^T]^T$（Appendix Eq. 35–53）
由论文 **Appendix** 给出的解析重组公式，Foxbot A-05-2 的最小参数集共 $p = 58$ 维，其中 **40 个惯性基参数 $\boldsymbol{\pi}_b = [\pi_1,\dots,\pi_{40}]^T$**、**18 个摩擦参数 $\boldsymbol{\pi}_f = [\pi_{41},\dots,\pi_{58}]^T$**：

- **连杆惯量与低阶耦合项（$\pi_1 \sim \pi_{26}$，共 26 项）**：
  - $\pi_1 = \sum_{j=2}^6 M_j a_2^2 + \sum_{j=3}^6 M_j a_3^2 + \sum_{j=4}^6 M_j a_4^2 + \sum_{j=2}^3 YY_j + Ia_1 + ZZ_1$
  - $\pi_2 = -\sum_{j=3}^6 M_j a_3^2 + XX_2 - YY_2$, $\quad \pi_3 = XY_2$, $\quad \pi_4 = XZ_2 - MZ_3 a_3$, $\quad \pi_5 = YZ_2$
  - $\pi_6 = \sum_{j=3}^6 M_j a_3^2 + Ia_2 + ZZ_2$
  - $\pi_7 = 2 MZ_4 d_4 + \sum_{j=4}^6 M_j (d_4^2 - a_4^2) + XX_3 - YY_3 + YY_4$
  - $\pi_8 = XY_3 - MZ_4 a_4 - \sum_{j=4}^6 M_j a_4 d_4$, $\quad \pi_9 = XZ_3$, $\quad \pi_{10} = YZ_3$
  - $\pi_{11} = YY_4 + ZZ_3 + 2 MZ_4 d_4 + \sum_{j=4}^6 M_j(a_4^2 + d_4^2)$
  - $\pi_{12} = XX_4 - YY_4 + YY_5$, $\quad \pi_{13} = XY_4$, $\quad \pi_{14} = XZ_4$, $\quad \pi_{15} = YZ_4$, $\quad \pi_{16} = YY_5 + ZZ_4$
  - $\pi_{17} = XX_5 - YY_5 + YY_6$, $\quad \pi_{18} = XY_5$, $\quad \pi_{19} = XZ_5$, $\quad \pi_{20} = YZ_5$, $\quad \pi_{21} = ZZ_5 + YY_6$
  - $\pi_{22} = XX_6 - YY_6$, $\quad \pi_{23} = XY_6$, $\quad \pi_{24} = XZ_6$, $\quad \pi_{25} = YZ_6$, $\quad \pi_{26} = ZZ_6$
- **一阶矩/重力重组项（$\pi_{27} \sim \pi_{36}$，共 10 项）**：
  - $\pi_{27} = MX_2 + \sum_{j=3}^6 M_j a_3$, $\quad \pi_{28} = MY_2$
  - $\pi_{29} = MX_3 + \sum_{j=4}^6 M_j a_4$, $\quad \pi_{30} = MY_3 + MZ_4 + \sum_{j=4}^6 M_j d_4$
  - $\pi_{31} = MX_4$, $\quad \pi_{32} = MY_4 - MZ_5$
  - $\pi_{33} = MX_5$, $\quad \pi_{34} = MY_5 + MZ_6$
  - $\pi_{35} = MX_6$, $\quad \pi_{36} = MY_6$
- **关节 3~6 独立转子等效惯量（$\pi_{37} \sim \pi_{40}$，共 4 项）**：
  - $\pi_{37} = Ia_3,\ \pi_{38} = Ia_4,\ \pi_{39} = Ia_5,\ \pi_{40} = Ia_6$（注：$Ia_1, Ia_2$ 已由于轴线平行/共线分别并入 $\pi_1, \pi_6$）
- **关节摩擦参数（$\pi_{41} \sim \pi_{58}$，共 18 项）**：
  - $\pi_{41..46} = [Fv_1,\dots,Fv_6]$, $\quad \pi_{47..52} = [Fc_1,\dots,Fc_6]$, $\quad \pi_{53..58} = [B_1,\dots,B_6]$

### 1.4 双射线性映射矩阵 $\mathbf{G} \in \mathbb{R}^{66 \times 66}$ 与最小回归矩阵 $\mathbf{Y}$ 的构造
根据 Sousa & Cortesão (2014) [33] 及论文 Eq. (23)：
1. **构造基参数行映射 $\mathbf{G}_b \in \mathbb{R}^{40 \times 66}$**：由上述 $\pi_1 \sim \pi_{40}$ 的解析表达式直接写出系数矩阵，使得 $\boldsymbol{\pi}_b = \mathbf{G}_b \boldsymbol{\pi}_s$。$\operatorname{rank}(\mathbf{G}_b) = 40$。
2. **补全不可辨识参数（Nonbase Parameters）$\boldsymbol{\pi}_d \in \mathbb{R}^{26}$ 与 $\mathbf{G}_d \in \mathbb{R}^{26 \times 66}$**：
   选取在 $\pi_1 \sim \pi_{40}$ 中被消去或成组耦合的 26 个互补标准惯性坐标作为自由辅助变量 $\boldsymbol{\pi}_d$：
   - 连杆 1 不可激励参数（9 个）：$XX_1, XY_1, XZ_1, YY_1, YZ_1, MX_1, MY_1, MZ_1, M_1$，外加用于拆分 $(Ia_1 + ZZ_1)$ 的 $Ia_1$（共 10 个）；
   - 连杆 2~6 被重组吸收的参数（16 个）：
     - 质量（5 个）：$M_2, M_3, M_4, M_5, M_6$；
     - 轴向一阶矩（5 个）：$MZ_2, MZ_3, MZ_4, MZ_5, MZ_6$；
     - 对角惯量与转子惯量拆分项（6 个）：$YY_2, Ia_2, YY_3, YY_4, YY_5, YY_6$。
   共计 $10 + 5 + 5 + 6 = 26$ 个标准参数作为 $\boldsymbol{\pi}_d = \mathbf{G}_d \boldsymbol{\pi}_s$（$\mathbf{G}_d$ 每行仅对应位置为 1）。
3. **双射性验证**：拼装 $\mathbf{G} = \begin{bmatrix} \mathbf{G}_b \\ \mathbf{G}_d \end{bmatrix} \in \mathbb{R}^{66 \times 66}$，该矩阵为稀疏初等变换矩阵，$\det(\mathbf{G}) \neq 0$ 且条件数极好，可直接求精确逆 $\mathbf{G}^{-1}$。
4. **最小回归矩阵 $\mathbf{Y}(\mathbf{q},\dot{\mathbf{q}},\ddot{\mathbf{q}}; \boldsymbol{\alpha}) \in \mathbb{R}^{6 \times 58}$ 的计算**：
   - 采用空间矢量牛顿-欧拉法（Recursive Newton-Euler对每个单位标准惯性参数或直接构造动能/势能旋量算子）精确计算无摩擦标准惯性回归矩阵 $\mathbf{W}_s(\mathbf{q},\dot{\mathbf{q}},\ddot{\mathbf{q}}) \in \mathbb{R}^{6 \times 66}$。
   - 利用映射关系 $\boldsymbol{\pi}_s = \mathbf{G}^{-1} \begin{bmatrix} \boldsymbol{\pi}_b \\ \boldsymbol{\pi}_d \end{bmatrix} = \mathbf{G}_{\text{inv}, b}\boldsymbol{\pi}_b + \mathbf{G}_{\text{inv}, d}\boldsymbol{\pi}_d$：由于机器人动力学对不可辨识子空间满足 $\mathbf{W}_s \mathbf{G}_{\text{inv}, d} \equiv \mathbf{0}$（我们将以此作为单元测试的强数学检验准则！），惯性最小回归矩阵直接由下式精确给出：
     $$\mathbf{Y}_{\text{inertial}}(\mathbf{q},\dot{\mathbf{q}},\ddot{\mathbf{q}}) = \mathbf{W}_s(\mathbf{q},\dot{\mathbf{q}},\ddot{\mathbf{q}})\cdot \mathbf{G}_{\text{inv}, b} \in \mathbb{R}^{6 \times 40}$$
   - 拼接含指数 $\boldsymbol{\alpha} = [\alpha_1,\dots,\alpha_6]^T$ 的摩擦回归子块 $\mathbf{Y}_f(\dot{\mathbf{q}}; \boldsymbol{\alpha}) \in \mathbb{R}^{6 \times 18}$：
     $$\mathbf{Y}_f(\dot{\mathbf{q}}; \boldsymbol{\alpha}) = \big[\operatorname{diag}(|\dot{q}_j|^{\alpha_j}\operatorname{sign}(\dot{q}_j)),\ \operatorname{diag}(\operatorname{sign}(\dot{q}_j)),\ \mathbf{I}_6\big]$$
     （顺序严格对齐 $\pi_{41..46}=Fv_{1..6},\ \pi_{47..52}=Fc_{1..6},\ \pi_{53..58}=B_{1..6}$）。
   - 最终最小回归矩阵：$\mathbf{Y}(\mathbf{q},\dot{\mathbf{q}},\ddot{\mathbf{q}}; \boldsymbol{\alpha}) = [\mathbf{Y}_{\text{inertial}},\ \mathbf{Y}_f] \in \mathbb{R}^{6 \times 58}$。

---

## 2. 激励轨迹优化与信号预处理（Section IV-B）

### 2.1 三频有限傅里叶级数参数化（Eq. 32）
每个关节 $j \in \{1,\dots,6\}$ 的周期激励轨迹由基频 $f_0 = 0.1\ \text{Hz}$（周期 $T_p = 10\ \text{s}$）的三组谐波 $f_1=0.1\ \text{Hz}, f_2=0.2\ \text{Hz}, f_3=0.4\ \text{Hz}$（角频率 $\omega_i = 2\pi f_i$）叠加而成：

$$
q_j(t) = \sum_{i=1}^{3} \left[ \mu_i^j \sin(\omega_i t) + \nu_i^j \cos(\omega_i t) \right] + \delta^j
$$

每个关节 7 个参数 $\boldsymbol{\beta}^j = [\mu_1^j, \mu_2^j, \mu_3^j, \nu_1^j, \nu_2^j, \nu_3^j, \delta^j]^T$，6 个关节共 $\boldsymbol{\beta} \in \mathbb{R}^{42}$。优化阶段将单周期 $10\ \text{s}$ 离散为 $m_0 = 100$ 个采样点（$\Delta t_{\text{opt}} = 0.1\ \text{s}$），并且**优化期间所有关节摩擦指数固定为 $\alpha_j = 1$**（Table II 脚注 $1^*$）。

### 2.2 物理量分类子回归矩阵与含噪声先验 $\boldsymbol{\Omega}_0$ 的优化目标（Eq. 34）
不同于按连杆划分子回归矩阵的传统做法，论文按**物理量纲类别**将归一化观测矩阵 $\mathbb{Y}^* \in \mathbb{R}^{600k \times 58}$（单次运动为 $600 \times 58$，其中 $\mathbf{Y}_t^* = \boldsymbol{\Omega}_0^{-1/2} \mathbf{Y}_t$）的列划分为三个子回归矩阵：
- **惯量类子回归矩阵 $\mathbb{Y}_i^*$（共 30 列）**：对应连杆二阶惯量张量与转子惯量 $\pi_1 \sim \pi_{26}$ 及 $\pi_{37} \sim \pi_{40}$；
- **重力/一阶矩类子回归矩阵 $\mathbb{Y}_g^*$（共 10 列）**：对应连杆一阶矩（重心×质量）$\pi_{27} \sim \pi_{36}$；
- **摩擦类子回归矩阵 $\mathbb{Y}_f^*$（共 18 列）**：对应关节摩擦参数 $\pi_{41} \sim \pi_{58}$。

论文对比了三种准则（Table II），我们将完整支持：
- **Criterion 1**：$J_1(\boldsymbol{\beta}) = \operatorname{cond}(\mathbb{Y}(\boldsymbol{\beta}))$
- **Criterion 2（用于生成 4 段交叉验证轨迹）**：
  $$J_2(\boldsymbol{\beta}) = 10\operatorname{cond}(\mathbb{Y}) + 5\operatorname{cond}(\mathbb{Y}_i) + \operatorname{cond}(\mathbb{Y}_g) + \operatorname{cond}(\mathbb{Y}_f)$$
- **Criterion 3（含测量噪声协方差先验 $\boldsymbol{\Omega}_0$，用于生成 5 段辨识轨迹，Eq. 34）**：
  $$J_3(\boldsymbol{\beta}) = 10\operatorname{cond}(\mathbb{Y}^*(\boldsymbol{\beta})) + 5\operatorname{cond}(\mathbb{Y}_i^*(\boldsymbol{\beta})) + \operatorname{cond}(\mathbb{Y}_g^*(\boldsymbol{\beta})) + \operatorname{cond}(\mathbb{Y}_f^*(\boldsymbol{\beta}))$$
  其中 $\boldsymbol{\Omega}_0 \in \mathbb{R}^{6 \times 6}$ 为关节侧测量力矩噪声协方差的先验估计（反映大关节 1~3 与腕部小关节 4~6 之间悬殊的噪声方差量级及耦合特征）。

**运动学约束条件（Eq. 34）**（对 $\forall j = 1,\dots,6$，令幅值 $A_i^j = \sqrt{(\mu_i^j)^2 + (\nu_i^j)^2}$）：
1. 初始时刻零速度约束：$\sum_{i=1}^3 \omega_i \mu_i^j = 0$
2. 关节位置上下限约束：$\sum_{i=1}^3 A_i^j + \delta^j \le q_{j,\max}, \quad -\sum_{i=1}^3 A_i^j + \delta^j \ge q_{j,\min}$
3. 关节速度解析上界：$\sum_{i=1}^3 \omega_i A_i^j \le \dot{q}_{j,\max}$
4. 关节加速度解析上界：$\sum_{i=1}^3 \omega_i^2 A_i^j \le \ddot{q}_{j,\max}$

**序贯累积多轨迹优化机制（Section IV-B）**：
- 第 $k$ 轮（辨识集 $k=1,\dots,5$；验证集 $k=1,\dots,4$），前 $k-1$ 段轨迹已固定为 $\mathbb{Y}^*_{\text{prev}} \in \mathbb{R}^{600(k-1)\times 58}$，当前优化最后 600 行 $\mathbb{Y}^*_k(\boldsymbol{\beta}_k)$ 拼接后的总矩阵条件数目标。
- 采用多随机初值重启策略（每次随机生成满足约束的可行初值，使用 `scipy.optimize.minimize(..., method='SLSQP')` 或 `'trust-constr'` 内点法求解；若连续 10 次随机重启无法降低目标值则判定收敛）。

### 2.3 信号预处理流水线（Section IV-B 末尾）
原始控制系统采样周期为 $T_s = 1\ \text{ms}$（采样率 $f_s = 1000\ \text{Hz}$，单周期 $10\ \text{s}$ 含 $10,000$ 点；为消除滤波器边界瞬态效应，仿真/采集时前后各延拓半个周期并在滤波后截取中间完整单周期）：
1. **零相位低通滤波**：设计四阶（`order=4`）Butterworth 低通滤波器，截止频率 $f_c = 6\ \text{Hz}$（激励最高频率 $0.4\ \text{Hz}$ 的 15 倍），使用 `scipy.signal.filtfilt` 对关节位置序列 $q_j[k]$ 进行前向-后向双向零相移滤波得到 $\tilde{q}_j[k]$。
2. **中心差分求导**：对滤波后位置 $\tilde{q}_j[k]$ 采用二阶中心差分计算速度与加速度：
   $$\dot{\tilde{q}}_j[k] = \frac{\tilde{q}_j[k+1] - \tilde{q}_j[k-1]}{2 T_s}, \qquad \ddot{\tilde{q}}_j[k] = \frac{\tilde{q}_j[k+1] - 2\tilde{q}_j[k] + \tilde{q}_j[k-1]}{T_s^2}$$
   （亦可等价调用二次中心差分并验证数值一致性）。
3. **10 倍降采样与单周期截取**：按比例 $D = 10$ 降采样（采样间隔变为 $10\ \text{ms}$，即 $100\ \text{Hz}$），每段 $10\ \text{s}$ 轨迹保留完整 1 个周期的 $1,000$ 个采样点。
   - **辨识集规模**：5 段 Criterion 3 轨迹 $\times 1000$ 点 $= 5000$ 个采样点，总观测矩阵 $\mathbb{Y} \in \mathbb{R}^{30000 \times 58}$（完全对齐论文 Table IV/VI/VII 脚注 `30 000 × 58 for 5000 selected samples`）。
   - **交叉验证集规模**：4 段 Criterion 2 轨迹 $\times 1000$ 点 $= 4000$ 个采样点，总观测矩阵 $\mathbb{Y}_{\text{val}} \in \mathbb{R}^{24000 \times 58}$（完全对齐论文 Table VIII 脚注 `24 000 × 58 for 4000 selected samples`）。

---

## 3. 三层嵌套迭代框架（Section III & Fig. 5 & Table VII）

整体辨识算法由外层 $L_3$（非线性摩擦指数 $\boldsymbol{\alpha}$ 更新）、中层 $L_2$（IRLS 样本权重 $\mathbf{W}$ 更新）和内层 $L_1$（通道噪声协方差 $\boldsymbol{\Omega}$ 更新与参数估计）组成，严格遵循论文 **Fig. 5** 流程图与 **Table VII** 停止准则。

### 3.1 初始化
- 记采样点数 $m = 5000$，自由度 $n = 6$，基参数维度 $p = 58$。
- 外层初值：$\boldsymbol{\alpha}^{(0)} = [1,\ 1,\ 1,\ 1,\ 1,\ 1]^T$（退化为传统线性粘滞摩擦模型）。

### 3.2 外层循环 $L_3$：非线性摩擦指数 $\boldsymbol{\alpha}$ 迭代
在每次进入 $L_3$ 迭代步时：
1. **重置样本权重**：$\mathbf{W} \leftarrow \mathbf{1}_{mn \times 1}$（见论文 Section III-E 第 6 段：*"the weight matrix $W$ is initialized to ones every time $\alpha$ gets updated"*）。
2. **构建观测矩阵**：用当前 $\boldsymbol{\alpha}$ 计算所有采样点的 $\mathbb{Y}(\boldsymbol{\alpha}) \in \mathbb{R}^{mn \times p}$ 与力矩向量 $\mathbb{T} \in \mathbb{R}^{mn \times 1}$。
3. **执行中层循环 $L_2$** 直至 $\mathbf{W}$ 收敛，获得当前 $\boldsymbol{\alpha}$ 下的最优参数估计 $\hat{\boldsymbol{\pi}} = [\hat{\boldsymbol{\pi}}_b^T,\ \hat{\boldsymbol{\pi}}_f^T]^T$。
4. **剥离惯性力矩以估计纯摩擦力矩（Eq. 29）**：
   $$\mathbb{F}_{\text{est}} = \mathbb{T} - \mathbb{Y}(\boldsymbol{\alpha}) \cdot \begin{bmatrix} \hat{\boldsymbol{\pi}}_b \\ \mathbf{0}_{18\times 1} \end{bmatrix} \in \mathbb{R}^{mn \times 1}$$
   将其按关节拆分重排为各关节的摩擦力矩观测向量 $\mathbb{F}_j \in \mathbb{R}^{m \times 1}$（$j=1,\dots,6$）。
   > *细节说明*：在拟合摩擦曲线（Fig. 4 & Fig. 12）时，被 $L_2$ 判定为离群点的样本（$W=0$，主要为过零点附近的预滑动/振动异常点）可在摩擦拟合中使用最终内点掩码或全样本对比验证；论文 Eq. (31) 在高信噪比区主导下以 $(\alpha_j^{\text{old}}, \hat{Fc}_j, \hat{Fv}_j, \hat{B}_j)$ 为热启动点求解，我们将验证内点加权/全点拟合与 Fig. 11 & Fig. 12 的一致性（支持配置并默认对齐论文 Eq. 31）。
5. **内点法更新各关节非线性摩擦参数（Eq. 30–31）**：
   对每个关节 $j = 1,\dots,6$ 独立求解有界非线性最小二乘问题：
   $$\min_{\alpha_j, Fc_j, Fv_j, B_j} \left\| (Fc_j + Fv_j |\dot{\mathbf{q}}_j|^{\alpha_j}) \odot \operatorname{sign}(\dot{\mathbf{q}}_j) + B_j \mathbf{1}_m - \mathbb{F}_j \right\|_2^2 \quad \text{s.t. } Fc_j > 0,\ Fv_j > 0,\ \alpha_j > 0$$
   - 求解器：采用 `scipy.optimize.minimize(..., method='trust-constr')`（对应论文引用 [53] Byrd et al. 信赖域内点法，并提供解析雅可比矩阵与海森矩阵以保证毫秒级高精度全局收敛），初值设为当前已辨识的 $(\alpha_j^{\text{old}}, \hat{Fc}_j, \hat{Fv}_j, \hat{B}_j)$。
   - **仅保留 $\alpha_j^{\text{new}}$ 更新回归矩阵**，而将 $Fc_j, Fv_j, B_j$ 留给下一轮线性回归统一重估（Section IV-C 明确强调此策略能获得最兼容的线性回归估计）。
6. **$L_3$ 收敛判据（Table VII 脚注 $5^*$）**：
   $$\max_{j \in \{1..6\}} |\alpha_j^{\text{new}} - \alpha_j^{\text{old}}| \le 10^{-3}$$
   （Method 1 因固定 $\alpha_j \equiv 1$，不执行 $L_3$ 更新，跑完一次 $L_2$ 即结束）。

### 3.3 中层循环 $L_2$：IRLS 样本权重 $\mathbf{W}$ 迭代
在每次进入 $L_2$ 迭代步时：
1. **初始化协方差矩阵**：$\boldsymbol{\Omega} \leftarrow \mathbf{I}_n$（见 Fig. 5 流程图：`Initialize` $\boldsymbol{\Omega}$ 位于 $L_2$ 循环内部、$L_1$ 循环之前）。
2. **执行内层循环 $L_1$** 直至 $\boldsymbol{\Omega}$ 收敛，获得收敛后的参数 $\hat{\boldsymbol{\pi}}$ 与归一化加权残差 $\mathbb{R}^{\#} \in \mathbb{R}^{mn \times 1}$。
   > *注*：流程图 Fig. 5 中在 $L_1$ 收敛后还计算了未加权残差 $\mathbb{R} = \mathbb{T} - \mathbb{Y}\hat{\boldsymbol{\pi}}$ 用于残差分析；而权重更新 Eq. (28) 的输入为归一化残差。需特别注意：对于已被置零权重的样本（$W_k = 0$），$R^{\#}_k = W_k R^*_k = 0$，由于更新公式 Eq. (28) 采用了单调取小算子 $\operatorname{Min}(W_{\text{old}}, \Psi(\cdot))$，$W_{\text{old}, k}=0$ 会自然保持为 $0$；而对于对于 Huber 等非零软权重（$0 < W_k < 1$），输入归一化残差应区分 $\mathbb{R}^*$（未乘 $W_{\text{old}}$ 的通道白化残差 $\mathbb{T}^* - \mathbb{Y}^*\hat{\boldsymbol{\pi}}$）与 $\mathbb{R}^{\#}$（已乘 $W_{\text{old}}$ 的残差）。我们在实现时将精确核对两者在 T 类权重（取值仅为 $\{0, 1\}$，在 $W_{\text{old}}=1$ 处 $\mathbb{R}^{\#} \equiv \mathbb{R}^*$ 完全等价！）与 Huber 权重下的数学行为，确保 Huber 权重不会因重复乘 $W$ 导致权重欠衰减。
3. **权重函数 $\Psi(r)$ 定义**：
   - **T 类硬下降权重函数（T-class hard redescender，Fig. 1，阈值 $\tau_T = 3.0$）**：
     $$\Psi_T(r) = \begin{cases} 1, & |r| \le 3.0 \\ 0, & |r| > 3.0 \end{cases}$$
   - **Huber 权重函数（Method 3 对照，Section IV-D 脚注 2，阈值 $H = 1.345$）**：
     $$\Psi_H(r) = \begin{cases} 1, & |r| \le 1.345 \\ \dfrac{1.345}{|r|}, & |r| > 1.345 \end{cases}$$
     （在线性最小二乘加权形式 $\mathbb{Y}^{\#} = \mathbf{W}_e \odot \mathbb{Y}^*$ 中，为使目标函数 $\|\mathbf{W} \odot (\mathbb{T}^* - \mathbb{Y}^*\boldsymbol{\pi})\|_2^2 = \sum w_k^2 (r_k^*)^2$ 等价于经典 Huber M-估计的权重 $\psi(r)/r$，经典 IRLS 对残差施加的矩阵行乘子为 $\sqrt{\Psi_H(r)}$ 或直接按论文 Eq. 21-22 & Eq. 28 字面定义代入 $W = \Psi_H(r)$；我们将在文档与代码中严格按论文 Eq. 21, 22, 28 的显式定义实现，并提供单元测试验证其收敛速率优于 Method 2 的论文现象 Table VII）。
4. **单调不增更新（Eq. 28）**：
   $$\mathbf{W}_{\text{new}} = \min\big(\mathbf{W}_{\text{old}},\ \Psi(\mathbb{R}^{\#})\big) \quad (\text{逐元素取小})$$
5. **$L_2$ 收敛判据（Table VII 脚注 $4^*$）**：
   $$\max_{k \in \{1..mn\}} |W_{\text{new}, k} - W_{\text{old}, k}| \le 10^{-5}$$

### 3.4 内层循环 $L_1$：关节间噪声协方差 $\boldsymbol{\Omega}$ 白化与参数求解
在每次 $L_1$ 迭代步中：
1. **对称矩阵平方根逆白化（Eq. 18–20）**：
   对对称正定协方差矩阵 $\boldsymbol{\Omega}_{\text{old}} \in \mathbb{R}^{6 \times 6}$ 做特征值分解 $\boldsymbol{\Omega}_{\text{old}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{U}^T$，构造对称平方根 $\boldsymbol{\Omega}_{\text{old}}^{1/2} = \mathbf{U}\boldsymbol{\Sigma}^{1/2}\mathbf{U}^T$ 与逆平方根 $\boldsymbol{\Omega}_{\text{old}}^{-1/2} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^T$。
   对每个采样时刻 $t = 1,\dots,m$ 左乘白化：
   $$\mathbf{Y}_t^* = \boldsymbol{\Omega}_{\text{old}}^{-1/2} \mathbf{Y}_t, \qquad \boldsymbol{\tau}_t^* = \boldsymbol{\Omega}_{\text{old}}^{-1/2} \boldsymbol{\tau}_t$$
   垂直堆叠得到 $\mathbb{Y}^* \in \mathbb{R}^{mn \times p}$ 和 $\mathbb{T}^* \in \mathbb{R}^{mn \times 1}$（实现时利用张量广播/块矩阵乘法一次性向量化完成，耗时 $< 2\ \text{ms}$）。
2. **施加样本权重（Eq. 21–22）**：
   $$\mathbb{Y}^{\#} = \mathbf{W}_e \odot \mathbb{Y}^*, \qquad \mathbb{T}^{\#} = \mathbf{W} \odot \mathbb{T}^*$$
3. **求解回归参数 $\hat{\boldsymbol{\pi}}$**：
   - **无约束解析模式（Method 1, 2, 3，Eq. 24–25）**：
     $$\hat{\boldsymbol{\pi}} = \left((\mathbb{Y}^{\#})^T \mathbb{Y}^{\#}\right)^{-1} (\mathbb{Y}^{\#})^T \mathbb{T}^{\#}, \qquad \operatorname{var}_{\boldsymbol{\pi}} = \operatorname{diag}\left(\left((\mathbb{Y}^{\#})^T \mathbb{Y}^{\#}\right)^{-1}\right)$$
   - **LMI 半定规划物理可行性约束模式（Method 4，Eq. 23）**：
     先对 $\mathbb{Y}^{\#}, \mathbb{T}^{\#}$ 做薄 QR 分解 $\mathbb{Y}^{\#} = \mathbf{Q}\mathbf{R}$（将 $30000 \times 58$ 的二范数目标无损压缩为 $58 \times 58$ 的等价小规模二阶锥目标 $\|\mathbf{R}\boldsymbol{\pi} - \mathbf{Q}^T \mathbb{T}^{\#}\|_2$，这一数值代数等价变换不改变任何最优解，但能将单次 CVXPY 建模与求解速度提升一个数量级！）：
     $$\min_{\boldsymbol{\pi}_b \in \mathbb{R}^{40},\ \boldsymbol{\pi}_f \in \mathbb{R}^{18},\ \boldsymbol{\pi}_d \in \mathbb{R}^{26}} \left\| \mathbf{R}\begin{bmatrix}\boldsymbol{\pi}_b \\ \boldsymbol{\pi}_f\end{bmatrix} - \mathbf{Q}^T \mathbb{T}^{\#} \right\|_2$$
     满足线性矩阵不等式与正值约束（引入极小正裕度 $\epsilon_{\text{feas}} = 10^{-6}$ 以在闭凸锥求解器中严格保证正定）：
     $$\boldsymbol{\pi}_s = \mathbf{G}^{-1}\begin{bmatrix}\boldsymbol{\pi}_b \\ \boldsymbol{\pi}_d\end{bmatrix}$$
     $$Fv_j \ge \epsilon_{\text{feas}}, \quad Fc_j \ge \epsilon_{\text{feas}}, \quad Ia_j \ge \epsilon_{\text{feas}}, \quad \forall j = 1,\dots,6$$
     $$\mathbf{D}_j(\boldsymbol{\pi}_s) = \begin{bmatrix} \dfrac{\operatorname{tr}(\mathbf{L}_j)}{2}\mathbf{I}_3 - \mathbf{L}_j & \mathbf{l}_j \\ \mathbf{l}_j^T & M_j \end{bmatrix} \succeq \epsilon_{\text{feas}} \mathbf{I}_4, \quad \forall j = 1,\dots,6$$
     （该 $4\times 4$ 伪惯量矩阵正定条件同时蕴含了 $M_j > 0$、质心惯量张量正定以及转动惯量三角不等式 $I_{xx}+I_{yy} > I_{zz}$ 等完整物理一致性 [34, 35]）。
4. **计算加权归一化残差并更新协方差 $\boldsymbol{\Omega}$（Eq. 26–27）**：
   $$\mathbb{R}^{\#} = \mathbb{T}^{\#} - \mathbb{Y}^{\#} \hat{\boldsymbol{\pi}}$$
   将 $\mathbb{R}^{\#} \in \mathbb{R}^{mn \times 1}$ 按每个时刻 $n$ 个通道重排为矩阵 $\mathbb{E}^{\#} \in \mathbb{R}^{n \times m}$（第 $t$ 列对应第 $t$ 个采样时刻的 6 关节归一化加权残差），更新协方差估计：
   $$\boldsymbol{\Omega}_{\text{new}} = \frac{\boldsymbol{\Omega}_{\text{old}}^{1/2} \cdot \mathbb{E}^{\#} \cdot (\mathbb{E}^{\#})^T \cdot \boldsymbol{\Omega}_{\text{old}}^{1/2}}{m - p}$$
5. **$L_1$ 收敛判据（Table VII 脚注 $3^*$）**：
   $$\max_{u,v \in \{1..6\}} |\Omega_{\text{new}, uv} - \Omega_{\text{old}, uv}| \le 10^{-7}$$

---

## 4. Method 1–4 对照与工程加速方案（Section IV-D & Table VII）

### 4.1 四种标准方法对照矩阵
我们将在统一的 `IterativeIdentifier` 类中通过配置参数精确复现论文的四种组合：

| 方法名称 | 摩擦模型 | 外层 $L_3$ ($\boldsymbol{\alpha}$ 更新) | IRLS 权重函数 $\Psi(\cdot)$ ($L_2$) | 内层 $L_1$ 参数求解器 | 理论特性与对标意义 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Method 1** | 线性粘滞摩擦 (Eq. 2, $\alpha_j \equiv 1$) | 关闭（仅 1 轮） | T 类硬下降 ($\tau_T = 3.0$) | 无约束解析解 (Eq. 24) | 速度最快，但因摩擦模型失配导致残差非线性及大方差 |
| **Method 2** | 非线性幂次摩擦 (Eq. 30) | 开启 | T 类硬下降 ($\tau_T = 3.0$) | 无约束解析解 (Eq. 24) | 速度较快且预测精度极高，但弱激励参数可能违反物理可行性 |
| **Method 3** | 非线性幂次摩擦 (Eq. 30) | 开启 | Huber 软权重 ($H = 1.345$) | 无约束解析解 (Eq. 24) | 收敛轮数少于 Method 2，但受低速异常点拖累，非低速段精度略逊于 Method 2 |
| **Method 4** | 非线性幂次摩擦 (Eq. 30) | 开启 | T 类硬下降 ($\tau_T = 3.0$) | CVXPY SDP 约束解 (Eq. 23) | 兼具高鲁棒性、高精度与严格物理可行性，但每步 $L_1$ 均解 SDP 导致总耗时最长 |

### 4.2 工程加速模式（Method 2 + 末轮 LMI / BPFC 修正）
论文在 **Section IV-D（第 15 页左栏中部与右栏结论）** 明确提出了一种兼顾计算效率与物理可行性的折中工程方案：
> *"Since Method 4 takes several hours to get the solution while Method 2 only takes less than 3 min, a compromise can be made by first using Method 2 to get the solution and then correcting the solution with the physical feasibility constraints [also known for base parameters feasibility correction (BPFC) [33]] or just solve problem (23) in the final iteration, before which the analytic solution (24) is adopted."*

我们将在代码中实现并评测以下两种等价/互补的工程加速模式（统称 **Method 2 + Feasibility Correction**）：
1. **Method 2 + Final-Step SDP（末轮 Eq. 23 求解）**：在 $L_3/L_2/L_1$ 迭代全过程中均采用 Method 2 的闭式解析解（耗时仅数秒），待 $\boldsymbol{\alpha}^*, \mathbf{W}^*, \boldsymbol{\Omega}^*$ 完全收敛后，固定最终的 $\mathbb{Y}^{\#}, \mathbb{T}^{\#}$，**仅调用 1 次** Eq. (23) 的 SDP 求解器（并在收敛后的最终 $L_1$ 上做一次协方差确认），即可得到与 Method 4 几乎完全一致且 100% 物理可行的参数。
2. **Method 2 + BPFC（基参数物理可行性投影修正 [33]）**：利用 Method 2 收敛得到的无约束估计 $\hat{\boldsymbol{\pi}}_{\text{M2}}$ 及其信息矩阵（协方差逆矩阵 $\mathbf{\Sigma}_{\boldsymbol{\pi}}^{-1} = (\mathbb{Y}^{\#})^T \mathbb{Y}^{\#}$），求解一次信息加权马氏距离最小投影 SDP：
   $$\min_{\boldsymbol{\pi},\ \boldsymbol{\pi}_d} \left\| \mathbf{R} (\boldsymbol{\pi} - \hat{\boldsymbol{\pi}}_{\text{M2}}) \right\|_2 \quad \text{s.t. Eq. (23) 中的全部物理可行性 LMI 约束}$$
   （数学上，由于 $\|\mathbf{R}\boldsymbol{\pi} - \mathbf{Q}^T\mathbb{T}^{\#}\|_2^2 = \|\mathbf{R}(\boldsymbol{\pi} - \hat{\boldsymbol{\pi}}_{\text{M2}})\|_2^2 + \text{const}$，固定 $\mathbb{Y}^{\#}, \mathbb{T}^{\#}$ 下的 BPFC 马氏距离投影与单次求解 Eq. (23) **严格数学等价**！我们将在单元测试与实验报告中同时展示这一优雅结论与百倍以上的加速比）。

---

## 5. 数据方案：高保真合成数据闭环与标准 CSV 接口

由于原论文未开源 Foxbot A-05-2 的实测原始电流/编码器波形数据，为了既能**精确检验算法对真实物理参数的还原能力**，又能**高度复现论文中的数值量级与统计现象**（如 Fig. 2, 3, 8~15 及 Table IV~IX），我们设计双轨数据方案：

### 5.1 高保真合成数据生成闭环（`src/dataset_io.py` & `scripts/generate_dataset.py`）
1. **构造严格物理可行的真值参数 $(\boldsymbol{\pi}_s^{\text{true}}, \boldsymbol{\pi}_f^{\text{true}}, \boldsymbol{\alpha}^{\text{true}})$**：
   - **真值校准策略**：以论文 **Table VI (Method 4)** 辨识出的 58 个基参数均值 $\hat{\boldsymbol{\pi}}_{\text{paper}}$ 与 **Fig. 12 / Table VI** 辨识出的非线性摩擦指数 $\boldsymbol{\alpha}^{\text{true}} = [0.5385,\ 0.3649,\ 0.6432,\ 0.4246,\ 0.8628,\ 0.7263]^T$ 作为目标锚点！
   - 为获得一套完整的 66 维标准惯性参数真值 $\boldsymbol{\pi}_s^{\text{true}}$（使得每个连杆都具有物理真实的连杆质量 $M_j$、质心位置 $\mathbf{c}_j$、正定质心惯量张量 $\mathbf{I}_{c,j}$ 与转子惯量 $Ia_j$，且映射后的基参数 $\mathbf{G}_b \boldsymbol{\pi}_s^{\text{true}}$ 与论文 Table VI 的数量级高度一致），我们根据 Foxbot A-05-2（5kg 负载级六轴工业机械臂，总自重约 $25\sim 35\ \text{kg}$）的几何尺寸构建各连杆均匀/复合刚体物理参数并结合 SDP 拟合对齐论文 Table VI，从而保证：
     1. 每一个连杆的真值 $4\times 4$ 伪惯量矩阵严格正定（特征值裕度充足）；
     2. 仿真生成的 6 个关节力矩幅值与论文 Fig. 12、Fig. 14、Fig. 15 完全处于同一物理量级（关节 1~2 峰值约 $80\sim 120\ \text{N}\cdot\text{m}$，关节 3 约 $40\ \text{N}\cdot\text{m}$，关节 4 约 $15\ \text{N}\cdot\text{m}$，关节 5~6 约 $3\sim 5\ \text{N}\cdot\text{m}$）。
2. **生成优化激励轨迹与验证轨迹**：
   - 运行轨迹优化器按 **Criterion 3**（给定关节侧先验噪声协方差 $\boldsymbol{\Omega}_0$）生成 5 段 $10\ \text{s}$ 激励轨迹（用于辨识，降采样后共 $5000$ 点）；
   - 按 **Criterion 2** 生成 4 段独立的 $10\ \text{s}$ 轨迹（用于交叉验证，降采样后共 $4000$ 点），并输出对齐 **Table II** 的条件数演化表。
3. **高保真传感器噪声与物理异常值注入（在 $1\ \text{kHz}$ 原始采样率下模拟）**：
   - **位置编码器噪声**：在 $1\ \text{kHz}$ 理想轨迹 $q_j(t)$ 上叠加微量高分辨率编码器量化/测量白噪声（经 6 Hz 零相位 Butterworth 滤波和中心差分获取 $\tilde{q}, \dot{\tilde{q}}, \ddot{\tilde{q}}$，完整走通信号预处理链路）。
   - **关节间相关高斯力矩噪声 $\boldsymbol{\varepsilon}_{\text{gauss}} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Omega}_{\text{true}})$**：构造非对角对称正定协方差矩阵 $\boldsymbol{\Omega}_{\text{true}}$（对角线标准差按关节力矩量级设定，例如关节 1~6 约为 $[3.5,\ 5.0,\ 1.8,\ 0.6,\ 0.08,\ 0.04]\ \text{N}\cdot\text{m}$，并引入相邻耦合关节 $15\%\sim 30\%$ 的相关系数，使 $\operatorname{cond}(\boldsymbol{\Omega}_{\text{true}}) \approx 20\sim 25$，对齐论文 Fig. 8(a)）。
   - **两类典型物理离群点（对齐论文 Fig. 3、Fig. 10 与 Fig. 12）**：
     1. **低速区预滑动/Stribeck 摩擦模型失配**：在 $|\dot{q}_j| < 0.05\ \text{rad/s}$ 的速度过零区间，真实摩擦力叠加预滑动静摩擦尖峰/迟滞跳变偏差，模拟静态库仑+幂次模型在零速附近的物理失配（对应论文 Fig. 3 的 1.2s/5.3s 异常点及 Fig. 10 低速残差聚集现象）；
     2. **偶发结构振动/电流冲击脉冲**：随机在约 $2\%\sim 3\%$ 的局部短时段注入高频谐振突发干扰（对应论文 Fig. 3 的 2.5s/8.8s 振动异常点）。

### 5.2 标准外部 CSV 数据接口（`src/dataset_io.py`）
提供开箱即用的 `load_csv_dataset(csv_path, is_raw_1khz=True, motor_gains=..., gear_ratios=...)` 接口，支持两种输入模式：
1. **原始采集模式（1 kHz 编码器 + 电机电流/力矩）**：读取列 `time, q1..q6, tau1..tau6`（或电机电流 `i1..i6` 自动乘以 Table III 增益与减速比），自动执行 6 Hz 双向零相位 Butterworth 滤波、中心差分求导与 10 倍降采样；
2. **预处理完毕模式（100 Hz 运动状态 + 关节力矩）**：直接读取列 `time, q1..q6, dq1..dq6, ddq1..ddq6, tau1..tau6` 进入三层迭代辨识器。

---

## 6. 第二步验证指标与预期输出清单（待确认后执行）

在您确认本方案后，我们将编写全部源码与单元测试，并在 `Han_2020_Dynamic_ID/results/` 下生成以下完整验证产物：
1. **单元测试报告**：`pytest` 全量通过（验证 $\mathbf{W}_s \boldsymbol{\pi}_s \equiv \mathbf{Y}_{\text{inertial}} \boldsymbol{\pi}_b$ 机器精度恒等、$\mathbf{G}$ 可逆双射、滤波器零相移、LMI 正定可行性、三层循环单调收敛）。
2. **核心复现图表（`results/figures/`）**：
   - `fig02_threshold_qq_comparison.png`：阈值 3.0 vs 3.5 的归一化残差正态概率图对比（验证重尾剔除）；
   - `fig03_outlier_detection_demo.png`：单关节力矩残差与 $\sim W$ 离群点检测时域对比图（区分振动异常与过零摩擦异常）；
   - `fig08_three_loops_convergence.png`：$L_1$ 中 $\operatorname{cond}(\boldsymbol{\Omega})$、$L_2$ 中 $\operatorname{sum}(\mathbf{W})$、$L_3$ 中末态 $\operatorname{sum}(\mathbf{W})$ 收敛曲线；
   - `fig09_10_irls_progression.png`：$L_2$ 第 1 步、中间步、收敛步的 $\mathbb{E}^{\#}$ 正态概率图与残差-速度散点演化图；
   - `fig11_alpha_convergence.png`：外层循环 $L_3$ 中 $\alpha_1 \sim \alpha_6$ 的收敛轨迹图；
   - `fig12_friction_fitting_joints1_6.png`：6 个关节的剥离摩擦力矩散点、拟合曲线与内点/离群点标注图；
   - `fig13_residual_autocorrelation.png`：6 个关节归一化残差的自相关函数（ACF）检验图；
   - `fig14_residual_vs_fitted_response.png`：传统线性摩擦 vs 非线性摩擦的残差-拟合响应线性度与同方差检验对比图；
   - `fig15_cross_validation_torques.png`：交叉验证轨迹上 6 个关节实测力矩、速度及 Method 1–4 预测残差时域叠加对比图。
3. **定量对比表格（`results/tables/`，同时导出 CSV 与 Markdown 汇总报告）**：
   - 激励轨迹优化准则 Criterion 1–3 条件数对比表（对标 Table II）；
   - Method 1–4 及 **Method 2 + BPFC 加速模式** 辨识出的 58 维基参数、标准差 $\sigma$、$\alpha_1 \sim \alpha_6$ 与真值误差对比表（对标 Table VI）；
   - 辨识集与交叉验证集在 **全速度段** 与 **剔除低速段（$|\dot{q}_j| > 0.05\ \text{rad/s}$）** 下的各关节力矩 RMS 误差表（对标 Table IV, V, VIII, IX）；
   - 各方法 $L_1 / L_2 / L_3$ 累计迭代次数、计算耗时与物理可行性（最小特征值）对比表（对标 Table VII）。
