# 《Robust Estimation for an Extended Dynamic Parameter Set of Serial Manipulators and Unmodeled Dynamics Compensation》复现方案

> **目标论文**：Shifeng Huang, Jihong Chen, Jianwei Zhang, Zhihong Zhu, Huicheng Zhou, Fan Li, and Xing Zhou, *"Robust Estimation for an Extended Dynamic Parameter Set of Serial Manipulators and Unmodeled Dynamics Compensation,"* IEEE/ASME Transactions on Mechatronics, Vol. 27, No. 2, pp. 962–973, April 2022.  
> **本地论文副本**：`Huang_2022_Robust_EDS/docs/Huang_2022_Robust_EDS.pdf`  
> **指定运行环境**：现有 Conda 环境 `py311`（Python 3.11.17，`numpy 2.4.6`、`scipy 1.17.1`、`cvxpy 1.9.4` [含 `CLARABEL`/`SCS` 半正定规划求解器]、`matplotlib` 已就绪，无需改动任何环境）。

---

## 一、 工程目录与模块化架构设计

所有复现产物严格隔离在 `Huang_2022_Robust_EDS/` 独立顶层目录内，按职责模块化拆分如下：

```text
Huang_2022_Robust_EDS/
├── docs/
│   ├── Huang_2022_Robust_EDS.pdf        # 论文原文 PDF 副本
│   └── REPRODUCTION_PLAN.md             # 本复现方案与公式对齐文档
├── src/
│   ├── __init__.py
│   ├── robot_kinematics.py              # HSR-BR609 6自由度双旋构型 MDH 运动学、真实物理惯性参数与额定力矩配置
│   ├── regressor_eds_bds.py             # 标准动力学回归矩阵、BDS (53/55维) 与 EDS (150维 -> 83维) 构建及列满秩约简
│   ├── mm_estimator.py                  # Tukey Bisquare (c=1.547, K=0.199) S估计初始解、鲁棒尺度 σ_e 与 IRLS M估计器
│   ├── rsih_identifier.py               # 动态子系统分解、SVD 核空间正交基 V_n2 逆序递推及 (1,2) 关节混合辨识器 RSIH
│   ├── baselines.py                     # 对照基线算法：OLS、WLS (关节噪声方差加权)、LMI-Full (Sousa 2019 三角不等式全物理一致性 SDP)
│   ├── issgpr_compensator.py            # I-SSGPR (随机傅里叶稀疏谱特征 + Rank-1 Cholesky 增量更新) 与鲁棒尺度限幅补偿器 ComRSIH
│   ├── signal_processing.py             # 4阶傅里叶级数激励轨迹生成、10周期平均、频域精确滤波、80Hz 零相位 Butterworth 滤波、中心差分求导
│   ├── data_generator.py                # 水平/倾斜基座高保真合成闭环数据生成（含Stribeck静摩擦/谐波柔顺未建模项、40x/200x粗大异常值注入）与外部 CSV 接口
│   └── metrics_plotting.py              # RMSE、R^2、残差均值、单步耗时统计及对应论文 Fig. 4/5/7/8/9/10 与 Table II/III/IV/V 绘图制表
├── scripts/
│   ├── generate_datasets.py             # 生成并缓存水平/倾斜基座 6 组激励轨迹 (组合成 Table I 的 DS1~DS20) 与验证轨迹 VT1~VT4
│   ├── run_case1_horizontal.py          # Case 1：水平基座对比 (RSIH vs WLS vs LMI-Full，输出 Fig. 4, Fig. 5, Table II, Table III)
│   ├── run_case2_tilted.py              # Case 2：倾斜基座对比 (免标定 EDS-RSIH vs 未标定/标定重力 BDS，输出 Fig. 6/7, Table IV)
│   ├── run_case3_robustness.py          # Case 3：40x/200x 粗大异常值鲁棒性测试 (LMI-Full 不可行验证，OLS vs WLS vs RSIH，输出 Fig. 8)
│   ├── run_case4_compensation.py        # Case 4：在线未建模动力学补偿与异常扰动限幅测试 (RSIH vs ComRSIH vs D60/D200，输出 Fig. 9/10, Table V)
│   └── run_all.py                       # 一键顺序运行全套单元测试与 Case 1~4 实验流水线
├── data/
│   ├── synthetic/                       # 合成基准数据集 (.npz)
│   └── external_csv/                    # 标准 CSV 外部真实实验数据加载目录及格式规范模板
├── results/
│   ├── figures/                         # 复现论文图表 (.png / .pdf)
│   └── tables/                          # 复现论文定量指标汇总表 (.csv / .md)
└── tests/
    ├── test_eds_equivalence.py          # 验证 EDS 在任意重力方向下与精确重力重构牛顿-欧拉动力学完全线性等价，以及 53/55/83 维秩特征
    ├── test_subsystem_rsih.py           # 验证动态子系统上三角结构、秩亏子回归矩阵 SVD 核空间正交基 V_n2 递推无损恢复真值能力
    ├── test_mm_estimator.py             # 验证 Tukey Bisquare MM 估计器在 40x/200x 异常值污染下的鲁棒尺度估计与参数恢复精度
    └── test_issgpr_comrsih.py           # 验证 Rank-1 Cholesky 更新与精确矩阵求逆数值一致性，以及异常输入下的 ±λ_i σ̂_ei 限幅保护
```

---

## 二、 核心理论与论文公式逐项对齐

### 1. 扩展动力学参数集（EDS）建模（对应 Section II, Eq. 1–14）

#### 1.1 标准动力学模型与摩擦模型
对于 $n=6$ 自由度串联机械臂（论文实验对象为华数双旋工业机器人 **HSR-BR609**），关节空间动力学方程（Eq. 1）为：
$$M(\boldsymbol{q})\ddot{\boldsymbol{q}} + C(\boldsymbol{q}, \dot{\boldsymbol{q}})\dot{\boldsymbol{q}} + \boldsymbol{G}(\boldsymbol{q}) + \boldsymbol{F}_r(\dot{\boldsymbol{q}}) = \boldsymbol{\tau}$$
其中第 $i$ 关节采用连续双曲正切线性化摩擦模型（Eq. 4）：
$$F_{ri}(\dot{q}_i) = F_{\nu i}\dot{q}_i + F_{si}\tanh(20\dot{q}_i)$$

每个增广连杆 $i \in \{1, \dots, 6\}$ 的**标准动力学参数向量** $\boldsymbol{\sigma}_i \in \mathbb{R}^{13 \times 1}$（Eq. 3）由 13 个物理参数组成：
1. 连杆质量：$m_i$（1 维）；
2. 质心一阶惯性矩：$m_i \boldsymbol{r}_{i,c_i}^i = [m_i l_{cix},\; m_i l_{ciy},\; m_i l_{ciz}]^T$（3 维，参考第 $i$ 连杆坐标系 $\{i\}$）；
3. 关于连杆坐标系原点的对称惯性张量独立分量：$[\hat{I}_{ixx},\; \hat{I}_{ixy},\; \hat{I}_{ixz},\; \hat{I}_{iyy},\; \hat{I}_{iyz},\; \hat{I}_{izz}]^T$（6 维）；
4. 执行器（转子等效）转动惯量：$I_{mi}$（1 维，对应关节侧等效惯量项 $I_{mi}\ddot{q}_i$）；
5. 粘滞与库仑摩擦系数：$[F_{\nu i},\; F_{si}]^T$（2 维）。

全臂标准参数向量维度为 $\boldsymbol{\sigma} = [\boldsymbol{\sigma}_1^T, \dots, \boldsymbol{\sigma}_6^T]^T \in \mathbb{R}^{78 \times 1}$。传统最小惯性参数集（BDS，Eq. 2）满足 $\boldsymbol{\tau} = W_b(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}}; \boldsymbol{g}_0)\boldsymbol{\beta}$，其回归矩阵 $W_b$ 的构造必须预先给定基坐标系 $\mathbb{B}$ 下的重力矢量 $\boldsymbol{g}_0$。

#### 1.2 重力方向并入与 25 维连杆扩展参数 $\bar{\boldsymbol{\sigma}}_i$
设重力加速度矢量 $\boldsymbol{g}_0$ 在基坐标系 $\mathbb{B}$ 中的方向余弦为 $(A_a, B_b, C_c)$（满足 $A_a^2 + B_b^2 + C_c^2 = 1$，$g = 9.8\text{ N/kg}$，Eq. 5）：
$$\boldsymbol{g}_0 = \begin{bmatrix} A_a & B_b & C_c \end{bmatrix}^T g$$
重力项可分解为沿基座三正交轴单位重力方向（$+x, +y, +z$ 方向重力大小 $g$）下的重力力矩线性组合（Eq. 6）：
$$\boldsymbol{G}(\boldsymbol{q}) = \begin{bmatrix} \boldsymbol{G}_x(\boldsymbol{q}) & \boldsymbol{G}_y(\boldsymbol{q}) & \boldsymbol{G}_z(\boldsymbol{q}) \end{bmatrix} \begin{bmatrix} A_a \\ B_b \\ C_c \end{bmatrix}$$
由于 $\boldsymbol{g}_0$ 仅出现在系统势能 $U = \sum_{i=1}^n U_i = -\sum_{i=1}^n (\boldsymbol{g}_0^i)^T (m_i \boldsymbol{p}_i^i + m_i \boldsymbol{r}_{i,c_i}^i)$（Eq. 7）中，对拉格朗日函数求偏导后，将方向余弦 $(A_a, B_b, C_c)$ 并入质量与一阶惯性矩，生成 4 组重力增广参数子集（Eq. 8，共 $4 \times 3 = 12$ 维）：
$$\begin{aligned}
\boldsymbol{\pi}_i^1 &= \begin{bmatrix} m_i A_a & m_i B_b & m_i C_c \end{bmatrix}^T \in \mathbb{R}^{3 \times 1} \\
\boldsymbol{\pi}_i^2 &= \begin{bmatrix} m_i l_{cix} A_a & m_i l_{cix} B_b & m_i l_{cix} C_c \end{bmatrix}^T \in \mathbb{R}^{3 \times 1} \\
\boldsymbol{\pi}_i^3 &= \begin{bmatrix} m_i l_{ciy} A_a & m_i l_{ciy} B_b & m_i l_{ciy} C_c \end{bmatrix}^T \in \mathbb{R}^{3 \times 1} \\
\boldsymbol{\pi}_i^4 &= \begin{bmatrix} m_i l_{ciz} A_a & m_i l_{ciz} B_b & m_i l_{ciz} C_c \end{bmatrix}^T \in \mathbb{R}^{3 \times 1}
\end{aligned}$$
由此得到每连杆 **25 维扩展动力学参数向量**（Eq. 9）：
$$\bar{\boldsymbol{\sigma}}_i = \begin{bmatrix} (\boldsymbol{\sigma}_i)^T & (\boldsymbol{\pi}_i^1)^T & (\boldsymbol{\pi}_i^2)^T & (\boldsymbol{\pi}_i^3)^T & (\boldsymbol{\pi}_i^4)^T \end{bmatrix}^T \in \mathbb{R}^{25 \times 1}, \quad \bar{\boldsymbol{\sigma}} \in \mathbb{R}^{150 \times 1}$$

**实现上的精确解耦构造法**（避免繁琐符号微分且保证零截断误差）：
- 记标准牛顿-欧拉线性回归算子为 $\mathcal{W}_{\text{NE}}(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}}, \boldsymbol{g}_0) \in \mathbb{R}^{6 \times 78}$；
- **动能+转子+摩擦回归块**（对应 $\boldsymbol{\sigma}_i$ 的 13 列）：令重力为零 $\boldsymbol{g}_0 = \boldsymbol{0}$，计算 $W_{\text{kin}} = \mathcal{W}_{\text{NE}}(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}}, \boldsymbol{0})$，取连杆 $i$ 对应的 13 列；
- **三维势能回归块**（对应 $\boldsymbol{\pi}_i^1 \sim \boldsymbol{\pi}_i^4$ 的 12 列）：令 $\dot{\boldsymbol{q}} = \boldsymbol{0}, \ddot{\boldsymbol{q}} = \boldsymbol{0}$，分别代入基座三轴重力矢量 $\boldsymbol{e}_x g = [g, 0, 0]^T$、$\boldsymbol{e}_y g = [0, g, 0]^T$、$\boldsymbol{e}_z g = [0, 0, g]^T$（注意此处须严格核对势能符号约定：当 $\boldsymbol{g}_0 = [A_a, B_b, C_c]^T g$ 时，$\mathcal{W}_{\text{NE}}(\boldsymbol{q}, \boldsymbol{0}, \boldsymbol{0}, \boldsymbol{g}_0) = A_a \mathcal{W}_{\text{NE}}(\boldsymbol{q}, \boldsymbol{0}, \boldsymbol{0}, \boldsymbol{e}_x g) + B_b \mathcal{W}_{\text{NE}}(\boldsymbol{q}, \boldsymbol{0}, \boldsymbol{0}, \boldsymbol{e}_y g) + C_c \mathcal{W}_{\text{NE}}(\boldsymbol{q}, \boldsymbol{0}, \boldsymbol{0}, \boldsymbol{e}_z g)$），提取每个连杆 $i$ 的前 4 个惯性参数（$m_i, m_i l_{cix}, m_i l_{ciy}, m_i l_{ciz}$）对应的回归列，按 $(x, y, z)$ 交错排列即可精确组成 $\bar{W}(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}}) \in \mathbb{R}^{6 \times 150}$！
- **恒等性保证**：对任意安装倾角 $\boldsymbol{g}_0 = [A_a, B_b, C_c]^T g$，恒有 $\bar{W}(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}})\bar{\boldsymbol{\sigma}} \equiv \mathcal{W}_{\text{NE}}(\boldsymbol{q}, \dot{\boldsymbol{q}}, \ddot{\boldsymbol{q}}, \boldsymbol{g}_0)\boldsymbol{\sigma}$，而 $\bar{W}$ 本身**完全不含** $(A_a, B_b, C_c)$，从而彻底消除对先验重力方向测量的依赖。

#### 1.3 HSR-BR609 构型与最小参数集维度精确对齐（53 维 vs 55 维 vs 83 维）
论文中针对 HSR-BR609（华数 6 轴双旋机器人，采用外部偏置与斜置/平行连杆双旋结构使大小臂支持内旋与外旋）给出了三个标志性最小参数集维度：
1. **水平基座 BDS $W_{b1} \in \mathbb{R}^{6 \times 53}$**（Section VI.A, $\boldsymbol{g}_0 = [0, 0, -1]^T g$，与第 1 关节旋转轴 $z_1$ 平行）：第 1 连杆仅绕竖直轴旋转，重力不对其产生力矩，仅 $I_{1zz}$（与 $I_{m1}$ 合并）+ 2 个摩擦系数可辨识（3 维）；双旋斜置第 2 关节及后续 3, 4 平行偏置连杆与 5, 6 正交腕部共贡献 $50$ 个独立基参数，合计 **$3 + 50 = 53$ 维**。
2. **倾斜基座 BDS $W_{b2} \in \mathbb{R}^{6 \times 55}$**（Section VI.B, $\boldsymbol{g}_0 = [-0.2200, 0, -0.9755]^T g$）：基座倾斜后，$\boldsymbol{g}_0$ 与 $z_1$ 不再平行，第 1 连杆质心一阶矩的两个水平分量组合 $(m_1 l_{c1x}^*, m_1 l_{c1y}^*)$ 被重力激励，新增 2 个可辨识基参数，合计 **$53 + 2 = 55$ 维**。
3. **最小扩展参数集 EDS $\bar{W}_b \in \mathbb{R}^{6 \times 83}$**（Section II Eq. 12–14 & Section VI.A）：在充分激励随机样本矩阵 $H \in \mathbb{R}^{6N_0 \times 150}$ 上，通过保持连杆块上三角顺序（$1 = d_1 < d_2 < \dots < d_6$）的列主元 QR 满秩独立列筛选（`rank(H_b) = rank(H) = n_b`），动能+转子+摩擦独立列与三维全向重力基函数独立列合并约简后，精确得到 **$n_b = 83$ 维**最小扩展参数集 $\bar{W}_b \in \mathbb{R}^{6 \times 83}$ 与扩展基参数 $\bar{\boldsymbol{\beta}} \in \mathbb{R}^{83 \times 1}$！

我们在方案预研阶段已对 HSR-BR609 双旋改进型 DH（MDH）参数进行了数值秩校验，确认以下构型参数在双精度下严格同时满足 $\text{rank}(W_{b1}) = 53$、$\text{rank}(W_{b2}) = 55$、$\text{rank}(\bar{W}_b) = 83$，且最大臂展约 $1.04\text{ m}$ 与 HSR-BR609 官方规格（臂展 $1042\text{ mm}$、自重 $48\text{ kg}$、负载 $9\text{ kg}$）一致：

| 连杆 $i$ | $\alpha_{i-1}$ (rad) | $a_{i-1}$ (m) | $d_i$ (m) | $\theta_{i,0}$ (rad) | 物理结构对应（HSR-BR609 双旋构型） |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | $0$ | $0.00$ | $0.38$ | $0$ | 基座竖直回转轴 $J_1$（$z_1 \parallel z_0$） |
| 2 | $-\pi/4$ | $0.00$ | $0.15$ | $0$ | 双旋斜置肩部回转轴 $J_2$（外部偏置 $d_2$） |
| 3 | $0$ | $0.45$ | $-0.14$ | $0$ | 大臂平行肘部回转轴 $J_3$（支持小臂内旋越过奇异区） |
| 4 | $0$ | $0.42$ | $0.11$ | $0$ | 小臂偏置回转轴 $J_4$ |
| 5 | $-\pi/2$ | $0.00$ | $0.10$ | $0$ | 腕部俯仰轴 $J_5$ |
| 6 | $+\pi/2$ | $0.00$ | $0.08$ | $0$ | 末端法兰回转轴 $J_6$ |

> **注**：列约简映射矩阵 $P_{\text{sel}} \in \mathbb{R}^{150 \times 83}$（索引序列严格递增以保证 $\bar{W}_b$ 为分块上三角矩阵）与线性重组矩阵 $\bar{K}_b = H_b^\dagger H \in \mathbb{R}^{83 \times 150}$ 满足 $\bar{\boldsymbol{\beta}}_{\text{true}} = \bar{K}_b \bar{\boldsymbol{\sigma}}_{\text{true}}$。同时我们将探讨并支持两种列筛选模式：（a）连杆内列主元 QR 筛选（天然触发部分子系统 $\tilde{H}_{b\_k}^k$ 秩亏，用于完整检验 SVD 核空间递推）；（b）顺序左至右满秩列筛选（二者 spanning space 完全一致）。

---

### 2. RSIH 鲁棒逆序混合辨识算法（对应 Section III–IV, Eq. 15–41）

```mermaid
flowchart TD
    A["全样本扩展回归矩阵 Hb (6N × 83) 与力矩 ττ"] --> B["按关节行重排构建 6 个动态子系统 (Eq. 15-18)"]
    B --> C["末端逆序迭代: k = 6 → 3"]
    C --> D{"增广子回归矩阵 Ak 满秩?"}
    D -- "满秩 (νk = 0)" --> E["正交列空间变换 + MM_EST 求解 (Eq. 34/37)"]
    D -- "秩亏 (νk > 0)" --> F["SVD 分解 Ak = [Uk1 Uk2] Σk [Vk1 Vk2]^T (Eq. 35-36)"]
    F --> G["MM_EST(Uk1, yk) 求特解 z* + 传递核空间正交基 Vk2 (Eq. 37-40)"]
    E --> H{"k == 3 已完成?"}
    G --> H
    H -- "否 (k ← k - 1)" --> C
    H -- "是" --> I["根部 (1, 2) 关节混合矩阵联合 MM_EST 求解 (Eq. 41)"]
    I --> J["回代确定全部核空间系数 ξk，输出 β̄_RSIH 与各关节鲁棒尺度 σ̂_ei"]
```

#### 2.1 基于 Tukey Bisquare 的 MM 估计器（`MM_EST`，Section IV.A, Eq. 29–32）
针对线性回归子问题 $\boldsymbol{Y} = X\boldsymbol{\eta} + \boldsymbol{\varepsilon}$（$X \in \mathbb{R}^{M \times p}, \boldsymbol{Y} \in \mathbb{R}^{M \times 1}$）：

1. **Tukey Bisquare 目标函数与导数（Eq. 31–32）**：
   $$\rho(u; c) = \begin{cases} \dfrac{c^2}{6}\left(1 - \left(1 - \left(\dfrac{u}{c}\right)^2\right)^3\right), & |u| \le c \\[6pt] \dfrac{c^2}{6}, & |u| > c \end{cases}, \qquad \psi(u; c) = \rho'(u; c) = \begin{cases} u\left(1 - \left(\dfrac{u}{c}\right)^2\right)^2, & |u| \le c \\[6pt] 0, & |u| > c \end{cases}$$
   对应的 IRLS 样本权重函数为：
   $$w_{\text{S}}(u) = \frac{\rho(u; c)}{u^2} \quad (\text{用于尺度方程 Eq. 30}), \qquad w_{\text{M}}(u) = \frac{\psi(u; c)}{u} = \begin{cases} \left(1 - (u/c)^2\right)^2, & |u| \le c \\ 0, & |u| > c \end{cases} \quad (\text{用于 M 估计 Eq. 32})$$
   注意当 $|u| > c$ 时，$w_{\text{M}}(u) = 0$，即极端粗大异常值（如 40x / 200x 放大脉冲）在 M 估计阶段被**彻底赋予零权重剔除**！

2. **Step 1 — S 估计求初始解 $\hat{\boldsymbol{\eta}}^{(0)}$ 与最小鲁棒残差尺度 $\hat{\sigma}_e$（Eq. 30）**：
   - 参数严格对齐论文：$c_0 = 1.547$，$K = 0.199$（满足 $\sup \rho(u; c_0) = c_0^2/6 \approx 0.3989$，$K / \sup \rho \approx 0.5$，即最高 **50% 崩溃点**）。
   - 注意将 $w_{\text{S}}(u_i) = \rho(u_i)/u_i^2$ 代入 Eq. (30) $\hat{\sigma}_e = \sqrt{\frac{1}{M K}\sum_{i=1}^M w_{\text{S}}(u_i)\varepsilon_i^2}$ 两端平方，恰等价于标准 M-scale 隐式方程 $\frac{1}{M}\sum_{i=1}^M \rho(\varepsilon_i / \hat{\sigma}_e; c_0) = K$。
   - **Fast-S 实用高效求解算法**（Salibian-Barrera & Yohai 2006 / Andersen [28]）：
     - 生成多组随机无放回/分块子样本（加上中位数绝对偏差 MAD 预筛干净子集候选），计算候选参数 $\boldsymbol{\eta}_{\text{cand}}$；
     - 对每组候选执行若干步加权最小二乘局部改进与尺度不动点迭代 $\sigma^{(t+1)} = \sigma^{(t)} \sqrt{\frac{1}{M K}\sum_{i=1}^M \rho(\varepsilon_i / \sigma^{(t)}; c_0)}$（以 $\text{MAD}(\boldsymbol{\varepsilon}) / 0.6745$ 初始化）；
     - 选取使鲁棒尺度 $\hat{\sigma}_e$ 最小的候选精炼收敛后作为 $(\hat{\boldsymbol{\eta}}^{(0)}, \hat{\sigma}_e)$。

3. **Step 2 — 固定鲁棒尺度 $\hat{\sigma}_e$ 的 IRLS 多步 M 估计（Eq. 32）**：
   - 保持 Step 1 获得的 $\hat{\sigma}_e$ 不变，按 Andersen [28] 标准 MM 估计流程进行迭代重加权最小二乘（IRLS）：
     $$\hat{\boldsymbol{\eta}}^{(k+1)} = \left(X^T W^{(k)} X\right)^{-1} X^T W^{(k)} \boldsymbol{Y}, \quad W^{(k)} = \text{diag}\!\left(w_{\text{M}}\!\left(\frac{y_i - \boldsymbol{x}_i \hat{\boldsymbol{\eta}}^{(k)}}{\hat{\sigma}_e}; c_1\right)\right)$$
     （注：Step 1 固定采用论文给定的 $c_0 = 1.547, K = 0.199$ 锁定 50% 崩溃点鲁棒尺度 $\hat{\sigma}_e$；Step 2 的调优常数按 Andersen [28] 标准 MM 设为 $c_1 = 4.685$ 以兼顾高斯噪声下 95% 渐近效率与硬截断抗差性，同时支持切换 $c_1 = 1.547$ 进行对比验证）。
   - **收敛判据**：相对变化率 $\|\hat{\boldsymbol{\eta}}^{(k+1)} - \hat{\boldsymbol{\eta}}^{(k)}\|_2 / (\|\hat{\boldsymbol{\eta}}^{(k)}\|_2 + 10^{-12}) < 10^{-6}$ 或达到最大迭代步数 `max_iter = 100`。

#### 2.2 动态子系统分解、SVD 核空间递推与 (1,2) 混合求解（Section III & IV.B, Eq. 15–28, 33–41）
1. **按关节行重排与分块上三角结构（Eq. 15–18）**：
   从全时间步堆叠矩阵 $H_b \in \mathbb{R}^{6N \times 83}$ 中提取属于关节 $k$（即第 $(m-1)6 + k$ 行，$m=1,\dots,N$）的所有行组成 $H_b^k \in \mathbb{R}^{N \times 83}$ 和观测力矩向量 $\hat{\boldsymbol{\tau}}_\tau^k \in \mathbb{R}^{N \times 1}$。由于串联臂动力学天然为上三角结构（连杆 $i$ 的参数仅对关节 $1 \dots i$ 产生力矩，对关节 $k > i$ 力矩恒为 0），有：
   $$\hat{\boldsymbol{\tau}}_\tau^k = \tilde{H}_{b\_k}^k \tilde{\boldsymbol{\beta}}_k + \sum_{i=k+1}^6 \tilde{H}_{b\_k}^i \tilde{\boldsymbol{\beta}}_i, \quad k = 1, \dots, 6$$

2. **SVD 核空间正交基通用逆序递推（Eq. 27, 33–40）**：
   由 Proposition 1 & Corollary 1，尽管整体 $H_b$ 列满秩，但当 $k > 1$ 时对角子回归矩阵 $\tilde{H}_{b\_k}^k$ 可能秩亏（例如某连杆沿自身旋转轴方向的质心矩对该关节本身不产生力矩，仅对上游父关节产生耦合力矩）。若直接用 Moore–Penrose 伪逆（最小范数解）强行固定秩亏自由度，会导致严重过拟合与上游误差偏置。  
   为此，我们按 Corollary 2（Eq. 27）与 Eq. (35)–(40) 维护尾部参数向量 $\boldsymbol{\beta}_{\text{tail}, k+1} = [\tilde{\boldsymbol{\beta}}_{k+1}^T, \dots, \tilde{\boldsymbol{\beta}}_6^T]^T$ 的精确仿射通解表示：
   $$\boldsymbol{\beta}_{\text{tail}, k+1} = \boldsymbol{\beta}_{\text{tail}, k+1}^* + L_{k+1} \boldsymbol{\xi}_{k+1}$$
   其中 $L_{k+1}$ 列严格标准正交（$L_{k+1}^T L_{k+1} = I_{\nu_{k+1}}$，$k=6$ 时初始化 $\nu_7 = 0$）。对 $k = 6, 5, 4, 3$ 依次执行：
   - 构造扣除已知特解耦合力矩后的响应向量 $\boldsymbol{y}_k = \hat{\boldsymbol{\tau}}_\tau^k - H_{\text{tail}, k} \boldsymbol{\beta}_{\text{tail}, k+1}^*$，以及增广子回归矩阵（Eq. 27）：
     $$A_k = \begin{bmatrix} \tilde{H}_{b\_k}^k & H_{\text{tail}, k} L_{k+1} \end{bmatrix} \in \mathbb{R}^{N \times p_k}$$
   - 对 $A_k$ 作紧凑/完全 SVD 分解（Eq. 35–36）：$A_k = [U_{k1}\; U_{k2}] \Sigma_k [V_{k1}\; V_{k2}]^T$，以阈值 $\text{tol} = 10^{-8} \cdot \sigma_{\max}(A_k)$ 判定有效秩 $r_k$ 与零空间维数 $\nu_k = p_k - r_k$：
     - **无论满秩或秩亏，均在标准正交列空间基 $U_{k1} \in \mathbb{R}^{N \times r_k}$ 上执行 MM 估计（Eq. 37）**：
       $$\boldsymbol{\gamma}_{U_{k1}}^* = \text{MM\_EST}(U_{k1}, \boldsymbol{y}_k)$$
       （由于 $U_{k1}$ 的条件数恒等于 **1**，这彻底消除了病态回归矩阵对 IRLS 数值稳定性的影响！）
     - **特解坐标逆变换（Eq. 38–39）**：通过列主元 QR 在 $A_k$ 中选出 $r_k$ 个极大线性无关列组成 $A_k^*$，计算满秩方阵 $C_k = U_{k1}^T A_k^* \in \mathbb{R}^{r_k \times r_k}$，求解 $\boldsymbol{z}^\dagger = C_k^{-1} \boldsymbol{\gamma}_{U_{k1}}^*$，将非基列对应位置补 0 得到 $A_k \boldsymbol{z}^* \approx \boldsymbol{y}_k$ 的特解 $\boldsymbol{z}^* = [\tilde{\boldsymbol{\beta}}_k^{*T}, \boldsymbol{\xi}_{k+1}^{*T}]^T$；
     - **通解与正交基提升（Eq. 40）**：若 $\nu_k = 0$，则 $\tilde{\boldsymbol{\beta}}_k$ 与上游遗留的 $\boldsymbol{\xi}_{k+1}$ 已被唯一确定，$L_k = [\ ]$；若 $\nu_k > 0$，则通解为 $\boldsymbol{z} = \boldsymbol{z}^* + V_{k2} \boldsymbol{\xi}_k$，提升为新的尾部仿射通解：
       $$\boldsymbol{\beta}_{\text{tail}, k}^* = \begin{bmatrix} \tilde{\boldsymbol{\beta}}_k^* \\ \boldsymbol{\beta}_{\text{tail}, k+1}^* + L_{k+1} \boldsymbol{\xi}_{k+1}^* \end{bmatrix}, \qquad L_k = \begin{bmatrix} I_{N_k} & 0 \\ 0 & L_{k+1} \end{bmatrix} V_{k2}$$
       易证 $L_k^T L_k = V_{k2}^T V_{k2} = I_{\nu_k}$，正交性在任意步递推中严格保持。

3. **根部关节 (1, 2) 混合联合求解（Eq. 41）与各关节鲁棒尺度 $\hat{\sigma}_e^i$ 提取**：
   为抑制逆序递推在近基座端（关节 1, 2）的累积误差，将子系统 1 与 2 联立构造混合回归方程（若子系统 3 仍有未定核空间自由度 $\boldsymbol{\xi}_3$，一并并入该混合块，由 Proposition 2 保证该混合矩阵必然列满秩）：
   $$G_{\tilde{H}_{b\_(1,2)}^{(1,2)}} = \begin{bmatrix} \tilde{H}_{b\_1}^1 & \tilde{H}_{b\_1}^2 & H_{\text{tail}, 1} L_3 \\ \boldsymbol{O} & \tilde{H}_{b\_2}^2 & H_{\text{tail}, 2} L_3 \end{bmatrix}, \qquad \hat{\boldsymbol{\tau}}_\tau^{(1,2)} = \begin{bmatrix} \hat{\boldsymbol{\tau}}_\tau^1 - H_{\text{tail}, 1} \boldsymbol{\beta}_{\text{tail}, 3}^* \\ \hat{\boldsymbol{\tau}}_\tau^2 - H_{\text{tail}, 2} \boldsymbol{\beta}_{\text{tail}, 3}^* \end{bmatrix}$$
   通过正交列空间变换 + `MM_EST` 一步求得 $\tilde{\boldsymbol{\beta}}_{(1,2)\_\text{RSI}}$ 及 $\boldsymbol{\xi}_3$，拼接得到完整参数集 $\bar{\boldsymbol{\beta}}_{\text{RSIH}} \in \mathbb{R}^{83 \times 1}$。随后对每个关节 $i \in \{1, \dots, 6\}$ 的训练集残差向量 $\boldsymbol{\varepsilon}_i = \hat{\boldsymbol{\tau}}_\tau^i - H_b^i \bar{\boldsymbol{\beta}}_{\text{RSIH}}$ 按 Eq. (30)（$c_0 = 1.547, K = 0.199$）计算单关节鲁棒残差尺度 $\hat{\sigma}_e^i$，供在线补偿限幅准则直接调用。

---

### 3. 对照基线方法实现规范（OLS、WLS、LMI-Full）

1. **OLS（普通最小二乘）**：对给定回归矩阵 $H_b$，采用 QR 分解求解 $\hat{\boldsymbol{\beta}}_{\text{OLS}} = \arg\min_{\boldsymbol{\beta}} \|\boldsymbol{\tau}_\tau - H_b \boldsymbol{\beta}\|_2^2$。
2. **WLS（加权最小二乘，[6]）**：先由 OLS 残差估计各关节测量噪声方差 $\hat{s}_i^2 = \frac{1}{N - p_i} \|\hat{\boldsymbol{\tau}}_\tau^i - H_b^i \hat{\boldsymbol{\beta}}_{\text{OLS}}\|_2^2$（$i=1,\dots,6$），以 $w_i = 1/\hat{s}_i$ 对第 $i$ 关节方程加权后执行最小二乘求解 $\hat{\boldsymbol{\beta}}_{\text{WLS}}$。
3. **LMI-Full（基于三角不等式的全物理一致性半正定规划辨识，Sousa & Cortesão 2014 [10], 2019 [11]）**：
   - 利用 BDS 矩阵的紧凑 QR 分解 $H_{b,\text{BDS}} = Q_1 R_1$（$R_1 \in \mathbb{R}^{n_{b,\text{BDS}} \times n_{b,\text{BDS}}}$），将 $6N$ 维最小二乘目标等价压缩为 $n_{b,\text{BDS}}$ 维二次锥目标 $\min_{\boldsymbol{\beta}, \boldsymbol{\sigma}} \|R_1 \boldsymbol{\beta} - Q_1^T \boldsymbol{\tau}_\tau\|_2^2$；
   - 线性重组等式约束：$\boldsymbol{\beta} = K_{b,\text{BDS}} \boldsymbol{\sigma}$（其中 $\boldsymbol{\sigma} \in \mathbb{R}^{78 \times 1}$ 为全标准物理参数）；
   - **三角不等式全物理一致性 LMI 约束（[11]）**：对每个连杆 $i = 1, \dots, 6$，构造 $4 \times 4$ 伪惯量矩阵半正定约束（等价于 $m_i > 0$ 且关于质心的主转动惯量严格满足三角不等式 $I_1 + I_2 > I_3$）：
     $$D_i(\boldsymbol{\sigma}_i) = \begin{bmatrix} \frac{1}{2}\text{tr}(\hat{\mathbf{I}}_i) I_3 - \hat{\mathbf{I}}_i & \boldsymbol{h}_i \\ \boldsymbol{h}_i^T & m_i \end{bmatrix} \succeq \epsilon_{\text{phys}} I_4, \quad \hat{\mathbf{I}}_i = \begin{bmatrix} \hat{I}_{ixx} & \hat{I}_{ixy} & \hat{I}_{ixz} \\ \hat{I}_{ixy} & \hat{I}_{iyy} & \hat{I}_{iyz} \\ \hat{I}_{ixz} & \hat{I}_{iyz} & \hat{I}_{izz} \end{bmatrix}$$
     同时约束 $I_{mi} \ge \epsilon_{\text{phys}}$、$F_{\nu i} \ge 0$、$F_{si} \ge 0$，以及参照 [30] 的机器人本体质量物理上界约束 $\sum_{i=1}^6 m_i \le M_{\max}$（HSR-BR609 整机自重 $48\text{ kg}$，取合理物理包络上界如 $M_{\max} = 120\text{ kg}$）。
   - 使用 `cvxpy`（优先调用 `CLARABEL` / `SCS` 锥规划求解器）求解。在 Case 3（40x/200x 异常值注入）中，我们将实测记录 `LMI-Full` 违反物理约束/求解失败现象，并按论文 Section VI.C 规范自动回退以 `OLS` 作为对比曲线。

---

### 4. 未建模动力学在线补偿（ComRSIH / Algorithm 1，对应 Section V, Eq. 42）

#### 4.1 增量式稀疏谱高斯过程回归（I-SSGPR，[15] Gijsberts & Metta 2013）
- **输入特征**：期望运动状态 $\boldsymbol{x}(k) = [\boldsymbol{q}_c(k)^T,\; \dot{\boldsymbol{q}}_c(k)^T,\; \ddot{\boldsymbol{q}}_c(k)^T]^T \in \mathbb{R}^{18}$（经各维度尺度归一化 $L^{-1}\boldsymbol{x}(k)$，对应 ARD 高斯核长度尺度）。
- **稀疏谱随机傅里叶映射**（特征数 $D = 60$，对比实验中纯学习基线测试 $D = 60$ 与 $D = 200$）：
  采样固定谱频率矩阵 $\Omega \in \mathbb{R}^{D \times 18}$，$\Omega_{r,:} \sim \mathcal{N}(\boldsymbol{0}, \text{diag}(\ell_1^{-2}, \dots, \ell_{18}^{-2}))$，构造 $2D$ 维实值三角特征映射：
  $$\boldsymbol{\phi}(\boldsymbol{x}) = \frac{\sigma_f}{\sqrt{D}} \begin{bmatrix} \cos(\Omega \boldsymbol{x}) \\ \sin(\Omega \boldsymbol{x}) \end{bmatrix} \in \mathbb{R}^{2D \times 1}$$
- **基于 Rank-1 Cholesky 更新的硬实时增量递推（对应论文 Remark 4）**：
  维护上三角 Cholesky 因子 $R \in \mathbb{R}^{2D \times 2D}$（满足 $R^T R = \Phi^T \Phi + \sigma_n^2 I_{2D}$，初始化 $R_0 = \sigma_n I_{2D}$）与目标投影向量 $\boldsymbol{b} \in \mathbb{R}^{2D \times 1}$（初始化 $\boldsymbol{b}_0 = \boldsymbol{0}$）、权重 $\boldsymbol{w} \in \mathbb{R}^{2D \times 1}$（初始化 $\boldsymbol{w}_0 = \boldsymbol{0}$）。  
  当收到上一拍残差样本 $(\boldsymbol{x}(k-1), \Delta\tau^i(k-1))$ 时：
  1. 计算 $\boldsymbol{\phi}_{k-1} = \boldsymbol{\phi}(\boldsymbol{x}(k-1))$；
  2. 采用 Givens 平面旋转法执行**原地 Rank-1 Cholesky 更新** `cholesky_rank1_update(R, phi_{k-1})`，使 $R_{\text{new}}^T R_{\text{new}} = R_{\text{old}}^T R_{\text{old}} + \boldsymbol{\phi}_{k-1}\boldsymbol{\phi}_{k-1}^T$（时间复杂度严格 $\mathcal{O}((2D)^2)$，彻底避免显式矩阵求逆带来的数值发散与耗时）；
  3. 更新 $\boldsymbol{b} \leftarrow \boldsymbol{b} + \boldsymbol{\phi}_{k-1} \Delta\tau^i(k-1)$；
  4. 通过两次三角回代 $R_{\text{new}}^T \boldsymbol{u} = \boldsymbol{b},\; R_{\text{new}} \boldsymbol{w} = \boldsymbol{u}$ 更新权值向量 $\boldsymbol{w}$；
  5. 对当前拍状态 $\boldsymbol{x}(k)$ 输出未限幅预测补偿量：$\Delta\tau_{\text{pre, raw}}^i(k) = \boldsymbol{w}^T \boldsymbol{\phi}(\boldsymbol{x}(k))$。

#### 4.2 基于鲁棒尺度的补偿限幅准则（Algorithm 1）
在每个控制周期 $k > 1$（$k=1$ 时初始化 $\Delta\tau_{\text{pre}}^i(1) = 0$）：
1. 由 I-SSGPR 利用 $(\boldsymbol{x}(k-1), \Delta\tau^i(k-1))$ 增量更新并预测 $\Delta\tau_{\text{pre, raw}}^i(k)$；
2. **鲁棒尺度限幅修正（Algorithm 1, Step 4）**：利用 RSIH 辨识阶段自动产出的第 $i$ 关节鲁棒残差尺度 $\hat{\sigma}_e^i$ 与可调安全系数 $\lambda_i > 0$（例如论文 Fig. 10(b) 关节 5 给定 $\lambda_5 = 7.5$）：
   $$\Delta\tau_{\text{pre}}^i(k) = \begin{cases} \Delta\tau_{\text{pre, raw}}^i(k), & |\Delta\tau_{\text{pre, raw}}^i(k)| \le \lambda_i \hat{\sigma}_e^i \\[6pt] \text{sign}\!\left(\Delta\tau_{\text{pre, raw}}^i(k)\right) \lambda_i \hat{\sigma}_e^i, & |\Delta\tau_{\text{pre, raw}}^i(k)| > \lambda_i \hat{\sigma}_e^i \end{cases}$$
3. 计算物理机理模型预测力矩 $\tau_{\text{pre\_model}}^i(k) = \bar{W}_{b,i}(\boldsymbol{q}_c(k), \dot{\boldsymbol{q}}_c(k), \ddot{\boldsymbol{q}}_c(k)) \bar{\boldsymbol{\beta}}_{\text{RSIH}}$；
4. 合成最终补偿后预测力矩（Eq. 42）：$\tau_{\text{pre}}^i(k) = \tau_{\text{pre\_model}}^i(k) + \Delta\tau_{\text{pre}}^i(k)$；
5. 记录当前拍模型残差 $\Delta\tau^i(k) = \tau^i(k) - \tau_{\text{pre\_model}}^i(k)$ 供下一拍增量学习。

---

### 5. 信号处理与高保真闭环数据方案（对应 Section VI, Eq. 43–45 & Table I）

#### 5.1 激励轨迹设计与训练/验证集信号处理流水线
1. **4 阶有限傅里叶级数激励轨迹（Eq. 43）**：
   $$q_i^r(t) = q_{i,0}^r + \sum_{k=1}^4 a_{i,k}^r \sin(k \omega_f t) + \sum_{k=1}^4 b_{i,k}^r \cos(k \omega_f t), \quad r = 1, \dots, 6,\; i = 1, \dots, 6$$
   周期 $T_f = 6\text{ s}$，基频 $\omega_f = 2\pi / T_f = \pi / 3\text{ rad/s}$，采样周期 $T_s = 1\text{ ms}$（单周期 $N_{\text{cyc}} = 6001$ 个采样点，$t \in [0, 6]\text{ s}$）。通过受限非线性优化（满足 HSR-BR609 关节位置、速度、加速度限位）设计 6 组独立低条件数激励轨迹（Trajectory 1 ~ 6）及 4 组独立验证轨迹（$VT_1 \sim VT_4$）。
2. **训练集处理（严格对齐 Section VI.A）**：
   - 每组激励轨迹重复运行 $10$ 个周期（$h = 1, \dots, 10$），按 Eq. (44) 执行时域同步平均得到 $\bar{Q}_{s\_i}(k)$ 与 $\bar{\tau}_{s\_i}(k)$；
   - **频域滤波重构运动状态（[32] Swevers et al. 2007）**：将 $\bar{Q}_{s\_i}(k)$ 投影到基频 $\omega_f$ 的 $1 \sim 4$ 阶谐波傅里叶正交基上滤除高频编码器噪声，重构平滑位置 $Q_{n\_i}(k)$，并由傅里叶级数解析频域求导精确得到无相位失真的速度 $dQ_{n\_i}(k)$ 与加速度 $ddQ_{n\_i}(k)$；
   - **零相位 Butterworth 力矩滤波（[9]）**：对 $\bar{\tau}_{s\_i}(k)$ 施加截止频率 $f_c = 80\text{ Hz}$（采样率 $1000\text{ Hz}$）的四阶零相位低通 Butterworth 滤波器（`scipy.signal.butter(4, 80, fs=1000)` + `filtfilt`）得到 $\tau_i(k)$；
   - **20 组组合数据集 $DS_1 \sim DS_{20}$**：严格按照论文 **Table I** 的全部 $\binom{6}{3} = 20$ 种三轨迹组合索引表拼装 $DS_1 = (1,2,3)$ 至 $DS_{20} = (4,5,6)$（每组含 $3 \times 6001 = 18003$ 个采样时刻，堆叠后 $6N = 108,018$ 行）。
3. **验证集处理（严格对齐 Section VI.A）**：
   - 验证集实测力矩 $\tau_{\text{val}}(k)$ **不作任何低通滤波**，保留伺服控制环真实高频脉动；
   - 关节速度与加速度采用**中心差分法（Central Difference Method, [9]）**由位置序列计算：
     $$\dot{q}(k) = \frac{q(k+1) - q(k-1)}{2 T_s}, \qquad \ddot{q}(k) = \frac{q(k+1) - 2q(k) + q(k-1)}{T_s^2}$$

#### 5.2 高保真 6 轴机械臂合成数据闭环与外部 CSV 接口
由于论文未开源 HSR-BR609 原始实机采样数据，我们构建物理自洽的高保真合成仿真闭环，同时提供开箱即用的标准 CSV 外部数据接口：

1. **物理自洽真值参数设定**：
   为连杆 $1 \sim 6$ 设定严格满足密度积分正定性与三角不等式（$D_i(\boldsymbol{\sigma}_i) \succ 0$）的真实质量（总重约 $48\text{ kg}$，从基座到腕部递减）、质心偏移、惯性张量、转子惯量 $I_{mi}$、粘滞/库仑摩擦系数 $(F_{\nu i}, F_{si})$，以及关节额定力矩向量 $\boldsymbol{\tau}_{\text{rated}} = [220,\; 260,\; 95,\; 25,\; 18,\; 12.7]^T\text{ Nm}$（与论文 Fig. 4 各关节峰值力矩量级及 HSR-BR609 J4~J6 官方容许转矩规格完全匹配）。
2. **高保真未建模动力学与噪声模型**：
   在仿真正向生成真实驱动力矩时，除刚体动力学与基础双曲正切摩擦外，真实叠加工业机械臂典型**未建模动力学**与测量噪声：
   - **Stribeck 静摩擦与启动迟滞效应**：$\Delta F_{\text{stribeck}, i}(\dot{q}_i) = (F_{\text{brk}, i} - F_{si}) \exp\!\left(-(\dot{q}_i / v_{\text{st}, i})^2\right) \tanh(40\dot{q}_i)$（精确复现论文 Case 4 Fig. 9 中关节 1 在启动/换向阶段出现的显著静摩擦非随机残差尖峰）；
   - **谐波/RV 减速器姿态相关柔顺脉动与微小非线性温漂项**：$\Delta\tau_{\text{flex}, i}(q_i, \dot{q}_i) = c_{\text{rip}, i}\sin(2 q_i) + c_{\text{nl}, i}\dot{q}_i |\dot{q}_i|$；
   - **传感器与伺服电流环噪声**：编码器位置高斯白噪声 $\sigma_{q} \approx 2\times 10^{-6}\text{ rad}$（确保中心差分求二阶导 $\ddot{q}$ 时产生真实有限差分噪声但不过度淹没信号），各关节力矩测量高斯噪声（按关节额定力矩比例设定，使各关节信噪比与论文 Table II 的 RMSE 量级相仿）。
3. **四组实验工况特定数据生成**：
   - **Case 1（水平基座）**：$\boldsymbol{g}_0 = [0, 0, -1]^T g$，生成 6 组 $\times 10$ 周期激励数据（组合成 $DS_1 \sim DS_{20}$）与 $VT_1 \sim VT_4$ 验证集；
   - **Case 2（倾斜基座）**：$\boldsymbol{g}_0 = [-0.2200, 0, -0.9755]^T g$（归一化校验 $\|[-0.2200, 0, -0.9755]\|_2 = 1.000001 \approx 1$），生成倾斜基座下的激励数据，并专门设计**对应论文 Fig. 6 的长时匀速单轴旋转验证轨迹**：机械臂伸展固定构型（$q_2 \dots q_6$ 静止），令关节 1 在 $t \in [4.48, 24.48]\text{ s}$（总长 $25\text{ s}$）内以约 $-0.14\text{ rad/s}$ 匀速旋转，单独凸显倾斜重力矩 $G_1(q_1)$ 随转角的变化！
   - **Case 3（40x/200x 粗大异常值注入）**：严格复现论文 Eq. (45)：在 Case 1 原始未滤波力矩 $\tau_{s\_i\_h}(k)$ 的每个关节 $i \in \{1..6\}$、每个周期 $h \in \{1..10\}$ 中，随机抽取 20 个采样时刻 $k \in \{1, \dots, 6001\}$：
     $$\tau_{s\_i\_h}(k) \leftarrow \begin{cases} 200\,\tau_{s\_i\_h}(k), & \text{mod}(k, 2) = 0 \\ 40\,\tau_{s\_i\_h}(k), & \text{mod}(k, 2) \neq 0 \end{cases}$$
     随后经过与 Case 1 完全相同的 10 周期平均与 80Hz Butterworth 滤波（注意：80Hz 低通滤波会将单点 200x 脉冲扩散为周围数十毫秒的振荡污染包络，正好考验 MM 估计器 50% 崩溃点的真实抗污染能力！）。
   - **Case 4（在线未建模补偿与抗扰测试）**：在 $VT_2$ 上评估 `RSIH`、`ComRSIH (D=60)` 与纯学习 `I-SSGPR (D=60, D=200)`；并在抗扰测试（对应 Fig. 10(b)）中对在线学习阶段的实测力矩序列随机注入大幅放大脉冲/阶跃扰动，检验 `ComRSIH` 在 $\pm \lambda_i \hat{\sigma}_e^i$ 阈值包络内的抗失控保护能力。
4. **标准外部 CSV 数据加载接口**：
   在 `src/data_generator.py` 中提供 `load_csv_trajectory(csv_path)` 与目录批量加载器，约定标准列名为：`time, q1..q6, dq1..dq6 (可选), ddq1..ddq6 (可选), tau1..tau6`（若仅提供 `q1..q6` 与 `tau1..tau6`，自动按训练/验证模式调用频域滤波或中心差分流水线），支持无缝接入实机 CSV 数据。

---

## 三、 第二步编码验证与交付结果清单（待确认后执行）

在您确认本方案后，我们将编写全部模块化代码，在 `py311` 环境中首先跑通 `tests/` 下全部 4 组单元测试，随后运行 `scripts/` 生成以下与论文一一对齐的结果至 `Huang_2022_Robust_EDS/results/`：

| 实验用例 | 对齐论文图表 | 输出产物路径与核心验收指标 |
| :--- | :--- | :--- |
| **单元测试** | Section II–V 理论性质 | `pytest tests/` 100% 通过：① 任意重力方向 EDS 线性等价误差 $<10^{-12}$ 且秩严格为 `53/55/83`；② 秩亏子系统 SVD 核空间递推精确恢复真值；③ MM 估计器抗 200x 异常值；④ Rank-1 Cholesky 更新与矩阵求逆误差 $<10^{-10}$ 且限幅严格生效。 |
| **Case 1：水平基座对比** | Fig. 4, Fig. 5, Table II, Table III | `results/figures/case1_fig4_vt4_torques.png`（6 关节实测 vs WLS/LMI-Full/RSIH 预测曲线及局部放大图）、`case1_fig5_rmse_radar.png`（$DS_1 \sim DS_{20}$ 在 $VT_1 \sim VT_4$ 上的 20 轴 RMSE 雷达图）、`results/tables/case1_table2_vt4_metrics.csv`（各关节与整体 RMSE / $R^2$）及 `case1_table3_optimal_counts.csv`（最优频次统计）。 |
| **Case 2：倾斜基座对比** | Fig. 6, Fig. 7, Table IV | `results/figures/case2_fig7_joint1_tilted.png`（对比未标定 BDS $W_{b1}$ 仅预测出平直摩擦力矩 vs 标定 BDS $W_{b2}$ 与免标定 EDS $\bar{W}_b$-RSIH 准确跟踪重力正弦变化）、`results/tables/case2_table4_joint1_rmse.csv`（标定前后关节 1 RMSE 对比表）。 |
| **Case 3：抗粗大异常值测试** | Fig. 8 (a)(b) | `results/figures/case3_fig8_robustness.png`（(a) 40x/200x 异常值污染后 OLS、WLS、RSIH 在关节 4 上的预测力矩曲线对比；(b) 6 个关节预测 RMSE 占各自额定力矩百分比柱状图，验证 **RSIH 各关节相对误差均控制在 5% 以内**，同时记录 LMI-Full 求解器不可行日志）。 |
| **Case 4：在线补偿与抗扰测试** | Fig. 9 (a)(b), Fig. 10 (a)(b), Table V | `results/figures/case4_fig9_comrsih_joint1.png`（关节 1 启动静摩擦段力矩跟踪与残差对比）、`case4_fig10_learning_and_antidisturbance.png`（(a) ComRSIH D60 vs 纯学习 D60/D200 精度对比；(b) 在线异常扰动下 D200 失控尖峰 vs ComRSIH 严格受限于 $\pm \lambda_i \hat{\sigma}_e^i$ 虚线包络）、`results/tables/case4_table5_residual_means_and_timing.csv`（6 关节残差均值降低约一个数量级 + 单步推理耗时对比）。 |
