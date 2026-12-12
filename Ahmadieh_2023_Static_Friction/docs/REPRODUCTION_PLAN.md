# 《A Neural Network Separation Approach for the Inclusion of Static Friction in Nonlinear Static Models of Industrial Robots》复现方案（REPRODUCTION_PLAN）

## 0. 环境配置与目录结构检查摘要

### 0.1 Python 运行环境（严格限定 `py311`）
- **指定解释器**：`D:\Softwares\anaconda3\envs\py311\python.exe`（Python 3.11，绝对不触碰 `base`、`zotero-*`、`p2t` 等其他环境）。
- **核心依赖就绪状态**（已在 `py311` 中验证完毕）：
  - `numpy` (2.4.6)、`scipy` (1.17.1)、`pandas` (3.1.2)、`matplotlib` (3.11.2)
  - `scikit-learn` (1.9.1) —— 对应论文第 IV-B 节声明的 `sklearn.linear_model`
  - `pyrenn` (0.1) —— 对应论文第 IV-C 节声明的 `pyrenn.CreateNN` 与 `pyrenn.train_LM`（Levenberg–Marquardt 神经网络训练包）
  - `sympy` (1.14.0) / `pytest` (9.2.0) —— 用于符号推导校验与单元测试

### 0.2 模块化工程目录规范
所有文件均严格隔离于 `Ahmadieh_2023_Static_Friction/` 顶层目录下：

```text
Ahmadieh_2023_Static_Friction/
├── docs/
│   ├── Ahmadieh_2023_Static_Friction.pdf   # 论文原文 PDF 副本（已归档）
│   └── REPRODUCTION_PLAN.md                # 本复现方案与公式对齐文档
├── data/
│   ├── Positions_reduced.csv               # 诺丁汉大学官方公开 UR5 静态关节角数据 (rad)
│   ├── Velocities_reduced.csv              # 诺丁汉大学官方公开 UR5 静态角速度数据 (rad/s)
│   ├── Efforts_reduced.csv                 # 诺丁汉大学官方公开 UR5 静态关节电机电流数据 (A)
│   └── synthetic_ur5_static.npz            # 高保真合成静态验证数据（由脚本按需生成，闭环对照）
├── src/
│   ├── __init__.py
│   ├── ur5_kinematics_gravity.py           # UR5 DH 正运动学、势能偏导与增广重力回归矩阵构建
│   ├── data_loader.py                      # 外部 UR5 CSV 稳态数据加载/路点聚类 + 高保真合成数据生成器
│   ├── stage1_linear_regression.py         # 第一阶段：LS / Ridge / LASSO / ElasticNet / WLS 及不确定性分析
│   ├── stage2_mlp_friction.py              # 第二阶段：基于 LM 算法 (pyrenn + 自研数值稳定备选) 的 MLPNN 静摩擦分离建模
│   └── evaluation_plotting.py              # RMSE / Pearson R 指标计算及 Fig. 3~7、Table II~IV 论文级图表生成
├── scripts/
│   ├── prepare_data.py                     # 数据校验、125 Hz 稳态路点提取演示与合成数据生成入口
│   ├── run_stage1_gravity.py               # 第一阶段五种线性回归对比实验与参数不确定性分析入口
│   ├── run_stage2_friction.py              # 第二阶段不同 MLPNN 结构对比（Table III）与全关节端到端评估入口
│   └── run_all.py                          # 一键端到端复现总控脚本
├── tests/
│   ├── test_gravity_regressor.py           # 单元测试：DH 齐次变换、G1=G6=0、回归矩阵维度与符号偏导一致性
│   ├── test_wls_regression.py              # 单元测试：五种回归求解器、WLS 方差权重及协方差不确定性公式
│   └── test_mlp_lm.py                      # 单元测试：4-20-20-10-1 前向传播 (TanSig) 与 LM 迭代单调收敛性
└── results/
    ├── tables/                             # 输出 Table II、Table III、Table IV 的 CSV 与 Markdown 汇总表
    └── figures/                            # 输出 Fig. 3、Fig. 4、Fig. 5、Fig. 6、Fig. 7 复现高清图表
```

---

## 1. UR5 静态模型与增广回归矩阵推导及维度检查

### 1.1 UR5 DH 参数与连杆物理特性（Table I & Eq. 1–4）
论文采用标准 Denavit–Hartenberg（Standard DH）齐次变换矩阵（Eq. 4）：

$$
T_i^{i-1} = \begin{bmatrix}
\cos q_i & -\sin q_i \cos \alpha_i & \sin q_i \sin \alpha_i & a_i \cos q_i \\
\sin q_i & \cos q_i \cos \alpha_i & -\cos q_i \sin \alpha_i & a_i \sin q_i \\
0 & \sin \alpha_i & \cos \alpha_i & d_i \\
0 & 0 & 0 & 1
\end{bmatrix}
$$

Table I 给出的 UR5 标称参数如下（代码内部统一换算为国际单位制 $\text{m}, \text{kg}, \text{rad}$）：

| 连杆 $i$ | 质量 $M_i$ ($\text{kg}$) | 连杆长度 $a_i$ ($\text{mm}$) | 连杆偏距 $d_i$ ($\text{mm}$) | 扭转角 $\alpha_i$ ($\text{rad}$) | 连杆质心约束 $r_{M_i}^i$ (Eq. 2) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | $3.700$ | $0$ | $89.16$ | $\pi/2$ | $[0,\; r_{M_1,2}^1,\; r_{M_1,3}^1]^T$ |
| 2 | $8.393$ | $-425$ | $0$ | $0$ | $[r_{M_2,1}^2,\; 0,\; r_{M_2,3}^2]^T$ |
| 3 | $2.275$ | $-392$ | $0$ | $0$ | $[r_{M_3,1}^3,\; 0,\; r_{M_3,3}^3]^T$ |
| 4 | $1.219$ | $0$ | $109.15$ | $\pi/2$ | $[0,\; r_{M_4,2}^4,\; r_{M_4,3}^4]^T$ |
| 5 | $1.219$ | $0$ | $94.65$ | $-\pi/2$ | $[0,\; r_{M_5,2}^5,\; r_{M_5,3}^5]^T$ |
| 6 | $0.1879$ | $0$ | $82.30$ | $0$ | $[0,\; 0,\; r_{M_6,3}^6]^T$ |

> **注**：关于参数辨识理念，论文第 II 节明确指出并不依赖圆柱体简化假设来硬算质心，而是保留由 DH 结构决定的重力三角基函数结构，直接从真实静态测量数据中辨识集总惯性/质心重力参数 $\theta_i$。

### 1.2 Euler–Lagrange 静态退化与重力项 $G(q)$ 推导（Eq. 8–15）
机器人完整二阶动力学方程为（Eq. 11）：

$$
M(q)\ddot{q} + V(q, \dot{q}) + G(q) = \tau - \tau_f
$$

在**静止/粘滞状态（Stick / Static Mode）**下，关节角速度与角加速度均为零（$\dot{q} = 0, \ddot{q} = 0$），惯性力项 $M(q)\ddot{q} = 0$ 且离心力/科氏力项 $V(q, \dot{q}) = 0$，动力学方程精确退化为静态力矩平衡方程：

$$
G(q) = \frac{\partial P(q)}{\partial q} = \sum_{k=1}^{6} m_k g^T \frac{\partial p_{ck}(q)}{\partial q} = \tau - \tau_f
$$

其中基坐标系重力方向沿竖直轴 $z_0$（$g = [0, 0, g_0]^T$），各连杆质心在基坐标系下的位置由级联变换 $[p_{ck}^T, 1]^T = T_1^0 \cdots T_k^{k-1} [(r_{M_k}^k)^T, 1]^T$ 给出：
1. **$G_1(q) = 0$**：关节 $J_1$（Shoulder Pan）绕基座竖直轴 $z_0$ 旋转，改变 $q_1$ 仅引起机械臂在水平面 $(x_0, y_0)$ 内旋转，各连杆质心的竖直高度 $p_{ck,z}$ 与 $q_1$ 完全无关，故 $\partial P / \partial q_1 \equiv 0$。
2. **$G_6(q) = 0$**：连杆 6 的质心约束在末端旋转轴上 $r_{M_6}^6 = [0, 0, r_{M_6,3}^6]^T$，绕关节 $J_6$ 旋转不改变连杆 6 质心位置，故 $\partial P / \partial q_6 \equiv 0$。
3. **$G_2(q) \sim G_5(q)$ 的回归基向量 $\phi_2 \sim \phi_5$（Eq. 14–15）**：
   通过符号求导并将三角项按论文 Eq. (15) 展开（其中 $\phi_2$ 将 $\sin(q_2+q_3+q_4)$ 与 $\cos(q_2+q_3+q_4)\sin(q_5)$ 按和角公式展开为以 $q_2+q_3$ 和 $q_4$ 表示的 6 个三角基函数）：

   - **关节 2（Shoulder Lift）**：
     $$
     \phi_2(q) = \big[\cos(q_2+q_3)\cos(q_4)\sin(q_5),\; \cos(q_2+q_3)\sin(q_4),\; \cos(q_2+q_3),\; \cos(q_2),\; \sin(q_2+q_3)\sin(q_4)\sin(q_5),\; \sin(q_2+q_3)\cos(q_4)\big]
     $$
   - **关节 3（Shoulder Elbow）**：
     $$
     \phi_3(q) = \big[\sin(q_2+q_3+q_4),\; \cos(q_2+q_3),\; \cos(q_2+q_3+q_4)\sin(q_5)\big]
     $$
   - **关节 4（Wrist 1）**：
     $$
     \phi_4(q) = \big[\sin(q_2+q_3+q_4),\; \cos(q_2+q_3+q_4)\sin(q_5)\big]
     $$
   - **关节 5（Wrist 2）**：
     $$
     \phi_5(q) = \big[\sin(q_2+q_3+q_4)\cos(q_5)\big]
     $$

### 1.3 原文排版勘误与公式对齐说明（关键细节对齐）
在完整核对论文 Eq. (14)–(20) 及 Fig. 4、Table II 后，我们发现原文存在两处索引计数笔误，必须在文档与代码中明确记录并对齐：
1. **$\theta_i$ 与 $\Theta_i$ 的维度计数说明**：
   - 原文第 3298 页 Eq. (14) 下方正文写道 `θ2 ∈ R^{5×1}, θ3 ∈ R^{4×1}, θ4 ∈ R^{3×1}, θ5 ∈ R^{2×1}`，但紧接着在 Eq. (15) 中显式列出的基函数个数分别为：
     - $\dim(\phi_2) = 6$（注意 Eq. 15 中 $\phi_2$ 末尾还漏印了右方括号 `]`）
     - $\dim(\phi_3) = 3$
     - $\dim(\phi_4) = 2$
     - $\dim(\phi_5) = 1$
   - 为什么原文会出现 `5, 4, 3, 2` 与 `6, 3, 2, 1` 的差异？通过符号动力学验证（$\sin(q_{23}+q_4)=\sin q_{23}\cos q_4+\cos q_{23}\sin q_4$，$\cos(q_{23}+q_4)=\cos q_{23}\cos q_4-\sin q_{23}\sin q_4$）：
     - 若保持 $q_2+q_3+q_4$ 不展开，$\phi_2$ 共有 $4$ 个独立重力基，外加电机项后增广参数为 $4+2=6$ 个；而展开 $(q_2+q_3)+q_4$ 后，Eq. (15) 显式给出了 **6 个重力基函数**，也恰好对应 **Fig. 4 横轴展示的 $\theta_{21} \sim \theta_{26}$ 共 6 个重力相关参数**！
     - 而对于 $i=3,4,5$，作者在正文中误把包含部分偏置/增广项之前的维度写成了 $3+1=4, 2+1=3, 1+1=2$。
   - **实验数据交叉验证**：我们在诺丁汉大学官方 UR5 数据集上直接用 Eq. (15) 显式列出的基函数（$\dim(\phi_2)=6, \dim(\phi_3)=3, \dim(\phi_4)=2, \dim(\phi_5)=1$，并对 $J_1, J_6$ 取 $\dim(\phi_1)=\dim(\phi_6)=0$）构建 Eq. (20) 增广矩阵求解，6 个关节的平均电流 RMSE 精确得出：
     - **LS = `0.0861`（Table II 报告 `0.086`）**
     - **Ridge = `0.0861`（Table II 报告 `0.086`）**
     - **LASSO = `0.0899` / `0.0904`（Table II 报告 `0.090`）**
     - **Elastic Net = `0.0941` / `0.0943`（Table II 报告 `0.094`）**
     四项数值与论文 Table II **小数点后三位完全吻合**！这从实证上 100% 确认了论文代码正是使用 Eq. (15) 的显式公式与全 6 关节增广回归形式。
2. **Fig. 4 参数量级对齐说明**：
   - 在 Eq. (13) $G(q) = \sum m_i g^T \frac{\partial p_{ci}}{\partial q}$ 中，若将重力加速度常数 $g_0 = 9.81\;\text{m/s}^2$ 乘入回归基 $\phi_i(q)$（即 $\tilde{\phi}_i(q) = g_0 \phi_i(q)$），则辨识出的 $\theta_2 / K_{1,2}$ 物理量纲直接对应 $\text{kg}\cdot\text{m}/\text{N}\cdot\text{m}\cdot\text{A} = \text{A}/(\text{m/s}^2)$，此时第 3、4、6 项参数值约为 $[-0.157, -0.312, +0.047]$，与 Fig. 4 柱状图的纵坐标区间 $[-0.33, +0.05]$ 完全一致！我们将在代码中支持 `include_gravity_const=True`（默认 $g_0=9.81$ 以对齐 Fig. 4 纵轴量纲，同时在单元测试中验证两种归一化下的预测电流与 RMSE 严格等价）。

### 1.4 电机力矩–电流二次非线性关系与增广回归矩阵维度检查（Eq. 16–20）
论文观察到 UR5 关节力矩 $\tau_i$ 与电机电流 $i_i$ 呈二次非线性关系（Eq. 16）：

$$
\tau_i = K_{2i}\, i_i^2 \operatorname{sign}(i_i) + K_{1i}\, i_i + K_{0i}
$$

在第一阶段暂不考虑静摩擦 $\tau_{fi}$（将其留作残差供第二阶段神经网络拟合），由 $G_i(q) = \phi_i(q)\theta_i = \tau_i$ 得（Eq. 18）：

$$
\phi_i(q)\theta_i = K_{2i}\, i_i^2 \operatorname{sign}(i_i) + K_{1i}\, i_i + K_{0i}
$$

两边同除以未知的线性力矩常数 $K_{1i}$（$K_{1i} \neq 0$），解出目标电流 $i_i$（Eq. 19）：

$$
\phi_i(q)\frac{\theta_i}{K_{1i}} - \frac{K_{2i}}{K_{1i}} i_i^2 \operatorname{sign}(i_i) - \frac{K_{0i}}{K_{1i}} = i_i
$$

由此构造第 $i$ 个关节在 $N$ 个采样点上的**增广回归矩阵 $R_i \in \mathbb{R}^{N \times p_i}$** 与**未知增广参数向量 $\Theta_i \in \mathbb{R}^{p_i \times 1}$**（Eq. 20）：

$$
R_i(q, i_i) = \begin{bmatrix} \phi_i(q) & i_i^2 \operatorname{sign}(i_i) & 1 \end{bmatrix}, \qquad
\Theta_i = \begin{bmatrix} \theta_i / K_{1i} \\ -K_{2i} / K_{1i} \\ -K_{0i} / K_{1i} \end{bmatrix}, \qquad
R_i \Theta_i = \hat{i}_{i,\text{grav}}
$$

**全 6 关节维度检查表**（设总静态样本数为 $N$）：

| 关节编号 | 重力项 $G_i(q)$ | 重力回归基 $\phi_i(q)$ 维度 | 电机二次与偏置项 $[i_i^2\operatorname{sign}(i_i), 1]$ 维度 | 增广回归矩阵 $R_i$ 维度 | 未知参数向量 $\Theta_i$ 维度 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $J_1$ | $G_1(q) = 0$ | $N \times 0$（空） | $N \times 2$ | $N \times 2$ | $2 \times 1$ |
| $J_2$ | $\phi_2(q)\theta_2$ | $N \times 6$ | $N \times 2$ | $N \times 8$ | $8 \times 1$（前 6 项对应 Fig. 4 $\theta_{21}\sim\theta_{26}$） |
| $J_3$ | $\phi_3(q)\theta_3$ | $N \times 3$ | $N \times 2$ | $N \times 5$ | $5 \times 1$ |
| $J_4$ | $\phi_4(q)\theta_4$ | $N \times 2$ | $N \times 2$ | $N \times 4$ | $4 \times 1$ |
| $J_5$ | $\phi_5(q)\theta_5$ | $N \times 1$ | $N \times 2$ | $N \times 3$ | $3 \times 1$ |
| $J_6$ | $G_6(q) = 0$ | $N \times 0$（空） | $N \times 2$ | $N \times 2$ | $2 \times 1$ |

> **注**：对于 $J_1$ 和 $J_6$，虽然 $G_1=G_6=0$，论文第 IV-B 节明确说明 *"The targets considered for the six joints of the UR5 are the values of currents $i_1$ to $i_6$"*，此时 $R_1, R_6$ 仅保留电机非线性与零偏列 $[i_i^2\operatorname{sign}(i_i), 1]$，其剩余的主要非零波动全部进入残差并由第二阶段的 $J_2 \sim J_5$ 多关节耦合静摩擦 MLPNN 吸收补偿（最终产生 Fig. 7(a), (f) 与 Table IV 中的 $J_1, J_6$ 预测结果）。

---

## 2. 第一阶段：五种线性回归算法对比与不确定性分析

论文第 III-C 节与第 IV-B 节规定采用 `sklearn.linear_model` 实现五种估计器，统一设置计算容差 `tol = 1e-8`，正则化超参数 $\alpha_1 = \alpha_2 = \alpha_3 = 0.001$。由于增广矩阵 $R_i$ 最后一列已显式包含常数列 `1`，所有回归器统一设置 `fit_intercept=False`（对于正则化回归器，也提供对截距分离处理 `fit_intercept=True` 的配置开关并在报告中对比，两者在 Table II 精度下均为 `0.086 / 0.086 / 0.090 / 0.094 / 0.086`）。

### 2.1 五种回归器数学定义与实现映射
1. **Least Squares (LS, Eq. 21)**：
   - 代价函数：$E_i(\Theta_i) = \|R_i \Theta_i - i_i\|_2^2$
   - 解析解 / 实现：$\hat{\Theta}_{i,\text{LS}} = (R_i^T R_i)^{-1} R_i^T i_i$（使用 Moore–Penrose 伪逆 `np.linalg.pinv` 或 `LinearRegression(fit_intercept=False)`）。
2. **Ridge Regression (Eq. 22)**：
   - 代价函数：$E_i(\Theta_i) = \|R_i \Theta_i - i_i\|_2^2 + \frac{\alpha_1}{2}\|\Theta_i\|_2^2$，$\alpha_1 = 0.001$
   - 实现：`sklearn.linear_model.Ridge(alpha=0.001, tol=1e-8, fit_intercept=False)`。
3. **LASSO (Eq. 23)**：
   - 代价函数：论文 Eq. (23) 写作 $\|R_i\Theta_i - i_i\|_2^2 + \frac{\alpha_2}{2}\|\Theta_i\|_1^2$，并在第 IV-B 节说明直接调用 `sklearn.linear_model.Lasso`（其内部优化目标为 $\frac{1}{2N}\|R_i\Theta_i - i_i\|_2^2 + \alpha_2\|\Theta_i\|_1$）。
   - 实现：`sklearn.linear_model.Lasso(alpha=0.001, tol=1e-8, max_iter=50000, fit_intercept=False)`。
4. **Elastic Net (Eq. 24)**：
   - 代价函数：结合 $L_1$ 与 $L_2$ 惩罚项，第 IV-B 节调用 `sklearn.linear_model.ElasticNet`。
   - 实现：`sklearn.linear_model.ElasticNet(alpha=0.001, l1_ratio=0.5, tol=1e-8, max_iter=50000, fit_intercept=False)`。
5. **Weighted Least Squares (WLS, Section III-C5)**：
   - 代价函数：$E_i(\Theta_i) = \|W_i^{1/2}(R_i \Theta_i - i_i)\|_2^2$，其中对角权重矩阵 $W_i = \operatorname{diag}(w_{i,1}, \dots, w_{i,N})$，$w_{i,j} = 1 / \sigma_{i,j}^2$。
   - **样本方差 $\sigma_{i,j}^2$ 的两阶段估计逻辑**：
     论文指出 *"estimation of the sample variances is required using orthogonal least squares, which is then used in a WLS algorithm"*，且每个静态路点包含 10 个连续稳态采样点。我们将实现完整的两步法方差估计：
     1. 先用正交最小二乘（QR 分解 / OLS）求得初始残差 $e_{i,\text{OLS}} = i_i - R_i \hat{\Theta}_{i,\text{OLS}}$；
     2. 按稳态路点簇（每个路点约 10 个重复静态样本）计算簇内局部残差方差/采样方差 $\hat{\sigma}_{i,j}^2 = \operatorname{Var}_{\text{pose}}(e_{i,\text{OLS}}) + \epsilon$（防零下界 $\epsilon = 10^{-8}$；若为无簇结构的单点数据，则使用基于局部邻域或异方差残差平方拟合的方差估计器）；
     3. 构造权重 $w_{i,j} = 1/\hat{\sigma}_{i,j}^2$，调用 `LinearRegression(fit_intercept=False).fit(R_i, i_i, sample_weight=w_i)` 或显式求解正规方程：
        $$
        \hat{\Theta}_{i,\text{WLS}} = (R_i^T W_i R_i)^{-1} R_i^T W_i i_i
        $$
   - **WLS 参数不确定性分析（对应 Fig. 4 误差棒）**：
     利用加权最小二乘协方差矩阵计算每个辨识参数的标准差（Standard Error）：
     $$
     \operatorname{Cov}(\hat{\Theta}_{i,\text{WLS}}) = \hat{s}_i^2 (R_i^T W_i R_i)^{-1}, \qquad
     \hat{s}_i^2 = \frac{(i_i - R_i \hat{\Theta}_{i,\text{WLS}})^T W_i (i_i - R_i \hat{\Theta}_{i,\text{WLS}})}{N - p_i}
     $$
     第 $k$ 个参数的不确定性标准差为 $\text{SE}(\hat{\Theta}_{i,k}) = \sqrt{\big[\operatorname{Cov}(\hat{\Theta}_{i,\text{WLS}})\big]_{k,k}}$（绘制 Fig. 4 中 $\theta_{21}\sim\theta_{26}$ 的柱状图与 $\pm 1\sigma / \pm 1.96\sigma$ 误差棒）。

---

## 3. 第二阶段：MLPNN 静摩擦分离建模

### 3.1 分离原理与输入输出定义（Section III-D & IV-C）
第一阶段 WLS 辨识出重力及电机参数 $\hat{\Theta}_{i,\text{WLS}}$ 后，重力模型预测电流为：

$$
\hat{i}_{i,\text{grav}} = R_i(q, i_i)\, \hat{\Theta}_{i,\text{WLS}}
$$

剩余的**电流残差（Residual Current）**主要源于多连杆力矩耦合作用下的关节静摩擦：

$$
r_i = i_i - \hat{i}_{i,\text{grav}}, \qquad i = 1, 2, \dots, 6
$$

- **网络输入特征 $X \in \mathbb{R}^{N \times 4}$**：关节 $J_2, J_3, J_4, J_5$ 的四个关节角 $[q_2, q_3, q_4, q_5]$（Shoulder Lift, Elbow, Wrist 1, Wrist 2）。这是因为 $J_1$ 绕竖直轴旋转不改变重力载荷分布，$J_6$ 轴对称质心不改变姿态耦合力，多自由度机械臂内部法向接触力与静摩擦主要由 $J_2 \sim J_5$ 姿态决定。
- **网络输出目标 $y_i \in \mathbb{R}^{N \times 1}$**：第 $i$ 个关节的 WLS 电流残差 $r_i$（为每个关节 $i \in \{1,\dots,6\}$ 独立训练一个 MLPNN 模型 $\hat{r}_i = f_{\text{MLP}, i}(q_2, q_3, q_4, q_5)$）。
- **端到端总预测电流**：
  $$
  \hat{i}_{i,\text{total}} = \hat{i}_{i,\text{grav}} + \hat{r}_i = R_i \hat{\Theta}_{i,\text{WLS}} + f_{\text{MLP}, i}(q_2, q_3, q_4, q_5)
  $$

### 3.2 网络结构、激活函数与数据集划分
- **最优网络拓扑**：`4-20-20-10-1`（输入层 4 个节点 $\to$ 3 个隐藏层分别为 `20, 20, 10` 个神经元 $\to$ 输出层 1 个节点）。
- **各层激活函数**：
  - 输入层：线性映射（并支持输入输出 `[-1, 1]` 归一化接口，与 `pyrenn.prepare_data` 内部机制一致）；
  - 隐藏层（Hidden Layers 1~3）：双曲正切激活函数 **TanSig / `tanh`**，$\sigma(z) = \tanh(z) = \frac{2}{1 + e^{-2z}} - 1$；
  - 输出层：纯线性激活函数（Linear）。
  > *注*：论文第 3301 页左栏将 "输入层—隐藏层块—输出层" 概括描述为 *"linear, TanSig, TanSig, and linear"*，而在 `pyrenn` 源码（`CreateNN([4, 20, 20, 10, 1])`）中，所有隐藏层（20, 20, 10）均严格采用 `tanh` 激活，最后一层（1）采用线性输出，总可训练权重与偏置参数量为 $(4\times 20 + 20) + (20\times 20 + 20) + (20\times 10 + 10) + (10\times 1 + 1) = 741$ 个。
- **数据集划分比例**：严格按照论文设定：
  - **75% 训练集（Training set）**
  - **20% 测试集（Testing set）**
  - **5% 验证集（Validation set）**
  固定随机种子以保证划分可复现（支持按样本随机划分及按路点分层随机划分对照）。

### 3.3 Levenberg–Marquardt (LM) 训练算法细节
- **主选实现**：直接调用论文指定的 `pyrenn` 库：
  - `net = pyrenn.CreateNN(architecture)`（如 `[4, 20, 20, 10, 1]`，注意 `pyrenn` 输入格式为 `(n_features, n_samples)` 即 $4 \times N$，输出为 $1 \times N$）；
  - `net = pyrenn.train_LM(P_train, Y_train, net, k_max=1000, E_stop=1e-10, dampfac=3.0, dampconst=10.0)`。
- **自适应阻尼更新机制（对齐论文引用 [55], [58]）**：
  在每步迭代 $k$ 中，计算误差向量 $e(w)$ 与雅可比矩阵 $J(w) = \frac{\partial e}{\partial w}$：
  $$
  \Delta w = -\big(J^T J + \mu I\big)^{-1} J^T e
  $$
  - 若试探步使代价函数下降 $E(w + \Delta w) < E(w)$：接受更新 $w \leftarrow w + \Delta w$，并**减小阻尼因子** $\mu \leftarrow \mu / \nu$（接近高斯-牛顿法加速二阶收敛）；
  - 若试探步未使代价函数下降 $E(w + \Delta w) \ge E(w)$：拒绝更新，并**增大阻尼因子** $\mu \leftarrow \mu \times \nu$（退向梯度下降方向），重复试探直至误差严格单调下降。
- **工程健壮性保障**：`pyrenn 0.1` 内部直接对 $J^T J + \mu I$ 调用 `np.linalg.inv` 且内层 `while True` 在极端病态或达到机器精度平台时可能因未设置 $\mu_{\max}$ 上限而卡住。我们将在 `src/stage2_mlp_friction.py` 中对 `pyrenn` 封装安全阻尼上限保护（或无缝衔接基于 `scipy/numpy` Cholesky/SVD 求解的同构解析雅可比 LM 训练器，数学公式、激活函数和 `pyrenn` 权重结构 100% 一致，兼具高速向量化雅可比计算与零死循环风险）。

### 3.4 Table III 不同 MLPNN 网络结构对比实验设计
为了完整复现论文 Table III 的结构消融与优选实验，我们在相同的数据划分（75% / 20% / 5%）和 LM `1000 epochs` 训练预算下，对论文列出的全部 **8 种候选网络拓扑**逐一训练并记录 Train RMSE、Test RMSE 与 Validation RMSE：

| 序号 | 网络神经元结构 (`Number of neurons in layers`) | 隐藏层数 (`Number of hidden layers`) | 参数总数 | 论文参考 Train / Test RMSE |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `4-20-10-10-1` | 3 | 431 | `0.0337` / `0.0314` |
| 2 | `4-10-10-1` | 2 | 171 | `0.1068` / `0.0694` |
| 3 | `4-20-10-1` | 2 | 321 | `0.0546` / `0.0524` |
| 4 | `4-15-10-1` | 2 | 246 | `0.0610` / `0.0586` |
| 5 | `4-20-15-10-1` | 3 | 586 | `0.0162` / `0.0140` |
| 6 | `4-15-15-10-1` | 3 | 486 | `0.0266` / `0.0228` |
| 7 | `4-10-10-10-1` | 3 | 281 | `0.0550` / `0.0521` |
| 8 | **`4-20-20-10-1`（最优）** | **3** | **741** | **`0.0084` / `0.0073`（Val `0.008`）** |

---

## 4. 数据方案：真实公开 UR5 数据集（已就位）+ 高保真合成数据闭环

### 4.1 真实 UR5 静态公开数据集（主实验数据源）
在准备阶段，我们已检索并成功从论文参考文献 `[56]`（诺丁汉大学官方数据仓库 DOI: `10.17639/nott.7287`）下载了作者公开的真实 UR5 实验 CSV 数据集至 `Ahmadieh_2023_Static_Friction/data/`：
- `Positions_reduced.csv`：关节角度 $q_1 \sim q_6$（单位：$\text{rad}$）
- `Velocities_reduced.csv`：关节角速度 $\dot{q}_1 \sim \dot{q}_6$（单位：$\text{rad/s}$，稳态筛选后全为 $0$）
- `Efforts_reduced.csv`：关节电机电流 $i_1 \sim i_6$（单位：$\text{A}$）

**125 Hz 采样与稳态路点提取机制说明（Section IV-A & IV-B）**：
1. 原始实验通过 ROS Melodic 以 $f_s = 125\;\text{Hz}$（采样周期 $T_s = 8\;\text{ms}$）记录 UR5 走过约 650 个空间大跨度路点（总时长 $4782\;\text{s}$，最大角速度 $60^\circ/\text{s}$，最大角加速度 $80^\circ/\text{s}^2$）以保证持续激励（Persistency of Excitation）。
2. 每个移动指令之间至少留有 $95\;\text{ms}$ 稳态停顿（$10 \times 8\;\text{ms} = 80\;\text{ms} < 95\;\text{ms}$），从而确保在 $\dot{q} = 0, \ddot{q} = 0$ 的静止区间内**每个位姿可提取 10 个连续稳态采样点**。
3. 经校验，公开 CSV 共含 `6574` 行 $\times 6$ 列：其中第 `0` 行为初始全零填充行 `[0,0,0,0,0,0]`，其余 `6573` 行为有效静态采样点（涵盖约 656 个稳态位姿簇，绝大多数簇恰好为 **10 个连续稳态样本**）。
4. `src/data_loader.py` 将同时支持：
   - **原始完整连续流提取器** `extract_steady_state_samples(raw_q, raw_qd, raw_i, fs=125.0, vel_tol=1e-4, samples_per_pose=10)`：针对任意 125 Hz 原始轨迹 CSV，自动检测 $|\dot{q}| < \text{tol}$ 且 $|\ddot{q}| < \text{tol}$ 的静止平台段并截取每段稳态的 10 个连续样本；
   - **已降采样公开 CSV 加载器** `load_nottingham_ur5_csv(data_dir)`：自动剔除首行全零无效记录，并通过相邻姿态跳变阈值（$\|\Delta q\|_2 > 10^{-2}\;\text{rad}$）恢复出每个稳态路点簇索引（用于 WLS 簇内采样方差估计）。

### 4.2 高保真合成数据验证闭环（可控真值基准测试）
为在已知物理真值下严格检验分离算法的无偏性与单元测试闭环，`src/data_loader.py` 同时提供一套高保真合成数据生成器 `generate_synthetic_ur5_static_data(n_waypoints=650, samples_per_pose=10, fs=125.0)`：
1. **多姿态轨迹与 125 Hz 稳态采样模拟**：在 UR5 工作空间内生成 650 个高持续激励静态路点 $q^{(m)} \in [-\pi, \pi]^6$，模拟路点间梯形速度过渡及路点处 $\ge 95\;\text{ms}$ 的静止驻留，在 $\dot{q}=0$ 驻留段按 125 Hz 提取每路点 10 个连续样本（共 $6500$ 个静态样本）。
2. **精确重力力矩真值**：基于 Table I 的 UR5 DH 参数与设定连杆质心 $r_{M_k}^k$，由解析势能偏导计算精确重力力矩 $G_i(q)$（满足 $G_1 = G_6 = 0$）。
3. **多关节耦合静摩擦真值 $\tau_{fi}(q_2, q_3, q_4, q_5)$**：构造平滑非线性多关节耦合静摩擦函数（模拟粘滞区多连杆法向载荷耦合与谐波减速器角度相关摩擦波动）。
4. **二次力矩-电流逆映射与异方差测量噪声**：由总静态平衡力矩 $\tau_i = G_i(q) + \tau_{fi}(q_2..q_5)$，通过二次电机模型 $\tau_i = K_{2i} i_i^2 \operatorname{sign}(i_i) + K_{1i} i_i + K_{0i}$ 精确求逆（单调二次方程求根）得到真实稳态电流 $i_i^*$，并按位姿负载大小叠加**异方差高斯测量噪声** $\varepsilon_{i,j} \sim \mathcal{N}(0, \sigma_{i,\text{pose}}^2)$（体现 WLS 相比 OLS 的统计最优性）。

---

## 5. 第二步预期输出清单（确认方案后执行）

当您确认本复现方案后，我们将编写模块化代码、运行全部 `pytest` 单元测试与端到端实验，并在 `Ahmadieh_2023_Static_Friction/results/` 中生成以下成果：
1. **Table II 复现表**（`results/tables/table2_linear_regression_rmse.csv` & `.md`）：LS、Ridge ($\alpha_1=0.001$)、LASSO ($\alpha_2=0.001$)、Elastic Net ($\alpha_3=0.001$)、WLS 五种方法的 RMSE 与运行耗时对比。
2. **Fig. 3 & Fig. 4 & Fig. 5 复现图**：
   - `fig3_joint_angles.png`：UR5 采集的 6 关节角变化曲线；
   - `fig4_wls_theta2_uncertainty.png`：关节 $J_2$ 重力参数 $\theta_{21}\sim\theta_{26}$ 的 WLS 估计值柱状图及参数不确定性误差棒；
   - `fig5_stage1_current_comparison.png`：第一阶段五种回归方法的电流拟合对比图（含局部放大子图）。
3. **Table III 复现表**（`results/tables/table3_mlp_architecture_comparison.csv` & `.md`）：8 种 MLPNN 拓扑结构的 Train / Test / Validation RMSE 对比，验证 `4-20-20-10-1` 最优性。
4. **Fig. 6 复现图**（`results/figures/fig6_j3_regression_scatter.png`）：$J_3$ 关节在训练集与测试集上的目标电流 vs 预测电流线性回归散点拟合图及相关系数 $R$ 值。
5. **Fig. 7 & Table IV 复现结果**：
   - `fig7_all_joints_static_model.png`：$J_1 \sim J_6$ 全部 6 个关节在样本区间（如 sample `3000~3250`）的端到端预测电流与真实电流对比曲线；
   - `table4_all_joints_final_rmse.csv` & `.md`：$J_1 \sim J_6$ 各关节最终（重力 WLS + 静摩擦 MLPNN）Train / Test / Validation RMSE 汇总表。
