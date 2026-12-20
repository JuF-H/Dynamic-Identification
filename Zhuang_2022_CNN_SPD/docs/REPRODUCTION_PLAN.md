# 《A convolution neural network based semi-parametric dynamic model for industrial robot》(Zhuang et al., 2022) 复现方案

> **论文信息**：Chungang Zhuang, Yihui Yao, Yichao Shen, Zhenhua Xiong. *A convolution neural network based semi-parametric dynamic model for industrial robot*. Proc IMechE Part C: J Mechanical Engineering Science, 2022, Vol. 236(7): 3683–3700. DOI: `10.1177/09544062211039875`
>
> **论文归档路径**：`Zhuang_2022_CNN_SPD/docs/Zhuang_2022_CNN_SPD.pdf`

---

## 一、 运行环境验证与工程目录架构

### 1.1 Python 运行环境与依赖替代说明

严格遵循环境规范，所有脚本与测试仅在现有 **`py311` Conda 环境**（`D:\Softwares\anaconda3\envs\py311\python.exe`）下运行，绝不修改或触碰任何其他 Conda 环境。经只读检测，`py311` 环境已具备复现所需的全部核心科学计算与深度学习依赖：

| 依赖库 | `py311` 已安装版本 | 用途说明 |
| :--- | :--- | :--- |
| `Python` | `3.11.17` | 核心运行环境 |
| `numpy` | `2.4.6` | 矩阵运算、滑动窗口向量化构造 |
| `scipy` | `1.17.1` | 3 阶 Butterworth 零相位低通滤波（`filtfilt`）、QR/SVD 分解、轨迹优化 |
| `cvxpy` | `1.9.4` | **等价替代 `PyLMI-SDP`**：调用内置 `CLARABEL`（主求解器）与 `SCS`（备选求解器）求解物理可行性 LMI-SDP 问题 |
| `torch` | `2.15.0+cpu` | `CNNSPD` / `CNNSPDa` / `CNNSPDf` 及 `MLP` 网络训练与推理 |
| `scikit-learn` | `1.9.1` | `GPR`（高斯过程回归）、`SVMR`（支持向量回归）、特征标准化（`StandardScaler`） |
| `matplotlib` | `3.11.2` | 复现论文 Fig. 6、Fig. 8、Fig. 10 等科研对比图表 |
| `pandas` | `3.1.2` | 外部/合成 CSV 数据读写与 Table 3 / Table 4 / Table 5 结果汇总导出 |
| `pytest` | `9.2.0` | 核心算法模块单元测试 |

### 1.2 模块化工程目录结构

所有文件统一收敛在顶层专用目录 `Zhuang_2022_CNN_SPD/` 内，按职责严格分层：

```text
Zhuang_2022_CNN_SPD/
├── docs/
│   ├── Zhuang_2022_CNN_SPD.pdf          # 原文 PDF 归档副本
│   └── REPRODUCTION_PLAN.md             # 本复现方案与公式对齐文档
├── src/
│   ├── __init__.py
│   ├── kinematics.py                    # Table 1 标准 DH 参数、正运动学、几何雅可比 J(q) 及导数 J_dot
│   ├── rbd_regressor.py                 # 6 轴牛顿-欧拉逆动力学、72 维全参数回归矩阵 Y、QR/SVD 最小基参数约简 Y_tilde
│   ├── lmi_sdp.py                       # Eqs. 13-18 物理可行性 LMI-SDP 求解器（基于 cvxpy CLARABEL/SCS + 薄 QR 无损压缩）
│   ├── trajectory.py                    # Eqs. 9-10 五阶傅里叶激励轨迹优化、Fig. 3 五段变速拼接轨迹、笛卡尔 Z 向负载轨迹
│   ├── preprocessing.py                 # 1 ms 采样、3 阶 5 Hz Butterworth 低通滤波、一阶差分角加速度、步长 1 前补零滑动窗口构造器
│   ├── cnn_models.py                    # PyTorch CNNSPD (10×3×1, Fig. 1)、CNNSPDa (10×2×1, Fig. 7) 网络定义与训练推理封装
│   ├── baselines.py                     # 1×3 -> 1×1 点对点半参数基线补偿器：GPR、SVMR、MLP
│   ├── payload_estimator.py             # Eqs. 25-27 虚拟力传感器与末端负载质量估计器
│   ├── synthetic_plant.py               # 外部 CSV 加载器 + 高保真 6 轴工业机器人合成动力学闭环（含 Stribeck/载荷耦合摩擦、谐波脉动与电流噪声）
│   └── visualization.py                 # 统一评估指标（RMSE）计算与论文对齐图表绘制函数
├── scripts/
│   ├── step1_generate_or_load_data.py   # 优先检测并加载外部 1 kHz CSV；若无则生成完整高保真合成基准数据集
│   ├── step2_identify_rbd.py            # 执行滤波预处理、最小基参数提取与 LMI-SDP 物理一致性参数辨识
│   ├── step3_train_ablation.py          # 训练并评估 RBDPD、CNNSPD、CNNSPDa、CNNSPDf（输出 Table 3 与 Fig. 6）
│   ├── step4_eval_speeds_and_baselines.py # 低/中/高速泛化评估与中速 GPR/SVMR/MLP 半参数基线对比（输出 Table 4 与 Fig. 8）
│   ├── step5_eval_payload.py            # 0.568 kg / 1.581 kg × {15s, 30s, 60s} 负载质量辨识验证（输出 Table 5 与 Fig. 10）
│   └── run_all.py                       # 一键端到端复现入口（支持 --full 完整规模与 --fast 快速调试模式）
├── data/                                # 存放外部真实实验 CSV 或合成基准数据库
├── results/                             # 输出 CSV/Markdown 对比表（Table 3/4/5）及高分辨率图表（Fig. 6/8/10）
└── tests/
    ├── test_kinematics_and_rbd.py       # 验证正运动学/雅可比数值一致性、最小基参数约简重构精度与 LMI-SDP 正定性
    ├── test_preprocessing_windows.py    # 验证 5 Hz Butterworth 滤波、10×3×1 / 10×2×1 步长 1 前补零逻辑与窗口残差均值
    ├── test_cnn_architectures.py        # 逐层验证 CNNSPD 与 CNNSPDa 卷积核与特征图维度变换
    └── test_payload_and_pipeline.py     # 验证半参数前向预测融合接口与虚拟力传感器负载质量解算精度
```

---

## 二、 上游 RBD 参数化动力学模型（$\text{RBD}_{\text{PD}}$）

### 2.1 6 轴工业机器人 DH 运动学模型（Table 1 & Fig. 5）

根据论文 **Table 1** 参数与 **Figure 5** 坐标系几何关系校验（基座 $Z_0$ 竖直向上；关节 1 沿 $Z_0$ 抬升 $d_1=379.50\text{ mm}$、沿 $X_1$ 偏置 $a_1=29.90\text{ mm}$ 后绕 $X_1$ 旋转 $\alpha_1=90^\circ$ 使 $Z_1$ 水平；大臂 $a_2=270.60\text{ mm}$ 含初始偏置 $\theta_{20}=90^\circ$；肘部偏置 $a_3=69.27\text{ mm}$、$\alpha_3=90^\circ$；小臂 $d_4=323.30\text{ mm}$ 汇聚于球腕中心；法兰距 $d_6=130.64\text{ mm}$；水平最大伸展半径 $a_1 + a_2 + \sqrt{a_3^2 + d_4^2} \approx 631.1\text{ mm}$，与 Table 2 标称工作半径 $630\text{ mm}$ 完全一致），该机器人采用 **标准 Denavit-Hartenberg（Standard DH, SDH）** 约定：

| 关节 $i$ | $\alpha_i\ (^\circ)$ | $a_i\ (\text{mm})$ | $d_i\ (\text{mm})$ | 初始偏置 $\theta_{i0}\ (^\circ)$ |
| :---: | :---: | :---: | :---: | :---: |
| 1 | $90$ | $29.90$ | $379.50$ | $0$ |
| 2 | $0$ | $270.60$ | $0$ | $90$ |
| 3 | $90$ | $69.27$ | $0$ | $0$ |
| 4 | $-90$ | $0$ | $323.30$ | $0$ |
| 5 | $90$ | $0$ | $0$ | $0$ |
| 6 | $0$ | $0$ | $130.64$ | $0$ |

相邻连杆齐次变换矩阵为（长度在动力学计算中统一转换为国际单位 $\text{m}$）：
$${}^{i-1}T_i(q_i) = \operatorname{Rot}_z(q_i + \theta_{i0})\operatorname{Trans}_z(d_i)\operatorname{Trans}_x(a_i)\operatorname{Rot}_x(\alpha_i)$$

设基坐标系下第 $i-1$ 坐标系原点位置为 $\mathbf{p}_{i-1}$、$Z$ 轴单位向量为 $\mathbf{z}_{i-1}$（其中 $\mathbf{p}_0 = \mathbf{0}, \mathbf{z}_0 = [0, 0, 1]^T$），末端工具中心点（TCP，即 $O_6$）位置为 $\mathbf{p}_6(q)$，则基坐标系下的 $6 \times 6$ 几何雅可比矩阵 $J(q)$ 第 $i$ 列为：
$$J_i(q) = \begin{bmatrix} \mathbf{z}_{i-1} \times (\mathbf{p}_6 - \mathbf{p}_{i-1}) \\ \mathbf{z}_{i-1} \end{bmatrix} \in \mathbb{R}^6, \quad i = 1, \dots, 6$$

### 2.2 刚体动力学线性回归与最小基参数约简（Eqs. 1–8）

1. **动力学方程与库仑-粘滞摩擦（Eqs. 1–3）**：
   $$M(q)\ddot{q} + C(q, \dot{q})\dot{q} + G(q) + F(\dot{q}) = \tau = R\tau_m$$
   其中各关节摩擦采用经典库仑 + 粘滞线性参数化模型（Eq. 2）：
   $$F_i(\dot{q}_i) = k_{i1}\operatorname{sgn}(\dot{q}_i) + k_{i2}\dot{q}_i \triangleq f_{ci}\operatorname{sgn}(\dot{q}_i) + f_{vi}\dot{q}_i$$
   （论文忽略较小的电机转子附加转动惯量，将其等效吸收至连杆基参数中）。

2. **全参数标准线性回归形式（Eqs. 4–8）**：
   对每个连杆 $i \in \{1, \dots, 6\}$，相对于连杆固连坐标系 $O_i$ 定义 10 个标准重心动力学参数（第一质量矩 $\mathbf{l}_i = m_i \mathbf{r}_{Ci} = [m_i l_{Cix}, m_i l_{Ciy}, m_i l_{Ciz}]^T$ 及关于 $O_i$ 原点的惯性张量 $L_i \triangleq \hat{I}_i = I_{Ci} + m_i S(\mathbf{r}_{Ci})^T S(\mathbf{r}_{Ci})$）与 2 个摩擦参数：
   $$\delta_{im} = \left[m_i,\; l_{i,x},\; l_{i,y},\; l_{i,z},\; L_{i,xx},\; L_{i,xy},\; L_{i,xz},\; L_{i,yy},\; L_{i,yz},\; L_{i,zz}\right]^T \in \mathbb{R}^{10}$$
   $$\delta_{if} = \left[f_{ci},\; f_{vi}\right]^T = \left[k_{i1},\; k_{i2}\right]^T \in \mathbb{R}^2$$
   拼接 6 个关节共得到 $12 \times 6 = 72$ 维全标准参数向量 $\delta = [\delta_1^T, \dots, \delta_6^T]^T \in \mathbb{R}^{72}$，满足 $\tau = Y(q, \dot{q}, \ddot{q})\delta$，其中 $Y(q, \dot{q}, \ddot{q}) \in \mathbb{R}^{6 \times 72}$ 通过对单位基向量调用递推牛顿-欧拉逆动力学算子精确构造（无需易出错的手工符号展开，且计算精确快速）。

3. **最小基参数约简（Gautier 数值 QR 分解法）**：
   由于串联机械臂基座固定且存在共线/正交轴几何约束，全回归矩阵 $Y$ 列秩亏。通过在工作空间随机采样足够多组广义状态 $(q^{(s)}, \dot{q}^{(s)}, \ddot{q}^{(s)})$ 构造高维观测阵 $\mathbf{W} \in \mathbb{R}^{6S \times 72}$，执行列主元 QR 分解 $\mathbf{W} P = Q R$：
   - 设数值满秩维数为 $n_b = \operatorname{rank}(\mathbf{W})$（对于该 6 轴构型：36 个独立刚体基惯性参数 + 12 个独立关节摩擦参数，共 $n_b = 48$），将列置换后的上三角阵划分为 $R = \begin{bmatrix} R_1 & R_2 \\ \mathbf{0} & \mathbf{0} \end{bmatrix}$，其中 $R_1 \in \mathbb{R}^{n_b \times n_b}$ 非奇异；
   - 定义重组映射矩阵 $\beta = R_1^{-1} R_2 \in \mathbb{R}^{n_b \times (72 - n_b)}$ 及基参数投影矩阵 $K_b = \begin{bmatrix} I_{n_b} & \beta \end{bmatrix} P^T \in \mathbb{R}^{n_b \times 72}$；
   - 得到列满秩的**最小基参数回归矩阵** $\tilde{Y}(q, \dot{q}, \ddot{q}) \in \mathbb{R}^{6 \times n_b}$（取 $Y P$ 的前 $n_b$ 列）与**最小基参数向量** $\tilde{\pi} \in \mathbb{R}^{n_b}$：
     $$\tilde{\pi} = K_b \delta, \qquad \tau_{\text{RBD}} = \tilde{Y}(q, \dot{q}, \ddot{q})\tilde{\pi}$$

### 2.3 信号预处理流程（p. 3690 & Fig. 2）

严格对齐论文实验设置：
1. **采样周期**：$\Delta t = 1\text{ ms}$（采样率 $f_s = 1000\text{ Hz}$）。
2. **低通滤波**：所有来自电机编码器的原始位置 $q_{\text{raw}}$、角速度 $\dot{q}_{\text{raw}}$ 以及由电机电流换算的实际关节力矩 $\tau_{\text{act, raw}}$，均通过 **3 阶 Butterworth 低通滤波器（截止频率 $f_c = 5\text{ Hz}$）**。实现时采用 `scipy.signal.butter(N=3, Wn=5.0, btype='low', fs=1000.0)` 配合零相位双向滤波 `filtfilt`，消除运动状态与力矩之间的相位延迟。
3. **角加速度数值求导**：编码器不直接输出角加速度，按论文 p. 3690 规定（*"the angular acceleration is obtained by the first-order numerical differentiation of angular velocity"*），对滤波后的角速度 $\dot{q}$ 进行一阶数值差分求导：
   $$\ddot{q}(t_k) = \frac{\dot{q}(t_k) - \dot{q}(t_{k-1})}{\Delta t} \quad (k \ge 2), \qquad \ddot{q}(t_1) = \frac{\dot{q}(t_2) - \dot{q}(t_1)}{\Delta t}$$

### 2.4 LMI-SDP 物理可行性约束求解（Eqs. 13–18）

传统最小二乘解 $\tilde{\pi}_{\text{LS}} = \tilde{\boldsymbol{Y}}^\dagger \boldsymbol{\tau}$ 容易出现负质量或非正定惯性张量。按论文 Eqs. (13)–(18)（引自 Sousa & Cortesão, 2014），物理可行性辨识转化为如下线性矩阵不等式-半定规划（LMI-SDP）问题：

$$\begin{aligned}
\min_{u,\; \tilde{\pi} \in \mathbb{R}^{n_b},\; \delta \in \mathbb{R}^{72}} \quad & u \\
\text{s.t.} \quad & F(u, \tilde{\pi}, \delta) = \begin{bmatrix} Q(u, \tilde{\pi}) & \mathbf{0} \\ \mathbf{0} & D(\delta) \end{bmatrix} \succeq 0, \qquad \tilde{\pi} = K_b \delta
\end{aligned}$$

其中各子块精确定义为：
1. **残差平方和 Schur 补矩阵 $Q(u, \tilde{\pi})$（Eq. 14 及薄 QR 无损压缩）**：
   原文形式为：
   $$Q(u, \tilde{\pi}) = \begin{bmatrix} u & (\boldsymbol{\tau} - \tilde{\boldsymbol{Y}}\tilde{\pi})^T \\ \boldsymbol{\tau} - \tilde{\boldsymbol{Y}}\tilde{\pi} & E \end{bmatrix} \succeq 0 \iff u \ge \|\boldsymbol{\tau} - \tilde{\boldsymbol{Y}}\tilde{\pi}\|_2^2$$
   当采样点数 $M = 10,000$（$6M = 60,000$）时，直接构造 $60,001 \times 60,001$ 的半定矩阵在内存中不可行。利用 Sousa `PyLMI-SDP` 的标准正交不变性质，先对堆叠回归矩阵 $\tilde{\boldsymbol{Y}} \in \mathbb{R}^{6M \times n_b}$ 做薄 QR 分解 $\tilde{\boldsymbol{Y}} = Q_{\tilde{Y}} R_{\tilde{Y}}$（$Q_{\tilde{Y}} \in \mathbb{R}^{6M \times n_b}, R_{\tilde{Y}} \in \mathbb{R}^{n_b \times n_b}$），令 $\boldsymbol{\tau}_1 = Q_{\tilde{Y}}^T \boldsymbol{\tau} \in \mathbb{R}^{n_b}$ 及常数残差项 $c_{\perp} = \|\boldsymbol{\tau} - Q_{\tilde{Y}}\boldsymbol{\tau}_1\|_2^2$，则原不等式在数学上**严格等价（零近似误差）**于 $(n_b + 1) \times (n_b + 1)$（仅 $49 \times 49$）维 LMI：
   $$\tilde{Q}(u, \tilde{\pi}) = \begin{bmatrix} u - c_{\perp} & (\boldsymbol{\tau}_1 - R_{\tilde{Y}}\tilde{\pi})^T \\ \boldsymbol{\tau}_1 - R_{\tilde{Y}}\tilde{\pi} & I_{n_b} \end{bmatrix} \succeq 0$$
2. **连杆空间惯性与摩擦正定约束块 $D(\delta)$（Eqs. 15–16）**：
   $$D(\delta) = \operatorname{diag}\big(D_1(\delta_1), \dots, D_6(\delta_6),\; f_{v1} - \epsilon_f,\; f_{c1} - \epsilon_f, \dots, f_{v6} - \epsilon_f,\; f_{c6} - \epsilon_f\big) \succeq 0$$
   其中第 $i$ 连杆的 $6 \times 6$ 空间惯性矩阵约束为（Eq. 16）：
   $$D_i(\delta_i) = \begin{bmatrix}
   L_{i,xx} & L_{i,xy} & L_{i,xz} & 0 & -l_{i,z} & l_{i,y} \\
   L_{i,xy} & L_{i,yy} & L_{i,yz} & l_{i,z} & 0 & -l_{i,x} \\
   L_{i,xz} & L_{i,yz} & L_{i,zz} & -l_{i,y} & l_{i,x} & 0 \\
   0 & l_{i,z} & -l_{i,y} & m_i & 0 & 0 \\
   -l_{i,z} & 0 & l_{i,x} & 0 & m_i & 0 \\
   l_{i,y} & -l_{i,x} & 0 & 0 & 0 & m_i
   \end{bmatrix} - \epsilon_i I_6 \succeq 0$$
   由 Schur 补引理可知，$D_i(\delta_i) \succeq 0$ 严格保证了连杆质量 $m_i \ge \epsilon_i > 0$ 且质心处惯性张量 $I_{Ci} = L_i - \frac{1}{m_i}S(\mathbf{l}_i)^T S(\mathbf{l}_i) \succ 0$（$\epsilon_i, \epsilon_f$ 取 $10^{-4}$ 量级正小常数）。在 `cvxpy` 中调用 `CLARABEL`（失败时自动回退 `SCS`）即可在亚秒级时间内求得全局最优物理一致基参数 $\tilde{\pi}^*$。

### 2.5 5 阶傅里叶级数激励轨迹与五段变速训练集生成（Eqs. 9–10 & Fig. 3）

1. **RBD 辨识激励轨迹（Eqs. 9–10）**：
   每个关节 $i \in \{1, \dots, 6\}$ 采用基频 $\omega = 0.2\pi\text{ rad/s}$（周期 $T = 10\text{ s}$）的 5 阶傅里叶级数：
   $$q_i(t) = \sum_{k=1}^{5} a_{ik}\sin(k\omega t) + \sum_{k=1}^{5} b_{ik}\cos(k\omega t) + q_{i0}$$
   为满足平滑启停边界约束 $\dot{q}_i(0) = \ddot{q}_i(0) = 0$（同时因周期性自动满足 $\dot{q}_i(T) = \ddot{q}_i(T) = 0$ 且 $q_i(0)=q_i(T)$），利用线性代数关系解析消元第 5 阶系数：
   $$a_{i5} = -\frac{1}{5}\sum_{k=1}^{4} k a_{ik}, \qquad b_{i5} = -\frac{1}{25}\sum_{k=1}^{4} k^2 b_{ik}$$
   从而在精确满足边界零速度/零加速度的前提下，在关节位置、速度（$\le 1.0\text{ rad/s}$）、加速度及可达工作空间约束内最小化回归矩阵条件数 $\operatorname{cond}(\tilde{\boldsymbol{Y}})$。

2. **CNN 五段由快到慢连续拼接轨迹（p. 3688 Step 1–3 & Fig. 3）**：
   - **Step 1**：求得另一组不同于 RBD 辨识轨迹的局部最优 5 阶傅里叶基准轨迹 $f_i(t)$；
   - **Step 2**：依次将 $f_i(t)$、$f_i(t/2)$、$f_i(t/3)$、$f_i(t/4)$、$f_i(t/5)$ 首尾顺次拼接为连续长轨迹 $F_i(t)$（得益于每个子段首尾处位置相等且 $\dot{q}=\ddot{q}=0$，拼接点处位置、速度、加速度均连续无冲击！）：
     - 各子段时长比例为 $1 : 2 : 3 : 4 : 5$（总时长 $15 T_{\text{base}}$），角速度覆盖从快（峰值 $\approx 1\text{ rad/s}$）到慢（峰值 $\approx 0.2\text{ rad/s}$）的宽广区间；
     - 完整模式下总采样点数对齐论文 $N = 208,000$（$208\text{ s}$，$1\text{ kHz}$，为 $10$ 的整数倍），快速验证模式下支持按比例缩减采样时长以实现分钟级全流程调试。

---

## 三、 下游 CNN 非参数误差补偿器与半参数融合

### 3.1 半参数融合框架与滑动窗口样本构造（Eqs. 19–23, Fig. 2 & Fig. 4）

半参数总预测力矩为参数化 RBD 先验预测与非参数 CNN 误差补偿之和（Eq. 19）：
$$\tau = \tau_{\text{RBD}} + \tau_{\text{CNN}}, \qquad \text{残差定义：} e = \tau_{\text{act}} - \tau_{\text{RBD}}$$

对 **每个关节 $i \in \{1, \dots, 6\}$ 独立训练一个专属 CNN 模型**，输入输出样本按如下规则严格构造：
1. **带角加速度标准版（$\text{CNN}_{\text{SPD}}$，对应 Fig. 2）**：
   - 原始滤波后单关节状态矩阵 $D_{\text{in}} \in \mathbb{R}^{N \times 3}$，第 $t$ 行为 $[q_t, \dot{q}_t, \ddot{q}_t]$；单关节残差向量 $D_{\text{out}} = [e_1, \dots, e_N]^T \in \mathbb{R}^{N \times 1}$。
   - **前部补零与步长 1 滑动窗口**：在序列起始前补 $9$ 行零向量 $\mathbf{0}_{9 \times 3}$，以 **步长（stride）= 1** 滑动提取 $N$ 个尺寸为 $10 \times 3 \times 1$（PyTorch 张量形状 `(N, 1, 10, 3)`）的连续采样窗口：
     - $t = 1$：前 $9$ 行为 $[0, 0, 0]$，第 $10$ 行为 $[q_1, \dot{q}_1, \ddot{q}_1]$；
     - $t = 2$：前 $8$ 行为 $[0, 0, 0]$，后 $2$ 行为 $[q_1, \dot{q}_1, \ddot{q}_1], [q_2, \dot{q}_2, \ddot{q}_2]$；
     - $t \ge 10$：包含连续 10 个时刻 $[t-9, \dots, t]$ 的状态矩阵。
   - **输出目标**：对应窗口的力矩残差均值（前部同样对应补零对齐，对于 $t \ge 10$ 即 $\bar{e}_t = \frac{1}{10}\sum_{k=t-9}^{t} e_k$，有效抑制电机电流高频振荡噪声）。
2. **无角加速度版（$\text{CNN}_{\text{SPDa}}$，对应 Fig. 7）**：
   - 剔除角加速度列 $\ddot{q}$，仅保留 $[q_t, \dot{q}_t]$，前部补 $9$ 行 $[0, 0]$，以步长 $1$ 构造 $N$ 个尺寸为 $10 \times 2 \times 1$（PyTorch 张量形状 `(N, 1, 10, 2)`）的输入窗口，输出目标仍为窗口残差均值 $\bar{e}_t$。
3. **特征归一化细节**：
   - 由于 $q\ (\text{rad})$、$\dot{q}\ (\text{rad/s})$、$\ddot{q}\ (\text{rad/s}^2)$ 量纲存在差异，在生成滑动窗口前（仅对非补零有效区域或仅基于训练集统计量）对各通道特征进行零均值单位方差标准化（前部补零保持 `0` 填充以严格满足单元测试对补零矩阵的检验，或在模型内部首层前集成固定统计量的线性缩放层，确保外部输入直接传入原始物理量 `10×3×1` / `10×2×1` 张量即可端到端前向推理）。

### 3.2 网络拓扑结构与维度变换对齐（Fig. 1 & Fig. 7）

#### （1）$\text{CNN}_{\text{SPD}}$ 网络结构（含角加速度，精确对齐论文 Fig. 1 与正文 p. 3687–3688）

| 层序号 | 层类型与参数配置（PyTorch `(C, H, W)` 视角） | 输入张量维度 `(C, H, W)` | 论文标注维度 `(H × W × C)` |
| :---: | :--- | :---: | :---: |
| Input | 单通道滑动窗口输入 | `(1, 10, 3)` | `10 × 3 × 1` |
| Conv1 | `Conv2d(1, 20, kernel_size=(3, 2), stride=1, padding=0)` + `ReLU` + `BatchNorm2d(20)` | `(1, 10, 3)` $\to$ `(20, 8, 2)` | `8 × 2 × 20` |
| Conv2 | `Conv2d(20, 30, kernel_size=(4, 1), stride=1, padding=0)` + `ReLU` + `BatchNorm2d(30)` | `(20, 8, 2)` $\to$ `(30, 5, 2)` | `5 × 2 × 30` |
| Conv3 | `Conv2d(30, 40, kernel_size=(5, 2), stride=1, padding=0)` + `ReLU` + `BatchNorm2d(40)` | `(30, 5, 2)` $\to$ `(40, 1, 1)` | `1 × 1 × 40` |
| Flatten | 展平转置（Transposition） | `(40, 1, 1)` $\to$ `(40,)` | `40` |
| FC1 | `Linear(40, 5)` + `ReLU` | `(40,)` $\to$ `(5,)` | `5` 神经元 |
| FC2 | `Linear(5, 10)` + `ReLU` | `(5,)` $\to$ `(10,)` | `10` 神经元 |
| Dropout | `Dropout(p=0.3)`（位于 FC2 与 FC3 之间） | `(10,)` $\to$ `(10,)` | `dropout rate = 0.3` |
| FC3 | `Linear(10, 1)`（线性输出，无激活截断） | `(10,)` $\to$ `(1,)` | `1 × 1 × 1` 残差输出 |

#### （2）$\text{CNN}_{\text{SPDa}}$ 网络结构（无角加速度，精确对齐论文 Fig. 7 特征图维度变换）

根据论文 **Figure 7** 标注的特征图尺寸链 `10×2×1 → 6×2×20 → 4×2×30 → 1×1×40`，无填充步长 1 卷积核尺寸唯一确定为：
- **Conv1**：`Conv2d(1, 20, kernel_size=(5, 1))` + `ReLU` + `BatchNorm2d(20)`，使 `(1, 10, 2) -> (20, 6, 2)`（即 `6 × 2 × 20`）；
- **Conv2**：`Conv2d(20, 30, kernel_size=(3, 1))` + `ReLU` + `BatchNorm2d(30)`，使 `(20, 6, 2) -> (30, 4, 2)`（即 `4 × 2 × 30`）；
- **Conv3**：`Conv2d(30, 40, kernel_size=(4, 2))` + `ReLU` + `BatchNorm2d(40)`，使 `(30, 4, 2) -> (40, 1, 1)`（即 `1 × 1 × 40`）；
- **展平与全连接部分**：与 $\text{CNN}_{\text{SPD}}$ 完全一致（`40 -> Linear(40,5)+ReLU -> Linear(5,10)+ReLU -> Dropout(0.3) -> Linear(10,1)`）。

#### （3）训练超参数设置

- **优化器**：`Adam`，初始学习率 `lr = 0.005`（对齐论文 p. 3690）；
- **损失函数**：均方误差 `MSELoss`；
- **训练轮数（Epochs）**：严格 `< 200`（标准模式默认 `100` epochs，契合论文 Fig. 12–13 基于频率原则的分析——避免过长轮数拟合高频电流毛刺从而损害泛化稳定性；快速验证模式 `--fast` 支持 `25–40` epochs 快速收敛）；
- **批大小（Batch Size）**：完整数据集（208,000 点）下取 `512`（兼顾 CPU 训练吞吐率与 BatchNorm 统计稳定性），小规模快速模式下取 `128` 或 `256`。

### 3.3 消融变体与半参数基线对比方案

1. **四种核心动力学/消融模式（对应 Table 3）**：
   - **`RBDPD`**：纯上游参数化模型预测 $\tau = \tilde{Y}(q, \dot{q}, \ddot{q})\tilde{\pi}^*$（含线性库仑 + 粘滞摩擦）；
   - **`CNNSPD`**：完整半参数模型，输入 $10 \times 3 \times 1$ 的 $[q, \dot{q}, \ddot{q}]$，补偿残差 $e = \tau_{\text{act}} - \tau_{\text{RBD}}$；
   - **`CNNSPDa`**：无角加速度半参数模型，输入 $10 \times 2 \times 1$ 的 $[q, \dot{q}]$，补偿残差 $e = \tau_{\text{act}} - \tau_{\text{RBD}}$；
   - **`CNNSPDf`**：从上游 RBD 模型中移除摩擦项 $F(\dot{q})$（即仅保留刚体惯性/科氏/重力力矩 $\tau_{\text{RBD, inertial}} = \tau_{\text{RBD}} - F(\dot{q})$），按 Eq. (24) 令 CNN 学习包含摩擦在内的复合目标：
     $$\tilde{e} = \tau_{\text{act}} - \tau_{\text{RBD}} + F(\dot{q})$$
     预测总力矩为 $\tau_{\text{CNNSPDf}} = (\tau_{\text{RBD}} - F(\dot{q})) + \tau_{\text{CNN, f}}$。复现论文核心结论：由于工业机器人低中速下摩擦占比大且在速度过零处具有强不连续跳变，轻量级 CNN 同时拟合大跨度不连续摩擦与动态误差会导致欠拟合，其 RMSE 反而劣于 `RBDPD`。

2. **三种其他监督学习半参数基线（对应中速工况 Fig. 8 与 p. 3694 讨论）**：
   严格按照论文 p. 3694 所述，三种基线均采用 **`1 × 3 → 1 × 1` 单时刻点对点映射**（即输入当前时刻单点 $[q_t, \dot{q}_t, \ddot{q}_t]$，预测当前时刻单点残差 $e_t = \tau_{\text{act}, t} - \tau_{\text{RBD}, t}$，总力矩为 $\tau_{\text{RBD}, t} + \hat{e}_t$）：
   - **`GPR` 半参数模型**：基于 `GaussianProcessRegressor`（RBF + WhiteKernel）。由于精确 GPR 复杂度为 $\mathcal{O}(M^3)$，在大规模训练集上遵循论文引言提及的局部/代表点稀疏采样策略（按关节速度与位置分层均匀抽取 $2500$ 个代表样本点拟合）；
   - **`SVMR` 半参数模型**：基于 `SVR(kernel='rbf', C=10.0, epsilon=0.05)`（大规模数据下抽取 $10,000$ 个均匀覆盖样本点训练）；
   - **`MLP` 半参数模型**：PyTorch 前馈多层感知机（输入 `3` $\to$ 隐藏层 `32 -> 16` + ReLU $\to$ 输出 `1`，Adam 训练），并用于验证单点输入在速度过零/噪声梯度较大区域易受输入输出噪声干扰的问题。

---

## 四、 工程应用验证：末端负载质量辨识（Eqs. 25–27）

### 4.1 虚拟力传感器与负载质量估计公式

当机器人末端携带未知质量为 $m$ 的负载在笛卡尔空间运动时，设实际测量的关节力矩为 $\tau_J \in \mathbb{R}^6$，空载动力学模型（`RBDPD` 或 `CNNSPD`）计算的标称关节力矩为 $\tau \in \mathbb{R}^6$。

1. **末端等效六维广义力估计（Eq. 25）**：
   $$[F_x,\; F_y,\; F_z,\; \tau_x,\; \tau_y,\; \tau_z]^T = \big(J(q)^T\big)^{\dagger} (\tau_J - \tau)$$
   为防止轨迹经过腕部近奇异区域时伪逆放大电流噪声，采用带微小奇异值截断/阻尼的 Moore-Penrose 伪逆 `np.linalg.pinv(J.T, rcond=1e-3)`。

2. **逐点与整段负载质量解算（Eqs. 26–27）**：
   $$m_i = \frac{F_{z, i}}{g - a_{z, i}}, \qquad \hat{m} = \frac{1}{n}\sum_{i=1}^{n} m_i$$
   **坐标系符号严格对齐说明**：在基坐标系 $O_0$（$+Z_0$ 竖直向上，重力加速度标量 $g = 9.81\text{ m/s}^2$，重力矢量 $\mathbf{g}_0 = [0, 0, -g]^T$）中，质量为 $m$ 的末端负载对机器人产生的附加关节力矩为 $\Delta\tau = J_v(q)^T [m(\ddot{\mathbf{p}}_6 - \mathbf{g}_0)]$，其 $Z_0$ 分量满足 $F_z = m(g + \ddot{p}_{6,z})$。论文 Eq. (26) 中的 $a_z$ 定义为 TCP 沿重力方向的加速度分量（即 $a_z = -\ddot{p}_{6,z}$，向下加速为正），代入即严格满足 $F_z = m(g - a_z)$ 且静止时 $F_z = +mg > 0$。

### 4.2 实验工况矩阵（Table 5 & Fig. 10）

- **运动轨迹**：设计笛卡尔空间沿竖直 $Z$ 轴往复平滑升降轨迹（$X, Y$ 与末端姿态保持恒定，通过逆运动学求解关节空间轨迹 $q(t), \dot{q}(t), \ddot{q}(t)$），充分激励负载重力与竖直惯性效应；
- **负载真值**：`0.568 kg` 与 `1.581 kg` 两种负载；
- **运动完成时间（对应不同速度）**：同一空间路径分别设定全程运动时间为 **`15 s`（高速）、`30 s`（中速）、`60 s`（低速）**，共 $2 \times 3 = 6$ 组测试实验，输出全部 6 组工况下 `RBDPD` 与 `CNNSPD` 的平均估计质量对比表（对齐 Table 5）及逐采样点估计质量波动曲线（对齐 Fig. 10）。

---

## 五、 数据方案（外部真实 CSV 优先 + 高保真 6 轴合成数据闭环）

### 5.1 外部真实实验数据优先加载接口

`src/synthetic_plant.py` 与 `scripts/step1_generate_or_load_data.py` 优先扫描 `data/external/` 目录：
- 若检测到外部真实 6 轴机器人 1 kHz CSV 文件（标准列名：`time` / `t`, `q1..q6`, `dq1..dq6`（可选，缺失时可由位置差分生成）, `tau1..tau6`），自动加载真实数据进入滤波、辨识与训练评估管线；
- 若 `data/external/` 中暂无外部真实数据，则自动启用下述**高保真 6 轴工业机器人合成动力学闭环**生成完整基准数据并落盘至 `data/synthetic/`。

### 5.2 高保真 6 轴合成动力学闭环设计

为确保合成实验在物理量级、误差机理与各实验现象上与原文高度一致（匹配 Table 2 平台参数与 Fig. 6 各关节力矩幅值：Joint 1 $\approx \pm 30\text{ Nm}$、Joint 2 $\approx \pm 65\text{ Nm}$、Joint 3 $\approx [-15, 35]\text{ Nm}$、Joint 4–5 $\approx \pm 5\text{ Nm}$、Joint 6 $\approx \pm 2.5\text{ Nm}$），真实被控对象（Ground-Truth Plant）由以下四部分精确叠加构成：

1. **严格满足三维物理一致性的刚体动力学核心**：
   基于 Table 1 标准 DH 几何尺寸，将各连杆建模为真实的非均匀金属圆柱/长方体壳体与电机/减速器集中质量组合，由解析公式计算真实质量 $m_i$、质心 $\mathbf{r}_{Ci}$ 及质心主惯性矩（严格满足三维三角不等式 $I_{xx}+I_{yy}>I_{zz}$ 等及 $D_i(\delta_i^{\text{true}}) \succ 0$）。
2. **非线性 Stribeck 摩擦 + 关节载荷耦合减速器摩擦（结构性未建模摩擦误差）**：
   真实关节摩擦包含 Stribeck 效应、正反向微弱非对称性以及工业谐波/RV 减速器特有的**重力/负载力矩耦合摩擦项**：
   $$F_{i,\text{true}}(\dot{q}_i, \tau_{\text{grav},i}) = \Big[f_{ci} + (f_{si} - f_{ci})e^{-(\dot{q}_i / v_{si})^2} + \eta_i |\tau_{\text{grav},i}|\Big]\tanh\left(\frac{\dot{q}_i}{\dot{q}_0}\right) + f_{vi}\dot{q}_i + f_{v3,i}\dot{q}_i^3$$
   - 上游 `RBDPD` 仅能用 $k_{i1}\operatorname{sgn}(\dot{q}_i) + k_{i2}\dot{q}_i$ 近似主体线性部分，无法捕获 Stribeck 低速爬行过渡、三次非线性粘滞项及姿态相关的载荷耦合摩擦 $\eta_i |\tau_{\text{grav},i}|$（这也是在笛卡尔竖直负载实验中 `RBDPD` 会产生系统性质量负偏置、而 `CNNSPD` 能有效补偿该姿态耦合残差的真实物理根源！）。
3. **位置/速度相关的未建模结构谐波与柔性残差**：
   模拟减速器柔轮/齿轮啮合空间谐波转矩脉动与关节间微弱交叉耦合项：
   $$\tau_{i,\text{ripple}}(q, \dot{q}) = A_{1,i}\sin(n_{h1} q_i + \phi_{1,i}) + A_{2,i}\cos(n_{h2} q_i)\dot{q}_i + \gamma_{ij}\sin(q_i - q_j)\dot{q}_j$$
4. **本体传感器噪声（无关节力矩传感器特性）**：
   - 编码器测量端叠加微弱高斯量化噪声（位置噪声 $\sigma_q \approx 5\times 10^{-5}\text{ rad}$，速度噪声 $\sigma_{\dot{q}} \approx 2\times 10^{-3}\text{ rad/s}$）；
   - 电机电流换算力矩端叠加与关节额定力矩成比例的零均值宽带电流噪声 + 50 Hz 工频/PWM 低幅谐波纹波（模拟仅依赖伺服驱动器电流反馈的信噪比特性）。

### 5.3 完整合成数据集清单

| 数据子集文件名 | 轨迹类型与速度配置 | 用途对齐 |
| :--- | :--- | :--- |
| `rbd_id_traj.csv` | 10 s 五阶傅里叶优化激励轨迹（$10,000$ 点 @ $1\text{ kHz}$） | 上游 `RBDPD` LMI-SDP 参数辨识 |
| `cnn_train_spliced.csv` | Fig. 3 五段变速连续拼接轨迹 $F_i(t)$（完整版 $208,000$ 点 / 快速版 $30,000$ 点） | 下游 `CNNSPD` / `CNNSPDa` / `CNNSPDf` 及基线训练 |
| `test_low_speed.csv` | 独立新傅里叶轨迹，低速段（峰值角速度 $\approx 0.25\text{ rad/s}$） | Table 3、Fig. 6 及 Table 4 (Low Speed) 验证 |
| `test_medium_speed.csv` | 独立新傅里叶轨迹，中速段（峰值角速度 $\approx 0.60\text{ rad/s}$） | Table 4 (Medium Speed) 及 Fig. 8 基线对比 |
| `test_high_speed.csv` | 独立新傅里叶轨迹，高速段（峰值角速度 $\approx 1.00\text{ rad/s}$） | Table 4 (High Speed) 泛化性验证 |
| `payload_{0.568,1.581}kg_{15,30,60}s.csv` | 6 组笛卡尔 $Z$ 向平滑升降带载轨迹（$1\text{ kHz}$） | Table 5 与 Fig. 10 末端负载质量辨识验证 |

---

## 六、 第二步验证测试与结果交付清单

在您确认本方案后，第二步将严格按模块化规范编写代码并执行完整验证，交付以下测试与图表产物：

1. **单元测试（`tests/`，通过 `pytest` 全量验证）**：
   - 最小基参数回归矩阵重构无损性（$\|Y\delta - \tilde{Y}(K_b\delta)\|_\infty < 10^{-10}$）及 LMI-SDP 辨识结果满足全部 $D_i(\delta_i) \succ 0$ 与 $f_{vi}, f_{ci} > 0$；
   - `10 × 3 × 1` 与 `10 × 2 × 1` 步长 1 滑动窗口的前 9 行补零矩阵精确校验及对应窗口残差均值校验；
   - `CNNSPD`（`10×3×1 -> 8×2×20 -> 5×2×30 -> 1×1×40 -> 40 -> 5 -> 10 -> 1`）与 `CNNSPDa`（`10×2×1 -> 6×2×20 -> 4×2×30 -> 1×1×40 -> 40 -> 5 -> 10 -> 1`）逐层张量维度断言；
   - 半参数力矩融合前向推理接口与虚拟力传感器 $(J(q)^T)^\dagger(\tau_J - \tau)$ 负载质量恢复精度测试。

2. **实验结果产物（`results/`）**：
   - `table3_ablation_rmse.csv` / `.md`：`RBDPD`、`CNNSPD`、`CNNSPDa`、`CNNSPDf` 四种模型在 6 个关节上的 RMSE 对比表（对齐 **Table 3**）；
   - `fig6_torque_tracking.png`：6 个关节实际力矩与 `CNNSPD` 预测力矩跟踪对比曲线（对齐 **Fig. 6**）；
   - `table4_speed_generalization.csv` / `.md`：低、中、高三种速度段下 `RBDPD` 与 `CNNSPD` 各关节 RMSE 泛化对比表（对齐 **Table 4**）；
   - `fig8_semiparametric_baselines.png`：中速工况下 `CNN`、`GPR`、`SVMR`、`MLP` 四种半参数模型在 6 个关节上的 RMSE 分组柱状图（对齐 **Fig. 8**）；
   - `table5_payload_identification.csv` / `.md` 与 `fig10_payload_estimation.png`：`0.568 kg` 与 `1.581 kg` 负载在 `15 s`、`30 s`、`60 s` 三种运动时长下 `RBDPD` 与 `CNNSPD` 的负载估计汇总表与逐采样点估计质量对比图（对齐 **Table 5** 与 **Fig. 10**）。
