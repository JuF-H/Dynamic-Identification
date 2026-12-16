# 《Hybrid Learning of Time-Series Inverse Dynamics Models for Locally Isotropic Robot Motion》复现方案

> **目标论文**：Tolga-Can Çallar and Sven Böttger, *"Hybrid Learning of Time-Series Inverse Dynamics Models for Locally Isotropic Robot Motion"*, IEEE Robotics and Automation Letters (RA-L), Vol. 8, No. 2, pp. 1061–1068, Feb. 2023.  
> **论文副本位置**：`Callar_2023_Hybrid_LIMO/docs/Callar_2023_Hybrid_LIMO.pdf`

---

## 1. 运行环境与模块化工程结构

### 1.1 Python 环境与依赖检查
- **指定解释器**：`D:\Softwares\anaconda3\envs\py311\python.exe`（`py311` conda 环境），配备 `NVIDIA GeForce RTX 3050 Laptop GPU`。
- **环境隔离准则**：严格仅在 `py311` 环境中运行与补充所需包，绝不修改、重装或删除 `base`、`zotero-*`、`p2t` 等任何其他环境。
- **当前依赖状态**：`py311` 已安装 `numpy (2.4.6)`、`scipy (1.17.1)`、`scikit-learn (1.9.1)`、`matplotlib (3.11.2)`、`pandas (3.1.2)`、`pytest (9.2.0)`、`tqdm (4.70.1)`；尚未安装 `torch`。在进入**第二步（编码实现）**时，将仅在 `py311` 环境中安装适配当前 GPU/CPU 的 `torch`（代码同时支持 `cuda` 与 `cpu` 自动回退，无任何本地硬编码死路径）。

### 1.2 目录与模块划分（`Callar_2023_Hybrid_LIMO/`）
所有代码、数据、测试与图表均严格收纳在独立顶层目录 `Callar_2023_Hybrid_LIMO/` 内：

```text
Callar_2023_Hybrid_LIMO/
├── docs/
│   ├── Callar_2023_Hybrid_LIMO.pdf       # 论文原文 PDF 副本
│   └── REPRODUCTION_PLAN.md              # 本复现方案与公式对齐文档
├── src/
│   ├── __init__.py
│   ├── config.py                         # 全局超参数配置（支持 full 论文完整模式与 fast 快速验证模式）
│   ├── kinematics_iiwa14.py              # KUKA LBR iiwa 14 R820 7轴正运动学、雅可比、工作空间与碰撞包络检测
│   ├── rbd_regressor.py                  # 递推牛顿-欧拉（RNE）84维标准参数线性回归矩阵 K(q, dq, ddq)
│   ├── rbd_identification.py             # 零相位低通滤波、数值求导、列主元 QR 降维（57维基参数）、OLS 伪逆与激励轨迹优化
│   ├── features.py                       # 旋转历史编码 r 计算器、35维特征拼接及消融子集切片器
│   ├── limopa.py                         # Algorithm 1 (LIMOPA) 轨迹生成与非 LIMO 大振幅降频正弦验证轨迹生成
│   ├── simulator_iiwa14.py               # 高保真7轴动力学仿真器（RBD 真值 + LuGre/Stribeck 摩擦 + 柔性/背隙滞回 + 传动纹波噪声）
│   ├── dataset.py                        # 外部真实 LIMODyn CSV/NPZ 优先加载器、子序列80/20划分与滑动窗口 Dataset
│   ├── models/
│   │   ├── __init__.py
│   │   ├── normalization.py              # 内嵌于网络前向图的输入/输出 Z-score 标准化与反标准化层（register_buffer）
│   │   ├── mlp7.py                       # MLP-7：7关节独立子网络（d_in -> 100 ReLU -> 1）联合训练架构
│   │   ├── lstm_models.py                # LSTM-2 与 LSTM-FCL（支持 T=100/500 及层数 L∈{1,2}、宽度 W∈{15,35,55} 消融）
│   │   ├── transformer_model.py          # 标准 Encoder-Decoder Transformer + 正弦位置编码（T=500）
│   │   └── hybrid_wrapper.py             # F_HYB = F_RBD + F_NN 统一封装（支持 standalone / with r / with tau_RBD / with tau_RBD,r）
│   ├── trainer.py                        # Xavier/零初始化、AdamW + 停滞学习率衰减训练循环、多随机种子评估器
│   └── visualization.py                  # 复现 Fig. 1, Fig. 3, Fig. 5, Fig. 6, Fig. 7, Fig. 8 及格式化 Table I 的绘图工具
├── scripts/
│   ├── 01_generate_or_load_data.py       # 加载外部数据或生成激励轨迹、滞回测试轨迹、LIMOPA 数据集与非 LIMO 验证集
│   ├── 02_identify_rbd.py                # 优化激励轨迹、执行滤波/求导、QR 基参数辨识并评估上游 F_RBD
│   ├── 03_train_ablation_table1.py       # 训练与评估 Table I 全部模型架构 × 4种特征/混合消融组合
│   ├── 04_train_ablation_fig8.py         # 训练与评估 Fig. 8 LSTM-FCL 500 层数（1 vs 2）× 隐层宽度（15/35/55）超参消融
│   ├── 05_plot_results.py                # 一键生成所有论文对应图表与 Markdown/CSV 消融对比表
│   └── run_all.py                        # 端到端一键流水线入口（支持 --mode fast | full）
├── data/                                 # 外部真实数据（优先读取）或合成数据存储目录
├── results/                              # 输出表格（CSV/MD）、模型权重摘要及复现图像（PNG/PDF）
└── tests/
    ├── test_rbd_and_qr.py                # 验证 RNE 线性度、动力学重构一致性及列主元 QR 理论秩 rank(K_b) == 57
    ├── test_rotational_encoding.py       # 验证旋转历史编码 r 的方向反转判定、锚点复位、静止保持与 ±10° 截断边界
    ├── test_models_and_norm.py           # 验证 4 类网络 × 4 种消融配置的前向维度、Xavier/零初始化及输入输出标准化可逆性
    └── test_limopa.py                    # 验证 LIMOPA 工作空间约束、KD-tree 排序、速度占比范围与正弦探索段边界
```

---

## 2. 论文公式对齐与印刷勘误说明

在精读原文过程中，我们识别出原文排版中的 4 处细微记号笔误，并在方案中与经典机器人动力学文献（Atkeson et al. [8], Khalil & Dombre [9], Featherstone [20]）严格对齐：

| 位置 | 原文印刷记号 | 物理严格对齐实现 | 说明 |
| :--- | :--- | :--- | :--- |
| **Eq. (1) & 正文 p.1062** | $C(q,\dot{q})q$，正文写 $C(\dot{q},\ddot{q})$ | $C(q,\dot{q})\dot{q}$ | 科氏力与向心力项标准形式为 $C(q,\dot{q})\dot{q}$，且由递推牛顿-欧拉法自动精确包含。 |
| **Eq. (4) & Eq. (5)** | $F_i^v \dot{\omega}_i + F_i^c \operatorname{sign}(\dot{\omega}_i)$ | $\tau_{f,i} = F_i^v \dot{q}_i + F_i^c \operatorname{sign}(\dot{q}_i)$ | 原文引用 Khalil & Dombre [9] 的简化关节驱动摩擦模型，粘性/库仑摩擦作用于第 $i$ 关节轴转速标量 $\dot{q}_i$（而非连杆三维角加速度向量 $\dot{\omega}_i$）。 |
| **Eq. (5)** | $[\omega_i \times][\cdot \dot{\omega}_i]$ | $[\omega_i \times][\cdot \omega_i]$ | 欧拉方程陀螺项 $\omega_i \times (I_i \omega_i)$ 对惯量张量向量化算子 Bullet $[\cdot \omega_i]$ 呈线性关系；连杆惯量张量 $I_i$ 定义在连杆坐标系原点 $O_i$ 处以保证对 10 个惯性参数严格线性。 |
| **Table I 表头** | `Training / Test / Validation MSE (Nm)` | 数值为 $\text{MSE}\ (\text{Nm}^2)$，摘要开方后为 $\text{RMSE}\ (\text{Nm})$ | 表 I 最优测试集 `Joint Avg. = 0.0284`（部分单关节 `~0.012–0.025`），开平方根 $\sqrt{\text{MSE}} \approx 0.14\text{--}0.17\text{ Nm}$ 与摘要“yielding an RMSE of 0.14 Nm”及 Eq. (16) 平方误差定义完全一致。 |

---

## 3. 上游刚体动力学（RBD）参数辨识 $F_{\text{RBD}}$

### 3.1 KUKA LBR iiwa 14 R820 运动学模型
采用标准 7 自由度串联旋转关节构型（`Z-Y-Z-Y-Z-Y-Z` 交替正交轴系，基座 $z_1$ 轴竖直向上，重力加速度 $g = [0, 0, -9.81]^\top\text{ m/s}^2$）：
- **连杆偏置参数**：$d_1 = 0.36\text{ m}$，$d_3 = 0.42\text{ m}$，$d_5 = 0.40\text{ m}$，$d_7 = 0.126\text{ m}$，相邻关节扭角 $\alpha = [-\frac{\pi}{2}, +\frac{\pi}{2}, +\frac{\pi}{2}, -\frac{\pi}{2}, -\frac{\pi}{2}, +\frac{\pi}{2}, 0]$（Modified DH 表示）。
- **关节位置限位**：$q_{\max} = [170^\circ, 120^\circ, 170^\circ, 120^\circ, 170^\circ, 120^\circ, 175^\circ]$。
- **关节最大角速度**：$\dot{q}_{\max} = [85, 85, 100, 75, 130, 135, 135]^\circ/\text{s}$。

### 3.2 线性参数化递推牛顿-欧拉（RNE）回归矩阵 $K(q, \dot{q}, \ddot{q}, k)$
每个连杆 $i \in \{1, \dots, 7\}$ 包含 **12 个标准动力学参数**（7 连杆共 $12 \times 7 = 84$ 维参数向量 $\Phi \in \mathbb{R}^{84}$）：
$$\Phi_i = \big[m_i,\ m_i c_{ix},\ m_i c_{iy},\ m_i c_{iz},\ I_{ixx},\ I_{ixy},\ I_{ixz},\ I_{iyy},\ I_{iyz},\ I_{izz},\ F_i^v,\ F_i^c\big]^\top \in \mathbb{R}^{12}$$
其中 $I_i$ 为关于连杆坐标系原点 $O_i$ 的对称惯量张量（由质心惯量经平行轴定理 $I_i = I_i^{\text{CoM}} + m_i(\|c_i\|^2 E_3 - c_i c_i^\top)$ 转换得到）。
1. **前向运动学递推**（$i = 1 \to 7$，基座线加速度取 $\ddot{p}_0 = -g = [0, 0, +9.81]^\top\text{ m/s}^2$ 等效引入重力场）：计算各连杆坐标系下的角速度 $\omega_i$、角加速度 $\dot{\omega}_i$ 与原点线加速度 $\ddot{p}_i$。
2. **单位基向量/解析算子构造**：对每个连杆构造 $6 \times 10$ 空间力旋量回归块 $Y_i(\omega_i, \dot{\omega}_i, \ddot{p}_i)$：
   $$Y_i = \begin{bmatrix} \ddot{p}_i & [\dot{\omega}_i \times] + [\omega_i \times][\omega_i \times] & \mathbf{0}_{3 \times 6} \\ \mathbf{0}_{3 \times 1} & -[\ddot{p}_i \times] & [\cdot \dot{\omega}_i] + [\omega_i \times][\cdot \omega_i] \end{bmatrix} \in \mathbb{R}^{6 \times 10}$$
   其中 $[\cdot \omega]$ 为 $3 \times 6$ Bullet 算子矩阵：
   $$[\cdot \omega] = \begin{bmatrix} \omega_x & \omega_y & \omega_z & 0 & 0 & 0 \\ 0 & \omega_x & 0 & \omega_y & \omega_z & 0 \\ 0 & 0 & \omega_x & 0 & \omega_y & \omega_z \end{bmatrix}$$
3. **后向力旋量传递**（$j = 7 \to 1$）：沿运动学链向基座方向累加空间力旋量回归块并投影到各关节旋转轴 $z_j$，再拼接第 $j$ 关节摩擦回归项 $[\dot{q}_j,\ \operatorname{sign}(\dot{q}_j)]$（为避免零速处数值抖动，可选支持极窄连续近似或精确 `np.sign`），直接解析构建单步回归矩阵 $K(q, \dot{q}, \ddot{q}, k) \in \mathbb{R}^{7 \times 84}$，满足：
   $$\tau_{\text{RBD}} = K(q, \dot{q}, \ddot{q}, k)\Phi$$

### 3.3 低通滤波、数值微分、QR 降维（57 个基参数）与 OLS 求解
1. **信号预处理**：
   - 采用 4 阶零相位巴特沃斯低通滤波器（`scipy.signal.butter` + `scipy.signal.filtfilt`，截止频率可配置，如采样率 $250\text{ Hz}$ 下关节位置 $f_c = 15\text{ Hz}$、关节力矩 $f_c = 15\text{ Hz}$），消除相位滞后并滤除谐波减速器传动振动纹波，得到平滑位置 $\tilde{q}_{\text{meas}}$ 与滤波力矩 $\tilde{\tau}_{\text{meas}}$。
   - 使用二阶中心差分（`np.gradient(..., dt)`）由 $\tilde{q}_{\text{meas}}$ 求解角速度 $\dot{q}_{\text{meas}}$ 与角加速度 $\ddot{q}_{\text{meas}}$（对二阶导数辅以同频段零相位低通滤波抑制差分高频噪声放大）。
2. **列主元 QR 分解提取 57 个最小可辨识基参数**（Khalil & Dombre [9]）：
   - 将 $N$ 个激励采样时刻堆叠为观测矩阵 $\overline{K} \in \mathbb{R}^{(7N) \times 84}$ 与观测力矩向量 $\overline{\tau}_{\text{meas}} \in \mathbb{R}^{(7N) \times 1}$。
   - **理论秩严格推导**：84 个标准参数中，14 个摩擦参数全部独立可辨识；70 个刚体惯性参数中，第 1 关节转轴与重力平行（$z_1 \parallel g$）仅有绕 $z_1$ 轴惯量 $I_{1zz}$ 可辨识（亏秩 9），其余 6 个旋转关节（$i=2,\dots,7$）各存在 3 个与父连杆重组/不可独立辨识的参数组合（亏秩 $6 \times 3 = 18$），故总不可辨识维数为 $9 + 18 = 27$，**理论可辨识基参数个数恰为 $84 - 27 = 57$**，与论文 `rank(K_b) = 57` 完全吻合！
   - 对 $\overline{K}$ 执行列主元 QR 分解 $\overline{K} P = Q R$（`scipy.linalg.qr(..., mode='economic', pivoting=True)`），按对角元阈值 $|R_{ii}| > \text{tol}$（$\text{tol} = 7N \cdot \varepsilon_{\text{mach}} \cdot |R_{00}|$，或数值容差 $10^{-7} |R_{00}|$）提取前 $b = 57$ 个主元列索引 $P_b = P[:57]$，构成满秩回归矩阵 $\overline{K}_b = \overline{K}[:, P_b] \in \mathbb{R}^{(7N) \times 57}$。
   - 同时由 $R_1^{-1} R_2$ 可验证基参数线性重组关系 $\Phi_b = \Phi_{P_b} + R_1^{-1} R_2 \Phi_{P_{\text{dep}}}$。
3. **伪逆最小二乘（OLS）估计**：
   $$\Phi_b^{\text{LS}} = \overline{K}_b^{+} \overline{\tau}_{\text{meas}}, \qquad F_{\text{RBD}}(q, \dot{q}, \ddot{q}, k) = K(q, \dot{q}, \ddot{q}, k)[:, P_b]\,\Phi_b^{\text{LS}}$$

### 3.4 激励轨迹优化（最小化 $\operatorname{cond}(\overline{K}_b)$）
参考 Swevers et al. [21] 与 Stürz et al. [4]，采用关节独立有限项傅里叶级数参数化周期激励轨迹（周期 $T_{\text{exc}} = 20\text{ s}$，对应论文 Fig. 3）：
$$q_j(t) = q_{j,0} + \sum_{h=1}^{N_h} \left( \frac{a_{j,h}}{\omega_0 h} \sin(\omega_0 h t) - \frac{b_{j,h}}{\omega_0 h} \cos(\omega_0 h t) \right), \quad \omega_0 = \frac{2\pi}{T_{\text{exc}}}, \quad N_h = 5$$
- **边界与物理约束**：自动对幅值按比例缩放并施加不等式约束，保证全时段满足 $|q_j(t)| \le 0.9 q_{j,\max}$、$|\dot{q}_j(t)| \le 0.9 \dot{q}_{j,\max}$、$|\ddot{q}_j(t)| \le \ddot{q}_{j,\max}$ 且起止速度为零或平滑过渡，末端连杆无碰撞。
- **优化目标**：使用多起点随机采样 + `scipy.optimize.minimize`（Powell / Nelder-Mead / SLSQP）最小化降维后满秩观测矩阵的条件数 $J = \operatorname{cond}(\overline{K}_b)$（注：未降维的 84 列 $\overline{K}$ 因亏秩条件数为无穷大，论文中的 $\operatorname{cond}(\overline{K}) = 68$ 即指满秩基参数观测矩阵的条件数，我们的优化目标设定为将其压低至 $< 100$ 量级）。

---

## 4. 旋转历史编码 $r$ 与特征工程

### 4.1 旋转历史编码 $r = [r_1, \dots, r_7]$ 数学定义与状态机逻辑
为显式刻画 LIMO 运动中低于饱和区间的机械滞回（Hysteresis）状态，对每个关节 $j \in \{1, \dots, 7\}$ 独立维护增量状态机：
- **状态变量**：当前有效旋转方向 $d_j \in \{-1, 0, +1\}$（初值 $0$），最近一次方向反转锚点角度 $q_j^{\text{rev}}$（初值 $q_j(0)$）。
- **单步更新规则**（对时刻 $t = 1, \dots, N-1$，步间位移 $\Delta q_j(t) = q_j(t) - q_j(t-1)$，微抖动死区阈值 $\varepsilon_{\text{rev}} = 10^{-5}\text{ rad}$）：
  1. 若 $|\Delta q_j(t)| \le \varepsilon_{\text{rev}}$（静止或量化微扰）：**不触发反转复位**，保持 $d_j$ 与 $q_j^{\text{rev}}$ 不变，维持当前滞回记忆；
  2. 若 $|\Delta q_j(t)| > \varepsilon_{\text{rev}}$，记瞬时方向 $s = \operatorname{sign}(\Delta q_j(t)) \in \{-1, +1\}$：
     - 若 $d_j \neq 0$ 且 $s \neq d_j$（**检测到旋转方向反转**）：将反转锚点复位至拐点角度 $q_j^{\text{rev}} \leftarrow q_j(t-1)$，并更新方向 $d_j \leftarrow s$；
     - 若 $d_j = 0$（首次起动）：保持 $q_j^{\text{rev}}$ 不变，设置 $d_j \leftarrow s$；
     - 若 $s = d_j$（同向持续旋转）：保持 $q_j^{\text{rev}}$ 与 $d_j$ 不变。
- **有符号累计转角与 $\pm 10^\circ$ 饱和截断**（Eq. 9）：
  - 内部统一采用弧度制计算，截断阈值为 $r_{\max} = 10^\circ \times \frac{\pi}{180^\circ} \approx 0.1745329\text{ rad}$（可视化绘图时换算为角度制 $[-10^\circ, +10^\circ]$；注：由于紧接线性 Z-score 标准化层，弧度制与角度制输入在标准化后数值**完全恒等**）：
    $$r_j(t) = \operatorname{clip}\!\big(q_j(t) - q_j^{\text{rev}},\ -r_{\max},\ +r_{\max}\big)$$

### 4.2 35 维特征空间与 4 种消融模式映射
完整单步特征向量定义为（Eq. 10）：
$$x(t) = \operatorname{vec}\!\big(q(t),\ \dot{q}(t),\ \ddot{q}(t),\ r(t),\ \tau_{\text{RBD}}(t)\big) \in \mathbb{R}^{35}$$
根据论文 Fig. 2 与 Section IV 的消融协议，统一支持以下 4 种特征与残差连接组合：

| 消融标识 | 输入特征子集 $x(t)$ | 输入维数 $d_{\text{in}}$ | 网络预测目标 $y_{\text{target}}$ | 最终输出力矩 $\tau_{\text{pred}}$ |
| :--- | :--- | :---: | :--- | :--- |
| **单独网络** (`standalone`) | $\operatorname{vec}(q, \dot{q}, \ddot{q})$ | $21$ | $\tilde{\tau}_{\text{meas}}$ | $\tau_{\text{NN}}(x)$ |
| **含旋转编码** (`with r`) | $\operatorname{vec}(q, \dot{q}, \ddot{q}, r)$ | $28$ | $\tilde{\tau}_{\text{meas}}$ | $\tau_{\text{NN}}(x)$ |
| **含刚体先验** (`with tau_RBD`) | $\operatorname{vec}(q, \dot{q}, \ddot{q}, \tau_{\text{RBD}})$ | $28$ | $\tilde{\tau}_{\text{meas}} - \tau_{\text{RBD}}$ | $\tau_{\text{RBD}} + \tau_{\text{NN}}(x)$ |
| **完整混合** (`with tau_RBD, r`) | $\operatorname{vec}(q, \dot{q}, \ddot{q}, r, \tau_{\text{RBD}})$ | $35$ | $\tilde{\tau}_{\text{meas}} - \tau_{\text{RBD}}$ | $\tau_{\text{RBD}} + \tau_{\text{NN}}(x)$ |

### 4.3 基于训练集统计量的内嵌输入/输出 Z-score 标准化层
- 严格**仅在 LIMO 训练集**上统计每个输入特征维度的均值 $\bar{x} \in \mathbb{R}^{d_{\text{in}}}$、标准差 $\sigma_x \in \mathbb{R}^{d_{\text{in}}}$，以及对应监督目标 $y_{\text{target}}$（单独模式下为 $\tilde{\tau}_{\text{meas}}$，混合模式下为残差 $\tilde{\tau}_{\text{meas}} - \tau_{\text{RBD}}$）的各关节均值 $\bar{y} \in \mathbb{R}^7$、标准差 $\sigma_y \in \mathbb{R}^7$（防止除零保护：$\sigma \leftarrow \max(\sigma, 10^{-8})$）。
- 通过 `register_buffer` 内嵌在 PyTorch 模型首尾（Eq. 12）：
  $$x^{\text{norm}} = \frac{x - \bar{x}}{\sigma_x}, \qquad \tau_{\text{NN}} = \sigma_y \odot f_{\text{core}}(x^{\text{norm}}) + \bar{y}$$
- 模型对外接口直接输入物理量、输出物理力矩（单位 $\text{Nm}$），训练损失 Eq. (16) 直接在物理空间计算 $\operatorname{MSE}(\tau_{\text{pred}}, \tilde{\tau}_{\text{meas}})$，杜绝任何测试集/验证集统计量泄露。

---

## 5. 下游神经网络与混合架构 $F_{\text{HYB}} = F_{\text{RBD}} + F_{\text{NN}}$

### 5.1 四类神经网络拓扑设计
1. **MLP-7**（Section III-B2）：
   - 仅接收当前单步特征 $x^{\text{norm}}(t) \in \mathbb{R}^{B \times d_{\text{in}}}$（为与时序网络在完全相同的目标时刻评估，测试时对齐相同的评估索引）。
   - 由 `nn.ModuleList` 组织 7 个独立的单关节子网络 $\text{MLP}_j$（$j=1,\dots,7$）：
     `Linear(d_in -> 100) -> ReLU -> Linear(100 -> 1)`。
   - 拼接 7 个子网络输出得到 $\tau_{\text{NN}}^{\text{norm}}(t) \in \mathbb{R}^{B \times 7}$，在统一多关节 MSE 损失下联合反向传播训练。
2. **LSTM-2**（Section III-B3，对比 $T \in \{100, 500\}$）：
   - 接收序列输入 $X^{\text{norm}} \in \mathbb{R}^{B \times T \times d_{\text{in}}}$。
   - 第一层 LSTM：`nn.LSTM(input_size=d_in, hidden_size=35, num_layers=1, batch_first=True)`，输出整段隐状态序列 $H^{(1)} \in \mathbb{R}^{B \times T \times 35}$。
   - 第二层 LSTM：`nn.LSTM(input_size=35, hidden_size=7, num_layers=1, batch_first=True)`，取末端时刻 $t=T$ 的隐状态输出 $H^{(2)}[:, -1, :] \in \mathbb{R}^{B \times 7}$ 作为 $\tau_{\text{NN}}^{\text{norm}}(T)$。
   - *物理机制印证*：由于第二层 LSTM 单元输出受门控与 `tanh` 挤压限制在 $(-1, 1)^7$ 内，反标准化后仅能覆盖均值附近 $\pm 1\sigma_y$ 动态范围，这从机理上解释了论文中独立 `LSTM-2` 在大动态范围关节（如 Joint 2）上出现峰值截断与高误差、而在混合残差模式下误差骤降约 $10^3$ 倍的现象。
3. **LSTM-FCL**（Section III-B3，对比 $T \in \{100, 500\}$ 及 Fig. 8 超参数网格）：
   - 默认拓扑：`nn.LSTM(input_size=d_in, hidden_size=35, num_layers=1, batch_first=True)` 提取序列末端隐状态 $h_T \in \mathbb{R}^{B \times 35}$，后接无非线性挤压的线性全连接层 `nn.Linear(35, 7)` 输出 $\tau_{\text{NN}}^{\text{norm}}(T)$。
   - **Fig. 8 拓扑超参消融扩展**：针对最优配置 `LSTM-FCL 500 with tau_RBD, r`，参数化支持 LSTM 层数 $L \in \{1, 2\}$ 与隐层宽度 $W \in \{15, 35, 55\}$ 共 $2 \times 3 = 6$ 组变体。
4. **Transformer**（Section III-B4，$T = 500$）：
   - 基于 Vaswani et al. [22] 标准 Encoder-Decoder 架构（`nn.Transformer(..., batch_first=True)`）：
     - 输入投影层将 $X^{\text{norm}} \in \mathbb{R}^{B \times T \times d_{\text{in}}}$ 映射至模型维度 $d_{\text{model}} = 64$，并叠加标准正余弦位置编码（Sinusoidal Positional Encoding）。
     - **Encoder**：2 层标准编码器（多头缩放点积自注意力 `nhead=4`、残差连接 + LayerNorm、前馈全连接子层 `dim_feedforward=128`），编码完整 $T=500$ 历史状态序列得到记忆表示 $M \in \mathbb{R}^{B \times T \times d_{\text{model}}}$。
     - **Decoder**（严禁未来真实力矩标签泄露）：以末端预测时刻投影特征（叠加 $t=T$ 位置编码）作为查询序列输入 2 层解码器，通过交叉注意力层（Joint/Cross Attention）聚合编码器历史记忆 $M$，最后经线性输出头 `nn.Linear(d_model, 7)` 输出 $\tau_{\text{NN}}^{\text{norm}}(T)$。
   - **消融范围对齐**：除原论文 Table I 中的 `Transformer 500 with tau_RBD, r` 外，按任务要求同步支持 `Transformer 500` 在全部 4 种特征/混合组合下的训练与对比。

### 5.2 训练策略、子序列划分与快速验证模式
1. **保时序无泄露子序列划分（80% 训练 / 20% 测试）**：
   - 将连续 LIMOPA 轨迹按完整“到达+探索”连续子序列块（每块长度约 $2200\text{--}2600$ 步 $> T_{\max}=500$）随机打乱块顺序并按 **80% / 20%** 划分为训练块集与测试块集，**块内样本严格保持原始时间先后顺序**。
   - 在各块内部按因果滑动窗口 $[t-T+1, \dots, t]$ 提取训练与测试样本，且所有模型（`RBD`、`MLP-7`、$T=100$、$T=500$）统一在各块内 $t \ge 500$ 的**完全相同目标时刻集合**上评估 MSE，同时天然支持在连续 20 秒测试子序列上绘制 Fig. 7 动态力矩跟踪曲线。
2. **初始化与优化器设置**：
   - **权重初始化**：所有线性层权重与 LSTM/Attention 输入及隐层权重矩阵采用 `Xavier Uniform` 初始化，所有偏置参数采用**零初始化**（`zeros_`）。
   - **优化器与调度**：`AdamW` 优化器，初始学习率 $\epsilon = 0.001$，`batch_size = 50`，损失函数为物理力矩均方误差 $L_{\text{MSE}}$；配置 `ReduceLROnPlateau(mode='min', factor=0.5, patience=5)`，当训练损失连续若干轮停滞不降时自动衰减学习率。
3. **双运行模式配置（`--mode full | fast`）**：
   - **`full` 模式（论文完整对齐）**：150 个支架位姿，$T^{\text{rand}} \in [2000, 2500]$，100 epochs，支持多随机种子（默认 3–10 runs）统计均值。
   - **`fast` 模式（快速端到端验证）**：可配置缩减支架位姿数（如 30 个支架位姿，约 7 万采样点）、适当增大滑窗步长（如 `stride=10`）、训练轮数设为 `30 epochs`、单种子固定复现，从而在单张 RTX 3050 上快速跑通全套 25 组消融实验 + Fig. 8 六组超参消融并验证所有定性定量规律。

---

## 6. LIMOPA 轨迹生成与高保真数据闭环方案

### 6.1 Algorithm 1 (LIMOPA) 实现细节
1. **有效工作空间采样与可行性校验**：
   - 定义有效工作空间 $W_{\text{eff}}$ 为机器人正前方半径 $R = 0.8\text{ m}$ 的前上球象限区域（相对于肩部/基座参考中心满足 $x > 0,\ z > 0.15\text{ m},\ \|p_{\text{ee}} - p_{\text{ref}}\| \le 0.8\text{ m}$）。
   - 在关节限位 $[q_{\min}, q_{\max}]$ 内均匀随机采样候选构型，通过正运动学检验末端位于 $W_{\text{eff}}$ 内，且所有连杆关键点高于台面安全高度、无自碰撞包络冲突，直至收集满 $L = 150$ 个支架位姿（Scaffold Configurations）$S = \{q_1^{\text{scaf}}, \dots, q_L^{\text{scaf}}\}$。
2. **KD-Tree 最近邻路径排序**：
   - 在 7 维关节空间使用 `scipy.spatial.KDTree` 进行贪心最近邻排序，最小化支架间转移行程。
3. **线性到达段 + 3 阶随机傅里叶正弦探索段拼接**：
   - **线性到达段（Reaching Phase）**：在相邻支架位姿间执行关节空间平滑加减速线性插值过渡，各关节相对最大速度比例随机采样自 $[60\%, 90\%] \cdot \dot{q}_{\max}$。
   - **局部各向同性探索段（Exploring Phase）**：围绕当前支架位姿 $q_l^{\text{scaf}}$ 生成长度 $T^{\text{rand}} \in [2000, 2500]$ 步的 3 阶随机正弦叠加轨迹（Eq. 13）：
     $$q_j(t) = q_{l,j}^{\text{scaf}} + \sum_{k=1}^{3} A_{j,k}^{\text{rand}} \sin\!\left(2\pi f_{j,k}^{\text{rand}} \tau(t) + \varphi_{j,k}^{\text{rand}}\right)$$
     其中振幅 $A_{j,k}^{\text{rand}} \in [0.5^\circ, 3^\circ]$（保证合成摆幅落在 $\pm 10^\circ$ 未饱和滞回环内，与论文 Fig. 5 右上图摆幅严格一致）、频率系数 $f_{j,k}^{\text{rand}} \in [-4, 4]$、初相 $\varphi_{j,k}^{\text{rand}} \in [0, 2\pi]$，并对时间尺度因子 $\tau(t)$ 自动归一化缩放，使探索段峰值速度严格落在 $[10\%, 30\%] \cdot \dot{q}_{\max}$ 区间内。

### 6.2 数据源策略（优先外部真实数据 + 高保真合成物理闭环）
1. **外部真实数据优先加载**：
   - 数据读取模块自动扫描 `Callar_2023_Hybrid_LIMO/data/external/` 下的 CSV / HDF5 / NPZ 文件（兼容原作者 `LIMODyn` 数据集字段：`time`, `q_1..q_7`, `tau_1..tau_7`）。一旦检测到外部真实数据，直接走真实数据滤波、求导与辨识评估流水线。
2. **高保真 7 轴 KUKA iiwa 14 合成物理动力学闭环**（当 `data/external/` 为空时自动启用）：
   在精确 7 轴刚体动力学真值 $\tau_{\text{RBD,true}}(q, \dot{q}, \ddot{q})$ 基础上，叠加论文第 I、II 节指出的全部关键非刚体时序滞回物理效应：
   $$\tau_{\text{meas}}(t) = \tau_{\text{RBD,true}}(q, \dot{q}, \ddot{q}) + \tau_{\text{LuGre}}(t) + \tau_{\text{flex\_hyst}}(t) + \tau_{\text{backlash}}(t) + \tau_{\text{ripple}}(q) + \eta_\tau(t)$$
   - **刚体惯性与重力场真值**：按 KUKA iiwa 14 真实量级设定各连杆质量（整臂约 $29.9\text{ kg}$）、质心与正定惯量张量；其中 **Joint 2** 承受显著悬臂重力矩（动态范围达 $-65 \sim +60\text{ Nm}$，对齐 Fig. 7），而末端 **Joint 7** 转动轴与自身质心共线、在结构上与重力矩解耦（力矩范围约 $\pm 0.5\text{ Nm}$，完全由惯性、低速摩擦与滞回主导，对齐 Fig. 1 与 Fig. 7）。
   - **动态 LuGre + Stribeck 低速摩擦模型**（Bona & Indri [5]）：每个关节引入内部鬃毛弹性变形隐状态 $z_j(t)$：
     $$\dot{z}_j = \dot{q}_j - \frac{|\dot{q}_j|}{g_j(\dot{q}_j)}\sigma_{0,j} z_j, \quad g_j(\dot{q}_j) = F_{c,j} + (F_{s,j} - F_{c,j}) e^{-(\dot{q}_j / v_{s,j})^2}, \quad \tau_{\text{LuGre},j} = \sigma_{0,j} z_j + \sigma_{1,j} \dot{z}_j + F_{v,j} \dot{q}_j$$
   - **谐波减速器关节柔性与背隙机械滞回**（Chawda & Niemeyer [2], Allgeier & Evans [6]）：引入特征饱和角约 $6^\circ\text{--}8^\circ$ 的 Dahl/Bouc-Wen 型柔性扭转滞回微分状态 $h_j(t)$ 以及方向反转瞬态背隙冲击偏折项 $\tau_{\text{backlash},j}$，使其在 $\pm 10^\circ$ 往复线性扫描下精确呈现出论文 **Fig. 1** 的非线性增长、渐近饱和滞回环与换向尖峰特征。
   - **传动谐波纹波与传感噪声**：叠加与关节角相关的弱高频谐波传动纹波及位置/力矩高斯测量白噪声。
3. **四套配套轨迹数据集**：
   - `excitation_traj.npz`：优化条件数后的 $20\text{ s}$ 大振幅正弦激励数据（专供上游 RBD 参数辨识与 Fig. 3）；
   - `cyclical_linear_hysteresis.npz`：7 关节同步 $\pm 10^\circ$ 周期线性三角波往复轨迹（专供复现 Fig. 1 关节滞回环对比）；
   - `limopa_dataset.npz`：LIMOPA 生成的局部各向同性主数据集（80% 训练集 / 20% LIMO 测试集，用于 Table I、Fig. 5、Fig. 6、Fig. 7、Fig. 8）；
   - `non_limo_validation.npz`：覆盖全工作空间、基频递减的大振幅正弦分布外（Out-of-Distribution, non-LIMO）验证轨迹（包含训练集未见的高转速、高角加速度及单向大角度持续旋转饱和态，用于 Table I 与 Fig. 8 的 `Validation MSE` 评估）。

---

## 7. 第二步（确认方案后）交付产物与验证清单

### 7.1 单元测试（`tests/`，`pytest` 全绿通过）
1. `test_rbd_and_qr.py`：验证 RNE 回归器满足 $K(q,\dot{q},\ddot{q})\Phi \equiv \tau_{\text{RNE}}(q,\dot{q},\ddot{q})$（误差 $< 10^{-11}$），且列主元 QR 分解在 KUKA iiwa 14 上精确提取出 **57** 个线性无关基参数（`rank == 57`）。
2. `test_rotational_encoding.py`：验证单向旋转累计至 $>10^\circ$ 时严格截断于 $\pm 10^\circ$、方向反转瞬间正确以拐点复位并反向累计、零速驻留不误复位。
3. `test_models_and_norm.py`：验证 `MLP-7`、`LSTM-2 (100/500)`、`LSTM-FCL (100/500)`、`Transformer (500)` 在 4 种消融模式下的输入输出张量形状、Xavier/零初始化状态，以及 Z-score 标准化/反标准化精确互逆。
4. `test_limopa.py`：验证 LIMOPA 支架位姿位于 $W_{\text{eff}}$ 球象限内、KD-tree 排序无遗漏重复、到达段与探索段速度比例符合规范。

### 7.2 实验结果表格与可视化图表（`results/`）
1. **完整消融对比表（对应 Table I）**：
   - 输出 `results/table1_ablation_full.csv` 与 `results/table1_ablation_full.md`（包含 `RBD` + 6 个网络变体 `MLP-7`、`LSTM-2 100`、`LSTM-2 500`、`LSTM-FCL 100`、`LSTM-FCL 500`、`Transformer 500` × 4 种特征/混合组合共 **25 行完整消融矩阵**，以及单独导出的与论文 Table I 15 行一一对应的子表 `results/table1_paper_subset.md`），涵盖 **训练集**、**LIMO 测试集**、**非 LIMO 正弦验证集** 上的 Joint 1–7 各关节 MSE 与 Joint Avg. MSE。
2. **核心论文复现图表**：
   - `results/fig1_joint_hysteresis.png`：7 关节周期线性 LIMO 轨迹下的原始/滤波力矩滞回环与换向背隙特征图（对应 **Fig. 1**）；
   - `results/fig3_excitation_trajectory.png`：RBD 辨识优化激励轨迹的笛卡尔末端路径与关节角时序图（对应 **Fig. 3**）；
   - `results/fig5_6_limopa_overview.png`：LIMOPA 轨迹笛卡尔/关节空间分布与 $(q, \dot{q}, r, \tau)$ 动态空间覆盖图（对应 **Fig. 5 & Fig. 6**）；
   - `results/fig7_torque_predictions_j2_j7.png`：LIMO 测试轨迹段上 **Joint 2**（高重力动态范围）与 **Joint 7**（无重力耦合、纯摩擦滞回主导）在方向反转拐点处各模型预测力矩与滤波实测力矩对比图（对应 **Fig. 7**）；
   - `results/fig8_lstm_fcl_hyperparam_ablation.png`：`LSTM-FCL 500 with tau_RBD, r` 在层数（1 vs 2 层）与隐层宽度（15 / 35 / 55）组合下的训练集、LIMO 测试集、非 LIMO 验证集平行坐标 MSE 消融对比图（对应 **Fig. 8**）。
