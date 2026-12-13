# 全项目统一数据与算法接口标准（DATA & INTERFACE STANDARD）

**版本**: `v1.0.0`  
**适用范围**: `Dynamic Identification` 工作空间下所有已复现论文项目（`Han_2020_Dynamic_ID`、`Ahmadieh_2023_Static_Friction`）、后续复现论文项目、自研改进算法模块，以及 `Robot_ID_Benchmark_Web/` 本地 Web 对比平台。

---

## 1. 设计目标与核心契约

为解决不同机器人动力学/静力学辨识论文在**数据列名不一致**（如三文件无表头 CSV vs. 单文件带表头 CSV）、**观测物理量不一致**（关节力矩 $\tau$ vs. 电机电流 $i$）、**运动学约定不一致**（Modified DH vs. Standard DH）以及**算法调用入口碎片化**的问题，本标准建立以下三层统一契约：

1. **统一观测数据契约（Unified CSV & `StandardRobotDataset`）**：兼容连续动态激励轨迹数据（1 kHz 原始采样 / 100 Hz 滤波降采样）与准静态稳态路点驻留数据（如 125 Hz 驻留提取），支持电流 $i$ 与关节力矩 $\tau$ 双向自动物理换算。
2. **统一机器人模型配置契约（YAML/JSON & `RobotConfig`）**：标准化表达任意 $n$ 自由度串联机械臂的 DH 参数（支持 `modified` 与 `standard` 两种约定并内置统一正向运动学/数值重力回归器）、惯性先验、关节限位、采样率与线/非线性电流-力矩转换模型。
3. **统一辨识算法接口契约（`BaseIDAlgorithm` + 自动发现注册表）**：所有算法实现统一的 `fit(train_data, robot_config, algo_params)`、`predict(test_data, robot_config)` 与 `get_param_schema()` 接口。新增论文复现或自研算法只需继承基类并添加 `@register_algorithm` 装饰器，无需修改 Web 前端代码即可自动挂载展示。

---

## 2. 标准数据输入格式规范（Unified CSV Format）

所有导入 Web 平台或通过各项目统一加载器读取的实验/仿真数据，均采用 **UTF-8 编码、带表头（Header）的单文件 CSV 格式**。设机械臂自由度为 $n$（如 6 轴机械臂 $n=6$，$j \in \{1, \dots, n\}$）。

### 2.1 标准列名、物理含义与法定单位

> **硬性规定**：所有角度量必须使用弧度制（`rad`, `rad/s`, `rad/s^2`），禁止在标准 CSV 中混用角度制（`deg`）；力矩统一为牛·米（`N·m`），电机电流统一为安培（`A`）。

| 字段类别 | 标准列名（$j=1\dots n$） | 物理量符号 | 法定物理单位 | 动态轨迹模式 | 静态稳态模式 | 说明与缺失自动补全规则 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **时间戳** | `time` | $t$ | `s` | **必填**（若缺省按 `1/fs_hz` 生成） | 选填（缺省按样本序号 $\times \Delta t$ 生成） | 单调非递减浮点秒数，从 $0$ 或采集起始时刻开始 |
| **关节位置** | `q1`, `q2`, ..., `qn` | $q_j$ | `rad` | **必填** | **必填** | 机械臂关节侧实测编码器角度（不含 DH `theta_offset`） |
| **关节速度** | `dq1`, `dq2`, ..., `dqn` | $\dot{q}_j$ | `rad/s` | 条件必填（原始高频日志可省） | 选填（缺省自动填 `0.0`） | 动态模式下若缺省，由预处理模块经零相位低通滤波+中心差分自动求导生成 |
| **关节加速度** | `ddq1`, `ddq2`, ..., `ddqn` | $\ddot{q}_j$ | `rad/s^2` | 条件必填（原始高频日志可省） | 选填（缺省自动填 `0.0`） | 动态模式下若缺省，由预处理模块经二阶中心差分自动求导生成 |
| **实测关节力矩** | `tau1`, `tau2`, ..., `taun` | $\tau_j$ | `N·m` | **`tau` 与 `i` 至少提供一组** | **`tau` 与 `i` 至少提供一组** | 关节输出端力矩；若仅提供电流 `i`，按 `RobotConfig` 自动换算生成 |
| **实测电机电流** | `i1`, `i2`, ..., `in` *(兼容别名 `current1..n`)* | $i_j$ | `A` | **`tau` 与 `i` 至少提供一组** | **`tau` 与 `i` 至少提供一组** | 驱动器实测相电流/交轴电流；若仅提供力矩 `tau`，按单调反函数自动换算生成 |
| **姿态/路点编号** | `pose_id` | $c_k$ | 无量纲整数 | 选填（动态轨迹默认填 `-1` 或运动段号） | 选填（缺省自动按跳变阈值聚类推断） | 静态多路点重复采样中标识同一驻留姿态（用于 WLS 异方差估计），从 `0` 开始编号 |
| **仿真无噪真值（扩展）** | `tau_clean1..n` / `i_grav1..n` / `i_fric1..n` | $\tau_{\text{true}}$ | `N·m` / `A` | 选填 | 选填 | 仅在合成基准数据集中提供，用于计算相对真值的纯净误差，不影响实际实验数据导入 |

### 2.2 数据模式判定与预处理流水线

系统加载 CSV 后，校验器 `DatasetValidator` 自动识别并支持以下三种标准工作流：

1. **已预处理动态数据集（`mode = "dynamic_preprocessed"`）**  
   - 特征：CSV 同时包含 `q1..qn`, `dq1..dqn`, `ddq1..ddqn` 以及 `tau1..taun`（或 `i1..in`）。  
   - 典型场景：Han 2020 的 100 Hz 训练集/交叉验证集 CSV。直接校验有限值（无 `NaN`/`Inf`）并补全对偶的 `i` 或 `tau`。
2. **原始高频动态硬件日志（`mode = "dynamic_raw"`）**  
   - 特征：CSV 仅包含 `time`, `q1..qn` 与 `i1..in`（或 `tau1..taun`），缺少 `dq` 或 `ddq`；或者用户在 Web 端开启**“动态滤波求导与降采样”**开关。  
   - 标准处理：零相位 Butterworth 低通滤波（默认 4 阶，截止频率 `cutoff_hz = 6.0 Hz`，可配置）$\rightarrow$ 二阶中心差分计算 $\dot{q}, \ddot{q}$ $\rightarrow$ 可选去边界垫片与整数倍降采样（如 `1000 Hz -> 100 Hz`）。
3. **静态/准静态稳态数据集（`mode = "static_steady_state"`）**  
   - 特征：用于重力与静摩擦分离（如 Ahmadieh 2023 UR5 数据集）。  
   - 若输入为已提取的稳态点（$\dot{q} \approx 0$ 或无 `dq`/`ddq` 列）：自动补齐 `dq = 0`, `ddq = 0`；若无 `pose_id` 列，自动按相邻样本欧氏跳变阈值 $\|\mathbf{q}_k - \mathbf{q}_{k-1}\|_2 > \epsilon_{\text{jump}}$（默认 `0.01 rad`）聚类生成 `pose_id`。  
   - 若输入为连续采集的运动-驻留原始日志且用户在 Web 端开启**“静态稳态样本提取”**开关：自动按 $|\dot{q}_j| \le \text{vel\_tol}$（默认 `1e-4 rad/s`）且 $|\ddot{q}_j| \le \text{acc\_tol}$（默认 `5e-3 rad/s^2`）截取每个路点中间稳定窗口的 `samples_per_pose`（默认 `10`）个连续样本并赋予递增 `pose_id`。

### 2.3 电流 $i$ 与力矩 $\tau$ 的双向自动换算逻辑

为确保**基于力矩域建模的算法**（如 Han 2020）和**基于电流域建模的算法**（如 Ahmadieh 2023）可以在**同一份数据集上同台运行与公平对比**，标准统一采用如下关节级机电耦合模型（涵盖线性传动增益与二次磁饱和非线性）：

$$\tau_j(i_j) = k_{2,j} \, i_j^2 \operatorname{sign}(i_j) + k_{1,j} \, i_j + k_{0,j}, \quad j = 1, \dots, n$$

- **特例 1（线性电机力矩常数 + 减速比，如 Foxbot A-05-2）**：  
  令 $k_{2,j} = 0,\; k_{0,j} = 0,\; k_{1,j} = K_{t,j} \cdot N_{\text{gear},j}$（其中 $K_{t,j}$ 为电机力矩增益 $\text{N\cdot m/A}$，$N_{\text{gear},j}$ 为减速器传动比），上式退化为标准线性关系 $\tau_j = (K_{t,j} N_{\text{gear},j}) i_j$。
- **特例 2（二次非线性电流-力矩关系，如 UR5 谐波传动关节）**：  
  配置 $k_{1,j} > 0,\; k_{2,j} \ge 0$ 及零偏 $k_{0,j}$，对应 Ahmadieh 2023 论文公式 (16)。

**双向自动换算规则**：
1. **仅有电流 `i1..in`、缺失 `tau1..taun` 时（`i -> tau` 正向换算）**：  
   直接按上式逐关节计算 `tau[:, j] = k2[j] * (i[:, j]**2) * sign(i[:, j]) + k1[j] * i[:, j] + k0[j]`。
2. **仅有力矩 `tau1..taun`、缺失 `i1..in` 时（`tau -> i` 严格单调求逆）**：  
   要求配置满足物理单调性条件 $k_{1,j} > 0,\; k_{2,j} \ge 0$。令 $\Delta \tau_j = \tau_j - k_{0,j}$：  
   - 当 $k_{2,j} < 10^{-12}$（线性模式）时：$i_j = \Delta \tau_j / k_{1,j}$；  
   - 当 $k_{2,j} \ge 10^{-12}$（二次模式）时：解析求根
     $$i_j = \operatorname{sign}(\Delta \tau_j) \cdot \frac{-k_{1,j} + \sqrt{k_{1,j}^2 + 4 k_{2,j} |\Delta \tau_j|}}{2 k_{2,j}}$$
3. **两者同时存在时**：保留实测原值，不做覆盖（校验器仅检查量级合理性并在元数据中标记 `tau_source="measured"`, `i_source="measured"`）。

### 2.4 内存标准数据结构 `StandardRobotDataset`

CSV 加载并校验通过后，在 Python 内存中统一封装为 `core.data_models.StandardRobotDataset` 对象传递给所有算法：

```python
@dataclass
class StandardRobotDataset:
    time: np.ndarray               # (M,) float64, unit: s
    q: np.ndarray                  # (M, n) float64, unit: rad
    dq: np.ndarray                 # (M, n) float64, unit: rad/s
    ddq: np.ndarray                # (M, n) float64, unit: rad/s^2
    tau: np.ndarray                # (M, n) float64, unit: N·m (measured or converted)
    current: np.ndarray            # (M, n) float64, unit: A   (measured or converted)
    pose_id: np.ndarray            # (M,) int64, >=0 for static pose clusters, -1 if dynamic continuous
    dof: int                       # n
    fs_hz: float                   # effective sampling rate in Hz
    data_mode: str                 # "dynamic" | "static"
    native_domain: str             # "torque" | "current" | "both" (记录原始CSV提供的物理域)
    dataset_name: str = "unnamed"
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # e.g., tau_clean, true_gravity_currents
```

---

## 3. 标准机器人配置文件格式规范（YAML / JSON）

机器人本体参数统一存放在 `Robot_ID_Benchmark_Web/configs/*.yaml`（同时兼容 `.json`），并在内存中映射为 `RobotConfig` 数据模型。

### 3.1 DH 约定明确声明

由于不同文献使用不同的 DH 坐标系定义（例如 **Han 2020 Foxbot** 使用 Craig **Modified DH (MDH)**，而 **Ahmadieh 2023 UR5** 使用 **Standard DH (SDH)**），配置文件通过 `dh_convention` 字段显式区分：
- `"modified"` (Craig MDH): $T_{j-1, j} = \operatorname{Rot}_x(\alpha_j)\operatorname{Trans}_x(a_j)\operatorname{Rot}_z(q_j + \theta_{\text{offset},j})\operatorname{Trans}_z(d_j)$
- `"standard"` (Classic SDH): $T_{j-1, j} = \operatorname{Rot}_z(q_j + \theta_{\text{offset},j})\operatorname{Trans}_z(d_j)\operatorname{Trans}_x(a_j)\operatorname{Rot}_x(\alpha_j)$

`core` 层提供通用的 MDH 与 SDH 齐次变换与 Newton-Euler / 势能偏导运动学工具，使算法可跨构型泛化。

### 3.2 标准 YAML 字段结构示例（以 6 轴机械臂为例）

```yaml
schema_version: "1.0"
robot_id: "foxbot_a05_2"
robot_name: "Foxbot A-05-2 (6-DoF Industrial Arm)"
description: "Reference robot from Han et al. (IEEE T-RO 2020)"
dof: 6
dh_convention: "modified"          # 可选: "modified" (Craig MDH) | "standard" (Classic SDH)
sampling_rate_hz: 1000.0           # 原始控制器采样频率 (Hz)
gravity_vec_mps2: [0.0, 0.0, -9.81] # 基坐标系 {0} 下的重力加速度矢量 (m/s^2)

# 1. DH 参数表 (长度必须严格等于 dof，单位: m, rad)
dh_parameters:
  - joint: 1
    name: "joint_1"
    alpha_rad: 0.0
    a_m: 0.0
    d_m: 0.360
    theta_offset_rad: 0.0
    joint_type: "revolute"
  - joint: 2
    name: "joint_2"
    alpha_rad: -1.5707963267948966
    a_m: 0.075
    d_m: 0.0
    theta_offset_rad: -1.5707963267948966
    joint_type: "revolute"
  # ... joint 3 ~ 6

# 2. 电机电流-关节力矩转换参数:
#    tau_j = k2_j * i_j^2 * sign(i_j) + k1_j * i_j + k0_j
#    支持两种等价填写方式:
#    (A) 填写 motor_gain_nm_per_a 与 gear_ratio，系统在 k1 未显式覆盖时自动计算 k1 = motor_gain * gear_ratio
#    (B) 直接指定多项式系数 k1_nm_per_a, k2_nm_per_a2, k0_nm
drive_parameters:
  mode: "linear_gain_gear"         # "linear_gain_gear" | "quadratic_polynomial"
  motor_gain_nm_per_a: [4.75, 4.75, 4.75, 1.1875, 1.1875, 1.1875]
  gear_ratio: [120.0, 120.0, 120.0, 80.0, 80.0, 50.0]
  k1_nm_per_a: [570.0, 570.0, 570.0, 95.0, 95.0, 59.375]
  k2_nm_per_a2: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  k0_nm: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# 3. 关节运动学与安全限位 (单位: rad, rad/s, rad/s^2, N·m, A)
joint_limits:
  q_min_rad: [-2.60, -1.65, -2.00, -2.70, -1.85, -3.00]
  q_max_rad: [2.60, 1.65, 2.00, 2.70, 1.85, 3.00]
  dq_max_rad_s: [3.00, 3.00, 3.20, 3.80, 3.80, 4.50]
  ddq_max_rad_s2: [8.00, 8.00, 9.00, 11.0, 11.0, 14.0]

# 4. 连杆标称质量、质心与惯性先验参数 (CAD / 手册先验，选填，供需要标称质量的算法或仿真使用)
nominal_inertials:
  has_prior: false
  links:
    - link: 1
      mass_kg: 0.0
      com_m: [0.0, 0.0, 0.0]                        # 连杆局部坐标系下质心 r_c = [cx, cy, cz] (m)
      inertia_origin_kgm2: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] # [XX, XY, XZ, YY, YZ, ZZ] about link frame origin
      rotor_inertia_kgm2: 0.0                       # 折算至关节侧的转子转动惯量 Ia
    # ... link 2 ~ 6
```

内置模板清单（存放于 `Robot_ID_Benchmark_Web/configs/`）：
1. `foxbot_a05_2.yaml`：Han 2020 论文 6 轴工业臂完整配置（Modified DH + 电机增益/减速比）。
2. `ur5_standard.yaml`：Ahmadieh 2023 论文 UR5 6 轴协作臂配置（Standard DH + 连杆标称质量 + 电流-力矩名义换算系数）。
3. `custom_lab_robot_template.yaml`：实验室自定义机械臂空白注释模板，可在 Web 表格直接编辑另存。

---

## 4. 标准算法调用接口契约（Unified Algorithm API）

所有接入本项目的辨识算法必须继承 `core.algorithm_base.BaseIDAlgorithm`，并严格遵守以下输入输出契约。

### 4.1 抽象基类定义

```python
class BaseIDAlgorithm(ABC):
    # 类元数据属性（用于 Web 界面展示、分组与适用性提示）
    algo_id: str = ""                 # 全局唯一标识符，如 "han_2020_m2_bpfc"
    algo_name: str = ""               # Web 显示名称，如 "Han 2020 (Method 2 + BPFC)"
    paper_ref: str = ""               # 论文出处引用说明
    category: str = "dynamic"         # "dynamic" (全动力学) | "static" (静力学/重力+静摩擦) | "hybrid"
    primary_domain: str = "torque"    # 算法内部主辨识域: "torque" (N·m) | "current" (A)

    @classmethod
    @abstractmethod
    def get_param_schema(cls) -> dict[str, dict[str, Any]]:
        """返回算法超参数 JSON Schema 描述，Web 前端据此自动渲染动态配置表单。
        格式示例:
        {
            "method_variant": {
                "type": "select", "label": "辨识方法变体",
                "options": ["method_1", "method_2", "method_3", "method_4", "method_2_bpfc"],
                "default": "method_2_bpfc", "help": "论文 Table IV-IX 中的变体"
            },
            "t_threshold": {
                "type": "float", "label": "T类权重截断阈值",
                "default": 3.0, "min": 1.5, "max": 5.0, "step": 0.1
            }
        }
        """

    @abstractmethod
    def fit(
        self,
        train_data: StandardRobotDataset,
        robot_config: RobotConfig,
        algo_params: dict[str, Any] | None = None,
    ) -> FitSummary:
        """在训练集上执行参数辨识/网络训练，内部保存训练好的模型状态并返回 FitSummary。"""

    @abstractmethod
    def predict(
        self,
        test_data: StandardRobotDataset,
        robot_config: RobotConfig,
    ) -> PredictionResult:
        """在任意测试集/验证集上执行前向预测，同时输出力矩域与电流域预测及残差。"""
```

### 4.2 标准返回结果结构

#### (1) 辨识摘要 `FitSummary`（由 `fit()` 返回）
| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `algo_id` / `algo_name` | `str` | 算法标识与可读名称 |
| `fit_time_sec` | `float` | 辨识/训练总耗时（秒） |
| `num_parameters` | `int` | 辨识总自由参数个数（如 Han 2020 为 `58 + 6 = 64`；Ahmadieh 2023 为 `Stage1 线性参数 + 6*741 MLP 参数`） |
| `identified_params` | `dict[str, Any]` | 结构化参数字典（如 `{"base_pi": ..., "alpha": ..., "param_names": ..., "param_std": ...}`），供 Web 参数表和 JSON/CSV 导出 |
| `convergence_info` | `dict[str, Any]` | 迭代次数、损失下降曲线、LMI 物理可行性检验结果等诊断元数据 |
| `train_metrics_torque` | `BenchmarkMetrics` | 训练集在力矩域（`N·m`）上的统一评估指标 |
| `train_metrics_current` | `BenchmarkMetrics` | 训练集在电流域（`A`）上的统一评估指标 |

#### (2) 预测与对比结构 `PredictionResult`（由 `predict()` 返回）
> **跨物理域同台对比机制**：若某算法原生预测力矩 $\hat{\tau}$（如 Han 2020），其 `predict()` 输出 $\hat{\tau}$ 后自动调用 `robot_config.torque_to_current(tau_pred)` 填充 $\hat{i}$；若某算法原生预测电机电流 $\hat{i}$（如 Ahmadieh 2023），则输出 $\hat{i}$ 后自动调用 `robot_config.current_to_torque(i_pred)` 填充 $\hat{\tau}$。由此支持用户在 Web 看板上一键切换**“按关节力矩 (N·m) 对比”**或**“按电机电流 (A) 对比”**。

| 字段名 | 类型 / 维度 | 物理单位 | 说明 |
| :--- | :--- | :---: | :--- |
| `algo_id` / `algo_name` | `str` | - | 算法标识与名称 |
| `predict_time_sec` | `float` | `s` | 推理耗时 |
| `tau_pred` | `np.ndarray (M, n)` | `N·m` | 各关节总预测力矩 $\hat{\tau}$ |
| `tau_residual` | `np.ndarray (M, n)` | `N·m` | 力矩残差 $e_\tau = \tau_{\text{meas}} - \hat{\tau}$ |
| `current_pred` | `np.ndarray (M, n)` | `A` | 各关节总预测电流 $\hat{i}$ |
| `current_residual` | `np.ndarray (M, n)` | `A` | 电流残差 $e_i = i_{\text{meas}} - \hat{i}$ |
| `components` | `dict[str, np.ndarray]` | `N·m` / `A` | 可选分项预测（如 `tau_inertial`, `tau_friction`, `current_gravity`, `current_friction`），用于物理可解释性拆解图 |
| `metrics_torque` | `BenchmarkMetrics` | `N·m` | 测试集力矩域各关节与全局评估指标 |
| `metrics_current` | `BenchmarkMetrics` | `A` | 测试集电流域各关节与全局评估指标 |

#### (3) 统一评估指标结构 `BenchmarkMetrics`
统一由 `core.metrics.evaluate_predictions(y_true, y_pred)` 计算，杜绝各算法指标口径不一：
- **分关节数组 `(n,)`**：`rmse_per_joint`, `mae_per_joint`, `max_abs_err_per_joint`, `r2_per_joint`, `nrmse_pct_per_joint`（按峰峰值或标准差归一化）。
- **全局汇总标量**：`mean_rmse`（各关节 RMSE 算术均值）、`overall_rmse`（全矩阵展平均方根）、`mean_mae`、`global_max_abs_err`、`mean_r2`。

---

## 5. 前两篇复现论文的接口重构映射规范

在不改动任何核心数学求解器（LMI-SDP、三环 IRLS、WLS 异方差回归、解析雅可比 LM-MLPNN）且**100% 保持原有 pytest 单元测试与复现脚本兼容**的前提下，为两篇项目新增统一标准适配入口：

| 维度 | `Han_2020_Dynamic_ID` | `Ahmadieh_2023_Static_Friction` |
| :--- | :--- | :--- |
| **保留核心模块** | `kinematics_dh.py`, `dynamics_regressor.py`, `iterative_identifier.py`, `lmi_sdp_solver.py`, `friction_model.py`, `weight_functions.py` | `ur5_kinematics_gravity.py`, `stage1_linear_regression.py`, `stage2_mlp_friction.py` |
| **数据与配置接口重构** | 在 `src/dataset_io.py` 与 `src/kinematics_dh.py` 中增加 `from_robot_config(robot_config)` 和 `from_standard_dataset(dataset)` 转换方法；支持通用 `n_dof` / 自定义 MDH 参数注入（当构型为 6 轴 Foxbot 类时走原 58 维基参数或通用 QR 数值基参数降维，对任意实验室 6 轴/n 轴配置亦能稳健辨识） | 在 `src/data_loader.py` 与 `src/ur5_kinematics_gravity.py` 中增加 `from_robot_config(robot_config)` 与统一单文件标准 CSV 导入导出（同时保留原 Nottingham 三文件加载器供旧脚本使用）；支持由 `RobotConfig` 的 DH 参数自动构建重力回归矩阵（UR5 走解析式 Eq. 15，通用实验室机械臂支持数值势能梯度基或符号三角基回退） |
| **统一算法封装入口** | 新增 `Han_2020_Dynamic_ID/src/unified_adapter.py` 实现 `Han2020UnifiedAlgorithm(BaseIDAlgorithm)` | 新增 `Ahmadieh_2023_Static_Friction/src/unified_adapter.py` 实现 `Ahmadieh2023UnifiedAlgorithm(BaseIDAlgorithm)` |
| **Web 可调超参数** | `method_variant` (`Method 1/2/3/4/2+BPFC`), `t_threshold`, `huber_h`, `tol_l1/l2/l3`, `max_iter_l1/l2/l3` | `stage1_method` (`WLS/LS/Ridge/LASSO/ElasticNet`), `ridge_alpha`, `enable_stage2_mlp` (`bool`), `mlp_architecture`, `lm_epochs`, `lm_dampfac`, `seed` |

---

## 6. 新算法接入清单（Checklist for Future Algorithms）

后续复现第 3、4 篇论文或接入您自己提出的新算法时，只需按以下 **4 步清单**操作，即可在 10 分钟内挂载至 Web 平台同台对比：

1. **创建算法适配器文件**  
   在您的新论文目录（如 `My_2027_Proposed_ID/src/unified_adapter.py`）或 `Robot_ID_Benchmark_Web/algorithms/` 下新建 Python 模块。
2. **继承 `BaseIDAlgorithm` 并声明元数据**  
   填写唯一的 `algo_id`、`algo_name`、`category`（`"dynamic"` / `"static"` / `"hybrid"`）和 `primary_domain`（`"torque"` / `"current"`）。
3. **实现 3 个标准方法**  
   - `get_param_schema()`: 返回超参数字典（支持 `int`, `float`, `bool`, `select`, `text` 五种控件类型），Web 自动生成调参面板；
   - `fit(train_data, robot_config, algo_params)`: 从 `train_data` 读取 `q, dq, ddq, tau, current, pose_id`，从 `robot_config` 读取 DH 与驱动参数完成训练，返回 `FitSummary`；
   - `predict(test_data, robot_config)`: 计算预测曲线并调用基类辅助方法 `self._build_prediction_result(...)` 自动补齐对偶域换算、残差与 `BenchmarkMetrics`。
4. **注册算法以供自动发现**  
   在类定义上方添加 `@register_algorithm` 装饰器，并将模块路径加入 `Robot_ID_Benchmark_Web/configs/algorithm_registry.yaml`（或直接放入 `Robot_ID_Benchmark_Web/plugins/` 目录由系统启动时自动扫描导入）。刷新浏览器页面，新算法即刻出现在多算法对比勾选列表中。
