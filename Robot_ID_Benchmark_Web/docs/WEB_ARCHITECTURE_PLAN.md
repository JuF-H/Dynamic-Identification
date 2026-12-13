# 本地机器人辨识多算法同台对比 Web 平台架构方案（WEB ARCHITECTURE PLAN）

**项目目录**: `Robot_ID_Benchmark_Web/`  
**运行环境约束**: 严格限定在现有 `py311` Conda 环境（`D:\Softwares\anaconda3\envs\py311`），绝不触碰 `base`、`zotero-*`、`p2t` 等其他环境。  
**技术栈**: Python 3.11 + Streamlit + Plotly + Pandas + NumPy / SciPy / Scikit-Learn / CVXPY + PyYAML / Pydantic。

---

## 1. 环境现状扫描与依赖核查

已完成对工作空间及 `py311` Conda 环境的非侵入式扫描：
- **已就绪核心库（`py311` 环境内已安装）**：`numpy`, `scipy`, `pandas`, `scikit-learn`, `cvxpy`, `pyyaml`, `plotly`, `pydantic`。
- **待补充 Web 框架**：`py311` 环境中当前尚未安装 `streamlit`（仅缺此一项）。在您确认本方案进入**第二步**后，将仅针对 `py311` 的 `pip` 执行单包安装：  
  `D:\Softwares\anaconda3\envs\py311\python.exe -m pip install streamlit`（不影响任何已有科学计算包版本，更不触碰其他 Conda 环境）。

---

## 2. 模块化目录架构设计

严格禁止堆砌单文件代码，`Robot_ID_Benchmark_Web/` 按“文档层 — 公共核心层 — 配置层 — 算法插件发现层 — UI 视图层 — 缓存与结果层”六层解耦组织：

```text
Dynamic Identification/
├── Han_2020_Dynamic_ID/                  # 已复现论文 1（保留全部原核心逻辑与测试）
│   └── src/
│       ├── ... (原有模块保持向后兼容，扩展支持 RobotConfig / Standard CSV)
│       └── unified_adapter.py            # [新增] Han2020UnifiedAlgorithm 标准接口实现
│
├── Ahmadieh_2023_Static_Friction/        # 已复现论文 2（保留全部原核心逻辑与测试）
│   └── src/
│       ├── ... (原有模块保持向后兼容，扩展支持 RobotConfig / Standard CSV)
│       └── unified_adapter.py            # [新增] Ahmadieh2023UnifiedAlgorithm 标准接口实现
│
└── Robot_ID_Benchmark_Web/               # [新建] 统一基准与本地 Web 对比平台
    ├── app.py                            # Streamlit Web 启动总入口（页面路由、全局 SessionState 初始化）
    ├── docs/
    │   ├── DATA_INTERFACE_STANDARD.md    # 全项目统一数据与算法接口标准规范
    │   └── WEB_ARCHITECTURE_PLAN.md      # 本架构设计文档
    ├── configs/
    │   ├── foxbot_a05_2.yaml             # Han 2020 Foxbot A-05-2 标准配置
    │   ├── ur5_standard.yaml             # Ahmadieh 2023 UR5 标准配置
    │   ├── custom_lab_robot_template.yaml# 实验室自定义机械臂配置模板
    │   └── algorithm_registry.yaml       # 外部论文项目算法适配器注册清单
    ├── core/
    │   ├── __init__.py
    │   ├── data_models.py                # StandardRobotDataset 数据容器与 CSV 读写转换
    │   ├── validator.py                  # 列名/物理单位/NaN/自由度匹配校验器 & 诊断报告生成
    │   ├── preprocessing.py              # 动态零相位 Butterworth 滤波求导降采样 + 静态稳态驻留提取器
    │   ├── robot_config.py               # RobotConfig 模型、YAML/JSON 序列化、电流<->力矩双向解析换算
    │   ├── kinematics_common.py          # 通用 MDH / SDH 正运动学、数值基参数 QR 降维与重力回归基工具
    │   ├── algorithm_base.py             # BaseIDAlgorithm 抽象基类、FitSummary、PredictionResult
    │   ├── registry.py                   # @register_algorithm 装饰器与跨目录插件自动扫描加载器
    │   ├── metrics.py                    # BenchmarkMetrics (RMSE, MAE, MaxError, R^2, NRMSE) 统一计算
    │   └── exporter.py                   # 实验对比报告 (Markdown/JSON) 与多算法预测曲线 CSV 导出器
    ├── plugins/                          # 后续自研轻量算法或单文件基线算法可直接拖入此目录自动识别
    │   └── __init__.py
    ├── ui/
    │   ├── __init__.py
    │   ├── state_manager.py              # Streamlit st.session_state 状态管理与内置演示数据集一键加载
    │   ├── page_data_import.py           # 页面 1：数据导入、内置基准加载、格式校验、滤波/稳态预处理与波形预览
    │   ├── page_robot_algo_config.py     # 页面 2：机器人 DH/驱动参数在线表格编辑保存 & 算法动态超参数表单
    │   └── page_benchmark_board.py       # 页面 3：多算法并发/顺序运行、定量指标汇总表、Plotly 交互叠加看板与导出
    ├── data_cache/                       # 存放网页上传与预处理后的实验室标准 CSV 数据及内置转换样本
    ├── results/                          # 存放每次 Benchmark 导出的对比表格、参数 JSON 与预测序列 CSV
    └── tests/
        └── test_end_to_end_benchmark.py  # 平台核心层 + Han 2020 & Ahmadieh 2023 统一接口端到端回归测试
```

---

## 3. 核心公共层（`core/`）关键机制设计

### 3.1 数据加载、自动校验与双模式预处理（`validator.py` & `preprocessing.py`）
1. **智能校验与人性化报错**：上传 CSV 后自动检测自由度 `dof`（通过匹配 `q1..qn` 列数），检查与当前选定 `RobotConfig.dof` 是否一致；检测是否存在角度制疑似误传（例如 $\max |q_j| > 4\pi$ 时发出弧度/角度单位预警提示，并提供“一键 `deg -> rad` 转换”可选辅助工具，转换后落盘仍严格遵循 `rad` 标准）。
2. **双模式一键预处理**：
   - **动态轨迹滤波求导模式**：复用并泛化 Han 2020 的零相位 `filtfilt` Butterworth 低通滤波器（可调阶数、截止频率 Hz、降采样倍率）+ 二阶中心差分计算 `dq`, `ddq`。
   - **静态稳态提取模式**：复用并泛化 Ahmadieh 2023 的速度/加速度双阈值驻留检测器（可调 `vel_tol`, `acc_tol`, `samples_per_pose`）与路点跳变聚类 `infer_pose_clusters`。
3. **内置演示数据集一键直达**：除了上传实验室外部 CSV，系统在 `data_cache/` 自动桥接两篇已复现论文的数据集（Han 2020 Foxbot 5000/4000 点动态轨迹、Han 2020 1 kHz 原始电流模板、Ahmadieh 2023 Nottingham UR5 真实静态数据与合成 UR5 数据），方便开箱即用验证。

### 3.2 跨构型兼容与前两篇论文无损重构策略
当用户在 Web 端将**实验室自定义机器人（非 Foxbot、非 UR5 的新 DH 参数）**的数据喂给 Han 2020 或 Ahmadieh 2023 算法时，适配器应具备通用泛化能力，而非硬编码死锁在原论文单一构型上：
- **`Han2020UnifiedAlgorithm` 泛化设计**：
  - 当检测到 `robot_config.robot_id == "foxbot_a05_2"` 时，精确调用论文附录推导的 `66 -> 40` 解析双射矩阵 $G$（与论文 Table VI 的 58 个基参数一一对应，支持全部 Method 1~4 及 LMI-SDP 物理可行性约束）。
  - 当用于任意其他 $n$ 自由度/自定义 DH 参数机器人时，利用通用 Newton-Euler 标准惯性回归矩阵 $W_s \in \mathbb{R}^{M \times n \times 11n}$ 结合 **数值 QR 列主元分解（Numerical Base Parameter Reduction）** 自动提取满秩最小惯性基参数集，无缝衔接原有的三环嵌套迭代（协方差白化 $\Omega$ + T类/Huber 抗差重加权 $W$ + 内点法非线性摩擦指数 $\alpha$ 辨识）。
- **`Ahmadieh2023UnifiedAlgorithm` 泛化设计**：
  - 当构型为 UR5 标准 DH 时，精确使用论文公式 (15) 的 12 维解析三角重力基 $\phi_1 \dots \phi_6$。
  - 当用于任意自定义 DH 构型（或当测试集包含动态速度项时），通过 `RobotConfig` 的 DH 参数自动构建各连杆位姿变换与通用重力势能雅可比回归基 $\Phi_g(\mathbf{q})$，衔接原有的 Stage 1 五种线性回归（默认最优 WLS 含参数不确定度估计）+ Stage 2 解析雅可比 LM-MLPNN 位置相关静摩擦补偿网络。

### 3.3 算法自动发现与动态表单机制（`registry.py`）
- 启动时 `AlgorithmRegistry.discover_all()` 自动执行两步扫描：
  1. 读取 `configs/algorithm_registry.yaml` 中声明的工作空间外部模块路径（如 `Han_2020_Dynamic_ID.src.unified_adapter` 和 `Ahmadieh_2023_Static_Friction.src.unified_adapter`）；
  2. 动态扫描 `Robot_ID_Benchmark_Web/plugins/*.py` 下的所有插件脚本。
- 支持**同一算法多实例对比**：在对比看板中，用户不仅可以对比 `Han 2020` vs. `Ahmadieh 2023`，还可以同时勾选例如 `Han 2020 (Method 1 线性摩擦)`、`Han 2020 (Method 2+BPFC 非线性摩擦+物理约束)` 与 `Ahmadieh 2023 (WLS + LM-MLPNN)` 进行多组超参数/消融同台竞技。

---

## 4. Web 前端三大功能模块交互设计（`ui/`）

采用顶部状态栏（显示当前激活数据集、当前机器人配置、已选对比算法数）+ 左侧导航栏切换三大工作台页面：

### 页面 1：数据导入与预处理（`ui/page_data_import.py`）
- **数据源选择**：支持拖拽上传实验室 `.csv` 文件，或从下拉框一键加载工作空间内置标准数据集（支持分别指定 **训练集 CSV** 与独立的 **测试/验证集 CSV**，或对单文件按比例/按路点自动划分 Train/Test）。
- **合规校验面板**：实时展示 `DatasetValidator` 检查卡片（样本数 $M$、自由度 $n$、采样率、检测到的物理域 `tau`/`i`、缺失值检查、关节限位越界检查）。
- **一键预处理工作流**：
  - 选项卡 A *“原样加载（已预处理数据）”*
  - 选项卡 B *“动态轨迹滤波求导”*（在线调整 Butterworth 阶数、截止频率 Hz、降采样倍数，点击应用实时对比滤波前后波形）
  - 选项卡 C *“静态稳态样本提取”*（在线调整速度阈值、加速度阈值、每路点提取样本数，自动聚类 `pose_id`）
- **原始数据交互预览**：前 100 行 `st.dataframe` 表格预览 + Plotly 多子图交互波形（可切换查看关节位置 $q$、速度 $\dot{q}$、加速度 $\ddot{q}$、实测力矩 $\tau$、实测电流 $i$）。

### 页面 2：机器人与算法配置（`ui/page_robot_algo_config.py`）
- **左栏/上半区：机器人参数在线可视化编辑**：
  - 下拉选择内置配置（`Foxbot A-05-2`、`UR5`、`Custom Lab Robot`）或点击“新建机器人配置”。
  - 使用 `st.data_editor` 可编辑表格直接修改 **DH 参数表**（$\alpha, a, d, \theta_{\text{offset}}$）、**驱动换算系数表**（`motor_gain`, `gear_ratio`, `k1`, `k2`, `k0`）、**关节限位与标称质量**。
  - 修改后实时校验单调性与维度，支持“应用至当前会话”或“另存为 YAML 配置文件（写入 `configs/`）”，修改驱动系数后自动同步刷新数据集中的 `i <-> tau` 换算值。
- **右栏/下半区：待对比算法池与动态超参数面板**：
  - 展示注册表自动发现的所有算法卡片（标注类别 `动态`/`静态`、主物理域、论文出处）。
  - 支持将任意算法（或同一算法的不同参数配置，自定义实验别名）加入**“待运行对比队列”**，并根据该算法的 `get_param_schema()` 动态渲染滑块、数字框、下拉菜单等超参数控件。

### 页面 3：多算法运行与同台对比看板（`ui/page_benchmark_board.py`）
- **一键批量运行与进度反馈**：显示实时进度条与各算法当前阶段耗时日志，异常隔离（单个算法若因参数不当报错不会中断其他算法结果展示）。
- **物理评估域切换开关**：顶部提供单选切换 **`评估物理域：关节力矩 τ (N·m)`** 或 **`电机电流 i (A)`**，整页表格与图表即时联动切换。
- **定量对比表（Quantitative Leaderboard）**：
  - **全局汇总表**：对比各算法的 `Mean RMSE`、`Overall RMSE`、`Mean MAE`、`Max Abs Error`、`Mean R²`、`辨识耗时 (s)`、`推理耗时 (s)`、`参数量`，最优指标高亮标记。
  - **分关节明细矩阵表**：展开查看 `Joint 1 ~ Joint n` 上各算法的 `RMSE / MAE / Max Error / R²` 横向对比。
- **Plotly 交互式可视化看板（4 大核心视图 Tab）**：
  1. **真实值 vs. 多算法预测叠加曲线**：支持按关节选择（或 6 关节网格视图），支持框选局部放大（例如放大零速换向 Stribeck 区间或高加速度峰值段排查细节）、图例点击显隐单条算法曲线。
  2. **多算法残差时序与分布对比图**：叠加展示各算法预测残差 $e_j(t) = y_{\text{true}} - \hat{y}_{\text{pred}}$ 时序图及残差箱线图/直方图对比。
  3. **分关节误差柱状对比图**：直观展示各算法在每个关节上的 RMSE 与 Max Error 柱状对比。
  4. **辨识参数与收敛诊断视图**：查看各算法辨识出的物理基参数 $\hat{\pi}$（含标准差误差棒）、摩擦指数 $\hat{\alpha}$、LMI 最小特征值或 MLP 收敛损失曲线。
- **一键导出中心**：
  - 导出 **《多算法对比评估报告》**（`.md` + 汇总指标 `.csv` + 辨识参数 `.json`）；
  - 导出 **《测试集真实值与各算法预测/残差完整序列》**（标准 `.csv`，方便直接导入 Origin / MATLAB / Python 绘制论文发表级插图）；
  - 同时自动归档一份副本至 `Robot_ID_Benchmark_Web/results/<timestamp>_benchmark/`。

---

## 5. 第二步执行计划与验证标准（待您确认后启动）

在您审阅并确认 `DATA_INTERFACE_STANDARD.md` 与本架构方案后，我将按以下顺序严谨执行第二步：

1. **补充 `py311` 环境中的 `streamlit` 依赖**（仅限 `py311`，零改动其他环境）。
2. **开发 `Robot_ID_Benchmark_Web/core/` 与 `configs/` 公共底座**（实现 `RobotConfig`、`StandardRobotDataset`、双向换算、校验器、滤波/稳态预处理、评估指标与算法注册表）。
3. **重构 `Han_2020_Dynamic_ID` 与 `Ahmadieh_2023_Static_Friction` 外部接口并编写 `unified_adapter.py`**：
   - 运行 `Han_2020_Dynamic_ID/tests/` 全部原有 pytest 单元测试，确保 **100% 通过**；
   - 运行 `Ahmadieh_2023_Static_Friction/tests/` 全部原有 pytest 单元测试，确保 **100% 通过**。
4. **开发 `Robot_ID_Benchmark_Web/ui/` 与 `app.py` 完整前端界面**，并桥接生成可直接体验的标准格式示例 CSV 数据。
5. **运行平台端到端集成测试（`tests/test_end_to_end_benchmark.py`）** 及 Streamlit 无头启动冒烟测试，验证两个算法在同一套接口下完整跑通训练、预测、跨物理域换算、指标汇总与导出，最后向您交付完整的 Web 启动命令与使用说明。
