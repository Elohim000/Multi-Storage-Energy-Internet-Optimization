# Multi-Storage Energy Internet Optimization

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-reproducible_pipeline-success)
![Domain](https://img.shields.io/badge/domain-energy_internet-green)

基于光伏气象数据、典型/极端周场景、VMD 分解和差分进化算法的多储能容量优化与调度仿真项目。

本项目构建了一条完整的能源互联网实验链路：从原始光伏气象数据出发，自动生成典型周和极端周场景，使用 VMD 将净负荷分解为多个频段，再将不同频段分配给锂电池、液流电池、氢能、飞轮和超级电容，最终通过差分进化算法优化多储能系统的功率与容量配置。

![多场景整周调度结果](outputs/聚类极端周仿真结果.png)

## 项目亮点

- 从 `Data.xlsx` 自动识别时间列、光伏功率列和气象变量。
- 基于光伏-气象相关性筛选特征，减少无关气象变量对场景聚类的影响。
- 以完整周为样本，使用 KMeans 选取典型运行周。
- 补充极端低光伏、极端高光伏、极端高波动周，提高配置结果的鲁棒性。
- 使用 VMD 将净负荷分解为 5 个频段，并映射到不同响应特性的储能设备。
- 通过差分进化算法优化多储能功率和容量配置。
- 综合考虑投资、运维、氢燃料、碳排放、吞吐退化、SOC、LPSP 和分频跟踪惩罚。
- 所有实验结果统一输出到 `outputs/`，便于复现、检查和展示。

## 目录

- [项目概览](#项目概览)
- [技术路线](#技术路线)
- [储能分工](#储能分工)
- [项目结构](#项目结构)
- [环境安装](#环境安装)
- [快速开始](#快速开始)
- [输出文件](#输出文件)
- [参数配置](#参数配置)
- [结果预览](#结果预览)
- [当前限制](#当前限制)

## 项目概览

高比例光伏接入会带来明显的日内波动、季节差异和极端天气风险。单一储能设备通常难以同时覆盖长时能量平衡、中频功率平滑和高频扰动抑制。

本项目采用“场景生成 + 频域分解 + 多储能协同调度 + 容量优化”的建模方式，将不同时间尺度的净负荷波动分配给不同类型储能，从而得到更符合设备特性的容量配置结果。

核心问题可以概括为：

> 在典型与极端光伏运行场景下，如何配置多类型储能的功率和容量，使系统在满足可靠性约束的同时降低综合运行成本？

## 技术路线

```mermaid
flowchart LR
    A["Raw Data<br/>Data.xlsx"] --> B["Column Detection<br/>time / PV / weather"]
    B --> C["PV-Weather<br/>Correlation"]
    C --> D["Complete Week<br/>Construction"]
    D --> E["Weekly Feature<br/>Engineering"]
    E --> F["KMeans<br/>Representative Weeks"]
    E --> G["Extreme Week<br/>Selection"]
    F --> H["Scenario Set"]
    G --> H
    H --> I["Net Load<br/>VMD Decomposition"]
    I --> J["Cascaded EMS<br/>Dispatch"]
    J --> K["Differential Evolution<br/>Capacity Optimization"]
    K --> L["Excel Reports<br/>and Figures"]
```

实验流程分为三层：

| 层级 | 脚本 | 职责 |
| --- | --- | --- |
| 场景生成 | `SceneGenerator.py` | 相关性分析、完整周构造、KMeans 聚类、极端周筛选、VMD 分解 |
| 容量优化 | `SmartGridOptimizer.py` | 多储能容量优化、EMS 调度、成本计算、可靠性诊断 |
| 灵敏性分析 | `SensitivityAnalyzer.py` | 对关键模型参数进行扰动分析，观察结果稳定性 |

## 储能分工

VMD 将净负荷分解为 5 个频段。模型根据储能设备的响应速度和能量特性进行分工：

| VMD 分量 | 储能类型 | 作用 |
| --- | --- | --- |
| 低频 | H2 | 长时能量支撑 |
| 中低频 | VRB | 中低频能量调节 |
| 中频 | LFP | 常规功率平滑 |
| 高频 | FW | 快速波动抑制 |
| 超高频 | SC | 瞬时扰动响应 |

调度顺序：

```text
H2 -> VRB -> LFP -> FW -> SC
```

优化变量顺序：

```text
[P_LFP, E_LFP, P_VRB, E_VRB, P_H2, E_H2, P_FW, E_FW, P_SC, E_SC]
```

其中 H2 当前按外购氢燃料等效功率源建模，仅优化功率，储氢容量固定为 0。

## 项目结构

```text
.
├── Data.xlsx                         # 原始光伏与气象数据
├── SceneGenerator.py                 # 场景生成、聚类、极端周筛选、VMD 分解
├── SmartGridOptimizer.py             # 多储能容量优化与 EMS 调度
├── SensitivityAnalyzer.py            # 参数灵敏性分析
├── outputs/                          # 统一实验输出目录
├── 汇报/                              # 课程汇报材料
├── 容量优化配置实验.pptx              # 原始课程材料
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
```

`副本/`、`.venv/`、`.idea/`、`__pycache__/`、`Agents.md` 等本地文件已在 `.gitignore` 中排除。

## 环境安装

建议使用 Python 3.10 或更高版本。

```bash
git clone <your-repository-url>
cd <your-repository-name>
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

主要依赖包括：

| 依赖 | 用途 |
| --- | --- |
| `pandas` / `numpy` | 数据处理与数值计算 |
| `matplotlib` | 可视化输出 |
| `scikit-learn` | KMeans 聚类与标准化 |
| `scipy` | 差分进化优化 |
| `vmdpy` | VMD 变分模态分解 |
| `openpyxl` | Excel 读写 |

## 快速开始

### 1. 生成场景数据

```bash
python SceneGenerator.py
```

该步骤会生成场景数据和过程分析文件：

```text
outputs/scenarios_data.pkl
outputs/光伏气象相关性分析.xlsx
outputs/聚类周特征表.xlsx
outputs/聚类与极端周场景信息.xlsx
outputs/聚类代表周与极端周光伏曲线.png
```

### 2. 运行容量优化

```bash
python SmartGridOptimizer.py
```

该步骤会读取 `outputs/scenarios_data.pkl`，运行差分进化优化并输出调度结果。

默认参数适合正式实验：

```text
maxiter = 200
popsize = 10
workers = -1
```

如果只想快速检查流程，可以临时调低 `SmartGridOptimizer.py` 中的 `OptimizerConfig.maxiter` 和 `OptimizerConfig.popsize`。

### 3. 运行灵敏性分析

```bash
python SensitivityAnalyzer.py --maxiter 30 --popsize 4
```

灵敏性分析会多次调用优化器。参数越大，结果越稳定，但运行时间也越长。

## 输出文件

所有生成文件默认写入 `outputs/`。

| 输出文件 | 说明 |
| --- | --- |
| `scenarios_data.pkl` | 场景数据，供优化器读取 |
| `光伏气象相关性分析.xlsx/png` | 光伏与气象变量相关性结果 |
| `聚类周特征表.xlsx` | 完整周特征表 |
| `聚类轮廓系数评分.xlsx/png` | KMeans 聚类数评分 |
| `聚类与极端周场景信息.xlsx` | 典型周与极端周元信息 |
| `聚类代表周与极端周光伏曲线.png` | 场景光伏曲线对比 |
| `仿真结果明细_含氢碳排.xlsx` | 逐时间步调度明细 |
| `场景汇总结果_含氢碳排.xlsx` | 场景级成本、可靠性和能量指标 |
| `惩罚项成本统计_含氢碳排.xlsx` | SOC、LPSP、分频跟踪惩罚统计 |
| `建模诊断汇总.xlsx` | 容量配置、调度诊断和 VMD 误差 |
| `聚类极端周仿真结果.png` | 多场景整周调度图 |
| `惩罚项构成对比.png` | 软约束惩罚构成 |
| `灵敏性分析结果.xlsx` | 参数扰动实验结果 |
| `灵敏性分析汇总.xlsx` | 相对基准变化统计 |
| `灵敏性分析对比图.png` | 灵敏性分析可视化 |

## 参数配置

主要配置集中在 `SmartGridOptimizer.py` 的 `OptimizerConfig` 中：

```python
@dataclass
class OptimizerConfig:
    scenario_path: str = str(output_path("scenarios_data.pkl"))
    h2_carbon_factor: float = 0.60
    carbon_price: float = 0.08
    h2_buy_cost: float = 0.65
    discount_rate: float = 0.08
    lifespan: int = 10
    lpsp_limit: float = 0.01
    maxiter: int = 200
    popsize: int = 10
    workers: int = -1
```

常用调整项：

| 参数 | 含义 |
| --- | --- |
| `maxiter` / `popsize` | 差分进化搜索强度 |
| `workers` | 并行进程数，`-1` 表示使用全部核心 |
| `lpsp_limit` | 可靠性约束上限 |
| `h2_buy_cost` | 氢燃料购买成本 |
| `carbon_price` | 碳排放价格 |
| `charge_eff` / `discharge_eff` | 充放电效率 |
| `self_discharge_rate_day` | 日自放电率 |

## 结果预览

### 场景光伏曲线

![聚类代表周与极端周光伏曲线](outputs/聚类代表周与极端周光伏曲线.png)

### 惩罚项构成

![惩罚项构成对比](outputs/惩罚项构成对比.png)

### 灵敏性分析

![灵敏性分析对比图](outputs/灵敏性分析对比图.png)

## 当前限制

- 当前负荷曲线为实验设定模型，尚未接入真实用户侧负荷数据。
- H2 采用外购氢燃料等效功率源建模，未展开电解槽、储氢罐和燃料电池全链路。
- 优化器使用差分进化算法，完整参数下运行时间较长。
- 成本参数、碳价和设备约束为课程实验设定，可按实际工程场景重新标定。
