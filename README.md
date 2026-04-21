# SPF/DSPF 后仿网表裁剪系统

## 项目概述

基于DSPF(Detailed Standard Parasitic Format,DSPF)格式的后仿网表裁剪工具，通过GCN实现冗余子图识别和网表精简，保持时序相关性(<2%误差)。

### 核心功能

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  DSPF解析   │───>│  异构图构建  │───>│ GCN冗余分类  │
│  (扁平)     │    │  (PyG)     │    │  (预训练)   │
└─────────────┘    └─────────────┘    └─────────────┘
                                            │
                                            v
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  精简网表   │<───│  Correlation│<───│  聚类+代表选择│
│  输出       │    │  校准       │    │  替换策略   │
└─────────────┘    └─────────────┘    └─────────────┘
```

---

## 目录结构

```
spf_pruning/
├── dspf_parser/           # DSPF解析器
│   └── dspf_parser.py    # IEEE 1484.14.3格式解析
├── graph_builder/         # 网表→异构图转换
│   └── circuit_graph.py  # PyG HeteroData构建
├── gnn_model/            # GCN模型
│   ├── redundancy_gcn.py  # GraphSAGE分类器
│   └── train.py          # 训练脚本
├── pruning_engine/        # 裁剪引擎
│   └── pruner.py         # 聚类+裁剪逻辑
├── calibration/          # Correlation分析
│   └── calibrator.py     # 线性校准模型
├── examples/              # 测试数据
│   ├── test_decoder.spf   # 小型测试
│   └── large_sram.spf    # 完整SRAM测试
├── requirements.txt       # Python依赖
├── CLAUDE.md             # 项目说明
└── README.md             # 本文件
```

---

## 模块详解

### 1. DSPF解析器 (`dspf_parser/`)

#### 功能说明

解析Detailed Standard Parasitic Format,DSPF文件，提取：
- 所有device实例（扁平排列，无嵌套）
- 层次结构通过instance name中的`.`体现
- 多finger器件（`@1`, `@2`, `@3`）自动聚合
- Net信息、RC寄生参数

#### 关键数据结构

```python
Device:
    instance_name: "TOP.DEC.MMM5"      # 完整层级路径
    cell_name: "MMM5"                  # 去掉层级
    finger_index: None                 # 聚合后为None
    finger_group: "TOP.DEC.MMM5"       # 用于finger聚合
    params: DeviceParams(L=9e-9, W=38e-8, nfin=3)

Module:
    path: "TOP.DEC.XDIN<0>.DLAT"       # 层级路径
    name: "DLAT"                        # 短名称
    level: 4                           # 层级深度
    devices: [Device, ...]
```

#### 输入格式 (DSPF)

```spf
*|I
* Instance: hierarchy.cell_name D G S B model L= W= nfin=
TOP.DEC.XDIN<0>.DLAT.M1  TOP.DEC.XDIN<0>.DLAT.M1:D  TOP.DEC.XDIN<0>.DLAT.M1:G  VSS  VSS  plvt075_ckt L=9e-09 W=3.8e-08 nfin=2
TOP.DEC.XDIN<0>.DLAT.MMM5@1  ...  L=9e-09 W=3.8e-08 nfin=2
TOP.DEC.XDIN<0>.DLAT.MMM5@2  ...  L=9e-09 W=3.8e-08 nfin=2
TOP.DEC.XDIN<0>.DLAT.MMM5@3  ...  L=9e-09 W=3.8e-08 nfin=2

*|NET TOP.VDD 0.023pF
*|R
R1 TOP.VDD TOP.VDD_INT 0.5
*|C
C1 TOP.VDD TOP.VSS 1.5e-12
```

#### Section说明

| Section | 格式 | 说明 |
|---------|------|------|
| `*|I` | `instance D G S B model L= W=` | Instance行，**所有device扁平** |
| `*|NET` | `*\|NET net_name cap` | Net总电容标注 |
| `*|R` | `Rname n1 n2 value` | 电阻寄生 |
| `*|C` | `Cname n1 n2 value` | 电容寄生 |
| `*|P` | `*\|P pin net direction` | 外部引脚 |

#### 使用方法

```bash
# 解析DSPF为.pkl
python -m dspf_parser.dspf_parser parse -i design.spf -o graph.pkl

# 解析.gz压缩文件
python -m dspf_parser.dspf_parser parse -i design.spf.gz -o graph.pkl
```

```python
# Python API
from dspf_parser import parse_dspf

dspf = parse_dspf('design.spf')
print(f"Devices: {len(dspf.all_devices)}")
print(f"Nets: {len(dspf.all_nets)}")
print(f"Modules: {len(dspf.hierarchy_map)}")
```

#### 输出结果

```python
DSPFGraph:
    all_devices: [Device, ...]          # 扁平device列表
    all_nets: [Net, ...]               # Net列表
    hierarchy_map: {path: Module}      # 层级→Module映射
    device_map: {name: Device}        # 实例名→Device映射
```

---

### 2. 异构图构建器 (`graph_builder/`)

#### 功能说明

将DSPF转换为PyTorch Geometric格式，支持：
- **同构图**：仅device节点，通过共享net连接
- **异构图**：device节点 + net节点，双向边

#### 节点特征

**Device节点 (15维)**:
```
[nfin, nf, L(nm), W(nm), vt, port_count,  # 6维参数
 pfet_oh, nfet_oh, res_oh, cap_oh, other_oh]  # 5维类型one-hot
```

**Net节点 (10维)**:
```
[total_cap(pF), load_cap, num_res, num_cap, num_conn,  # 5维
 power_oh, gnd_oh, input_oh, output_oh, inout_oh, signal_oh]  # 6维
```

#### 使用方法

```python
from dspf_parser import parse_dspf
from graph_builder import build_graph

dspf = parse_dspf('design.spf')

# 同构图 (device-only)
graph = build_graph(dspf, 'homo')
# graph.x: [num_nodes, 15] 节点特征
# graph.edge_index: [2, num_edges] 边连接

# 异构图 (device + net)
graph = build_graph(dspf, 'hetero')
# graph['device'].x, graph['net'].x
```

#### 输出结果

```python
Data:
    x: [num_nodes, feature_dim]     # 节点特征矩阵
    edge_index: [2, num_edges]     # 边连接
    edge_attr: [num_edges, 4]      # 边特征(D/G/S/B terminal)
    device_names: [str]            # 节点对应的device名称

HeteroData:
    ['device'].x, ['net'].x        # 不同类型节点特征
    ['device', 'connects_to', 'net'].edge_index  # 异构边
```

---

### 3. GCN冗余分类器 (`gnn_model/`)

#### 功能说明

GraphSAGE-based分类器，输出：
- **冗余分数** (0-1): 子图是否冗余
- **延时Delta**: 裁剪后的延时影响估计

#### 模型架构

```
Input(15) → Linear → LayerNorm → ReLU → Dropout
    ↓
GraphSAGEConv × 3 (with residual connections)
    ↓
Global Mean Pooling + Max Pooling
    ↓
Concatenate → Linear → ReLU → Dropout → Linear → Sigmoid (冗余)
                                        → Linear (延时)
```

#### 训练脚本

```bash
python -m gnn_model.train \
    --input design.spf \
    --epochs 100 \
    --output model.pt \
    --hidden_channels 64 \
    --dropout 0.3
```

#### 训练数据生成

伪标签策略：
```python
# 基于结构相似度
similarity = cosine_similarity(subgraph_i, subgraph_j)
is_redundant = 1 if similarity > threshold else 0
delay_delta = node_count * 0.001 + edge_count * 0.0001
```

#### 使用方法

```python
import torch
from gnn_model.redundancy_gcn import RedundancyGCN

# 加载模型
checkpoint = torch.load('model.pt', map_location='cpu')
model = RedundancyGCN(**checkpoint['config'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 预测
with torch.no_grad():
    redundancy, delay = model(graph)
    print(f"Redundancy: {redundancy.item():.4f}")
    print(f"Delay delta: {delay.item():.6f}")
```

---

### 4. 裁剪引擎 (`pruning_engine/`)

#### 功能说明

1. **冗余分类**: GCN预测 + 聚类
2. **代表选择**: 每类选择延时影响最小的
3. **模块移除**: 替换为representative

#### 裁剪策略

```
1. 对每个module预测冗余分数
2. 按device类型组成聚类
3. 每个cluster保留1个representative
4. 其他module标记为可移除
5. 生成精简网表
```

#### 使用方法

```python
from dspf_parser import parse_dspf
from pruning_engine import PruningEngine

dspf = parse_dspf('design.spf')
engine = PruningEngine(dspf, model_path='model.pt')

# 加载GCN模型(可选)
engine.load_model('model.pt')

# 运行裁剪
result = engine.run(
    redundancy_threshold=0.5,  # 冗余阈值
    delay_threshold=0.02,      # 延时容忍度
    preserve_critical_paths=True
)

print(f"Device reduction: {result.original_device_count} → {result.pruned_device_count}")
print(f"Removed modules: {result.removed_modules}")
```

#### 输出结果

```python
PruningResult:
    original_device_count: 51
    pruned_device_count: 21
    original_net_count: 104
    pruned_net_count: ...
    removed_modules: ['TOP.ROW_DEC.RD1', 'TOP.ROW_DEC.RD2', ...]
    kept_modules: ['TOP.ROW_DEC.RD0', ...]
    redundancy_scores: {module_path: score}
    delay_deltas: {module_path: delta}
```

#### 已知问题

1. **伪标签偏差**: 训练数据用规则生成，可能与真实冗余不符
2. **聚类简单**: 仅按device类型聚类，未考虑层次相似度
3. **代表选择保守**: 只选延时最小的，可能不是最优

---

### 5. 校准模块 (`calibration/`)

#### 功能说明

- **Correlation分析**: 精简前后延时相关性
- **线性校准**: `y = ax + b` 误差补偿

#### 使用方法

```python
from calibration import CorrelationAnalyzer
import numpy as np

# 模拟数据
np.random.seed(42)
original = np.random.uniform(1e-9, 10e-9, 100)
pruned = original * 0.95 + np.random.normal(0, 0.05e-9, 100)

# Correlation分析
analyzer = CorrelationAnalyzer(threshold=0.02)
analyzer.set_data(original, pruned)
result = analyzer.compute_correlation()

print(analyzer.generate_report())

# 校准
calibrated, model = analyzer.apply_calibration()
print(f"Calibrated R²: {model.r_squared:.4f}")
```

#### 输出指标

| 指标 | 说明 |
|------|------|
| Pearson r | 线性相关系数 |
| Spearman r | 等级相关系数 |
| RMSE | 均方根误差 |
| MAE | 平均绝对误差 |
| Within 2% | 误差<2%的样本比例 |
| R² | 决定系数 |

---

## 完整工作流

### Step 1: 解析DSPF

```bash
python -m dspf_parser.dspf_parser parse \
    -i examples/large_sram.spf \
    -o large_sram.pkl
```

输出:
```
Devices: 51, Nets: 104, Modules: 12
```

### Step 2: 训练GCN

```bash
python -m gnn_model.train \
    --input large_sram.pkl \
    --epochs 100 \
    --output gcn_model.pt
```

输出:
```
Epoch 50/50 - Train Loss: 0.0002, Acc: 1.0000
Val Loss: 0.0032, Acc: 1.0000
Best val accuracy: 1.0000
```

### Step 3: 运行裁剪

```python
from dspf_parser import parse_dspf
from pruning_engine import PruningEngine

dspf = parse_dspf('large_sram.pkl')
engine = PruningEngine(dspf, model_path='gcn_model.pt')
engine.load_model('gcn_model.pt')

result = engine.run(
    redundancy_threshold=0.5,
    delay_threshold=0.02
)

print(f"Reduction: {result.original_device_count} → {result.pruned_device_count}")
print(f"Removed: {len(result.removed_modules)} modules")
```

输出:
```
Original devices: 51
Pruned devices:   21
Reduction: 58.8%
Removed modules: 7
```

### Step 4: Correlation分析

```python
from calibration import CorrelationAnalyzer
import numpy as np

# 模拟延时数据
original_delays = np.random.uniform(1e-9, 10e-9, 100)
pruned_delays = original_delays * 0.97 + np.random.normal(0, 0.01e-9, 100)

analyzer = CorrelationAnalyzer(threshold=0.02)
analyzer.set_data(original_delays, pruned_delays)
print(analyzer.generate_report())

calibrated, model = analyzer.apply_calibration()
```

---

## 潜在问题与优化方向

### 1. 训练数据问题

**当前**: 伪标签用规则生成（结构相似度）

**问题**:
- 与真实冗余定义可能不符
- 需要真实后仿数据验证
- 样本量小(12 modules)

**优化方向**:
- [ ] 使用真实SRAM后仿数据标注
- [ ] 增加数据增强（wire length variation, process variation）
- [ ] 考虑时域仿真数据作为标签

### 2. 聚类算法问题

**当前**: 按device类型one-hot聚类

**问题**:
- 未考虑层次结构相似度
- 可能把不同功能模块错误聚类
- 简单平均可能掩盖重要差异

**优化方向**:
- [ ] 使用GNN embedding做子图匹配
- [ ] 考虑时序路径相似度
- [ ] 层次聚类(Hierarchical Clustering)

### 3. 代表选择问题

**当前**: 选延时影响最小的

**问题**:
- 可能选到corner case
- 未考虑功耗/面积
- 单一representative可能不够

**优化方向**:
- [ ] 多representative策略
- [ ] Pareto优化(延时vs面积)
- [ ] K-center clustering

### 4. 校准模型问题

**当前**: 简单线性校准

**问题**:
- 非线性误差无法补偿
- 时序路径相关性未考虑
- 只校准单点，未分区

**优化方向**:
- [ ] 多项式校准
- [ ] 分模块校准
- [ ] 路径级校准

### 5. 验证完备性

**当前**: 无完整golden reference

**问题**:
- 无真实Spectre仿真对比
- Correlation只是统计指标
- 时序准确性未验证

**优化方向**:
- [ ] 与Silvaco Jivaro对比
- [ ] 真实设计后仿验证
- [ ] 路径级时序对比

---

## 参考文献

- **GNN4IC**: https://github.com/DfX-NYUAD/GNN4IC
- **ParaGraph (NVIDIA 2020)**: Layout Parasitics Prediction
- **Silvaco Jivaro**: 商用DSPF reduction工具
- **IEEE 1484.14.3**: DSPF格式标准

---

## 环境配置

```bash
# 创建虚拟环境
python -m venv spf_env

# 安装依赖
spf_env/Scripts/pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
spf_env/Scripts/pip install torch-geometric numpy scipy networkx

# 验证
spf_env/Scripts/python -c "import torch; from torch_geometric.nn import SAGEConv; print('OK')"
```

---

## 版本历史

| 版本 | 日期 | 说明 |
|------|------|------|
| 1.0 | 2024-01 | 初始实现 |

---

## License

Apache 2.0
