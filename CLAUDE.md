# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**SPF/DSPF Post-Simulation Netlist Pruning System** - 基于DSPF的后仿网表裁剪工具

目标：从详细RC提取的后仿网表(SPF/DSPF格式)中进行冗余识别和裁剪，保持时序相关性(<2% error)。

## Architecture

```
spf_pruning/
├── dspf_parser/           # DSPF解析器（所有device扁平）
├── graph_builder/         # 异构图构建（PyG格式）
├── gnn_model/             # GCN冗余分类器 + 训练脚本
├── pruning_engine/         # 裁剪引擎
├── calibration/            # Correlation & 校准
└── main.py                # 主入口
```

## DSPF格式特点

**CRITICAL: 所有device是FLAT的！**

- 无`.SUBCKT`/`.ENDS`嵌套
- 层次由instance name中的`.`体现：`TOP.DEC.MMM5@1`
- 多finger: `MMM5@1`, `@2`, `@3` → 解析后聚合

### Section Headers

| Section | 格式 | 说明 |
|---------|------|------|
| `*|I` | `instance D G S B model L= W=` | Instance行 |
| `*|NET` | `*\|NET net_name cap` | Net总电容 |
| `*|R` | `Rname node1 node2 value` | 电阻寄生 |
| `*|C` | `Cname node1 node2 value` | 电容寄生 |
| `*|P` | `*\|P pin net direction` | 外部引脚 |

## 使用流程

### Step 1: 解析DSPF

```bash
python -m dspf_parser.dspf_parser parse -i design.spf -o graph.pkl
```

### Step 2: 训练GCN

```bash
python -m gnn_model.train --input graph.pkl --epochs 100 --output model.pt
```

### Step 3: 运行裁剪

```python
from dspf_parser import parse_dspf
from pruning_engine import PruningEngine

dspf = parse_dspf('design.spf')
engine = PruningEngine(dspf, model_path='model.pt')
result = engine.run(redundancy_threshold=0.5, delay_threshold=0.02)
```

### Step 4: Correlation分析

```python
from calibration import CorrelationAnalyzer

analyzer = CorrelationAnalyzer(threshold=0.02)
analyzer.set_data(original_delays, pruned_delays)
print(analyzer.generate_report())
```

## 核心数据结构

### Device (dspf_parser)
```python
Device(
    instance_name="TOP.DEC.MMM5",  # 完整层级
    cell_name="MMM5",             # 去掉层级
    finger_index=None,           # 聚合后为None
    params=DeviceParams(L=9e-9, W=38e-8, nfin=3)
)
```

### Module (dspf_parser)
自动从instance name提取层级前缀

## GCN Model (gnn_model)

**GraphSAGE + 双头输出**:
- Redundancy: Sigmoid分类 (0-1)
- Delay delta: MSE回归

## Calibration (calibration)

**线性校准**: `y = ax + b`

Correlation分析指标:
- Pearson/Spearman r
- RMSE, MAE
- Within 2% threshold

## 项目状态

- [x] DSPF解析器
- [x] 异构图构建
- [x] GCN分类器 + 训练脚本
- [x] 裁剪引擎
- [x] 校准模块

## 参考文献

- **GNN4IC**: https://github.com/DfX-NYUAD/GNN4IC
- **ParaGraph (NVIDIA 2020)**
- **Silvaco Jivaro**: DSPF reduction工具 (<5% error)
