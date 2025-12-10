# 虚假信息传播者检测与社区分析系统

本项目是一个集成社区发现、风险评分和传播仿真的虚假信息传播分析系统，基于社交网络数据识别潜在的虚假信息传播者并模拟其传播过程。

## 项目功能

1. **数据加载与预处理**：支持多种数据集（FakeNewsNet、Twitter15/16、LFR基准网络）
2. **社区发现**：使用Louvain算法进行社区划分，并通过网格搜索优化分辨率参数
3. **风险评分模型**：基于用户特征和社区属性构建风险评分模型，识别高风险用户
4. **传播仿真**：使用SIR模型模拟虚假信息传播过程，并评估干预效果
5. **结果评估与可视化**：提供多种评估指标和可视化图表

## 环境依赖

- Python 3.7+
- 主要依赖库：
  - networkx：网络分析
  - pandas/numpy：数据处理
  - scikit-learn：机器学习模型
  - matplotlib：可视化
  - python-louvain：社区发现算法

安装依赖：
```bash
pip install networkx pandas numpy scikit-learn matplotlib python-louvain scipy tqdm
```

## 目录结构

```
project/
├── data/                     # 数据目录
│   ├── FakeNewsNet-master/   # FakeNewsNet数据集
│   ├── lfr/                  # LFR基准网络
│   └── Twitter15_16_dataset-main/ # Twitter15/16数据集
├── results/                  # 结果输出目录
│   ├── community_results/    # 社区分析结果
│   ├── risk_results/         # 风险模型结果
│   ├── intervention_results/ # 干预仿真结果
│   └── lfr_validation/       # LFR验证结果
├── code/ 
│   ├── community_detection.py    # 社区发现模块
│   ├── data_loader.py            # 数据加载模块
│   ├── evaluation.py             # 评估与可视化模块
│   ├── risk_scoring.py           # 风险评分模块
│   ├── propagation_simulation.py # 传播仿真模块
│   ├── config.py                 # 配置参数
│   ├── run_full_pipeline.py      # 全流程运行入口
│   ├── check_mat_keys.py      
│   ├── lfr_generator.py      
└── README.md                 # 项目说明
```

## 配置说明

可在`config.py`中调整以下关键参数：

- 数据路径：`FAKE_NEWS_NET_PATH`、`LFR_PATH`等
- 社区发现参数：`RESOLUTION_RANGE`（分辨率范围）、`MIN_COMM_NUM`/`MAX_COMM_NUM`（社区数量范围）
- 风险评分参数：`REG_PENALTY`（正则化方式）、`SOLVER`（求解器）
- 传播仿真参数：`INFECTION_RATE`（感染率）、`RECOVER_RATE`（恢复率）、`SIMULATION_HOURS`（仿真时长）

## 使用方法

### 运行全流程

```bash
python run_full_pipeline.py
```

全流程包括以下步骤：
1. 加载PolitiFact数据集
2. 执行社区发现并计算社区统计信息
3. 计算用户风险特征
4. 训练风险评分模型
5. 执行传播仿真与干预模拟
6. 使用LFR网络验证社区发现效果

### 模块说明

1. **社区发现** (`community_detection.py`)
   - `louvain_community_detection(G)`: 基于Louvain算法的社区发现，通过网格搜索优化分辨率
   - `calculate_community_stats(comm_df, user_label)`: 计算社区统计信息（规模、虚假率）

2. **风险评分** (`risk_scoring.py`)
   - `calculate_risk_features()`: 计算用户风险特征（度中心性、社区虚假率、活跃度）
   - `train_risk_model()`: 训练逻辑回归风险模型
   - `calculate_risk_score()`: 计算用户风险评分

3. **传播仿真** (`propagation_simulation.py`)
   - `sir_propagation_simulation()`: 使用SIR模型模拟信息传播过程

4. **评估可视化** (`evaluation.py`)
   - 提供多种可视化函数：社区虚假率分布、ROC曲线、混淆矩阵、传播曲线等
   - 提供LFR网络上的社区发现评估（NMI和模块度）

## 结果说明

运行完成后，结果将保存到`../results/`目录下：

- 社区分析结果：社区虚假率分布图
- 风险模型结果：ROC曲线、混淆矩阵
- 传播仿真结果：传播曲线、传播历史数据
- LFR验证结果：社区发现评估指标（NMI和模块度）

核心结果会在控制台输出，包括：
- 社区模块度Q
- 风险模型AUC
- LFR社区NMI
- 传播峰值节点数

## 扩展建议

1. 可尝试不同的社区发现算法（如GN、Label Propagation）
2. 可添加更多用户特征提升风险评分模型性能
3. 可扩展传播模型，考虑更复杂的传播机制

## 注意事项

- 首次运行需确保数据目录正确配置
- LFR网络生成可通过`lfr_generator.py`执行
- 部分数据集较大，加载和处理可能需要一定时间