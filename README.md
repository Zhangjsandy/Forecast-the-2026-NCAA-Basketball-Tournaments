# NCAA篮球锦标赛预测项目

## 项目概述

本项目针对NCAA（美国大学体育协会）男子和女子篮球锦标赛结果预测问题，构建了一个基于机器学习的综合预测模型。

## 项目结构

```
2025预测/
├── data/                    # 原始数据文件夹
│   ├── MTeams.csv          # 男子球队信息
│   ├── MRegularSeasonCompactResults.csv  # 男子常规赛结果
│   ├── MNCAATourneyCompactResults.csv    # 男子锦标赛结果
│   ├── WTeams.csv          # 女子球队信息
│   ├── WRegularSeasonCompactResults.csv  # 女子常规赛结果
│   ├── WNCAATourneyCompactResults.csv    # 女子锦标赛结果
│   ├── MMasseyOrdinals.csv # Massey排名数据
│   └── SampleSubmissionStage1.csv        # 提交模板
├── src/                     # 源代码文件夹
│   ├── data_loader.py      # 数据加载模块
│   ├── feature_engineering.py  # 特征工程模块
│   ├── model.py            # 预测模型模块
│   ├── optimized_main.py   # 优化版主程序
│   ├── fast_predict.py     # 快速预测程序
│   └── simple_predict.py   # 简化版预测程序
├── models/                  # 模型文件文件夹
│   └── ncaa_model.pkl      # 训练好的XGBoost模型
├── output/                  # 输出结果文件夹
│   └── sub-test.csv        # 预测结果文件
├── docs/                    # 文档文件夹
│   └── algorithm_report.tex # LaTeX算法文档
└── venv/                    # Python虚拟环境
```

## 算法原理

### 1. Elo评分系统

Elo评分系统是一种动态评估竞技选手实力的方法。核心公式：

```
E_A = 1 / (1 + 10^((R_B - R_A)/400))
R'_A = R_A + K * M * (S_A - E_A)
```

其中：

- R_A, R_B: 两队当前Elo评分
- E_A: 期望胜率
- K: 更新系数
- M: 胜负分差乘数
- S_A: 实际结果

### 2. 特征工程

提取了9维关键特征：

| 特征名                 | 描述         | 重要性    |
| ------------------- | ---------- | ------ |
| seed_diff           | 种子排名差异     | 34.62% |
| point_diff_diff     | 场均得分差差异    | 10.08% |
| elo_diff            | Elo评分差异    | 9.36%  |
| win_pct_diff        | 胜率差异       | 8.46%  |
| is_men              | 是否为男子比赛    | 7.77%  |
| avg_score_diff      | 场均得分差异     | 7.72%  |
| massey_rank_diff    | Massey排名差异 | 7.57%  |
| avg_allowed_diff    | 场均失分差异     | 7.50%  |
| last10_win_pct_diff | 近10场胜率差异   | 6.93%  |

### 3. XGBoost模型

使用XGBoost分类器进行二分类预测，预测第一支球队获胜的概率。

模型参数：

- max_depth: 6
- learning_rate: 0.05
- n_estimators: 500
- subsample: 0.8
- colsample_bytree: 0.8

## 运行方法

### 环境配置

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境（Windows）
venv\Scripts\activate

# 安装依赖
pip install pandas numpy xgboost scikit-learn tqdm
```

### 训练模型

```bash
python src/optimized_main.py
```

### 生成预测

```bash
python src/simple_predict.py
```

预测结果将保存到 `output/sub-test.csv`

## 实验结果

### 模型性能

| 指标          | 训练集    | 验证集    |
| ----------- | ------ | ------ |
| LogLoss     | 0.1792 | 0.6082 |
| Brier Score | 0.0523 | 0.1876 |

### 特征重要性

种子排名差异是最重要的预测特征，贡献了34.62%的重要性，这符合NCAA锦标赛的实际规律。

## 数据说明

### 男子数据（1985-2026）

- 常规赛：196,823场比赛
- 锦标赛：2,585场比赛
- 球队数量：381支
- Massey排名：5,761,702条记录

### 女子数据（1998-2026）

- 常规赛：140,825场比赛
- 锦标赛：1,717场比赛
- 球队数量：379支

### 预测任务

- 预测2022-2025年所有可能的球队对决
- 总计519,144场假设比赛
- 输出格式：ID,Pred（第一队获胜概率）

## 算法优化

1. **预计算策略**：预先计算所有Elo评分和球队统计
2. **批量预测**：使用XGBoost批量预测接口
3. **缓存机制**：缓存球队统计结果避免重复计算

## 技术栈

- Python 3.12
- Pandas: 数据处理
- NumPy: 数值计算
- XGBoost: 机器学习模型
- Scikit-learn: 模型评估
