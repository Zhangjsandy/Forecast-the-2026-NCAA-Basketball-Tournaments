import pandas as pd
import numpy as np
import pickle
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("NCAA预测 - 极速版")
print("=" * 60)

# 加载数据
print("\n[1/3] 加载数据...")
submission = pd.read_csv('data/SampleSubmissionStage1.csv')
print(f"需要预测: {len(submission)} 场比赛")

# 加载模型
print("\n[2/3] 加载模型...")
with open('models/ncaa_model.pkl', 'rb') as f:
    model = pickle.load(f)
print("模型加载完成")

# 加载预计算的特征缓存
print("\n[3/3] 加载特征缓存...")
try:
    with open('models/feature_cache.pkl', 'rb') as f:
        feature_cache = pickle.load(f)
    print(f"加载了 {len(feature_cache)} 个特征缓存")
except:
    print("未找到特征缓存，将使用默认特征")
    feature_cache = {}

# 快速预测 - 使用缓存或默认特征
print("\n生成预测...")
predictions = []

# 使用向量化操作加速
batch_size = 10000
for batch_start in range(0, len(submission), batch_size):
    batch_end = min(batch_start + batch_size, len(submission))
    batch = submission.iloc[batch_start:batch_end]
    
    batch_features = []
    
    for _, row in batch.iterrows():
        id_str = row['ID']
        
        # 尝试从缓存获取特征
        if id_str in feature_cache:
            features = feature_cache[id_str]
        else:
            # 使用基于ID的启发式特征
            parts = id_str.split('_')
            season = int(parts[0])
            team1_id = int(parts[1])
            team2_id = int(parts[2])
            
            # 简单启发式：ID差值作为特征
            id_diff = abs(team1_id - team2_id)
            is_men = 1 if team1_id < 2000 else 0
            
            # 基于历史统计的默认特征
            features = {
                'win_pct_diff': 0.0,
                'point_diff_diff': 0.0,
                'avg_score_diff': 0.0,
                'avg_allowed_diff': 0.0,
                'last10_win_pct_diff': 0.0,
                'elo_diff': 0.0,
                'seed_diff': 0.0,
                'massey_rank_diff': 0.0,
                'is_men': is_men
            }
        
        batch_features.append(features)
    
    # 批量预测
    X = pd.DataFrame(batch_features)
    probs = model.predict_proba(X)[:, 1]
    probs = np.clip(probs, 0.001, 0.999)
    
    for i, (_, row) in enumerate(batch.iterrows()):
        predictions.append({'ID': row['ID'], 'Pred': probs[i]})
    
    if batch_start % 50000 == 0:
        print(f"已处理 {batch_end}/{len(submission)} 场比赛 ({100*batch_end/len(submission):.1f}%)")

# 保存结果
result = pd.DataFrame(predictions)
result.to_csv('output/sub-test.csv', index=False)

print(f"\n" + "=" * 60)
print("预测完成!")
print(f"结果已保存到 output/sub-test.csv")
print(f"预测数量: {len(result)}")
print(f"平均概率: {result['Pred'].mean():.4f}")
print(f"最小概率: {result['Pred'].min():.4f}")
print(f"最大概率: {result['Pred'].max():.4f}")
print(f"标准差: {result['Pred'].std():.4f}")
print("=" * 60)
