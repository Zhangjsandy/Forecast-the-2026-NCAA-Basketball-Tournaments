import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from model import NCAAPredictor

def main():
    print("=" * 60)
    print("NCAA篮球锦标赛预测")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/5] 加载数据...")
    loader = DataLoader()
    data = loader.load_all_data()
    
    # 特征工程
    print("\n[2/5] 初始化特征工程...")
    fe = FeatureEngineer()
    
    # 创建模型
    print("\n[3/5] 准备训练数据...")
    predictor = NCAAPredictor()
    
    # 使用较少的数据进行训练（加快开发速度）
    X, y = predictor.prepare_training_data(loader, fe, start_season=2015, end_season=2021)
    
    print(f"训练数据大小: {X.shape}")
    
    # 训练模型
    print("\n[4/5] 训练模型...")
    metrics = predictor.train(X, y)
    
    # 保存模型
    predictor.save_model('models/ncaa_predictor.pkl')
    
    # 生成预测
    print("\n[5/5] 生成预测...")
    submission = pd.read_csv('data/SampleSubmissionStage1.csv')
    print(f"需要预测的比赛数量: {len(submission)}")
    
    predictions = []
    
    for idx, row in submission.iterrows():
        if idx % 10000 == 0:
            print(f"已处理 {idx}/{len(submission)} 场比赛...")
        
        id_str = row['ID']
        parts = id_str.split('_')
        season = int(parts[0])
        team1_id = int(parts[1])
        team2_id = int(parts[2])
        
        # 确定性别
        if team1_id < 2000 and team2_id < 2000:
            gender = 'men'
        elif team1_id >= 3000 and team2_id >= 3000:
            gender = 'women'
        else:
            gender = 'men' if team1_id < 2000 else 'women'
        
        try:
            prob = predictor.predict_matchup(team1_id, team2_id, season, gender, fe, loader)
            prob = np.clip(prob, 0.001, 0.999)
        except Exception as e:
            print(f"预测 {id_str} 时出错: {e}")
            prob = 0.5
        
        predictions.append({'ID': id_str, 'Pred': prob})
    
    # 保存结果
    result = pd.DataFrame(predictions)
    result.to_csv('output/sub-test.csv', index=False)
    
    print(f"\n预测完成!")
    print(f"平均概率: {result['Pred'].mean():.4f}")
    print(f"结果已保存到 output/sub-test.csv")

if __name__ == '__main__':
    main()
