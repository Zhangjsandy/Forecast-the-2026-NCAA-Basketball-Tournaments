import pandas as pd
import numpy as np
from typing import List, Tuple
import re
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from model import NCAAPredictor

class SubmissionGenerator:
    """
    生成预测提交文件
    """
    
    def __init__(self, data_loader: DataLoader, 
                 feature_engineer: FeatureEngineer,
                 predictor: NCAAPredictor):
        self.data_loader = data_loader
        self.feature_engineer = feature_engineer
        self.predictor = predictor
        
    def parse_id(self, id_str: str) -> Tuple[int, int, int]:
        """
        解析比赛ID
        
        格式: Season_Team1ID_Team2ID
        例如: 2026_1101_1102
        
        Returns:
        --------
        tuple: (season, team1_id, team2_id)
        """
        parts = id_str.split('_')
        season = int(parts[0])
        team1_id = int(parts[1])
        team2_id = int(parts[2])
        return season, team1_id, team2_id
    
    def determine_gender(self, team1_id: int, team2_id: int) -> str:
        """
        根据球队ID判断是男子还是女子比赛
        
        男子球队ID: 1000-1999
        女子球队ID: 3000-3999
        """
        # 如果两个ID都在男子范围内，则是男子比赛
        if 1000 <= team1_id <= 1999 and 1000 <= team2_id <= 1999:
            return 'men'
        # 如果两个ID都在女子范围内，则是女子比赛
        elif 3000 <= team1_id <= 3999 and 3000 <= team2_id <= 3999:
            return 'women'
        else:
            # 默认根据第一个ID判断
            if team1_id < 2000:
                return 'men'
            else:
                return 'women'
    
    def generate_predictions(self, submission_file: str = 'data/SampleSubmissionStage1.csv',
                           output_file: str = 'output/sub-test.csv',
                           batch_size: int = 1000) -> pd.DataFrame:
        """
        生成预测结果
        
        Parameters:
        -----------
        submission_file : str
            提交模板文件路径
        output_file : str
            输出文件路径
        batch_size : int
            批处理大小
            
        Returns:
        --------
        pd.DataFrame: 预测结果
        """
        print("加载提交模板...")
        submission = pd.read_csv(submission_file)
        
        print(f"需要预测的比赛数量: {len(submission)}")
        
        predictions = []
        
        # 批量处理以提高效率
        for i in tqdm(range(0, len(submission), batch_size), desc="生成预测"):
            batch = submission.iloc[i:i+batch_size]
            
            batch_predictions = []
            for _, row in batch.iterrows():
                id_str = row['ID']
                season, team1_id, team2_id = self.parse_id(id_str)
                
                # 确定性别
                gender = self.determine_gender(team1_id, team2_id)
                
                try:
                    # 预测
                    prob = self.predictor.predict_matchup(
                        team1_id, team2_id, season, gender,
                        self.feature_engineer, self.data_loader
                    )
                    
                    # 确保概率在合理范围内
                    prob = np.clip(prob, 0.001, 0.999)
                    
                except Exception as e:
                    print(f"预测 {id_str} 时出错: {e}")
                    # 使用默认概率
                    prob = 0.5
                
                batch_predictions.append({
                    'ID': id_str,
                    'Pred': prob
                })
            
            predictions.extend(batch_predictions)
        
        # 创建结果DataFrame
        result = pd.DataFrame(predictions)
        
        # 保存结果
        result.to_csv(output_file, index=False)
        print(f"预测结果已保存到 {output_file}")
        
        # 打印统计信息
        print(f"\n预测统计:")
        print(f"平均概率: {result['Pred'].mean():.4f}")
        print(f"最小概率: {result['Pred'].min():.4f}")
        print(f"最大概率: {result['Pred'].max():.4f}")
        print(f"标准差: {result['Pred'].std():.4f}")
        
        return result
    
    def validate_predictions(self, predictions: pd.DataFrame) -> bool:
        """
        验证预测结果
        """
        print("\n验证预测结果...")
        
        # 检查ID格式
        for id_str in predictions['ID']:
            if not re.match(r'^\d{4}_\d{4}_\d{4}$', id_str):
                print(f"警告: ID格式错误 {id_str}")
                return False
        
        # 检查概率范围
        if (predictions['Pred'] < 0).any() or (predictions['Pred'] > 1).any():
            print("警告: 概率超出[0,1]范围")
            return False
        
        # 检查是否有缺失值
        if predictions.isnull().any().any():
            print("警告: 存在缺失值")
            return False
        
        print("验证通过!")
        return True

def main():
    """
    主函数 - 生成提交文件
    """
    print("=" * 60)
    print("NCAA篮球锦标赛预测 - 提交文件生成")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/4] 加载数据...")
    loader = DataLoader()
    data = loader.load_all_data()
    
    # 特征工程
    print("\n[2/4] 初始化特征工程...")
    fe = FeatureEngineer()
    
    # 创建并训练模型
    print("\n[3/4] 训练模型...")
    predictor = NCAAPredictor()
    
    try:
        # 尝试加载已有模型
        predictor.load_model('models/ncaa_predictor.pkl')
        print("已加载预训练模型")
    except:
        print("训练新模型...")
        # 准备训练数据
        X, y = predictor.prepare_training_data(loader, fe, start_season=2003, end_season=2021)
        
        # 训练模型
        metrics = predictor.train(X, y)
        
        # 保存模型
        predictor.save_model('models/ncaa_predictor.pkl')
    
    # 生成预测
    print("\n[4/4] 生成预测...")
    generator = SubmissionGenerator(loader, fe, predictor)
    
    predictions = generator.generate_predictions(
        submission_file='data/SampleSubmissionStage1.csv',
        output_file='output/sub-test.csv'
    )
    
    # 验证预测
    generator.validate_predictions(predictions)
    
    print("\n" + "=" * 60)
    print("完成! 预测结果已保存到 output/sub-test.csv")
    print("=" * 60)

if __name__ == '__main__':
    main()
