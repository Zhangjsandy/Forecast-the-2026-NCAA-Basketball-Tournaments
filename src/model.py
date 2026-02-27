import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import log_loss, brier_score_loss
import pickle
import warnings
warnings.filterwarnings('ignore')

class NCAAPredictor:
    """
    NCAA篮球锦标赛预测模型
    
    使用XGBoost集成学习算法进行篮球比赛结果预测，
    支持男子和女子比赛预测，提供概率预测和模型评估功能。
    
    Attributes:
        model (xgb.XGBClassifier): XGBoost分类器模型
        feature_names (list): 特征名称列表
    """
    
    def __init__(self):
        """初始化预测模型"""
        self.model = None
        self.feature_names = None
        
    def prepare_training_data(self, data_loader, feature_engineer, 
                             start_season: int = 2003, 
                             end_season: int = 2021) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        从历史比赛数据中提取特征和标签，用于模型训练。
        处理男子和女子锦标赛比赛数据，确保数据一致性。
        
        Args:
            data_loader: 数据加载器实例
            feature_engineer: 特征工程实例
            start_season (int): 起始赛季年份，默认为2003
            end_season (int): 结束赛季年份，默认为2021
        
        Returns:
            Tuple[pd.DataFrame, pd.Series]: 特征数据框和标签序列
        """
        print(f"准备训练数据: 赛季 {start_season} 到 {end_season}")
        
        X_list = []  # 特征列表
        y_list = []  # 标签列表
        
        # 处理男子比赛数据
        for season in range(start_season, end_season + 1):
            print(f"处理男子赛季 {season}...")
            
            # 获取锦标赛比赛作为训练数据
            tourney_games = data_loader.get_season_games(season, 'men', 'tourney')
            
            for _, game in tourney_games.iterrows():
                w_team = game['WTeamID']  # 获胜球队ID
                l_team = game['LTeamID']  # 失败球队ID
                
                # 创建特征（确保ID小的在前，保持一致性）
                if w_team < l_team:
                    team1, team2 = w_team, l_team
                    label = 1  # 队伍1获胜
                else:
                    team1, team2 = l_team, w_team
                    label = 0  # 队伍1失败
                
                try:
                    # 生成两队对决的特征向量
                    features = feature_engineer.create_matchup_features(
                        team1, team2, season, 'men', data_loader
                    )
                    X_list.append(features)
                    y_list.append(label)
                except Exception as e:
                    print(f"处理比赛 {team1} vs {team2} 时出错: {e}")
                    continue
        
        # 处理女子比赛
        for season in range(start_season, min(end_season + 1, 2022)):  # 女子数据从1998开始
            if season < 1998:
                continue
            print(f"处理女子赛季 {season}...")
            
            tourney_games = data_loader.get_season_games(season, 'women', 'tourney')
            
            for _, game in tourney_games.iterrows():
                w_team = game['WTeamID']
                l_team = game['LTeamID']
                
                if w_team < l_team:
                    team1, team2 = w_team, l_team
                    label = 1
                else:
                    team1, team2 = l_team, w_team
                    label = 0
                
                try:
                    features = feature_engineer.create_matchup_features(
                        team1, team2, season, 'women', data_loader
                    )
                    X_list.append(features)
                    y_list.append(label)
                except Exception as e:
                    print(f"处理比赛 {team1} vs {team2} 时出错: {e}")
                    continue
        
        if len(X_list) == 0:
            raise ValueError("没有生成任何训练数据")
        
        X = pd.concat(X_list, ignore_index=True)
        y = pd.Series(y_list)
        
        print(f"训练数据准备完成: {X.shape}")
        return X, y
    
    def train(self, X: pd.DataFrame, y: pd.Series, 
              validation_split: float = 0.2) -> Dict:
        """
        训练XGBoost模型
        """
        print("开始训练模型...")
        
        self.feature_names = X.columns.tolist()
        
        # 分割训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        # XGBoost参数 - 使用经过调优的参数
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'learning_rate': 0.05,
            'n_estimators': 1000,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1
        }
        
        self.model = xgb.XGBClassifier(**params)
        
        # 训练模型
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=False
        )
        
        # 评估模型
        train_pred = self.model.predict_proba(X_train)[:, 1]
        val_pred = self.model.predict_proba(X_val)[:, 1]
        
        metrics = {
            'train_logloss': log_loss(y_train, train_pred),
            'val_logloss': log_loss(y_val, val_pred),
            'train_brier': brier_score_loss(y_train, train_pred),
            'val_brier': brier_score_loss(y_val, val_pred),
        }
        
        print(f"训练完成!")
        print(f"训练集 LogLoss: {metrics['train_logloss']:.4f}")
        print(f"验证集 LogLoss: {metrics['val_logloss']:.4f}")
        print(f"训练集 Brier Score: {metrics['train_brier']:.4f}")
        print(f"验证集 Brier Score: {metrics['val_brier']:.4f}")
        
        # 特征重要性
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 重要特征:")
        print(importance.head(10))
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测获胜概率
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        return self.model.predict_proba(X)[:, 1]
    
    def predict_matchup(self, team1_id: int, team2_id: int, 
                       season: int, gender: str,
                       feature_engineer, data_loader) -> float:
        """
        预测单场比赛
        
        Returns:
        --------
        float: 队伍1获胜的概率
        """
        features = feature_engineer.create_matchup_features(
            team1_id, team2_id, season, gender, data_loader
        )
        
        return self.predict(features)[0]
    
    def save_model(self, filepath: str):
        """保存模型"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names
            }, f)
        
        print(f"模型已保存到 {filepath}")
    
    def load_model(self, filepath: str):
        """加载模型"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_names = data['feature_names']
        
        print(f"模型已从 {filepath} 加载")

if __name__ == '__main__':
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    
    # 加载数据
    loader = DataLoader()
    data = loader.load_all_data()
    
    # 特征工程
    fe = FeatureEngineer()
    
    # 创建模型
    predictor = NCAAPredictor()
    
    # 准备训练数据
    X, y = predictor.prepare_training_data(loader, fe)
    
    # 训练模型
    metrics = predictor.train(X, y)
    
    # 保存模型
    predictor.save_model('models/ncaa_predictor.pkl')
