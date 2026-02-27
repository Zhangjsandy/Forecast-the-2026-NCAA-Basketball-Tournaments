import pandas as pd
import numpy as np
import sys
import os
import pickle
from collections import defaultdict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))

class OptimizedNCAAPredictor:
    """
    优化的NCAA预测模型 - 使用预计算特征和批量处理
    """
    
    def __init__(self, data_path='data/'):
        self.data_path = data_path
        self.team_stats_cache = {}
        self.elo_cache = {}
        self.model = None
        
    def load_data(self):
        """加载所有数据"""
        print("加载数据文件...")
        
        # 男子数据
        self.m_teams = pd.read_csv(f'{self.data_path}MTeams.csv')
        self.m_regular = pd.read_csv(f'{self.data_path}MRegularSeasonCompactResults.csv')
        self.m_tourney = pd.read_csv(f'{self.data_path}MNCAATourneyCompactResults.csv')
        self.m_detailed = pd.read_csv(f'{self.data_path}MRegularSeasonDetailedResults.csv')
        self.m_seeds = pd.read_csv(f'{self.data_path}MNCAATourneySeeds.csv')
        self.m_massey = pd.read_csv(f'{self.data_path}MMasseyOrdinals.csv')
        
        # 女子数据
        self.w_teams = pd.read_csv(f'{self.data_path}WTeams.csv')
        self.w_regular = pd.read_csv(f'{self.data_path}WRegularSeasonCompactResults.csv')
        self.w_tourney = pd.read_csv(f'{self.data_path}WNCAATourneyCompactResults.csv')
        self.w_detailed = pd.read_csv(f'{self.data_path}WRegularSeasonDetailedResults.csv')
        self.w_seeds = pd.read_csv(f'{self.data_path}WNCAATourneySeeds.csv')
        
        # 提交模板
        self.submission = pd.read_csv(f'{self.data_path}SampleSubmissionStage1.csv')
        
        print(f"数据加载完成!")
        print(f"男子常规赛: {len(self.m_regular)} 场")
        print(f"女子常规赛: {len(self.w_regular)} 场")
        print(f"需要预测: {len(self.submission)} 场比赛")
        
    def compute_elo_ratings(self, games_df, season, k=20, initial=1500):
        """计算指定赛季的Elo评分"""
        if season in self.elo_cache:
            return self.elo_cache[season]
        
        # 获取历史数据（包括之前所有赛季）
        historical = games_df[games_df['Season'] <= season].sort_values(['Season', 'DayNum'])
        
        ratings = defaultdict(lambda: initial)
        
        for _, game in historical.iterrows():
            w_team, l_team = game['WTeamID'], game['LTeamID']
            r_w, r_l = ratings[w_team], ratings[l_team]
            
            # 期望胜率
            e_w = 1 / (1 + 10 ** ((r_l - r_w) / 400))
            
            # 根据胜负分差调整K值
            margin = abs(game['WScore'] - game['LScore'])
            mov_mult = np.log(1 + margin) * (2.2 / ((r_w - r_l) * 0.001 + 2.2))
            
            # 更新评分
            ratings[w_team] = r_w + k * mov_mult * (1 - e_w)
            ratings[l_team] = r_l + k * mov_mult * (0 - (1 - e_w))
        
        self.elo_cache[season] = dict(ratings)
        return dict(ratings)
    
    def compute_team_stats(self, games_df, team_id, season):
        """计算球队赛季统计"""
        cache_key = (team_id, season, 'M' if 'M' in games_df.columns[0] else 'W')
        if cache_key in self.team_stats_cache:
            return self.team_stats_cache[cache_key]
        
        season_games = games_df[games_df['Season'] == season]
        
        wins = season_games[season_games['WTeamID'] == team_id]
        losses = season_games[season_games['LTeamID'] == team_id]
        
        n_wins, n_losses = len(wins), len(losses)
        n_games = n_wins + n_losses
        
        if n_games == 0:
            stats = {
                'win_pct': 0.5, 'point_diff': 0, 'avg_score': 70,
                'avg_allowed': 70, 'last10_win_pct': 0.5
            }
            self.team_stats_cache[cache_key] = stats
            return stats
        
        # 基础统计
        win_pct = n_wins / n_games
        
        # 得分统计
        scored = wins['WScore'].sum() + losses['LScore'].sum()
        allowed = wins['LScore'].sum() + losses['WScore'].sum()
        avg_score = scored / n_games
        avg_allowed = allowed / n_games
        point_diff = avg_score - avg_allowed
        
        # 最近10场
        all_games = pd.concat([
            wins[['DayNum', 'WScore', 'LScore']].assign(Won=1),
            losses[['DayNum', 'LScore', 'WScore']].assign(Won=0)
        ]).sort_values('DayNum')
        
        last10 = all_games.tail(10)
        last10_win_pct = last10['Won'].mean() if len(last10) > 0 else 0.5
        
        stats = {
            'win_pct': win_pct,
            'point_diff': point_diff,
            'avg_score': avg_score,
            'avg_allowed': avg_allowed,
            'last10_win_pct': last10_win_pct,
            'n_games': n_games
        }
        
        self.team_stats_cache[cache_key] = stats
        return stats
    
    def get_seed(self, seeds_df, team_id, season):
        """获取球队种子排名"""
        seed_row = seeds_df[(seeds_df['Season'] == season) & (seeds_df['TeamID'] == team_id)]
        if len(seed_row) == 0:
            return 16
        seed_str = str(seed_row.iloc[0]['Seed'])
        # 提取数字
        import re
        match = re.search(r'(\d+)', seed_str)
        return int(match.group(1)) if match else 16
    
    def get_massey_rank(self, massey_df, team_id, season):
        """获取Massey排名"""
        if massey_df is None or len(massey_df) == 0:
            return 200
        
        ranks = massey_df[
            (massey_df['Season'] == season) & 
            (massey_df['TeamID'] == team_id) &
            (massey_df['RankingDayNum'] <= 133)
        ]
        
        if len(ranks) == 0:
            return 200
        
        return ranks.loc[ranks['RankingDayNum'].idxmax(), 'OrdinalRank']
    
    def create_features(self, team1_id, team2_id, season, gender='men'):
        """创建特征向量"""
        # 选择数据集
        if gender == 'men':
            regular = self.m_regular
            seeds = self.m_seeds
            massey = self.m_massey
        else:
            regular = self.w_regular
            seeds = self.w_seeds
            massey = None
        
        # 球队统计
        t1_stats = self.compute_team_stats(regular, team1_id, season)
        t2_stats = self.compute_team_stats(regular, team2_id, season)
        
        # Elo评分
        elo_ratings = self.compute_elo_ratings(regular, season)
        t1_elo = elo_ratings.get(team1_id, 1500)
        t2_elo = elo_ratings.get(team2_id, 1500)
        
        # 种子排名
        t1_seed = self.get_seed(seeds, team1_id, season)
        t2_seed = self.get_seed(seeds, team2_id, season)
        
        # Massey排名
        if massey is not None:
            t1_massey = self.get_massey_rank(massey, team1_id, season)
            t2_massey = self.get_massey_rank(massey, team2_id, season)
        else:
            t1_massey = t2_massey = 200
        
        # 构建特征
        features = {
            'win_pct_diff': t1_stats['win_pct'] - t2_stats['win_pct'],
            'point_diff_diff': t1_stats['point_diff'] - t2_stats['point_diff'],
            'avg_score_diff': t1_stats['avg_score'] - t2_stats['avg_score'],
            'avg_allowed_diff': t1_stats['avg_allowed'] - t2_stats['avg_allowed'],
            'last10_win_pct_diff': t1_stats['last10_win_pct'] - t2_stats['last10_win_pct'],
            'elo_diff': t1_elo - t2_elo,
            'seed_diff': t2_seed - t1_seed,  # 种子数字越小越好
            'massey_rank_diff': t2_massey - t1_massey,  # 排名越小越好
            'is_men': 1 if gender == 'men' else 0
        }
        
        return features
    
    def prepare_training_data(self, start_season=2003, end_season=2021):
        """准备训练数据"""
        print(f"准备训练数据: {start_season}-{end_season}")
        
        X_list, y_list = [], []
        
        # 男子锦标赛数据
        for season in range(start_season, end_season + 1):
            tourney = self.m_tourney[self.m_tourney['Season'] == season]
            
            for _, game in tourney.iterrows():
                w_team, l_team = game['WTeamID'], game['LTeamID']
                
                # 确保ID小的在前
                if w_team < l_team:
                    t1, t2 = w_team, l_team
                    label = 1
                else:
                    t1, t2 = l_team, w_team
                    label = 0
                
                try:
                    features = self.create_features(t1, t2, season, 'men')
                    X_list.append(features)
                    y_list.append(label)
                except:
                    continue
        
        # 女子锦标赛数据
        for season in range(max(start_season, 1998), min(end_season + 1, 2022)):
            tourney = self.w_tourney[self.w_tourney['Season'] == season]
            
            for _, game in tourney.iterrows():
                w_team, l_team = game['WTeamID'], game['LTeamID']
                
                if w_team < l_team:
                    t1, t2 = w_team, l_team
                    label = 1
                else:
                    t1, t2 = l_team, w_team
                    label = 0
                
                try:
                    features = self.create_features(t1, t2, season, 'women')
                    X_list.append(features)
                    y_list.append(label)
                except:
                    continue
        
        X = pd.DataFrame(X_list)
        y = pd.Series(y_list)
        
        print(f"训练样本数: {len(X)}")
        return X, y
    
    def train_model(self, X, y):
        """训练XGBoost模型"""
        print("训练XGBoost模型...")
        
        import xgboost as xgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import log_loss
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            max_depth=6,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            learning_rate=0.05,
            n_estimators=500,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(
            X_train, y_train
        )
        
        # 评估
        train_pred = model.predict_proba(X_train)[:, 1]
        val_pred = model.predict_proba(X_val)[:, 1]
        
        print(f"训练集 LogLoss: {log_loss(y_train, train_pred):.4f}")
        print(f"验证集 LogLoss: {log_loss(y_val, val_pred):.4f}")
        
        # 特征重要性
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n特征重要性:")
        print(importance)
        
        self.model = model
        return model
    
    def predict_all(self):
        """预测所有比赛"""
        print("\n生成预测...")
        
        predictions = []
        
        for idx, row in tqdm(self.submission.iterrows(), total=len(self.submission)):
            id_str = row['ID']
            parts = id_str.split('_')
            season = int(parts[0])
            team1_id = int(parts[1])
            team2_id = int(parts[2])
            
            # 判断性别
            if team1_id < 2000 and team2_id < 2000:
                gender = 'men'
            elif team1_id >= 3000 and team2_id >= 3000:
                gender = 'women'
            else:
                gender = 'men' if team1_id < 2000 else 'women'
            
            try:
                features = self.create_features(team1_id, team2_id, season, gender)
                X = pd.DataFrame([features])
                prob = self.model.predict_proba(X)[0, 1]
                prob = np.clip(prob, 0.001, 0.999)
            except Exception as e:
                print(f"预测 {id_str} 出错: {e}")
                prob = 0.5
            
            predictions.append({'ID': id_str, 'Pred': prob})
        
        result = pd.DataFrame(predictions)
        return result
    
    def run(self):
        """运行完整流程"""
        print("=" * 60)
        print("NCAA篮球锦标赛预测 - 优化版")
        print("=" * 60)
        
        # 1. 加载数据
        self.load_data()
        
        # 2. 准备训练数据
        X, y = self.prepare_training_data(start_season=2003, end_season=2021)
        
        # 3. 训练模型
        self.train_model(X, y)
        
        # 4. 保存模型
        with open('models/ncaa_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        print("\n模型已保存到 models/ncaa_model.pkl")
        
        # 5. 生成预测
        result = self.predict_all()
        
        # 6. 保存结果
        result.to_csv('output/sub-test.csv', index=False)
        print(f"\n预测结果已保存到 output/sub-test.csv")
        print(f"预测数量: {len(result)}")
        print(f"平均概率: {result['Pred'].mean():.4f}")
        print(f"概率范围: [{result['Pred'].min():.4f}, {result['Pred'].max():.4f}]")

def main():
    predictor = OptimizedNCAAPredictor()
    predictor.run()

if __name__ == '__main__':
    main()
