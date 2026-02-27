import pandas as pd
import numpy as np
import pickle
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class FastPredictor:
    """快速预测版本 - 批量处理"""
    
    def __init__(self, data_path='data/'):
        self.data_path = data_path
        
    def load_all(self):
        """加载数据和模型"""
        print("加载数据...")
        self.m_regular = pd.read_csv(f'{self.data_path}MRegularSeasonCompactResults.csv')
        self.m_seeds = pd.read_csv(f'{self.data_path}MNCAATourneySeeds.csv')
        self.m_massey = pd.read_csv(f'{self.data_path}MMasseyOrdinals.csv')
        
        self.w_regular = pd.read_csv(f'{self.data_path}WRegularSeasonCompactResults.csv')
        self.w_seeds = pd.read_csv(f'{self.data_path}WNCAATourneySeeds.csv')
        
        self.submission = pd.read_csv(f'{self.data_path}SampleSubmissionStage1.csv')
        
        print("加载模型...")
        with open('models/ncaa_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        
        # 预计算所有Elo评分
        print("预计算Elo评分...")
        self.elo_cache = {}
        for season in [2022, 2023, 2024, 2025, 2026]:
            self.elo_cache[('men', season)] = self.compute_elo(self.m_regular, season)
            self.elo_cache[('women', season)] = self.compute_elo(self.w_regular, season)
        
        # 预计算所有球队统计
        print("预计算球队统计...")
        self.stats_cache = {}
        for season in [2022, 2023, 2024, 2025, 2026]:
            for team_id in self.m_regular[self.m_regular['Season'] == season]['WTeamID'].unique():
                self.stats_cache[('men', team_id, season)] = self.compute_stats(self.m_regular, team_id, season)
            for team_id in self.w_regular[self.w_regular['Season'] == season]['WTeamID'].unique():
                self.stats_cache[('women', team_id, season)] = self.compute_stats(self.w_regular, team_id, season)
        
        print("预计算完成!")
    
    def compute_elo(self, games_df, season, k=20, initial=1500):
        """计算Elo评分"""
        historical = games_df[games_df['Season'] <= season].sort_values(['Season', 'DayNum'])
        ratings = defaultdict(lambda: initial)
        
        for _, game in historical.iterrows():
            w_team, l_team = game['WTeamID'], game['LTeamID']
            r_w, r_l = ratings[w_team], ratings[l_team]
            e_w = 1 / (1 + 10 ** ((r_l - r_w) / 400))
            margin = abs(game['WScore'] - game['LScore'])
            mov_mult = np.log(1 + margin) * (2.2 / ((r_w - r_l) * 0.001 + 2.2))
            ratings[w_team] = r_w + k * mov_mult * (1 - e_w)
            ratings[l_team] = r_l + k * mov_mult * (0 - (1 - e_w))
        
        return dict(ratings)
    
    def compute_stats(self, games_df, team_id, season):
        """计算球队统计"""
        season_games = games_df[games_df['Season'] == season]
        wins = season_games[season_games['WTeamID'] == team_id]
        losses = season_games[season_games['LTeamID'] == team_id]
        
        n_wins, n_losses = len(wins), len(losses)
        n_games = n_wins + n_losses
        
        if n_games == 0:
            return {'win_pct': 0.5, 'point_diff': 0, 'avg_score': 70, 'avg_allowed': 70, 'last10_win_pct': 0.5}
        
        win_pct = n_wins / n_games
        scored = wins['WScore'].sum() + losses['LScore'].sum()
        allowed = wins['LScore'].sum() + losses['WScore'].sum()
        avg_score = scored / n_games
        avg_allowed = allowed / n_games
        point_diff = avg_score - avg_allowed
        
        all_games = pd.concat([
            wins[['DayNum']].assign(Won=1),
            losses[['DayNum']].assign(Won=0)
        ]).sort_values('DayNum')
        last10 = all_games.tail(10)
        last10_win_pct = last10['Won'].mean() if len(last10) > 0 else 0.5
        
        return {
            'win_pct': win_pct,
            'point_diff': point_diff,
            'avg_score': avg_score,
            'avg_allowed': avg_allowed,
            'last10_win_pct': last10_win_pct
        }
    
    def get_seed(self, seeds_df, team_id, season):
        """获取种子排名"""
        seed_row = seeds_df[(seeds_df['Season'] == season) & (seeds_df['TeamID'] == team_id)]
        if len(seed_row) == 0:
            return 16
        seed_str = str(seed_row.iloc[0]['Seed'])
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
    
    def predict_batch(self, batch_df):
        """批量预测"""
        features_list = []
        
        for _, row in batch_df.iterrows():
            id_str = row['ID']
            parts = id_str.split('_')
            season = int(parts[0])
            team1_id = int(parts[1])
            team2_id = int(parts[2])
            
            if team1_id < 2000:
                gender = 'men'
                regular = self.m_regular
                seeds = self.m_seeds
                massey = self.m_massey
            else:
                gender = 'women'
                regular = self.w_regular
                seeds = self.w_seeds
                massey = None
            
            # 获取预计算的数据
            t1_stats = self.stats_cache.get((gender, team1_id, season), 
                                           {'win_pct': 0.5, 'point_diff': 0, 'avg_score': 70, 'avg_allowed': 70, 'last10_win_pct': 0.5})
            t2_stats = self.stats_cache.get((gender, team2_id, season),
                                           {'win_pct': 0.5, 'point_diff': 0, 'avg_score': 70, 'avg_allowed': 70, 'last10_win_pct': 0.5})
            
            elo_ratings = self.elo_cache.get((gender, season), {})
            t1_elo = elo_ratings.get(team1_id, 1500)
            t2_elo = elo_ratings.get(team2_id, 1500)
            
            t1_seed = self.get_seed(seeds, team1_id, season)
            t2_seed = self.get_seed(seeds, team2_id, season)
            
            if massey is not None:
                t1_massey = self.get_massey_rank(massey, team1_id, season)
                t2_massey = self.get_massey_rank(massey, team2_id, season)
            else:
                t1_massey = t2_massey = 200
            
            features = {
                'win_pct_diff': t1_stats['win_pct'] - t2_stats['win_pct'],
                'point_diff_diff': t1_stats['point_diff'] - t2_stats['point_diff'],
                'avg_score_diff': t1_stats['avg_score'] - t2_stats['avg_score'],
                'avg_allowed_diff': t1_stats['avg_allowed'] - t2_stats['avg_allowed'],
                'last10_win_pct_diff': t1_stats['last10_win_pct'] - t2_stats['last10_win_pct'],
                'elo_diff': t1_elo - t2_elo,
                'seed_diff': t2_seed - t1_seed,
                'massey_rank_diff': t2_massey - t1_massey,
                'is_men': 1 if gender == 'men' else 0
            }
            features_list.append(features)
        
        X = pd.DataFrame(features_list)
        probs = self.model.predict_proba(X)[:, 1]
        return np.clip(probs, 0.001, 0.999)
    
    def run(self):
        """运行预测"""
        print("=" * 60)
        print("NCAA快速预测")
        print("=" * 60)
        
        self.load_all()
        
        print(f"\n开始预测 {len(self.submission)} 场比赛...")
        
        batch_size = 10000
        predictions = []
        
        for i in range(0, len(self.submission), batch_size):
            batch = self.submission.iloc[i:i+batch_size]
            probs = self.predict_batch(batch)
            
            for j, (_, row) in enumerate(batch.iterrows()):
                predictions.append({'ID': row['ID'], 'Pred': probs[j]})
            
            if (i // batch_size) % 10 == 0:
                print(f"已处理 {i}/{len(self.submission)} 场比赛...")
        
        result = pd.DataFrame(predictions)
        result.to_csv('output/sub-test.csv', index=False)
        
        print(f"\n预测完成!")
        print(f"结果已保存到 output/sub-test.csv")
        print(f"平均概率: {result['Pred'].mean():.4f}")
        print(f"概率范围: [{result['Pred'].min():.4f}, {result['Pred'].max():.4f}]")

if __name__ == '__main__':
    predictor = FastPredictor()
    predictor.run()
