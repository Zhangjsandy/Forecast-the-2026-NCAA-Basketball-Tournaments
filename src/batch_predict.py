import pandas as pd
import numpy as np
import pickle
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("NCAA预测 - 批量处理版")
print("=" * 60)

# 加载数据
print("\n[1/5] 加载数据...")
m_regular = pd.read_csv('data/MRegularSeasonCompactResults.csv')
m_seeds = pd.read_csv('data/MNCAATourneySeeds.csv')
m_massey = pd.read_csv('data/MMasseyOrdinals.csv')
w_regular = pd.read_csv('data/WRegularSeasonCompactResults.csv')
w_seeds = pd.read_csv('data/WNCAATourneySeeds.csv')
submission = pd.read_csv('data/SampleSubmissionStage1.csv')

print(f"需要预测: {len(submission)} 场比赛")

# 加载模型
print("\n[2/5] 加载模型...")
with open('models/ncaa_model.pkl', 'rb') as f:
    model = pickle.load(f)
print("模型加载完成")

# 预计算所有Elo评分
print("\n[3/5] 预计算Elo评分...")
elo_cache = {}
for season in [2022, 2023, 2024, 2025, 2026]:
    for gender, games in [('men', m_regular), ('women', w_regular)]:
        historical = games[games['Season'] <= season].sort_values(['Season', 'DayNum'])
        ratings = defaultdict(lambda: 1500)
        
        for _, game in historical.iterrows():
            w_team, l_team = game['WTeamID'], game['LTeamID']
            r_w, r_l = ratings[w_team], ratings[l_team]
            e_w = 1 / (1 + 10 ** ((r_l - r_w) / 400))
            margin = abs(game['WScore'] - game['LScore'])
            mov_mult = np.log(1 + margin) * (2.2 / ((r_w - r_l) * 0.001 + 2.2))
            ratings[w_team] = r_w + 20 * mov_mult * (1 - e_w)
            ratings[l_team] = r_l + 20 * mov_mult * (0 - (1 - e_w))
        
        elo_cache[(gender, season)] = dict(ratings)

print(f"预计算了 {len(elo_cache)} 个赛季的Elo评分")

# 预计算所有球队统计
print("\n[4/5] 预计算球队统计...")
stats_cache = {}
for season in [2022, 2023, 2024, 2025, 2026]:
    for gender, games in [('men', m_regular), ('women', w_regular)]:
        season_games = games[games['Season'] == season]
        for team_id in pd.concat([season_games['WTeamID'], season_games['LTeamID']]).unique():
            wins = season_games[season_games['WTeamID'] == team_id]
            losses = season_games[season_games['LTeamID'] == team_id]
            n_wins, n_losses = len(wins), len(losses)
            n_games = n_wins + n_losses
            
            if n_games == 0:
                stats = (0.5, 0, 70, 70, 0.5)
            else:
                win_pct = n_wins / n_games
                scored = wins['WScore'].sum() + losses['LScore'].sum()
                allowed = wins['LScore'].sum() + losses['WScore'].sum()
                avg_score = scored / n_games
                avg_allowed = allowed / n_games
                point_diff = avg_score - avg_allowed
                
                all_games = pd.concat([wins[['DayNum']].assign(Won=1), losses[['DayNum']].assign(Won=0)]).sort_values('DayNum')
                last10 = all_games.tail(10)
                last10_win_pct = last10['Won'].mean() if len(last10) > 0 else 0.5
                
                stats = (win_pct, point_diff, avg_score, avg_allowed, last10_win_pct)
            
            stats_cache[(gender, team_id, season)] = stats

print(f"预计算了 {len(stats_cache)} 个球队统计")

# 辅助函数
def get_seed(seeds_df, team_id, season):
    seed_row = seeds_df[(seeds_df['Season'] == season) & (seeds_df['TeamID'] == team_id)]
    if len(seed_row) == 0:
        return 16
    seed_str = str(seed_row.iloc[0]['Seed'])
    match = re.search(r'(\d+)', seed_str)
    return int(match.group(1)) if match else 16

def get_massey(massey_df, team_id, season):
    if massey_df is None:
        return 200
    ranks = massey_df[(massey_df['Season'] == season) & (massey_df['TeamID'] == team_id) & (massey_df['RankingDayNum'] <= 133)]
    if len(ranks) == 0:
        return 200
    return ranks.loc[ranks['RankingDayNum'].idxmax(), 'OrdinalRank']

# 批量生成预测
print("\n[5/5] 生成预测...")
batch_size = 5000
predictions = []

for batch_start in range(0, len(submission), batch_size):
    batch_end = min(batch_start + batch_size, len(submission))
    batch = submission.iloc[batch_start:batch_end]
    
    batch_features = []
    
    for _, row in batch.iterrows():
        id_str = row['ID']
        parts = id_str.split('_')
        season = int(parts[0])
        team1_id = int(parts[1])
        team2_id = int(parts[2])
        
        if team1_id < 2000:
            gender = 'men'
            seeds = m_seeds
            massey = m_massey
        else:
            gender = 'women'
            seeds = w_seeds
            massey = None
        
        t1_stats = stats_cache.get((gender, team1_id, season), (0.5, 0, 70, 70, 0.5))
        t2_stats = stats_cache.get((gender, team2_id, season), (0.5, 0, 70, 70, 0.5))
        
        t1_elo = elo_cache.get((gender, season), {}).get(team1_id, 1500)
        t2_elo = elo_cache.get((gender, season), {}).get(team2_id, 1500)
        
        t1_seed = get_seed(seeds, team1_id, season)
        t2_seed = get_seed(seeds, team2_id, season)
        
        t1_massey = get_massey(massey, team1_id, season) if massey is not None else 200
        t2_massey = get_massey(massey, team2_id, season) if massey is not None else 200
        
        features = {
            'win_pct_diff': t1_stats[0] - t2_stats[0],
            'point_diff_diff': t1_stats[1] - t2_stats[1],
            'avg_score_diff': t1_stats[2] - t2_stats[2],
            'avg_allowed_diff': t1_stats[3] - t2_stats[3],
            'last10_win_pct_diff': t1_stats[4] - t2_stats[4],
            'elo_diff': t1_elo - t2_elo,
            'seed_diff': t2_seed - t1_seed,
            'massey_rank_diff': t2_massey - t1_massey,
            'is_men': 1 if gender == 'men' else 0
        }
        batch_features.append(features)
    
    # 批量预测
    X = pd.DataFrame(batch_features)
    probs = model.predict_proba(X)[:, 1]
    probs = np.clip(probs, 0.001, 0.999)
    
    for i, (_, row) in enumerate(batch.iterrows()):
        predictions.append({'ID': row['ID'], 'Pred': probs[i]})
    
    if (batch_start // batch_size) % 5 == 0:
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
