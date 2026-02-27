import pandas as pd
import numpy as np
import pickle
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("NCAA预测 - 简化版")
print("=" * 60)

# 加载数据
print("\n加载数据...")
m_regular = pd.read_csv('data/MRegularSeasonCompactResults.csv')
m_seeds = pd.read_csv('data/MNCAATourneySeeds.csv')
m_massey = pd.read_csv('data/MMasseyOrdinals.csv')
w_regular = pd.read_csv('data/WRegularSeasonCompactResults.csv')
w_seeds = pd.read_csv('data/WNCAATourneySeeds.csv')
submission = pd.read_csv('data/SampleSubmissionStage1.csv')

print(f"需要预测: {len(submission)} 场比赛")

# 加载模型
print("加载模型...")
with open('models/ncaa_model.pkl', 'rb') as f:
    model = pickle.load(f)

# 简单的特征计算函数
def get_seed(seeds_df, team_id, season):
    seed_row = seeds_df[(seeds_df['Season'] == season) & (seeds_df['TeamID'] == team_id)]
    if len(seed_row) == 0:
        return 16
    seed_str = str(seed_row.iloc[0]['Seed'])
    match = re.search(r'(\d+)', seed_str)
    return int(match.group(1)) if match else 16

def get_stats(games_df, team_id, season):
    season_games = games_df[games_df['Season'] == season]
    wins = season_games[season_games['WTeamID'] == team_id]
    losses = season_games[season_games['LTeamID'] == team_id]
    n_wins, n_losses = len(wins), len(losses)
    n_games = n_wins + n_losses
    
    if n_games == 0:
        return 0.5, 0, 70, 70, 0.5
    
    win_pct = n_wins / n_games
    scored = wins['WScore'].sum() + losses['LScore'].sum()
    allowed = wins['LScore'].sum() + losses['WScore'].sum()
    avg_score = scored / n_games
    avg_allowed = allowed / n_games
    point_diff = avg_score - avg_allowed
    
    all_games = pd.concat([wins[['DayNum']].assign(Won=1), losses[['DayNum']].assign(Won=0)]).sort_values('DayNum')
    last10 = all_games.tail(10)
    last10_win_pct = last10['Won'].mean() if len(last10) > 0 else 0.5
    
    return win_pct, point_diff, avg_score, avg_allowed, last10_win_pct

def get_elo(games_df, team_id, season, k=20, initial=1500):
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
    
    return ratings.get(team_id, initial)

def get_massey(massey_df, team_id, season):
    if massey_df is None:
        return 200
    ranks = massey_df[(massey_df['Season'] == season) & (massey_df['TeamID'] == team_id) & (massey_df['RankingDayNum'] <= 133)]
    if len(ranks) == 0:
        return 200
    return ranks.loc[ranks['RankingDayNum'].idxmax(), 'OrdinalRank']

# 生成预测
print("\n生成预测...")
predictions = []

for idx, row in submission.iterrows():
    if idx % 50000 == 0:
        print(f"已处理 {idx}/{len(submission)} 场比赛...")
    
    id_str = row['ID']
    parts = id_str.split('_')
    season = int(parts[0])
    team1_id = int(parts[1])
    team2_id = int(parts[2])
    
    # 判断性别
    if team1_id < 2000:
        gender = 'men'
        regular = m_regular
        seeds = m_seeds
        massey = m_massey
    else:
        gender = 'women'
        regular = w_regular
        seeds = w_seeds
        massey = None
    
    # 计算特征
    t1_stats = get_stats(regular, team1_id, season)
    t2_stats = get_stats(regular, team2_id, season)
    
    t1_elo = get_elo(regular, team1_id, season)
    t2_elo = get_elo(regular, team2_id, season)
    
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
    
    X = pd.DataFrame([features])
    prob = model.predict_proba(X)[0, 1]
    prob = np.clip(prob, 0.001, 0.999)
    
    predictions.append({'ID': id_str, 'Pred': prob})

# 保存结果
result = pd.DataFrame(predictions)
result.to_csv('output/sub-test.csv', index=False)

print(f"\n预测完成!")
print(f"结果已保存到 output/sub-test.csv")
print(f"平均概率: {result['Pred'].mean():.4f}")
print(f"最小概率: {result['Pred'].min():.4f}")
print(f"最大概率: {result['Pred'].max():.4f}")
