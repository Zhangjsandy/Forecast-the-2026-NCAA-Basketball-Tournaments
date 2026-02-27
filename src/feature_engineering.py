import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    """
    NCAA篮球锦标赛特征工程类
    
    负责从历史比赛数据中提取和计算球队特征，包括基础统计、Elo评分、
    详细技术统计、种子排名等多种特征。
    
    Attributes:
        team_stats_cache (dict): 球队基础统计缓存
        detailed_stats_cache (dict): 详细技术统计缓存
        elo_ratings (dict): Elo评分缓存
    """
    
    def __init__(self):
        """初始化特征工程类"""
        self.team_stats_cache = {}
        self.detailed_stats_cache = {}
        self.elo_ratings = {}
        
    def calculate_elo_ratings(self, games_df: pd.DataFrame, 
                              initial_rating: float = 1500,
                              k_factor: float = 20) -> Dict[int, float]:
        """
        计算Elo评分
        
        Elo评分系统是竞技体育中广泛使用的评分系统，通过比赛结果动态调整球队评分。
        考虑比赛胜负和分差，使用Margin of Victory (MOV) 乘数来调整评分变化幅度。
        
        Args:
            games_df (pd.DataFrame): 比赛数据框，包含Season, DayNum, WTeamID, LTeamID, WScore, LScore
            initial_rating (float): 初始Elo评分，默认为1500
            k_factor (float): 评分调整系数，控制评分变化幅度，默认为20
        
        Returns:
            Dict[int, float]: 球队ID到Elo评分的映射字典
        """
        elo_ratings = defaultdict(lambda: initial_rating)
        
        # 按时间顺序处理比赛，确保评分更新符合时间顺序
        games_sorted = games_df.sort_values(['Season', 'DayNum'])
        
        for _, game in games_sorted.iterrows():
            w_team = game['WTeamID']  # 获胜球队ID
            l_team = game['LTeamID']  # 失败球队ID
            
            # 获取当前评分
            r_w = elo_ratings[w_team]
            r_l = elo_ratings[l_team]
            
            # 计算期望胜率（基于当前评分差）
            e_w = 1 / (1 + 10 ** ((r_l - r_w) / 400))  # 获胜球队期望胜率
            e_l = 1 / (1 + 10 ** ((r_w - r_l) / 400))  # 失败球队期望胜率
            
            # 更新评分，考虑分差影响
            margin = game['WScore'] - game['LScore']  # 比赛分差
            mov_multiplier = np.log(1 + abs(margin)) * (2.2 / ((r_w - r_l) * 0.001 + 2.2))
            
            # 更新获胜和失败球队的Elo评分
            elo_ratings[w_team] = r_w + k_factor * mov_multiplier * (1 - e_w)
            elo_ratings[l_team] = r_l + k_factor * mov_multiplier * (0 - e_l)
        
        return dict(elo_ratings)
    
    def calculate_team_season_stats(self, games_df: pd.DataFrame,
                                    team_id: int, season: int,
                                    day_num_cutoff: int | None = None) -> Dict:
        """
        计算球队在指定赛季（可选截止到指定 DayNum）的统计数据
        
        计算球队在指定赛季的基础统计数据，包括胜率、得分统计、主客场表现等。
        支持按DayNum截止，用于模拟锦标赛开打前的可用信息。
        
        Args:
            games_df (pd.DataFrame): 比赛数据框
            team_id (int): 球队ID
            season (int): 赛季年份
            day_num_cutoff (int | None): DayNum截止值，None表示不截止
        
        Returns:
            Dict: 包含球队统计数据的字典
        """
        # 筛选指定赛季的比赛数据
        season_games = games_df[games_df['Season'] == season]
        
        # 如果指定了DayNum截止，进一步筛选数据
        if day_num_cutoff is not None and 'DayNum' in season_games.columns:
            season_games = season_games[season_games['DayNum'] <= day_num_cutoff]
        
        # 获胜比赛 - 该球队作为获胜方的比赛
        wins = season_games[season_games['WTeamID'] == team_id]
        # 失败比赛 - 该球队作为失败方的比赛
        losses = season_games[season_games['LTeamID'] == team_id]
        
        stats = {}
        
        # 基础胜负统计
        stats['wins'] = len(wins)  # 获胜场次
        stats['losses'] = len(losses)  # 失败场次
        stats['games'] = stats['wins'] + stats['losses']  # 总比赛场次
        stats['win_pct'] = stats['wins'] / stats['games'] if stats['games'] > 0 else 0  # 胜率
        
        # 得分统计 - 区分获胜和失败时的表现
        if len(wins) > 0:
            stats['avg_points_scored_w'] = wins['WScore'].mean()  # 获胜时场均得分
            stats['avg_points_allowed_w'] = wins['LScore'].mean()  # 获胜时场均失分
        else:
            stats['avg_points_scored_w'] = 0
            stats['avg_points_allowed_w'] = 0
            
        if len(losses) > 0:
            stats['avg_points_scored_l'] = losses['LScore'].mean()  # 失败时场均得分
            stats['avg_points_allowed_l'] = losses['WScore'].mean()  # 失败时场均失分
        else:
            stats['avg_points_scored_l'] = 0
            stats['avg_points_allowed_l'] = 0
        
        # 总得分统计 - 综合所有比赛
        total_scored = (wins['WScore'].sum() if len(wins) > 0 else 0) + \
                       (losses['LScore'].sum() if len(losses) > 0 else 0)
        total_allowed = (wins['LScore'].sum() if len(wins) > 0 else 0) + \
                        (losses['WScore'].sum() if len(losses) > 0 else 0)
        
        stats['avg_points_scored'] = total_scored / stats['games'] if stats['games'] > 0 else 0  # 场均得分
        stats['avg_points_allowed'] = total_allowed / stats['games'] if stats['games'] > 0 else 0  # 场均失分
        stats['point_diff'] = stats['avg_points_scored'] - stats['avg_points_allowed']  # 场均净胜分
        
        # 主客场统计
        home_wins = wins[wins['WLoc'] == 'H']
        away_wins = wins[wins['WLoc'] == 'A']
        neutral_wins = wins[wins['WLoc'] == 'N']
        
        home_losses = losses[losses['WLoc'] == 'A']  # 对手主场即我方客场
        away_losses = losses[losses['WLoc'] == 'H']
        neutral_losses = losses[losses['WLoc'] == 'N']
        
        stats['home_wins'] = len(home_wins)
        stats['home_losses'] = len(home_losses)
        stats['home_win_pct'] = stats['home_wins'] / (stats['home_wins'] + stats['home_losses']) \
                                if (stats['home_wins'] + stats['home_losses']) > 0 else 0
        
        stats['away_wins'] = len(away_wins)
        stats['away_losses'] = len(away_losses)
        stats['away_win_pct'] = stats['away_wins'] / (stats['away_wins'] + stats['away_losses']) \
                                if (stats['away_wins'] + stats['away_losses']) > 0 else 0
        
        # 最近10场比赛表现（势头）
        team_games = pd.concat([
            wins[['Season', 'DayNum', 'WScore', 'LScore']].assign(Result=1),
            losses[['Season', 'DayNum', 'LScore', 'WScore']].assign(Result=0)
        ])
        team_games = team_games.sort_values(['Season', 'DayNum'])
        
        if len(team_games) >= 10:
            recent = team_games.tail(10)
            stats['last10_wins'] = recent['Result'].sum()
            stats['last10_win_pct'] = stats['last10_wins'] / 10
        else:
            stats['last10_wins'] = team_games['Result'].sum() if len(team_games) > 0 else 0
            stats['last10_win_pct'] = stats['last10_wins'] / len(team_games) if len(team_games) > 0 else 0
        
        return stats
    
    def calculate_detailed_stats(self, detailed_games_df: pd.DataFrame,
                                 team_id: int, season: int,
                                 day_num_cutoff: int | None = None) -> Dict:
        """
        从详细比赛数据计算高级统计指标（可选截止到指定 DayNum）
        """
        season_games = detailed_games_df[detailed_games_df['Season'] == season]
        if day_num_cutoff is not None and 'DayNum' in season_games.columns:
            season_games = season_games[season_games['DayNum'] <= day_num_cutoff]
        
        wins = season_games[season_games['WTeamID'] == team_id]
        losses = season_games[season_games['LTeamID'] == team_id]
        
        stats = {}
        
        if len(wins) > 0:
            # 进攻统计（获胜时）
            stats['w_fgm'] = wins['WFGM'].mean()
            stats['w_fga'] = wins['WFGA'].mean()
            stats['w_fgpct'] = wins['WFGM'].sum() / wins['WFGA'].sum() if wins['WFGA'].sum() > 0 else 0
            stats['w_fgm3'] = wins['WFGM3'].mean()
            stats['w_fga3'] = wins['WFGA3'].mean()
            stats['w_fg3pct'] = wins['WFGM3'].sum() / wins['WFGA3'].sum() if wins['WFGA3'].sum() > 0 else 0
            stats['w_ftm'] = wins['WFTM'].mean()
            stats['w_fta'] = wins['WFTA'].mean()
            stats['w_ftpct'] = wins['WFTM'].sum() / wins['WFTA'].sum() if wins['WFTA'].sum() > 0 else 0
            stats['w_or'] = wins['WOR'].mean()
            stats['w_dr'] = wins['WDR'].mean()
            stats['w_tr'] = stats['w_or'] + stats['w_dr']
            stats['w_ast'] = wins['WAst'].mean()
            stats['w_to'] = wins['WTO'].mean()
            stats['w_stl'] = wins['WStl'].mean()
            stats['w_blk'] = wins['WBlk'].mean()
            stats['w_pf'] = wins['WPF'].mean()
        else:
            for key in ['w_fgm', 'w_fga', 'w_fgpct', 'w_fgm3', 'w_fga3', 'w_fg3pct',
                       'w_ftm', 'w_fta', 'w_ftpct', 'w_or', 'w_dr', 'w_tr', 'w_ast',
                       'w_to', 'w_stl', 'w_blk', 'w_pf']:
                stats[key] = 0
        
        if len(losses) > 0:
            # 进攻统计（失败时）
            stats['l_fgm'] = losses['LFGM'].mean()
            stats['l_fga'] = losses['LFGA'].mean()
            stats['l_fgpct'] = losses['LFGM'].sum() / losses['LFGA'].sum() if losses['LFGA'].sum() > 0 else 0
            stats['l_fgm3'] = losses['LFGM3'].mean()
            stats['l_fga3'] = losses['LFGA3'].mean()
            stats['l_fg3pct'] = losses['LFGM3'].sum() / losses['LFGA3'].sum() if losses['LFGA3'].sum() > 0 else 0
            stats['l_ftm'] = losses['LFTM'].mean()
            stats['l_fta'] = losses['LFTA'].mean()
            stats['l_ftpct'] = losses['LFTM'].sum() / losses['LFTA'].sum() if losses['LFTA'].sum() > 0 else 0
            stats['l_or'] = losses['LOR'].mean()
            stats['l_dr'] = losses['LDR'].mean()
            stats['l_tr'] = stats['l_or'] + stats['l_dr']
            stats['l_ast'] = losses['LAst'].mean()
            stats['l_to'] = losses['LTO'].mean()
            stats['l_stl'] = losses['LStl'].mean()
            stats['l_blk'] = losses['LBlk'].mean()
            stats['l_pf'] = losses['LPF'].mean()
        else:
            for key in ['l_fgm', 'l_fga', 'l_fgpct', 'l_fgm3', 'l_fga3', 'l_fg3pct',
                       'l_ftm', 'l_fta', 'l_ftpct', 'l_or', 'l_dr', 'l_tr', 'l_ast',
                       'l_to', 'l_stl', 'l_blk', 'l_pf']:
                stats[key] = 0
        
        # 加权平均（根据胜负场次）
        total_games = len(wins) + len(losses)
        if total_games > 0:
            w_weight = len(wins) / total_games
            l_weight = len(losses) / total_games
            
            stats['fgpct'] = stats['w_fgpct'] * w_weight + stats['l_fgpct'] * l_weight
            stats['fg3pct'] = stats['w_fg3pct'] * w_weight + stats['l_fg3pct'] * l_weight
            stats['ftpct'] = stats['w_ftpct'] * w_weight + stats['l_ftpct'] * l_weight
            stats['avg_or'] = stats['w_or'] * w_weight + stats['l_or'] * l_weight
            stats['avg_dr'] = stats['w_dr'] * w_weight + stats['l_dr'] * l_weight
            stats['avg_tr'] = stats['w_tr'] * w_weight + stats['l_tr'] * l_weight
            stats['avg_ast'] = stats['w_ast'] * w_weight + stats['l_ast'] * l_weight
            stats['avg_to'] = stats['w_to'] * w_weight + stats['l_to'] * l_weight
            stats['avg_stl'] = stats['w_stl'] * w_weight + stats['l_stl'] * l_weight
            stats['avg_blk'] = stats['w_blk'] * w_weight + stats['l_blk'] * l_weight
        else:
            for key in ['fgpct', 'fg3pct', 'ftpct', 'avg_or', 'avg_dr', 'avg_tr',
                       'avg_ast', 'avg_to', 'avg_stl', 'avg_blk']:
                stats[key] = 0
        
        return stats
    
    def get_seed_number(self, seed_str: str) -> int:
        """
        从种子字符串中提取数字
        
        种子字符串格式如"W01", "X16"等，需要提取其中的数字部分。
        
        Args:
            seed_str (str): 种子字符串
        
        Returns:
            int: 种子数字，如果无法提取则返回16（默认值）
        """
        if pd.isna(seed_str):
            return 16  # 默认值
        
        # 使用正则表达式提取数字部分
        import re
        match = re.search(r'(\d+)', str(seed_str))
        return int(match.group(1)) if match else 16
    
    def get_massey_ranking(self, massey_df: pd.DataFrame, team_id: int, 
                          season: int, day_num: int = 133) -> float:
        """
        获取Massey排名
        
        Massey排名是NCAA篮球中常用的排名系统，提供球队实力评估。
        
        Args:
            massey_df (pd.DataFrame): Massey排名数据框
            team_id (int): 球队ID
            season (int): 赛季年份
            day_num (int): DayNum截止值，默认为133（常规赛结束）
        
        Returns:
            float: Massey排名值，如果找不到则返回200（默认排名）
        """
        # 筛选指定赛季、球队和DayNum的排名数据
        rankings = massey_df[
            (massey_df['Season'] == season) & 
            (massey_df['TeamID'] == team_id) &
            (massey_df['RankingDayNum'] <= day_num)
        ]
        
        if len(rankings) == 0:
            return 200  # 默认排名
        
        # 取最新的排名（DayNum最大的记录）
        latest = rankings.loc[rankings['RankingDayNum'].idxmax()]
        return latest['OrdinalRank']
    
    def create_matchup_features(self, team1_id: int, team2_id: int,
                                season: int, gender: str,
                                data_loader,
                                day_num_cutoff: int | None = 133) -> pd.DataFrame:
        """
        创建两队对决的特征向量
        
        为两支球队的对决生成综合特征向量，包括基础统计差异、Elo评分差异、
        种子排名差异、Massey排名差异等多种特征。
        
        默认使用该赛季常规赛 DayNum<=133 的信息（模拟锦标赛开打前可用信息），
        以便做严格的赛季滚动验证时不会引入时序穿越。
        
        Args:
            team1_id (int): 第一支球队ID
            team2_id (int): 第二支球队ID
            season (int): 赛季年份
            gender (str): 比赛性别，'men' 或 'women'
            data_loader: 数据加载器实例
            day_num_cutoff (int | None): DayNum截止值，默认为133（常规赛结束）
        
        Returns:
            pd.DataFrame: 包含两队对决特征的数据框
        """
        data = data_loader.men_data if gender == 'men' else data_loader.women_data

        regular_games = data['regular_season_compact']
        detailed_games = data.get('regular_season_detailed')
        massey_df = data.get('massey_ordinals')
        seeds_df = data['tourney_seeds']

        cutoff_key = int(day_num_cutoff) if day_num_cutoff is not None else None

        # ---- 预计算/缓存：球队赛季统计 ----
        def _get_team_season_stats(team_id: int) -> Dict:
            cache_key = (gender, season, cutoff_key, team_id, 'compact')
            if cache_key in self.team_stats_cache:
                return self.team_stats_cache[cache_key]
            stats = self.calculate_team_season_stats(
                regular_games, team_id, season, day_num_cutoff=day_num_cutoff
            )
            self.team_stats_cache[cache_key] = stats
            return stats

        def _get_team_detailed_stats(team_id: int) -> Dict:
            if detailed_games is None or len(detailed_games) == 0:
                return {}
            cache_key = (gender, season, cutoff_key, team_id, 'detailed')
            if cache_key in self.detailed_stats_cache:
                return self.detailed_stats_cache[cache_key]
            stats = self.calculate_detailed_stats(
                detailed_games, team_id, season, day_num_cutoff=day_num_cutoff
            )
            self.detailed_stats_cache[cache_key] = stats
            return stats

        team1_stats = _get_team_season_stats(team1_id)
        team2_stats = _get_team_season_stats(team2_id)

        features: Dict[str, float] = {}

        # ---- 基础统计差异 ----
        features['win_pct_diff'] = team1_stats['win_pct'] - team2_stats['win_pct']
        features['point_diff_diff'] = team1_stats['point_diff'] - team2_stats['point_diff']
        features['avg_points_scored_diff'] = team1_stats['avg_points_scored'] - team2_stats['avg_points_scored']
        features['avg_points_allowed_diff'] = team1_stats['avg_points_allowed'] - team2_stats['avg_points_allowed']

        # ---- 主客场表现差异 ----
        features['home_win_pct_diff'] = team1_stats['home_win_pct'] - team2_stats['home_win_pct']
        features['away_win_pct_diff'] = team1_stats['away_win_pct'] - team2_stats['away_win_pct']

        # ---- 最近状态差异 ----
        features['last10_win_pct_diff'] = team1_stats['last10_win_pct'] - team2_stats['last10_win_pct']

        # ---- 详细统计差异（缺失则默认 0） ----
        team1_detailed = _get_team_detailed_stats(team1_id)
        team2_detailed = _get_team_detailed_stats(team2_id)

        for k in ['fgpct', 'fg3pct', 'ftpct', 'avg_or', 'avg_dr', 'avg_tr',
                  'avg_ast', 'avg_to', 'avg_stl', 'avg_blk']:
            features[f'{k}_diff'] = team1_detailed.get(k, 0) - team2_detailed.get(k, 0)

        # ---- Elo 评分差异（按 cutoff 截断） ----
        elo_cache_key = (gender, season, cutoff_key)
        if elo_cache_key in self.elo_ratings:
            elo_ratings = self.elo_ratings[elo_cache_key]
        else:
            past = regular_games[regular_games['Season'] < season]
            current = regular_games[regular_games['Season'] == season]
            if day_num_cutoff is not None and 'DayNum' in current.columns:
                current = current[current['DayNum'] <= day_num_cutoff]
            all_games = pd.concat([past, current], ignore_index=True)
            elo_ratings = self.calculate_elo_ratings(all_games)
            self.elo_ratings[elo_cache_key] = elo_ratings

        features['elo_diff'] = elo_ratings.get(team1_id, 1500) - elo_ratings.get(team2_id, 1500)
        features['team1_elo'] = elo_ratings.get(team1_id, 1500)
        features['team2_elo'] = elo_ratings.get(team2_id, 1500)

        # ---- Massey 排名差异（女子默认 0；男子按 cutoff 截断到同一时间点） ----
        massey_day = cutoff_key if cutoff_key is not None else 133
        if massey_df is not None and len(massey_df) > 0:
            team1_rank = self.get_massey_ranking(massey_df, team1_id, season, day_num=massey_day)
            team2_rank = self.get_massey_ranking(massey_df, team2_id, season, day_num=massey_day)
            features['massey_rank_diff'] = team2_rank - team1_rank
        else:
            features['massey_rank_diff'] = 0.0

        # ---- 种子排名差异 ----
        team1_seed = seeds_df[(seeds_df['Season'] == season) & (seeds_df['TeamID'] == team1_id)]
        team2_seed = seeds_df[(seeds_df['Season'] == season) & (seeds_df['TeamID'] == team2_id)]

        features['team1_seed'] = self.get_seed_number(team1_seed.iloc[0]['Seed']) if len(team1_seed) > 0 else 16
        features['team2_seed'] = self.get_seed_number(team2_seed.iloc[0]['Seed']) if len(team2_seed) > 0 else 16
        features['seed_diff'] = features['team2_seed'] - features['team1_seed']

        # ---- 性别特征 ----
        features['is_men'] = 1 if gender == 'men' else 0

        return pd.DataFrame([features])

if __name__ == '__main__':
    """
    模块测试代码
    
    当直接运行此文件时，会测试特征工程功能。
    """
    from data_loader import DataLoader
    
    # 加载数据
    loader = DataLoader()
    data = loader.load_all_data()
    
    # 创建特征工程实例
    fe = FeatureEngineer()
    
    # 测试特征生成功能
    features = fe.create_matchup_features(1101, 1102, 2022, 'men', loader)
    print("生成的特征向量：")
    print(features)
