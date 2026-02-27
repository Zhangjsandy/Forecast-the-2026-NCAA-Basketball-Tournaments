import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """
    NCAA篮球锦标赛数据加载器
    
    负责加载和管理所有NCAA篮球锦标赛相关的数据文件，包括男子和女子比赛数据。
    支持加载常规赛、锦标赛、球队信息、种子排名等多种数据类型。
    
    Attributes:
        data_path (str): 数据文件存储路径
        men_data (dict): 男子比赛数据字典
        women_data (dict): 女子比赛数据字典
        common_data (dict): 通用数据字典
    """
    
    def __init__(self, data_path: str = 'data/'):
        """
        初始化数据加载器
        
        Args:
            data_path (str): 数据文件存储路径，默认为'data/'
        """
        self.data_path = data_path
        self.men_data = {}
        self.women_data = {}
        self.common_data = {}
        
    def load_all_data(self) -> Dict:
        """
        加载所有NCAA数据文件
        
        加载男子、女子和通用数据文件，包括球队信息、赛季数据、比赛结果等。
        
        Returns:
            Dict: 包含所有数据的字典，结构为{'men': men_data, 'women': women_data, 'common': common_data}
        """
        print("正在加载数据文件...")
        
        # 加载男子数据 - 包含所有男子篮球比赛相关数据
        self.men_data = {
            'teams': pd.read_csv(f'{self.data_path}MTeams.csv'),           # 男子球队基本信息
            'seasons': pd.read_csv(f'{self.data_path}MSeasons.csv'),       # 男子赛季信息
            'tourney_seeds': pd.read_csv(f'{self.data_path}MNCAATourneySeeds.csv'),  # 男子锦标赛种子排名
            'regular_season_compact': pd.read_csv(f'{self.data_path}MRegularSeasonCompactResults.csv'),  # 男子常规赛简化结果
            'regular_season_detailed': pd.read_csv(f'{self.data_path}MRegularSeasonDetailedResults.csv'),  # 男子常规赛详细结果
            'tourney_compact': pd.read_csv(f'{self.data_path}MNCAATourneyCompactResults.csv'),  # 男子锦标赛简化结果
            'tourney_detailed': pd.read_csv(f'{self.data_path}MNCAATourneyDetailedResults.csv'),  # 男子锦标赛详细结果
            'game_cities': pd.read_csv(f'{self.data_path}MGameCities.csv'),  # 男子比赛城市信息
            'massey_ordinals': pd.read_csv(f'{self.data_path}MMasseyOrdinals.csv'),  # 男子Massy排名数据
            'team_coaches': pd.read_csv(f'{self.data_path}MTeamCoaches.csv'),  # 男子球队教练信息
            'team_conferences': pd.read_csv(f'{self.data_path}MTeamConferences.csv'),  # 男子球队联盟信息
            'tourney_slots': pd.read_csv(f'{self.data_path}MNCAATourneySlots.csv'),  # 男子锦标赛赛程安排
            'conference_tourney': pd.read_csv(f'{self.data_path}MConferenceTourneyGames.csv'),  # 男子联盟锦标赛比赛
        }
        
        # 加载女子数据 - 包含所有女子篮球比赛相关数据
        self.women_data = {
            'teams': pd.read_csv(f'{self.data_path}WTeams.csv'),           # 女子球队基本信息
            'seasons': pd.read_csv(f'{self.data_path}WSeasons.csv'),       # 女子赛季信息
            'tourney_seeds': pd.read_csv(f'{self.data_path}WNCAATourneySeeds.csv'),  # 女子锦标赛种子排名
            'regular_season_compact': pd.read_csv(f'{self.data_path}WRegularSeasonCompactResults.csv'),  # 女子常规赛简化结果
            'regular_season_detailed': pd.read_csv(f'{self.data_path}WRegularSeasonDetailedResults.csv'),  # 女子常规赛详细结果
            'tourney_compact': pd.read_csv(f'{self.data_path}WNCAATourneyCompactResults.csv'),  # 女子锦标赛简化结果
            'tourney_detailed': pd.read_csv(f'{self.data_path}WNCAATourneyDetailedResults.csv'),  # 女子锦标赛详细结果
            'game_cities': pd.read_csv(f'{self.data_path}WGameCities.csv'),  # 女子比赛城市信息
            'team_conferences': pd.read_csv(f'{self.data_path}WTeamConferences.csv'),  # 女子球队联盟信息
            'tourney_slots': pd.read_csv(f'{self.data_path}WNCAATourneySlots.csv'),  # 女子锦标赛赛程安排
            'conference_tourney': pd.read_csv(f'{self.data_path}WConferenceTourneyGames.csv'),  # 女子联盟锦标赛比赛
        }
        
        # 加载通用数据 - 男女通用的基础数据
        self.common_data = {
            'cities': pd.read_csv(f'{self.data_path}Cities.csv'),          # 城市信息
            'conferences': pd.read_csv(f'{self.data_path}Conferences.csv'),  # 联盟信息
            'sample_submission': pd.read_csv(f'{self.data_path}SampleSubmissionStage1.csv'),  # 提交样本格式
        }
        
        print("数据加载完成!")
        self._print_data_info()
        return {
            'men': self.men_data,
            'women': self.women_data,
            'common': self.common_data
        }
    
    def _print_data_info(self):
        """
        打印加载的数据信息
        
        显示每个数据集的形状（行数和列数），便于数据质量检查。
        """
        print("\n=== 男子数据 ===")
        for key, df in self.men_data.items():
            print(f"{key}: {df.shape}")
            
        print("\n=== 女子数据 ===")
        for key, df in self.women_data.items():
            print(f"{key}: {df.shape}")
            
        print("\n=== 通用数据 ===")
        for key, df in self.common_data.items():
            print(f"{key}: {df.shape}")
    
    def get_team_list(self, gender: str = 'men') -> pd.DataFrame:
        """
        获取球队列表
        
        Args:
            gender (str): 球队性别，'men' 或 'women'
        
        Returns:
            pd.DataFrame: 包含球队ID和名称的数据框
        """
        if gender == 'men':
            return self.men_data['teams'].copy()
        else:
            return self.women_data['teams'].copy()
    
    def get_season_games(self, season: int, gender: str = 'men', 
                         game_type: str = 'regular') -> pd.DataFrame:
        """
        获取指定赛季的比赛数据
        
        Args:
            season (int): 赛季年份（如2021, 2022等）
            gender (str): 比赛性别，'men' 或 'women'
            game_type (str): 比赛类型，'regular' 常规赛或 'tourney' 锦标赛
        
        Returns:
            pd.DataFrame: 指定赛季和类型的比赛数据
        """
        data_dict = self.men_data if gender == 'men' else self.women_data
        
        if game_type == 'regular':
            df = data_dict['regular_season_compact'].copy()
        else:
            df = data_dict['tourney_compact'].copy()
            
        return df[df['Season'] == season].copy()
    
    def get_historical_games(self, end_season: int, gender: str = 'men',
                            game_type: str = 'both') -> pd.DataFrame:
        """
        获取历史比赛数据（到指定赛季为止）
        
        获取从最早赛季到指定赛季的所有历史比赛数据，可用于模型训练。
        
        Args:
            end_season (int): 截止赛季年份
            gender (str): 比赛性别，'men' 或 'women'
            game_type (str): 比赛类型，'regular' 常规赛, 'tourney' 锦标赛, 或 'both' 两者
        
        Returns:
            pd.DataFrame: 历史比赛数据，包含GameType列标识比赛类型
        """
        data_dict = self.men_data if gender == 'men' else self.women_data
        
        games_list = []
        
        # 处理常规赛数据
        if game_type in ['regular', 'both']:
            regular = data_dict['regular_season_compact'].copy()
            regular = regular[regular['Season'] <= end_season]
            regular['GameType'] = 'Regular'  # 添加比赛类型标识
            games_list.append(regular)
            
        # 处理锦标赛数据
        if game_type in ['tourney', 'both']:
            tourney = data_dict['tourney_compact'].copy()
            tourney = tourney[tourney['Season'] <= end_season]
            tourney['GameType'] = 'Tourney'  # 添加比赛类型标识
            games_list.append(tourney)
        
        # 合并所有比赛数据
        if games_list:
            return pd.concat(games_list, ignore_index=True)
        return pd.DataFrame()

if __name__ == '__main__':
    """
    模块测试代码
    
    当直接运行此文件时，会加载所有数据并显示基本信息。
    """
    loader = DataLoader()
    data = loader.load_all_data()
