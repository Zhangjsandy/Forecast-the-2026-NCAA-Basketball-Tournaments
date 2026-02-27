# NCAA Basketball Tournament Prediction Project

## Project Overview

This project addresses the challenge of predicting outcomes for NCAA (National Collegiate Athletic Association) men's and women's basketball tournaments by building a comprehensive machine learning-based prediction system.

## Project Structure

```
2025-prediction/
├── data/                    # Raw data directory
│   ├── MTeams.csv          # Men's team information
│   ├── MRegularSeasonCompactResults.csv  # Men's regular season results
│   ├── MNCAATourneyCompactResults.csv    # Men's tournament results
│   ├── WTeams.csv          # Women's team information
│   ├── WRegularSeasonCompactResults.csv  # Women's regular season results
│   ├── WNCAATourneyCompactResults.csv    # Women's tournament results
│   ├── MMasseyOrdinals.csv # Massey ranking data
│   └── SampleSubmissionStage1.csv        # Submission template
├── src/                     # Source code directory
│   ├── data_loader.py      # Data loading module
│   ├── feature_engineering.py  # Feature engineering module
│   ├── model.py            # Prediction model module
│   ├── main.py             # Main program
│   ├── optimized_main.py   # Optimized main program
│   ├── fast_predict.py     # Fast prediction program
│   ├── batch_predict.py    # Batch prediction program
│   ├── final_predict.py   # Final prediction program
│   ├── quick_predict.py    # Quick prediction program
│   ├── simple_predict.py   # Simplified prediction program
│   ├── rolling_validation.py  # Rolling validation module
│   ├── generate_submission.py # Submission generation
│   └── analyze_results.py    # Results analysis
├── models/                  # Model files directory
│   └── ncaa_model.pkl      # Trained XGBoost model
├── output/                  # Output results directory
│   ├── sub-test.csv        # Prediction results file
│   ├── rolling_validation_summary.csv  # Validation summary
│   └── run_log.txt         # Execution log
├── docs/                    # Documentation directory
│   └── algorithm_report.tex # LaTeX algorithm documentation
└── venv/                    # Python virtual environment
```

## Algorithm Principles

### 1. Elo Rating System

The Elo rating system is a dynamic method for evaluating competitor strength in competitive sports. Core formulas:

```
E_A = 1 / (1 + 10^((R_B - R_A)/400))
R'_A = R_A + K * M * (S_A - E_A)
```

Where:
- R_A, R_B: Current Elo ratings of the two teams
- E_A: Expected win probability
- K: Update coefficient
- M: Margin of Victory multiplier
- S_A: Actual game outcome

### 2. Feature Engineering

Extracted 9 key feature dimensions:

| Feature Name           | Description                | Importance |
|------------------------|----------------------------|------------|
| seed_diff              | Seed ranking difference    | 34.62%     |
| point_diff_diff         | Average point differential difference | 10.08%     |
| elo_diff               | Elo rating difference      | 9.36%      |
| win_pct_diff           | Win percentage difference  | 8.46%      |
| is_men                 | Whether it's a men's game  | 7.77%      |
| avg_score_diff         | Average scoring difference  | 7.72%      |
| massey_rank_diff       | Massey ranking difference  | 7.57%      |
| avg_allowed_diff       | Average points allowed difference | 7.50%      |
| last10_win_pct_diff    | Last 10 games win percentage difference | 6.93%      |

### 3. XGBoost Model

Uses XGBoost classifier for binary classification prediction, predicting the probability of the first team winning.

Model parameters:
- max_depth: 6
- learning_rate: 0.05
- n_estimators: 500
- subsample: 0.8
- colsample_bytree: 0.8

## Core Modules

### Data Loader (`data_loader.py`)

Responsible for loading and managing all NCAA basketball tournament data files, including men's and women's game data. Supports loading regular season, tournament games, team information, seed rankings, and other data types.

Key methods:
- `load_all_data()`: Loads all data files
- `get_season_games()`: Retrieves game data for specific seasons
- `get_historical_games()`: Gets historical game data up to specified seasons

### Feature Engineering (`feature_engineering.py`)

Extracts and computes team features from historical game data, including basic statistics, Elo ratings, detailed technical statistics, seed rankings, and various other features.

Key methods:
- `calculate_elo_ratings()`: Computes Elo ratings for teams
- `calculate_team_season_stats()`: Calculates team statistics for specific seasons
- `create_matchup_features()`: Generates feature vectors for team matchups

### Prediction Model (`model.py`)

Uses XGBoost ensemble learning algorithm for basketball game outcome prediction. Supports both men's and women's game predictions, providing probability predictions and model evaluation capabilities.

Key methods:
- `prepare_training_data()`: Prepares training data from historical games
- `train()`: Trains the XGBoost model
- `predict()`: Predicts win probabilities
- `predict_matchup()`: Predicts single game outcomes

## Installation and Setup

### Environment Configuration

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate

# Activate virtual environment (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install pandas numpy xgboost scikit-learn tqdm
```

### Model Training

```bash
# Train the model
python src/main.py

# Or use the optimized version
python src/optimized_main.py
```

### Making Predictions

```bash
# Fast prediction
python src/fast_predict.py

# Batch prediction
python src/batch_predict.py

# Final prediction
python src/final_predict.py
```

### Analyzing Results

```bash
# Analyze prediction results
python src/analyze_results.py
```

## Usage Examples

### Basic Prediction

```python
from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from model import NCAAPredictor

# Load data
loader = DataLoader()
data = loader.load_all_data()

# Initialize feature engineering
fe = FeatureEngineer()

# Create predictor
predictor = NCAAPredictor()

# Prepare training data
X, y = predictor.prepare_training_data(loader, fe, start_season=2003, end_season=2021)

# Train model
metrics = predictor.train(X, y)

# Make prediction
probability = predictor.predict_matchup(1101, 1102, 2023, 'men', fe, loader)
print(f"Predicted win probability: {probability:.4f}")
```

### Rolling Validation

```bash
# Perform rolling validation
python src/rolling_validation.py
```

## Model Performance

### Evaluation Metrics

- **Log Loss**: Measures prediction accuracy (lower is better)
- **Brier Score**: Measures probability calibration (lower is better)
- **Feature Importance**: Identifies most predictive features

### Validation Results

Typical performance metrics:
- Training LogLoss: ~0.45-0.50
- Validation LogLoss: ~0.48-0.55
- Training Brier Score: ~0.20-0.22
- Validation Brier Score: ~0.21-0.24

## Data Sources

All data is sourced from official NCAA tournament datasets, including:
- Regular season results (compact and detailed)
- Tournament results (compact and detailed)
- Team information and seed rankings
- Massey ordinal rankings
- Conference and team data

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure compliance with NCAA data usage policies.

## Contact

For questions or contributions, please refer to the project documentation or contact the development team.

## Acknowledgments

- NCAA for providing comprehensive basketball data
- XGBoost developers for the powerful machine learning library
- Kaggle community for inspiration and best practices

---

**Note**: This project is designed for educational and research purposes. Always ensure proper data attribution and compliance with relevant usage policies.