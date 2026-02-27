import os
import sys
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.metrics import log_loss, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV

import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import DataLoader
from feature_engineering import FeatureEngineer


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with uniform bins on [0,1]."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins, right=True)

    ece = 0.0
    n = len(y_true)
    for b in range(1, n_bins + 1):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        p_hat = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += (np.sum(mask) / n) * abs(acc - p_hat)
    return float(ece)


def make_base_model(random_state: int = 42) -> xgb.XGBClassifier:
    # 与现有 `model.py` 参数尽量保持一致，但避免在滚动验证里用验证集 early-stopping 造成泄漏
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'learning_rate': 0.05,
        'n_estimators': 800,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': random_state,
        'n_jobs': -1,
    }
    return xgb.XGBClassifier(**params)


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame


def build_tourney_dataset(
    loader: DataLoader,
    fe: FeatureEngineer,
    seasons: list[int],
    genders: list[str],
    day_num_cutoff: int | None = 133,
) -> Dataset:
    rows: list[dict] = []
    y_list: list[int] = []
    meta_rows: list[dict] = []

    for season in seasons:
        for gender in genders:
            if gender == 'women' and season < 1998:
                continue

            tourney_games = loader.get_season_games(season, gender, 'tourney')
            if tourney_games is None or len(tourney_games) == 0:
                continue

            for _, game in tourney_games.iterrows():
                w_team = int(game['WTeamID'])
                l_team = int(game['LTeamID'])

                t1, t2 = (w_team, l_team) if w_team < l_team else (l_team, w_team)
                label = 1 if w_team == t1 else 0

                feats_df = fe.create_matchup_features(
                    t1, t2, season, gender, loader, day_num_cutoff=day_num_cutoff
                )
                feats = feats_df.iloc[0].to_dict()

                rows.append(feats)
                y_list.append(label)
                meta_rows.append({
                    'season': season,
                    'gender': gender,
                    'team1_id': t1,
                    'team2_id': t2,
                })

    X = pd.DataFrame(rows)
    y = pd.Series(y_list, name='label')
    meta = pd.DataFrame(meta_rows)

    # 稳健性：缺失特征统一补 0（例如女子没有 massey 排名等）
    X = X.fillna(0.0)

    return Dataset(X=X, y=y, meta=meta)


def group_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    # 防止极端概率导致 logloss 爆炸
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)

    return {
        'logloss': float(log_loss(y_true, y_prob, labels=[0, 1])),
        'brier': float(brier_score_loss(y_true, y_prob)),
        'ece_10': float(expected_calibration_error(y_true, y_prob, n_bins=10)),
    }


def fit_prefit_calibrator(
    base_model,
    X_calib: pd.DataFrame,
    y_calib: pd.Series,
    method: str,
):
    # CalibratedClassifierCV(cv='prefit') 需要 y_calib 同时含 0/1
    if y_calib.nunique() < 2:
        return None

    calibrator = CalibratedClassifierCV(base_model, method=method, cv='prefit')
    calibrator.fit(X_calib, y_calib)
    return calibrator


def main():
    parser = argparse.ArgumentParser(description='NCAA 赛季滚动验证 + 校准 + 分性别报告')
    parser.add_argument('--start_season', type=int, default=2003)
    parser.add_argument('--end_season', type=int, default=2021)
    parser.add_argument('--day_num_cutoff', type=int, default=133)
    parser.add_argument('--min_train_seasons', type=int, default=3)
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='output')

    args = parser.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 70)
    print('NCAA 赛季滚动验证 + 校准 + 分性别报告')
    print('=' * 70)

    # 1) 加载数据
    loader = DataLoader()
    loader.load_all_data()

    # 2) 特征工程
    fe = FeatureEngineer()

    genders = ['men', 'women']

    fold_rows: list[dict] = []

    seasons = list(range(args.start_season, args.end_season + 1))

    for val_season in seasons:
        train_seasons = [s for s in seasons if s < val_season]
        if len(train_seasons) < args.min_train_seasons:
            continue

        # 约定：用 val_season-1 做校准季（更符合时间顺序），其余作为 base 训练
        calib_season = val_season - 1
        base_train_seasons = [s for s in train_seasons if s < calib_season]

        if len(base_train_seasons) < 1:
            # 实在太早的年份，回退为“训练集内部CV校准”的方式（这里直接跳过校准季设定）
            base_train_seasons = train_seasons
            calib_season = None

        print(f"\n[VAL {val_season}] 训练季={base_train_seasons[0]}..{base_train_seasons[-1]}" +
              (f", 校准季={calib_season}" if calib_season is not None else ", 校准季=内部CV/无"))

        # 构建数据
        ds_train = build_tourney_dataset(loader, fe, base_train_seasons, genders, day_num_cutoff=args.day_num_cutoff)
        ds_val = build_tourney_dataset(loader, fe, [val_season], genders, day_num_cutoff=args.day_num_cutoff)

        if len(ds_train.X) == 0 or len(ds_val.X) == 0:
            print('  跳过：训练或验证样本为空')
            continue

        # 特征对齐
        X_train, X_val = ds_train.X.align(ds_val.X, join='outer', axis=1, fill_value=0.0)

        # 基础模型
        base_model = make_base_model(random_state=args.random_state)
        base_model.fit(X_train, ds_train.y)

        p_raw = base_model.predict_proba(X_val)[:, 1]

        # 校准：优先使用 calib_season（val-1），否则回退为训练集内部 CV
        p_sigmoid = None
        p_isotonic = None

        if calib_season is not None:
            ds_calib = build_tourney_dataset(loader, fe, [calib_season], genders, day_num_cutoff=args.day_num_cutoff)
            if len(ds_calib.X) > 0:
                X_calib, _ = ds_calib.X.align(X_train, join='right', axis=1, fill_value=0.0)

                sigmoid_cal = fit_prefit_calibrator(base_model, X_calib, ds_calib.y, method='sigmoid')
                isotonic_cal = fit_prefit_calibrator(base_model, X_calib, ds_calib.y, method='isotonic')

                if sigmoid_cal is not None:
                    p_sigmoid = sigmoid_cal.predict_proba(X_val)[:, 1]
                if isotonic_cal is not None:
                    p_isotonic = isotonic_cal.predict_proba(X_val)[:, 1]

        if p_sigmoid is None:
            # 训练集内部 CV 校准（不依赖校准季）
            sigmoid_cv = CalibratedClassifierCV(make_base_model(random_state=args.random_state), method='sigmoid', cv=3)
            sigmoid_cv.fit(X_train, ds_train.y)
            p_sigmoid = sigmoid_cv.predict_proba(X_val)[:, 1]

        if p_isotonic is None:
            isotonic_cv = CalibratedClassifierCV(make_base_model(random_state=args.random_state), method='isotonic', cv=3)
            isotonic_cv.fit(X_train, ds_train.y)
            p_isotonic = isotonic_cv.predict_proba(X_val)[:, 1]

        # 汇总指标：overall + 分性别
        def add_group(group_name: str, mask: np.ndarray):
            y_true = ds_val.y.values[mask]
            if len(y_true) == 0:
                return
            out = {
                'val_season': val_season,
                'group': group_name,
                'n': int(len(y_true)),
            }

            m_raw = group_metrics(y_true, p_raw[mask])
            m_sig = group_metrics(y_true, p_sigmoid[mask])
            m_iso = group_metrics(y_true, p_isotonic[mask])

            out.update({
                'logloss_raw': m_raw['logloss'],
                'brier_raw': m_raw['brier'],
                'ece10_raw': m_raw['ece_10'],
                'logloss_sigmoid': m_sig['logloss'],
                'brier_sigmoid': m_sig['brier'],
                'ece10_sigmoid': m_sig['ece_10'],
                'logloss_isotonic': m_iso['logloss'],
                'brier_isotonic': m_iso['brier'],
                'ece10_isotonic': m_iso['ece_10'],
            })
            fold_rows.append(out)

        mask_all = np.ones(len(ds_val.meta), dtype=bool)
        mask_men = (ds_val.meta['gender'].values == 'men')
        mask_women = (ds_val.meta['gender'].values == 'women')

        add_group('overall', mask_all)
        add_group('men', mask_men)
        add_group('women', mask_women)

        # 控制台简报：只打印 overall
        overall_row = [r for r in fold_rows if r['val_season'] == val_season and r['group'] == 'overall'][-1]
        print(
            f"  n={overall_row['n']} | "
            f"LL raw={overall_row['logloss_raw']:.4f} sig={overall_row['logloss_sigmoid']:.4f} iso={overall_row['logloss_isotonic']:.4f} | "
            f"ECE raw={overall_row['ece10_raw']:.4f} sig={overall_row['ece10_sigmoid']:.4f} iso={overall_row['ece10_isotonic']:.4f}"
        )

    if not fold_rows:
        print('\n没有生成任何滚动验证结果（检查 start/end season 或数据是否齐全）。')
        return

    details = pd.DataFrame(fold_rows)
    details_path = os.path.join(out_dir, 'rolling_validation_details.csv')
    details.to_csv(details_path, index=False)

    # 汇总：按 n 加权平均
    def weighted_mean(df: pd.DataFrame, col: str) -> float:
        w = df['n'].values.astype(float)
        v = df[col].values.astype(float)
        return float(np.sum(w * v) / np.sum(w))

    summary_rows = []
    for g in ['overall', 'men', 'women']:
        df_g = details[details['group'] == g]
        if len(df_g) == 0:
            continue
        summary_rows.append({
            'group': g,
            'folds': int(df_g['val_season'].nunique()),
            'n_total': int(df_g['n'].sum()),
            'logloss_raw': weighted_mean(df_g, 'logloss_raw'),
            'logloss_sigmoid': weighted_mean(df_g, 'logloss_sigmoid'),
            'logloss_isotonic': weighted_mean(df_g, 'logloss_isotonic'),
            'brier_raw': weighted_mean(df_g, 'brier_raw'),
            'brier_sigmoid': weighted_mean(df_g, 'brier_sigmoid'),
            'brier_isotonic': weighted_mean(df_g, 'brier_isotonic'),
            'ece10_raw': weighted_mean(df_g, 'ece10_raw'),
            'ece10_sigmoid': weighted_mean(df_g, 'ece10_sigmoid'),
            'ece10_isotonic': weighted_mean(df_g, 'ece10_isotonic'),
        })

    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(out_dir, 'rolling_validation_summary.csv')
    summary.to_csv(summary_path, index=False)

    # 写一份简短文本报告
    txt_path = os.path.join(out_dir, 'rolling_validation_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('NCAA 赛季滚动验证 + 校准 + 分性别报告\n')
        f.write(f"seasons={args.start_season}-{args.end_season}, day_num_cutoff={args.day_num_cutoff}\n\n")
        f.write(summary.to_string(index=False))
        f.write('\n')

    print('\n' + '=' * 70)
    print('汇总结果（按 n 加权平均）')
    print('=' * 70)
    print(summary.to_string(index=False))
    print('\n已写入:')
    print(f"  - {details_path}")
    print(f"  - {summary_path}")
    print(f"  - {txt_path}")


if __name__ == '__main__':
    main()
