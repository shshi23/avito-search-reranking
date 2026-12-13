from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_v3.parquet"
META_PATH = DATA_DIR / "feature_metadata.json"

GROUP_COL = "search_id"
TARGET_COL = "target"

RANDOM_STATE = 42

# LightGBM
LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "label_gain": [0, 1, 0, 3],
    "lambdarank_truncation_level": 13,

    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 100,

    "lambda_l1": 0.0,
    "lambda_l2": 5.0,

    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,

    "max_bin": 255,
    "n_estimators": 264,

    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
    "force_row_wise": True,
}

# CatBoost
CB_PARAMS = {
    "iterations": 284,
    "learning_rate": 0.05,
    "depth": 7,

    "loss_function": "YetiRankPairwise",
    "l2_leaf_reg": 5.0,

    "random_seed": RANDOM_STATE,
    "task_type": "CPU",
    "thread_count": -1,

    # Pairwise CPU loss не поддерживает one-hot features.
    "one_hot_max_size": 1,
    "max_ctr_complexity": 1,
    "border_count": 128,

    "verbose": 100,
    "allow_writing_files": False,
}

def load_metadata():
    if not META_PATH.exists():
        raise FileNotFoundError(META_PATH)

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    features = meta["features"]
    cats = meta["categorical"]

    assert len(features) == 64
    assert set(cats).issubset(features)

    return meta, features, cats


def get_group_sizes(df: pd.DataFrame) -> np.ndarray:
    sid = df[GROUP_COL].to_numpy()

    assert len(sid) > 0
    assert df[GROUP_COL].is_monotonic_increasing

    bounds = np.flatnonzero(sid[1:] != sid[:-1]) + 1

    sizes = np.diff(
        np.concatenate(([0], bounds, [len(sid)]))
    )

    assert sizes.sum() == len(df)

    return sizes


def filter_active_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляем выдачи, в которых все target равны нулю.
    """
    active = df.groupby(GROUP_COL, sort=False)[TARGET_COL].transform("max").gt(0) 
    result = df.loc[active].reset_index(drop=True)

    print(
        f"Active groups: {result[GROUP_COL].nunique():,} "
        f"/ {df[GROUP_COL].nunique():,}"
    )
    print(f"Active rows: {len(result):,} / {len(df):,}")

    return result


def save_manifest(features, cats, train_rows, train_groups):
    manifest = {
        "features": features,
        "categorical": cats,
        "train_rows": int(train_rows),
        "train_groups": int(train_groups),
        "lightgbm_params": LGB_PARAMS,
        "catboost_params": CB_PARAMS,
        "blend": {
            "lightgbm_weight": 0.55,
            "catboost_weight": 0.45,
            "normalization": "groupwise_percentile_rank",
        },
    }

    path = MODEL_DIR / "training_config.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Training config saved: {path}")

def load_train():
    meta, features, cats = load_metadata()

    print(f"Loading: {TRAIN_PATH}")

    df = pd.read_parquet(TRAIN_PATH)

    required = [GROUP_COL, TARGET_COL, "day"] + features
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    assert df[GROUP_COL].is_monotonic_increasing
    assert df[TARGET_COL].notna().all()
    assert set(df[TARGET_COL].unique()).issubset({0, 1, 3})

    print(f"Loaded rows: {len(df):,}")
    print(f"Groups: {df[GROUP_COL].nunique():,}")
    print(f"Days: {sorted(df['day'].unique().tolist())}")

    assert set(df["day"].unique()).issubset({0, 1, 2, 3, 4})

    # Важно: статистики признаков уже рассчитаны на полном train.
    # Здесь используем все обучающие дни 0–4.
    df = filter_active_groups(df)

    return df, features, cats

def train_lightgbm(df, features, cats):
    print("\n" + "=" * 60)
    print("TRAINING LIGHTGBM RANKER")
    print("=" * 60)

    t0 = time.time()

    X = df[features].copy()
    y = df[TARGET_COL].to_numpy(dtype=np.int32)
    groups = get_group_sizes(df)

    model = lgb.LGBMRanker(**LGB_PARAMS)

    model.fit(X, y, group=groups, categorical_feature=cats)

    elapsed = (time.time() - t0) / 60

    model_path = MODEL_DIR / "lightgbm_v3.txt"
    model.booster_.save_model(str(model_path))

    print(f"\nLightGBM training completed.")
    print(f"Rows: {len(X):,}")
    print(f"Groups: {len(groups):,}")
    print(f"Iterations: {LGB_PARAMS['n_estimators']}")
    print(f"Time: {elapsed:.1f} min")
    print(f"Saved: {model_path}")

    del X, y, groups
    gc.collect()

    return model, elapsed

def train_catboost(df, features, cats):
    print("\n" + "=" * 60)
    print("TRAINING CATBOOST RANKER")
    print("=" * 60)

    t0 = time.time()

    X = df[features].copy()
    y = df[TARGET_COL].to_numpy(dtype=np.float32)

    # CatBoost categorical features должны быть строковыми
    # или целочисленными без NaN.
    for col in cats:
        X[col] = X[col].astype("string").fillna("__MISSING__").astype(str)

    # Не допускаем бесконечных значений в числовых признаках.
    numeric_cols = [c for c in features if c not in cats]

    X[numeric_cols] = X[numeric_cols].replace([np.inf, -np.inf], np.nan)

    group_id = df[GROUP_COL].astype(str).to_numpy()

    pool = Pool(
        data=X,
        label=y,
        group_id=group_id,
        cat_features=cats,
        feature_names=features,
    )

    model = CatBoostRanker(**CB_PARAMS)

    model.fit(pool)

    elapsed = (time.time() - t0) / 60

    model_path = MODEL_DIR / "catboost_v3.cbm"
    model.save_model(str(model_path))

    print(f"\nCatBoost training completed.")
    print(f"Rows: {len(X):,}")
    print(f"Groups: {df[GROUP_COL].nunique():,}")
    print(f"Iterations: {CB_PARAMS['iterations']}")
    print(f"Time: {elapsed:.1f} min")
    print(f"Saved: {model_path}")

    del X, y, group_id, pool
    gc.collect()

    return model, elapsed

def main():
    total_start = time.time()

    df, features, cats = load_train()

    print("\nFeature count:", len(features))
    print("Categorical features:", cats)

    # Обучаем модели последовательно, чтобы не держать
    # две большие обучающие матрицы одновременно.
    lgb_model, lgb_time = train_lightgbm(
        df,
        features,
        cats,
    )

    cb_model, cb_time = train_catboost(
        df,
        features,
        cats,
    )

    save_manifest(
        features=features,
        cats=cats,
        train_rows=len(df),
        train_groups=df[GROUP_COL].nunique(),
    )

    total_time = (time.time() - total_start) / 60

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    print(f"LightGBM time: {lgb_time:.1f} min")
    print(f"CatBoost time: {cb_time:.1f} min")
    print(f"Total time: {total_time:.1f} min")

    print("\nModels:")
    print(MODEL_DIR / "lightgbm_v3.txt")
    print(MODEL_DIR / "catboost_v3.cbm")
    print(MODEL_DIR / "training_config.json")


if __name__ == "__main__":
    main()
