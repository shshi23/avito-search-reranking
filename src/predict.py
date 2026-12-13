from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRanker, Pool


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

DEFAULT_TEST = DATA_DIR / "test_v3.parquet"
DEFAULT_CONFIG = MODEL_DIR / "training_config.json"
DEFAULT_LGB_MODEL = MODEL_DIR / "lightgbm_v3.txt"
DEFAULT_CB_MODEL = MODEL_DIR / "catboost_v3.cbm"
DEFAULT_OUTPUT = DATA_DIR / "test_predictions.csv"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--lgb-model", type=Path, default=DEFAULT_LGB_MODEL)
    parser.add_argument("--cb-model", type=Path, default=DEFAULT_CB_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()

def main():
    args = parse_args()

    print("Loading configuration...")
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    features = config["features"]
    categorical = config.get("categorical", config.get("cats", []))

    print(f"Features: {len(features)}")
    print(f"Categorical features: {categorical}")

    print("\nLoading test data...")
    df = pd.read_parquet(args.test)

    required = {"search_id", *features}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns in test data: {sorted(missing)}")

    # Восстанавливаем item_id из исходного тестового файла.
    raw_test_path = ROOT / "data" / "raw" / "test.csv.gz"

    if not raw_test_path.exists():
        raw_test_path = ROOT / "test.csv.gz"

    if not raw_test_path.exists():
        raise FileNotFoundError(
            "Cannot find raw test.csv.gz to restore item_id"
        )

    raw_test = pd.read_csv(
        raw_test_path,
        usecols=["search_id", "item_id"],
    )

    if len(raw_test) != len(df):
        raise ValueError(
            f"Row count mismatch: features={len(df)}, raw_test={len(raw_test)}"
        )

    if not np.array_equal(
        df["search_id"].to_numpy(),
        raw_test["search_id"].to_numpy(),
    ):
        raise ValueError(
            "search_id order mismatch between test_v3.parquet and raw test.csv.gz"
        )

    df["item_id"] = raw_test["item_id"].to_numpy()

    if df.duplicated(["search_id", "item_id"]).any():
        raise ValueError("Duplicate search_id/item_id pairs in test data")

    X = df[features].copy()

    for col in features:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].replace([np.inf, -np.inf], np.nan)

    print(f"Test rows: {len(df):,}")
    print(f"Test groups: {df['search_id'].nunique():,}")

    print("\nLoading LightGBM model...")
    lgb_model = lgb.Booster(model_file=str(args.lgb_model))

    print("Predicting with LightGBM...")
    lgb_scores = lgb_model.predict(X, num_threads=-1)

    print("\nPreparing data for CatBoost...")
    X_cb = X.copy()

    for col in categorical:
        X_cb[col] = X_cb[col].fillna("__MISSING__").astype(str)

    cb_pool = Pool(
        data=X_cb,
        cat_features=categorical,
        feature_names=features,
    )

    print("Loading CatBoost model...")
    cb_model = CatBoostRanker()
    cb_model.load_model(str(args.cb_model))

    print("Predicting with CatBoost...")
    cb_scores = cb_model.predict(cb_pool)

    print("\nCalculating within-group ranks...")
    pred = df[["search_id", "item_id"]].copy()
    pred["lgb_score"] = lgb_scores
    pred["cb_score"] = cb_scores

    pred["lgb_rank"] = pred.groupby("search_id")["lgb_score"].rank(
        method="average", ascending=True, pct=True
    )
    pred["cb_rank"] = pred.groupby("search_id")["cb_score"].rank(
        method="average", ascending=True, pct=True
    )

    pred["score"] = 0.55 * pred["lgb_rank"] + 0.45 * pred["cb_rank"]

    if not np.isfinite(pred["score"]).all():
        raise ValueError("Non-finite values found in final scores")

    result = pred[["search_id", "item_id", "score"]]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.10f")

    print("\nPrediction summary:")
    print(result["score"].describe())
    print(f"\nSaved predictions to: {args.output}")


if __name__ == "__main__":
    main()
