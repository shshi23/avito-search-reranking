from __future__ import annotations

import json
import gc
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_COL = "search_id"
TARGET_COL = "target"

TRAIN_FILE = "train.csv.gz"
TEST_FILE = "test.csv.gz"

RANDOM_STATE = 42

PCTR_RANK_METHOD = "first"
TIME_BUCKET_BINS = [-0.01, 6, 24, 72, 120, 168, 200]

RAW_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_logcat_views_7d",
    "user_item_views_7d",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "user_item_hours_since_view",
]

CAT_FEATURES = ["category"]

CLIP_COLS = [
    "price",
    "item_age_days",
    "user_logcat_median_view_price_7d",
    "user_logcat_hours_since_view",
    "user_item_hours_since_view",
]

LOG_COLS = [
    "price",
    "item_age_days",
    "user_logcat_median_view_price_7d",
]

RANK_COLS = [
    "pctr",
    "price",
    "item_age_days",
    "price_vs_user_logcat_median_7d",
]

CNT_COLS = [
    "user_views_7d",
    "user_logcat_views_7d",
    "user_item_views_7d",
    "user_known",
    "user_history_present",
]

SERVICE_TR = [GROUP_COL, TARGET_COL, "day", "location_id"]
SERVICE_TE = [GROUP_COL, "day", "location_id"]

STOP_WORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
the a an and or of for with to in on at by from as is are be been was were it its this that these those
""".split())

MIN_TOKEN_LEN = 2


def find_path(name: str) -> Path:
    candidates = [
        Path(name),
        ROOT / name,
        ROOT / "data" / name,
        ROOT / "data" / "raw" / name,
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Не найден файл {name}. Проверены пути:\n"
        + "\n".join(str(p) for p in candidates)
    )

def load_raw_data():
    train_path = find_path(TRAIN_FILE)
    test_path = find_path(TEST_FILE)

    train_usecols = list(dict.fromkeys(
        SERVICE_TR + RAW_FEATURES + ["query", "title"]
    ))

    test_usecols = list(dict.fromkeys(
        SERVICE_TE + RAW_FEATURES + ["query", "title"]
    ))

    print(f"Train: {train_path}")
    print(f"Test:  {test_path}")

    print("\nLoading CSV files...")

    train = pd.read_csv(
        train_path,
        usecols=train_usecols,
        dtype={GROUP_COL: "string"},
    )

    test = pd.read_csv(
        test_path,
        usecols=test_usecols,
        dtype={GROUP_COL: "string"},
    )

    # Стабильная сортировка обязательна для всех групповых операций.
    train.sort_values(GROUP_COL, kind="mergesort", inplace=True)
    test.sort_values(GROUP_COL, kind="mergesort", inplace=True)

    train.reset_index(drop=True, inplace=True)
    test.reset_index(drop=True, inplace=True)

    assert train[GROUP_COL].is_monotonic_increasing
    assert test[GROUP_COL].is_monotonic_increasing

    print(f"Train: {len(train):,} rows, {train[GROUP_COL].nunique():,} groups")
    print(f"Test:  {len(test):,} rows, {test[GROUP_COL].nunique():,} groups")

    # Исправление 33 некорректных строк train.
    bad = train["user_views_7d"].isna()

    train.loc[bad, CNT_COLS] = 0

    for frame in (train, test):
        for col in CNT_COLS:
            frame[col] = frame[col].astype("int32")

        frame["category"] = frame["category"].astype("int32")
        frame["location_id"] = frame["location_id"].astype("int32")
        frame["day"] = frame["day"].astype("int8")

    print(f"Fixed broken train rows: {int(bad.sum())}")

    assert train[TARGET_COL].notna().all()
    assert set(train[TARGET_COL].unique()).issubset({0, 1, 3})

    return train, test

def fit_clip_bounds(train: pd.DataFrame) -> dict:
    """
    Финальные границы клиппинга:
    рассчитываются по всему train, включая дни 0–4.
    """
    bounds = {}

    for col in CLIP_COLS:
        bounds[col] = (
            float(train[col].quantile(0.001)),
            float(train[col].quantile(0.999)),
        )

    return bounds


def add_v1_features(
    df: pd.DataFrame,
    clip_bounds: dict,
) -> None:
    for col, (lo, hi) in clip_bounds.items():
        df[col + "_clip"] = df[col].clip(lo, hi).astype("float32")

    for col in LOG_COLS:
        df[col + "_log"] = np.log1p(
            df[col + "_clip"]
        ).astype("float32")

    g = df.groupby(GROUP_COL, sort=False)

    for col in RANK_COLS:
        df["rank_" + col] = (
            g[col].rank(pct=True).astype("float32")
        )

    df["flag_logcat_history_missing"] = (
        df["user_logcat_view_share_7d"].isna().astype("int8")
    )

    df["flag_item_history_missing"] = (
        df["user_item_hours_since_view"].isna().astype("int8")
    )


V1_NEW = (
    [c + "_clip" for c in CLIP_COLS]
    + [c + "_log" for c in LOG_COLS]
    + ["rank_" + c for c in RANK_COLS]
    + [
        "flag_logcat_history_missing",
        "flag_item_history_missing",
    ]
)

V1_FEATURES = RAW_FEATURES + V1_NEW

def clean_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .str.lower()
        .str.replace(r"\[скрыто\]", " ", regex=True)
        .str.replace(r"[^a-zа-яё0-9\s]+", " ", regex=True)
    )


def tokenize(s: str) -> set[str]:
    return {
        token
        for token in s.split()
        if token not in STOP_WORDS and len(token) >= MIN_TOKEN_LEN
    }


def build_text_block(df: pd.DataFrame) -> pd.DataFrame:
    """
    Рассчитывает шесть лексических признаков.
    Query кэшируется, так как он одинаков внутри выдачи.
    """
    qs = clean_series(df["query"]).to_numpy()
    ts = clean_series(df["title"]).to_numpy()

    n = len(df)

    inter = np.empty(n, dtype=np.int16)
    qlen = np.empty(n, dtype=np.int16)
    tlen = np.empty(n, dtype=np.int16)

    qcache = {}

    for i in range(n):
        q = qcache.get(qs[i])

        if q is None:
            q = tokenize(qs[i])
            qcache[qs[i]] = q

        t = tokenize(ts[i])

        intersection = len(q & t)

        inter[i] = intersection
        qlen[i] = len(q)
        tlen[i] = len(t)

    return pd.DataFrame({
        "title_n_tokens": tlen,
        "query_n_tokens": qlen,
        "qt_inter": inter,
        "qt_jaccard": (
            inter / np.maximum(1, qlen + tlen - inter)
        ).astype("float32"),
        "qt_query_covered": (
            inter / np.maximum(1, qlen)
        ).astype("float32"),
        "qt_title_covered": (
            inter / np.maximum(1, tlen)
        ).astype("float32"),
    })


V2_NEW = [
    "title_n_tokens",
    "query_n_tokens",
    "qt_inter",
    "qt_jaccard",
    "qt_query_covered",
    "qt_title_covered",
]

V2_FEATURES = V1_FEATURES + V2_NEW

def add_row_features(df: pd.DataFrame) -> None:
    df["log_price"] = np.log1p(
        df["price"].clip(lower=0)
    ).astype("float32")

    df["price_is_zero"] = df["price"].eq(0).astype("int8")

    df["log_age"] = np.log1p(
        df["item_age_days"].clip(lower=0)
    ).astype("float32")

    df["has_item_view"] = (
        df["user_item_views_7d"].gt(0).astype("int8")
    )

    df["log_item_views"] = np.log1p(
        df["user_item_views_7d"]
    ).astype("float32")

    df["item_hours_bucket"] = pd.cut(
        df["user_item_hours_since_view"],
        bins=TIME_BUCKET_BINS,
        labels=False,
    ).astype("float32")

    df["has_logcat"] = (
        df["user_logcat_views_7d"].gt(0).astype("int8")
    )

    df["log_logcat_views"] = np.log1p(
        df["user_logcat_views_7d"]
    ).astype("float32")

    df["log_logcat_median"] = np.log1p(
        df["user_logcat_median_view_price_7d"]
    ).astype("float32")

    df["log_logcat_hours"] = np.log1p(
        df["user_logcat_hours_since_view"]
    ).astype("float32")

    df["logcat_hours_bucket"] = pd.cut(
        df["user_logcat_hours_since_view"],
        bins=TIME_BUCKET_BINS,
        labels=False,
    ).astype("float32")

    pv = df["price_vs_user_logcat_median_7d"]

    df["has_pv"] = pv.notna().astype("int8")
    df["pv_abs"] = pv.abs().astype("float32")
    df["pv_sq"] = pv.pow(2).astype("float32")
    df["pv_near"] = pv.abs().lt(0.35).astype("int8")

    df["log_user_views"] = np.log1p(
        df["user_views_7d"]
    ).astype("float32")


def add_group_features(df: pd.DataFrame) -> None:
    g = df.groupby(GROUP_COL, sort=False)

    df["grp_size"] = (
        g["pctr"].transform("size").astype("int32")
    )

    for col in ["pctr", "log_price", "log_age"]:
        df[f"{col}_dmed"] = (
            df[col] - g[col].transform("median")
        ).astype("float32")

    pmax = g["pctr"].transform("max").replace(0, np.nan)
    psum = g["pctr"].transform("sum").replace(0, np.nan)

    df["pctr_div_max"] = (
        df["pctr"] / pmax
    ).astype("float32")

    df["pctr_share"] = (
        df["pctr"] / psum
    ).astype("float32")

    df["pctr_rank_abs"] = (
        g["pctr"]
        .rank(method=PCTR_RANK_METHOD, ascending=False)
        .astype("int32")
    )

    df["pv_abs_rk"] = (
        g["pv_abs"].rank(pct=True).astype("float32")
    )

def add_relevance_ranks(df: pd.DataFrame) -> None:
    g = df.groupby(GROUP_COL, sort=False)

    for col in ["qt_jaccard", "qt_query_covered"]:
        df[f"rank_{col}"] = (
            g[col].rank(pct=True).astype("float32")
        )

def add_interaction(df: pd.DataFrame) -> None:
    df["itemhist_x_rankpctr"] = (
        df["user_item_views_7d"].gt(0).astype("float32")
        * df["pctr_rank_abs"].astype("float32")
    ).astype("float32")

def fit_market_medians(train: pd.DataFrame):
    """
    Финальные рыночные статистики:
    рассчитываются по всем строкам train (дни 0–4).
    Test в расчёте не участвует.
    """
    global_med = float(train["log_price"].median())

    category_medians = (
        train.groupby("category")["log_price"].median()
    )

    location_medians = (
        train.groupby("location_id")["log_price"].median()
    )

    query_medians = (
        train.assign(_query=train["query"].fillna(""))
        .groupby("_query")["log_price"]
        .median()
    )

    return {
        "global": global_med,
        "category": category_medians,
        "location_id": location_medians,
        "query": query_medians,
    }

def add_market_features(
    df: pd.DataFrame,
    medians: dict,
) -> None:
    global_med = medians["global"]

    category_med = (
        df["category"]
        .map(medians["category"])
        .fillna(global_med)
    )

    location_med = (
        df["location_id"]
        .map(medians["location_id"])
        .fillna(global_med)
    )

    query_med = (
        df["query"]
        .fillna("")
        .map(medians["query"])
        .fillna(global_med)
    )

    df["price_vs_category_median_log"] = (
        df["log_price"] - category_med
    ).astype("float32")

    df["price_vs_location_median_log"] = (
        df["log_price"] - location_med
    ).astype("float32")

    df["price_vs_query_median_log"] = (
        df["log_price"] - query_med
    ).astype("float32")

V3_NEW = [
    # Row transformations: 16
    "log_price", "price_is_zero", "log_age",
    "has_item_view", "log_item_views", "item_hours_bucket",
    "has_logcat", "log_logcat_views", "log_logcat_median",
    "log_logcat_hours", "logcat_hours_bucket",
    "has_pv", "pv_abs", "pv_sq", "pv_near", "log_user_views",

    # Group statistics: 8
    "grp_size", "pctr_dmed", "log_price_dmed", "log_age_dmed",
    "pctr_div_max", "pctr_share", "pctr_rank_abs", "pv_abs_rk",

    # Relevance ranks: 2
    "rank_qt_jaccard", "rank_qt_query_covered",

    # Interaction: 1
    "itemhist_x_rankpctr",

    # Market features: 3
    "price_vs_category_median_log",
    "price_vs_location_median_log",
    "price_vs_query_median_log",
]

V3_FEATURES = V2_FEATURES + V3_NEW

assert len(RAW_FEATURES) == 14
assert len(V1_FEATURES) == 28
assert len(V2_FEATURES) == 34
assert len(V3_NEW) == 30
assert len(V3_FEATURES) == 64

def cast_output_dtypes(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> None:
    for col in feature_cols:
        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")

        elif df[col].dtype == "int64":
            lo = df[col].min()
            hi = df[col].max()

            if (
                lo >= np.iinfo(np.int32).min
                and hi <= np.iinfo(np.int32).max
            ):
                df[col] = df[col].astype("int32")

    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype("int8")

    if "day" in df.columns:
        df["day"] = df["day"].astype("int8")

    if "location_id" in df.columns:
        df["location_id"] = df["location_id"].astype("int32")


def save_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    train_cols = SERVICE_TR + V3_FEATURES
    test_cols = SERVICE_TE + V3_FEATURES

    train_out = train[train_cols].copy()
    test_out = test[test_cols].copy()

    cast_output_dtypes(train_out, V3_FEATURES)
    cast_output_dtypes(test_out, V3_FEATURES)

    train_path = OUTPUT_DIR / "train_v3.parquet"
    test_path = OUTPUT_DIR / "test_v3.parquet"

    print("\nSaving parquet files...")

    train_out.to_parquet(
        train_path,
        index=False,
        compression="zstd",
    )

    test_out.to_parquet(
        test_path,
        index=False,
        compression="zstd",
    )

    metadata = {
        "version": "v3",
        "features": V3_FEATURES,
        "categorical": CAT_FEATURES,
        "n_features": len(V3_FEATURES),
        "n_train": len(train_out),
        "n_test": len(test_out),
        "fit_scope": "all_train_days_0_4",
        "train_file": str(train_path.relative_to(ROOT)),
        "test_file": str(test_path.relative_to(ROOT)),
    }

    metadata_path = OUTPUT_DIR / "feature_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Train saved: {train_path} {train_out.shape}")
    print(f"Test saved:  {test_path} {test_out.shape}")
    print(f"Features: {len(V3_FEATURES)}")


def save_statistics(
    clip_bounds: dict,
    market_medians: dict,
) -> None:
    """
    Сохраняем параметры, рассчитанные на полном train,
    чтобы можно было воспроизвести feature engineering.
    """
    stats = {
        "fit_scope": "all_train_days_0_4",
        "clip_bounds": {
            col: [float(lo), float(hi)]
            for col, (lo, hi) in clip_bounds.items()
        },
        "global_log_price_median": float(
            market_medians["global"]
        ),
        "category_log_price_medians": {
            str(k): float(v)
            for k, v in market_medians["category"].items()
        },
        "location_log_price_medians": {
            str(k): float(v)
            for k, v in market_medians["location_id"].items()
        },
        "query_log_price_medians": {
            str(k): float(v)
            for k, v in market_medians["query"].items()
        },
    }

    path = OUTPUT_DIR / "feature_stats.json"

    path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Statistics saved: {path}")

def main():
    train, test = load_raw_data()

    print("\n[1/5] Fitting clipping bounds on FULL train...")

    clip_bounds = fit_clip_bounds(train)

    print(json.dumps(clip_bounds, indent=2))

    print("\n[2/5] Building v1 features...")

    add_v1_features(train, clip_bounds)
    add_v1_features(test, clip_bounds)

    print("\n[3/5] Building lexical text features...")

    train_text = build_text_block(train)
    test_text = build_text_block(test)

    for col in V2_NEW:
        train[col] = train_text[col].to_numpy()
        test[col] = test_text[col].to_numpy()

    del train_text, test_text
    gc.collect()

    print("\n[4/5] Building v3 row and group features...")

    add_row_features(train)
    add_row_features(test)

    add_group_features(train)
    add_group_features(test)

    add_relevance_ranks(train)
    add_relevance_ranks(test)

    add_interaction(train)
    add_interaction(test)

    print("Fitting market medians on FULL train...")

    market_medians = fit_market_medians(train)

    add_market_features(train, market_medians)
    add_market_features(test, market_medians)

    print("\n[5/5] Checking feature sets...")

    missing_train = set(V3_FEATURES) - set(train.columns)
    missing_test = set(V3_FEATURES) - set(test.columns)

    assert not missing_train, f"Missing train features: {missing_train}"
    assert not missing_test, f"Missing test features: {missing_test}"

    assert len(V3_FEATURES) == 64
    assert train[GROUP_COL].is_monotonic_increasing
    assert test[GROUP_COL].is_monotonic_increasing

    assert train[V3_FEATURES].columns.equals(
        test[V3_FEATURES].columns
    )

    assert train[GROUP_COL].is_unique is False
    assert test[GROUP_COL].is_unique is False

    print("\nTrain feature shape:", train[V3_FEATURES].shape)
    print("Test feature shape: ", test[V3_FEATURES].shape)

    print("\nNaN percentage, train:")
    print(
        (train[V3_FEATURES].isna().mean() * 100)
        .sort_values(ascending=False)
        .head(15)
        .round(2)
        .to_string()
    )

    save_statistics(clip_bounds, market_medians)
    save_features(train, test)

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()
