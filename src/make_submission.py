from pathlib import Path
import argparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

DEFAULT_PREDICTIONS = DATA_DIR / "test_predictions.csv"
DEFAULT_OUTPUT = ROOT / "submission.csv"


def find_sample_submission():
    candidates = [
        ROOT / "sample_submission.csv",
        ROOT / "data" / "sample_submission.csv",
        ROOT / "data" / "raw" / "sample_submission.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "sample_submission.csv not found. "
        "Pass its location using --sample."
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    sample_path = args.sample or find_sample_submission()

    print(f"Loading sample: {sample_path}")
    sample = pd.read_csv(sample_path)

    print(f"Loading predictions: {args.predictions}")
    pred = pd.read_csv(args.predictions)

    required = {"search_id", "item_id"}
    if not required.issubset(sample.columns):
        raise ValueError("sample_submission must contain search_id and item_id")

    if not required.union({"score"}).issubset(pred.columns):
        raise ValueError("Predictions must contain search_id, item_id and score")

    if sample[["search_id", "item_id"]].isna().any().any():
        raise ValueError("Missing IDs in sample_submission")

    if pred[["search_id", "item_id"]].isna().any().any():
        raise ValueError("Missing IDs in predictions")

    if sample.duplicated(["search_id", "item_id"]).any():
        raise ValueError("Duplicate pairs in sample_submission")

    if pred.duplicated(["search_id", "item_id"]).any():
        raise ValueError("Duplicate pairs in predictions")

    if not np.isfinite(pred["score"]).all():
        raise ValueError("Predictions contain non-finite scores")

    if "score" in sample.columns:
            sample = sample.drop(columns=["score"])

    sample["_search_key"] = sample["search_id"].astype("string")
    sample["_item_key"] = sample["item_id"].astype("string")

    pred["_search_key"] = pred["search_id"].astype("string")
    pred["_item_key"] = pred["item_id"].astype("string")

    merged = sample.merge(
        pred[["_search_key", "_item_key", "score"]],
        on=["_search_key", "_item_key"],
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )

    missing = merged["_merge"] != "both"
    if missing.any():
        examples = merged.loc[
            missing, ["search_id", "item_id"]
        ].head(10)

        raise ValueError(
            f"{missing.sum()} sample pairs have no prediction.\n"
            f"Examples:\n{examples}"
        )

    extra = pred.merge(
        sample[["_search_key", "_item_key"]],
        on=["_search_key", "_item_key"],
        how="left",
        indicator=True,
    )
    extra_count = (extra["_merge"] == "left_only").sum()

    if extra_count:
        raise ValueError(
            f"{extra_count} predictions are not present in sample_submission"
        )

    submission = merged[["search_id", "item_id", "score"]].copy()

    assert len(submission) == len(sample)
    assert submission["score"].notna().all()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, float_format="%.10f")

    print("\nSubmission checks passed:")
    print(f"Rows: {len(submission):,}")
    print(f"Unique search_id: {submission['search_id'].nunique():,}")
    print(f"Unique pairs: {len(submission.drop_duplicates(['search_id', 'item_id'])):,}")
    print(f"Score range: {submission['score'].min():.6f} .. "
          f"{submission['score'].max():.6f}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
