from pathlib import Path

import pandas as pd

from ml.model_config import FEATURE_COLUMNS, TARGET_COLUMN


DATA_DIR = Path("data/processed/splits")


def check_dataset(file_name: str) -> None:
    """Check that the dataset contains the expected model features."""

    file_path = DATA_DIR / file_name

    df = pd.read_parquet(file_path)

    print()
    print("=" * 60)
    print(file_name)
    print("=" * 60)

    print(f"Rows: {len(df):,}")

    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    print("All model features are present.")

    print()
    print("Model features:")

    for column in FEATURE_COLUMNS:
        print(f"  - {column}")

    print()
    print("Excluded columns:")

    excluded = [
        column
        for column in df.columns
        if column not in FEATURE_COLUMNS
        and column != TARGET_COLUMN
    ]

    for column in excluded:
        print(f"  - {column}")

    print()
    print("Target:", TARGET_COLUMN)
    print("Frauds:", df[TARGET_COLUMN].sum())


if __name__ == "__main__":
    check_dataset("train.parquet")
    check_dataset("validation.parquet")
    check_dataset("test.parquet")