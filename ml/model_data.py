from pathlib import Path

import pandas as pd

from ml.model_config import FEATURE_COLUMNS, TARGET_COLUMN


DATA_DIR = Path("data/processed/splits")


def load_model_data(file_name: str):
    """Load a temporal dataset and prepare model features."""

    file_path = DATA_DIR / file_name

    df = pd.read_parquet(file_path)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Historical features are unavailable for brand-new
    # customers or terminals. Replace missing values with
    # the median calculated from the current dataset.
    #
    # We will later improve this by fitting preprocessing
    # values only on the training set.
    for column in X.columns:
        if X[column].isna().any():
            X[column] = X[column].fillna(
                X[column].median()
            )

    return X, y


if __name__ == "__main__":
    X_train, y_train = load_model_data("train.parquet")
    X_validation, y_validation = load_model_data(
        "validation.parquet"
    )
    X_test, y_test = load_model_data("test.parquet")

    print("=" * 60)
    print("MODEL DATA")
    print("=" * 60)

    print()
    print("Train:")
    print("X shape:", X_train.shape)
    print("y shape:", y_train.shape)
    print("Frauds:", y_train.sum())

    print()
    print("Validation:")
    print("X shape:", X_validation.shape)
    print("y shape:", y_validation.shape)
    print("Frauds:", y_validation.sum())

    print()
    print("Test:")
    print("X shape:", X_test.shape)
    print("y shape:", y_test.shape)
    print("Frauds:", y_test.sum())

    print()
    print("Missing values after preprocessing:")
    print(X_train.isna().sum())

    print()
    print("Feature columns:")
    print(X_train.columns.tolist())