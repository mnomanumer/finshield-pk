from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/processed/transactions_features")
OUTPUT_DIR = Path("data/processed/splits")


def load_processed_data() -> pd.DataFrame:
    """Load all daily processed Parquet files."""
    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    print(f"Found {len(files)} processed files.")

    frames = []

    for index, file_path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] Loading {file_path.name}...")

        frame = pd.read_parquet(file_path)
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)

    return data


def create_temporal_split(data: pd.DataFrame) -> None:
    """Create chronological train, validation, and test datasets."""

    data = data.sort_values("TX_DATETIME").reset_index(drop=True)

    train = data[
        data["TX_DATETIME"] < "2018-08-01"
    ].copy()

    validation = data[
        (data["TX_DATETIME"] >= "2018-08-01")
        & (data["TX_DATETIME"] < "2018-09-01")
    ].copy()

    test = data[
        data["TX_DATETIME"] >= "2018-09-01"
    ].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_parquet(
        OUTPUT_DIR / "train.parquet",
        index=False,
    )

    validation.to_parquet(
        OUTPUT_DIR / "validation.parquet",
        index=False,
    )

    test.to_parquet(
        OUTPUT_DIR / "test.parquet",
        index=False,
    )

    print()
    print("=" * 60)
    print("TEMPORAL DATA SPLIT")
    print("=" * 60)

    print()
    print("TRAIN")
    print(f"Rows: {len(train):,}")
    print(f"Frauds: {train['TX_FRAUD'].sum():,}")
    print(
        f"Fraud rate: "
        f"{train['TX_FRAUD'].mean():.6%}"
    )
    print(
        f"Date range: "
        f"{train['TX_DATETIME'].min()} "
        f"to "
        f"{train['TX_DATETIME'].max()}"
    )

    print()
    print("VALIDATION")
    print(f"Rows: {len(validation):,}")
    print(f"Frauds: {validation['TX_FRAUD'].sum():,}")
    print(
        f"Fraud rate: "
        f"{validation['TX_FRAUD'].mean():.6%}"
    )
    print(
        f"Date range: "
        f"{validation['TX_DATETIME'].min()} "
        f"to "
        f"{validation['TX_DATETIME'].max()}"
    )

    print()
    print("TEST")
    print(f"Rows: {len(test):,}")
    print(f"Frauds: {test['TX_FRAUD'].sum():,}")
    print(
        f"Fraud rate: "
        f"{test['TX_FRAUD'].mean():.6%}"
    )
    print(
        f"Date range: "
        f"{test['TX_DATETIME'].min()} "
        f"to "
        f"{test['TX_DATETIME'].max()}"
    )

    print()
    print("=" * 60)
    print("SPLIT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    data = load_processed_data()
    create_temporal_split(data)