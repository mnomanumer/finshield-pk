from pathlib import Path

import pandas as pd

from features import build_features


# Original daily transaction files.
DATA_DIR = Path(
    r"D:\AI-Engineer-Portfolio\finshield_dataset"
    r"\simulated-data-raw-main\data"
)

# Directory containing processed Parquet files.
OUTPUT_DIR = Path(
    "data/processed/transactions_features"
)


def get_data_files() -> list[Path]:
    """Return all daily transaction files in chronological order."""

    files = sorted(DATA_DIR.glob("*.pkl"))

    if not files:
        raise FileNotFoundError(
            f"No .pkl files found in {DATA_DIR}"
        )

    return files


def process_dataset() -> None:
    """Process daily files while preserving historical state."""

    files = get_data_files()

    print(f"Found {len(files)} daily files.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    customer_history = {}
    terminal_history = {}

    total_rows = 0
    total_fraud = 0

    for index, file_path in enumerate(
        files,
        start=1,
    ):
        print(
            f"[{index}/{len(files)}] "
            f"Processing {file_path.name}..."
        )

        # Load one day.
        df = pd.read_pickle(file_path)

        # Create leakage-safe historical features.
        features, customer_history, terminal_history = (
            build_features(
                df,
                customer_history,
                terminal_history,
            )
        )

        # Save this day as its own Parquet file.
        output_file = OUTPUT_DIR / (
            f"part_{index:03d}.parquet"
        )

        features.to_parquet(
            output_file,
            index=False,
        )

        # Update progress statistics.
        rows = len(features)
        frauds = int(features["TX_FRAUD"].sum())

        total_rows += rows
        total_fraud += frauds

        print(
            f"    Saved {rows:,} rows "
            f"with {frauds:,} fraud transactions."
        )

    print("\nProcessing complete.")

    print(
        f"Total rows: {total_rows:,}"
    )

    print(
        f"Total fraud transactions: "
        f"{total_fraud:,}"
    )

    print(
        "Overall fraud rate:",
        f"{total_fraud / total_rows:.6%}",
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    process_dataset()