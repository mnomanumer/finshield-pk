from pathlib import Path

import pandas as pd


DATA_DIR = Path(
    r"D:\AI-Engineer-Portfolio\finshield_dataset"
    r"\\simulated-data-raw-main\data"
)


def load_day(filename: str) -> pd.DataFrame:
    """Load one daily transaction file."""
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    return pd.read_pickle(file_path)


if __name__ == "__main__":
    df = load_day("2018-09-30.pkl")

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("Fraud transactions:", int(df["TX_FRAUD"].sum()))