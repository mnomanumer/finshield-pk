import numpy as np
import pandas as pd


def create_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transaction and time-based features."""

    data = df.copy()

    data["TX_DATETIME"] = pd.to_datetime(data["TX_DATETIME"])

    data["amount_log"] = np.log1p(data["TX_AMOUNT"])

    data["transaction_hour"] = data["TX_DATETIME"].dt.hour

    data["transaction_day_of_week"] = (
        data["TX_DATETIME"].dt.dayofweek
    )

    data["is_weekend"] = (
        data["transaction_day_of_week"] >= 5
    ).astype(int)

    return data


def add_customer_features(
    df: pd.DataFrame,
    customer_history: dict,
) -> pd.DataFrame:
    """Create customer features using previous transactions only."""

    data = df.copy()

    customer_counts = []
    customer_avg_amounts = []

    for customer_id, amount in zip(
        data["CUSTOMER_ID"],
        data["TX_AMOUNT"],
    ):
        history = customer_history.get(
            customer_id,
            {"count": 0, "amount_sum": 0.0},
        )

        count = history["count"]
        amount_sum = history["amount_sum"]

        customer_counts.append(count)

        if count > 0:
            customer_avg_amounts.append(
                amount_sum / count
            )
        else:
            customer_avg_amounts.append(np.nan)

        history["count"] += 1
        history["amount_sum"] += float(amount)

        customer_history[customer_id] = history

    data["customer_tx_count"] = customer_counts
    data["customer_avg_amount"] = customer_avg_amounts

    data["amount_vs_customer_avg"] = (
        data["TX_AMOUNT"]
        / data["customer_avg_amount"].replace(0, np.nan)
    )

    return data


def add_terminal_features(
    df: pd.DataFrame,
    terminal_history: dict,
) -> pd.DataFrame:
    """Create terminal features using previous transactions only."""

    data = df.copy()

    terminal_counts = []
    terminal_avg_amounts = []

    for terminal_id, amount in zip(
        data["TERMINAL_ID"],
        data["TX_AMOUNT"],
    ):
        history = terminal_history.get(
            terminal_id,
            {"count": 0, "amount_sum": 0.0},
        )

        count = history["count"]
        amount_sum = history["amount_sum"]

        terminal_counts.append(count)

        if count > 0:
            terminal_avg_amounts.append(
                amount_sum / count
            )
        else:
            terminal_avg_amounts.append(np.nan)

        history["count"] += 1
        history["amount_sum"] += float(amount)

        terminal_history[terminal_id] = history

    data["terminal_tx_count"] = terminal_counts
    data["terminal_avg_amount"] = terminal_avg_amounts

    return data


def build_features(
    df: pd.DataFrame,
    customer_history: dict | None = None,
    terminal_history: dict | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Build features while preserving historical state."""

    if customer_history is None:
        customer_history = {}

    if terminal_history is None:
        terminal_history = {}

    data = create_basic_features(df)

    data, customer_history = (
        add_customer_features(
            data,
            customer_history,
        ),
        customer_history,
    )

    data, terminal_history = (
        add_terminal_features(
            data,
            terminal_history,
        ),
        terminal_history,
    )

    return data, customer_history, terminal_history


if __name__ == "__main__":
    from data_loader import load_day

    customer_history = {}
    terminal_history = {}

    df = load_day("2018-09-30.pkl")

    features, customer_history, terminal_history = build_features(
        df,
        customer_history,
        terminal_history,
    )

    print("Original shape:", df.shape)
    print("Feature shape:", features.shape)

    print("\nFeature columns:")

    print(features.columns.tolist())

    print("\nSelected features:")

    print(
        features[
            [
                "TX_AMOUNT",
                "amount_log",
                "transaction_hour",
                "transaction_day_of_week",
                "is_weekend",
                "customer_tx_count",
                "customer_avg_amount",
                "amount_vs_customer_avg",
                "terminal_tx_count",
                "terminal_avg_amount",
            ]
        ].head(10)
    )