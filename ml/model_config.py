from pathlib import Path


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_ROOT / "ml" / "artifacts"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------

TARGET_COLUMN = "TX_FRAUD"


# ---------------------------------------------------------------------------
# Features used by the fraud model
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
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


# ---------------------------------------------------------------------------
# XGBoost configuration
# ---------------------------------------------------------------------------

XGBOOST_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}


def calculate_scale_pos_weight(legitimate_count: int, fraud_count: int) -> float:
    """Calculate the class weight for the minority fraud class."""

    if fraud_count == 0:
        raise ValueError("Fraud count cannot be zero.")

    return legitimate_count / fraud_count