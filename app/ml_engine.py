from pathlib import Path
import json
import math

import pandas as pd
import xgboost as xgb
import shap


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "ml" / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "finshield_xgboost.json"
CONFIG_PATH = ARTIFACT_DIR / "model_config.json"


# ---------------------------------------------------------
# Load production configuration
# ---------------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)


FEATURE_COLUMNS = MODEL_CONFIG["feature_columns"]

LOW_MEDIUM_THRESHOLD = MODEL_CONFIG["thresholds"]["low_medium"]
MEDIUM_HIGH_THRESHOLD = MODEL_CONFIG["thresholds"]["medium_high"]


# ---------------------------------------------------------
# Load production model
# ---------------------------------------------------------

production_model = xgb.XGBClassifier()
production_model.load_model(MODEL_PATH)


# ---------------------------------------------------------
# SHAP explainer
# ---------------------------------------------------------

shap_explainer = shap.TreeExplainer(production_model)


# ---------------------------------------------------------
# Feature construction
# ---------------------------------------------------------

def build_features(
    tx_amount: float,
    tx_datetime: str,
    customer_tx_count: int,
    customer_avg_amount: float,
    terminal_tx_count: int,
    terminal_avg_amount: float,
) -> pd.DataFrame:

    dt = pd.to_datetime(tx_datetime)

    customer_avg_missing = int(pd.isna(customer_avg_amount))
    terminal_avg_missing = int(pd.isna(terminal_avg_amount))

    if pd.isna(customer_avg_amount):
        customer_avg_amount = 0.0

    if pd.isna(terminal_avg_amount):
        terminal_avg_amount = 0.0

    if customer_avg_amount > 0:
        amount_vs_customer_avg = tx_amount / customer_avg_amount
    else:
        amount_vs_customer_avg = 0.0

    features = {
        "TX_AMOUNT": tx_amount,
        "amount_log": math.log1p(tx_amount),
        "transaction_hour": dt.hour,
        "transaction_day_of_week": dt.dayofweek,
        "is_weekend": int(dt.dayofweek >= 5),
        "customer_tx_count": customer_tx_count,
        "customer_avg_amount": customer_avg_amount,
        "amount_vs_customer_avg": amount_vs_customer_avg,
        "terminal_tx_count": terminal_tx_count,
        "terminal_avg_amount": terminal_avg_amount,
        "customer_avg_amount_missing": customer_avg_missing,
        "amount_vs_customer_avg_missing": 0,
        "terminal_avg_amount_missing": terminal_avg_missing,
    }

    return pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------

def predict_transaction(
    tx_amount: float,
    tx_datetime: str,
    customer_tx_count: int,
    customer_avg_amount: float,
    terminal_tx_count: int,
    terminal_avg_amount: float,
) -> dict:

    input_df = build_features(
        tx_amount=tx_amount,
        tx_datetime=tx_datetime,
        customer_tx_count=customer_tx_count,
        customer_avg_amount=customer_avg_amount,
        terminal_tx_count=terminal_tx_count,
        terminal_avg_amount=terminal_avg_amount,
    )

    probability = float(
        production_model.predict_proba(input_df)[0, 1]
    )

    if probability >= MEDIUM_HIGH_THRESHOLD:
        risk_level = "HIGH"
        decision = "BLOCK"

    elif probability >= LOW_MEDIUM_THRESHOLD:
        risk_level = "MEDIUM"
        decision = "REVIEW"

    else:
        risk_level = "LOW"
        decision = "ALLOW"

    return {
        "transaction_amount": tx_amount,
        "transaction_datetime": tx_datetime,
        "fraud_probability": probability,
        "risk_level": risk_level,
        "decision": decision,
    }


# ---------------------------------------------------------
# SHAP explanation
# ---------------------------------------------------------

def explain_transaction(
    tx_amount: float,
    tx_datetime: str,
    customer_tx_count: int,
    customer_avg_amount: float,
    terminal_tx_count: int,
    terminal_avg_amount: float,
) -> dict:

    input_df = build_features(
        tx_amount=tx_amount,
        tx_datetime=tx_datetime,
        customer_tx_count=customer_tx_count,
        customer_avg_amount=customer_avg_amount,
        terminal_tx_count=terminal_tx_count,
        terminal_avg_amount=terminal_avg_amount,
    )

    shap_values = shap_explainer.shap_values(input_df)

    # Handle different SHAP/XGBoost output formats.
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = shap_values[0]

    explanations = []

    for feature, value, shap_value in zip(
        FEATURE_COLUMNS,
        input_df.iloc[0].values,
        shap_values,
    ):

        direction = (
            "increased"
            if shap_value > 0
            else "decreased"
        )

        # -------------------------------------------------
        # Human-readable explanations
        # -------------------------------------------------

        if feature == "amount_vs_customer_avg":
            explanation = (
                f"Transaction amount is {value:.1f}x "
                f"the customer's historical average."
            )

        elif feature == "TX_AMOUNT":
            explanation = (
                f"Transaction amount is ${value:,.2f}."
            )

        elif feature == "customer_tx_count":
            explanation = (
                f"Customer has {int(value)} previous transactions."
            )

        elif feature == "customer_avg_amount":
            explanation = (
                f"Customer historical average amount is ${value:.2f}."
            )

        elif feature == "terminal_tx_count":
            explanation = (
                f"Terminal has processed {int(value)} previous transactions."
            )

        elif feature == "terminal_avg_amount":
            explanation = (
                f"Terminal historical average amount is ${value:.2f}."
            )

        elif feature == "amount_log":
            explanation = (
                "Transaction size contributes to elevated transaction risk."
            )

        elif feature == "transaction_hour":
            explanation = (
                f"Transaction occurred at hour {int(value)}."
            )

        elif feature == "transaction_day_of_week":
            explanation = (
                f"Transaction occurred on day {int(value)} of the week."
            )

        elif feature == "is_weekend":
            explanation = (
                "Transaction occurred during the weekend."
                if value == 1
                else "Transaction occurred on a weekday."
            )

        elif feature == "customer_avg_amount_missing":
            explanation = (
                "Customer historical average amount was unavailable."
            )

        elif feature == "terminal_avg_amount_missing":
            explanation = (
                "Terminal historical average amount was unavailable."
            )

        elif feature == "amount_vs_customer_avg_missing":
            explanation = (
                "Customer amount comparison was unavailable."
            )

        else:
            explanation = (
                f"{feature} contributed to the model's prediction."
            )

        explanations.append(
            {
                "feature": feature,
                "value": float(value),
                "shap_value": float(shap_value),
                "direction": direction,
                "explanation": explanation,
            }
        )

    # Strongest factors first.
    explanations.sort(
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )

    return {
        "fraud_probability": float(
            production_model.predict_proba(input_df)[0, 1]
        ),
        "explanations": explanations,
    }
