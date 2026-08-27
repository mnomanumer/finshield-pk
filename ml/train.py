from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from ml.model_config import (
    DATA_DIR,
    FEATURE_COLUMNS,
    MODEL_DIR,
    TARGET_COLUMN,
    XGBOOST_PARAMS,
    calculate_scale_pos_weight,
)


def load_dataset(file_name: str) -> pd.DataFrame:
    """Load one prepared temporal dataset."""

    file_path = DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_parquet(file_path)


def prepare_features(
    df: pd.DataFrame,
    medians: pd.Series | None = None,
):
    """Prepare model features and handle missing historical values."""

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    if medians is None:
        medians = X.median(numeric_only=True)

    X = X.fillna(medians)

    return X, y, medians


def train_model():
    """Train the first fraud-risk XGBoost model."""

    print("=" * 70)
    print("FINSHIELD PK - MODEL TRAINING")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load datasets
    # ---------------------------------------------------------------

    print("\nLoading datasets...")

    train_df = load_dataset("train.parquet")
    validation_df = load_dataset("validation.parquet")

    print(f"Training rows: {len(train_df):,}")
    print(f"Validation rows: {len(validation_df):,}")

    # ---------------------------------------------------------------
    # Prepare training features
    # ---------------------------------------------------------------

    X_train, y_train, train_medians = prepare_features(
        train_df
    )

    # ---------------------------------------------------------------
    # Prepare validation features using TRAINING medians
    # ---------------------------------------------------------------

    X_validation, y_validation, _ = prepare_features(
        validation_df,
        medians=train_medians,
    )

    # ---------------------------------------------------------------
    # Calculate class imbalance weight
    # ---------------------------------------------------------------

    legitimate_count = int((y_train == 0).sum())
    fraud_count = int((y_train == 1).sum())

    scale_pos_weight = calculate_scale_pos_weight(
        legitimate_count,
        fraud_count,
    )

    print("\nClass distribution:")
    print(f"Legitimate: {legitimate_count:,}")
    print(f"Fraud:      {fraud_count:,}")
    print(
        f"Fraud rate: {y_train.mean():.6%}"
    )
    print(
        f"Scale pos weight: {scale_pos_weight:.2f}"
    )

    # ---------------------------------------------------------------
    # Create model
    # ---------------------------------------------------------------

    print("\nCreating XGBoost model...")

    model_params = XGBOOST_PARAMS.copy()

    model_params["scale_pos_weight"] = scale_pos_weight

    model = XGBClassifier(
        **model_params,
        early_stopping_rounds=50,
    )

    # ---------------------------------------------------------------
    # Train
    # ---------------------------------------------------------------

    print("\nStarting training...")

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_validation, y_validation),
        ],
        verbose=50,
    )

    # ---------------------------------------------------------------
    # Validation predictions
    # ---------------------------------------------------------------

    print("\nCalculating validation metrics...")

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    pr_auc = average_precision_score(
        y_validation,
        validation_probabilities,
    )

    roc_auc = roc_auc_score(
        y_validation,
        validation_probabilities,
    )

    print("\nValidation results:")
    print(f"PR-AUC:  {pr_auc:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")

    # ---------------------------------------------------------------
    # Save model and preprocessing information
    # ---------------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = MODEL_DIR / "fraud_model.pkl"

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "training_medians": train_medians.to_dict(),
    }

    joblib.dump(
        artifact,
        model_path,
    )

    print("\nModel saved:")
    print(model_path)

    print("\nBest iteration:")
    print(model.best_iteration)

    print("\nTraining complete.")


if __name__ == "__main__":
    train_model()