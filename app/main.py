
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.ml_engine import explain_transaction, predict_transaction
from app.redis_client import check_redis
from app.schemas import (
    TransactionHistoryResponse,
    TransactionRequest,
    TransactionResponse,
)
from app.services import (
    cache_prediction,
    get_cached_prediction,
    get_transaction_by_id,
    get_transactions,
    save_transaction,
)


app = FastAPI(
    title="FinShield PK",
    description="AI-powered fraud detection API",
    version="1.0.0",
)


@app.get("/health")
def health_check(
    db: Session = Depends(get_db),
):
    database_status = "healthy"

    try:
        db.execute(text("SELECT 1"))
    except Exception:
        database_status = "unhealthy"

    redis_status = check_redis()

    return {
        "status": (
            "healthy"
            if database_status == "healthy"
            else "unhealthy"
        ),
        "model": "FinShield XGBoost Fraud Detector",
        "database": database_status,
        "redis": (
            "connected"
            if redis_status
            else "unavailable"
        ),
    }


@app.post(
    "/transactions/validate",
    response_model=TransactionResponse,
)
def validate_transaction(
    transaction: TransactionRequest,
    db: Session = Depends(get_db),
):
    cached_result = get_cached_prediction(
        transaction.transaction_id
    )

    if cached_result is not None:
        save_transaction(
            db=db,
            transaction=transaction,
            fraud_probability=cached_result["fraud_probability"],
            risk_level=cached_result["risk_level"],
            decision=cached_result["decision"],
        )

        return cached_result

    result = predict_transaction(
        tx_amount=transaction.amount,
        tx_datetime=transaction.transaction_datetime.isoformat(),
        customer_tx_count=transaction.customer_tx_count,
        customer_avg_amount=transaction.customer_avg_amount,
        terminal_tx_count=transaction.terminal_tx_count,
        terminal_avg_amount=transaction.terminal_avg_amount,
    )

    explanation_result = explain_transaction(
        tx_amount=transaction.amount,
        tx_datetime=transaction.transaction_datetime.isoformat(),
        customer_tx_count=transaction.customer_tx_count,
        customer_avg_amount=transaction.customer_avg_amount,
        terminal_tx_count=transaction.terminal_tx_count,
        terminal_avg_amount=transaction.terminal_avg_amount,
    )

    explanations = explanation_result["explanations"]

    risk_increasing_factors = [
        item["explanation"]
        for item in explanations
        if item["direction"] == "increased"
        and abs(item["shap_value"]) > 0.01
    ]

    risk_reducing_factors = [
        item["explanation"]
        for item in explanations
        if item["direction"] == "decreased"
        and abs(item["shap_value"]) > 0.01
    ]

    result["transaction_id"] = transaction.transaction_id
    result["explanations"] = explanations
    result["risk_increasing_factors"] = risk_increasing_factors
    result["risk_reducing_factors"] = risk_reducing_factors

    save_transaction(
        db=db,
        transaction=transaction,
        fraud_probability=result["fraud_probability"],
        risk_level=result["risk_level"],
        decision=result["decision"],
    )

    cache_prediction(
        transaction_id=transaction.transaction_id,
        prediction=result,
    )

    return result


@app.get(
    "/transactions",
    response_model=list[TransactionHistoryResponse],
)
def transaction_history(
    limit: int = 100,
    db: Session = Depends(get_db),
):
    return get_transactions(
        db=db,
        limit=limit,
    )


@app.get(
    "/transactions/{transaction_id}",
    response_model=TransactionHistoryResponse,
)
def transaction_by_id(
    transaction_id: str,
    db: Session = Depends(get_db),
):
    transaction = get_transaction_by_id(
        db=db,
        transaction_id=transaction_id,
    )

    if transaction is None:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found",
        )

    return transaction
