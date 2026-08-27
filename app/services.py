
import json

from sqlalchemy.orm import Session

from app.models import Transaction
from app.redis_client import get_redis


CACHE_TTL = 300


def save_transaction(
    db: Session,
    transaction,
    fraud_probability: float,
    risk_level: str,
    decision: str,
):
    """
    Save a validated transaction.

    If the transaction_id already exists, return the existing
    transaction instead of attempting another INSERT.
    """

    existing_transaction = (
        db.query(Transaction)
        .filter(Transaction.transaction_id == transaction.transaction_id)
        .first()
    )

    if existing_transaction is not None:
        return existing_transaction

    db_transaction = Transaction(
        transaction_id=transaction.transaction_id,
        amount=transaction.amount,
        transaction_datetime=transaction.transaction_datetime,
        customer_tx_count=transaction.customer_tx_count,
        customer_avg_amount=transaction.customer_avg_amount,
        terminal_tx_count=transaction.terminal_tx_count,
        terminal_avg_amount=transaction.terminal_avg_amount,
        fraud_probability=fraud_probability,
        risk_level=risk_level,
        decision=decision,
    )

    db.add(db_transaction)

    try:
        db.commit()
    except Exception:
        db.rollback()

        # Another request/test may have inserted the same transaction
        # between our initial lookup and commit.
        existing_transaction = (
            db.query(Transaction)
            .filter(
                Transaction.transaction_id == transaction.transaction_id
            )
            .first()
        )

        if existing_transaction is not None:
            return existing_transaction

        raise

    db.refresh(db_transaction)

    return db_transaction


def get_transactions(
    db: Session,
    limit: int = 100,
):
    """
    Return transactions newest first.
    """

    return (
        db.query(Transaction)
        .order_by(Transaction.id.desc())
        .limit(limit)
        .all()
    )


def get_transaction_by_id(
    db: Session,
    transaction_id: str,
):
    """
    Find one transaction by its public transaction ID.
    """

    return (
        db.query(Transaction)
        .filter(Transaction.transaction_id == transaction_id)
        .first()
    )


def cache_prediction(
    transaction_id: str,
    prediction: dict,
):
    """
    Store a prediction in Redis for CACHE_TTL seconds.
    """

    redis_client = get_redis()

    if redis_client is None:
        return

    cache_key = f"transaction:{transaction_id}"

    redis_client.set(
        cache_key,
        json.dumps(prediction),
        ex=CACHE_TTL,
    )


def get_cached_prediction(
    transaction_id: str,
):
    """
    Retrieve a cached prediction from Redis.
    """

    redis_client = get_redis()

    if redis_client is None:
        return None

    cache_key = f"transaction:{transaction_id}"

    cached_data = redis_client.get(cache_key)

    if cached_data is None:
        return None

    return json.loads(cached_data)
