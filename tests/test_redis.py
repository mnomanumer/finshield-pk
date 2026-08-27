from app.redis_client import check_redis
from app.services import (
    cache_prediction,
    get_cached_prediction,
)


def test_redis_connection():
    assert check_redis() is True


def test_prediction_cache():
    transaction_id = "REDIS-TEST-001"

    prediction = {
        "transaction_id": transaction_id,
        "fraud_probability": 0.99,
        "risk_level": "HIGH",
        "decision": "BLOCK",
    }

    cache_prediction(
        transaction_id=transaction_id,
        prediction=prediction,
    )

    cached = get_cached_prediction(
        transaction_id
    )

    assert cached == prediction