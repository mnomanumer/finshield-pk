
def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model"] == "FinShield XGBoost Fraud Detector"
    assert data["database"] == "healthy"
    assert "redis" in data


def test_validate_transaction(client):
    payload = {
        "transaction_id": "TXN-TEST-001",
        "amount": 250.0,
        "transaction_datetime": "2018-09-30T21:30:00",
        "customer_tx_count": 8,
        "customer_avg_amount": 50.0,
        "terminal_tx_count": 20,
        "terminal_avg_amount": 55.0,
    }

    response = client.post(
        "/transactions/validate",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["transaction_id"] == "TXN-TEST-001"
    assert data["risk_level"] == "HIGH"
    assert data["decision"] == "BLOCK"
    assert data["fraud_probability"] > 0.9
    assert len(data["explanations"]) == 13


def test_normal_transaction_is_allowed(client):
    payload = {
        "transaction_id": "TXN-TEST-002",
        "amount": 25.0,
        "transaction_datetime": "2018-09-30T14:30:00",
        "customer_tx_count": 8,
        "customer_avg_amount": 50.0,
        "terminal_tx_count": 20,
        "terminal_avg_amount": 55.0,
    }

    response = client.post(
        "/transactions/validate",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["transaction_id"] == "TXN-TEST-002"
    assert data["risk_level"] == "LOW"
    assert data["decision"] == "ALLOW"
    assert data["fraud_probability"] < 0.5


def test_transaction_history(client):
    response = client.get("/transactions")

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data, list)


def test_transaction_by_id(client):
    payload = {
        "transaction_id": "TXN-HISTORY-001",
        "amount": 100.0,
        "transaction_datetime": "2018-09-30T15:30:00",
        "customer_tx_count": 5,
        "customer_avg_amount": 50.0,
        "terminal_tx_count": 10,
        "terminal_avg_amount": 55.0,
    }

    create_response = client.post(
        "/transactions/validate",
        json=payload,
    )

    assert create_response.status_code == 200

    history_response = client.get("/transactions")

    print("HISTORY:", history_response.json())

    response = client.get(
        "/transactions/TXN-HISTORY-001"
    )

    print("LOOKUP STATUS:", response.status_code)
    print("LOOKUP BODY:", response.json())

    assert response.status_code == 200

    data = response.json()

    assert data["transaction_id"] == "TXN-HISTORY-001"


def test_transaction_not_found(client):
    response = client.get(
        "/transactions/DOES-NOT-EXIST"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Transaction not found"

