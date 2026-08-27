from datetime import datetime

import pytest
from pydantic import ValidationError

from app.schemas import TransactionRequest


def test_valid_transaction():
    transaction = TransactionRequest(
        transaction_id="TXN-1001",
        amount=250.0,
        transaction_datetime=datetime(
            2018,
            9,
            30,
            21,
            30,
        ),
        customer_tx_count=8,
        customer_avg_amount=50.0,
        terminal_tx_count=20,
        terminal_avg_amount=55.0,
    )

    assert transaction.transaction_id == "TXN-1001"
    assert transaction.amount == 250.0


def test_negative_amount_is_rejected():
    with pytest.raises(ValidationError):
        TransactionRequest(
            transaction_id="TXN-1002",
            amount=-500,
            transaction_datetime=datetime(
                2018,
                9,
                30,
                21,
                30,
            ),
            customer_tx_count=8,
            customer_avg_amount=50.0,
            terminal_tx_count=20,
            terminal_avg_amount=55.0,
        )


def test_transaction_id_is_required():
    with pytest.raises(ValidationError):
        TransactionRequest(
            amount=250.0,
            transaction_datetime=datetime(
                2018,
                9,
                30,
                21,
                30,
            ),
            customer_tx_count=8,
            customer_avg_amount=50.0,
            terminal_tx_count=20,
            terminal_avg_amount=55.0,
        )