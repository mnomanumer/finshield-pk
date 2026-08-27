from datetime import datetime

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction_id: str = Field(min_length=1)

    amount: float = Field(gt=0)
    transaction_datetime: datetime

    customer_tx_count: int = Field(ge=0)
    customer_avg_amount: float = Field(ge=0)

    terminal_tx_count: int = Field(ge=0)
    terminal_avg_amount: float = Field(ge=0)


class Explanation(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str
    explanation: str


class TransactionResponse(BaseModel):
    transaction_id: str
    transaction_amount: float
    transaction_datetime: str
    fraud_probability: float
    risk_level: str
    decision: str
    explanations: list[Explanation]
    risk_increasing_factors: list[str]
    risk_reducing_factors: list[str]

class TransactionHistoryResponse(BaseModel):
    transaction_id: str
    amount: float
    transaction_datetime: datetime
    fraud_probability: float
    risk_level: str
    decision: str

    model_config = {
        "from_attributes": True
    }