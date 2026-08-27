from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True,
    )

    transaction_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        index=True,
        nullable=False,
    )

    amount: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    transaction_datetime: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
    )

    customer_tx_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    customer_avg_amount: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    terminal_tx_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    terminal_avg_amount: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    fraud_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    risk_level: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    decision: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )