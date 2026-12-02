from datetime import datetime

from sqlalchemy import DateTime, Float, Index, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class InferenceLog(Base):
    """One row per prediction API request (a batch is one row).

    Raw inputs are never stored, only a SHA-256 hash of them. Names are plain
    strings, not foreign keys, so logs outlive deleted versions.
    """

    __tablename__ = "inference_logs"

    __table_args__ = (
        # Metrics queries filter by model and time window.
        Index("ix_inference_logs_model_created", "model_name", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    model_name: Mapped[str] = mapped_column(String(255), nullable=False)

    # NULL when the request failed before a version was chosen.
    version: Mapped[str | None] = mapped_column(String(50), nullable=True)

    request_id: Mapped[str] = mapped_column(String(36), nullable=False)

    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    # Number of inputs in the request (1 for single predictions).
    batch_size: Mapped[int] = mapped_column(nullable=False, default=1)

    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    # Single request: its confidence. Batch: mean of the items that have one.
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    # HTTP status returned to the client; >= 400 counts as an error.
    status_code: Mapped[int] = mapped_column(nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
