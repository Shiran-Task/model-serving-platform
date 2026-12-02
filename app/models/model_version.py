from datetime import datetime
from enum import Enum

from sqlalchemy import (
    String,
    ForeignKey,
    BigInteger,
    JSON,
    DateTime,
    UniqueConstraint,
    Enum as SQLEnum,
    func
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class ModelStatus(str, Enum):
    REGISTERED = "registered"
    DEPLOYED = "deployed"
    ARCHIVED = "archived"


class ModelVersion(Base):
    __tablename__ = "model_versions"

    __table_args__ = (
        UniqueConstraint(
            "model_id",
            "version",
            name="uq_model_version"
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    model_id: Mapped[int] = mapped_column(
        ForeignKey("models.id"),
        nullable=False
    )

    version: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    framework: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    artifact_path: Mapped[str] = mapped_column(
        String(1024),
        nullable=False
    )

    artifact_size_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False
    )

    input_schema: Mapped[dict] = mapped_column(
        JSON,
        nullable=False
    )

    output_schema: Mapped[dict] = mapped_column(
        JSON,
        nullable=False
    )

    status: Mapped[ModelStatus] = mapped_column(
        SQLEnum(
            ModelStatus,
            name="model_status",
            values_callable=lambda enum: [
                item.value for item in enum
            ]
        ),
        default=ModelStatus.REGISTERED,
        server_default=ModelStatus.REGISTERED.value,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    model: Mapped["Model"] = relationship(
        back_populates="versions"
    )