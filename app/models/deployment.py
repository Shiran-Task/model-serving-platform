from datetime import datetime
from enum import Enum

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum as SQLEnum,
    ForeignKey,
    Index,
    Text,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.model_version import ModelVersion


class DeploymentStatus(str, Enum):
    DEPLOYING = "deploying"
    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "failed"


ACTIVE_STATUSES = (DeploymentStatus.DEPLOYING, DeploymentStatus.RUNNING)


class Deployment(Base):
    __tablename__ = "deployments"

    __table_args__ = (
        CheckConstraint("replicas BETWEEN 1 AND 10", name="ck_deployments_replicas"),
        CheckConstraint("cpu_millicores > 0", name="ck_deployments_cpu"),
        CheckConstraint("memory_mb > 0", name="ck_deployments_memory"),
        # At most one active deployment per model version.
        Index(
            "uq_deployments_active_version",
            "model_version_id",
            unique=True,
            postgresql_where=text("status IN ('deploying', 'running')"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"),
        nullable=False,
    )

    status: Mapped[DeploymentStatus] = mapped_column(
        SQLEnum(
            DeploymentStatus,
            name="deployment_status",
            values_callable=lambda enum: [item.value for item in enum],
        ),
        nullable=False,
    )

    replicas: Mapped[int] = mapped_column(nullable=False)
    cpu_millicores: Mapped[int] = mapped_column(nullable=False)
    memory_mb: Mapped[int] = mapped_column(nullable=False)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    stopped_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    model_version: Mapped[ModelVersion] = relationship()
