from sqlalchemy import CheckConstraint, ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.model_version import ModelVersion


class RoutingWeight(Base):
    """Share of traffic (percent) a version receives for its model.

    A model's rows form its routing configuration; the service keeps their
    weights summing to 100. No rows means "no routing configured".
    """

    __tablename__ = "routing_weights"

    __table_args__ = (
        UniqueConstraint(
            "model_id", "model_version_id", name="uq_routing_model_version"
        ),
        CheckConstraint("weight BETWEEN 0 AND 100", name="ck_routing_weight"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    model_id: Mapped[int] = mapped_column(
        ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )

    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False
    )

    weight: Mapped[int] = mapped_column(nullable=False)

    model_version: Mapped[ModelVersion] = relationship()
