"""Per-model traffic routing (weighted random version selection).

Concurrency: PUT locks the model row, then the rows of the versions it
mentions (the same version-row lock deploy/undeploy/delete take), so a weight
cannot be assigned to a version that is being undeployed, and two PUTs for the
same model are serialized. Undeploy and delete refuse versions that still have
a positive weight.
"""
import random

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import (
    Deployment,
    DeploymentStatus,
    Model,
    ModelVersion,
    RoutingWeight,
)
from app.schemas.routing import RoutingEntry
from app.serving.cache import model_cache
from app.services.registry import RegistryConflictError, RegistryNotFoundError


class RoutingConflictError(RegistryConflictError):
    pass


class NoAvailableRoute(Exception):
    """Routing is configured but none of its versions can serve right now."""


def get_routing(db: Session, model_name: str) -> list[RoutingEntry]:

    model = db.scalar(select(Model).where(Model.name == model_name))

    if model is None:
        raise RegistryNotFoundError(f"Model '{model_name}' not found")

    rows = db.execute(
        select(ModelVersion.version, RoutingWeight.weight)
        .join(ModelVersion, ModelVersion.id == RoutingWeight.model_version_id)
        .where(RoutingWeight.model_id == model.id)
        .order_by(ModelVersion.id)
    ).all()

    return [RoutingEntry(version=v, weight=w) for v, w in rows]


def set_routing(
    db: Session, model_name: str, routes: list[RoutingEntry]
) -> list[RoutingEntry]:
    """Replace a model's routing. Versions with weight > 0 must be running
    and loaded; zero-weight versions only need to exist."""

    model = db.scalar(
        select(Model).where(Model.name == model_name).with_for_update()
    )

    if model is None:
        db.rollback()
        raise RegistryNotFoundError(f"Model '{model_name}' not found")

    versions = {
        v.version: v
        for v in db.scalars(
            select(ModelVersion)
            .where(
                ModelVersion.model_id == model.id,
                ModelVersion.version.in_([r.version for r in routes]),
            )
            .order_by(ModelVersion.id)
            .with_for_update()
        )
    }

    for route in routes:
        if route.version not in versions:
            db.rollback()
            raise RegistryNotFoundError(
                f"Version '{route.version}' not found for model '{model_name}'"
            )

    for route in routes:
        if route.weight == 0:
            continue

        version = versions[route.version]
        running = db.scalar(
            select(Deployment.id).where(
                Deployment.model_version_id == version.id,
                Deployment.status == DeploymentStatus.RUNNING,
            )
        )

        if running is None or model_cache.get(version.id) is None:
            db.rollback()
            raise RoutingConflictError(
                f"Version '{route.version}' is not running and ready"
            )

    try:
        db.execute(delete(RoutingWeight).where(RoutingWeight.model_id == model.id))
        db.add_all(
            RoutingWeight(
                model_id=model.id,
                model_version_id=versions[r.version].id,
                weight=r.weight,
            )
            for r in routes
        )
        db.commit()
    except Exception:
        db.rollback()
        raise

    return get_routing(db, model_name)


def has_routing_weight(db: Session, version_id: int) -> bool:
    """True if routing sends traffic to this version."""

    return (
        db.scalar(
            select(RoutingWeight.id).where(
                RoutingWeight.model_version_id == version_id,
                RoutingWeight.weight > 0,
            )
        )
        is not None
    )


def choose_version(db: Session, model_name: str) -> ModelVersion | None:
    """Weighted random pick among routed versions that can serve now.

    Returns None when the model has no routing configured. Raises
    NoAvailableRoute when it does but no routed version is running and loaded.
    """

    rows = db.execute(
        select(ModelVersion, RoutingWeight.weight, Deployment.id)
        .join(RoutingWeight, RoutingWeight.model_version_id == ModelVersion.id)
        .join(Model, Model.id == RoutingWeight.model_id)
        .outerjoin(
            Deployment,
            (Deployment.model_version_id == ModelVersion.id)
            & (Deployment.status == DeploymentStatus.RUNNING),
        )
        .where(Model.name == model_name)
        .order_by(ModelVersion.id)
    ).all()

    if not rows:
        return None

    candidates = [
        (version, weight)
        for version, weight, running_id in rows
        if weight > 0 and running_id is not None and model_cache.get(version.id)
    ]

    if not candidates:
        raise NoAvailableRoute("No routed version is running and ready")

    versions, weights = zip(*candidates)

    return random.choices(versions, weights=weights)[0]
