"""Deployment lifecycle: deploy, undeploy, scale, list, restart recovery.

Concurrency: every lifecycle change takes a row lock (SELECT ... FOR UPDATE)
on the model version, so operations on one version are serialized. A partial
unique index additionally guarantees one active deployment per version.

Invariant: ModelVersion.status == DEPLOYED  <=>  the version has a deployment
in 'deploying' or 'running'. Replicas are simulated; CPU/memory values are
stored but not enforced, and models run inside the API process.
"""
import logging
import threading
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload, sessionmaker

from app.models import (
    ACTIVE_STATUSES,
    Deployment,
    DeploymentStatus,
    Model,
    ModelStatus,
    ModelVersion,
)
from app.schemas.deployments import DeployRequest
from app.serving.adapters import load_adapter
from app.serving.cache import ModelCache, model_cache
from app.services.registry import RegistryConflictError, RegistryNotFoundError
from app.services.routing import has_routing_weight
from app.storage.local import get_artifact_path


logger = logging.getLogger(__name__)

# Single-process guard: every change of a deployment's status that also
# changes the model cache (promote to running, stop, fail, restore) happens
# while holding this lock, so the database state and the cache cannot be
# reordered by concurrent requests. Model loading stays outside the lock.
# Lock order is always: this lock first, then database row locks.
_lifecycle_lock = threading.RLock()


class DeploymentConflictError(RegistryConflictError):
    pass


def _with_relations():
    return joinedload(Deployment.model_version).joinedload(ModelVersion.model)


def _lock_version(db: Session, model_name: str, version: str) -> ModelVersion:

    statement = (
        select(ModelVersion)
        .join(Model, Model.id == ModelVersion.model_id)
        .where(Model.name == model_name, ModelVersion.version == version)
        .with_for_update(of=ModelVersion)
    )

    model_version = db.scalar(statement)

    if model_version is None:
        db.rollback()
        raise RegistryNotFoundError(
            f"Version '{version}' not found for model '{model_name}'"
        )

    return model_version


def _lock_version_by_id(db: Session, version_id: int) -> ModelVersion | None:

    statement = (
        select(ModelVersion)
        .where(ModelVersion.id == version_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    return db.scalar(statement)


def _active_deployment(db: Session, version_id: int) -> Deployment | None:

    statement = select(Deployment).where(
        Deployment.model_version_id == version_id,
        Deployment.status.in_(ACTIVE_STATUSES),
    )

    return db.scalar(statement)


def has_active_deployment(db: Session, version_id: int) -> bool:
    return _active_deployment(db, version_id) is not None


def get_deployment(db: Session, deployment_id: int) -> Deployment:
    """Reload a deployment together with its version and model."""

    statement = (
        select(Deployment)
        .options(_with_relations())
        .where(Deployment.id == deployment_id)
        .execution_options(populate_existing=True)
    )

    return db.scalars(statement).one()


def _mark_failed(
    db: Session,
    cache: ModelCache,
    deployment_id: int,
    message: str,
) -> None:
    """Mark a deployment failed and release its version. Best effort.

    Only a deployment that is still active is changed, and only then is the
    version's cache entry removed: a late call for an old (stopped) deployment
    must not evict the adapter of a newer deployment of the same version.
    """

    with _lifecycle_lock:
        db.rollback()

        deployment = db.get(Deployment, deployment_id, populate_existing=True)

        if deployment is None:
            return

        version = _lock_version_by_id(db, deployment.model_version_id)
        db.refresh(deployment)

        was_active = deployment.status in ACTIVE_STATUSES

        if was_active:
            deployment.status = DeploymentStatus.FAILED
            deployment.error_message = message[:500]
            deployment.stopped_at = datetime.now(timezone.utc)

            if version is not None:
                version.status = ModelStatus.REGISTERED

        db.commit()

        if was_active and version is not None:
            cache.remove(version.id)


def deploy_version(
    db: Session,
    model_name: str,
    version: str,
    request: DeployRequest,
    cache: ModelCache = model_cache,
) -> Deployment:

    # Phase 1: record the deployment as 'deploying' under the version lock.
    model_version = _lock_version(db, model_name, version)

    if model_version.status == ModelStatus.ARCHIVED:
        db.rollback()
        raise DeploymentConflictError("Archived versions cannot be deployed")

    if _active_deployment(db, model_version.id) is not None:
        db.rollback()
        raise DeploymentConflictError("Version is already deployed")

    version_id = model_version.id
    framework = model_version.framework
    artifact_name = model_version.artifact_path

    deployment = Deployment(
        model_version_id=version_id,
        status=DeploymentStatus.DEPLOYING,
        replicas=request.replicas,
        cpu_millicores=request.cpu_millicores,
        memory_mb=request.memory_mb,
    )
    model_version.status = ModelStatus.DEPLOYED

    db.add(deployment)

    try:
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise DeploymentConflictError("Version is already deployed") from error

    deployment_id = deployment.id

    # Phase 2: eager load and readiness check, outside the row lock.
    try:
        adapter = load_adapter(framework, get_artifact_path(artifact_name))
    except Exception as error:
        logger.warning("Deployment %s failed to load: %s", deployment_id, error)
        _mark_failed(db, cache, deployment_id, str(error) or type(error).__name__)
        return get_deployment(db, deployment_id)

    # Phase 3: promote to 'running' unless it was undeployed meanwhile. The
    # commit and the cache update form one step under the lifecycle lock.
    with _lifecycle_lock:
        try:
            _lock_version_by_id(db, version_id)
            deployment = db.get(Deployment, deployment_id, populate_existing=True)

            if deployment.status != DeploymentStatus.DEPLOYING:
                db.rollback()
                adapter.close()
                return get_deployment(db, deployment_id)

            deployment.status = DeploymentStatus.RUNNING
            db.commit()
        except Exception:
            adapter.close()
            try:
                _mark_failed(db, cache, deployment_id, "Failed to finalize deployment")
            except Exception:
                logger.exception("Could not mark deployment %s failed", deployment_id)
            raise

        cache.put(version_id, adapter)

    return get_deployment(db, deployment_id)


def undeploy_version(
    db: Session,
    model_name: str,
    version: str,
    cache: ModelCache = model_cache,
) -> Deployment:

    with _lifecycle_lock:
        model_version = _lock_version(db, model_name, version)

        deployment = _active_deployment(db, model_version.id)

        if deployment is None:
            db.rollback()
            raise DeploymentConflictError("Version is not deployed")

        if has_routing_weight(db, model_version.id):
            db.rollback()
            raise DeploymentConflictError(
                "Version has routing weight; set its weight to 0 first"
            )

        version_id = model_version.id
        deployment_id = deployment.id

        deployment.status = DeploymentStatus.STOPPED
        deployment.stopped_at = datetime.now(timezone.utc)
        model_version.status = ModelStatus.REGISTERED

        try:
            db.commit()
        except Exception:
            db.rollback()
            raise

        cache.remove(version_id)

    return get_deployment(db, deployment_id)


def scale_version(
    db: Session,
    model_name: str,
    version: str,
    replicas: int,
) -> Deployment:
    """Change the simulated replica count of a running deployment."""

    model_version = _lock_version(db, model_name, version)

    deployment = _active_deployment(db, model_version.id)

    if deployment is None or deployment.status != DeploymentStatus.RUNNING:
        db.rollback()
        raise DeploymentConflictError("Version has no running deployment")

    deployment_id = deployment.id
    deployment.replicas = replicas

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    return get_deployment(db, deployment_id)


def list_deployments(
    db: Session,
    active_only: bool,
    limit: int,
    offset: int,
) -> list[Deployment]:

    statement = select(Deployment).options(_with_relations())

    if active_only:
        statement = statement.where(Deployment.status.in_(ACTIVE_STATUSES))

    statement = statement.order_by(Deployment.id).limit(limit).offset(offset)

    return list(db.scalars(statement).unique())


def reconcile_deployments(
    session_factory: sessionmaker,
    cache: ModelCache = model_cache,
) -> dict[str, int]:
    """Re-sync deployments with this process after a restart.

    - 'running': reload the model into the cache; mark 'failed' on error.
    - 'deploying': the deploy was interrupted; mark 'failed'.
    Assumes a single API process; concurrent processes would race here.
    """

    with session_factory() as db:
        rows = db.execute(
            select(Deployment.id, Deployment.status, ModelVersion.id,
                   ModelVersion.framework, ModelVersion.artifact_path)
            .join(ModelVersion, ModelVersion.id == Deployment.model_version_id)
            .where(Deployment.status.in_(ACTIVE_STATUSES))
            .order_by(Deployment.id)
        ).all()

    summary = {"restored": 0, "failed": 0}

    for deployment_id, status, version_id, framework, artifact_name in rows:
        with session_factory() as db:
            if status == DeploymentStatus.DEPLOYING:
                _mark_failed(db, cache, deployment_id, "Interrupted by restart")
                summary["failed"] += 1
                continue

            try:
                adapter = load_adapter(framework, get_artifact_path(artifact_name))
            except Exception as error:
                logger.warning("Cannot restore deployment %s: %s", deployment_id, error)
                _mark_failed(db, cache, deployment_id, f"Restore failed: {error}")
                summary["failed"] += 1
                continue

            with _lifecycle_lock:
                cache.put(version_id, adapter)
            summary["restored"] += 1

    return summary
