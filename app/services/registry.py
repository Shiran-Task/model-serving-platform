import logging
from typing import BinaryIO

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import Model, ModelVersion, ModelStatus
from app.schemas.registry import ModelVersionCreate
from app.storage.local import (
    save_artifact,
    delete_artifact,
    get_artifact_path
)


logger = logging.getLogger(__name__)


class DuplicateVersionError(ValueError):
    pass


class RegistryConflictError(ValueError):
    pass


class VersionDeployedError(RegistryConflictError):
    pass


class RegistryNotFoundError(LookupError):
    pass


def get_model_by_name(
    db: Session,
    model_name: str
) -> Model | None:

    statement = select(Model).where(
        Model.name == model_name
    )

    return db.scalar(statement)


def get_model_version(
    db: Session,
    model_id: int,
    version: str
) -> ModelVersion | None:

    statement = select(ModelVersion).where(
        ModelVersion.model_id == model_id,
        ModelVersion.version == version
    )

    return db.scalar(statement)


def register_model_version(
    db: Session,
    model_name: str,
    metadata: ModelVersionCreate,
    file: BinaryIO,
    filename: str
) -> ModelVersion:

    artifact_name = None
    commit_started = False

    try:

        model = get_model_by_name(
            db,
            model_name
        )

        if model is None:

            model = Model(
                name=model_name,
                description=metadata.description
            )

            db.add(model)
            db.flush()

        existing_version = get_model_version(
            db,
            model.id,
            metadata.version
        )

        if existing_version is not None:
            raise DuplicateVersionError(
                f"Version '{metadata.version}' "
                f"already exists for model '{model_name}'"
            )

        artifact_name, size = save_artifact(
            file=file,
            filename=filename,
            framework=metadata.framework
        )

        model_version = ModelVersion(
            model_id=model.id,
            version=metadata.version,
            framework=metadata.framework,
            artifact_path=artifact_name,
            artifact_size_bytes=size,
            input_schema=metadata.input_schema,
            output_schema=metadata.output_schema,
            status=ModelStatus.REGISTERED
        )

        db.add(model_version)
        db.flush()

        commit_started = True
        db.commit()

        return model_version

    except Exception as error:

        db.rollback()

        if artifact_name is not None:

            if not commit_started or isinstance(
                error, IntegrityError
            ):
                try:
                    delete_artifact(artifact_name)
                except OSError:
                    logger.exception(
                        "Failed to clean up artifact %s",
                        artifact_name
                    )
            else:
                logger.exception(
                    "Commit outcome uncertain for artifact %s",
                    artifact_name
                )

        if isinstance(error, IntegrityError):
            if getattr(error.orig, "sqlstate", None) == "23505":
                raise RegistryConflictError(
                    "Model or version already exists"
                ) from error

        raise


def list_models(
    db: Session,
    limit: int,
    offset: int
) -> list[tuple[Model, int]]:

    statement = (
        select(Model, func.count(ModelVersion.id))
        .outerjoin(ModelVersion, ModelVersion.model_id == Model.id)
        .group_by(Model.id)
        .order_by(Model.name)
        .limit(limit)
        .offset(offset)
    )

    return [(model, count) for model, count in db.execute(statement)]


def _require_model(db: Session, model_name: str) -> Model:

    model = get_model_by_name(db, model_name)

    if model is None:
        raise RegistryNotFoundError(
            f"Model '{model_name}' not found"
        )

    return model


def list_model_versions(
    db: Session,
    model_name: str,
    limit: int,
    offset: int
) -> list[ModelVersion]:

    model = _require_model(db, model_name)

    statement = (
        select(ModelVersion)
        .where(ModelVersion.model_id == model.id)
        .order_by(ModelVersion.id)
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement))


def get_version_artifact_path(
    db: Session,
    model_name: str,
    version: str
):
    """Return the stored artifact path for download."""

    model = _require_model(db, model_name)

    model_version = get_model_version(db, model.id, version)

    if model_version is None:
        raise RegistryNotFoundError(
            f"Version '{version}' not found for model '{model_name}'"
        )

    return get_artifact_path(model_version.artifact_path)


def delete_model_version(
    db: Session,
    model_name: str,
    version: str
) -> None:
    """Delete a version record, then its artifact file.

    The row is deleted first. The file is removed only after the commit
    succeeded; if the commit outcome is uncertain the file is kept, since
    an orphan file is safer than a record pointing to a missing file.
    """

    model = _require_model(db, model_name)

    statement = (
        select(ModelVersion)
        .where(
            ModelVersion.model_id == model.id,
            ModelVersion.version == version
        )
        .with_for_update()
    )

    model_version = db.scalar(statement)

    if model_version is None:
        db.rollback()
        raise RegistryNotFoundError(
            f"Version '{version}' not found for model '{model_name}'"
        )

    from app.services.deployments import has_active_deployment
    from app.services.routing import has_routing_weight

    if (
        model_version.status == ModelStatus.DEPLOYED
        or has_active_deployment(db, model_version.id)
    ):
        db.rollback()
        raise VersionDeployedError(
            "Cannot delete a deployed version"
        )

    if has_routing_weight(db, model_version.id):
        db.rollback()
        raise VersionDeployedError(
            "Cannot delete a version that has routing weight"
        )

    artifact_name = model_version.artifact_path

    try:
        db.delete(model_version)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception(
            "Delete failed or outcome uncertain; keeping artifact %s",
            artifact_name
        )
        raise

    try:
        delete_artifact(artifact_name)
    except OSError:
        logger.exception(
            "Failed to remove artifact %s after delete",
            artifact_name
        )
