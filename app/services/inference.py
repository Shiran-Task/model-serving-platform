"""Run predictions on running deployments using the in-process model cache.

Flow: resolve a running deployment -> validate inputs -> predict (bounded
concurrency) -> validate outputs. A batch uses one adapter, so one version.
"""
import json
import logging
import threading

from jsonschema import Draft202012Validator
from referencing import Registry
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Deployment, DeploymentStatus, Model, ModelVersion
from app.serving.cache import model_cache
from app.services import routing
from app.services.registry import (
    RegistryNotFoundError,
    get_model_by_name,
    get_model_version,
)


logger = logging.getLogger(__name__)

MAX_CONCURRENT_PREDICTIONS = 8

_slots = threading.BoundedSemaphore(MAX_CONCURRENT_PREDICTIONS)


class InferenceError(Exception):
    """Base for failures that are logged. `version` is set once resolved."""

    version: str | None = None


class DeploymentUnavailableError(InferenceError):
    """No running, loaded deployment can serve the request (HTTP 503)."""


class ServerBusyError(InferenceError):
    """Too many predictions in flight (HTTP 429)."""


class InvalidInputError(InferenceError, ValueError):
    """Input rejected by the schema or by the model (HTTP 422)."""


class PredictionError(InferenceError):
    """Model failed or returned an invalid output (HTTP 500)."""


def _find_version(db: Session, model_name: str, version: str | None) -> ModelVersion:
    """Explicit version > routing weights > latest running version."""

    if version is None:
        try:
            routed = routing.choose_version(db, model_name)
        except routing.NoAvailableRoute as error:
            raise DeploymentUnavailableError(str(error)) from error

        if routed is not None:
            return routed

    statement = (
        select(ModelVersion)
        .join(Model, Model.id == ModelVersion.model_id)
        .join(Deployment, Deployment.model_version_id == ModelVersion.id)
        .where(Model.name == model_name, Deployment.status == DeploymentStatus.RUNNING)
        .order_by(ModelVersion.id.desc())
        .limit(1)
    )

    if version is not None:
        statement = statement.where(ModelVersion.version == version)

    found = db.scalar(statement)

    if found is not None:
        return found

    model = get_model_by_name(db, model_name)

    if model is None:
        raise RegistryNotFoundError(f"Model '{model_name}' not found")

    if version is not None and get_model_version(db, model.id, version) is None:
        raise RegistryNotFoundError(
            f"Version '{version}' not found for model '{model_name}'"
        )

    raise DeploymentUnavailableError("No running deployment for this request")


def _validate(schema: dict, value: dict) -> str | None:
    try:
        # An explicit empty registry disables jsonschema's default fallback of
        # downloading remote $refs: unknown references fail instead.
        validator = Draft202012Validator(schema, registry=Registry())
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        # Unresolvable or recursive $ref in a stored schema.
        logger.error("Registered schema could not be evaluated: %s", exc)
        raise PredictionError("Registered schema could not be evaluated") from exc

    if error is None:
        return None

    path = "/".join(str(p) for p in error.absolute_path)
    return f"{error.message} (at '{path}')" if path else error.message


def predict(
    db: Session,
    model_name: str,
    version: str | None,
    inputs: list[dict],
) -> tuple[str, list[dict]]:
    """Return (version used, one output per input)."""

    model_version = _find_version(db, model_name, version)

    try:
        return model_version.version, _run_prediction(
            model_version, model_name, inputs
        )
    except InferenceError as error:
        error.version = model_version.version
        raise


def _run_prediction(
    model_version: ModelVersion, model_name: str, inputs: list[dict]
) -> list[dict]:

    adapter = model_cache.get(model_version.id)

    if adapter is None:
        raise DeploymentUnavailableError("Deployment is not loaded")

    for index, payload in enumerate(inputs):
        problem = _validate(model_version.input_schema, payload)
        if problem:
            raise InvalidInputError(f"inputs[{index}]: {problem}")

    if not _slots.acquire(blocking=False):
        raise ServerBusyError("Too many concurrent predictions")

    try:
        outputs = [adapter.predict(payload) for payload in inputs]
    except Exception as error:
        # The deployment may have been undeployed (adapter closed) mid-request.
        if model_cache.get(model_version.id) is not adapter:
            raise DeploymentUnavailableError(
                "Deployment was stopped during the request"
            ) from error

        if isinstance(error, ValueError):
            raise InvalidInputError(str(error)) from error

        logger.exception("Prediction failed for %s", model_name)
        raise PredictionError("Prediction failed") from error
    finally:
        _slots.release()

    for output in outputs:
        problem = _validate(model_version.output_schema, output)

        try:
            json.dumps(output, allow_nan=False)
        except (TypeError, ValueError):
            problem = "output is not JSON serializable"

        if problem:
            logger.error("Invalid output from %s: %s", model_name, problem)
            raise PredictionError("Model output does not match output_schema")

    return outputs
