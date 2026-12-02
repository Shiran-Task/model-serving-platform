from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Deployment
from app.schemas.deployments import (
    DeployRequest,
    DeploymentResponse,
    ScaleRequest,
)
from app.services.deployments import (
    deploy_version,
    list_deployments,
    scale_version,
    undeploy_version,
)
from app.services.registry import RegistryConflictError, RegistryNotFoundError


# Deployments are simulated: replicas are a stored counter, and CPU/memory
# values are recorded but NOT enforced. Models are loaded into the API
# process without isolation.
router = APIRouter(tags=["Deployments"])

ModelName = Annotated[
    str, Path(min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9_-]+$")
]
VersionName = Annotated[
    str, Path(min_length=1, max_length=50, pattern=r"^[a-zA-Z0-9_-]+$")
]


def _response(deployment: Deployment) -> DeploymentResponse:

    version = deployment.model_version

    return DeploymentResponse(
        id=deployment.id,
        model_name=version.model.name,
        version=version.version,
        framework=version.framework,
        status=deployment.status,
        replicas=deployment.replicas,
        cpu_millicores=deployment.cpu_millicores,
        memory_mb=deployment.memory_mb,
        error_message=deployment.error_message,
        created_at=deployment.created_at,
        updated_at=deployment.updated_at,
        stopped_at=deployment.stopped_at,
    )


def _http_error(error: Exception) -> HTTPException:

    if isinstance(error, RegistryNotFoundError):
        return HTTPException(status_code=404, detail=str(error))

    return HTTPException(status_code=409, detail=str(error))


@router.post(
    "/models/{model_name}/versions/{version}/deploy",
    status_code=status.HTTP_201_CREATED,
    response_model=DeploymentResponse,
)
def deploy(
    model_name: ModelName,
    version: VersionName,
    request: DeployRequest | None = None,
    db: Session = Depends(get_db),
):
    """Deploy a version. The model is loaded eagerly; if loading fails the
    deployment is returned with status 'failed' and an error message."""

    try:
        deployment = deploy_version(
            db, model_name, version, request or DeployRequest()
        )
    except (RegistryNotFoundError, RegistryConflictError) as error:
        raise _http_error(error) from error

    return _response(deployment)


@router.post(
    "/models/{model_name}/versions/{version}/undeploy",
    response_model=DeploymentResponse,
)
def undeploy(
    model_name: ModelName,
    version: VersionName,
    db: Session = Depends(get_db),
):

    try:
        deployment = undeploy_version(db, model_name, version)
    except (RegistryNotFoundError, RegistryConflictError) as error:
        raise _http_error(error) from error

    return _response(deployment)


@router.post(
    "/models/{model_name}/versions/{version}/scale",
    response_model=DeploymentResponse,
)
def scale(
    model_name: ModelName,
    version: VersionName,
    request: ScaleRequest,
    db: Session = Depends(get_db),
):

    try:
        deployment = scale_version(db, model_name, version, request.replicas)
    except (RegistryNotFoundError, RegistryConflictError) as error:
        raise _http_error(error) from error

    return _response(deployment)


@router.get("/deployments", response_model=list[DeploymentResponse])
def get_deployments(
    active_only: bool = True,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    db: Session = Depends(get_db),
):
    """List deployments; by default only 'deploying' and 'running' ones."""

    return [
        _response(d) for d in list_deployments(db, active_only, limit, offset)
    ]
