from typing import Annotated

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Depends,
    status
)
from fastapi.responses import FileResponse

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ModelVersion
from app.schemas.registry import (
    ModelSummary,
    ModelVersionCreate,
    ModelVersionResponse
)

from app.services.registry import (
    register_model_version,
    list_models,
    list_model_versions,
    get_version_artifact_path,
    delete_model_version,
    DuplicateVersionError,
    RegistryConflictError,
    RegistryNotFoundError
)

from app.storage.local import (
    ArtifactValidationError,
    ArtifactTooLargeError,
    ArtifactNotFoundError
)


router = APIRouter(
    prefix="/models",
    tags=["Model Registry"]
)


ModelName = Annotated[
    str,
    Path(
        min_length=1,
        max_length=255,
        pattern=r"^[a-zA-Z0-9_-]+$"
    )
]

VersionName = Annotated[
    str,
    Path(
        min_length=1,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_-]+$"
    )
]

Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0)]


def _version_response(
    model_name: str,
    version: ModelVersion
) -> ModelVersionResponse:

    return ModelVersionResponse(
        model_name=model_name,
        version=version.version,
        framework=version.framework,
        status=version.status,
        artifact_size_bytes=version.artifact_size_bytes,
        input_schema=version.input_schema,
        output_schema=version.output_schema,
        created_at=version.created_at
    )


@router.post(
    "/{model_name}/versions",
    status_code=status.HTTP_201_CREATED,
    response_model=ModelVersionResponse
)
def upload_model_version(
    model_name: ModelName,
    artifact: UploadFile = File(...),
    metadata: str = Form(..., max_length=1_000_000),
    db: Session = Depends(get_db)
):

    try:
        model_metadata = (
            ModelVersionCreate.model_validate_json(
                metadata
            )
        )

    except ValidationError as error:
        raise HTTPException(
            status_code=422,
            detail=error.errors(
                include_context=False,
                include_input=False,
                include_url=False
            )
        ) from error

    try:

        result = register_model_version(
            db=db,
            model_name=model_name,
            metadata=model_metadata,
            file=artifact.file,
            filename=artifact.filename or ""
        )

    except (
        DuplicateVersionError,
        RegistryConflictError
    ) as error:
        raise HTTPException(
            status_code=409,
            detail=str(error)
        ) from error

    except ArtifactTooLargeError as error:
        raise HTTPException(
            status_code=413,
            detail=str(error)
        ) from error

    except ArtifactValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return _version_response(model_name, result)


@router.get(
    "",
    response_model=list[ModelSummary]
)
def get_models(
    limit: Limit = 100,
    offset: Offset = 0,
    db: Session = Depends(get_db)
):

    return [
        ModelSummary(
            name=model.name,
            description=model.description,
            version_count=count,
            created_at=model.created_at,
            updated_at=model.updated_at
        )
        for model, count in list_models(db, limit, offset)
    ]


@router.get(
    "/{model_name}/versions",
    response_model=list[ModelVersionResponse]
)
def get_model_versions(
    model_name: ModelName,
    limit: Limit = 100,
    offset: Offset = 0,
    db: Session = Depends(get_db)
):

    try:
        versions = list_model_versions(
            db, model_name, limit, offset
        )
    except RegistryNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    return [_version_response(model_name, v) for v in versions]


@router.get("/{model_name}/versions/{version}/download")
def download_model_version(
    model_name: ModelName,
    version: VersionName,
    db: Session = Depends(get_db)
):

    try:
        artifact_path = get_version_artifact_path(
            db, model_name, version
        )
    except (RegistryNotFoundError, ArtifactNotFoundError) as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error
    except ArtifactValidationError as error:
        # The stored path is corrupt; do not leak details to the client.
        raise HTTPException(
            status_code=500,
            detail="Stored artifact reference is invalid"
        ) from error

    return FileResponse(
        artifact_path,
        media_type="application/octet-stream",
        filename=f"{model_name}-{version}{artifact_path.suffix}"
    )


@router.delete(
    "/{model_name}/versions/{version}",
    status_code=status.HTTP_204_NO_CONTENT
)
def remove_model_version(
    model_name: ModelName,
    version: VersionName,
    db: Session = Depends(get_db)
):

    try:
        delete_model_version(db, model_name, version)
    except RegistryNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error
    except RegistryConflictError as error:
        raise HTTPException(
            status_code=409,
            detail=str(error)
        ) from error
