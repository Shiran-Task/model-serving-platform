import time
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Path
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.inference import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)
from app.services import inference
from app.services.metrics import record_inference
from app.services.registry import RegistryNotFoundError


router = APIRouter(prefix="/predict", tags=["Inference"])

ModelName = Annotated[
    str, Path(min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9_-]+$")
]

ERROR_STATUS = {
    RegistryNotFoundError: 404,
    inference.InvalidInputError: 422,
    inference.ServerBusyError: 429,
    inference.PredictionError: 500,
    inference.DeploymentUnavailableError: 503,
}


def _confidence(output: dict) -> float | None:
    value = output.get("confidence")
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if is_number else None


def _mean_confidence(outputs: list[dict]) -> float | None:
    values = [c for c in map(_confidence, outputs) if c is not None]
    return sum(values) / len(values) if values else None


def _run(
    db: Session,
    model_name: str,
    request_id: str,
    version: str | None,
    inputs: list[dict],
):
    """Predict, time it, log it, and map service errors to HTTP errors."""

    started = time.perf_counter()

    def elapsed_ms() -> float:
        return round((time.perf_counter() - started) * 1000, 3)

    def log(used_version, confidence, status_code, latency_ms):
        record_inference(
            db,
            model_name=model_name,
            version=used_version,
            request_id=request_id,
            inputs=inputs,
            latency_ms=latency_ms,
            confidence=confidence,
            status_code=status_code,
        )

    try:
        used_version, outputs = inference.predict(db, model_name, version, inputs)
    except tuple(ERROR_STATUS) as error:
        status_code = ERROR_STATUS[type(error)]

        # Unknown models/versions are not logged (avoids unbounded log growth).
        if not isinstance(error, RegistryNotFoundError):
            log(error.version, None, status_code, elapsed_ms())

        raise HTTPException(status_code=status_code, detail=str(error)) from error

    latency_ms = elapsed_ms()
    log(used_version, _mean_confidence(outputs), 200, latency_ms)

    return used_version, outputs, latency_ms


@router.post("/{model_name}", response_model=PredictResponse)
def predict_one(
    model_name: ModelName,
    request: PredictRequest,
    db: Session = Depends(get_db),
):
    request_id = str(uuid4())

    used_version, (output,), latency_ms = _run(
        db, model_name, request_id, request.version, [request.inputs]
    )

    return PredictResponse(
        request_id=request_id,
        model=model_name,
        version=used_version,
        outputs=output,
        confidence=_confidence(output),
        latency_ms=latency_ms,
    )


@router.post("/{model_name}/batch", response_model=BatchPredictResponse)
def predict_batch(
    model_name: ModelName,
    request: BatchPredictRequest,
    db: Session = Depends(get_db),
):
    request_id = str(uuid4())

    used_version, outputs, latency_ms = _run(
        db, model_name, request_id, request.version, request.inputs
    )

    return BatchPredictResponse(
        request_id=request_id,
        model=model_name,
        version=used_version,
        outputs=outputs,
        latency_ms=latency_ms,
    )
