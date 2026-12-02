from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.metrics import ModelMetrics
from app.services import metrics
from app.services.registry import RegistryNotFoundError


router = APIRouter(tags=["Monitoring"])

ModelName = Annotated[
    str, Path(min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9_-]+$")
]


@router.get("/models/{model_name}/metrics", response_model=ModelMetrics)
def get_model_metrics(
    model_name: ModelName,
    period: Annotated[str, Query(max_length=10)] = "1h",
    db: Session = Depends(get_db),
):
    """Metrics for the last `period` (e.g. 30m, 1h, 7d; max 30d).

    A batch request counts as one request; see app/services/metrics.py."""

    try:
        return metrics.get_metrics(db, model_name, period)
    except RegistryNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
