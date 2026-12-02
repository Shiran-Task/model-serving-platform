from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.routing import RoutingResponse, RoutingUpdate
from app.services import routing
from app.services.registry import RegistryConflictError, RegistryNotFoundError


router = APIRouter(tags=["Routing"])

ModelName = Annotated[
    str, Path(min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9_-]+$")
]


def _call(function, *args) -> RoutingResponse:
    model_name = args[1]

    try:
        routes = function(*args)
    except RegistryNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RegistryConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    return RoutingResponse(model_name=model_name, routes=routes)


@router.get("/models/{model_name}/routing", response_model=RoutingResponse)
def get_model_routing(model_name: ModelName, db: Session = Depends(get_db)):
    """Current weights. Empty routes means the latest running version serves."""

    return _call(routing.get_routing, db, model_name)


@router.put("/models/{model_name}/routing", response_model=RoutingResponse)
def put_model_routing(
    model_name: ModelName,
    update: RoutingUpdate,
    db: Session = Depends(get_db),
):
    """Replace the weights. Use it for canary rollout (e.g. 90/10) and for
    instant rollback (set the new version's weight to 0)."""

    return _call(routing.set_routing, db, model_name, update.routes)
