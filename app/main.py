import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import SessionLocal, get_db
from app.routers.deployments import router as deployments_router
from app.routers.inference import router as inference_router
from app.routers.metrics import router as metrics_router
from app.routers.registry import router as registry_router
from app.routers.routing import router as routing_router
from app.serving.cache import model_cache
from app.services.deployments import reconcile_deployments


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Restore running deployments into the in-process cache; tests can set
    # app.state.session_factory to use an isolated database.
    session_factory = getattr(app.state, "session_factory", SessionLocal)

    try:
        summary = reconcile_deployments(session_factory)
        logger.info("Deployment reconciliation: %s", summary)
    except Exception:
        logger.exception("Deployment reconciliation failed")

    yield

    model_cache.clear()


app = FastAPI(
    title="Model Serving Platform",
    description="Platform for managing and serving ML models",
    version="0.1.0",
    lifespan=lifespan
)


app.include_router(registry_router)
app.include_router(deployments_router)
app.include_router(inference_router)
app.include_router(routing_router)
app.include_router(metrics_router)


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception as error:
        logger.warning("Health check failed: %s", error)
        raise HTTPException(status_code=503, detail="database unavailable") from error

    return {"status": "healthy"}
