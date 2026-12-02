"""Inference logging and metrics.

Counting semantics: one log row per prediction API request, so a batch is ONE
request. A request is an error when it returned HTTP status >= 400 (a failed
batch is all-or-nothing, so it counts once). Latency percentiles and the
confidence distribution use successful requests only. Requests for an unknown
model or version, and requests rejected by FastAPI body validation before
reaching the inference service, are not logged.
"""
import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import InferenceLog, Model
from app.schemas.metrics import (
    ConfidenceStats,
    LatencyStats,
    ModelMetrics,
    VersionStats,
)
from app.services.registry import RegistryNotFoundError


logger = logging.getLogger(__name__)

PERIOD_UNITS = {"m": "minutes", "h": "hours", "d": "days"}
MAX_PERIOD = timedelta(days=30)
BUCKETS = 10


def hash_inputs(inputs: list[dict]) -> str:
    """SHA-256 of the canonical JSON of the inputs; raw inputs are not kept.

    A hash of low-entropy inputs can still be guessed by brute force."""

    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def record_inference(
    db: Session,
    *,
    model_name: str,
    version: str | None,
    request_id: str,
    inputs: list[dict],
    latency_ms: float,
    confidence: float | None,
    status_code: int,
) -> None:
    """Persist one log row. Never raises: logging must not break inference."""

    try:
        db.add(
            InferenceLog(
                model_name=model_name,
                version=version,
                request_id=request_id,
                input_hash=hash_inputs(inputs),
                batch_size=len(inputs),
                latency_ms=latency_ms,
                confidence=confidence,
                status_code=status_code,
                created_at=datetime.now(timezone.utc),
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to record inference log %s", request_id)


def parse_period(period: str) -> timedelta:
    """'30m', '1h', '7d' -> timedelta. Between 1 minute and 30 days."""

    match = re.fullmatch(r"([1-9][0-9]{0,5})([mhd])", period)

    if match is None:
        raise ValueError("period must look like 30m, 1h or 7d")

    delta = timedelta(**{PERIOD_UNITS[match[2]]: int(match[1])})

    if delta > MAX_PERIOD:
        raise ValueError("period must be at most 30d")

    return delta


def _bucket_label(index: int) -> str:
    return f"{index / BUCKETS:.1f}-{(index + 1) / BUCKETS:.1f}"


def _aggregates():
    """SQL aggregate columns shared by the overall and per-version queries."""

    log = InferenceLog
    ok = log.status_code < 400

    columns = [
        func.count().label("requests"),
        func.count().filter(log.status_code >= 400).label("errors"),
        func.coalesce(func.sum(log.batch_size).filter(ok), 0).label("predictions"),
        func.avg(log.confidence).filter(ok).label("conf_mean"),
        func.count(log.confidence).filter(ok).label("conf_count"),
    ]

    for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
        columns.append(
            func.percentile_cont(fraction)
            .within_group(log.latency_ms)
            .filter(ok)
            .label(name)
        )

    for i in range(BUCKETS):
        low, high = round(i / BUCKETS, 1), round((i + 1) / BUCKETS, 1)
        upper = log.confidence <= high if i == BUCKETS - 1 else log.confidence < high
        columns.append(
            func.count().filter(ok & (log.confidence >= low) & upper).label(f"b{i}")
        )

    return columns


def _stats(row, seconds: float) -> dict:

    requests = row.requests

    return {
        "request_count": requests,
        "error_count": row.errors,
        "error_rate": round(row.errors / requests, 4) if requests else 0.0,
        "prediction_count": row.predictions,
        "throughput_rps": round(requests / seconds, 6),
        "latency_ms": LatencyStats(p50=row.p50, p95=row.p95, p99=row.p99),
        "confidence": ConfidenceStats(
            count=row.conf_count,
            mean=row.conf_mean,
            distribution={
                _bucket_label(i): getattr(row, f"b{i}") for i in range(BUCKETS)
            },
        ),
    }


def get_metrics(db: Session, model_name: str, period: str) -> ModelMetrics:

    delta = parse_period(period)

    if db.scalar(select(Model.id).where(Model.name == model_name)) is None:
        raise RegistryNotFoundError(f"Model '{model_name}' not found")

    window_end = datetime.now(timezone.utc)
    window_start = window_end - delta

    where = (
        InferenceLog.model_name == model_name,
        InferenceLog.created_at >= window_start,
        InferenceLog.created_at <= window_end,
    )
    seconds = delta.total_seconds()

    total = db.execute(select(*_aggregates()).where(*where)).one()

    per_version = db.execute(
        select(InferenceLog.version, *_aggregates())
        .where(*where)
        .group_by(InferenceLog.version)
        .order_by(InferenceLog.version)
    ).all()

    return ModelMetrics(
        model_name=model_name,
        period=period,
        window_start=window_start,
        window_end=window_end,
        versions=[
            VersionStats(version=row.version, **_stats(row, seconds))
            for row in per_version
        ],
        **_stats(total, seconds),
    )
