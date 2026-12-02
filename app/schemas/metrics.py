from datetime import datetime

from pydantic import BaseModel


class LatencyStats(BaseModel):
    """Milliseconds, over successful requests. Null when there are none."""

    p50: float | None
    p95: float | None
    p99: float | None


class ConfidenceStats(BaseModel):
    """Over successful requests that reported a confidence."""

    count: int
    mean: float | None
    # Ten buckets "0.0-0.1" ... "0.9-1.0" (the last one includes 1.0).
    distribution: dict[str, int]


class Stats(BaseModel):

    # Prediction API requests; a batch counts once.
    request_count: int
    # Requests that returned an HTTP status >= 400.
    error_count: int
    error_rate: float
    # Inputs predicted successfully (a batch of 10 adds 10).
    prediction_count: int
    # request_count divided by the window length in seconds.
    throughput_rps: float
    latency_ms: LatencyStats
    confidence: ConfidenceStats


class VersionStats(Stats):

    # Null groups requests that failed before a version was chosen.
    version: str | None


class ModelMetrics(Stats):

    model_name: str
    period: str
    window_start: datetime
    window_end: datetime
    versions: list[VersionStats]
