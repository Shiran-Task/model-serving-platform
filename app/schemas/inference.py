from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH_SIZE = 100


class PredictRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    # Omit to let routing (or the latest running version) choose.
    version: str | None = Field(default=None, max_length=50)
    inputs: dict


class BatchPredictRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    version: str | None = Field(default=None, max_length=50)
    inputs: list[dict] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class PredictResponse(BaseModel):

    request_id: str
    model: str
    version: str
    outputs: dict
    # Copied from outputs["confidence"] when the model provides one.
    confidence: float | None = None
    latency_ms: float


class BatchPredictResponse(BaseModel):

    request_id: str
    model: str
    version: str
    # One output per input, in order; each may contain its own "confidence".
    outputs: list[dict]
    latency_ms: float
