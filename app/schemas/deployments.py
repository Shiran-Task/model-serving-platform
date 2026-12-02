from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models import DeploymentStatus

MAX_REPLICAS = 10


class DeployRequest(BaseModel):
    """Simulated resources: values are stored, not enforced."""

    model_config = ConfigDict(extra="forbid")

    replicas: int = Field(default=1, ge=1, le=MAX_REPLICAS)
    cpu_millicores: int = Field(default=500, ge=100, le=16000)
    memory_mb: int = Field(default=512, ge=64, le=65536)


class ScaleRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    replicas: int = Field(ge=1, le=MAX_REPLICAS)


class DeploymentResponse(BaseModel):

    id: int
    model_name: str
    version: str
    framework: str
    status: DeploymentStatus
    replicas: int
    cpu_millicores: int
    memory_mb: int
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    stopped_at: datetime | None
