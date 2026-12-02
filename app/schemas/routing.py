from pydantic import BaseModel, ConfigDict, Field, model_validator


class RoutingEntry(BaseModel):

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1, max_length=50, pattern=r"^[a-zA-Z0-9_-]+$")
    weight: int = Field(ge=0, le=100)


class RoutingUpdate(BaseModel):
    """Full replacement of a model's routing: weights are percentages."""

    model_config = ConfigDict(extra="forbid")

    routes: list[RoutingEntry] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def check_routes(self):
        versions = [r.version for r in self.routes]

        if len(set(versions)) != len(versions):
            raise ValueError("versions must be unique")

        if sum(r.weight for r in self.routes) != 100:
            raise ValueError("weights must total 100")

        return self


class RoutingResponse(BaseModel):

    model_name: str
    # Empty list = no routing configured (latest running version is used).
    routes: list[RoutingEntry]
