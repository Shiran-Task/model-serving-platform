from datetime import datetime
from typing import Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models import ModelStatus


UNSUPPORTED_KEYWORDS = {"$id", "$dynamicRef", "$recursiveRef"}


def _resolve_local_ref(root: dict, ref: str) -> None:
    """Allow only references that point inside the same schema (#/...)."""

    if ref == "#":
        return

    if not ref.startswith("#/"):
        raise ValueError("only local '#/...' references are supported")

    target = root

    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")

        if isinstance(target, dict) and part in target:
            target = target[part]
        elif isinstance(target, list) and part.isdigit() and int(part) < len(target):
            target = target[int(part)]
        else:
            raise ValueError(f"unresolved reference '{ref}'")


def _check_references(root: dict) -> None:

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in UNSUPPORTED_KEYWORDS and isinstance(value, str):
                    raise ValueError(f"'{key}' is not supported")
                if key == "$ref" and isinstance(value, str):
                    _resolve_local_ref(root, value)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(root)


class ModelVersionCreate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    version: str = Field(
        min_length=1,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_-]+$"
    )

    framework: Literal["sklearn", "onnx", "custom"]

    description: str | None = Field(
        default=None,
        max_length=2000
    )

    input_schema: dict

    output_schema: dict

    @field_validator("input_schema", "output_schema")
    @classmethod
    def must_be_json_schema(cls, value: dict) -> dict:
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as error:
            raise ValueError(
                f"Invalid JSON Schema: {error.message}"
            ) from error

        # No external or remote references; local '#/...' ones must resolve.
        _check_references(value)

        try:
            Draft202012Validator(value, registry=Registry()).is_valid({})
        except Exception as error:  # e.g. a reference cycle
            raise ValueError("Schema cannot be evaluated") from error

        return value


class ModelVersionResponse(BaseModel):

    model_name: str
    version: str
    framework: str
    status: ModelStatus
    artifact_size_bytes: int
    input_schema: dict
    output_schema: dict
    created_at: datetime


class ModelSummary(BaseModel):

    name: str
    description: str | None
    version_count: int
    created_at: datetime
    updated_at: datetime
