import os
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


ARTIFACT_DIR = Path(
    os.getenv("ARTIFACT_DIR", "artifacts")
).resolve()

MAX_ARTIFACT_SIZE = 100 * 1024 * 1024

CHUNK_SIZE = 1024 * 1024

SUPPORTED_EXTENSIONS = {
    "sklearn": ".pkl",
    "onnx": ".onnx",
    "custom": ".json"
}

MAX_CUSTOM_SPEC_SIZE = 64 * 1024


class ArtifactValidationError(ValueError):
    pass


class ArtifactTooLargeError(ArtifactValidationError):
    pass


class ArtifactNotFoundError(Exception):
    pass


def _validate_custom_spec(path: Path) -> None:
    """Custom artifacts are JSON specs naming an allowlisted class."""

    import json

    from app.serving.custom_models import ALLOWED_CUSTOM_MODELS

    if path.stat().st_size > MAX_CUSTOM_SPEC_SIZE:
        raise ArtifactValidationError("Custom model spec is too large")

    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ArtifactValidationError(
            "Custom model spec is not valid JSON"
        ) from error

    if (
        not isinstance(spec, dict)
        or spec.get("class") not in ALLOWED_CUSTOM_MODELS
        or not isinstance(spec.get("params", {}), dict)
        or set(spec) - {"class", "params"}
    ):
        raise ArtifactValidationError(
            "Custom model spec must be {\"class\": <allowlisted name>, "
            "\"params\": {...}}"
        )


def _validate_content(path: Path, framework: str) -> None:
    """Cheap structural checks. Never deserializes pickle content."""

    if framework == "sklearn":
        with path.open("rb") as file:
            first_byte = file.read(1)

        # Pickle protocol 2+ always starts with the PROTO opcode (0x80).
        if first_byte != b"\x80":
            raise ArtifactValidationError(
                "File is not a valid pickle stream"
            )

    elif framework == "custom":
        _validate_custom_spec(path)

    elif framework == "onnx":
        from google.protobuf.message import DecodeError
        from onnx import ModelProto

        proto = ModelProto()

        try:
            proto.ParseFromString(path.read_bytes())
        except DecodeError as error:
            raise ArtifactValidationError(
                "File is not a valid ONNX model"
            ) from error

        if not proto.HasField("graph"):
            raise ArtifactValidationError(
                "File is not a valid ONNX model"
            )


def save_artifact(
    file: BinaryIO,
    filename: str,
    framework: str
) -> tuple[str, int]:

    expected_extension = SUPPORTED_EXTENSIONS.get(framework)

    if expected_extension is None:
        raise ArtifactValidationError(
            "Unsupported framework"
        )

    extension = Path(filename).suffix.lower()

    if extension != expected_extension:
        raise ArtifactValidationError(
            f"Expected a {expected_extension} file"
        )

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact_name = f"{uuid4()}{extension}"

    artifact_path = ARTIFACT_DIR / artifact_name

    size = 0

    created = False

    try:
        with artifact_path.open("xb") as destination:
            created = True

            while chunk := file.read(CHUNK_SIZE):

                size += len(chunk)

                if size > MAX_ARTIFACT_SIZE:
                    raise ArtifactTooLargeError(
                        "Artifact exceeds maximum size"
                    )

                destination.write(chunk)

            if size == 0:
                raise ArtifactValidationError(
                    "Artifact is empty"
                )

        _validate_content(artifact_path, framework)

    except Exception:
        if created:
            artifact_path.unlink(missing_ok=True)
        raise

    return artifact_name, size


def _artifact_path(artifact_name: str) -> Path:

    if (
        not artifact_name
        or Path(artifact_name).name != artifact_name
        or artifact_name in {".", ".."}
        or "/" in artifact_name
        or "\\" in artifact_name
    ):
        raise ArtifactValidationError(
            "Invalid artifact name"
        )

    artifact_path = ARTIFACT_DIR / artifact_name

    if artifact_path.resolve().parent != ARTIFACT_DIR.resolve():
        raise ArtifactValidationError(
            "Invalid artifact name"
        )

    return artifact_path


def delete_artifact(artifact_name: str) -> None:

    _artifact_path(artifact_name).unlink(missing_ok=True)


def get_artifact_path(artifact_name: str) -> Path:

    artifact_path = _artifact_path(artifact_name)

    if not artifact_path.is_file():
        raise ArtifactNotFoundError(
            "Artifact file is missing"
        )

    return artifact_path
