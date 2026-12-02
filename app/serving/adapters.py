"""Common model adapter interface for sklearn pickle, ONNX and custom models.

Resource limits and process isolation are NOT enforced: every adapter runs
inside the API process. Pickle loading is only safe for trusted artifacts.
"""
import json
import pickle
from abc import ABC, abstractmethod
from pathlib import Path

from app.serving.custom_models import ALLOWED_CUSTOM_MODELS


class ModelLoadError(Exception):
    pass


class ModelAdapter(ABC):

    framework: str

    def __init__(self, path: Path):
        self.path = path

    @abstractmethod
    def load(self) -> None:
        """Load the artifact into memory. Raise on failure."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Cheap readiness check run after load()."""

    @abstractmethod
    def predict(self, payload: dict) -> dict:
        """Run one prediction. Payload/response follow the version schemas."""

    def close(self) -> None:
        """Release loaded resources."""


def _features(payload: dict) -> list[float]:
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list) or not features:
        raise ValueError("payload must contain a non-empty 'features' list")
    return features


class SklearnAdapter(ModelAdapter):

    framework = "sklearn"

    def __init__(self, path: Path):
        super().__init__(path)
        self._model = None

    def load(self) -> None:
        # Trusted-input only: unpickling can execute arbitrary code.
        with self.path.open("rb") as file:
            self._model = pickle.load(file)

    def is_ready(self) -> bool:
        return callable(getattr(self._model, "predict", None))

    def predict(self, payload: dict) -> dict:
        import numpy as np

        model = self._model  # read once: close() may run concurrently
        if model is None:
            raise RuntimeError("Model adapter is closed")

        x = np.asarray([_features(payload)], dtype=float)
        prediction = model.predict(x)[0]
        result = {"prediction": prediction.item()}

        if hasattr(model, "predict_proba"):
            result["confidence"] = float(max(model.predict_proba(x)[0]))

        return result

    def close(self) -> None:
        self._model = None


class OnnxAdapter(ModelAdapter):
    """Deliberately limited ONNX contract: {"features": [numbers]} becomes a
    single float32 tensor of shape [1, n] fed to the model's first input, and
    only the first element of the first output is returned as "prediction".
    Models with several inputs, other dtypes or shapes, or that need their
    other outputs (such as class probabilities) are not supported."""

    framework = "onnx"

    def __init__(self, path: Path):
        super().__init__(path)
        self._session = None

    def load(self) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )

    def is_ready(self) -> bool:
        return (
            self._session is not None
            and len(self._session.get_inputs()) > 0
            and len(self._session.get_outputs()) > 0
        )

    def predict(self, payload: dict) -> dict:
        import numpy as np

        session = self._session  # read once: close() may run concurrently
        if session is None:
            raise RuntimeError("Model adapter is closed")

        x = np.asarray([_features(payload)], dtype=np.float32)
        name = session.get_inputs()[0].name
        output = session.run(None, {name: x})[0]
        return {"prediction": np.ravel(output)[0].item()}

    def close(self) -> None:
        self._session = None


class CustomAdapter(ModelAdapter):

    framework = "custom"

    def __init__(self, path: Path):
        super().__init__(path)
        self._model = None

    def load(self) -> None:
        spec = json.loads(self.path.read_text(encoding="utf-8"))
        cls = ALLOWED_CUSTOM_MODELS.get(spec.get("class"))

        if cls is None:
            raise ModelLoadError(
                f"Custom model class {spec.get('class')!r} is not allowlisted"
            )

        self._model = cls(**spec.get("params", {}))

    def is_ready(self) -> bool:
        return callable(getattr(self._model, "predict", None))

    def predict(self, payload: dict) -> dict:
        model = self._model  # read once: close() may run concurrently
        if model is None:
            raise RuntimeError("Model adapter is closed")

        return model.predict(payload)

    def close(self) -> None:
        self._model = None


ADAPTERS = {
    "sklearn": SklearnAdapter,
    "onnx": OnnxAdapter,
    "custom": CustomAdapter,
}


def load_adapter(framework: str, path: Path) -> ModelAdapter:
    """Create, eagerly load and readiness-check an adapter."""

    adapter_cls = ADAPTERS.get(framework)

    if adapter_cls is None:
        raise ModelLoadError(f"Unsupported framework: {framework}")

    adapter = adapter_cls(path)

    try:
        adapter.load()
        if not adapter.is_ready():
            raise ModelLoadError("Model failed readiness check")
    except Exception as error:
        adapter.close()
        if isinstance(error, ModelLoadError):
            raise
        raise ModelLoadError(
            f"{type(error).__name__}: {error}"[:500]
        ) from error

    return adapter
