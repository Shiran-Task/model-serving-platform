"""In-process cache of loaded models, keyed by model version id."""
import threading

from app.serving.adapters import ModelAdapter


class ModelCache:

    def __init__(self):
        self._items: dict[int, ModelAdapter] = {}
        self._lock = threading.Lock()

    def put(self, version_id: int, adapter: ModelAdapter) -> None:
        with self._lock:
            old = self._items.get(version_id)
            self._items[version_id] = adapter

        if old is not None and old is not adapter:
            old.close()

    def get(self, version_id: int) -> ModelAdapter | None:
        with self._lock:
            return self._items.get(version_id)

    def remove(self, version_id: int) -> None:
        with self._lock:
            adapter = self._items.pop(version_id, None)

        if adapter is not None:
            adapter.close()

    def clear(self) -> None:
        with self._lock:
            items = list(self._items.values())
            self._items.clear()

        for adapter in items:
            adapter.close()

    def keys(self) -> list[int]:
        with self._lock:
            return sorted(self._items)


model_cache = ModelCache()
