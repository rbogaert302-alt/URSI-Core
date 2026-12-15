
"""URSI Model Registry."""

from ursi.core.interfaces import ModelAdapter


class ModelRegistry:

    def __init__(self):
        self._models: dict[str, ModelAdapter] = {}

    def register(self, adapter: ModelAdapter) -> None:
        key = f"{adapter.provider_name}:{adapter.model_name}"

        if key in self._models:
            raise ValueError(f"Model already registered: {key}")

        self._models[key] = adapter

    def get(self, provider: str, model: str) -> ModelAdapter:
        key = f"{provider}:{model}"

        if key not in self._models:
            raise KeyError(f"Unknown model: {key}")

        return self._models[key]

    def list_models(self) -> list[str]:
        return sorted(self._models.keys())
