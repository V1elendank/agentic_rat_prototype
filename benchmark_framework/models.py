from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    parameter_size: str
    default_quantization: str = "q4"


class ModelRegistry:
    """Registry for supported and future SLM model specs."""

    def __init__(self) -> None:
        self._models: Dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        name = spec.name.strip()
        if not name:
            raise ValueError("Model name must not be empty")
        self._models[name.lower()] = ModelSpec(
            name=name,
            parameter_size=spec.parameter_size.strip() or "unknown",
            default_quantization=spec.default_quantization.strip() or "q4",
        )

    def get(self, model_name: str) -> ModelSpec:
        key = model_name.strip().lower()
        if key in self._models:
            return self._models[key]

        # Future-proofing for newer Gemma family variants.
        if key.startswith("gemma"):
            return ModelSpec(name=model_name, parameter_size=_infer_gemma_size(model_name))

        raise KeyError(f"Unsupported model: {model_name}")

    def list_models(self) -> list[ModelSpec]:
        return sorted(self._models.values(), key=lambda x: x.name)


def _infer_gemma_size(model_name: str) -> str:
    lowercase = model_name.lower()
    for token in ("2b", "3b", "7b", "9b", "27b"):
        if token in lowercase:
            return token
    return "unknown"


def default_registry() -> ModelRegistry:
    registry = ModelRegistry()
    registry.register(ModelSpec(name="phi3", parameter_size="3.8b"))
    registry.register(ModelSpec(name="qwen2.5:3b", parameter_size="3b"))
    registry.register(ModelSpec(name="gemma", parameter_size="2b"))
    registry.register(ModelSpec(name="llama3.2:3b", parameter_size="3b"))
    return registry
