from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    parameter_size: str
    default_quantization: str = "q4"


@dataclass(frozen=True)
class ModelCatalogEntry:
    name: str
    parameter_size: str
    family: str
    release_date: str
    context_window: str
    primary_capabilities: list[str]
    deployment_notes: list[str]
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
    registry.register(ModelSpec(name="phi4-mini", parameter_size="3.8b"))
    registry.register(ModelSpec(name="qwen3:4b", parameter_size="4b"))
    registry.register(ModelSpec(name="gemma3:4b", parameter_size="4b"))
    registry.register(ModelSpec(name="llama4-scout:17b", parameter_size="17b"))
    return registry


def default_catalog() -> dict[str, ModelCatalogEntry]:
    entries = [
        ModelCatalogEntry(
            name="phi4-mini",
            parameter_size="3.8b",
            family="Phi-4",
            release_date="2025-02-26",
            context_window="long-sequence optimized (GQA + expanded vocab)",
            primary_capabilities=[
                "Improved reasoning over Phi-3.5-mini",
                "Better multilingual handling",
                "Strong compact math/coding performance",
            ],
            deployment_notes=[
                "Recommended modern Phi candidate for edge telemetry reasoning",
                "Available across common local-serving stacks",
            ],
        ),
        ModelCatalogEntry(
            name="qwen3:4b",
            parameter_size="4b",
            family="Qwen3",
            release_date="2025-04-29",
            context_window="32K (dense 4B)",
            primary_capabilities=[
                "Hybrid thinking/non-thinking modes",
                "Strong reasoning-per-cost improvements",
                "Improved agentic and coding behavior",
            ],
            deployment_notes=[
                "High-priority candidate for local reasoning quality",
                "Explicitly supports budgeted reasoning behavior",
            ],
        ),
        ModelCatalogEntry(
            name="gemma3:4b",
            parameter_size="4b",
            family="Gemma 3",
            release_date="2025-03-12",
            context_window="128K",
            primary_capabilities=[
                "Long context for compact class",
                "Improved reasoning/math/chat quality",
                "Function-calling and structured output support",
            ],
            deployment_notes=[
                "Excellent long-context edge candidate",
                "Strong fit for noisy multi-event telemetry windows",
            ],
        ),
        ModelCatalogEntry(
            name="llama4-scout:17b",
            parameter_size="17b",
            family="Llama 4",
            release_date="2025-04-05",
            context_window="very long context (Scout architecture)",
            primary_capabilities=[
                "Native multimodal family architecture",
                "Improved multi-step reasoning",
                "Higher capability than prior 3B-class baseline",
            ],
            deployment_notes=[
                "Heavier than compact 4B class; treat as higher-resource candidate",
                "Useful as a modern upper-capability comparison point",
            ],
        ),
    ]
    return {entry.name.lower(): entry for entry in entries}
