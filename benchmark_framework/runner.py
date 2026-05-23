from __future__ import annotations

import time
from dataclasses import dataclass

from .backends.base import InferenceBackend
from .backends.mock import MockBackend
from .backends.ollama import OllamaBackend
from .config import BenchmarkConfig
from .logger import BenchmarkLogEntry, BenchmarkLogger, utc_timestamp
from .metrics import capture_runtime_metrics
from .models import ModelRegistry, ModelSpec, default_registry


@dataclass
class BenchmarkResult:
    model_name: str
    parameter_size: str
    quantization_level: str
    inference_backend: str
    inference_latency_ms: float
    ram_usage_mb: float
    cpu_usage_percent: float
    timestamp: str
    output_text: str
    output_preview: str


class BenchmarkRunner:
    SUPPORTED_BACKENDS = ("mock", "ollama")

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.registry = default_registry()
        self._load_extra_models(self.registry, config.extra_models)
        self.logger = BenchmarkLogger(file_path=config.log_path)

    def _load_extra_models(self, registry: ModelRegistry, extra_models: list[dict[str, str]]) -> None:
        for raw in extra_models:
            name = raw.get("name")
            parameter_size = raw.get("parameter_size", "unknown")
            quantization = raw.get("default_quantization", self.config.default_quantization)
            if name:
                registry.register(
                    ModelSpec(
                        name=name,
                        parameter_size=parameter_size,
                        default_quantization=quantization,
                    )
                )

    def _resolve_backend(self, backend_name: str) -> InferenceBackend:
        key = backend_name.lower()
        if key == "mock":
            return MockBackend()
        if key == "ollama":
            return OllamaBackend(
                base_url=self.config.ollama_base_url,
                timeout_seconds=self.config.backend_timeout_seconds,
            )
        raise ValueError(f"Unsupported backend: {backend_name}")

    def register_model(self, spec: ModelSpec) -> ModelSpec:
        self.registry.register(spec)
        return self.registry.get(spec.name)

    def list_backends(self) -> tuple[str, ...]:
        return self.SUPPORTED_BACKENDS

    def run(self, prompt: str, model_name: str | None = None, backend_name: str | None = None, quantization: str | None = None) -> BenchmarkResult:
        selected_model_name = model_name or self.config.default_model
        selected_backend_name = backend_name or self.config.default_backend

        model = self.registry.get(selected_model_name)
        selected_quantization = quantization or model.default_quantization or self.config.default_quantization
        backend = self._resolve_backend(selected_backend_name)

        start_time = time.perf_counter()
        inference_output = backend.infer(model.name, prompt, selected_quantization)
        runtime_metrics = capture_runtime_metrics(start_time)

        timestamp = utc_timestamp()
        log = BenchmarkLogEntry(
            model_name=model.name,
            parameter_size=model.parameter_size,
            quantization_level=selected_quantization,
            inference_backend=backend.name,
            inference_latency_ms=runtime_metrics.inference_latency_ms,
            ram_usage_mb=runtime_metrics.ram_usage_mb,
            cpu_usage_percent=runtime_metrics.cpu_usage_percent,
            timestamp=timestamp,
        )
        self.logger.write(log)

        return BenchmarkResult(
            model_name=log.model_name,
            parameter_size=log.parameter_size,
            quantization_level=log.quantization_level,
            inference_backend=log.inference_backend,
            inference_latency_ms=log.inference_latency_ms,
            ram_usage_mb=log.ram_usage_mb,
            cpu_usage_percent=log.cpu_usage_percent,
            timestamp=log.timestamp,
            output_text=inference_output.output,
            output_preview=inference_output.output[:200],
        )
