from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class BenchmarkConfig:
    default_model: str = "phi4-mini"
    default_backend: str = "mock"
    default_quantization: str = "q4"
    log_path: str = "benchmark_logs.jsonl"
    ollama_base_url: str = "http://localhost:11434"
    backend_timeout_seconds: float = 60.0
    extra_models: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "BenchmarkConfig":
        extra_models_raw = os.getenv("SLM_MODELS_JSON", "[]")
        try:
            extra_models = json.loads(extra_models_raw)
            if not isinstance(extra_models, list):
                raise ValueError
        except ValueError as exc:
            raise ValueError("SLM_MODELS_JSON must be a JSON list") from exc

        return cls(
            default_model=os.getenv("SLM_DEFAULT_MODEL", "phi4-mini"),
            default_backend=os.getenv("SLM_DEFAULT_BACKEND", "mock"),
            default_quantization=os.getenv("SLM_DEFAULT_QUANTIZATION", "q4"),
            log_path=os.getenv("SLM_LOG_PATH", "benchmark_logs.jsonl"),
            ollama_base_url=os.getenv("SLM_OLLAMA_URL", "http://localhost:11434"),
            backend_timeout_seconds=float(os.getenv("SLM_BACKEND_TIMEOUT_SECONDS", "60")),
            extra_models=extra_models,
        )
