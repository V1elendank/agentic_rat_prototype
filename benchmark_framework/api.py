from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import BenchmarkConfig
from .models import ModelSpec, default_catalog
from .runner import BenchmarkRunner
from .telemetry import SUPPORTED_TELEMETRY_CATEGORIES, build_reasoning_prompt, normalize_events

app = FastAPI(title="SLM Benchmark Framework", version="0.1.0")

config = BenchmarkConfig.from_env()
runner = BenchmarkRunner(config=config)
catalog = default_catalog()


class BenchmarkRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model_name: str | None = None
    backend_name: str | None = None
    quantization: str | None = None


class RuntimeConfigPatch(BaseModel):
    default_model: str | None = None
    default_backend: str | None = None
    default_quantization: str | None = None


class ModelRegistrationRequest(BaseModel):
    name: str = Field(..., min_length=1)
    parameter_size: str = Field(default="unknown", min_length=1)
    default_quantization: str = Field(default="q4", min_length=1)


class ModelRegistrationBulkRequest(BaseModel):
    models: list[ModelRegistrationRequest] = Field(..., min_length=1)


class TelemetryEventRequest(BaseModel):
    timestamp: str
    category: str
    source: str
    message: str
    attributes: dict[str, object] = Field(default_factory=dict)


class TelemetryInsightRequest(BaseModel):
    events: list[TelemetryEventRequest] = Field(..., min_length=1)
    objective: str = Field(default="Determine potential endpoint security risk from telemetry.", min_length=1)
    model_name: str | None = None
    backend_name: str | None = None
    quantization: str | None = None
    max_events: int = Field(default=200, ge=1, le=5000)


class TelemetryCompareRequest(BaseModel):
    events: list[TelemetryEventRequest] = Field(..., min_length=1)
    objective: str = Field(default="Determine potential endpoint security risk from telemetry.", min_length=1)
    models: list[str] = Field(..., min_length=1)
    backend_name: str | None = None
    quantization: str | None = None
    max_events: int = Field(default=200, ge=1, le=5000)
    runs_per_model: int = Field(default=1, ge=1, le=10)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models")
def list_models() -> list[dict[str, str]]:
    return [
        {
            "name": spec.name,
            "parameter_size": spec.parameter_size,
            "default_quantization": spec.default_quantization,
        }
        for spec in runner.registry.list_models()
    ]


@app.get("/models/catalog")
def model_catalog() -> dict[str, list[dict[str, object]]]:
    # Return metadata only for currently registered models and known catalog aliases.
    entries: list[dict[str, object]] = []
    for spec in runner.registry.list_models():
        metadata = catalog.get(spec.name.lower())
        if metadata:
            entries.append(
                {
                    "name": metadata.name,
                    "family": metadata.family,
                    "parameter_size": metadata.parameter_size,
                    "release_date": metadata.release_date,
                    "context_window": metadata.context_window,
                    "primary_capabilities": metadata.primary_capabilities,
                    "deployment_notes": metadata.deployment_notes,
                    "default_quantization": spec.default_quantization,
                }
            )
        else:
            entries.append(
                {
                    "name": spec.name,
                    "family": "custom",
                    "parameter_size": spec.parameter_size,
                    "release_date": "unknown",
                    "context_window": "unknown",
                    "primary_capabilities": [],
                    "deployment_notes": ["Custom registration entry"],
                    "default_quantization": spec.default_quantization,
                }
            )

    entries.sort(key=lambda item: str(item["name"]).lower())
    return {"models": entries}


@app.get("/backends")
def list_backends() -> dict[str, list[str]]:
    return {"supported_backends": list(runner.list_backends())}


@app.get("/telemetry/categories")
def telemetry_categories() -> dict[str, list[str]]:
    return {"supported_categories": sorted(SUPPORTED_TELEMETRY_CATEGORIES)}


@app.post("/models/register")
def register_model(payload: ModelRegistrationRequest) -> dict[str, str]:
    try:
        spec = runner.register_model(
            ModelSpec(
                name=payload.name,
                parameter_size=payload.parameter_size,
                default_quantization=payload.default_quantization,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "name": spec.name,
        "parameter_size": spec.parameter_size,
        "default_quantization": spec.default_quantization,
    }


@app.post("/models/register/bulk")
def register_models_bulk(payload: ModelRegistrationBulkRequest) -> dict[str, list[dict[str, str]]]:
    registered = []
    for model in payload.models:
        try:
            spec = runner.register_model(
                ModelSpec(
                    name=model.name,
                    parameter_size=model.parameter_size,
                    default_quantization=model.default_quantization,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        registered.append(
            {
                "name": spec.name,
                "parameter_size": spec.parameter_size,
                "default_quantization": spec.default_quantization,
            }
        )
    return {"registered": registered}


@app.get("/config")
def get_config() -> dict[str, str | float]:
    return {
        "default_model": runner.config.default_model,
        "default_backend": runner.config.default_backend,
        "default_quantization": runner.config.default_quantization,
        "log_path": runner.config.log_path,
        "ollama_base_url": runner.config.ollama_base_url,
        "backend_timeout_seconds": runner.config.backend_timeout_seconds,
    }


@app.patch("/config")
def patch_config(payload: RuntimeConfigPatch) -> dict[str, str | float]:
    if payload.default_model:
        try:
            runner.registry.get(payload.default_model)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        runner.config.default_model = payload.default_model
    if payload.default_backend:
        if payload.default_backend.lower() not in set(runner.list_backends()):
            raise HTTPException(status_code=400, detail="Unsupported backend")
        runner.config.default_backend = payload.default_backend
    if payload.default_quantization:
        runner.config.default_quantization = payload.default_quantization

    return get_config()


@app.post("/benchmark")
def benchmark(request: BenchmarkRequest) -> dict[str, str | float]:
    try:
        result = runner.run(
            prompt=request.prompt,
            model_name=request.model_name,
            backend_name=request.backend_name,
            quantization=request.quantization,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model_name": result.model_name,
        "parameter_size": result.parameter_size,
        "quantization_level": result.quantization_level,
        "inference_backend": result.inference_backend,
        "inference_latency_ms": result.inference_latency_ms,
        "ram_usage_mb": result.ram_usage_mb,
        "cpu_usage_percent": result.cpu_usage_percent,
        "timestamp": result.timestamp,
        "output_text": result.output_text,
        "output_preview": result.output_preview,
    }


def _events_to_dicts(events: list[TelemetryEventRequest]) -> list[dict[str, object]]:
    return [
        {
            "timestamp": item.timestamp,
            "category": item.category,
            "source": item.source,
            "message": item.message,
            "attributes": item.attributes,
        }
        for item in events
    ]


@app.post("/insight/telemetry")
def telemetry_insight(request: TelemetryInsightRequest) -> dict[str, object]:
    normalized_events = normalize_events(_events_to_dicts(request.events), max_events=request.max_events)
    if not normalized_events:
        raise HTTPException(status_code=400, detail="No valid telemetry events after category filtering")

    prompt = build_reasoning_prompt(events=normalized_events, objective=request.objective)
    try:
        result = runner.run(
            prompt=prompt,
            model_name=request.model_name,
            backend_name=request.backend_name,
            quantization=request.quantization,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model_name": result.model_name,
        "parameter_size": result.parameter_size,
        "quantization_level": result.quantization_level,
        "inference_backend": result.inference_backend,
        "inference_latency_ms": result.inference_latency_ms,
        "ram_usage_mb": result.ram_usage_mb,
        "cpu_usage_percent": result.cpu_usage_percent,
        "timestamp": result.timestamp,
        "events_used": len(normalized_events),
        "objective": request.objective,
        "insight_text": result.output_text,
        "prompt_preview": prompt[:500],
    }


@app.post("/insight/telemetry/compare")
def telemetry_compare(request: TelemetryCompareRequest) -> dict[str, object]:
    normalized_events = normalize_events(_events_to_dicts(request.events), max_events=request.max_events)
    if not normalized_events:
        raise HTTPException(status_code=400, detail="No valid telemetry events after category filtering")

    prompt = build_reasoning_prompt(events=normalized_events, objective=request.objective)
    results: list[dict[str, object]] = []
    for model_name in request.models:
        for run_index in range(request.runs_per_model):
            try:
                result = runner.run(
                    prompt=prompt,
                    model_name=model_name,
                    backend_name=request.backend_name,
                    quantization=request.quantization,
                )
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            results.append(
                {
                    "model_name": result.model_name,
                    "parameter_size": result.parameter_size,
                    "quantization_level": result.quantization_level,
                    "inference_backend": result.inference_backend,
                    "inference_latency_ms": result.inference_latency_ms,
                    "ram_usage_mb": result.ram_usage_mb,
                    "cpu_usage_percent": result.cpu_usage_percent,
                    "timestamp": result.timestamp,
                    "run_index": run_index + 1,
                    "insight_preview": result.output_preview,
                }
            )

    return {
        "objective": request.objective,
        "events_used": len(normalized_events),
        "models_evaluated": request.models,
        "runs_per_model": request.runs_per_model,
        "results": results,
    }
