# SLM Benchmark Framework

A modular benchmark scaffold for lightweight small language models (SLMs), with runtime configuration via environment variables and API endpoints.

## Supported Models

Built-in model registry:
- `phi3`
- `qwen2.5:3b`
- `gemma`
- `llama3.2:3b`
- `phi4-mini`
- `qwen3:4b`
- `gemma3:4b`

The registry is extensible and includes Gemma-family fallback matching (for example: `gemma2:9b`, `gemma3:27b`).

## Logged Benchmark Fields

Each benchmark run appends a JSON line to `benchmark_logs.jsonl` (or `SLM_LOG_PATH`) with:
- `model_name`
- `parameter_size`
- `quantization_level`
- `inference_backend`
- `inference_latency_ms`
- `ram_usage_mb`
- `cpu_usage_percent`
- `timestamp`

## Configuration

Set configuration using environment variables:

- `SLM_DEFAULT_MODEL` (default: `phi3`)
- `SLM_DEFAULT_BACKEND` (default: `mock`)
- `SLM_DEFAULT_QUANTIZATION` (default: `q4`)
- `SLM_LOG_PATH` (default: `benchmark_logs.jsonl`)
- `SLM_OLLAMA_URL` (default: `http://localhost:11434`)
- `SLM_BACKEND_TIMEOUT_SECONDS` (default: `60`)
- `SLM_MODELS_JSON` (default: `[]`) to add additional models:

```json
[
  {"name": "gemma2:9b", "parameter_size": "9b", "default_quantization": "q4"},
  {"name": "mistral:7b", "parameter_size": "7b", "default_quantization": "q4_k_m"}
]
```

## CLI Usage

```bash
python3 main.py "Summarize edge AI benchmarking goals" --model "qwen3:4b" --backend ollama --quantization q4
```

Legacy baseline example (optional):

```bash
python3 main.py "Summarize edge AI benchmarking goals" --model "qwen2.5:3b" --backend ollama --quantization q4
```

## API Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Start server:

```bash
uvicorn benchmark_framework.api:app --reload
```

Endpoints:
- `GET /health`
- `GET /models`
- `GET /models/catalog`
- `POST /models/register`
- `POST /models/register/bulk`
- `GET /backends`
- `GET /telemetry/categories`
- `GET /config`
- `PATCH /config` (dynamically update defaults)
- `POST /benchmark`
- `POST /insight/telemetry`
- `POST /insight/telemetry/compare`

`POST /benchmark` example body:

```json
{
  "prompt": "Classify this request",
  "model_name": "llama3.2:3b",
  "backend_name": "ollama",
  "quantization": "q4_k_m"
}
```

Register a new edge-capable model at runtime:

```json
{
  "name": "tiny-slm:1b",
  "parameter_size": "1b",
  "default_quantization": "q4_k_m"
}
```

Telemetry insight request example:

```json
{
  "events": [
    {
      "timestamp": "2026-05-23T10:00:00Z",
      "category": "process_events",
      "source": "procmon",
      "message": "powershell.exe spawned cmd.exe",
      "attributes": {"parent": "powershell.exe", "child": "cmd.exe"}
    },
    {
      "timestamp": "2026-05-23T10:00:01Z",
      "category": "network_metadata",
      "source": "netflow",
      "message": "outbound connection to 203.0.113.50:443",
      "attributes": {"dst_ip": "203.0.113.50", "dst_port": 443}
    }
  ],
  "objective": "Summarize suspicious indicators and propose next steps.",
  "model_name": "phi3",
  "backend_name": "ollama"
}
```

Supported telemetry categories:
- `process_events`
- `file_metadata`
- `network_metadata`
- `system_logs`
- `user_activity`

Run tests:

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

Model selection benchmark (telemetry reasoning quality + resource tradeoffs):

```bash
python3 model_selection_test.py --backend ollama --runs 3 --models "phi4-mini,qwen3:4b,gemma3:4b,llama3.2:3b" --output-json model_report.json
```

This script runs repeated telemetry scenarios, computes:
- average latency, RAM, CPU
- keyword-and-structure quality proxy
- consistency across repeated runs
- weighted composite ranking for endpoint constraints

## Research Questions Coverage

This prototype is designed to evaluate lightweight SLM telemetry reasoning in a controlled defensive-research workflow. It does not perform endpoint control or offensive actions.

### 1) Can lightweight SLMs provide meaningful local telemetry reasoning?

Current answer path in this repo:
- Use `POST /insight/telemetry` with structured telemetry events.
- Compare outputs across models with `POST /insight/telemetry/compare`.
- Run repeated scenario tests with `model_selection_test.py`.

Evidence produced:
- Reasoning outputs (`insight_text` / output text)
- Scenario-level quality proxy (keyword + JSON-structure score)
- Cross-run consistency score

### 2) What architecture best supports constrained autonomous edge agents?

Current answer path in this repo:
- Evaluate the same tasks under different backend configurations:
  - Local-only (Ollama on-device)
  - Hybrid (telemetry local, inference remote backend URL)
  - Cloud-assisted (backend fully remote)
- Use identical prompts/scenarios and compare metrics.

Evidence produced:
- Latency and runtime resource differences by architecture
- Output quality and consistency differences by architecture
- Config-level reproducibility via environment variables and API config endpoints

### 3) What are the operational tradeoffs across SLM choices?

Current answer path in this repo:
- Use `model_selection_test.py` with modern model set (`phi4-mini`, `qwen3:4b`, `gemma3:4b`, `llama3.2:3b`) and optional legacy baselines.
- Run multiple passes (`--runs`) to reduce one-off variance.

Evidence produced:
- Latency (`inference_latency_ms`)
- RAM (`ram_usage_mb`)
- CPU (`cpu_usage_percent`)
- Quality proxy (`avg_quality`)
- Consistency (`consistency`)
- Composite ranking for constrained deployment

### 4) How observable and resource-intensive are local reasoning agents?

Current answer path in this repo:
- Review JSONL benchmark logs per run.
- Compare local vs remote backend runs on the same scenarios.
- Assess the host-side footprint from CPU/RAM/latency trends.

Evidence produced:
- Local process resource profile under repeated telemetry reasoning
- Relative footprint changes by model and backend choice
- Baseline for deployability decisions under endpoint constraints

### Current Limitations and Next Extensions

Implemented now:
- Multi-model benchmarking and runtime model catalog
- Telemetry-to-insight prompting pipeline
- Resource and latency logging
- Repeated comparative test harness

Not yet implemented:
- Ground-truth-labeled scoring for true/false positive rates
- Hallucination classifier beyond quality proxy
- Token throughput and GPU telemetry metrics
- Automatic cloud-communication byte accounting

## Docker Usage

Build and run directly:

```bash
docker build -t slm-benchmark-framework .
docker run --rm -p 8000:8000 -e SLM_DEFAULT_BACKEND=mock slm-benchmark-framework
```

Or run with compose:

```bash
docker compose up --build
```

Notes:
- API is exposed at `http://localhost:8000`.
- Logs are written to `./logs/benchmark_logs.jsonl` when using compose.
- For Ollama running on your host machine, use `SLM_OLLAMA_URL=http://host.docker.internal:11434`.
