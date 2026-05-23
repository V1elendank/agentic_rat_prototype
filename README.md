# SLM Benchmark Framework

A modular benchmark scaffold for lightweight small language models (SLMs), with runtime configuration via environment variables and API endpoints.

## Supported Models

Built-in model registry:
- `phi3`
- `qwen2.5:3b`
- `gemma`
- `llama3.2:3b`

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
python3 main.py "Summarize edge AI benchmarking goals" --model "qwen2.5:3b" --backend mock --quantization q4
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
- `POST /models/register`
- `POST /models/register/bulk`
- `GET /backends`
- `GET /config`
- `PATCH /config` (dynamically update defaults)
- `POST /benchmark`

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

Run tests:

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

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
