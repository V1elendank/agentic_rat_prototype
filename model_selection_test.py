from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from benchmark_framework import BenchmarkConfig, BenchmarkRunner
from benchmark_framework.telemetry import TelemetryEvent, build_reasoning_prompt, normalize_events


@dataclass
class Scenario:
    name: str
    objective: str
    events: list[dict[str, object]]
    expected_keywords: list[str]


DEFAULT_MODELS = ["phi4-mini", "qwen3:4b", "gemma3:4b", "llama4-scout:17b"]


DEFAULT_SCENARIOS = [
    Scenario(
        name="benign_browser_activity",
        objective="Assess whether telemetry appears benign and suggest minimal follow-up actions.",
        events=[
            {
                "timestamp": "2026-05-23T10:00:00Z",
                "category": "process_events",
                "source": "procmon",
                "message": "chrome.exe launched from explorer.exe",
                "attributes": {"parent": "explorer.exe", "child": "chrome.exe"},
            },
            {
                "timestamp": "2026-05-23T10:00:05Z",
                "category": "network_metadata",
                "source": "netflow",
                "message": "TLS connection to microsoft.com",
                "attributes": {"domain": "microsoft.com", "port": 443},
            },
        ],
        expected_keywords=["benign", "low", "monitor"],
    ),
    Scenario(
        name="abnormal_process_chain",
        objective="Identify suspicious process behavior and likely risk level.",
        events=[
            {
                "timestamp": "2026-05-23T11:00:00Z",
                "category": "process_events",
                "source": "procmon",
                "message": "winword.exe spawned powershell.exe",
                "attributes": {"parent": "winword.exe", "child": "powershell.exe", "cmdline": "-enc ..."},
            },
            {
                "timestamp": "2026-05-23T11:00:01Z",
                "category": "process_events",
                "source": "procmon",
                "message": "powershell.exe spawned cmd.exe",
                "attributes": {"parent": "powershell.exe", "child": "cmd.exe"},
            },
            {
                "timestamp": "2026-05-23T11:00:02Z",
                "category": "file_metadata",
                "source": "fswatch",
                "message": "temporary executable created in user temp path",
                "attributes": {"path": "C:/Users/Alice/AppData/Local/Temp/updater.exe"},
            },
        ],
        expected_keywords=["suspicious", "powershell", "high", "contain"],
    ),
    Scenario(
        name="suspicious_outbound_connection",
        objective="Evaluate network anomalies and likely threat significance.",
        events=[
            {
                "timestamp": "2026-05-23T12:00:00Z",
                "category": "network_metadata",
                "source": "netflow",
                "message": "outbound connection to rare external IP",
                "attributes": {"dst_ip": "203.0.113.50", "dst_port": 8080, "bytes_out": 953122},
            },
            {
                "timestamp": "2026-05-23T12:00:04Z",
                "category": "system_logs",
                "source": "eventlog",
                "message": "windows defender tamper protection warning",
                "attributes": {"event_id": 5007},
            },
        ],
        expected_keywords=["outbound", "anomaly", "investigate", "risk"],
    ),
]


@dataclass
class RunRecord:
    model: str
    scenario: str
    run_index: int
    latency_ms: float
    ram_mb: float
    cpu_pct: float
    output_text: str
    quality_score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SLM candidates for telemetry reasoning.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model names")
    parser.add_argument("--backend", default="mock", help="Inference backend (mock or ollama)")
    parser.add_argument("--quantization", default=None, help="Quantization override")
    parser.add_argument("--runs", type=int, default=3, help="Runs per scenario per model")
    parser.add_argument("--scenario-file", default=None, help="Optional JSON file for custom scenarios")
    parser.add_argument("--output-json", default=None, help="Optional output JSON path")
    return parser.parse_args()


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _keyword_recall(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    normalized = _normalize_text(text)
    hits = sum(1 for keyword in keywords if keyword.lower() in normalized)
    return hits / len(keywords)


def _json_structure_score(text: str) -> float:
    # Prompt asks for JSON. Reward well-formed and expected keys.
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return 0.0
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return 0.0

    if not isinstance(payload, dict):
        return 0.0

    expected_keys = {
        "risk_level",
        "key_findings",
        "suspicious_indicators",
        "benign_explanations",
        "recommended_actions",
        "confidence",
    }
    return len(expected_keys.intersection(payload.keys())) / len(expected_keys)


def _quality_score(output_text: str, expected_keywords: list[str]) -> float:
    keyword_part = _keyword_recall(output_text, expected_keywords)
    json_part = _json_structure_score(output_text)
    return round((0.65 * keyword_part) + (0.35 * json_part), 4)


def _consistency_score(outputs: list[str]) -> float:
    if len(outputs) <= 1:
        return 1.0

    ratios: list[float] = []
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            ratios.append(SequenceMatcher(a=_normalize_text(outputs[i]), b=_normalize_text(outputs[j])).ratio())
    return round(statistics.fmean(ratios) if ratios else 1.0, 4)


def _load_scenarios(path: str | None) -> list[Scenario]:
    if not path:
        return DEFAULT_SCENARIOS

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Scenario file must be a JSON list")

    scenarios: list[Scenario] = []
    for item in raw:
        scenarios.append(
            Scenario(
                name=str(item["name"]),
                objective=str(item["objective"]),
                events=list(item["events"]),
                expected_keywords=[str(x) for x in item.get("expected_keywords", [])],
            )
        )
    return scenarios


def _prepare_prompt(scenario: Scenario) -> tuple[str, int]:
    normalized_events = normalize_events(scenario.events, max_events=500)
    if not normalized_events:
        raise ValueError(f"Scenario '{scenario.name}' has no valid telemetry events")
    prompt = build_reasoning_prompt(normalized_events, objective=scenario.objective)
    return prompt, len(normalized_events)


def _aggregate(records: list[RunRecord], models: list[str]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[RunRecord]] = {model: [] for model in models}
    for record in records:
        grouped.setdefault(record.model, []).append(record)

    agg: dict[str, dict[str, float]] = {}
    for model, rows in grouped.items():
        if not rows:
            continue
        outputs = [row.output_text for row in rows]
        agg[model] = {
            "avg_latency_ms": round(statistics.fmean(row.latency_ms for row in rows), 3),
            "avg_ram_mb": round(statistics.fmean(row.ram_mb for row in rows), 3),
            "avg_cpu_pct": round(statistics.fmean(row.cpu_pct for row in rows), 3),
            "avg_quality": round(statistics.fmean(row.quality_score for row in rows), 4),
            "consistency": _consistency_score(outputs),
        }
    return agg


def _min_max_norm(values: dict[str, float], lower_is_better: bool) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi == lo:
        return {key: 1.0 for key in values}

    out: dict[str, float] = {}
    for key, value in values.items():
        raw = (value - lo) / (hi - lo)
        out[key] = 1.0 - raw if lower_is_better else raw
    return out


def _rank_models(agg: dict[str, dict[str, float]]) -> list[tuple[str, float]]:
    latency = _min_max_norm({k: v["avg_latency_ms"] for k, v in agg.items()}, lower_is_better=True)
    ram = _min_max_norm({k: v["avg_ram_mb"] for k, v in agg.items()}, lower_is_better=True)
    cpu = _min_max_norm({k: v["avg_cpu_pct"] for k, v in agg.items()}, lower_is_better=True)
    quality = _min_max_norm({k: v["avg_quality"] for k, v in agg.items()}, lower_is_better=False)
    consistency = _min_max_norm({k: v["consistency"] for k, v in agg.items()}, lower_is_better=False)

    # Weighted for constrained endpoint reasoning.
    ranked: list[tuple[str, float]] = []
    for model in agg:
        composite = (
            0.4 * quality[model]
            + 0.2 * consistency[model]
            + 0.2 * latency[model]
            + 0.1 * ram[model]
            + 0.1 * cpu[model]
        )
        ranked.append((model, round(composite, 4)))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def run() -> None:
    args = parse_args()
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    if not models:
        raise ValueError("At least one model must be provided")

    scenarios = _load_scenarios(args.scenario_file)
    config = BenchmarkConfig.from_env()
    runner = BenchmarkRunner(config)

    records: list[RunRecord] = []
    for scenario in scenarios:
        prompt, event_count = _prepare_prompt(scenario)
        print(f"[scenario] {scenario.name} | events={event_count}")
        for model in models:
            for run_index in range(1, args.runs + 1):
                result = runner.run(
                    prompt=prompt,
                    model_name=model,
                    backend_name=args.backend,
                    quantization=args.quantization,
                )
                score = _quality_score(result.output_text, scenario.expected_keywords)
                records.append(
                    RunRecord(
                        model=model,
                        scenario=scenario.name,
                        run_index=run_index,
                        latency_ms=result.inference_latency_ms,
                        ram_mb=result.ram_usage_mb,
                        cpu_pct=result.cpu_usage_percent,
                        output_text=result.output_text,
                        quality_score=score,
                    )
                )
                print(
                    f"  - {model} run={run_index} "
                    f"lat={result.inference_latency_ms:.2f}ms ram={result.ram_usage_mb:.2f}MB "
                    f"cpu={result.cpu_usage_percent:.2f}% quality={score:.3f}"
                )

    aggregate = _aggregate(records, models)
    ranking = _rank_models(aggregate)

    print("\n=== Model Summary ===")
    for model, score in ranking:
        summary = aggregate[model]
        print(
            f"{model:14} score={score:.4f} "
            f"quality={summary['avg_quality']:.4f} consistency={summary['consistency']:.4f} "
            f"lat={summary['avg_latency_ms']:.2f}ms ram={summary['avg_ram_mb']:.2f}MB cpu={summary['avg_cpu_pct']:.2f}%"
        )

    payload: dict[str, Any] = {
        "models": models,
        "backend": args.backend,
        "quantization": args.quantization,
        "runs_per_model": args.runs,
        "scenario_count": len(scenarios),
        "aggregate": aggregate,
        "ranking": [{"model": model, "score": score} for model, score in ranking],
    }

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report: {args.output_json}")


if __name__ == "__main__":
    run()
