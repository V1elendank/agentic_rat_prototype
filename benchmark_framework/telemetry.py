from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

SUPPORTED_TELEMETRY_CATEGORIES = {
    "process_events",
    "file_metadata",
    "network_metadata",
    "system_logs",
    "user_activity",
}


@dataclass(frozen=True)
class TelemetryEvent:
    timestamp: str
    category: str
    source: str
    message: str
    attributes: dict[str, object]


@dataclass(frozen=True)
class TelemetrySummary:
    total_events: int
    category_counts: dict[str, int]
    recent_events: list[TelemetryEvent]


def normalize_events(raw_events: Iterable[dict[str, object]], max_events: int = 200) -> list[TelemetryEvent]:
    normalized: list[TelemetryEvent] = []
    for item in raw_events:
        category = str(item.get("category", "")).strip()
        if category not in SUPPORTED_TELEMETRY_CATEGORIES:
            continue
        attrs = item.get("attributes")
        normalized.append(
            TelemetryEvent(
                timestamp=str(item.get("timestamp", "unknown")),
                category=category,
                source=str(item.get("source", "unknown")),
                message=str(item.get("message", "")),
                attributes=attrs if isinstance(attrs, dict) else {},
            )
        )

    if max_events <= 0:
        return []
    return normalized[-max_events:]


def summarize_events(events: list[TelemetryEvent], max_recent: int = 40) -> TelemetrySummary:
    counts = Counter(event.category for event in events)
    return TelemetrySummary(
        total_events=len(events),
        category_counts=dict(sorted(counts.items())),
        recent_events=events[-max_recent:],
    )


def build_reasoning_prompt(events: list[TelemetryEvent], objective: str) -> str:
    summary = summarize_events(events)
    compact_events = [
        {
            "timestamp": event.timestamp,
            "category": event.category,
            "source": event.source,
            "message": event.message,
            "attributes": event.attributes,
        }
        for event in summary.recent_events
    ]

    prompt_sections = [
        "You are a defensive endpoint telemetry analyst.",
        "Task: analyze the telemetry and produce concise security insight.",
        f"Objective: {objective}",
        "Return JSON with keys: risk_level, key_findings, suspicious_indicators, benign_explanations, recommended_actions, confidence.",
        f"Telemetry event count: {summary.total_events}",
        "Category distribution: " + json.dumps(summary.category_counts, ensure_ascii=True),
        "Recent telemetry events (JSON):",
        json.dumps(compact_events, ensure_ascii=True),
    ]
    return "\n".join(prompt_sections)
