from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone


@dataclass
class BenchmarkLogEntry:
    model_name: str
    parameter_size: str
    quantization_level: str
    inference_backend: str
    inference_latency_ms: float
    ram_usage_mb: float
    cpu_usage_percent: float
    timestamp: str


class BenchmarkLogger:
    def __init__(self, file_path: str) -> None:
        self.file_path = file_path

    def write(self, entry: BenchmarkLogEntry) -> None:
        directory = os.path.dirname(self.file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.file_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(entry)) + "\n")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
