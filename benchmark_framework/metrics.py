from __future__ import annotations

import os
import time
from dataclasses import dataclass


@dataclass
class RuntimeMetrics:
    inference_latency_ms: float
    ram_usage_mb: float
    cpu_usage_percent: float


def _rss_mb_fallback() -> float:
    # Linux-only fallback if psutil is unavailable.
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as file:
            pages = int(file.read().split()[1])
            return pages * (os.sysconf("SC_PAGE_SIZE") / (1024 * 1024))
    except Exception:
        return 0.0


def capture_runtime_metrics(start_time: float) -> RuntimeMetrics:
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000

    ram_usage_mb = 0.0
    cpu_usage_percent = 0.0

    try:
        import psutil  # type: ignore

        process = psutil.Process(os.getpid())
        ram_usage_mb = process.memory_info().rss / (1024 * 1024)
        cpu_usage_percent = process.cpu_percent(interval=0.05)
    except Exception:
        ram_usage_mb = _rss_mb_fallback()

    return RuntimeMetrics(
        inference_latency_ms=round(latency_ms, 3),
        ram_usage_mb=round(ram_usage_mb, 3),
        cpu_usage_percent=round(cpu_usage_percent, 3),
    )
