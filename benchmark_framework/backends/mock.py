from __future__ import annotations

import time

from .base import InferenceResult


class MockBackend:
    name = "mock"

    def infer(self, model_name: str, prompt: str, quantization: str) -> InferenceResult:
        # Simulate variable latency by model size and quantization.
        base_sleep = 0.03 if "3b" in model_name else 0.04
        quant_penalty = 0.02 if quantization in {"fp16", "fp32"} else 0.01
        time.sleep(base_sleep + quant_penalty)
        output = f"[mock:{model_name}:{quantization}] {prompt[:120]}"
        return InferenceResult(output=output)
