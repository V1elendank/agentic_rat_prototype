from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class InferenceResult:
    output: str


class InferenceBackend(Protocol):
    name: str

    def infer(self, model_name: str, prompt: str, quantization: str) -> InferenceResult:
        ...
