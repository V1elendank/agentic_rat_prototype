from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from benchmark_framework import BenchmarkConfig, BenchmarkRunner
from benchmark_framework import api as benchmark_api


class BenchmarkRunnerTests(unittest.TestCase):
    def test_supported_models_are_present(self) -> None:
        runner = BenchmarkRunner(BenchmarkConfig(log_path=self._tmp_log_path()))
        names = [spec.name for spec in runner.registry.list_models()]
        self.assertIn("phi4-mini", names)
        self.assertIn("qwen3:4b", names)
        self.assertIn("gemma3:4b", names)
        self.assertIn("llama4-scout:17b", names)

    def test_gemma_family_fallback(self) -> None:
        runner = BenchmarkRunner(BenchmarkConfig(log_path=self._tmp_log_path()))
        model = runner.registry.get("gemma2:9b")
        self.assertEqual(model.parameter_size, "9b")

    def test_benchmark_logs_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = str(Path(tmpdir) / "telemetry" / "benchmark.jsonl")
            runner = BenchmarkRunner(BenchmarkConfig(log_path=log_path))
            result = runner.run(prompt="hello", model_name="phi4-mini", backend_name="mock", quantization="q4")

            self.assertEqual(result.model_name, "phi4-mini")
            raw_line = Path(log_path).read_text(encoding="utf-8").splitlines()[-1]
            payload = json.loads(raw_line)
            expected_keys = {
                "model_name",
                "parameter_size",
                "quantization_level",
                "inference_backend",
                "inference_latency_ms",
                "ram_usage_mb",
                "cpu_usage_percent",
                "timestamp",
            }
            self.assertEqual(set(payload.keys()), expected_keys)

    @staticmethod
    def _tmp_log_path() -> str:
        fd, path = tempfile.mkstemp(prefix="benchmark-", suffix=".jsonl")
        os.close(fd)
        return path


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        benchmark_api.runner = BenchmarkRunner(
            BenchmarkConfig(log_path=str(Path(self.tmpdir.name) / "api_benchmark_logs.jsonl"))
        )
        self.client = TestClient(benchmark_api.app)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_register_model_and_benchmark(self) -> None:
        register_response = self.client.post(
            "/models/register",
            json={
                "name": "tiny-slm:1b",
                "parameter_size": "1b",
                "default_quantization": "q4_k_m",
            },
        )
        self.assertEqual(register_response.status_code, 200)

        benchmark_response = self.client.post(
            "/benchmark",
            json={
                "prompt": "test",
                "model_name": "tiny-slm:1b",
                "backend_name": "mock",
            },
        )
        self.assertEqual(benchmark_response.status_code, 200)
        data = benchmark_response.json()
        self.assertEqual(data["model_name"], "tiny-slm:1b")
        self.assertEqual(data["parameter_size"], "1b")
        self.assertEqual(data["quantization_level"], "q4_k_m")

    def test_backends_endpoint(self) -> None:
        response = self.client.get("/backends")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("mock", data["supported_backends"])
        self.assertIn("ollama", data["supported_backends"])

    def test_model_catalog_endpoint(self) -> None:
        response = self.client.get("/models/catalog")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        names = {item["name"] for item in data["models"]}
        self.assertIn("phi4-mini", names)
        self.assertIn("qwen3:4b", names)
        self.assertIn("gemma3:4b", names)
        self.assertIn("llama4-scout:17b", names)

    def test_telemetry_insight_endpoint(self) -> None:
        response = self.client.post(
            "/insight/telemetry",
            json={
                "events": [
                    {
                        "timestamp": "2026-05-23T10:00:00Z",
                        "category": "process_events",
                        "source": "procmon",
                        "message": "powershell.exe spawned cmd.exe",
                        "attributes": {"parent": "powershell.exe", "child": "cmd.exe"},
                    },
                    {
                        "timestamp": "2026-05-23T10:00:01Z",
                        "category": "network_metadata",
                        "source": "netflow",
                        "message": "outbound connection to 203.0.113.50:443",
                        "attributes": {"dst_ip": "203.0.113.50", "dst_port": 443},
                    },
                ],
                "objective": "Summarize suspicious indicators.",
                "model_name": "phi4-mini",
                "backend_name": "mock",
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["model_name"], "phi4-mini")
        self.assertEqual(data["events_used"], 2)
        self.assertIn("insight_text", data)

    def test_telemetry_compare_endpoint(self) -> None:
        response = self.client.post(
            "/insight/telemetry/compare",
            json={
                "events": [
                    {
                        "timestamp": "2026-05-23T10:00:00Z",
                        "category": "system_logs",
                        "source": "syslog",
                        "message": "service restart detected",
                        "attributes": {"service": "updater"},
                    }
                ],
                "models": ["phi4-mini", "gemma3:4b"],
                "backend_name": "mock",
                "runs_per_model": 2,
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["events_used"], 1)
        self.assertEqual(len(data["results"]), 4)

    def test_telemetry_insight_rejects_invalid_categories(self) -> None:
        response = self.client.post(
            "/insight/telemetry",
            json={
                "events": [
                    {
                        "timestamp": "2026-05-23T10:00:00Z",
                        "category": "unknown_category",
                        "source": "sensor",
                        "message": "ignored",
                        "attributes": {},
                    }
                ],
                "model_name": "phi4-mini",
                "backend_name": "mock",
            },
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
