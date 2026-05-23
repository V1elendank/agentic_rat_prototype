from __future__ import annotations

import argparse
import json

from benchmark_framework import BenchmarkConfig, BenchmarkRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single SLM benchmark inference.")
    parser.add_argument("prompt", help="Prompt used for inference")
    parser.add_argument("--model", dest="model_name", default=None)
    parser.add_argument("--backend", dest="backend_name", default=None)
    parser.add_argument("--quantization", dest="quantization", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BenchmarkConfig.from_env()
    runner = BenchmarkRunner(config=config)
    result = runner.run(
        prompt=args.prompt,
        model_name=args.model_name,
        backend_name=args.backend_name,
        quantization=args.quantization,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
