#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cortexroute.benchmarking.runner import BenchmarkConfig, export_report, run_benchmark


def load_queries_from_fixtures(path: Path) -> list[str]:
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        queries.append(str(obj["query_text"]))
    return queries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmarks/default.json")
    ap.add_argument("--fixtures", default="data/research/fixtures/benchmark-queries.v1.jsonl")
    ap.add_argument("--out", default="docs/experiments/artifacts")
    ap.add_argument("--use-fixtures", action="store_true")
    args = ap.parse_args()
    cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.use_fixtures:
        cfg_data["queries"] = load_queries_from_fixtures(Path(args.fixtures))
        cfg_data["name"] = cfg_data.get("name", "benchmark") + "-fixtures"
        cfg_data["dataset_version"] = "fixture-v1+synthetic-dev"
    config = BenchmarkConfig(**cfg_data)
    report = run_benchmark(config)
    paths = export_report(report, args.out)
    print(
        json.dumps(
            {
                "run_id": report["experiment_id"],
                "paths": paths,
                "strategies": {
                    k: v["success_rate"] for k, v in report["strategy_summaries"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
