# ruff: noqa: E501
"""Simulation-only benchmark runner."""

from __future__ import annotations

import asyncio
import csv
import json
import math
import statistics
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cortexroute.execution.service import RoutingExecutionService
from cortexroute.routing.types import RoutingPreference, RoutingStrategy


# Benchmark entries: (strategy, fixed_model, display_name)
def _benchmark_entries(config: BenchmarkConfig) -> list[tuple[RoutingStrategy, str | None, str]]:
    fixed_models = config.fixed_models if config.fixed_models else [config.fixed_model]
    entries: list[tuple[RoutingStrategy, str | None, str]] = []
    for fm in fixed_models:
        # Use a short label for the fixed model
        label = "fixed_local" if "llama" in fm.lower() else "fixed_cloud"
        entries.append((RoutingStrategy.FIXED, fm, label))
    entries.append((RoutingStrategy.RULE_BASED, None, "rule_based"))
    entries.append((RoutingStrategy.ML, None, "ml"))
    entries.append((RoutingStrategy.MULTI_OBJECTIVE, None, "multi_objective"))
    return entries


@dataclass
class BenchmarkConfig:
    name: str
    queries: list[str]
    preference: str = "balanced"
    seed: int = 42
    fixed_model: str = "ollama/llama3.2:latest"
    fixed_models: list[str] | None = None
    max_retries: int = 1
    max_fallbacks: int = 2
    deadline_seconds: float = 10.0
    evidence_mode: str = "simulated"
    dataset_version: str = "synthetic-dev-v1"


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _p95(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * 0.95
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"avg": None, "median": None, "p95": None}
    return {
        "avg": float(statistics.mean(vals)),
        "median": float(statistics.median(vals)),
        "p95": _p95(vals),
    }


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    return asyncio.run(run_benchmark_async(config))


async def run_benchmark_async(config: BenchmarkConfig) -> dict[str, Any]:
    svc = RoutingExecutionService()
    pref = RoutingPreference(config.preference)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in config.name)[:20]
    run_id = f"b-{ts}-{safe_name}"
    started = datetime.now(UTC)
    per_query: list[dict[str, Any]] = []
    entries = _benchmark_entries(config)
    by_strategy: dict[str, list[dict[str, Any]]] = {e[2]: [] for e in entries}

    for i, q in enumerate(config.queries):
        for strat, fixed_model, display_name in entries:
            req_id = f"{run_id[:36]}-{display_name[:6]}-{i}"
            res = await svc.execute(
                request_id=req_id,
                query=q,
                strategy=strat,
                preference=pref,
                fixed_model=fixed_model,
                evidence_mode=config.evidence_mode,
                max_retries=config.max_retries,
                max_fallbacks=config.max_fallbacks,
                deadline_seconds=config.deadline_seconds,
            )
            sim_lat = (res.timing or {}).get("synthetic_provider_latency_ms")
            software_ms = (
                (res.latency_ms - sim_lat)
                if (res.latency_ms is not None and isinstance(sim_lat, (int, float)))
                else None
            )
            row = {
                "query_index": i,
                "query_length": len(q),
                "strategy": display_name,
                "routing_strategy": strat.value,
                "fixed_model": fixed_model,
                "selected_model": res.selected_model,
                "success": res.success,
                "status": res.status,
                "latency_ms": res.latency_ms,
                "simulated_provider_latency_ms": sim_lat,
                "software_execution_ms": software_ms,
                "estimated_cost_usd": res.estimated_cost_usd,
                "input_tokens": (res.usage or {}).get("input_tokens"),
                "output_tokens": (res.usage or {}).get("output_tokens"),
                "total_tokens": (res.usage or {}).get("total_tokens"),
                "fallback_count": len(res.fallback_history),
                "error_code": res.error_code,
                "error_message": res.error_message,
                "evidence_mode": res.evidence_mode,
            }
            per_query.append(row)
            by_strategy[display_name].append(row)

    strategy_summaries: dict[str, dict[str, Any]] = {}
    for strat_name, rows in by_strategy.items():
        lats = [float(r["latency_ms"]) for r in rows if r["latency_ms"] is not None]
        costs = [
            float(r["estimated_cost_usd"]) for r in rows if r["estimated_cost_usd"] is not None
        ]
        tokens = [int(r["total_tokens"]) for r in rows if r["total_tokens"] is not None]
        total = len(rows)
        succ = sum(1 for r in rows if r["success"])
        model_dist: dict[str, int] = {}
        for r in rows:
            k = r["selected_model"] or "none"
            model_dist[k] = model_dist.get(k, 0) + 1
        strategy_summaries[strat_name] = {
            "total": total,
            "success_count": succ,
            "failure_count": total - succ,
            "success_rate": (succ / total) if total else 0.0,
            "fallback_count": sum(int(r["fallback_count"]) for r in rows),
            "latency_ms": _stats(lats),
            "estimated_cost_usd": {
                **_stats(costs),
                "total": float(sum(costs)) if costs else None,
            },
            "token_usage": {
                **_stats([float(t) for t in tokens]),
                "total": int(sum(tokens)) if tokens else None,
            },
            "model_selection_distribution": model_dist,
            "evidence_mode": config.evidence_mode,
        }

    # relative deltas vs fixed baseline
    baseline: dict[str, Any] = strategy_summaries.get("fixed_local", {})
    base_lat = (
        (baseline.get("latency_ms") or {}).get("avg")
        if isinstance(baseline.get("latency_ms"), dict)
        else None
    )
    base_cost = (
        (baseline.get("estimated_cost_usd") or {}).get("avg")
        if isinstance(baseline.get("estimated_cost_usd"), dict)
        else None
    )
    for _strat, s in strategy_summaries.items():
        lat_d = s.get("latency_ms")
        lat = lat_d.get("avg") if isinstance(lat_d, dict) else None
        cost_d = s.get("estimated_cost_usd")
        cost = cost_d.get("avg") if isinstance(cost_d, dict) else None
        s["relative_vs_fixed_baseline"] = {
            "latency_avg_delta_ms": (lat - base_lat)
            if lat is not None and base_lat is not None
            else None,
            "cost_avg_delta_usd": (cost - base_cost)
            if cost is not None and base_cost is not None
            else None,
            "note": "Simulated metrics only; not real-world cost savings or inference acceleration.",
        }

    ended = datetime.now(UTC)
    report = {
        "experiment_id": run_id,
        "benchmark_name": config.name,
        "dataset_version": config.dataset_version,
        "dataset_provenance": "synthetic_development_fixtures_and_simulated_execution",
        "evidence_mode": config.evidence_mode,
        "git_revision": _git_rev(),
        "random_seed": config.seed,
        "sample_size": len(config.queries),
        "config": asdict(config),
        "measurement_units": {
            "latency": "ms (simulated provider latency + local software overhead; separated in per-query where available)",
            "cost": "USD (estimated/synthetic only)",
            "tokens": "tokens",
        },
        "started_at_utc": started.isoformat(),
        "ended_at_utc": ended.isoformat(),
        "duration_seconds": (ended - started).total_seconds(),
        "strategy_summaries": strategy_summaries,
        "per_query_observations": per_query,
        "limitations": [
            "Simulation-only; no real provider requests or real inference latency.",
            "Synthetic/estimated costs; unknown costs are not converted to zero.",
            "No response quality scoring fabricated.",
            "Training samples are not independent held-out evaluation data.",
            "Stage 4B empirical research pending.",
        ],
    }
    return report


def export_report(report: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = report["experiment_id"]
    json_path = out / f"{run_id}.json"
    csv_path = out / f"{run_id}.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = report.get("per_query_observations", [])
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path)}
