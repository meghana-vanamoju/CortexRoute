"""API v1 routes (simulation-only)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from cortexroute.api.context import get_request_id
from cortexroute.providers.simulation import SimulationFailure
from cortexroute.registry import load_model_registry
from cortexroute.routing.types import RoutingPreference, RoutingStrategy

router = APIRouter()


class RouteRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    strategy: RoutingStrategy = RoutingStrategy.MULTI_OBJECTIVE
    preference: RoutingPreference = RoutingPreference.BALANCED
    fixed_model: str | None = None


class ExecuteRequest(RouteRequest):
    simulated_failure: str | None = None


@router.get("/models")
async def list_models() -> dict[str, Any]:
    reg = load_model_registry()
    models = []
    for m in reg.models:
        models.append(
            {
                "model_key": m.model_key,
                "provider": m.provider.value,
                "provider_model_id": m.provider_model_id,
                "capabilities": m.capabilities.model_dump(mode="json"),
                "evidence": m.evidence.model_dump(mode="json"),
                "pricing_snapshot_id": m.pricing_snapshot_id,
                "verification_status": (
                    "inference_verified"
                    if m.model_key in {"ollama/llama3.2:latest", "groq/openai/gpt-oss-20b"}
                    else "mock_or_catalog_verified"
                ),
            }
        )
    return {"models": models, "count": len(models)}


@router.post("/route")
async def route_query(req: RouteRequest, request: Request) -> dict[str, Any]:
    engine = request.app.state.routing_engine
    decision = engine.route(
        req.query, strategy=req.strategy, preference=req.preference, fixed_model=req.fixed_model
    )
    return {"decision": decision.model_dump(mode="json")}


@router.post("/execute")
async def execute_query(req: ExecuteRequest, request: Request) -> dict[str, Any]:
    svc = request.app.state.execution_service
    request_id = get_request_id() or request.headers.get("x-request-id") or "req-unknown"
    failure = None
    if req.simulated_failure:
        try:
            failure = SimulationFailure(req.simulated_failure)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid_simulated_failure") from exc
    result = await svc.execute(
        request_id=request_id,
        query=req.query,
        strategy=req.strategy,
        preference=req.preference,
        fixed_model=req.fixed_model,
        simulated_failure=failure,
    )
    return {"result": result.to_dict()}


@router.get("/history")
async def history(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    model: str | None = None,
    strategy: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        request.app.state.store.list_history(
            limit=limit, offset=offset, model=model, strategy=strategy, status=status
        ),
    )


@router.get("/history/{request_id}")
async def history_detail(request_id: str, request: Request) -> dict[str, Any]:
    item = request.app.state.store.get_request(request_id)
    if not item:
        raise HTTPException(status_code=404, detail="request_not_found")
    return {"item": item}


@router.get("/analytics/summary")
async def analytics_summary(request: Request) -> dict[str, Any]:
    return cast(dict[str, Any], request.app.state.store.analytics_summary())


@router.get("/analytics/models")
async def analytics_models(request: Request) -> dict[str, Any]:
    return {"items": request.app.state.store.analytics_models()}


@router.get("/analytics/strategies")
async def analytics_strategies(request: Request) -> dict[str, Any]:
    return {"items": request.app.state.store.analytics_strategies()}


class BenchmarkRequest(BaseModel):
    queries: list[str] = Field(
        default_factory=lambda: [
            "What is 2+2?",
            "Write a Python function to reverse a string",
            "Compare REST and GraphQL",
        ],
        min_length=1,
        max_length=10,
    )
    preference: RoutingPreference = RoutingPreference.BALANCED


@router.post("/benchmarks/run")
async def run_benchmark(req: BenchmarkRequest, request: Request) -> dict[str, Any]:
    svc = request.app.state.execution_service
    store = request.app.state.store
    entries = [
        (RoutingStrategy.FIXED, "ollama/qwen2.5:0.5b", "fixed_local_small"),
        (RoutingStrategy.FIXED, "ollama/qwen2.5:1.5b", "fixed_local_large"),
        (RoutingStrategy.RULE_BASED, None, "rule_based"),
        (RoutingStrategy.ML, None, "ml"),
        (RoutingStrategy.MULTI_OBJECTIVE, None, "multi_objective"),
        (RoutingStrategy.ADAPTIVE, None, "adaptive"),
    ]
    summary: dict[str, Any] = {
        "strategies": {},
        "evidence_mode": "simulated",
        "note": "Synthetic/simulated benchmark only; no quality measurements fabricated.",
    }
    for strat, fixed_model, display_name in entries:
        rows = []
        for i, q in enumerate(req.queries[:10]):
            r = await svc.execute(
                request_id=f"b-{int(time.time())}-{display_name[:6]}-{i}",
                query=q,
                strategy=strat,
                preference=req.preference,
                fixed_model=fixed_model,
            )
            rows.append(
                {
                    "success": r.success,
                    "latency_ms": r.latency_ms,
                    "estimated_cost_usd": r.estimated_cost_usd,
                    "fallback_count": len(r.fallback_history),
                }
            )
        total = len(rows)
        succ = sum(1 for r in rows if r["success"])
        avg_lat = sum((r["latency_ms"] or 0) for r in rows) / total if total else 0
        avg_cost = sum(float(r["estimated_cost_usd"] or 0) for r in rows) / total if total else 0
        summary["strategies"][display_name] = {
            "total": total,
            "success_rate": succ / total if total else 0,
            "avg_latency_ms": avg_lat,
            "avg_estimated_cost_usd": avg_cost,
            "fallback_count": sum(r["fallback_count"] for r in rows),
            "fixed_model": fixed_model,
        }
    run_id = f"bench-{int(time.time())}"
    store.save_benchmark(run_id, len(req.queries[:10]), summary)
    return {"run_id": run_id, "summary": summary}


@router.get("/benchmarks/results")
async def benchmark_results(
    request: Request, limit: int = Query(20, ge=1, le=100)
) -> dict[str, Any]:
    return {"items": request.app.state.store.list_benchmarks(limit=limit)}


@router.get("/benchmarks/artifacts")
async def benchmark_artifacts() -> dict[str, Any]:
    art = Path("docs/experiments/artifacts")
    if not art.exists():
        return {"items": []}
    items = []
    for p in sorted(art.glob("*.json"), reverse=True)[:20]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        items.append(
            {
                "run_id": data.get("experiment_id") or p.stem,
                "file": p.name,
                "benchmark_name": data.get("benchmark_name"),
                "started_at_utc": data.get("started_at_utc"),
                "sample_size": data.get("sample_size"),
                "evidence_mode": data.get("evidence_mode"),
            }
        )
    return {"items": items}


@router.get("/benchmarks/artifacts/{file_name}")
async def benchmark_artifact_download(file_name: str) -> dict[str, Any]:
    if (
        "/" in file_name
        or "\\" in file_name
        or ".." in file_name
        or not file_name.endswith(".json")
    ):
        raise HTTPException(status_code=400, detail="invalid_file_name")
    p = Path("docs/experiments/artifacts") / file_name
    if not p.exists():
        raise HTTPException(status_code=404, detail="artifact_not_found")
    return cast(dict[str, Any], json.loads(p.read_text(encoding="utf-8")))


@router.get("/ml/status")
async def ml_status(request: Request) -> dict[str, Any]:
    engine = request.app.state.routing_engine
    info = engine.ml_info
    return {
        "algorithm": info.algorithm,
        "trained": info.trained,
        "development_only": info.development_only,
        "evidence_mode": info.evidence_mode,
        "training_samples": info.training_samples,
        "validation_samples": info.validation_samples,
        "test_samples": info.test_samples,
        "evaluation": info.eval_result.__dict__,
        "labels": list(info.labels),
        "note": "Synthetic development-only model. Not empirical routing accuracy. Split is stratified random, not group-aware by query group IDs.",  # noqa: E501
    }
