"""Routing + execution integration with bounded fallback/retry."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from cortexroute.config.settings import Settings, get_settings
from cortexroute.domain import ConversationMessage, EvidenceSource, ExecutionRequest, MessageRole
from cortexroute.providers.factory import ProviderAdapterFactory
from cortexroute.providers.simulation import SimulationFailure, SimulationProvider
from cortexroute.registry import ModelRegistry, load_model_registry
from cortexroute.routing.engine import RoutingEngine
from cortexroute.routing.rule_based import VERIFIED_LIVE_MODELS
from cortexroute.routing.types import RoutingDecision, RoutingPreference, RoutingStrategy
from cortexroute.storage import SQLiteStore

RETRYABLE_FAILURES = {
    SimulationFailure.TIMEOUT,
    SimulationFailure.RATE_LIMITED,
    SimulationFailure.PROVIDER_ERROR,
}


@dataclass
class ExecutionResult:
    request_id: str
    query: str
    decision: RoutingDecision
    selected_model: str | None
    status: str
    success: bool
    response_text: str | None
    latency_ms: float | None
    estimated_cost_usd: str | None
    usage: dict[str, Any] | None
    timing: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    attempts: list[dict[str, Any]]
    fallback_history: list[dict[str, Any]]
    evidence_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query_length": len(self.query),
            "selected_model": self.selected_model,
            "status": self.status,
            "success": self.success,
            "response_text": self.response_text,
            "latency_ms": self.latency_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
            "usage": self.usage,
            "timing": self.timing,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "attempts": self.attempts,
            "fallback_history": self.fallback_history,
            "evidence_mode": self.evidence_mode,
            "decision": self.decision.model_dump(mode="json"),
        }


class RoutingExecutionService:
    def __init__(
        self,
        registry: ModelRegistry | None = None,
        store: SQLiteStore | None = None,
        engine: RoutingEngine | None = None,
        settings: Settings | None = None,
        provider_factory: ProviderAdapterFactory | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or load_model_registry()
        self.engine = engine or RoutingEngine(registry=self.registry)
        self.store = store
        self.provider_factory = provider_factory or ProviderAdapterFactory(
            self.registry, self.settings
        )

    async def execute(
        self,
        *,
        request_id: str,
        query: str,
        strategy: RoutingStrategy = RoutingStrategy.MULTI_OBJECTIVE,
        preference: RoutingPreference = RoutingPreference.BALANCED,
        fixed_model: str | None = None,
        allowed_models: tuple[str, ...] = VERIFIED_LIVE_MODELS,
        evidence_mode: str = "simulated",
        simulated_failure: SimulationFailure | None = None,
        simulated_failure_plan: tuple[SimulationFailure | None, ...] | None = None,
        max_retries: int = 1,
        max_fallbacks: int = 2,
        deadline_seconds: float = 10.0,
    ) -> ExecutionResult:
        started = time.perf_counter()
        actual_evidence_mode = "live" if self.settings.execution_mode == "live" else evidence_mode
        decision = self.engine.route(
            query,
            strategy=strategy,
            preference=preference,
            fixed_model=fixed_model,
            allowed_models=allowed_models,
            evidence_mode=actual_evidence_mode,
        )
        candidates = [c.model_key for c in decision.candidate_models if c.eligible]
        # keep decision-selected first
        if decision.selected_model and decision.selected_model in candidates:
            candidates.remove(decision.selected_model)
            candidates.insert(0, decision.selected_model)

        attempts: list[dict[str, Any]] = []
        fallback_history: list[dict[str, Any]] = []
        failed: set[str] = set()
        overall_deadline = time.perf_counter() + deadline_seconds
        fallbacks_used = 0

        for idx, model_key in enumerate(candidates):
            if model_key in failed:
                continue
            if idx > 0:
                if fallbacks_used >= max_fallbacks:
                    break
                fallbacks_used += 1
                fallback_history.append(
                    {
                        "from": attempts[-1]["model_key"] if attempts else None,
                        "to": model_key,
                        "reason": attempts[-1].get("error_code")
                        if attempts
                        else "previous_failure",
                    }
                )
            for retry in range(max_retries + 1):
                remaining = overall_deadline - time.perf_counter()
                if remaining <= 0:
                    err: dict[str, Any] = {
                        "attempt": len(attempts) + 1,
                        "model_key": model_key,
                        "retry": retry,
                        "status": "failure",
                        "error_code": "deadline_exceeded",
                        "error_message": "Overall request deadline exceeded",
                        "latency_ms": (time.perf_counter() - started) * 1000,
                    }
                    attempts.append(err)
                    result = ExecutionResult(
                        request_id,
                        query,
                        decision,
                        model_key,
                        "failure",
                        False,
                        None,
                        float(err["latency_ms"]),
                        None,
                        None,
                        None,
                        "deadline_exceeded",
                        str(err["error_message"]),
                        attempts,
                        fallback_history,
                        evidence_mode,
                    )
                    self._persist(result)
                    return result
                try:
                    model = self.registry.get_model(model_key)
                    planned_failure = simulated_failure
                    if simulated_failure_plan is not None and len(attempts) < len(
                        simulated_failure_plan
                    ):
                        planned_failure = simulated_failure_plan[len(attempts)]
                    mode = self.settings.execution_mode
                    if mode == "live":
                        provider = self.provider_factory.create_for_model(model_key)
                        req = ExecutionRequest(
                            request_id=request_id,
                            model_key=model_key,
                            messages=(ConversationMessage(role=MessageRole.USER, content=query),),
                            max_output_tokens=min(256, self.settings.max_output_tokens or 256),
                            evidence_source=EvidenceSource.LIVE_API,
                        )
                        try:
                            resp = await asyncio.wait_for(
                                provider.execute(req, model), timeout=min(remaining, 120.0)
                            )
                        finally:
                            await provider.aclose()
                    else:
                        provider = SimulationProvider(
                            model=model,
                            seed=42,
                            synthetic_price_per_1k_usd=Decimal("0.000001"),
                            failure_scenario=planned_failure,
                        )
                        req = ExecutionRequest(
                            request_id=request_id,
                            model_key=model_key,
                            messages=(ConversationMessage(role=MessageRole.USER, content=query),),
                            max_output_tokens=128,
                            evidence_source=EvidenceSource.SIMULATED,
                        )
                        resp = await asyncio.wait_for(
                            provider.execute(req, model), timeout=min(remaining, 5.0)
                        )
                    latency_ms = (time.perf_counter() - started) * 1000
                    attempt = {
                        "attempt": len(attempts) + 1,
                        "model_key": model_key,
                        "provider": model.provider.value,
                        "retry": retry,
                        "status": "success",
                        "latency_ms": latency_ms,
                        "evidence_source": resp.evidence_source.value,
                    }
                    attempts.append(attempt)
                    result = ExecutionResult(
                        request_id=request_id,
                        query=query,
                        decision=decision,
                        selected_model=model_key,
                        status="success",
                        success=True,
                        response_text=resp.text,
                        latency_ms=latency_ms,
                        estimated_cost_usd=str(resp.synthetic_cost.amount)
                        if resp.synthetic_cost
                        else ("not_applicable" if mode == "live" else None),
                        usage=resp.usage.model_dump(mode="json"),
                        timing=resp.timing.model_dump(mode="json"),
                        error_code=None,
                        error_message=None,
                        attempts=attempts,
                        fallback_history=fallback_history,
                        evidence_mode=("live" if mode == "live" else evidence_mode),
                    )
                    self._persist(result)
                    return result
                except Exception as exc:  # noqa: BLE001
                    latency_ms = (time.perf_counter() - started) * 1000
                    # map simulated failures
                    code = "execution_error"
                    if isinstance(exc, asyncio.TimeoutError):
                        code = "timeout"
                    elif "ProviderInvocationError" in type(exc).__name__:
                        # SimulationProvider raises ProviderInvocationError with .error.code
                        err_obj = getattr(exc, "error", None)
                        code = getattr(getattr(err_obj, "code", None), "value", "provider_error")
                    attempt = {
                        "attempt": len(attempts) + 1,
                        "model_key": model_key,
                        "retry": retry,
                        "status": "failure",
                        "error_code": code,
                        "error_message": type(exc).__name__,
                        "latency_ms": latency_ms,
                    }
                    attempts.append(attempt)
                    failed.add(model_key) if code not in {
                        "timeout",
                        "rate_limiting",
                        "unknown_provider_error",
                    } else None
                    # retryable?
                    retryable = code in {"timeout", "rate_limiting", "unknown_provider_error"}
                    if (
                        retryable
                        and retry < max_retries
                        and (overall_deadline - time.perf_counter()) > 0
                    ):
                        continue
                    failed.add(model_key)
                    break

        # all failed
        last: dict[str, Any] = attempts[-1] if attempts else {}
        result = ExecutionResult(
            request_id=request_id,
            query=query,
            decision=decision,
            selected_model=last.get("model_key"),
            status="failure",
            success=False,
            response_text=None,
            latency_ms=(time.perf_counter() - started) * 1000,
            estimated_cost_usd=None,
            usage=None,
            timing=None,
            error_code=str(last.get("error_code", "no_eligible_model"))
            if last.get("error_code") is not None
            else "no_eligible_model",
            error_message=str(
                last.get("error_message", "No eligible model could execute the request")
            )
            if last.get("error_message") is not None
            else "No eligible model could execute the request",
            attempts=attempts,
            fallback_history=fallback_history,
            evidence_mode=("live" if self.settings.execution_mode == "live" else evidence_mode),
        )
        self._persist(result)
        return result

    def _persist(self, result: ExecutionResult) -> None:
        if self.store is None:
            return
        try:
            self.store.record_request(
                {
                    "request_id": result.request_id,
                    "created_at_utc": datetime.now(UTC).isoformat(),
                    "query_length": len(result.query),
                    "routing_strategy": result.decision.routing_strategy.value,
                    "routing_preference": result.decision.preference.value,
                    "selected_model": result.selected_model,
                    "selected_provider": None,
                    "execution_mode": result.evidence_mode,
                    "evidence_source": result.evidence_mode,
                    "status": result.status,
                    "success": result.success,
                    "latency_ms": result.latency_ms,
                    "estimated_cost_usd": result.estimated_cost_usd,
                    "input_tokens": (result.usage or {}).get("input_tokens")
                    if result.usage
                    else None,
                    "output_tokens": (result.usage or {}).get("output_tokens")
                    if result.usage
                    else None,
                    "error_code": result.error_code,
                    "fallback_count": len(result.fallback_history),
                    "feature_summary": result.decision.feature_summary,
                    "decision_summary": {
                        "selected_model": result.decision.selected_model,
                        "strategy": result.decision.routing_strategy.value,
                        "explanation": result.decision.selection_explanation,
                    },
                    "attempts": result.attempts,
                }
            )
        except Exception:  # noqa: BLE001
            return
