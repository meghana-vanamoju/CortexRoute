"""Internal, simulation-only execution manager.

The manager exposes no HTTP endpoint. It resolves one explicit model key,
applies value-free request and output gates, invokes the selected adapter
exactly once, and emits allowlisted in-memory telemetry. Retries, cross-model
fallbacks, and live/offline execution are deliberately absent.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from itertools import count
from typing import Protocol

from cortexroute.config.settings import Settings
from cortexroute.domain import (
    EvidenceSource,
    ExecutionOutcome,
    ExecutionRequest,
    FailureCode,
    ModelSpec,
    NormalizedError,
    PolicyRejectionError,
    ProviderName,
    ProviderTiming,
    TokenUsage,
)
from cortexroute.execution.policy import (
    CostLimitViolation,
    validate_request_policy,
    validate_response_policy,
)
from cortexroute.providers.base import ProviderAdapter
from cortexroute.providers.errors import (
    ProviderInvocationError,
    build_error,
    sanitize_exception_code,
)
from cortexroute.providers.factory import ProviderAdapterFactory
from cortexroute.registry import ModelRegistry
from cortexroute.telemetry import ExecutionStatus, InMemoryTelemetrySink, TelemetryRecord, utc_now


class TelemetrySink(Protocol):
    """Minimum telemetry interface required by the execution manager."""

    def emit(self, record: TelemetryRecord) -> bool:
        """Accept a sanitized record or return False without raising."""


class ExecutionManager:
    """Execute one simulation request under bounded concurrency and timeout."""

    def __init__(
        self,
        registry: ModelRegistry,
        settings: Settings,
        *,
        factory: ProviderAdapterFactory | None = None,
        telemetry: TelemetrySink | None = None,
    ) -> None:
        self._registry = registry
        self._settings = settings
        self._factory = factory or ProviderAdapterFactory(registry, settings)
        self._telemetry = telemetry or InMemoryTelemetrySink()
        self._ids = count(1)
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    async def execute(self, request: ExecutionRequest) -> ExecutionOutcome:
        """Return a normalized outcome without exposing prompts or raw payloads."""

        started_ns = time.perf_counter_ns()
        model: ModelSpec | None = None
        adapter: ProviderAdapter | None = None
        outcome: ExecutionOutcome

        try:
            model = self._registry.get_model(request.model_key)
            policy = validate_request_policy(request, model, self._settings)
            adapter = self._factory.create_for_model(request.model_key)
            if adapter.provider_name != ProviderName.SIMULATION.value:
                raise PolicyRejectionError.single("adapter_provider", "not_simulated")

            health = adapter.health()
            if (
                not health.configured
                or not health.invocation_allowed
                or health.evidence_source is not EvidenceSource.SIMULATED
            ):
                raise PolicyRejectionError.single("adapter_health", "not_simulated")

            async with self._semaphore_for_current_loop():
                response = await asyncio.wait_for(
                    adapter.execute(request, model),
                    timeout=self._settings.request_timeout_seconds,
                )

            validate_response_policy(response, request, model, self._settings, policy)
            outcome = ExecutionOutcome(
                request_id=request.request_id,
                status="success",
                response=response,
                provider=model.provider,
                model_key=request.model_key,
            )
        except asyncio.CancelledError:
            error = build_error(FailureCode.CANCELLATION, evidence_source=EvidenceSource.SIMULATED)
            outcome = self._failure_outcome(request, model, error)
        except ProviderInvocationError as exc:
            outcome = self._failure_outcome(request, model, exc.error)
        except TimeoutError:
            error = build_error(FailureCode.TIMEOUT, evidence_source=EvidenceSource.SIMULATED)
            outcome = self._failure_outcome(request, model, error)
        except CostLimitViolation:
            error = build_error(
                FailureCode.COST_LIMIT_REJECTION, evidence_source=EvidenceSource.SIMULATED
            )
            outcome = self._failure_outcome(request, model, error)
        except Exception as exc:  # noqa: BLE001 - all failures become sanitized outcomes
            error = build_error(
                sanitize_exception_code(exc), evidence_source=EvidenceSource.SIMULATED
            )
            outcome = self._failure_outcome(request, model, error)
        finally:
            if adapter is not None:
                try:
                    await asyncio.shield(adapter.aclose())
                except (Exception, asyncio.CancelledError):  # noqa: BLE001 - cleanup never masks outcome
                    pass

        self._emit_telemetry(request, model, outcome, started_ns)
        return outcome

    def _semaphore_for_current_loop(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._settings.max_concurrent_requests)
            self._semaphore_loop = loop
        return self._semaphore

    @staticmethod
    def _failure_outcome(
        request: ExecutionRequest, model: ModelSpec | None, error: NormalizedError
    ) -> ExecutionOutcome:
        return ExecutionOutcome(
            request_id=request.request_id,
            status="failure",
            error=error,
            provider=model.provider if model is not None else ProviderName.SIMULATION,
            model_key=request.model_key,
        )

    def _emit_telemetry(
        self,
        request: ExecutionRequest,
        model: ModelSpec | None,
        outcome: ExecutionOutcome,
        started_ns: int,
    ) -> None:
        """Emit allowlisted metadata; telemetry must never alter an outcome."""

        try:
            sequence = next(self._ids)
            elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
            response = outcome.response
            error = outcome.error
            identity = response.identity if response is not None else None
            usage = response.usage if response is not None else TokenUsage()
            timing = (
                response.timing
                if response is not None
                else ProviderTiming(software_duration_ms=elapsed_ms)
            )
            self._telemetry.emit(
                TelemetryRecord(
                    telemetry_id=_stable_identifier("telemetry", request.request_id, sequence),
                    request_id=request.request_id,
                    execution_id=_stable_identifier("execution", request.request_id, sequence),
                    run_id=self._settings.benchmark_run_id,
                    provider=model.provider if model is not None else ProviderName.SIMULATION,
                    model_key=request.model_key,
                    requested_model_id=(
                        model.provider_model_id if model is not None else request.model_key
                    ),
                    served_model_id=identity.served_model_id if identity is not None else None,
                    resolved_model_revision=(
                        identity.resolved_model_revision if identity is not None else None
                    ),
                    # Simulation request IDs are derived from prompt content and are
                    # intentionally omitted from telemetry.
                    provider_request_id=None,
                    attempt=1,
                    status=_status_for(outcome),
                    failure_code=error.code if error is not None else None,
                    retryability=error.retryability if error is not None else None,
                    finish_reason=response.finish_reason if response is not None else None,
                    usage=usage,
                    timing=timing,
                    cost=response.synthetic_cost if response is not None else None,
                    routing_metadata=response.routing_metadata if response is not None else None,
                    registry_version=self._registry.registry_version,
                    provider_metadata_version=self._registry.provider_metadata_version,
                    pricing_snapshot_id=model.pricing_snapshot_id if model is not None else None,
                    evidence_source=(
                        response.evidence_source
                        if response is not None
                        else error.evidence_source
                        if error is not None
                        else EvidenceSource.UNKNOWN
                    ),
                    timestamp_utc=utc_now(),
                )
            )
        except Exception:  # noqa: BLE001 - telemetry never masks outcome
            return None


def _status_for(outcome: ExecutionOutcome) -> ExecutionStatus:
    return ExecutionStatus.SUCCESS if outcome.response is not None else ExecutionStatus.FAILURE


def _stable_identifier(kind: str, request_id: str, sequence: int) -> str:
    payload = f"{kind}:{request_id}:{sequence}".encode()
    return f"{kind}-{hashlib.sha256(payload).hexdigest()[:24]}"


__all__ = ["ExecutionManager", "TelemetrySink"]
