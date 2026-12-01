"""Controlled, one-shot verification runner.

The runner is intentionally separate from the simulation-only
``ExecutionManager``. It can execute only after invocation-scoped authorization
has been granted and performs exactly one provider invocation.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import subprocess
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any, Protocol

from cortexroute.domain import (
    ConversationMessage,
    CostEstimate,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    MessageRole,
    ModelSpec,
    NormalizedError,
    NormalizedResponse,
    PolicyRejectionError,
    ProviderName,
    TokenUsage,
)
from cortexroute.domain.errors import DomainError
from cortexroute.providers.base import ProviderAdapter
from cortexroute.providers.errors import (
    ProviderInvocationError,
    build_error,
    sanitize_exception_code,
)
from cortexroute.registry import ModelRegistry
from cortexroute.verification.policy import (
    VerificationLockError,
    VerificationMode,
    VerificationPolicy,
)
from cortexroute.verification.records import (
    EvidenceClassification,
    ExecutionAuthorization,
    OllamaModelInspection,
    ResourceFailureMeasurements,
    ResourceSnapshot,
    VerificationRecord,
    utc_now,
)

_SYNTHETIC_PROMPT = "Reply with exactly: OK"

# Request-context metadata for the cloud path. The Groq adapter never transmits
# this value; it only satisfies the ExecutionRequest schema (upper bound 131072).
CLOUD_CONTEXT_TOKENS = 131072

# Conservative upper bound on billable input tokens for the cloud path: the
# prompt is bounded by max_input_characters (1 char <= 1 token is a
# conservative over-estimate for ASCII) plus a fixed overhead covering message
# framing, role markers and provider-side normalization.
CLOUD_INPUT_TOKEN_OVERHEAD = 64


def _authorization_label(policy: VerificationPolicy) -> ExecutionAuthorization:
    """Record label for how (or whether) this invocation was authorized."""

    if policy.executes:
        if policy.mode is VerificationMode.CLOUD:
            return "cloud_authorized"
        return "local_authorized"
    if policy.mode is VerificationMode.SIMULATION:
        return "simulation"
    if policy.dry_run or policy.mode is VerificationMode.DRY_RUN:
        return "dry_run"
    return "not_authorized"


def _cost_basis(text: str) -> str:
    """CostEstimate.basis is schema-capped at 120 characters."""

    return text if len(text) <= 120 else text[:117] + "..."


def _cost_amount(value: Decimal) -> Decimal:
    """CostEstimate.amount is schema-capped at six decimal places (rounded up)."""

    return value.quantize(Decimal("0.000001"), rounding=ROUND_CEILING)


def _cost_evidence_source(cost: CostEstimate | None) -> EvidenceSource | None:
    if cost is None:
        return None
    if cost.source == "estimated":
        return EvidenceSource.ESTIMATED
    if cost.source == "provider-reported":
        return EvidenceSource.PROVIDER_REPORTED
    if cost.source == "synthetic":
        return EvidenceSource.SIMULATED
    return EvidenceSource.UNKNOWN


class ResourcePressureError(PolicyRejectionError):
    """Resource preflight or monitoring failed closed."""


class ResourceMonitor(Protocol):
    def sample(self) -> ResourceSnapshot: ...

    async def monitor(self, baseline: ResourceSnapshot, stop_event: asyncio.Event) -> None: ...


class LinuxProcResourceMonitor:
    """Read-only Linux memory monitor using ``MemAvailable``."""

    def __init__(self, policy: Any, meminfo_path: Path = Path("/proc/meminfo")) -> None:
        self._policy = policy
        self._meminfo_path = meminfo_path
        self._baseline_sample: ResourceSnapshot | None = None
        self._last_sample: ResourceSnapshot | None = None
        self._minimum_available_ram_bytes: int | None = None
        self._maximum_swap_growth_bytes: int = 0
        self._triggering_reason: str | None = None

    @property
    def baseline_sample(self) -> ResourceSnapshot | None:
        return self._baseline_sample

    @property
    def last_sample(self) -> ResourceSnapshot | None:
        return self._last_sample

    @property
    def minimum_available_ram_bytes(self) -> int | None:
        return self._minimum_available_ram_bytes

    @property
    def maximum_swap_growth_bytes(self) -> int:
        return self._maximum_swap_growth_bytes

    @property
    def triggering_reason(self) -> str | None:
        return self._triggering_reason

    def sample(self) -> ResourceSnapshot:
        values = self._read_meminfo()
        available = values.get("MemAvailable")
        total = values.get("MemTotal")
        swap_total = values.get("SwapTotal", 0)
        swap_free = values.get("SwapFree", 0)
        if available is None or total is None:
            raise ResourcePressureError.single("resources", "unavailable")
        sample = ResourceSnapshot(
            timestamp_utc=utc_now(),
            available_ram_bytes=available,
            swap_total_bytes=swap_total,
            swap_used_bytes=max(0, swap_total - swap_free),
        )
        if self._baseline_sample is None:
            self._baseline_sample = sample
        self._last_sample = sample
        if (
            self._minimum_available_ram_bytes is None
            or available < self._minimum_available_ram_bytes
        ):
            self._minimum_available_ram_bytes = available
        growth = sample.swap_used_bytes - self._baseline_sample.swap_used_bytes
        if growth > self._maximum_swap_growth_bytes:
            self._maximum_swap_growth_bytes = growth
        return sample

    async def monitor(self, baseline: ResourceSnapshot, stop_event: asyncio.Event) -> None:
        self._baseline_sample = baseline
        self._last_sample = baseline
        if self._minimum_available_ram_bytes is None:
            self._minimum_available_ram_bytes = baseline.available_ram_bytes
        while not stop_event.is_set():
            try:
                sample = self.sample()
            except ResourcePressureError:
                raise
            except Exception as exc:
                self._triggering_reason = "resource_monitor_unavailable"
                raise ResourcePressureError.single("resources", "unavailable") from exc
            if sample.available_ram_bytes < self._policy.min_available_ram_bytes:
                self._triggering_reason = "insufficient_available_memory"
                self._last_sample = sample
                raise ResourcePressureError.single("resources", "memory_pressure")
            if (
                sample.swap_used_bytes - baseline.swap_used_bytes
                > self._policy.max_swap_growth_bytes
            ):
                self._triggering_reason = "excessive_swap_growth"
                self._last_sample = sample
                raise ResourcePressureError.single("resources", "swap_growth")
            await asyncio.sleep(0.25)

    def _read_meminfo(self) -> dict[str, int]:
        try:
            text = self._meminfo_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ResourcePressureError.single("resources", "unavailable") from exc
        values: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    values[parts[0][:-1]] = int(parts[1]) * 1024
                except ValueError:
                    continue
        return values


class FileProcessLock:
    """Best-effort OS-level lock for concurrent harness processes."""

    def __init__(self, path: Path = Path("/tmp/opencode/cortexroute-verification.lock")) -> None:
        self._path = path

    @contextmanager
    def acquire(self) -> Any:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as exc:
            os.close(fd)
            raise VerificationLockError.single("process_lock", "busy") from exc
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    record: VerificationRecord
    invoked: bool


class VerificationRunner:
    """Run one explicitly authorized, bounded verification attempt."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        adapter_builder: Callable[[ModelSpec], ProviderAdapter] | None = None,
        model_inspector: Callable[[ModelSpec], Any] | None = None,
        resource_monitor_factory: Callable[[Any], ResourceMonitor] | None = None,
        process_lock: Any | None = None,
        git_info: Callable[[], tuple[str | None, bool | None]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._registry = registry
        self._adapter_builder = adapter_builder
        self._model_inspector = model_inspector
        self._resource_monitor_factory = resource_monitor_factory
        self._process_lock = process_lock
        self._git_info = git_info or _git_info
        self._clock = clock

    async def run(self, policy: VerificationPolicy) -> VerificationOutcome:
        try:
            policy.validate()
        except PolicyRejectionError as exc:
            return self._failure(
                policy,
                exc,
                invoked=False,
                samples=(),
                diagnostic_reason=self._policy_diagnostic_reason(exc),
            )

        if not policy.executes:
            return self._not_executed(policy)

        if self._adapter_builder is None:
            error = PolicyRejectionError.single("verification_dependencies", "required")
            return self._failure(
                policy,
                error,
                invoked=False,
                samples=(),
                diagnostic_reason="verification_dependencies_missing",
            )
        if policy.mode is VerificationMode.LOCAL and self._model_inspector is None:
            error = PolicyRejectionError.single("verification_dependencies", "required")
            return self._failure(
                policy,
                error,
                invoked=False,
                samples=(),
                diagnostic_reason="verification_dependencies_missing",
            )

        lock = self._process_lock if self._process_lock is not None else FileProcessLock()
        try:
            with lock.acquire():
                return await self._execute_authorized(policy)
        except VerificationLockError as exc:
            return self._failure(
                policy,
                exc,
                invoked=False,
                samples=(),
                diagnostic_reason="verification_lock_busy",
            )

    async def _execute_authorized(self, policy: VerificationPolicy) -> VerificationOutcome:
        started = self._clock()
        samples: list[ResourceSnapshot] = []
        invoked = False
        response: NormalizedResponse | None = None
        error: NormalizedError | None = None
        diagnostic_reason: str | None = None
        resource_measurements: ResourceFailureMeasurements | None = None
        adapter: ProviderAdapter | None = None
        monitor: ResourceMonitor | None = None
        inspection: Any = None
        estimated_max_cost: CostEstimate | None = None
        monitor_task: asyncio.Task[Any] | None = None
        stop_event = asyncio.Event()

        try:
            model = self._registry.get_model(policy.model_key)
            if model.provider is not policy.provider:
                raise PolicyRejectionError.single("model_provider", "mismatch")

            if policy.mode is VerificationMode.LOCAL:
                assert policy.resource_policy is not None
                if self._resource_monitor_factory is None:
                    monitor = LinuxProcResourceMonitor(policy.resource_policy)
                else:
                    monitor = self._resource_monitor_factory(policy.resource_policy)
                try:
                    baseline = monitor.sample()
                except Exception as exc:
                    raise ResourcePressureError.single("resources", "unavailable") from exc
                samples.append(baseline)

                if self._model_inspector is None:
                    raise PolicyRejectionError.single("model_inspector", "required")
                inspection_result = self._model_inspector(model)
                if hasattr(inspection_result, "__await__"):
                    inspection = await inspection_result
                else:
                    inspection = inspection_result
                if not isinstance(inspection, OllamaModelInspection):
                    raise PolicyRejectionError.single("model_inspection", "invalid")
                if inspection.loaded_models and any(
                    name != model.provider_model_id for name in inspection.loaded_models
                ):
                    raise PolicyRejectionError.single("loaded_models", "unrelated_models_loaded")
                if policy.expected_model_digest is not None:
                    if inspection.digest is None:
                        raise PolicyRejectionError.single("model_digest", "missing")
                    if inspection.digest != policy.expected_model_digest:
                        raise PolicyRejectionError.single("model_digest", "mismatch")
                if (
                    model.model_revision is not None
                    and inspection.digest is not None
                    and inspection.digest != model.model_revision
                ):
                    raise PolicyRejectionError.single("model_digest", "revision_mismatch")
            elif policy.mode is VerificationMode.CLOUD:
                if not policy.cloud_credential_available:
                    raise PolicyRejectionError.single("cloud_credential", "required")
                if (
                    policy.verified_input_price_per_1m_usd is None
                    or policy.verified_output_price_per_1m_usd is None
                    or policy.pricing_source_url is None
                    or policy.pricing_verified_at is None
                ):
                    raise PolicyRejectionError.single("pricing", "unverified")
                if policy.pricing_verified_at > datetime.now(UTC):
                    raise PolicyRejectionError.single("pricing_verified_at", "future")
                assert policy.pricing_verified_at is not None
                if len(_SYNTHETIC_PROMPT) > policy.max_input_characters:
                    raise PolicyRejectionError.single("max_input_characters", "out_of_bounds")
                # Gemini thinking tokens are billed in addition to visible output
                # and cannot be upper-bounded from public documentation; fail
                # closed rather than present an unverifiable bound.
                if policy.provider is ProviderName.GEMINI:
                    raise PolicyRejectionError.single("cost", "thinking_bound_unestablished")
                estimated_max_cost = CostEstimate(
                    amount=_cost_amount(
                        (
                            Decimal(policy.max_input_characters + CLOUD_INPUT_TOKEN_OVERHEAD)
                            * policy.verified_input_price_per_1m_usd
                            + Decimal(policy.max_output_tokens)
                            * policy.verified_output_price_per_1m_usd
                        )
                        / Decimal(1_000_000)
                    ),
                    source="estimated",
                    basis=_cost_basis(
                        "upper bound; not a provider billing guarantee; "
                        f"{policy.verified_input_price_per_1m_usd}/1M in + "
                        f"{policy.verified_output_price_per_1m_usd}/1M out; verified "
                        f"{policy.pricing_verified_at.date().isoformat()}"
                    ),
                )
                if estimated_max_cost.amount > policy.max_authorized_cost_usd:
                    raise PolicyRejectionError.single("cost", "limit_exceeded")

            adapter = self._adapter_builder(model) if self._adapter_builder is not None else None
            if adapter is None:
                raise PolicyRejectionError.single("adapter", "not_available")
            if (
                policy.mode is VerificationMode.LOCAL
                and adapter.provider_name != ProviderName.OLLAMA.value
            ):
                raise PolicyRejectionError.single("adapter", "not_available")
            if (
                policy.mode is VerificationMode.CLOUD
                and adapter.provider_name != policy.provider.value
            ):
                raise PolicyRejectionError.single("adapter", "not_available")
            adapter_health = adapter.health()
            if not adapter_health.configured:
                raise PolicyRejectionError.single("adapter_health", "not_configured")

            if policy.mode is VerificationMode.LOCAL:
                assert policy.resource_policy is not None
                request_max_output_tokens = policy.resource_policy.output_limit
                request_context_limit = policy.resource_policy.context_limit
            else:
                request_max_output_tokens = policy.max_output_tokens
                request_context_limit = CLOUD_CONTEXT_TOKENS
            request = ExecutionRequest(
                request_id=f"verify-{uuid.uuid4().hex}",
                model_key=policy.model_key,
                messages=(
                    ConversationMessage(
                        role=MessageRole.USER,
                        content=_SYNTHETIC_PROMPT,
                    ),
                ),
                temperature=0.0,
                max_output_tokens=request_max_output_tokens,
                context_limit=request_context_limit,
                evidence_source=EvidenceSource.UNVERIFIED,
            )

            if monitor is not None:

                async def monitor_wrapper() -> None:
                    assert monitor is not None
                    await monitor.monitor(baseline, stop_event)

                monitor_task = asyncio.create_task(monitor_wrapper())
            adapter_task = asyncio.create_task(adapter.execute(request, model))
            invoked = True

            tasks = {adapter_task}
            if monitor_task is not None:
                tasks.add(monitor_task)
            try:
                done, pending = await asyncio.wait(
                    tasks,
                    timeout=policy.effective_timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except TimeoutError:
                adapter_task.cancel()
                if monitor_task is not None:
                    monitor_task.cancel()
                gathered = [monitor_task] if monitor_task is not None else []
                await asyncio.gather(adapter_task, *gathered, return_exceptions=True)
                raise

            if not done:
                adapter_task.cancel()
                if monitor_task is not None:
                    monitor_task.cancel()
                gathered = [monitor_task] if monitor_task is not None else []
                await asyncio.gather(adapter_task, *gathered, return_exceptions=True)
                raise TimeoutError()

            if monitor_task is not None and monitor_task in done:
                adapter_task.cancel()
                await asyncio.gather(adapter_task, return_exceptions=True)
                monitor_task.result()
            if adapter_task in done and not adapter_task.cancelled():
                if monitor is not None:
                    stop_event.set()
                if monitor_task is not None:
                    monitor_task.cancel()
                    await asyncio.gather(monitor_task, return_exceptions=True)
                response = adapter_task.result()
                self._validate_response(policy, model, response)
                if (
                    policy.mode is VerificationMode.CLOUD
                    and policy.verified_input_price_per_1m_usd is not None
                    and policy.verified_output_price_per_1m_usd is not None
                    and policy.pricing_verified_at is not None
                    and response.usage.input_tokens is not None
                    and response.usage.output_tokens is not None
                ):
                    # Post-execution cost derived from observed usage priced at
                    # the trusted snapshot. It is not a provider invoice.
                    actual_cost = (
                        Decimal(response.usage.input_tokens)
                        * policy.verified_input_price_per_1m_usd
                        + Decimal(response.usage.output_tokens)
                        * policy.verified_output_price_per_1m_usd
                    ) / Decimal(1_000_000)
                    response = response.model_copy(
                        update={
                            "synthetic_cost": CostEstimate(
                                amount=_cost_amount(actual_cost),
                                source="estimated",
                                basis=_cost_basis(
                                    "usage x verified price; "
                                    f"{policy.verified_input_price_per_1m_usd}/1M in + "
                                    f"{policy.verified_output_price_per_1m_usd}/1M out; "
                                    "verified "
                                    f"{policy.pricing_verified_at.date().isoformat()}; "
                                    "not invoiced"
                                ),
                            )
                        }
                    )

            try:
                if monitor is not None:
                    post_sample = monitor.sample()
                    samples.append(post_sample)
            except Exception as exc:
                raise ResourcePressureError.single("resources", "unavailable") from exc

        except asyncio.CancelledError:
            diagnostic_reason = "execution_cancelled"
            error = build_error(
                FailureCode.CANCELLATION, evidence_source=EvidenceSource.MOCK_VERIFIED
            )
        except TimeoutError:
            diagnostic_reason = "verification_timeout"
            error = build_error(FailureCode.TIMEOUT, evidence_source=EvidenceSource.MOCK_VERIFIED)
        except ProviderInvocationError as exc:
            diagnostic_reason = self._provider_diagnostic_reason(exc.error)
            error = exc.error
        except Exception as exc:  # noqa: BLE001 - all failures become sanitized outcomes
            if isinstance(exc, ResourcePressureError):
                diagnostic_reason = self._resource_diagnostic_reason(exc)
            elif isinstance(exc, PolicyRejectionError):
                diagnostic_reason = self._policy_diagnostic_reason(exc)
            else:
                diagnostic_reason = sanitize_exception_code(exc).value
            error = build_error(
                sanitize_exception_code(exc), evidence_source=EvidenceSource.MOCK_VERIFIED
            )
            resource_measurements = self._resource_failure_measurements(
                policy, monitor, samples, diagnostic_reason
            )
        finally:
            stop_event.set()
            if monitor_task is not None:
                monitor_task.cancel()
                await asyncio.gather(monitor_task, return_exceptions=True)
            if adapter is not None:
                try:
                    await asyncio.shield(adapter.aclose())
                except (Exception, asyncio.CancelledError):  # noqa: BLE001
                    pass

        elapsed_ms = (self._clock() - started) * 1000.0
        git_commit, git_dirty = self._git_info()
        if response is not None and error is None:
            if adapter is None:
                raise PolicyRejectionError.single("adapter", "not_available")
            classification = self._classify(
                policy, response, invoked, adapter.health().evidence_source
            )
        elif policy.mode in {VerificationMode.LOCAL, VerificationMode.CLOUD}:
            classification = (
                EvidenceClassification.FAILED_REAL_ATTEMPT
                if invoked
                else EvidenceClassification.NOT_EXECUTED
            )
        else:
            classification = (
                EvidenceClassification.SIMULATED
                if policy.mode is VerificationMode.SIMULATION
                else EvidenceClassification.NOT_EXECUTED
            )
        error_status = error.status_code if isinstance(error, NormalizedError) else None
        http_status_code: int | None
        if response is not None and error is None:
            http_request_dispatched: bool | None = True
            response_received = True
            http_status_code = 200
        elif not invoked:
            http_request_dispatched = False
            response_received = False
            http_status_code = error_status
        elif error_status is not None:
            http_request_dispatched = True
            response_received = True
            http_status_code = error_status
        else:
            http_request_dispatched = None
            response_received = False
            http_status_code = None

        prompt_compliance: bool | None = None
        if response is not None and error is None and policy.synthetic_prompt_id == "exact-ok":
            prompt_compliance = response.text.strip() == "OK"

        record = VerificationRecord(
            verification_run_id=f"verify-{uuid.uuid4().hex}",
            timestamp_utc=utc_now(),
            git_commit=git_commit,
            git_dirty=git_dirty,
            registry_version=self._registry.registry_version,
            provider_metadata_version=self._registry.provider_metadata_version,
            requested_provider=policy.provider,
            requested_model_key=policy.model_key,
            requested_model_id=model.provider_model_id if "model" in locals() else policy.model_key,
            reported_served_model_id=response.identity.served_model_id
            if response is not None
            else None,
            model_digest=inspection.digest
            if "inspection" in locals() and isinstance(inspection, OllamaModelInspection)
            else None,
            model_revision=model.model_revision if "model" in locals() else None,
            execution_authorization=_authorization_label(policy),
            synthetic_prompt_id=policy.synthetic_prompt_id,
            execution_status="success" if response is not None and error is None else "failure",
            request_count=policy.request_count,
            adapter_invoked=invoked,
            http_request_dispatched=http_request_dispatched,
            response_received=response_received,
            successful_inference=response is not None and error is None,
            http_status_code=http_status_code,
            diagnostic_reason=diagnostic_reason,
            resource_failure_measurements=resource_measurements,
            cloud_authorized=policy.cloud_authorized,
            pricing_source_url=policy.pricing_source_url,
            pricing_verified_at=policy.pricing_verified_at,
            estimated_max_cost=estimated_max_cost,
            usage=response.usage if response is not None else TokenUsage(),
            finish_reason=response.finish_reason if response is not None else None,
            end_to_end_latency_ms=elapsed_ms if (response is not None or invoked) else None,
            provider_timing=response.timing if response is not None else None,
            resource_snapshots=tuple(samples),
            cost=response.synthetic_cost if response is not None else None,
            cost_evidence_source=_cost_evidence_source(response.synthetic_cost)
            if response is not None and response.synthetic_cost is not None
            else None,
            failure_code=error.code if error is not None else None,
            evidence_classification=classification,
            prompt_compliance=prompt_compliance,
        )
        return VerificationOutcome(record=record, invoked=invoked)

    def _not_executed(self, policy: VerificationPolicy) -> VerificationOutcome:
        git_commit, git_dirty = self._git_info()
        model = None
        try:
            model = self._registry.get_model(policy.model_key)
        except Exception:  # noqa: BLE001
            model = None
        classification = (
            EvidenceClassification.SIMULATED
            if policy.mode is VerificationMode.SIMULATION
            else EvidenceClassification.NOT_EXECUTED
        )
        record = VerificationRecord(
            verification_run_id=f"verify-{uuid.uuid4().hex}",
            timestamp_utc=utc_now(),
            git_commit=git_commit,
            git_dirty=git_dirty,
            registry_version=self._registry.registry_version,
            provider_metadata_version=self._registry.provider_metadata_version,
            requested_provider=policy.provider,
            requested_model_key=policy.model_key,
            requested_model_id=model.provider_model_id if model is not None else policy.model_key,
            reported_served_model_id=None,
            model_digest=None,
            model_revision=model.model_revision if model is not None else None,
            execution_authorization=_authorization_label(policy),
            synthetic_prompt_id=policy.synthetic_prompt_id,
            execution_status="dry_run" if policy.dry_run else "not_executed",
            request_count=policy.request_count,
            adapter_invoked=False,
            http_request_dispatched=False,
            response_received=False,
            successful_inference=False,
            http_status_code=None,
            diagnostic_reason=None,
            cloud_authorized=policy.cloud_authorized,
            pricing_source_url=policy.pricing_source_url,
            pricing_verified_at=policy.pricing_verified_at,
            estimated_max_cost=None,
            usage=TokenUsage(),
            finish_reason=None,
            end_to_end_latency_ms=None,
            provider_timing=None,
            resource_snapshots=(),
            cost=None,
            cost_evidence_source=None,
            failure_code=None,
            evidence_classification=classification,
            prompt_compliance=None,
        )
        return VerificationOutcome(record=record, invoked=False)

    def _failure(
        self,
        policy: VerificationPolicy,
        error: Exception | NormalizedError,
        *,
        invoked: bool,
        samples: tuple[ResourceSnapshot, ...] | list[ResourceSnapshot],
        diagnostic_reason: str | None = None,
        resource_measurements: ResourceFailureMeasurements | None = None,
        end_to_end_latency_ms: float | None = None,
    ) -> VerificationOutcome:
        git_commit, git_dirty = self._git_info()
        model = None
        try:
            model = self._registry.get_model(policy.model_key)
        except Exception:  # noqa: BLE001
            model = None
        if isinstance(error, ProviderInvocationError):
            normalized_error = error.error
        elif isinstance(error, NormalizedError):
            normalized_error = error
        elif isinstance(error, DomainError):
            normalized_error = build_error(
                sanitize_exception_code(error), evidence_source=EvidenceSource.MOCK_VERIFIED
            )
        else:
            assert isinstance(error, Exception)
            normalized_error = build_error(
                sanitize_exception_code(error),
                evidence_source=EvidenceSource.MOCK_VERIFIED,
            )
        error_status = normalized_error.status_code
        if not invoked:
            http_request_dispatched: bool | None = False
            response_received = False
        elif error_status is not None:
            http_request_dispatched = True
            response_received = True
        else:
            http_request_dispatched = None
            response_received = False

        record = VerificationRecord(
            verification_run_id=f"verify-{uuid.uuid4().hex}",
            timestamp_utc=utc_now(),
            git_commit=git_commit,
            git_dirty=git_dirty,
            registry_version=self._registry.registry_version,
            provider_metadata_version=self._registry.provider_metadata_version,
            requested_provider=policy.provider,
            requested_model_key=policy.model_key,
            requested_model_id=model.provider_model_id if model is not None else policy.model_key,
            reported_served_model_id=None,
            model_digest=None,
            model_revision=model.model_revision if model is not None else None,
            execution_authorization=_authorization_label(policy),
            synthetic_prompt_id=policy.synthetic_prompt_id,
            execution_status="failure",
            request_count=policy.request_count,
            adapter_invoked=invoked,
            http_request_dispatched=http_request_dispatched,
            response_received=response_received,
            successful_inference=False,
            http_status_code=error_status,
            diagnostic_reason=diagnostic_reason
            if diagnostic_reason is not None
            else self._diagnostic_reason(policy, error),
            resource_failure_measurements=resource_measurements,
            cloud_authorized=policy.cloud_authorized,
            pricing_source_url=policy.pricing_source_url,
            pricing_verified_at=policy.pricing_verified_at,
            estimated_max_cost=None,
            usage=TokenUsage(),
            finish_reason=None,
            end_to_end_latency_ms=end_to_end_latency_ms,
            provider_timing=None,
            resource_snapshots=tuple(samples),
            cost=None,
            cost_evidence_source=None,
            failure_code=normalized_error.code,
            evidence_classification=(
                EvidenceClassification.FAILED_REAL_ATTEMPT
                if policy.mode in {VerificationMode.LOCAL, VerificationMode.CLOUD} and invoked
                else EvidenceClassification.NOT_EXECUTED
                if policy.mode in {VerificationMode.LOCAL, VerificationMode.CLOUD}
                else EvidenceClassification.SIMULATED
            ),
            prompt_compliance=None,
        )
        return VerificationOutcome(record=record, invoked=invoked)

    @staticmethod
    def _validate_response(
        policy: VerificationPolicy, model: ModelSpec, response: NormalizedResponse
    ) -> None:
        if response.identity.provider is not model.provider:
            raise PolicyRejectionError.single("response_provider", "mismatch")
        if response.identity.requested_model_id != model.provider_model_id:
            raise PolicyRejectionError.single("requested_model_id", "mismatch")
        if (
            response.identity.served_model_id is not None
            and response.identity.served_model_id != model.provider_model_id
        ):
            raise ProviderInvocationError(
                build_error(
                    FailureCode.SERVED_MODEL_MISMATCH,
                    evidence_source=response.evidence_source,
                )
            )
        output_tokens = response.usage.output_tokens
        if output_tokens is not None and output_tokens > policy.effective_output_limit:
            raise PolicyRejectionError.single("output_tokens", "ceiling_exceeded")

    @staticmethod
    def _diagnostic_reason(
        policy: VerificationPolicy, error: BaseException | NormalizedError | None
    ) -> str | None:
        if error is None:
            return None
        if isinstance(error, PolicyRejectionError):
            issue = error.issues[0] if error.issues else None
            field = issue.field if issue is not None else ""
            code = issue.code if issue is not None else ""
            reasons = {
                ("verification_dependencies", "required"): "verification_dependencies_missing",
                ("local_authorization", "required"): "authorization_required",
                ("model_key", "not_allowlisted"): "model_not_allowlisted",
                ("provider", "not_allowlisted"): "provider_not_allowlisted",
                ("request_count", "must_be_one"): "request_count_invalid",
                ("synthetic_prompt_id", "not_allowlisted"): "prompt_not_allowlisted",
                ("resource_policy", "model_mismatch"): "resource_policy_mismatch",
                ("loaded_models", "unrelated_models_loaded"): "unrelated_model_loaded",
                ("model_digest", "mismatch"): "model_digest_mismatch",
                ("process_lock", "busy"): "verification_lock_busy",
                ("adapter", "not_available"): "adapter_initialization_failed",
                ("adapter_health", "not_invocation_ready"): "adapter_not_invocation_ready",
                ("model_inspection", "invalid"): "model_inspection_invalid",
                ("model_provider", "mismatch"): "model_provider_mismatch",
                ("response_provider", "mismatch"): "response_provider_mismatch",
                ("requested_model_id", "mismatch"): "requested_model_mismatch",
                ("output_tokens", "ceiling_exceeded"): "output_ceiling_exceeded",
            }
            if (field, code) in reasons:
                return reasons[(field, code)]
            if field == "resources":
                if code == "memory_pressure":
                    return "insufficient_available_memory"
                if code == "swap_growth":
                    return "excessive_swap_growth"
                if code == "unavailable":
                    return "resource_monitor_unavailable"
                return "resource_policy_rejected"
            return code or "policy_rejection"
        if isinstance(error, ProviderInvocationError):
            if error.error.code is FailureCode.TIMEOUT:
                return "timeout"
            if error.error.code is FailureCode.CANCELLATION:
                return "cancellation"
            if error.error.code is FailureCode.SERVED_MODEL_MISMATCH:
                return "served_model_mismatch"
            return error.error.code.value
        if isinstance(error, TimeoutError):
            return "timeout"
        if isinstance(error, asyncio.CancelledError):
            return "cancellation"
        return sanitize_exception_code(error).value  # type: ignore[arg-type]

    @staticmethod
    def _resource_diagnostic_reason(exc: Exception) -> str:
        issues = getattr(exc, "issues", None)
        issue = issues[0] if issues else None
        code = issue.code if issue is not None else ""
        if code == "memory_pressure":
            return "insufficient_available_memory"
        if code == "swap_growth":
            return "excessive_swap_growth"
        if code == "unavailable":
            return "resource_monitor_unavailable"
        return "resource_policy_rejected"

    @staticmethod
    def _policy_diagnostic_reason(exc: PolicyRejectionError) -> str:
        issue = exc.issues[0] if exc.issues else None
        field = issue.field if issue is not None else ""
        code = issue.code if issue is not None else ""
        if field == "local_authorization":
            return "authorization_required"
        if field == "process_lock":
            return "verification_lock_busy"
        if field == "loaded_models":
            return "unrelated_model_loaded"
        if field == "model_digest":
            if code == "missing":
                return "model_digest_missing"
            if code == "mismatch":
                return "model_digest_mismatch"
            return code or "policy_rejection"
        if field == "adapter":
            return "adapter_initialization_failed"
        if field == "resources":
            if code == "memory_pressure":
                return "insufficient_available_memory"
            if code == "swap_growth":
                return "excessive_swap_growth"
            if code == "unavailable":
                return "resource_monitor_unavailable"
        return code or "policy_rejection"

    @staticmethod
    def _provider_diagnostic_reason(error: NormalizedError) -> str:
        if error.code is FailureCode.TIMEOUT:
            return "verification_timeout"
        if error.code is FailureCode.CANCELLATION:
            return "execution_cancelled"
        if error.code is FailureCode.SERVED_MODEL_MISMATCH:
            return "served_model_mismatch"
        return error.code.value

    @staticmethod
    def _resource_failure_measurements(
        policy: VerificationPolicy,
        monitor: Any,
        samples: list[ResourceSnapshot],
        diagnostic_reason: str | None,
    ) -> ResourceFailureMeasurements | None:
        if diagnostic_reason not in {
            "insufficient_available_memory",
            "excessive_swap_growth",
            "resource_monitor_unavailable",
            "resource_policy_rejected",
        }:
            return None
        baseline = samples[0] if samples else getattr(monitor, "baseline_sample", None)
        triggering = getattr(monitor, "last_sample", None)
        if triggering is None and samples:
            triggering = samples[-1]
        minimum = getattr(monitor, "minimum_available_ram_bytes", None)
        if minimum is None and samples:
            minimum = min(sample.available_ram_bytes for sample in samples)
        maximum_growth = getattr(monitor, "maximum_swap_growth_bytes", None)
        if maximum_growth is None and baseline is not None and triggering is not None:
            maximum_growth = max(0, triggering.swap_used_bytes - baseline.swap_used_bytes)
        if baseline is None and triggering is None and minimum is None and maximum_growth is None:
            return None
        return ResourceFailureMeasurements(
            initial_available_ram_mib=baseline.available_ram_bytes // (1024**2)
            if baseline is not None
            else None,
            triggering_available_ram_mib=triggering.available_ram_bytes // (1024**2)
            if triggering is not None
            else None,
            minimum_observed_available_ram_mib=minimum // (1024**2)
            if minimum is not None
            else None,
            initial_swap_used_mib=baseline.swap_used_bytes // (1024**2)
            if baseline is not None
            else None,
            triggering_swap_used_mib=triggering.swap_used_bytes // (1024**2)
            if triggering is not None
            else None,
            maximum_swap_growth_mib=maximum_growth // (1024**2)
            if maximum_growth is not None
            else None,
            configured_min_available_ram_mib=(
                policy.resource_policy.min_available_ram_bytes // (1024**2)
                if policy.resource_policy is not None
                else 0
            ),
            configured_max_swap_growth_mib=(
                policy.resource_policy.max_swap_growth_bytes // (1024**2)
                if policy.resource_policy is not None
                else 0
            ),
            diagnostic_reason=diagnostic_reason,
        )

    @staticmethod
    def _classify(
        policy: VerificationPolicy,
        response: NormalizedResponse | None,
        invoked: bool,
        adapter_health_evidence: EvidenceSource | None = None,
    ) -> EvidenceClassification:
        if not invoked or response is None or policy.dry_run:
            return EvidenceClassification.SIMULATED
        if response.evidence_source is EvidenceSource.SIMULATED:
            return EvidenceClassification.SIMULATED
        if response.evidence_source is EvidenceSource.MOCK_VERIFIED:
            return EvidenceClassification.MOCK_VERIFIED
        if response.evidence_source is EvidenceSource.PROVIDER_REPORTED and policy.executes:
            return EvidenceClassification.INFERENCE_VERIFIED
        if response.evidence_source is EvidenceSource.PROVIDER_REPORTED:
            return EvidenceClassification.PROVIDER_REPORTED
        return EvidenceClassification.MOCK_VERIFIED


def _git_info() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return commit or None, bool(dirty_output.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


__all__ = [
    "FileProcessLock",
    "LinuxProcResourceMonitor",
    "ResourcePressureError",
    "ResourceSnapshot",
    "VerificationLockError",
    "VerificationOutcome",
    "VerificationRunner",
]
