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
from pathlib import Path
from typing import Any, Protocol

from cortexroute.domain import (
    ConversationMessage,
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
    OllamaModelInspection,
    ResourceSnapshot,
    VerificationRecord,
    utc_now,
)

_SYNTHETIC_PROMPT = "Reply with exactly: OK"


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

    def sample(self) -> ResourceSnapshot:
        values = self._read_meminfo()
        available = values.get("MemAvailable")
        total = values.get("MemTotal")
        swap_total = values.get("SwapTotal", 0)
        swap_free = values.get("SwapFree", 0)
        if available is None or total is None:
            raise ResourcePressureError.single("resources", "unavailable")
        return ResourceSnapshot(
            timestamp_utc=utc_now(),
            available_ram_bytes=available,
            swap_total_bytes=swap_total,
            swap_used_bytes=max(0, swap_total - swap_free),
        )

    async def monitor(self, baseline: ResourceSnapshot, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                sample = self.sample()
            except ResourcePressureError:
                raise
            except Exception as exc:
                raise ResourcePressureError.single("resources", "unavailable") from exc
            if sample.available_ram_bytes < self._policy.min_available_ram_bytes:
                raise ResourcePressureError.single("resources", "memory_pressure")
            if (
                sample.swap_used_bytes - baseline.swap_used_bytes
                > self._policy.max_swap_growth_bytes
            ):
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
            return self._failure(policy, exc, invoked=False, samples=())

        if not policy.executes:
            return self._not_executed(policy)

        if self._adapter_builder is None or self._model_inspector is None:
            error = PolicyRejectionError.single("verification_dependencies", "required")
            return self._failure(policy, error, invoked=False, samples=())

        lock = self._process_lock if self._process_lock is not None else FileProcessLock()
        try:
            with lock.acquire():
                return await self._execute_local(policy)
        except VerificationLockError as exc:
            return self._failure(policy, exc, invoked=False, samples=())

    async def _execute_local(self, policy: VerificationPolicy) -> VerificationOutcome:
        started = self._clock()
        samples: list[ResourceSnapshot] = []
        invoked = False
        response: NormalizedResponse | None = None
        error: NormalizedError | None = None
        adapter: ProviderAdapter | None = None
        monitor_task: asyncio.Task[Any] | None = None
        stop_event = asyncio.Event()

        try:
            model = self._registry.get_model(policy.model_key)
            if model.provider is not policy.provider:
                raise PolicyRejectionError.single("model_provider", "mismatch")

            if self._resource_monitor_factory is None:
                monitor: ResourceMonitor = LinuxProcResourceMonitor(policy.resource_policy)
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
            if (
                policy.expected_model_digest is not None
                and inspection.digest is not None
                and inspection.digest != policy.expected_model_digest
            ):
                raise ProviderInvocationError(
                    build_error(
                        FailureCode.SERVED_MODEL_MISMATCH,
                        evidence_source=EvidenceSource.MOCK_VERIFIED,
                    )
                )
            if (
                model.model_revision is not None
                and inspection.digest is not None
                and inspection.digest != model.model_revision
            ):
                raise ProviderInvocationError(
                    build_error(
                        FailureCode.SERVED_MODEL_MISMATCH,
                        evidence_source=EvidenceSource.MOCK_VERIFIED,
                    )
                )

            adapter = self._adapter_builder(model) if self._adapter_builder is not None else None
            if adapter is None or adapter.provider_name != ProviderName.OLLAMA.value:
                raise PolicyRejectionError.single("adapter", "not_available")
            adapter_health = adapter.health()
            if not adapter_health.configured:
                raise PolicyRejectionError.single("adapter_health", "not_configured")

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
                max_output_tokens=policy.resource_policy.output_limit,
                context_limit=policy.resource_policy.context_limit,
                evidence_source=EvidenceSource.UNVERIFIED,
            )

            async def monitor_wrapper() -> None:
                await monitor.monitor(baseline, stop_event)

            monitor_task = asyncio.create_task(monitor_wrapper())
            adapter_task = asyncio.create_task(adapter.execute(request, model))
            invoked = True

            try:
                done, pending = await asyncio.wait(
                    {adapter_task, monitor_task},
                    timeout=policy.resource_policy.timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except TimeoutError:
                adapter_task.cancel()
                monitor_task.cancel()
                await asyncio.gather(adapter_task, monitor_task, return_exceptions=True)
                raise

            if not done:
                adapter_task.cancel()
                monitor_task.cancel()
                await asyncio.gather(adapter_task, monitor_task, return_exceptions=True)
                raise TimeoutError()

            if monitor_task in done:
                adapter_task.cancel()
                await asyncio.gather(adapter_task, return_exceptions=True)
                monitor_task.result()
            if adapter_task in done and not adapter_task.cancelled():
                stop_event.set()
                monitor_task.cancel()
                await asyncio.gather(monitor_task, return_exceptions=True)
                response = adapter_task.result()
                self._validate_response(policy, model, response)

            try:
                post_sample = monitor.sample()
                samples.append(post_sample)
            except Exception as exc:
                raise ResourcePressureError.single("resources", "unavailable") from exc

        except asyncio.CancelledError:
            error = build_error(
                FailureCode.CANCELLATION, evidence_source=EvidenceSource.MOCK_VERIFIED
            )
        except TimeoutError:
            error = build_error(FailureCode.TIMEOUT, evidence_source=EvidenceSource.MOCK_VERIFIED)
        except ProviderInvocationError as exc:
            error = exc.error
        except Exception as exc:  # noqa: BLE001 - all failures become sanitized outcomes
            error = build_error(
                sanitize_exception_code(exc), evidence_source=EvidenceSource.MOCK_VERIFIED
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
        classification = self._classify(policy, response, invoked)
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
            execution_authorization="local_authorized" if policy.executes else "dry_run",
            synthetic_prompt_id=policy.synthetic_prompt_id,
            execution_status="success" if response is not None and error is None else "failure",
            request_count=policy.request_count,
            adapter_invoked=invoked,
            http_request_dispatched=invoked if invoked else None,
            response_received=response is not None,
            successful_inference=response is not None and error is None,
            diagnostic_reason=self._diagnostic_reason(policy, error),
            usage=response.usage if response is not None else TokenUsage(),
            finish_reason=response.finish_reason if response is not None else None,
            end_to_end_latency_ms=elapsed_ms if response is not None else None,
            provider_timing=response.timing if response is not None else None,
            resource_snapshots=tuple(samples),
            cost=response.synthetic_cost if response is not None else None,
            cost_evidence_source=response.evidence_source if response is not None else None,
            failure_code=error.code if error is not None else None,
            evidence_classification=classification,
        )
        return VerificationOutcome(record=record, invoked=invoked)

    def _not_executed(self, policy: VerificationPolicy) -> VerificationOutcome:
        git_commit, git_dirty = self._git_info()
        model = None
        try:
            model = self._registry.get_model(policy.model_key)
        except Exception:  # noqa: BLE001
            model = None
        classification = EvidenceClassification.SIMULATED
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
            execution_authorization="dry_run" if policy.dry_run else "simulation",
            synthetic_prompt_id=policy.synthetic_prompt_id,
            execution_status="dry_run" if policy.dry_run else "not_executed",
            request_count=policy.request_count,
            adapter_invoked=False,
            http_request_dispatched=None,
            response_received=False,
            successful_inference=False,
            diagnostic_reason=None,
            usage=TokenUsage(),
            finish_reason=None,
            end_to_end_latency_ms=None,
            provider_timing=None,
            resource_snapshots=(),
            cost=None,
            cost_evidence_source=None,
            failure_code=None,
            evidence_classification=classification,
        )
        return VerificationOutcome(record=record, invoked=False)

    def _failure(
        self,
        policy: VerificationPolicy,
        error: Exception | NormalizedError,
        *,
        invoked: bool,
        samples: tuple[ResourceSnapshot, ...] | list[ResourceSnapshot],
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
            execution_authorization="local_authorized" if policy.executes else "dry_run",
            synthetic_prompt_id=policy.synthetic_prompt_id,
            execution_status="failure",
            request_count=policy.request_count,
            adapter_invoked=invoked,
            http_request_dispatched=invoked if invoked else None,
            response_received=False,
            successful_inference=False,
            diagnostic_reason=self._diagnostic_reason(policy, error),
            usage=TokenUsage(),
            finish_reason=None,
            end_to_end_latency_ms=None,
            provider_timing=None,
            resource_snapshots=tuple(samples),
            cost=None,
            cost_evidence_source=None,
            failure_code=normalized_error.code,
            evidence_classification=EvidenceClassification.NOT_EXECUTED
            if policy.mode is VerificationMode.LOCAL
            else EvidenceClassification.SIMULATED,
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
        if output_tokens is not None and output_tokens > policy.resource_policy.output_limit:
            raise PolicyRejectionError.single("output_tokens", "ceiling_exceeded")

    @staticmethod
    def _diagnostic_reason(
        policy: VerificationPolicy, error: Exception | NormalizedError | None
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
    def _classify(
        policy: VerificationPolicy,
        response: NormalizedResponse | None,
        invoked: bool,
    ) -> EvidenceClassification:
        if not invoked or response is None or policy.dry_run:
            return EvidenceClassification.SIMULATED
        if response.evidence_source is EvidenceSource.SIMULATED:
            return EvidenceClassification.SIMULATED
        if response.evidence_source is EvidenceSource.MOCK_VERIFIED:
            return EvidenceClassification.MOCK_VERIFIED
        return EvidenceClassification.INFERENCE_VERIFIED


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
