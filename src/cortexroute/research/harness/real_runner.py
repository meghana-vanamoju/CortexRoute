"""Dedicated real empirical runner (Stage 4B.2C.3, offline architecture).

Real dispatch is hard-disabled in normal runtime. Only internally controlled offline
test transports (OfflineTestTransportBase subclasses) are allowed.

Threat model (cooperative process): this boundary assumes trusted, reviewed code in
the same process. It rejects arbitrary/marker-spoofed transports and does not provide
sandboxing, network isolation guarantees against malicious in-process code, or
OS-level containment. Operational activation requires a separately reviewed future step.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from cortexroute.domain import (
    CostEstimate,
    FailureCode,
    ProviderName,
    TokenUsage,
)
from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.harness.accounting import (
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.locks import (
    local_inference_lock,
    research_experiment_lock,
)
from cortexroute.research.harness.manifest_binding import (
    ExperimentInputBinding,
    load_and_validate_bound_inputs,
    sha256_file,
)
from cortexroute.research.harness.readiness import ReadinessClass, assess_provider_readiness
from cortexroute.research.harness.real_authorization import (
    ResearchRealExecutionAuthorization,
    validate_real_authorization_for_manifest,
)
from cortexroute.research.harness.real_failure import (
    InvocationProvenanceState,
    RealExecutionFailureClass,
)
from cortexroute.research.harness.real_provider import (
    RealProviderSelectionError,
    validate_real_provider_pin,
)
from cortexroute.research.harness.recovery import RecoveryInspector
from cortexroute.research.harness.resource_monitor import (
    LinuxProcResourceMonitor,
    RealResourcePolicy,
    ResourcePressureError,
)
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    EvidenceMode,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.manifest import ExperimentManifest
from cortexroute.research.schemas.observation import ExecutionObservation
from cortexroute.research.storage import (
    atomic_write_json_immutable,
    validate_external_evidence_dir,
)


class RealRunnerError(RuntimeError):
    pass


class RealRunnerBlocked(RealRunnerError):
    pass


@dataclass(frozen=True)
class _ModelExecutionCap:
    max_context_tokens: int
    max_output_tokens: int
    timeout_seconds: float
    min_available_ram_bytes: int
    max_swap_growth_bytes: int
    keep_alive: int
    think: bool | None


_MODEL_EXECUTION_CAPS: dict[str, _ModelExecutionCap] = {
    "ollama/llama3.2:latest": _ModelExecutionCap(
        max_context_tokens=2048,
        max_output_tokens=512,
        timeout_seconds=120.0,
        min_available_ram_bytes=4 * 1024 * 1024 * 1024,
        max_swap_growth_bytes=512 * 1024 * 1024,
        keep_alive=0,
        think=None,
    ),
    "ollama/qwen3:8b": _ModelExecutionCap(
        max_context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=180.0,
        min_available_ram_bytes=8 * 1024 * 1024 * 1024,
        max_swap_growth_bytes=512 * 1024 * 1024,
        keep_alive=0,
        think=False,
    ),
    # Lightweight cohort (owner-authorized 2026-12-15): CPU-friendly, sequential only.
    "ollama/qwen2.5:0.5b": _ModelExecutionCap(
        max_context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=120.0,
        min_available_ram_bytes=4 * 1024 * 1024 * 1024,
        max_swap_growth_bytes=512 * 1024 * 1024,
        keep_alive=0,
        think=None,
    ),
    "ollama/llama3.2:1b": _ModelExecutionCap(
        max_context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=120.0,
        min_available_ram_bytes=4 * 1024 * 1024 * 1024,
        max_swap_growth_bytes=512 * 1024 * 1024,
        keep_alive=0,
        think=None,
    ),
    "ollama/qwen2.5:1.5b": _ModelExecutionCap(
        max_context_tokens=2048,
        max_output_tokens=256,
        timeout_seconds=180.0,
        min_available_ram_bytes=4 * 1024 * 1024 * 1024,
        max_swap_growth_bytes=512 * 1024 * 1024,
        keep_alive=0,
        think=None,
    ),
}


@dataclass(frozen=True)
class RealTransportRequest:
    observation_id: str
    experiment_id: str
    query_id: str
    model_key: str
    provider: ProviderName
    provider_model_id: str
    endpoint: str
    prompt: str
    max_output_tokens: int
    timeout_seconds: float
    context_limit: int = 2048
    keep_alive: int | str | None = None
    think: bool | None = None


@dataclass(frozen=True)
class RealTransportResponse:
    success: bool
    response_text: str | None = None
    failure_code: FailureCode | None = None
    diagnostic_reason: str | None = None
    http_status_code: int | None = None
    usage_prompt: int | None = None
    usage_completion: int | None = None
    provider_reported_cost_usd: str | None = None
    actual_model_id: str | None = None
    model_digest: str | None = None
    latency_ms: float | None = None


class OfflineTestTransport(Protocol):
    is_offline_test_transport: bool

    def send(self, request: RealTransportRequest) -> RealTransportResponse: ...


class OfflineTestTransportBase:
    """Internally controlled offline test transport base.

    Arbitrary executable transports must not qualify by setting a marker attribute.
    Subclass this in tests to provide deterministic fault-injection responses.
    """

    __cortexroute_offline_test_transport__ = True
    is_offline_test_transport = True

    def send(self, request: RealTransportRequest) -> RealTransportResponse:  # pragma: no cover
        raise NotImplementedError


class ControlledRealTransportBase:
    """Internally controlled real transport base.

    Real dispatch remains disabled unless RealEmpiricalRunner is explicitly
    constructed with allow_real_dispatch=True and a valid real authorization is
    present. Only closed provider/model/endpoint transports may subclass this.
    """

    __cortexroute_controlled_real_transport__ = True
    is_controlled_real_transport = True

    def send(self, request: RealTransportRequest) -> RealTransportResponse:  # pragma: no cover
        raise NotImplementedError


@dataclass(frozen=True)
class ScheduledRealAttempt:
    observation_id: str
    query_id: str
    query_text: str
    model_key: str
    provider: ProviderName
    repetition: int
    is_warmup: bool


@dataclass(frozen=True)
class RealRunnerSummary:
    ok: bool
    observations: tuple[ExecutionObservation, ...]
    blocked_reason: str | None = None


class RealEmpiricalRunner:
    """Dedicated real empirical runner. Normal runtime dispatch is hard-disabled."""

    def __init__(
        self,
        *,
        manifest: ExperimentManifest,
        binding: ExperimentInputBinding,
        authorization: ResearchRealExecutionAuthorization,
        dataset_base_dir: Path,
        evidence_root: Path,
        repo_root: Path,
        ledger_path: Path,
        anchor_path: Path | None = None,
        transport: OfflineTestTransport | None = None,
        clock: Callable[[], datetime] | None = None,
        resource_monitor: LinuxProcResourceMonitor | None = None,
        meminfo_path: Path = Path("/proc/meminfo"),
        allowed_endpoints: tuple[str, ...] = ("http://127.0.0.1:11434",),
        cancel_check: Callable[[], bool] | None = None,
        runner_code_identity: str | None = None,
        runner_config_identity: str | None = None,
        allow_real_dispatch: bool = False,
    ) -> None:
        self.manifest = manifest
        self.binding = binding
        self.authorization = authorization
        self.dataset_base_dir = dataset_base_dir
        self.evidence_root = evidence_root
        self.repo_root = repo_root
        self.ledger_path = ledger_path
        self.anchor_path = anchor_path
        self.transport = transport
        self.clock = clock or (lambda: datetime.now(UTC))
        self.meminfo_path = meminfo_path
        self.allowed_endpoints = allowed_endpoints
        self._resource_monitor = resource_monitor
        self.cancel_check = cancel_check or (lambda: False)
        self.runner_code_identity = runner_code_identity
        self.runner_config_identity = runner_config_identity
        self.allow_real_dispatch = allow_real_dispatch

    def _now(self) -> datetime:
        return self.clock()

    @staticmethod
    def _is_anchor_integrity_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "anchor" in msg or "integrity" in msg

    def _require_controlled_transport(
        self,
    ) -> OfflineTestTransportBase | ControlledRealTransportBase:
        if self.transport is None:
            raise RealRunnerBlocked("No transport provided; real dispatch hard-disabled")
        if isinstance(self.transport, OfflineTestTransportBase):
            if not bool(
                getattr(type(self.transport), "__cortexroute_offline_test_transport__", False)
            ):
                raise RealRunnerBlocked(
                    "Only internally controlled offline test transports are allowed"
                )
            return self.transport
        if isinstance(self.transport, ControlledRealTransportBase):
            if not self.allow_real_dispatch:
                raise RealRunnerBlocked(
                    "Real dispatch hard-disabled; allow_real_dispatch must be explicitly enabled"
                )
            if not bool(
                getattr(type(self.transport), "__cortexroute_controlled_real_transport__", False)
            ):
                raise RealRunnerBlocked("Only internally controlled real transports are allowed")
            return self.transport
        raise RealRunnerBlocked(
            "Only internally controlled offline test or explicitly enabled real "
            "transports are allowed"
        )

    def _evidence_dir(self) -> Path:
        return self.evidence_root / self.manifest.experiment_id

    def _response_path(self, observation_id: str) -> Path:
        return self._evidence_dir() / "responses" / f"{observation_id}.response.json"

    def _observation_path(self, observation_id: str) -> Path:
        return self._evidence_dir() / "observations" / f"{observation_id}.json"

    def _next_seq(self, recs: list[AccountingRecord]) -> int:
        return (recs[-1].seq + 1) if recs else 1

    def _make_record(
        self,
        *,
        seq: int,
        observation_id: str,
        reservation_id: str,
        dispatch_intent_id: str | None,
        query_id: str,
        model_key: str,
        repetition: int,
        is_warmup: bool,
        from_state: AttemptReservationState | None,
        to_state: AttemptReservationState,
        reserved_cost_usd: str = "0.000000",
        committed_estimated_cost_usd: str = "0.000000",
        actual_billed_cost_usd: str | None = None,
        cost_known: bool = True,
        evidence_ref: str | None = None,
        note: str | None = None,
    ) -> AccountingRecord:
        tx = f"{reservation_id}-{to_state.value}-{seq}"
        return AccountingRecord.build(
            seq=seq,
            transaction_id=tx,
            experiment_id=self.manifest.experiment_id,
            reservation_id=reservation_id,
            observation_key=observation_id,
            query_id=query_id,
            model_key=model_key,
            repetition=repetition,
            is_warmup=is_warmup,
            is_evaluation=not is_warmup,
            from_state=from_state,
            to_state=to_state,
            reserved_cost_usd=reserved_cost_usd,
            committed_estimated_cost_usd=committed_estimated_cost_usd,
            actual_billed_cost_usd=actual_billed_cost_usd,
            cost_known=cost_known,
            evidence_ref=evidence_ref,
            note=note,
            created_at_utc=self._now(),
        )

    def _recovery_check(self, policy: AccountingPolicyBinding) -> None:
        report = RecoveryInspector(
            experiment_id=self.manifest.experiment_id,
            ledger_path=self.ledger_path,
            expected_policy=policy,
            evidence_root=self.evidence_root,
            anchor_path=self.anchor_path,
        ).inspect()
        if report.blocked:
            raise RealRunnerBlocked(
                "Recovery inspection reports blocking state: "
                + "; ".join(f.code for f in report.findings)
            )

    def build_schedule(self) -> list[ScheduledRealAttempt]:
        query_records = read_jsonl(self.dataset_base_dir / self.binding.query_dataset_path)
        schedule: list[ScheduledRealAttempt] = []
        for qi, qrec in enumerate(query_records, start=1):
            query_id = str(qrec.get("query_id", f"q{qi}"))
            query_text = str(qrec.get("query_text", ""))
            for model_key in self.manifest.allowed_models:
                provider = ProviderName(model_key.split("/", 1)[0])
                for rep in range(1, self.binding.repetitions + 1):
                    for is_warmup in [True] * self.binding.configured_warmup_requests + [False]:
                        obs_id = (
                            f"obs-{self.manifest.experiment_id}-{query_id}-"
                            f"{model_key.replace('/', '_')}-r{rep}-"
                            f"{'warmup' if is_warmup else 'eval'}"
                        )
                        schedule.append(
                            ScheduledRealAttempt(
                                observation_id=obs_id,
                                query_id=query_id,
                                query_text=query_text,
                                model_key=model_key,
                                provider=provider,
                                repetition=rep,
                                is_warmup=is_warmup,
                            )
                        )
        return schedule

    def _validate_pre_dispatch(
        self, *, policy: AccountingPolicyBinding, schedule: list[ScheduledRealAttempt]
    ) -> None:
        # Step 1-4/6 checks before locks/mutations for fail-fast; step 11 revalidates.
        if self.manifest.execution_mode is not EvidenceMode.REAL:
            # Real runner requires REAL mode manifest? It is a real empirical runner.
            # Keep explicit: manifest declares REAL execution mode for this runner.
            raise RealRunnerBlocked("Real runner requires manifest.execution_mode == REAL")
        if not self.authorization.allow_real_execution or self.authorization.mock_execution_only:
            raise RealRunnerBlocked("Authorization not valid for real execution")
        if self.runner_code_identity != self.authorization.runner_code_identity:
            raise RealRunnerBlocked("Runner code identity mismatch")
        if self.runner_config_identity != self.authorization.runner_config_identity:
            raise RealRunnerBlocked("Runner config identity mismatch")
        validate_real_authorization_for_manifest(
            self.authorization,
            self.manifest,
            binding_sha256=self.binding.checksum_sha256,
            query_dataset_sha256=self.binding.query_dataset_sha256,
            annotation_dataset_sha256=self.binding.annotation_dataset_sha256,
            validation_report_sha256=self.binding.validation_report_sha256 or "",
            accounting_policy_sha256=policy.checksum_sha256,
            approved_evidence_root=self.evidence_root.resolve(),
            now_utc=self._now(),
        )
        # Provider readiness and closed selection
        for pin in self.authorization.allowed_provider_model_pairs:
            allowed = validate_real_provider_pin(pin)
            if pin.endpoint not in self.allowed_endpoints:
                raise RealProviderSelectionError("Endpoint not in runner allowed_endpoints")
            if allowed.allowed_endpoint != pin.endpoint:
                raise RealProviderSelectionError("Endpoint pin mismatch")
        # Deferred/unknown models blocked
        for model in self.manifest.allowed_models:
            provider = ProviderName(model.split("/", 1)[0])
            assessment = assess_provider_readiness(provider=provider, model_key=model)
            is_offline = isinstance(self.transport, OfflineTestTransportBase)
            if is_offline:
                # Offline controlled test transports: only explicitly supported local models.
                if model not in {
                    "ollama/llama3.2:latest",
                    "ollama/qwen3:8b",
                    "ollama/qwen2.5:0.5b",
                    "ollama/llama3.2:1b",
                    "ollama/qwen2.5:1.5b",
                }:
                    raise RealRunnerBlocked(
                        f"Model not supported in offline controlled test: {model}"
                    )
            else:
                # Controlled real dispatch: only explicitly allowlisted providers/models.
                if model not in {
                    "ollama/llama3.2:latest",
                    "ollama/qwen3:8b",
                    "ollama/qwen2.5:0.5b",
                    "ollama/llama3.2:1b",
                    "ollama/qwen2.5:1.5b",
                    "groq/openai/gpt-oss-20b",
                }:
                    raise RealRunnerBlocked(
                        f"Model not supported for controlled real execution: {model}"
                    )
                if assessment.readiness in {
                    ReadinessClass.HARDWARE_RESOURCE_DEFERRED,
                    ReadinessClass.PROVIDER_AVAILABILITY_DEFERRED,
                }:
                    raise RealRunnerBlocked(f"Model not eligible: {model}: {assessment.reason}")
                if model.startswith("groq/"):
                    # Groq remains fail-closed: no defensible provider-enforced per-request
                    # financial bound is established (monthly spend limits are delayed/org-wide).
                    raise RealRunnerBlocked(
                        "Groq financial bound unresolved - dispatch blocked (conservative estimate "
                        "is not a defensible provider-enforced per-request cap)"
                    )
                if (
                    model.startswith("ollama/")
                    and assessment.readiness == ReadinessClass.OFFLINE_IMPLEMENTATION_READY
                ):
                    # Allowed only with explicit real dispatch + valid authorization/preflight.
                    pass
        # preserve explicit Groq block for offline-test transports
        if isinstance(self.transport, OfflineTestTransportBase):
            for model in self.manifest.allowed_models:
                if model.startswith("groq/"):
                    raise RealRunnerBlocked("Groq financial bound unresolved - dispatch blocked")
        # Resource policy defaults (offline-tested, not owner-approved operational limits)
        # Evidence root
        validate_external_evidence_dir(self.evidence_root, repo_root=self.repo_root, create=False)
        # No retries/fallback
        if (
            self.manifest.environment_policy.retries_enabled
            or self.manifest.environment_policy.fallback_enabled
        ):
            raise RealRunnerBlocked("Retries/fallback must be disabled")
        if not self.authorization.no_retries or not self.authorization.no_fallback:
            raise RealRunnerBlocked("Authorization must disable retries/fallback")
        if self.authorization.required_integrity_mode not in {"anchored", "local_external_limited"}:
            raise RealRunnerBlocked("Unsupported required_integrity_mode")
        if not self.authorization.integrity_trust_acceptance:
            raise RealRunnerBlocked("Missing integrity trust acceptance")
        # Model-specific execution ceilings (defense-in-depth; also enforced at send time).
        for model in self.manifest.allowed_models:
            caps = _MODEL_EXECUTION_CAPS.get(model)
            if caps is None:
                if model.startswith("groq/"):
                    continue
                raise RealRunnerBlocked(f"No execution caps for model: {model}")
            if self.authorization.max_output_tokens > caps.max_output_tokens:
                raise RealRunnerBlocked("Authorization max_output_tokens exceeds model ceiling")
            if self.authorization.max_context_tokens > caps.max_context_tokens:
                raise RealRunnerBlocked("Authorization max_context_tokens exceeds model ceiling")
            if self.authorization.timeout_seconds > caps.timeout_seconds:
                raise RealRunnerBlocked("Authorization timeout_seconds exceeds model ceiling")
            if self.authorization.resource_min_available_ram_bytes < caps.min_available_ram_bytes:
                raise RealRunnerBlocked(
                    "Authorization min_available_ram_bytes below model requirement"
                )
            if self.authorization.resource_max_swap_growth_bytes > caps.max_swap_growth_bytes:
                raise RealRunnerBlocked("Authorization max_swap_growth_bytes exceeds model ceiling")
        # Bindings and actual inputs
        load_and_validate_bound_inputs(
            manifest=self.manifest,
            binding=self.binding,
            base_dir=self.dataset_base_dir,
            allow_human_approved_ai=(
                self.binding.dataset_provenance.declared_source_type.value == "human_approved"
            ),
        )

    def _write_immutable_json(self, path: Path, payload: dict[str, Any]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json_immutable(path, payload)
        return sha256_file(path)

    def _evidence_ref(self, path: Path) -> str:
        try:
            return path.relative_to(self.evidence_root).as_posix()
        except Exception:  # noqa: BLE001
            return path.name

    @staticmethod
    def _classify_invocation_failure(
        invoke_err: str, *, invocation_observed: bool
    ) -> tuple[RealExecutionFailureClass, InvocationProvenanceState]:
        if "timeout" in invoke_err:
            return (
                RealExecutionFailureClass.TIMEOUT,
                InvocationProvenanceState.TRANSPORT_INVOCATION_OBSERVED,
            )
        if "cancelled" in invoke_err:
            return (
                RealExecutionFailureClass.CANCELLATION,
                InvocationProvenanceState.TRANSPORT_INVOCATION_OBSERVED,
            )
        if "insufficient_available_memory" in invoke_err or "excessive_swap_growth" in invoke_err:
            return (
                RealExecutionFailureClass.RESOURCE_PRESSURE_VIOLATION,
                InvocationProvenanceState.TRANSPORT_INVOCATION_OBSERVED,
            )
        if "resource_monitor_unavailable" in invoke_err or "resource_precheck_failed" in invoke_err:
            cls = RealExecutionFailureClass.RESOURCE_MONITOR_FAILURE
            prov = (
                InvocationProvenanceState.TRANSPORT_INVOCATION_OBSERVED
                if invocation_observed
                else InvocationProvenanceState.CONFIRMED_NO_TRANSPORT_INVOCATION
            )
            return cls, prov
        if "response_publish_failed" in invoke_err:
            return (
                RealExecutionFailureClass.RESPONSE_PUBLICATION_FAILURE,
                InvocationProvenanceState.RESPONSE_OBSERVED,
            )
        if "observation_publish_failed" in invoke_err:
            return (
                RealExecutionFailureClass.OBSERVATION_PUBLICATION_FAILURE,
                InvocationProvenanceState.RESPONSE_OBSERVED,
            )
        if "finalization" in invoke_err or "anchor" in invoke_err:
            return (
                RealExecutionFailureClass.ANCHOR_ADVANCEMENT_FAILURE,
                InvocationProvenanceState.RESPONSE_OBSERVED,
            )
        if invocation_observed:
            return (
                RealExecutionFailureClass.CONNECTION_FAILURE,
                InvocationProvenanceState.TRANSPORT_INVOCATION_OBSERVED,
            )
        return (
            RealExecutionFailureClass.CONNECTION_FAILURE,
            InvocationProvenanceState.CONFIRMED_NO_TRANSPORT_INVOCATION,
        )

    def _invoke_transport_monitored(
        self,
        transport: OfflineTestTransportBase | ControlledRealTransportBase,
        req: RealTransportRequest,
        policy_res: RealResourcePolicy,
    ) -> tuple[RealTransportResponse | None, LinuxProcResourceMonitor, bool, str | None]:
        monitor = self._resource_monitor or LinuxProcResourceMonitor(
            policy_res, meminfo_path=self.meminfo_path
        )
        # Pre-dispatch baseline/check - zero invocations if unavailable
        try:
            snap = monitor.sample()
            monitor.check(snap)
        except Exception as exc:  # noqa: BLE001
            return None, monitor, False, f"resource_precheck_failed:{type(exc).__name__}"

        async def _run() -> tuple[RealTransportResponse | None, bool, str | None]:
            stop_event = asyncio.Event()
            invocation_observed = False

            async def _monitor_task() -> None:
                await monitor.monitor(stop_event, poll_seconds=0.1)

            async def _cancel_task() -> None:
                while not stop_event.is_set():
                    if self.cancel_check():
                        raise asyncio.CancelledError("operator_cancelled")
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=0.05)
                    except TimeoutError:
                        pass

            mon = asyncio.create_task(_monitor_task())
            can = asyncio.create_task(_cancel_task())
            try:
                invoke_task = asyncio.create_task(asyncio.to_thread(transport.send, req))
                # invocation observed once thread task is scheduled; conservative: mark when started
                await asyncio.sleep(0)
                invocation_observed = True
                done, pending = await asyncio.wait(
                    {invoke_task, mon, can}, return_when=asyncio.FIRST_COMPLETED
                )
                if invoke_task in done:
                    # transport finished; get result (may raise)
                    exc = invoke_task.exception()
                    stop_event.set()
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    try:
                        # ensure monitor saw no failure
                        mexc: BaseException | None = None
                        if mon.done() and not mon.cancelled():
                            mexc = mon.exception()
                        if mexc is not None:
                            raise mexc
                    except Exception:
                        raise
                    if exc is not None:
                        raise exc
                    resp = invoke_task.result()
                    # final sample
                    try:
                        fs = monitor.sample()
                        monitor.check(fs)
                    except Exception as post_exc:  # noqa: BLE001
                        return None, True, f"resource_postcheck_failed:{type(post_exc).__name__}"
                    return resp, True, None
                # monitor or cancel finished first
                stop_event.set()
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if can.done() and can.cancelled():
                    return None, invocation_observed, "cancelled"
                if mon.done() and not mon.cancelled():
                    mexc = mon.exception()
                    if isinstance(mexc, asyncio.CancelledError):
                        return None, invocation_observed, "cancelled"
                    if mexc is not None:
                        reason = monitor.triggering_reason or "resource_monitor_unavailable"
                        return None, invocation_observed, reason
                return None, invocation_observed, "invocation_outcome_unknown"
            except asyncio.CancelledError:
                stop_event.set()
                for t in [mon, can]:
                    t.cancel()
                await asyncio.gather(mon, can, return_exceptions=True)
                return None, invocation_observed, "cancelled"
            except Exception as exc:  # noqa: BLE001
                stop_event.set()
                for t in [mon, can]:
                    t.cancel()
                await asyncio.gather(mon, can, return_exceptions=True)
                if isinstance(exc, ResourcePressureError):
                    reason = monitor.triggering_reason or "resource_monitor_unavailable"
                    return None, invocation_observed, reason
                return None, invocation_observed, f"transport_exception:{type(exc).__name__}"
            finally:
                stop_event.set()

        try:
            resp, invocation_observed, err = asyncio.run(
                asyncio.wait_for(_run(), timeout=policy_res.timeout_seconds)
            )
        except TimeoutError:
            return None, monitor, True, "timeout"
        except Exception as exc:  # noqa: BLE001
            return None, monitor, False, f"resource_monitor_unavailable:{type(exc).__name__}"
        return resp, monitor, invocation_observed, err

    def run(self) -> RealRunnerSummary:
        transport = self._require_controlled_transport()
        is_offline_transport = isinstance(transport, OfflineTestTransportBase)
        success_evidence = (
            ObservationEvidenceClass.OFFLINE_TRANSPORT_TEST
            if is_offline_transport
            else ObservationEvidenceClass.INFERENCE_OBSERVED
        )
        failure_evidence = (
            ObservationEvidenceClass.OFFLINE_TRANSPORT_TEST
            if is_offline_transport
            else ObservationEvidenceClass.FAILED_REAL_ATTEMPT
        )
        # Step 1-4
        policy = AccountingPolicyBinding.from_authorization(
            manifest=self.manifest, binding=self.binding, authorization=self.authorization
        )
        schedule = self.build_schedule()
        self._validate_pre_dispatch(policy=policy, schedule=schedule)
        self._recovery_check(policy)

        # Accounting ledger and integrity
        ledger = AccountingLedger(self.ledger_path, anchor_path=self.anchor_path)
        ledger.require_authorized_binding(policy)
        recs = ledger.load()
        summary = ledger.summary(recs)
        # Simple exhaustion block
        if summary.total_requests >= self.manifest.limits.max_requests:
            raise RealRunnerBlocked("Budget exhausted")

        observations: list[ExecutionObservation] = []
        # Step 5: locks
        with local_inference_lock():
            with research_experiment_lock(self.evidence_root):
                for item in schedule:
                    recs = ledger.load()
                    latest = ledger.latest_state_by_observation_key(recs)
                    existing = latest.get(item.observation_id)
                    if existing in {
                        AttemptReservationState.COMPLETED,
                        AttemptReservationState.FAILED,
                        AttemptReservationState.UNCERTAIN,
                    }:
                        continue  # no repeat completed/uncertain
                    # Step 6 verify accounting/integrity state
                    ledger._verify_anchor_for_records(recs)
                    reservation_id = f"res-{item.observation_id}"
                    dispatch_intent_id = f"disp-{item.observation_id}"
                    seq = self._next_seq(recs)

                    # Step 7 durable reservation
                    res_rec = self._make_record(
                        seq=seq,
                        observation_id=item.observation_id,
                        reservation_id=reservation_id,
                        dispatch_intent_id=None,
                        query_id=item.query_id,
                        model_key=item.model_key,
                        repetition=item.repetition,
                        is_warmup=item.is_warmup,
                        from_state=None,
                        to_state=AttemptReservationState.RESERVED,
                        reserved_cost_usd=(
                            self.authorization.per_request_cost_ceiling_usd
                            if item.model_key.startswith("groq/")
                            else "0.000000"
                        ),
                        committed_estimated_cost_usd="0.000000",
                        note="stage:reserved",
                    )
                    try:
                        ledger.append_checked(res_rec, limits=policy.to_limits())
                    except Exception as exc:
                        # Step 7/8 failure => zero transport invocations
                        raise RealRunnerBlocked(f"Reservation/anchor failure: {exc}") from exc

                    # Step 8 verified inside append_checked

                    # Step 9 durable dispatch intent
                    recs = ledger.load()
                    seq = self._next_seq(recs)
                    disp_rec = self._make_record(
                        seq=seq,
                        observation_id=item.observation_id,
                        reservation_id=reservation_id,
                        dispatch_intent_id=dispatch_intent_id,
                        query_id=item.query_id,
                        model_key=item.model_key,
                        repetition=item.repetition,
                        is_warmup=item.is_warmup,
                        from_state=AttemptReservationState.RESERVED,
                        to_state=AttemptReservationState.DISPATCHED,
                        reserved_cost_usd="0.000000",
                        committed_estimated_cost_usd="0.000000",
                        note="stage:dispatch_intent",
                    )
                    try:
                        ledger.append_checked(disp_rec, limits=policy.to_limits())
                    except Exception as exc:
                        raise RealRunnerBlocked(f"Dispatch-intent/anchor failure: {exc}") from exc

                    # Step 11 final validation immediately before transport
                    try:
                        self._validate_pre_dispatch(policy=policy, schedule=schedule)
                    except Exception as exc:
                        recs = ledger.load()
                        seq = self._next_seq(recs)
                        fail_rec = self._make_record(
                            seq=seq,
                            observation_id=item.observation_id,
                            reservation_id=reservation_id,
                            dispatch_intent_id=dispatch_intent_id,
                            query_id=item.query_id,
                            model_key=item.model_key,
                            repetition=item.repetition,
                            is_warmup=item.is_warmup,
                            from_state=AttemptReservationState.DISPATCHED,
                            to_state=AttemptReservationState.FAILED,
                            reserved_cost_usd="0.000000",
                            committed_estimated_cost_usd="0.000000",
                            actual_billed_cost_usd="0.000000",
                            note=f"pre_transport_validation_failed:{type(exc).__name__}",
                        )
                        try:
                            ledger.append_checked(fail_rec, limits=policy.to_limits())
                        except Exception:  # noqa: BLE001
                            pass
                        raise RealRunnerBlocked(f"Pre-transport validation failed: {exc}") from exc

                    pin = next(
                        p
                        for p in self.authorization.allowed_provider_model_pairs
                        if p.model_key == item.model_key
                    )
                    model_caps = _MODEL_EXECUTION_CAPS.get(item.model_key)
                    if model_caps is None:
                        raise RealRunnerBlocked(f"No execution caps for model: {item.model_key}")
                    if self.authorization.max_output_tokens > model_caps.max_output_tokens:
                        raise RealRunnerBlocked(
                            "Authorization max_output_tokens exceeds model ceiling"
                        )
                    if self.authorization.max_context_tokens > model_caps.max_context_tokens:
                        raise RealRunnerBlocked(
                            "Authorization max_context_tokens exceeds model ceiling"
                        )
                    if self.authorization.timeout_seconds > model_caps.timeout_seconds:
                        raise RealRunnerBlocked(
                            "Authorization timeout_seconds exceeds model ceiling"
                        )
                    if (
                        self.authorization.resource_min_available_ram_bytes
                        < model_caps.min_available_ram_bytes
                    ):
                        raise RealRunnerBlocked(
                            "Authorization min_available_ram_bytes below model requirement"
                        )
                    if (
                        self.authorization.resource_max_swap_growth_bytes
                        > model_caps.max_swap_growth_bytes
                    ):
                        raise RealRunnerBlocked(
                            "Authorization max_swap_growth_bytes exceeds model ceiling"
                        )
                    effective_max_output_tokens = self.authorization.max_output_tokens
                    effective_timeout_seconds = self.authorization.timeout_seconds
                    req = RealTransportRequest(
                        observation_id=item.observation_id,
                        experiment_id=self.manifest.experiment_id,
                        query_id=item.query_id,
                        model_key=item.model_key,
                        provider=item.provider,
                        provider_model_id=pin.provider_model_id,
                        endpoint=pin.endpoint,
                        prompt=item.query_text,
                        max_output_tokens=effective_max_output_tokens,
                        timeout_seconds=effective_timeout_seconds,
                        context_limit=self.authorization.max_context_tokens,
                        keep_alive=model_caps.keep_alive,
                        think=model_caps.think,
                    )
                    policy_res = RealResourcePolicy(
                        min_available_ram_bytes=self.authorization.resource_min_available_ram_bytes,
                        max_swap_growth_bytes=self.authorization.resource_max_swap_growth_bytes,
                        max_context_tokens=self.authorization.max_context_tokens,
                        max_output_tokens=effective_max_output_tokens,
                        timeout_seconds=effective_timeout_seconds,
                    )
                    start = self._now()
                    resp, monitor, invocation_observed, invoke_err = (
                        self._invoke_transport_monitored(transport, req, policy_res)
                    )
                    end_ts = self._now()

                    if invoke_err is not None:
                        failure_class, provenance = self._classify_invocation_failure(
                            invoke_err, invocation_observed=invocation_observed
                        )
                        failure_note = f"{failure_class.value}:{invoke_err}"
                        failure_code: FailureCode | None = FailureCode.UNKNOWN_PROVIDER_ERROR
                        diagnostic = invoke_err
                        to_state = AttemptReservationState.FAILED
                        cost_known = True
                        if failure_class == RealExecutionFailureClass.TIMEOUT:
                            failure_code = FailureCode.TIMEOUT
                            to_state = AttemptReservationState.UNCERTAIN
                            cost_known = False
                        elif failure_class in {
                            RealExecutionFailureClass.CANCELLATION,
                            RealExecutionFailureClass.RESOURCE_PRESSURE_VIOLATION,
                        }:
                            failure_code = FailureCode.UNKNOWN_PROVIDER_ERROR
                            to_state = AttemptReservationState.UNCERTAIN
                            cost_known = False
                        elif failure_class == RealExecutionFailureClass.RESOURCE_MONITOR_FAILURE:
                            failure_code = FailureCode.UNKNOWN_PROVIDER_ERROR
                            if (
                                provenance
                                == InvocationProvenanceState.CONFIRMED_NO_TRANSPORT_INVOCATION
                            ):
                                to_state = AttemptReservationState.FAILED
                                cost_known = True
                            else:
                                to_state = AttemptReservationState.UNCERTAIN
                                cost_known = False
                        elif (
                            provenance
                            != InvocationProvenanceState.CONFIRMED_NO_TRANSPORT_INVOCATION
                        ):
                            # Observed/unknown failures: uncertain, unknown cost.
                            to_state = AttemptReservationState.UNCERTAIN
                            cost_known = False
                        if resp is None:
                            resp = RealTransportResponse(
                                success=False,
                                failure_code=failure_code,
                                diagnostic_reason=diagnostic,
                            )
                        resp_path = self._response_path(item.observation_id)
                        resp_payload: dict[str, Any] = {
                            "observation_id": item.observation_id,
                            "reservation_id": reservation_id,
                            "dispatch_intent_id": dispatch_intent_id,
                            "experiment_id": self.manifest.experiment_id,
                            "query_id": item.query_id,
                            "model_key": item.model_key,
                            "provider": item.provider.value,
                            "execution_mode": EvidenceMode.REAL.value,
                            "evidence_provenance": failure_evidence.value,
                            "failure_class": failure_class.value,
                            "invocation_provenance": provenance.value,
                            "success": False,
                            "response_text": resp.response_text,
                            "failure_code": resp.failure_code.value if resp.failure_code else None,
                            "diagnostic_reason": resp.diagnostic_reason,
                            "http_status_code": resp.http_status_code,
                            "invocation_observed": invocation_observed,
                            "resource_min_available_ram_bytes": monitor.minimum_available_ram_bytes,
                            "resource_max_swap_growth_bytes": monitor.maximum_swap_growth_bytes,
                            "resource_triggering_reason": monitor.triggering_reason,
                            "started_at_utc": start.isoformat(),
                            "ended_at_utc": end_ts.isoformat(),
                        }
                        try:
                            resp_sha = self._write_immutable_json(resp_path, resp_payload)
                        except Exception as exc:
                            recs = ledger.load()
                            seq = self._next_seq(recs)
                            unc = self._make_record(
                                seq=seq,
                                observation_id=item.observation_id,
                                reservation_id=reservation_id,
                                dispatch_intent_id=dispatch_intent_id,
                                query_id=item.query_id,
                                model_key=item.model_key,
                                repetition=item.repetition,
                                is_warmup=item.is_warmup,
                                from_state=AttemptReservationState.DISPATCHED,
                                to_state=AttemptReservationState.UNCERTAIN,
                                reserved_cost_usd="0.000000",
                                committed_estimated_cost_usd="0.000000",
                                cost_known=False,
                                note="response_publish_failed",
                            )
                            try:
                                ledger.append_checked(unc, limits=policy.to_limits())
                            except Exception:  # noqa: BLE001
                                pass
                            raise RealRunnerBlocked(f"Response publication failed: {exc}") from exc

                        obs = ExecutionObservation.build(
                            observation_id=item.observation_id,
                            experiment_id=self.manifest.experiment_id,
                            query_id=item.query_id,
                            repetition=item.repetition,
                            requested_model_key=item.model_key,
                            requested_provider=item.provider,
                            execution_mode=EvidenceMode.REAL,
                            execution_purpose=self.manifest.execution_purpose,
                            evidence_class=failure_evidence,
                            started_at_utc=start,
                            ended_at_utc=end_ts,
                            usage=TokenUsage(),
                            status=ObservationStatus.FAILURE,
                            failure_code=resp.failure_code,
                            diagnostic_reason=resp.diagnostic_reason,
                            response_artifact_ref=self._evidence_ref(resp_path),
                            response_sha256=resp_sha,
                            config_hash=hashlib.sha256(
                                f"{self.manifest.checksum_sha256}:{self.binding.checksum_sha256}".encode()
                            ).hexdigest(),
                        )
                        obs_path = self._observation_path(item.observation_id)
                        try:
                            self._write_immutable_json(obs_path, obs.model_dump(mode="json"))
                        except Exception as exc:
                            recs = ledger.load()
                            seq = self._next_seq(recs)
                            unc = self._make_record(
                                seq=seq,
                                observation_id=item.observation_id,
                                reservation_id=reservation_id,
                                dispatch_intent_id=dispatch_intent_id,
                                query_id=item.query_id,
                                model_key=item.model_key,
                                repetition=item.repetition,
                                is_warmup=item.is_warmup,
                                from_state=AttemptReservationState.DISPATCHED,
                                to_state=AttemptReservationState.UNCERTAIN,
                                reserved_cost_usd="0.000000",
                                committed_estimated_cost_usd="0.000000",
                                cost_known=False,
                                note="observation_publish_failed_response_preserved",
                                evidence_ref=self._evidence_ref(resp_path),
                            )
                            try:
                                ledger.append_checked(unc, limits=policy.to_limits())
                            except Exception:  # noqa: BLE001
                                pass
                            raise RealRunnerBlocked(
                                f"Observation publication failed; response preserved: {exc}"
                            ) from exc

                        recs = ledger.load()
                        seq = self._next_seq(recs)
                        fin = self._make_record(
                            seq=seq,
                            observation_id=item.observation_id,
                            reservation_id=reservation_id,
                            dispatch_intent_id=dispatch_intent_id,
                            query_id=item.query_id,
                            model_key=item.model_key,
                            repetition=item.repetition,
                            is_warmup=item.is_warmup,
                            from_state=AttemptReservationState.DISPATCHED,
                            to_state=to_state,
                            reserved_cost_usd="0.000000",
                            committed_estimated_cost_usd="0.000000",
                            cost_known=cost_known,
                            note=failure_note,
                            evidence_ref=self._evidence_ref(obs_path),
                        )
                        try:
                            ledger.append_checked(fin, limits=policy.to_limits())
                        except Exception as exc:
                            raise RealRunnerBlocked(f"Finalization/anchor failure: {exc}") from exc
                        observations.append(obs)
                        # Block subsequent local dispatch on uncertain/observed-unknown outcomes
                        # or pre-dispatch resource/environment failures.
                        if to_state == AttemptReservationState.UNCERTAIN:
                            raise RealRunnerBlocked(
                                f"Blocking after invocation error: {failure_note}"
                            )
                        if (
                            provenance
                            == InvocationProvenanceState.CONFIRMED_NO_TRANSPORT_INVOCATION
                            and (
                                "resource_precheck_failed" in failure_note
                                or "resource_monitor_unavailable" in failure_note
                            )
                        ):
                            raise RealRunnerBlocked(
                                f"Blocking after pre-dispatch resource failure: {failure_note}"
                            )
                        continue

                    assert resp is not None
                    # Validate response identity
                    identity_failure_class: RealExecutionFailureClass | None = None
                    if resp.actual_model_id and resp.actual_model_id != pin.provider_model_id:
                        identity_failure_class = (
                            RealExecutionFailureClass.PROVIDER_MODEL_IDENTITY_MISMATCH
                        )
                        resp = RealTransportResponse(
                            success=False,
                            failure_code=FailureCode.SERVED_MODEL_MISMATCH,
                            diagnostic_reason="model_identity_mismatch",
                            http_status_code=resp.http_status_code,
                            response_text=resp.response_text,
                            actual_model_id=resp.actual_model_id,
                            model_digest=resp.model_digest,
                            usage_prompt=resp.usage_prompt,
                            usage_completion=resp.usage_completion,
                            provider_reported_cost_usd=resp.provider_reported_cost_usd,
                        )
                    if resp.model_digest and resp.model_digest != pin.model_digest:
                        identity_failure_class = (
                            RealExecutionFailureClass.PROVIDER_MODEL_IDENTITY_MISMATCH
                        )
                        resp = RealTransportResponse(
                            success=False,
                            failure_code=FailureCode.SERVED_MODEL_MISMATCH,
                            diagnostic_reason="model_digest_mismatch",
                            http_status_code=resp.http_status_code,
                            response_text=resp.response_text,
                            actual_model_id=resp.actual_model_id,
                            model_digest=resp.model_digest,
                            usage_prompt=resp.usage_prompt,
                            usage_completion=resp.usage_completion,
                            provider_reported_cost_usd=resp.provider_reported_cost_usd,
                        )

                    # Step 13 persist immutable response evidence
                    resp_failure_class = identity_failure_class
                    if resp.success and (
                        resp.usage_prompt is None or resp.usage_completion is None
                    ):
                        resp_failure_class = RealExecutionFailureClass.MISSING_USAGE
                        resp = RealTransportResponse(
                            success=False,
                            failure_code=FailureCode.INVALID_RESPONSE,
                            diagnostic_reason="missing_usage",
                            http_status_code=resp.http_status_code,
                            response_text=resp.response_text,
                            actual_model_id=resp.actual_model_id,
                            model_digest=resp.model_digest,
                            usage_prompt=resp.usage_prompt,
                            usage_completion=resp.usage_completion,
                            provider_reported_cost_usd=resp.provider_reported_cost_usd,
                            latency_ms=resp.latency_ms,
                        )
                    if not resp.success and resp_failure_class is None:
                        if resp.failure_code == FailureCode.INVALID_RESPONSE:
                            if resp.diagnostic_reason == "empty_response":
                                resp_failure_class = RealExecutionFailureClass.EMPTY_RESPONSE
                            else:
                                resp_failure_class = RealExecutionFailureClass.INVALID_RESPONSE
                        elif resp.failure_code == FailureCode.TIMEOUT:
                            resp_failure_class = RealExecutionFailureClass.TIMEOUT
                        elif resp.failure_code in {
                            FailureCode.INVALID_CREDENTIAL,
                            FailureCode.PERMISSION_DENIED,
                        }:
                            resp_failure_class = RealExecutionFailureClass.AUTHENTICATION_FAILURE
                        elif resp.failure_code == FailureCode.RATE_LIMITING:
                            resp_failure_class = RealExecutionFailureClass.RATE_LIMITING
                        elif resp.failure_code == FailureCode.SERVED_MODEL_MISMATCH:
                            resp_failure_class = (
                                RealExecutionFailureClass.PROVIDER_MODEL_IDENTITY_MISMATCH
                            )
                        else:
                            resp_failure_class = RealExecutionFailureClass.CONNECTION_FAILURE
                    provenance = InvocationProvenanceState.RESPONSE_OBSERVED
                    resp_path = self._response_path(item.observation_id)
                    resp_payload = {
                        "observation_id": item.observation_id,
                        "reservation_id": reservation_id,
                        "dispatch_intent_id": dispatch_intent_id,
                        "experiment_id": self.manifest.experiment_id,
                        "query_id": item.query_id,
                        "model_key": item.model_key,
                        "provider": item.provider.value,
                        "execution_mode": EvidenceMode.REAL.value,
                        "execution_purpose": self.manifest.execution_purpose,
                        "evidence_provenance": (
                            success_evidence if resp.success else failure_evidence
                        ).value,
                        "failure_class": resp_failure_class.value if resp_failure_class else None,
                        "invocation_provenance": provenance.value,
                        "success": resp.success,
                        "response_text": resp.response_text,
                        "failure_code": resp.failure_code.value if resp.failure_code else None,
                        "diagnostic_reason": resp.diagnostic_reason,
                        "http_status_code": resp.http_status_code,
                        "actual_model_id": resp.actual_model_id,
                        "model_digest": resp.model_digest,
                        "usage": {"prompt": resp.usage_prompt, "completion": resp.usage_completion},
                        "provider_reported_cost_usd": resp.provider_reported_cost_usd,
                        "started_at_utc": start.isoformat(),
                        "ended_at_utc": end_ts.isoformat(),
                    }
                    try:
                        resp_sha = self._write_immutable_json(resp_path, resp_payload)
                    except Exception as exc:
                        # response publication failure - mark uncertain, block
                        recs = ledger.load()
                        seq = self._next_seq(recs)
                        unc = self._make_record(
                            seq=seq,
                            observation_id=item.observation_id,
                            reservation_id=reservation_id,
                            dispatch_intent_id=dispatch_intent_id,
                            query_id=item.query_id,
                            model_key=item.model_key,
                            repetition=item.repetition,
                            is_warmup=item.is_warmup,
                            from_state=AttemptReservationState.DISPATCHED,
                            to_state=AttemptReservationState.UNCERTAIN,
                            reserved_cost_usd="0.000000",
                            committed_estimated_cost_usd="0.000000",
                            note="response_publish_failed",
                        )
                        try:
                            ledger.append_checked(unc, limits=policy.to_limits())
                        except Exception:  # noqa: BLE001
                            pass
                        raise RealRunnerBlocked(f"Response publication failed: {exc}") from exc

                    # Step 14 persist normalized observation
                    status = (
                        ObservationStatus.SUCCESS if resp.success else ObservationStatus.FAILURE
                    )
                    failure_code = resp.failure_code if not resp.success else None
                    obs = ExecutionObservation.build(
                        observation_id=item.observation_id,
                        experiment_id=self.manifest.experiment_id,
                        query_id=item.query_id,
                        repetition=item.repetition,
                        requested_model_key=item.model_key,
                        requested_provider=item.provider,
                        actual_provider=item.provider
                        if resp.success or resp.actual_model_id
                        else None,
                        actual_served_model_id=resp.actual_model_id,
                        model_digest=resp.model_digest,
                        execution_mode=EvidenceMode.REAL,
                        execution_purpose=self.manifest.execution_purpose,
                        evidence_class=success_evidence if resp.success else failure_evidence,
                        started_at_utc=start,
                        ended_at_utc=end_ts,
                        end_to_end_latency_ms=resp.latency_ms,
                        usage=TokenUsage(
                            input_tokens=resp.usage_prompt,
                            output_tokens=resp.usage_completion,
                            total_tokens=(
                                (resp.usage_prompt or 0) + (resp.usage_completion or 0)
                                if resp.usage_prompt is not None
                                or resp.usage_completion is not None
                                else None
                            ),
                        ),
                        estimated_cost=None,
                        provider_reported_cost=(
                            CostEstimate(
                                amount=Decimal(resp.provider_reported_cost_usd),
                                source="provider-reported",
                                currency="USD",
                                basis="provider-reported",
                            )
                            if resp.provider_reported_cost_usd
                            else None
                        ),
                        status=status,
                        failure_code=failure_code,
                        http_status_code=resp.http_status_code,
                        diagnostic_reason=resp.diagnostic_reason,
                        response_artifact_ref=self._evidence_ref(resp_path),
                        response_sha256=resp_sha,
                        config_hash=hashlib.sha256(
                            f"{self.manifest.checksum_sha256}:{self.binding.checksum_sha256}".encode()
                        ).hexdigest(),
                    )
                    obs_path = self._observation_path(item.observation_id)
                    try:
                        self._write_immutable_json(obs_path, obs.model_dump(mode="json"))
                    except Exception as exc:
                        # response published, observation publish failed: preserve response, block
                        recs = ledger.load()
                        seq = self._next_seq(recs)
                        unc = self._make_record(
                            seq=seq,
                            observation_id=item.observation_id,
                            reservation_id=reservation_id,
                            dispatch_intent_id=dispatch_intent_id,
                            query_id=item.query_id,
                            model_key=item.model_key,
                            repetition=item.repetition,
                            is_warmup=item.is_warmup,
                            from_state=AttemptReservationState.DISPATCHED,
                            to_state=AttemptReservationState.UNCERTAIN,
                            reserved_cost_usd="0.000000",
                            committed_estimated_cost_usd="0.000000",
                            note="observation_publish_failed_response_preserved",
                            evidence_ref=self._evidence_ref(resp_path),
                        )
                        try:
                            ledger.append_checked(unc, limits=policy.to_limits())
                        except Exception:  # noqa: BLE001
                            pass
                        raise RealRunnerBlocked(
                            f"Observation publication failed; response preserved: {exc}"
                        ) from exc

                    # Step 15 finalize accounting
                    recs = ledger.load()
                    seq = self._next_seq(recs)
                    fin_state = (
                        AttemptReservationState.COMPLETED
                        if resp.success
                        else AttemptReservationState.FAILED
                    )
                    fin = self._make_record(
                        seq=seq,
                        observation_id=item.observation_id,
                        reservation_id=reservation_id,
                        dispatch_intent_id=dispatch_intent_id,
                        query_id=item.query_id,
                        model_key=item.model_key,
                        repetition=item.repetition,
                        is_warmup=item.is_warmup,
                        from_state=AttemptReservationState.DISPATCHED,
                        to_state=fin_state,
                        reserved_cost_usd="0.000000",
                        committed_estimated_cost_usd="0.000000",
                        actual_billed_cost_usd=resp.provider_reported_cost_usd,
                        note="stage:accounting_finalized",
                        evidence_ref=self._evidence_ref(obs_path),
                    )
                    try:
                        ledger.append_checked(fin, limits=policy.to_limits())
                    except Exception as exc:
                        # Step 16 failure: block further, no append through inconsistent state
                        raise RealRunnerBlocked(f"Finalization/anchor failure: {exc}") from exc

                    observations.append(obs)

        return RealRunnerSummary(ok=True, observations=tuple(observations))
