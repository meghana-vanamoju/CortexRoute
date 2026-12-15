"""Mock-only authorized research runner (Stage 4B.2B).

This runner coordinates strict offline preflight, deterministic scheduling,
authoritative accounting, durable dispatch intent, and deterministic mock
execution. It never performs real provider dispatch, authentication, inference,
or API spending.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from cortexroute.domain import CostEstimate, FailureCode, ProviderName, TokenUsage
from cortexroute.research.harness.accounting import (
    AccountingLedger,
    AccountingPolicyBinding,
    AccountingRecord,
)
from cortexroute.research.harness.authorization import (
    ResearchExecutionAuthorization,
    validate_authorization_for_manifest,
)
from cortexroute.research.harness.manifest_binding import (
    ExperimentInputBinding,
    ValidatedInputSnapshot,
    load_and_validate_bound_inputs,
)
from cortexroute.research.harness.preflight import run_offline_preflight
from cortexroute.research.harness.recovery import RecoveryInspector
from cortexroute.research.harness.resume import observation_key
from cortexroute.research.ids import sha256_hex
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    EvidenceMode,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.manifest import ExperimentManifest
from cortexroute.research.schemas.observation import ExecutionObservation
from cortexroute.research.storage import atomic_write_json_safe

MOCK_ONLY_EXECUTION_MODES: frozenset[EvidenceMode] = frozenset(
    {EvidenceMode.SIMULATION, EvidenceMode.MOCK}
)


class AuthorizedRunnerError(RuntimeError):
    """Base error for mock-only authorized runner."""


@dataclass(frozen=True)
class MockExecutionRequest:
    experiment_id: str
    query_id: str
    model_key: str
    repetition: int
    is_warmup: bool
    config_hash: str
    observation_key: str
    prompt_text: str
    max_output_tokens: int
    timeout_seconds: float


@dataclass(frozen=True)
class MockExecutionResult:
    """Declarative synthetic outcome. No executable behavior."""

    success: bool
    failure_code: FailureCode | None = None
    diagnostic_reason: str | None = None
    http_status_code: int | None = None
    usage_prompt: int | None = None
    usage_completion: int | None = None
    response_text: str = ""
    synthetic_latency_ms: float = 0.0
    synthetic_cost_usd: str | None = None
    cost_known: bool = True
    # Declarative control: "cancelled" simulates cancellation during invocation.
    cancelled: bool = False
    # Declarative fault injection: raise a controlled exception type (no arbitrary code).
    # Supported: "RuntimeError", "TimeoutError", "ConnectionError", "ValueError".
    raise_exception: str | None = None
    raise_message: str = "synthetic fault"


class DeterministicMockExecutor:
    """Internally controlled, data-only mock executor.

    This is not an extension point for arbitrary code. Outcomes are declarative
    MockExecutionResult records consumed in order.
    """

    __slots__ = ("_index", "_outcomes", "calls", "name")

    def __init__(self, outcomes: tuple[MockExecutionResult, ...] | list[MockExecutionResult] = ()):
        self._outcomes = tuple(outcomes)
        self._index = 0
        self.calls: list[MockExecutionRequest] = []
        self.name = "deterministic_mock"

    @property
    def outcomes(self) -> tuple[MockExecutionResult, ...]:
        return self._outcomes

    def execute(self, request: MockExecutionRequest) -> MockExecutionResult:
        self.calls.append(request)
        if self._index < len(self._outcomes):
            result = self._outcomes[self._index]
            self._index += 1
            if result.raise_exception:
                exc_map = {
                    "RuntimeError": RuntimeError,
                    "TimeoutError": TimeoutError,
                    "ConnectionError": ConnectionError,
                    "ValueError": ValueError,
                    "OSError": OSError,
                }
                exc_cls = exc_map.get(result.raise_exception)
                if exc_cls is None:
                    raise AuthorizedRunnerError(
                        f"Unsupported declarative mock exception: {result.raise_exception}"
                    )
                raise exc_cls(result.raise_message)
            return result
        return MockExecutionResult(
            success=True,
            response_text="ok",
            usage_prompt=1,
            usage_completion=1,
            synthetic_latency_ms=1.0,
            synthetic_cost_usd="0.000100",
        )


@dataclass(frozen=True)
class ScheduledAttempt:
    query_id: str
    model_key: str
    repetition: int
    is_warmup: bool
    config_hash: str
    observation_key: str


@dataclass(frozen=True)
class RunnerStopReason:
    code: str
    message: str


@dataclass(frozen=True)
class RunnerSummary:
    ok: bool
    stop_reason: RunnerStopReason | None
    scheduled: int
    completed: int
    failed: int
    uncertain: int
    observations: tuple[ExecutionObservation, ...]


def _utc_now(clock: Callable[[], datetime] | None = None) -> datetime:
    now = clock() if clock is not None else datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


@contextmanager
def _mock_network_blocked() -> Iterator[None]:
    """Best-effort cooperative network block for deterministic mock execution.

    This is a cooperative guard for mock-only runs, not a sandbox.
    """
    import socket as _socket

    real_socket = _socket.socket
    real_create_connection = _socket.create_connection

    def _blocked(*args: object, **kwargs: object) -> object:
        raise RuntimeError("Network access blocked during mock execution")

    setattr(_socket, "socket", _blocked)  # noqa: B010
    setattr(_socket, "create_connection", _blocked)  # noqa: B010
    try:
        yield
    finally:
        setattr(_socket, "socket", real_socket)  # noqa: B010
        setattr(_socket, "create_connection", real_create_connection)  # noqa: B010


class AuthorizedResearchRunner:
    """Mock-only authorized research runner. Never performs real dispatch."""

    def __init__(
        self,
        *,
        manifest: ExperimentManifest,
        binding: ExperimentInputBinding,
        authorization: ResearchExecutionAuthorization,
        dataset_base_dir: Path,
        evidence_root: Path,
        repo_root: Path | None = None,
        ledger_path: Path,
        mock_outcomes: Sequence[MockExecutionResult] | None = None,
        executor: DeterministicMockExecutor | None = None,
        adapter: object | None = None,
        anchor_path: Path | None = None,
        clock: Callable[[], datetime] | None = None,
        now_utc: datetime | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.manifest = manifest
        self.binding = binding
        self.authorization = authorization
        self.dataset_base_dir = dataset_base_dir
        self.evidence_root = evidence_root
        self.repo_root = repo_root
        self.ledger_path = ledger_path
        self.executor = self._resolve_executor(
            mock_outcomes=mock_outcomes, executor=executor, adapter=adapter
        )
        self.anchor_path = anchor_path
        self.clock = clock or (lambda: datetime.now(UTC))
        self._now_utc = now_utc
        self.cancel_check = cancel_check or (lambda: False)
        strict_integrity = anchor_path is not None
        self.ledger = AccountingLedger(
            ledger_path, anchor_path=anchor_path, strict_integrity=strict_integrity
        )
        self._validated = False
        self._snapshot: ValidatedInputSnapshot | None = None

    @staticmethod
    def _resolve_executor(
        *,
        mock_outcomes: Sequence[MockExecutionResult] | None,
        executor: DeterministicMockExecutor | None,
        adapter: object | None,
    ) -> DeterministicMockExecutor:
        provided = [
            name
            for name, value in (
                ("mock_outcomes", mock_outcomes),
                ("executor", executor),
                ("adapter", adapter),
            )
            if value is not None
        ]
        if len(provided) > 1:
            raise AuthorizedRunnerError(
                "Provide exactly one of mock_outcomes, executor, or adapter"
            )
        if mock_outcomes is not None:
            if not isinstance(mock_outcomes, (list, tuple)):
                raise AuthorizedRunnerError(
                    "mock_outcomes must be a sequence of MockExecutionResult"
                )
            outcomes: list[MockExecutionResult] = []
            for i, item in enumerate(mock_outcomes):
                if not isinstance(item, MockExecutionResult):
                    raise AuthorizedRunnerError(
                        f"mock_outcomes[{i}] must be MockExecutionResult, got {type(item).__name__}"
                    )
                outcomes.append(item)
            return DeterministicMockExecutor(outcomes)
        if executor is not None:
            if not isinstance(executor, DeterministicMockExecutor):
                raise AuthorizedRunnerError(
                    "Only internally controlled DeterministicMockExecutor is allowed"
                )
            if getattr(executor.execute, "__func__", None) is not DeterministicMockExecutor.execute:
                raise AuthorizedRunnerError("Custom executor execute() overrides are not allowed")
            return executor
        if adapter is not None:
            if isinstance(adapter, DeterministicMockExecutor):
                if (
                    getattr(adapter.execute, "__func__", None)
                    is not DeterministicMockExecutor.execute
                ):
                    raise AuthorizedRunnerError(
                        "Custom executor execute() overrides are not allowed"
                    )
                return adapter
            raise AuthorizedRunnerError(
                "Arbitrary adapters are not allowed; "
                "use declarative mock_outcomes or DeterministicMockExecutor"
            )
        return DeterministicMockExecutor()

    def _now(self) -> datetime:
        return _utc_now(self.clock)

    @staticmethod
    def _is_anchor_integrity_error(exc: Exception) -> bool:
        msg = str(exc)
        return (
            "Anchor verification failed" in msg
            or "Anchor advancement" in msg
            or ("anchor" in msg.lower() and "integrity" in msg.lower())
        )

    def _require_mock_only(self) -> None:
        if self.manifest.execution_mode is EvidenceMode.REAL:
            raise AuthorizedRunnerError("REAL execution mode rejected")
        if self.manifest.execution_mode not in MOCK_ONLY_EXECUTION_MODES:
            raise AuthorizedRunnerError(
                f"Unsupported execution mode: {self.manifest.execution_mode}"
            )
        if self.authorization.allow_real_execution:
            raise AuthorizedRunnerError("Real-execution authorization not allowed for mock runner")
        if not bool(getattr(self.authorization, "mock_execution_only", False)):
            raise AuthorizedRunnerError("Mock-only authorization required")
        if not bool(getattr(self.authorization, "mock_execution_authorized", False)):
            raise AuthorizedRunnerError("Affirmative mock execution authorization required")
        if not isinstance(self.executor, DeterministicMockExecutor):
            raise AuthorizedRunnerError(
                "Only internally controlled deterministic mock executor is allowed"
            )
        if (
            getattr(self.executor.execute, "__func__", None)
            is not DeterministicMockExecutor.execute
        ):
            raise AuthorizedRunnerError("Custom executor execute() overrides are not allowed")

    def _preflight(self) -> None:
        self._require_mock_only()
        if self.authorization.allow_real_execution:
            # mock-only runner must not consume a real-execution authorization
            raise AuthorizedRunnerError("Real-execution authorization not allowed for mock runner")
        result = run_offline_preflight(
            manifest=self.manifest,
            binding=self.binding,
            authorization=self.authorization,
            dataset_base_dir=self.dataset_base_dir,
            evidence_root=self.evidence_root,
            repo_root=self.repo_root,
            now_utc=self._now(),
            strict_empirical=True,
            ledger_path=self.ledger_path,
            expected_accounting_policy=AccountingPolicyBinding.from_authorization(
                manifest=self.manifest, binding=self.binding, authorization=self.authorization
            ),
            anchor_path=self.anchor_path,
            strict_integrity=self.anchor_path is not None,
        )
        if not result.ok:
            raise AuthorizedRunnerError(f"Preflight failed: {[i.code for i in result.issues]}")
        self._validated = True

    def _load_and_validate_context(self) -> tuple[ValidatedInputSnapshot, AccountingPolicyBinding]:
        self._require_mock_only()
        now = self._now()
        validate_authorization_for_manifest(
            self.authorization,
            self.manifest,
            binding_sha256=self.binding.checksum_sha256,
            query_dataset_sha256=self.binding.query_dataset_sha256,
            annotation_dataset_sha256=self.binding.annotation_dataset_sha256,
            approved_evidence_root=self.evidence_root,
            now_utc=now,
        )
        snap = load_and_validate_bound_inputs(
            manifest=self.manifest,
            binding=self.binding,
            base_dir=self.dataset_base_dir,
            strict_report_binding=True,
            allow_human_approved_ai=(
                self.binding.dataset_provenance.declared_source_type.value == "human_approved"
            ),
        )
        policy = AccountingPolicyBinding.from_authorization(
            manifest=self.manifest, binding=self.binding, authorization=self.authorization
        )
        self.ledger.bind_authorized(policy)
        self._snapshot = snap
        return snap, policy

    def build_schedule(self) -> list[ScheduledAttempt]:
        if self._snapshot is None:
            self._load_and_validate_context()
        snap = self._snapshot
        assert snap is not None
        attempts: list[ScheduledAttempt] = []
        # warm-up: deterministic, separate from evaluation. Use configured count only.
        configured_warmups = int(getattr(self.binding, "configured_warmup_requests", 0) or 0)
        max_warmups = int(getattr(self.binding, "warmup_allowance", 0) or 0)
        auth_warmups = int(getattr(self.authorization, "approved_warmup_requests", 0) or 0)
        if configured_warmups > max_warmups or configured_warmups > auth_warmups:
            raise AuthorizedRunnerError("Configured warm-ups exceed authorized allowance")
        warmup_remaining = configured_warmups
        if warmup_remaining > 0:
            q0 = snap.queries[0]
            for model_key in self.manifest.allowed_models:
                for w in range(1, warmup_remaining + 1):
                    cfg = {
                        "experiment_id": self.manifest.experiment_id,
                        "query_id": q0.query_id,
                        "model_key": model_key,
                        "repetition": w,
                        "warmup": True,
                        "manifest_checksum": self.manifest.checksum_sha256,
                        "binding_checksum": self.binding.checksum_sha256,
                    }
                    cfg_hash = sha256_hex(cfg)
                    obs_key = observation_key(
                        self.manifest.experiment_id, q0.query_id, model_key, w, cfg_hash
                    )
                    attempts.append(
                        ScheduledAttempt(
                            query_id=q0.query_id,
                            model_key=model_key,
                            repetition=w,
                            is_warmup=True,
                            config_hash=cfg_hash,
                            observation_key=obs_key,
                        )
                    )
        for rep in range(1, self.manifest.repetitions + 1):
            for model_key in self.manifest.allowed_models:
                for q in snap.queries:
                    cfg = {
                        "experiment_id": self.manifest.experiment_id,
                        "query_id": q.query_id,
                        "model_key": model_key,
                        "repetition": rep,
                        "warmup": False,
                        "manifest_checksum": self.manifest.checksum_sha256,
                        "binding_checksum": self.binding.checksum_sha256,
                    }
                    cfg_hash = sha256_hex(cfg)
                    obs_key = observation_key(
                        self.manifest.experiment_id, q.query_id, model_key, rep, cfg_hash
                    )
                    attempts.append(
                        ScheduledAttempt(
                            query_id=q.query_id,
                            model_key=model_key,
                            repetition=rep,
                            is_warmup=False,
                            config_hash=cfg_hash,
                            observation_key=obs_key,
                        )
                    )
        return attempts

    def _evidence_path(self, observation_id: str) -> Path:
        safe = observation_id.replace("/", "_")
        return self.evidence_root / self.manifest.experiment_id / f"{safe}.json"

    def _next_seq(self, recs: list[AccountingRecord]) -> int:
        return (recs[-1].seq + 1) if recs else 1

    def _make_record(
        self,
        *,
        seq: int,
        tx: str,
        attempt: ScheduledAttempt,
        from_state: AttemptReservationState | None,
        to_state: AttemptReservationState,
        reserved_cost_usd: str = "0.000000",
        committed_estimated_cost_usd: str = "0.000000",
        cost_known: bool = True,
        evidence_ref: str | None = None,
        note: str | None = None,
    ) -> AccountingRecord:
        return AccountingRecord.build(
            seq=seq,
            transaction_id=tx,
            experiment_id=self.manifest.experiment_id,
            reservation_id=f"res-{attempt.observation_key[:24]}",
            observation_key=attempt.observation_key,
            query_id=attempt.query_id,
            model_key=attempt.model_key,
            repetition=attempt.repetition,
            is_warmup=attempt.is_warmup,
            is_evaluation=not attempt.is_warmup,
            from_state=from_state,
            to_state=to_state,
            reserved_cost_usd=reserved_cost_usd,
            committed_estimated_cost_usd=committed_estimated_cost_usd,
            cost_known=cost_known,
            evidence_ref=evidence_ref,
            note=note,
            created_at_utc=self._now(),
        )

    def _append(self, rec: AccountingRecord, policy: AccountingPolicyBinding) -> None:
        self.ledger.append_checked(rec, limits=policy.to_limits())

    def _recovery_check(self, policy: AccountingPolicyBinding) -> None:
        report = RecoveryInspector(
            ledger_path=self.ledger_path,
            evidence_root=self.evidence_root,
            expected_policy=policy,
            experiment_id=self.manifest.experiment_id,
        ).inspect()
        if report.blocked:
            codes = [f.code for f in report.findings]
            codes += [f.code for a in report.attempts for f in a.findings if a.blocked]
            raise AuthorizedRunnerError(f"Recovery blocked: {sorted(set(codes))[:10]}")

    def run(self) -> RunnerSummary:
        self._preflight()
        _snap, policy = self._load_and_validate_context()
        self._recovery_check(policy)
        schedule = self.build_schedule()
        observations: list[ExecutionObservation] = []
        completed = failed = uncertain = 0

        for attempt in schedule:
            if self.cancel_check():
                return RunnerSummary(
                    False,
                    RunnerStopReason("cancelled", "Cancelled before invocation"),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )
            # conservative restart: if observation already exists or uncertain, stop/fail closed
            recs = self.ledger.load()
            latest = self.ledger.latest_state_by_observation_key(recs)
            state = latest.get(attempt.observation_key)
            if state in {
                AttemptReservationState.COMPLETED,
                AttemptReservationState.FAILED,
                AttemptReservationState.RECONCILED,
            }:
                continue
            if state == AttemptReservationState.UNCERTAIN:
                return RunnerSummary(
                    False,
                    RunnerStopReason(
                        "uncertain_observation",
                        "Existing uncertain observation requires reconciliation",
                    ),
                    len(schedule),
                    completed,
                    failed,
                    uncertain + 1,
                    tuple(observations),
                )
            if state in {AttemptReservationState.RESERVED, AttemptReservationState.DISPATCHED}:
                return RunnerSummary(
                    False,
                    RunnerStopReason(
                        "inflight_observation",
                        "Existing inflight observation requires reconciliation",
                    ),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # Revalidate before reservation/dispatch
            try:
                self._load_and_validate_context()
            except Exception as exc:  # noqa: BLE001
                return RunnerSummary(
                    False,
                    RunnerStopReason("context_invalid", str(exc)),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )
            if self.cancel_check():
                return RunnerSummary(
                    False,
                    RunnerStopReason("cancelled", "Cancelled before invocation"),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # Reserve
            try:
                recs = self.ledger.load()
                seq = self._next_seq(recs)
                reserved = self._make_record(
                    seq=seq,
                    tx=f"tx-{attempt.observation_key[:20]}-reserve",
                    attempt=attempt,
                    from_state=None,
                    to_state=AttemptReservationState.RESERVED,
                    reserved_cost_usd="0.000100",
                    note="stage:reserved",
                )
                self._append(reserved, policy)
            except Exception as exc:  # noqa: BLE001
                return RunnerSummary(
                    False,
                    RunnerStopReason("reservation_failed", str(exc)),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # Dispatch intent recorded (durable) before adapter invocation
            try:
                recs = self.ledger.load()
                seq = self._next_seq(recs)
                intent = self._make_record(
                    seq=seq,
                    tx=f"tx-{attempt.observation_key[:20]}-intent",
                    attempt=attempt,
                    from_state=AttemptReservationState.RESERVED,
                    to_state=AttemptReservationState.DISPATCHED,
                    reserved_cost_usd="0.000000",
                    note="stage:dispatch_intent_recorded",
                )
                self._append(intent, policy)
            except Exception as exc:  # noqa: BLE001
                uncertain += 1
                return RunnerSummary(
                    False,
                    RunnerStopReason("dispatch_intent_failed", str(exc)),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # Invoke deterministic mock executor (data-only, no arbitrary code).
            try:
                req = MockExecutionRequest(
                    experiment_id=self.manifest.experiment_id,
                    query_id=attempt.query_id,
                    model_key=attempt.model_key,
                    repetition=attempt.repetition,
                    is_warmup=attempt.is_warmup,
                    config_hash=attempt.config_hash,
                    observation_key=attempt.observation_key,
                    prompt_text="",
                    max_output_tokens=self.manifest.limits.max_output_tokens,
                    timeout_seconds=self.manifest.limits.timeout_seconds,
                )
                with _mock_network_blocked():
                    result = self.executor.execute(req)
                if bool(getattr(result, "cancelled", False)) or self.cancel_check():
                    recs = self.ledger.load()
                    seq = self._next_seq(recs)
                    rec = self._make_record(
                        seq=seq,
                        tx=f"tx-{attempt.observation_key[:20]}-cancelled",
                        attempt=attempt,
                        from_state=AttemptReservationState.DISPATCHED,
                        to_state=AttemptReservationState.UNCERTAIN,
                        reserved_cost_usd="0.000000",
                        cost_known=False,
                        note="stage:cancelled_during_invocation",
                    )
                    self._append(rec, policy)
                    uncertain += 1
                    return RunnerSummary(
                        False,
                        RunnerStopReason("cancelled", "Cancelled during mock invocation"),
                        len(schedule),
                        completed,
                        failed,
                        uncertain,
                        tuple(observations),
                    )
            except Exception as exc:  # noqa: BLE001
                # Adapter exception after durable intent: mark uncertain/fail conservatively
                try:
                    recs = self.ledger.load()
                    seq = self._next_seq(recs)
                    rec = self._make_record(
                        seq=seq,
                        tx=f"tx-{attempt.observation_key[:20]}-uncertain",
                        attempt=attempt,
                        from_state=AttemptReservationState.DISPATCHED,
                        to_state=AttemptReservationState.UNCERTAIN,
                        reserved_cost_usd="0.000000",
                        cost_known=False,
                        note="stage:adapter_exception_uncertain",
                    )
                    self._append(rec, policy)
                    uncertain += 1
                except Exception as append_exc:  # noqa: BLE001
                    if self._is_anchor_integrity_error(append_exc):
                        return RunnerSummary(
                            False,
                            RunnerStopReason("anchor_integrity_error", str(append_exc)),
                            len(schedule),
                            completed,
                            failed,
                            uncertain,
                            tuple(observations),
                        )
                    uncertain += 1
                return RunnerSummary(
                    False,
                    RunnerStopReason("adapter_exception", str(exc)),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # Build observation
            obs_id = f"obs-{attempt.observation_key[:24]}"
            ended = self._now()
            started = ended
            status = ObservationStatus.SUCCESS if result.success else ObservationStatus.FAILURE
            obs = ExecutionObservation.build(
                observation_id=obs_id,
                experiment_id=self.manifest.experiment_id,
                query_id=attempt.query_id,
                repetition=attempt.repetition,
                requested_model_key=attempt.model_key,
                requested_provider=ProviderName(attempt.model_key.split("/", 1)[0]),
                execution_mode=self.manifest.execution_mode,
                evidence_class=ObservationEvidenceClass.SIMULATED
                if self.manifest.execution_mode is EvidenceMode.SIMULATION
                else ObservationEvidenceClass.MOCK_VERIFIED,
                started_at_utc=started,
                ended_at_utc=ended,
                end_to_end_latency_ms=float(result.synthetic_latency_ms),
                usage=TokenUsage(
                    input_tokens=int(result.usage_prompt or 0),
                    output_tokens=int(result.usage_completion or 0),
                    total_tokens=int((result.usage_prompt or 0) + (result.usage_completion or 0)),
                ),
                estimated_cost=CostEstimate(
                    amount=Decimal(result.synthetic_cost_usd or "0"),
                    currency="USD",
                    source="synthetic",
                    basis="mock-only development fixture",
                )
                if result.synthetic_cost_usd is not None
                else None,
                status=status,
                failure_code=result.failure_code if not result.success else None,
                http_status_code=result.http_status_code,
                diagnostic_reason=result.diagnostic_reason,
                config_hash=attempt.config_hash,
                response_artifact_ref=str(
                    self._evidence_path(obs_id).relative_to(self.evidence_root)
                ),
            )

            # Persist evidence: 1) response artifact, 2) observation, 3) accounting finalized later.
            response_ref = ""
            obs_ref = ""
            try:
                resp_dir = self.evidence_root / self.manifest.experiment_id / "responses"
                obs_dir = self.evidence_root / self.manifest.experiment_id / "observations"
                resp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                obs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                try:
                    os.chmod(resp_dir, 0o700)
                    os.chmod(obs_dir, 0o700)
                except OSError:
                    pass
                resp_path = resp_dir / f"{obs_id}.response.json"
                obs_path = obs_dir / f"{obs_id}.observation.json"
                response_payload = {
                    "schema_version": "1.0",
                    "artifact_type": "synthetic_response",
                    "experiment_id": self.manifest.experiment_id,
                    "observation_id": obs_id,
                    "reservation_id": f"res-{attempt.observation_key[:24]}",
                    "observation_key": attempt.observation_key,
                    "query_id": attempt.query_id,
                    "model_key": attempt.model_key,
                    "execution_mode": self.manifest.execution_mode.value,
                    "evidence_provenance": obs.evidence_class.value,
                    "response_text": result.response_text,
                    "usage": {
                        "prompt": result.usage_prompt,
                        "completion": result.usage_completion,
                    },
                    "synthetic_latency_ms": float(result.synthetic_latency_ms),
                    "synthetic_cost_usd": result.synthetic_cost_usd,
                    "cost_known": bool(result.cost_known),
                    "success": bool(result.success),
                }
                atomic_write_json_safe(resp_path, response_payload, overwrite=False)
                response_ref = str(resp_path.relative_to(self.evidence_root))
                # Observation links response artifact
                obs_payload = obs.model_dump(mode="json")
                obs_payload["response_artifact_ref"] = response_ref
                # recompute checksum after ref update
                from cortexroute.research.ids import record_checksum

                obs_payload["checksum_sha256"] = "0" * 64
                obs_payload["checksum_sha256"] = record_checksum(obs_payload)
                atomic_write_json_safe(obs_path, obs_payload, overwrite=False)
                obs_ref = str(obs_path.relative_to(self.evidence_root))
            except Exception as exc:  # noqa: BLE001
                try:
                    recs = self.ledger.load()
                    seq = self._next_seq(recs)
                    rec = self._make_record(
                        seq=seq,
                        tx=f"tx-{attempt.observation_key[:20]}-uncertain-evidence",
                        attempt=attempt,
                        from_state=AttemptReservationState.DISPATCHED,
                        to_state=AttemptReservationState.UNCERTAIN,
                        reserved_cost_usd="0.000000",
                        cost_known=False,
                        evidence_ref=response_ref or None,
                        note=f"stage:evidence_persist_failed:{type(exc).__name__}",
                    )
                    self._append(rec, policy)
                    uncertain += 1
                except Exception as append_exc:  # noqa: BLE001
                    if self._is_anchor_integrity_error(append_exc):
                        return RunnerSummary(
                            False,
                            RunnerStopReason("anchor_integrity_error", str(append_exc)),
                            len(schedule),
                            completed,
                            failed,
                            uncertain,
                            tuple(observations),
                        )
                    uncertain += 1
                return RunnerSummary(
                    False,
                    RunnerStopReason("evidence_persist_failed", str(exc)),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # Finalize accounting
            try:
                recs = self.ledger.load()
                seq = self._next_seq(recs)
                final_state = (
                    AttemptReservationState.COMPLETED
                    if result.success
                    else AttemptReservationState.FAILED
                )
                rec = self._make_record(
                    seq=seq,
                    tx=f"tx-{attempt.observation_key[:20]}-final",
                    attempt=attempt,
                    from_state=AttemptReservationState.DISPATCHED,
                    to_state=final_state,
                    reserved_cost_usd="0.000000",
                    committed_estimated_cost_usd=result.synthetic_cost_usd or "0.000000",
                    cost_known=bool(result.cost_known),
                    evidence_ref=obs_ref or response_ref or None,
                    note="stage:accounting_finalized",
                )
                self._append(rec, policy)
            except Exception as exc:  # noqa: BLE001
                try:
                    recs = self.ledger.load()
                    seq = self._next_seq(recs)
                    rec = self._make_record(
                        seq=seq,
                        tx=f"tx-{attempt.observation_key[:20]}-uncertain-finalize",
                        attempt=attempt,
                        from_state=AttemptReservationState.DISPATCHED,
                        to_state=AttemptReservationState.UNCERTAIN,
                        reserved_cost_usd="0.000000",
                        cost_known=False,
                        note=f"stage:accounting_finalize_failed:{type(exc).__name__}",
                    )
                    self._append(rec, policy)
                except Exception as append_exc:  # noqa: BLE001
                    if self._is_anchor_integrity_error(append_exc):
                        return RunnerSummary(
                            False,
                            RunnerStopReason("anchor_integrity_error", str(append_exc)),
                            len(schedule),
                            completed,
                            failed,
                            uncertain,
                            tuple(observations),
                        )
                uncertain += 1
                return RunnerSummary(
                    False,
                    RunnerStopReason("accounting_finalize_failed", str(exc)),
                    len(schedule),
                    completed,
                    failed,
                    uncertain,
                    tuple(observations),
                )

            # keep in-memory obs consistent with persisted ref
            if response_ref and response_ref != obs.response_artifact_ref:
                obs_data = obs.model_dump(mode="json")
                obs_data["response_artifact_ref"] = response_ref
                obs_data.pop("checksum_sha256", None)
                obs = ExecutionObservation.build(**obs_data)
            observations.append(obs)
            if result.success:
                completed += 1
            else:
                failed += 1

        return RunnerSummary(
            True, None, len(schedule), completed, failed, uncertain, tuple(observations)
        )
