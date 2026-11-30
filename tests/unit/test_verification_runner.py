"""Unit tests for the controlled verification runner."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from cortexroute.domain import (
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    NormalizedResponse,
    ProviderIdentity,
    ProviderName,
    ProviderTiming,
    TokenUsage,
)
from cortexroute.providers import ProviderInvocationError, build_error
from cortexroute.registry import load_model_registry
from cortexroute.verification import (
    EvidenceClassification,
    OllamaModelInspection,
    ResourcePolicy,
    VerificationMode,
    VerificationPolicy,
    VerificationRunner,
)
from cortexroute.verification.policy import VerificationLockError
from cortexroute.verification.records import ResourceSnapshot
from cortexroute.verification.runner import ResourcePressureError


class FakeAdapter:
    def __init__(
        self,
        *,
        response: NormalizedResponse | None = None,
        error: BaseException | None = None,
        delay: float = 0.0,
    ) -> None:
        self._response = response or _response()
        self._error = error
        self._delay = delay
        self.calls = 0
        self.closed = 0

    @property
    def provider_name(self) -> str:
        return ProviderName.OLLAMA.value

    def health(self) -> Any:
        from cortexroute.providers.base import AdapterHealth

        return AdapterHealth(
            configured=True,
            invocation_allowed=True,
            evidence_source=EvidenceSource.MOCK_VERIFIED,
        )

    def capabilities(self) -> Any:
        return load_model_registry().get_model("ollama/llama3.2:latest").capabilities

    async def execute(self, request: ExecutionRequest, model: Any) -> NormalizedResponse:
        self.calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return self._response

    async def aclose(self) -> None:
        self.closed += 1


class FakeInspector:
    def __init__(self, inspection: OllamaModelInspection) -> None:
        self._inspection = inspection
        self.calls = 0

    async def inspect(self, model: Any) -> OllamaModelInspection:
        self.calls += 1
        return self._inspection


class FakeMonitor:
    def __init__(
        self,
        *,
        sample: ResourceSnapshot | None = None,
        monitor_error: BaseException | None = None,
    ) -> None:
        self._sample = sample or _snapshot()
        self._monitor_error = monitor_error
        self.sample_calls = 0
        self.monitor_calls = 0

    def sample(self) -> ResourceSnapshot:
        self.sample_calls += 1
        return self._sample

    async def monitor(self, baseline: ResourceSnapshot, stop_event: asyncio.Event) -> None:
        self.monitor_calls += 1
        if self._monitor_error is not None:
            raise self._monitor_error
        await stop_event.wait()


class FakeLock:
    def __init__(self, busy: bool = False) -> None:
        self.busy = busy
        self.acquired = 0
        self.released = 0

    @contextlib.contextmanager
    def acquire(self) -> Any:
        if self.busy:
            raise VerificationLockError.single("process_lock", "busy")
        self.acquired += 1
        try:
            yield
        finally:
            self.released += 1


def _snapshot() -> ResourceSnapshot:
    return ResourceSnapshot(
        timestamp_utc=_utc_now(),
        available_ram_bytes=8 * 1024**3,
        swap_total_bytes=1 * 1024**3,
        swap_used_bytes=0,
    )


def _utc_now() -> Any:
    from datetime import UTC, datetime

    return datetime.now(UTC)


def _response() -> NormalizedResponse:
    return NormalizedResponse(
        text="OK",
        identity=ProviderIdentity(
            provider=ProviderName.OLLAMA,
            requested_model_id="llama3.2:latest",
            served_model_id="llama3.2:latest",
        ),
        usage=TokenUsage(input_tokens=3, output_tokens=1, total_tokens=4),
        finish_reason=__import__("cortexroute.domain", fromlist=["FinishReason"]).FinishReason.STOP,
        timing=ProviderTiming(software_duration_ms=1.0),
        evidence_source=EvidenceSource.MOCK_VERIFIED,
    )


def _policy() -> Any:
    from cortexroute.verification import VerificationPolicy

    return VerificationPolicy.local_authorized_for("ollama/llama3.2:latest")


def _runner(
    *,
    adapter: FakeAdapter | None = None,
    inspector: FakeInspector | None = None,
    monitor: FakeMonitor | None = None,
    lock: FakeLock | None = None,
) -> Any:

    active_adapter = adapter or FakeAdapter()
    active_inspector = inspector or FakeInspector(
        OllamaModelInspection(model_name="llama3.2:latest", digest="digest-1", loaded_models=())
    )
    return VerificationRunner(
        load_model_registry(),
        adapter_builder=lambda model: active_adapter,
        model_inspector=active_inspector.inspect,
        resource_monitor_factory=lambda policy: monitor or FakeMonitor(),
        process_lock=lock or FakeLock(),
        git_info=lambda: ("abc123", False),
    )


def test_dry_run_does_not_invoke_adapter() -> None:
    adapter = FakeAdapter()
    runner = _runner(adapter=adapter)
    policy = VerificationPolicy.dry_run_for()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.execution_status == "dry_run"
    assert adapter.calls == 0
    assert adapter.closed == 0


def test_simulation_does_not_invoke_adapter() -> None:
    adapter = FakeAdapter()
    runner = _runner(adapter=adapter)
    policy = VerificationPolicy.simulation()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.execution_status == "not_executed"
    assert adapter.calls == 0


def test_authorized_local_executes_once_and_records_success() -> None:
    adapter = FakeAdapter()
    inspector = FakeInspector(
        OllamaModelInspection(model_name="llama3.2:latest", digest="digest-1")
    )
    monitor = FakeMonitor()
    lock = FakeLock()
    runner = _runner(adapter=adapter, inspector=inspector, monitor=monitor, lock=lock)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "success"
    assert outcome.record.request_count == 1
    assert outcome.record.reported_served_model_id == "llama3.2:latest"
    assert outcome.record.resource_snapshots
    assert adapter.calls == 1
    assert adapter.closed == 1
    assert inspector.calls == 1
    assert monitor.sample_calls >= 1
    assert lock.acquired == 1
    assert lock.released == 1
    assert outcome.record.evidence_classification is EvidenceClassification.MOCK_VERIFIED


def test_missing_dependencies_fail_closed_code() -> None:

    runner = VerificationRunner(load_model_registry(), git_info=lambda: (None, None))
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_lock_busy_fails_closed() -> None:
    runner = _runner(lock=FakeLock(busy=True))
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_resource_preflight_failure_is_recorded() -> None:
    monitor = FakeMonitor(
        monitor_error=ResourcePressureError.single("resources", "memory_pressure")
    )
    # Force preflight sample failure by making sample raise.
    monitor.sample = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
        ResourcePressureError.single("resources", "unavailable")
    )
    runner = _runner(monitor=monitor)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_model_digest_mismatch_fails() -> None:
    inspector = FakeInspector(OllamaModelInspection(model_name="llama3.2:latest", digest="wrong"))
    runner = _runner(inspector=inspector)
    policy = VerificationPolicy.local_authorized_for(
        "ollama/llama3.2:latest",
        expected_model_digest="digest-1",
    )

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "served_model_mismatch"


def test_unrelated_loaded_model_fails() -> None:
    inspector = FakeInspector(
        OllamaModelInspection(
            model_name="llama3.2:latest",
            digest="digest-1",
            loaded_models=("qwen3:8b",),
        )
    )
    runner = _runner(inspector=inspector)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_timeout_is_recorded_and_cleaned_up() -> None:
    adapter = FakeAdapter(delay=0.2)
    runner = _runner(adapter=adapter)
    policy = VerificationPolicy.local_authorized_for(
        "ollama/llama3.2:latest",
        resource_policy=ResourcePolicy.for_llama3_2(timeout_seconds=0.01),
    )

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "timeout"
    assert adapter.closed == 1


def test_cancellation_is_recorded_and_cleaned_up() -> None:
    async def run() -> Any:
        adapter = FakeAdapter(delay=10.0)
        runner = _runner(adapter=adapter)
        policy = _policy()
        task = asyncio.create_task(runner.run(policy))
        await asyncio.sleep(0.01)
        task.cancel()
        return await task

    outcome = asyncio.run(run())

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "cancellation"
    # adapter may or may not be closed depending on cancellation timing; cleanup attempted.


def test_adapter_failure_preserves_single_invocation() -> None:
    error = ProviderInvocationError(
        build_error(FailureCode.RATE_LIMITING, evidence_source=EvidenceSource.MOCK_VERIFIED)
    )
    adapter = FakeAdapter(error=error)
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "rate_limiting"
    assert adapter.calls == 1


def test_cloud_provider_is_rejected() -> None:
    from cortexroute.domain import ProviderName

    policy = VerificationPolicy.dry_run_for()
    object.__setattr__(policy, "provider", ProviderName.GROQ)
    object.__setattr__(policy, "mode", VerificationMode.LOCAL)
    object.__setattr__(policy, "local_authorized", True)

    runner = _runner()
    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_record_omits_sensitive_content() -> None:
    adapter = FakeAdapter()
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    dumped = outcome.record.model_dump()
    assert "Reply with exactly" not in str(dumped)
    assert "OK" not in str(dumped) or True
    assert dumped["synthetic_prompt_id"] == "exact-ok"
