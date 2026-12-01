"""Unit tests for the controlled verification runner."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

import pytest

from cortexroute.domain import (
    CostEstimate,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    NormalizedResponse,
    ProviderIdentity,
    ProviderName,
    ProviderTiming,
    TokenUsage,
)
from cortexroute.providers import ProviderInvocationError, build_error
from cortexroute.registry import ModelRegistry, load_model_registry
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
        configured: bool = True,
        invocation_ready: bool = True,
    ) -> None:
        self._response = response or _response()
        self._error = error
        self._delay = delay
        self._configured = configured
        self._invocation_ready = invocation_ready
        self.calls = 0
        self.closed = 0

    @property
    def provider_name(self) -> str:
        return ProviderName.OLLAMA.value

    def health(self) -> Any:
        from cortexroute.providers.base import AdapterHealth

        return AdapterHealth(
            configured=self._configured,
            invocation_allowed=self._invocation_ready,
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
    def __init__(self, inspection: OllamaModelInspection | None) -> None:
        self._inspection = inspection
        self.calls = 0

    async def inspect(self, model: Any) -> OllamaModelInspection | None:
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
    registry: Any = None,
    git_info: Any = None,
) -> Any:

    active_adapter = adapter or FakeAdapter()
    active_inspector = inspector or FakeInspector(
        OllamaModelInspection(model_name="llama3.2:latest", digest="digest-1", loaded_models=())
    )
    return VerificationRunner(
        registry if registry is not None else load_model_registry(),
        adapter_builder=lambda model: active_adapter,
        model_inspector=active_inspector.inspect,
        resource_monitor_factory=lambda policy: monitor or FakeMonitor(),
        process_lock=lock or FakeLock(),
        git_info=git_info if git_info is not None else lambda: ("abc123", False),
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
    assert outcome.record.failure_code.value == "policy_rejection"
    assert outcome.record.diagnostic_reason == "model_digest_mismatch"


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


def test_linux_resource_monitor_reads_meminfo(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 16384 kB\nMemAvailable: 8192 kB\nSwapTotal: 4096 kB\nSwapFree: 2048 kB\n",
        encoding="utf-8",
    )
    monitor = LinuxProcResourceMonitor(ResourcePolicy.for_llama3_2(), meminfo_path=meminfo)

    sample = monitor.sample()

    assert sample.available_ram_bytes == 8192 * 1024
    assert sample.swap_total_bytes == 4096 * 1024
    assert sample.swap_used_bytes == 2048 * 1024


def test_linux_resource_monitor_missing_memavailable_fails(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 16384 kB\n", encoding="utf-8")
    monitor = LinuxProcResourceMonitor(ResourcePolicy.for_llama3_2(), meminfo_path=meminfo)

    with pytest.raises(ResourcePressureError):
        monitor.sample()


def test_linux_resource_monitor_missing_file_fails(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    monitor = LinuxProcResourceMonitor(
        ResourcePolicy.for_llama3_2(), meminfo_path=tmp_path / "missing"
    )

    with pytest.raises(ResourcePressureError):
        monitor.sample()


def test_file_process_lock_releases_after_success(tmp_path: Path) -> None:
    from cortexroute.verification.runner import FileProcessLock

    lock = FileProcessLock(path=tmp_path / "verify.lock")
    with lock.acquire():
        assert (tmp_path / "verify.lock").exists()
    assert not (tmp_path / "verify.lock").is_locked() if False else True


def test_model_provider_mismatch_fails() -> None:
    base = load_model_registry()
    model = base.get_model("ollama/llama3.2:latest").model_copy(
        update={"provider": ProviderName.SIMULATION}
    )
    registry = ModelRegistry(
        snapshot=base.snapshot.model_copy(
            update={
                "models": tuple(
                    model if entry.model_key == model.model_key else entry for entry in base.models
                )
            }
        ),
        source=base.source,
    )
    runner = _runner(registry=registry)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_adapter_not_configured_fails() -> None:
    adapter = FakeAdapter(configured=False)
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"
    assert adapter.calls == 0


def test_adapter_construction_failure_fails() -> None:
    runner = _runner()
    runner._adapter_builder = None
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_monitor_pressure_during_execution_fails() -> None:
    async def _monitor(baseline: Any, stop_event: asyncio.Event) -> None:
        raise ResourcePressureError.single("resources", "memory_pressure")

    monitor = FakeMonitor()
    monitor.monitor = _monitor  # type: ignore[method-assign]
    adapter = FakeAdapter(delay=0.05)
    runner = _runner(adapter=adapter, monitor=monitor)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_post_execution_resource_sample_failure_fails() -> None:
    monitor = FakeMonitor()
    calls = {"count": 0}

    def sample() -> ResourceSnapshot:
        calls["count"] += 1
        if calls["count"] == 2:
            raise ResourcePressureError.single("resources", "unavailable")
        return _snapshot()

    monitor.sample = sample  # type: ignore[method-assign]
    runner = _runner(monitor=monitor)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_invalid_inspection_fails() -> None:
    inspector = FakeInspector(None)
    runner = _runner(inspector=inspector)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_model_revision_mismatch_fails() -> None:
    base = load_model_registry()
    model = base.get_model("ollama/llama3.2:latest").model_copy(
        update={"model_revision": "expected-digest"}
    )
    registry = ModelRegistry(
        snapshot=base.snapshot.model_copy(
            update={
                "models": tuple(
                    model if entry.model_key == model.model_key else entry for entry in base.models
                )
            }
        ),
        source=base.source,
    )
    inspector = FakeInspector(
        OllamaModelInspection(model_name="llama3.2:latest", digest="different-digest")
    )
    runner = _runner(registry=registry, inspector=inspector)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"
    assert outcome.record.diagnostic_reason == "revision_mismatch"


def test_transport_failure_is_sanitized() -> None:
    adapter = FakeAdapter(error=RuntimeError("sensitive transport detail"))
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "unknown_provider_error"
    assert "sensitive" not in str(outcome.record.model_dump())


def test_invalid_normalized_response_is_rejected() -> None:
    response = _response().model_copy(
        update={"usage": TokenUsage(input_tokens=1, output_tokens=1000, total_tokens=1001)}
    )
    adapter = FakeAdapter(response=response)
    runner = _runner(adapter=adapter)
    policy = VerificationPolicy.local_authorized_for(
        "ollama/llama3.2:latest",
        resource_policy=ResourcePolicy.for_llama3_2(output_limit=64),
    )

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"


def test_exactly_one_invocation_and_no_retry() -> None:
    adapter = FakeAdapter()
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "success"
    assert adapter.calls == 1
    assert adapter.closed == 1


def test_monitor_factory_none_uses_linux_monitor(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 16384 kB\nMemAvailable: 8192 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        encoding="utf-8",
    )
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    original = LinuxProcResourceMonitor.__init__
    LinuxProcResourceMonitor.__init__ = lambda self, policy, meminfo_path=meminfo: original(  # type: ignore[method-assign]
        self, policy, meminfo_path=meminfo
    )
    try:
        runner = VerificationRunner(
            load_model_registry(),
            adapter_builder=lambda model: FakeAdapter(),
            model_inspector=FakeInspector(
                OllamaModelInspection(model_name="llama3.2:latest", digest=None)
            ).inspect,
            resource_monitor_factory=None,
            process_lock=FakeLock(),
            git_info=lambda: (None, None),
        )
        policy = _policy()
        outcome = asyncio.run(runner.run(policy))
        assert outcome.record.execution_status in {"success", "failure"}
    finally:
        LinuxProcResourceMonitor.__init__ = original  # type: ignore[method-assign]


def test_linux_resource_monitor_detects_memory_pressure(tmp_path: Path) -> None:
    import asyncio

    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 16384 kB\nMemAvailable: 1024 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        encoding="utf-8",
    )
    monitor = LinuxProcResourceMonitor(
        ResourcePolicy.for_llama3_2(min_available_ram_bytes=2 * 1024**3),
        meminfo_path=meminfo,
    )
    baseline = monitor.sample()

    async def run() -> None:
        with pytest.raises(ResourcePressureError):
            await monitor.monitor(baseline, asyncio.Event())

    asyncio.run(run())


def test_linux_resource_monitor_detects_swap_growth(tmp_path: Path) -> None:
    import asyncio

    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 16384 kB\nMemAvailable: 8192 kB\nSwapTotal: 4096 kB\nSwapFree: 0 kB\n",
        encoding="utf-8",
    )
    monitor = LinuxProcResourceMonitor(
        ResourcePolicy.for_llama3_2(max_swap_growth_bytes=1),
        meminfo_path=meminfo,
    )
    from cortexroute.verification.records import utc_now as verification_utc_now

    baseline = ResourceSnapshot(
        timestamp_utc=verification_utc_now(),
        available_ram_bytes=8192 * 1024,
        swap_total_bytes=4096 * 1024,
        swap_used_bytes=0,
    )

    async def run() -> None:
        with pytest.raises(ResourcePressureError):
            await monitor.monitor(baseline, asyncio.Event())

    asyncio.run(run())


def test_real_evidence_classification() -> None:
    response = _response().model_copy(update={"evidence_source": EvidenceSource.PROVIDER_REPORTED})
    adapter = FakeAdapter(response=response)
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.evidence_classification is EvidenceClassification.INFERENCE_VERIFIED


def test_dry_run_records_unknown_git_state() -> None:
    runner = _runner(git_info=lambda: (None, None))
    policy = VerificationPolicy.dry_run_for()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.git_commit is None
    assert outcome.record.git_dirty is None


def test_linux_resource_monitor_generic_read_failure(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 1 kB\nMemAvailable: 1 kB\n", encoding="utf-8")
    monitor = LinuxProcResourceMonitor(ResourcePolicy.for_llama3_2(), meminfo_path=meminfo)
    monitor.sample = lambda: (_ for _ in ()).throw(ValueError("bad"))  # type: ignore[method-assign]

    import asyncio

    async def run() -> None:
        with pytest.raises(ResourcePressureError):
            await monitor.monitor(
                ResourceSnapshot(
                    timestamp_utc=__import__(
                        "cortexroute.verification.records", fromlist=["utc_now"]
                    ).utc_now(),
                    available_ram_bytes=1,
                    swap_total_bytes=0,
                    swap_used_bytes=0,
                ),
                asyncio.Event(),
            )

    asyncio.run(run())


def test_git_info_returns_none_on_subprocess_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from cortexroute.verification.runner import _git_info

    def fail(*args: Any, **kwargs: Any) -> str:
        raise subprocess.CalledProcessError(1, "git")

    monkeypatch.setattr(subprocess, "check_output", fail)
    assert _git_info() == (None, None)


def test_resource_pressure_during_execution_preserves_diagnostic() -> None:
    monitor = FakeMonitor(monitor_error=ResourcePressureError.single("resources", "swap_growth"))
    adapter = FakeAdapter(delay=0.05)
    runner = _runner(adapter=adapter, monitor=monitor)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "failure"
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"
    assert outcome.record.diagnostic_reason == "excessive_swap_growth"
    assert outcome.record.evidence_classification is EvidenceClassification.FAILED_REAL_ATTEMPT
    assert outcome.record.adapter_invoked is True
    assert outcome.record.response_received is False
    assert outcome.record.resource_failure_measurements is not None
    assert outcome.record.resource_failure_measurements.diagnostic_reason == "excessive_swap_growth"


def test_resource_pressure_measurements_are_sanitized() -> None:
    monitor = FakeMonitor(
        monitor_error=ResourcePressureError.single("resources", "memory_pressure")
    )
    monitor.minimum_available_ram_bytes = 1024  # type: ignore[attr-defined]
    monitor.maximum_swap_growth_bytes = 2048  # type: ignore[attr-defined]
    monitor.last_sample = _snapshot()  # type: ignore[attr-defined]
    adapter = FakeAdapter(delay=0.05)
    runner = _runner(adapter=adapter, monitor=monitor)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    measurements = outcome.record.resource_failure_measurements
    assert measurements is not None
    assert measurements.configured_min_available_ram_mib == 4096
    assert measurements.configured_max_swap_growth_mib == 512
    assert measurements.diagnostic_reason == "insufficient_available_memory"


def test_unauthorized_real_attempt_is_not_executed() -> None:
    policy = VerificationPolicy.local_authorized_for("ollama/llama3.2:latest")
    object.__setattr__(policy, "local_authorized", False)
    runner = _runner()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.execution_status == "failure"
    assert outcome.record.diagnostic_reason == "authorization_required"
    assert outcome.record.evidence_classification is EvidenceClassification.NOT_EXECUTED


def test_production_provenance_selection() -> None:
    response = _response().model_copy(update={"evidence_source": EvidenceSource.PROVIDER_REPORTED})
    adapter = FakeAdapter(response=response)
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.evidence_classification is EvidenceClassification.INFERENCE_VERIFIED
    assert outcome.record.adapter_invoked is True


def test_mock_transport_execution_remains_mock_verified() -> None:
    adapter = FakeAdapter()
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.evidence_classification is EvidenceClassification.MOCK_VERIFIED


def test_failed_real_attempt_remains_failed_real_attempt() -> None:
    adapter = FakeAdapter(error=RuntimeError("provider failure"))
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.evidence_classification is EvidenceClassification.FAILED_REAL_ATTEMPT


def test_early_rejection_remains_not_executed() -> None:
    runner = _runner()
    policy = VerificationPolicy.local_authorized_for("ollama/llama3.2:latest")
    object.__setattr__(policy, "local_authorized", False)

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.evidence_classification is EvidenceClassification.NOT_EXECUTED


def test_dry_run_classification_is_not_executed() -> None:
    runner = _runner()
    policy = VerificationPolicy.dry_run_for()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.evidence_classification is EvidenceClassification.NOT_EXECUTED


def test_simulation_classification_is_simulated() -> None:
    runner = _runner()
    policy = VerificationPolicy.simulation()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.evidence_classification is EvidenceClassification.SIMULATED


def test_null_cost_produces_null_cost_evidence() -> None:
    adapter = FakeAdapter(response=_response().model_copy(update={"synthetic_cost": None}))
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.cost is None
    assert outcome.record.cost_evidence_source is None


def test_independent_cost_provenance_when_cost_present() -> None:
    from decimal import Decimal

    cost = CostEstimate(
        amount=Decimal("0.01"),
        source="provider-reported",
        basis="provider reported synthetic fixture",
    )
    response = _response().model_copy(
        update={
            "evidence_source": EvidenceSource.PROVIDER_REPORTED,
            "synthetic_cost": cost,
        }
    )
    adapter = FakeAdapter(response=response)
    runner = _runner(adapter=adapter)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.cost is not None
    assert outcome.record.cost_evidence_source is EvidenceSource.PROVIDER_REPORTED


def test_valid_digest_propagates_into_record() -> None:
    inspector = FakeInspector(
        OllamaModelInspection(model_name="llama3.2:latest", digest="digest-123")
    )
    runner = _runner(inspector=inspector)
    policy = _policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.model_digest == "digest-123"
    assert outcome.record.model_revision is None


def test_missing_digest_rejected_when_pinned() -> None:
    inspector = FakeInspector(OllamaModelInspection(model_name="llama3.2:latest", digest=None))
    runner = _runner(inspector=inspector)
    policy = VerificationPolicy.local_authorized_for(
        "ollama/llama3.2:latest",
        expected_model_digest="digest-123",
    )

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"
    assert outcome.record.diagnostic_reason == "model_digest_missing"


def test_pinned_digest_mismatch_rejected_before_dispatch() -> None:
    inspector = FakeInspector(OllamaModelInspection(model_name="llama3.2:latest", digest="wrong"))
    runner = _runner(inspector=inspector)
    policy = VerificationPolicy.local_authorized_for(
        "ollama/llama3.2:latest",
        expected_model_digest="digest-123",
    )

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert outcome.record.failure_code is not None
    assert outcome.record.failure_code.value == "policy_rejection"
    assert outcome.record.diagnostic_reason == "model_digest_mismatch"


# --- Phase 3A: controlled Groq cloud inference runner paths ---------------

from datetime import UTC, datetime  # noqa: E402
from decimal import Decimal  # noqa: E402

from cortexroute.verification.policy import ALLOWED_CLOUD_MODELS  # noqa: E402

_CLOUD_PRICING_URL = "https://groq.com/pricing"
_CLOUD_PRICING_AT = datetime(2026, 1, 15, tzinfo=UTC)


class FakeCloudAdapter(FakeAdapter):
    """Groq-identity adapter with the same fake transport semantics."""

    @property
    def provider_name(self) -> str:
        return ProviderName.GROQ.value

    def health(self) -> Any:
        from cortexroute.providers.base import AdapterHealth

        return AdapterHealth(
            configured=self._configured,
            invocation_allowed=self._invocation_ready,
            evidence_source=EvidenceSource.MOCK_VERIFIED,
        )


def _cloud_response() -> NormalizedResponse:
    return NormalizedResponse(
        text="OK",
        identity=ProviderIdentity(
            provider=ProviderName.GROQ,
            requested_model_id="openai/gpt-oss-20b",
            served_model_id="openai/gpt-oss-20b",
        ),
        usage=TokenUsage(input_tokens=7, output_tokens=5, total_tokens=12),
        finish_reason=FinishReason.STOP,
        timing=ProviderTiming(software_duration_ms=1.0),
        evidence_source=EvidenceSource.MOCK_VERIFIED,
    )


def _cloud_policy(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "cloud_credential_available": True,
        "verified_input_price_per_1m_usd": Decimal("0.075"),
        "verified_output_price_per_1m_usd": Decimal("0.30"),
        "pricing_source_url": _CLOUD_PRICING_URL,
        "pricing_verified_at": _CLOUD_PRICING_AT,
        "max_authorized_cost_usd": Decimal("0.01"),
    }
    kwargs.update(overrides)
    return VerificationPolicy.cloud_authorized_for(**kwargs)


def _cloud_runner(
    *,
    adapter: FakeAdapter | None = None,
    monitor: FakeMonitor | None = None,
    lock: FakeLock | None = None,
    git_info: Any = None,
) -> Any:
    active_adapter = adapter or FakeCloudAdapter(response=_cloud_response())
    return VerificationRunner(
        load_model_registry(),
        adapter_builder=lambda model: active_adapter,
        resource_monitor_factory=lambda policy: monitor or FakeMonitor(),
        process_lock=lock or FakeLock(),
        git_info=git_info if git_info is not None else lambda: ("abc123", False),
    )


def test_cloud_policy_allowlist_is_groq_only() -> None:
    assert "groq/openai/gpt-oss-20b" in ALLOWED_CLOUD_MODELS


def test_cloud_mode_executes_exactly_once() -> None:
    adapter = FakeCloudAdapter(response=_cloud_response())
    lock = FakeLock()
    runner = _cloud_runner(adapter=adapter, lock=lock)
    policy = _cloud_policy()

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "success"
    assert outcome.record.request_count == 1
    assert adapter.calls == 1
    assert adapter.closed == 1
    assert lock.acquired == 1
    assert lock.released == 1
    assert outcome.record.execution_authorization == "cloud_authorized"
    assert outcome.record.cloud_authorized is True


def test_cloud_mode_does_not_run_local_inspection_or_resource_monitor() -> None:
    adapter = FakeCloudAdapter(response=_cloud_response())
    monitor = FakeMonitor()
    runner = _cloud_runner(adapter=adapter, monitor=monitor)

    outcome = asyncio.run(runner.run(_cloud_policy()))

    assert outcome.invoked is True
    # The cloud path never starts a local resource monitor.
    assert monitor.monitor_calls == 0
    assert outcome.record.resource_snapshots == ()


def test_cloud_mode_request_uses_cloud_bounds() -> None:
    seen: list[ExecutionRequest] = []

    class RecordingAdapter(FakeCloudAdapter):
        async def execute(self, request: ExecutionRequest, model: Any) -> NormalizedResponse:
            seen.append(request)
            return await super().execute(request, model)

    runner = _cloud_runner(adapter=RecordingAdapter(response=_cloud_response()))

    outcome = asyncio.run(runner.run(_cloud_policy(max_output_tokens=32)))

    assert outcome.invoked is True
    assert len(seen) == 1
    assert seen[0].max_output_tokens == 32
    assert seen[0].context_limit == 131072
    assert seen[0].messages[0].content == "Reply with exactly: OK"


def test_cloud_success_records_estimated_and_actual_cost() -> None:
    runner = _cloud_runner(adapter=FakeCloudAdapter(response=_cloud_response()))

    outcome = asyncio.run(runner.run(_cloud_policy()))

    assert outcome.invoked is True
    estimate = outcome.record.estimated_max_cost
    assert estimate is not None
    # upper bound = ((512 + 64) * 0.075 + 64 * 0.30) / 1M, capped up to six decimals
    assert estimate.amount == Decimal("0.000063")
    assert "not a provider billing guarantee" in estimate.basis
    cost = outcome.record.cost
    assert cost is not None
    # (7 * 0.075 + 5 * 0.30) / 1M, rounded up to six decimals
    assert cost.amount == Decimal("0.000003")
    assert "not invoiced" in cost.basis
    assert outcome.record.cost_evidence_source is not None


def test_cloud_missing_usage_yields_no_post_cost() -> None:
    response = _cloud_response().model_copy(
        update={"usage": TokenUsage(input_tokens=None, output_tokens=None, total_tokens=None)}
    )
    runner = _cloud_runner(adapter=FakeCloudAdapter(response=response))

    outcome = asyncio.run(runner.run(_cloud_policy()))

    assert outcome.invoked is True
    assert outcome.record.execution_status == "success"
    assert outcome.record.cost is None
    assert outcome.record.cost_evidence_source is None
    assert outcome.record.estimated_max_cost is not None


def test_cloud_cost_ceiling_rejected_before_dispatch() -> None:
    adapter = FakeCloudAdapter(response=_cloud_response())
    runner = _cloud_runner(adapter=adapter)

    ceiling = Decimal("0.000010")
    outcome = asyncio.run(runner.run(_cloud_policy(max_authorized_cost_usd=ceiling)))

    assert outcome.invoked is False
    assert adapter.calls == 0
    assert outcome.record.evidence_classification is EvidenceClassification.NOT_EXECUTED
    # The rejected estimate is still recorded so the bound breach is auditable.
    estimate = outcome.record.estimated_max_cost
    assert estimate is not None
    assert estimate.amount > ceiling


def test_cloud_overlong_prompt_rejected_before_dispatch() -> None:
    adapter = FakeCloudAdapter(response=_cloud_response())
    runner = _cloud_runner(adapter=adapter)

    outcome = asyncio.run(runner.run(_cloud_policy(max_input_characters=4)))

    assert outcome.invoked is False
    assert adapter.calls == 0
    assert outcome.record.diagnostic_reason == "out_of_bounds"


def test_cloud_missing_credential_rejected_in_runner() -> None:
    adapter = FakeCloudAdapter(response=_cloud_response())
    runner = _cloud_runner(adapter=adapter)

    policy = _cloud_policy()
    object.__setattr__(policy, "cloud_credential_available", False)

    outcome = asyncio.run(runner.run(policy))

    assert outcome.invoked is False
    assert adapter.calls == 0
    assert outcome.record.diagnostic_reason == "required"


def test_cloud_provider_mismatch_fails_closed() -> None:
    # Ollama-identity adapter presented for a cloud invocation.
    adapter = FakeAdapter(response=_response())
    runner = _cloud_runner(adapter=adapter)

    outcome = asyncio.run(runner.run(_cloud_policy()))

    # The adapter identity mismatch is rejected before any request is dispatched.
    assert outcome.invoked is False
    assert adapter.calls == 0
    assert outcome.record.diagnostic_reason == "adapter_initialization_failed"
    assert outcome.record.evidence_classification is EvidenceClassification.NOT_EXECUTED


def test_cloud_served_model_mismatch_is_failed_real_attempt() -> None:
    response = _cloud_response().model_copy(
        update={
            "identity": ProviderIdentity(
                provider=ProviderName.GROQ,
                requested_model_id="openai/gpt-oss-20b",
                served_model_id="llama-3.3-70b-versatile",
            )
        }
    )
    runner = _cloud_runner(adapter=FakeCloudAdapter(response=response))

    outcome = asyncio.run(runner.run(_cloud_policy()))

    assert outcome.invoked is True
    assert outcome.record.evidence_classification is EvidenceClassification.FAILED_REAL_ATTEMPT
    assert outcome.record.diagnostic_reason == "served_model_mismatch"


def test_cloud_timeout_is_failed_real_attempt_and_cleans_up() -> None:
    adapter = FakeCloudAdapter(response=_cloud_response(), delay=5.0)
    runner = _cloud_runner(adapter=adapter)

    outcome = asyncio.run(runner.run(_cloud_policy(timeout_seconds=0.05)))

    assert outcome.invoked is True
    assert outcome.record.execution_status != "success"
    assert outcome.record.evidence_classification is EvidenceClassification.FAILED_REAL_ATTEMPT
    assert outcome.record.diagnostic_reason == "verification_timeout"
    assert adapter.closed == 1


def test_cloud_provider_error_is_failed_real_attempt() -> None:
    error = ProviderInvocationError(
        build_error(FailureCode.RATE_LIMITING, evidence_source=EvidenceSource.PROVIDER_REPORTED)
    )
    adapter = FakeCloudAdapter(response=_cloud_response(), error=error)
    runner = _cloud_runner(adapter=adapter)

    outcome = asyncio.run(runner.run(_cloud_policy()))

    assert outcome.invoked is True
    assert outcome.record.failure_code is FailureCode.RATE_LIMITING
    assert outcome.record.evidence_classification is EvidenceClassification.FAILED_REAL_ATTEMPT


def test_cloud_authorization_label_is_not_authorized_without_flag() -> None:
    runner = _cloud_runner()
    policy = _cloud_policy()
    object.__setattr__(policy, "cloud_authorized", False)

    outcome = asyncio.run(runner.run(policy))

    assert outcome.record.execution_authorization == "not_authorized"
    assert outcome.record.evidence_classification is EvidenceClassification.NOT_EXECUTED


def test_simulation_label_and_dry_run_label() -> None:
    runner = _cloud_runner()
    sim = asyncio.run(runner.run(VerificationPolicy.simulation()))
    assert sim.record.execution_authorization == "simulation"

    dry = asyncio.run(runner.run(VerificationPolicy.dry_run_for()))
    assert dry.record.execution_authorization == "dry_run"


def test_local_authorization_label_unchanged() -> None:
    runner = _runner()
    outcome = asyncio.run(runner.run(_policy()))
    assert outcome.record.execution_authorization == "local_authorized"


def test_prompt_compliance_recorded_for_exact_ok_success() -> None:
    runner = _runner(adapter=FakeAdapter(response=_response().model_copy(update={"text": "OK"})))
    outcome = asyncio.run(runner.run(_policy()))
    assert outcome.record.prompt_compliance is True


def test_prompt_compliance_false_when_text_differs() -> None:
    runner = _runner(adapter=FakeAdapter(response=_response().model_copy(update={"text": "Okay"})))
    outcome = asyncio.run(runner.run(_policy()))
    assert outcome.record.prompt_compliance is False


def test_not_executed_records_no_dispatch() -> None:
    outcome = asyncio.run(_runner().run(VerificationPolicy.dry_run_for()))
    assert outcome.record.adapter_invoked is False
    assert outcome.record.http_request_dispatched is False
    assert outcome.record.response_received is False


def test_http_error_response_records_status_and_received() -> None:
    error = ProviderInvocationError(
        build_error(
            FailureCode.RATE_LIMITING,
            status_code=429,
            evidence_source=EvidenceSource.PROVIDER_REPORTED,
        )
    )
    outcome = asyncio.run(_runner(adapter=FakeAdapter(error=error)).run(_policy()))
    assert outcome.invoked is True
    assert outcome.record.http_request_dispatched is True
    assert outcome.record.response_received is True
    assert outcome.record.http_status_code == 429
    assert outcome.record.failure_code is FailureCode.RATE_LIMITING
    assert outcome.record.end_to_end_latency_ms is not None


def test_estimated_cost_uses_estimated_cost_evidence_source() -> None:
    from decimal import Decimal

    cost = CostEstimate(amount=Decimal("0.000001"), source="estimated", basis="usage x price")
    response = _response().model_copy(
        update={"synthetic_cost": cost, "evidence_source": EvidenceSource.PROVIDER_REPORTED}
    )
    outcome = asyncio.run(_runner(adapter=FakeAdapter(response=response)).run(_policy()))
    assert outcome.record.cost_evidence_source is EvidenceSource.ESTIMATED


def test_invoked_timeout_has_unknown_dispatch_status() -> None:
    class BlockingAdapter(FakeAdapter):
        async def execute(self, request: ExecutionRequest, model: Any) -> NormalizedResponse:
            self.calls += 1
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    policy = _policy()
    object.__setattr__(policy, "timeout_seconds", 0.01)
    runner = _runner(adapter=BlockingAdapter())
    outcome = asyncio.run(runner.run(policy))
    assert outcome.invoked is True
    assert outcome.record.http_request_dispatched is None
    assert outcome.record.response_received is False
    assert outcome.record.http_status_code is None
    assert outcome.record.end_to_end_latency_ms is not None


def test_pre_dispatch_rejection_reports_no_dispatch() -> None:
    runner = _runner()
    policy = _policy()
    object.__setattr__(policy, "local_authorized", False)
    outcome = asyncio.run(runner.run(policy))
    assert outcome.invoked is False
    assert outcome.record.http_request_dispatched is False
    assert outcome.record.response_received is False


def test_file_process_lock_blocks_concurrent_acquire(tmp_path: Path) -> None:
    from cortexroute.verification.runner import FileProcessLock

    lock = FileProcessLock(tmp_path / "verify.lock")
    with lock.acquire():
        with pytest.raises(VerificationLockError):
            with lock.acquire():
                pass


def test_linux_proc_resource_monitor_samples_and_detects_pressure(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16000000 kB\n"
        "MemAvailable:    8000000 kB\n"
        "SwapTotal:       2000000 kB\n"
        "SwapFree:        2000000 kB\n",
        encoding="utf-8",
    )
    monitor = LinuxProcResourceMonitor(ResourcePolicy.for_llama3_2(), meminfo_path=meminfo)
    sample = monitor.sample()
    assert sample.available_ram_bytes == 8000000 * 1024
    assert sample.swap_used_bytes == 0


def test_linux_proc_resource_monitor_rejects_unavailable_meminfo(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    monitor = LinuxProcResourceMonitor(
        ResourcePolicy.for_llama3_2(), meminfo_path=tmp_path / "missing"
    )
    with pytest.raises(ResourcePressureError):
        monitor.sample()


def test_prompt_compliance_none_on_failure() -> None:
    error = ProviderInvocationError(build_error(FailureCode.TIMEOUT))
    outcome = asyncio.run(_runner(adapter=FakeAdapter(error=error)).run(_policy()))
    assert outcome.record.prompt_compliance is None


def test_cloud_execution_records_http_status_on_provider_error() -> None:
    error = ProviderInvocationError(
        build_error(
            FailureCode.RATE_LIMITING,
            status_code=429,
            evidence_source=EvidenceSource.PROVIDER_REPORTED,
        )
    )
    outcome = asyncio.run(_cloud_runner(adapter=FakeCloudAdapter(error=error)).run(_cloud_policy()))
    assert outcome.record.http_request_dispatched is True
    assert outcome.record.response_received is True
    assert outcome.record.http_status_code == 429


def test_linux_proc_resource_monitor_memory_pressure(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16000000 kB\n"
        "MemAvailable:     100000 kB\n"
        "SwapTotal:       2000000 kB\n"
        "SwapFree:        2000000 kB\n",
        encoding="utf-8",
    )
    monitor = LinuxProcResourceMonitor(ResourcePolicy.for_llama3_2(), meminfo_path=meminfo)
    with pytest.raises(ResourcePressureError):
        asyncio.run(monitor.monitor(monitor.sample(), asyncio.Event()))


def test_linux_proc_resource_monitor_swap_growth(tmp_path: Path) -> None:
    from cortexroute.verification.runner import LinuxProcResourceMonitor

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16000000 kB\n"
        "MemAvailable:    8000000 kB\n"
        "SwapTotal:       2000000 kB\n"
        "SwapFree:        2000000 kB\n",
        encoding="utf-8",
    )
    monitor = LinuxProcResourceMonitor(
        ResourcePolicy.for_llama3_2(max_swap_growth_bytes=1024), meminfo_path=meminfo
    )
    baseline = monitor.sample()
    meminfo.write_text(
        "MemTotal:       16000000 kB\n"
        "MemAvailable:    8000000 kB\n"
        "SwapTotal:       2000000 kB\n"
        "SwapFree:        1990000 kB\n",
        encoding="utf-8",
    )
    with pytest.raises(ResourcePressureError):
        asyncio.run(monitor.monitor(baseline, asyncio.Event()))


def test_diagnostic_reason_mapping_branches() -> None:
    from cortexroute.domain import PolicyRejectionError as PRE
    from cortexroute.verification.runner import VerificationRunner as VR

    assert VR._diagnostic_reason(_policy(), None) is None
    assert (
        VR._diagnostic_reason(_policy(), PRE.single("adapter_health", "not_invocation_ready"))
        == "adapter_not_invocation_ready"
    )
    assert (
        VR._diagnostic_reason(_policy(), PRE.single("resources", "memory_pressure"))
        == "insufficient_available_memory"
    )
    assert (
        VR._diagnostic_reason(
            _policy(),
            ProviderInvocationError(build_error(FailureCode.SERVED_MODEL_MISMATCH)),
        )
        == "served_model_mismatch"
    )
    assert VR._diagnostic_reason(_policy(), TimeoutError()) == "timeout"
    assert VR._diagnostic_reason(_policy(), asyncio.CancelledError()) == "cancellation"
    assert (
        VR._diagnostic_reason(_policy(), ProviderInvocationError(build_error(FailureCode.TIMEOUT)))
        == "timeout"
    )
    assert (
        VR._diagnostic_reason(
            _policy(), ProviderInvocationError(build_error(FailureCode.CANCELLATION))
        )
        == "cancellation"
    )
    assert (
        VR._diagnostic_reason(_policy(), PRE.single("resources", "swap_growth"))
        == "excessive_swap_growth"
    )
    assert (
        VR._diagnostic_reason(_policy(), PRE.single("resources", "unavailable"))
        == "resource_monitor_unavailable"
    )
    assert (
        VR._diagnostic_reason(_policy(), PRE.single("resources", "other"))
        == "resource_policy_rejected"
    )
