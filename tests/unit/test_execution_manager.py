"""Unit tests for the internal simulation-only execution manager."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest

from cortexroute.config.settings import Settings
from cortexroute.domain import (
    ConversationMessage,
    CostEstimate,
    DomainError,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    FinishReason,
    MessageRole,
    ModelCapabilities,
    NormalizedResponse,
    ProviderIdentity,
    ProviderName,
    ProviderRoutingMetadata,
    ProviderTiming,
    Retryability,
    TokenUsage,
)
from cortexroute.execution import (
    ExecutionManager,
    validate_request_policy,
    validate_response_policy,
)
from cortexroute.providers import (
    AdapterHealth,
    ProviderAdapterFactory,
    ProviderInvocationError,
    SimulationProvider,
    build_error,
)
from cortexroute.registry import ModelRegistry, load_model_registry
from cortexroute.telemetry import InMemoryTelemetrySink, TelemetryRecord

MODEL_KEY = "simulation/mock-echo-v1"
PROMPT_MARKER = "SyntheticExecutionPromptMarker-2f7a"


class FakeAdapter:
    """Contract-conforming adapter that records invocation and cleanup."""

    def __init__(
        self,
        *,
        response: NormalizedResponse | None = None,
        error: BaseException | None = None,
        delay: float = 0.0,
        fail_close: bool = False,
    ) -> None:
        self._response = response or _response()
        self._error = error
        self._delay = delay
        self._fail_close = fail_close
        self.calls = 0
        self.closed = 0
        self.active = 0
        self.max_active = 0

    @property
    def provider_name(self) -> str:
        return ProviderName.SIMULATION.value

    def health(self) -> AdapterHealth:
        return AdapterHealth(
            configured=True,
            invocation_allowed=True,
            evidence_source=EvidenceSource.SIMULATED,
        )

    def capabilities(self) -> ModelCapabilities:
        return load_model_registry().get_model(MODEL_KEY).capabilities

    async def execute(self, request: ExecutionRequest, model: Any) -> NormalizedResponse:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self._delay:
                await asyncio.sleep(self._delay)
            if self._error is not None:
                raise self._error
            return self._response
        finally:
            self.active -= 1

    async def aclose(self) -> None:
        self.closed += 1
        if self._fail_close:
            raise RuntimeError("cleanup failure must not escape")


class BlockingAdapter(FakeAdapter):
    """Adapter used to verify cancellation-safe cleanup."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def execute(self, request: ExecutionRequest, model: Any) -> NormalizedResponse:
        self.calls += 1
        self.started.set()
        await asyncio.Event().wait()
        return self._response


class FailingSink:
    """Telemetry sink that fails without propagating."""

    def emit(self, record: TelemetryRecord) -> bool:
        raise RuntimeError("telemetry failure must not escape")


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def _request(**overrides: Any) -> ExecutionRequest:
    values: dict[str, Any] = {
        "request_id": "req-execution-1",
        "model_key": MODEL_KEY,
        "messages": (ConversationMessage(role=MessageRole.USER, content=PROMPT_MARKER),),
        "temperature": 0.25,
        "max_output_tokens": 32,
        "evidence_source": EvidenceSource.SIMULATED,
    }
    values.update(overrides)
    return ExecutionRequest(**values)


def _response(**overrides: Any) -> NormalizedResponse:
    values: dict[str, Any] = {
        "text": "Synthetic simulated reply.",
        "identity": ProviderIdentity(
            provider=ProviderName.SIMULATION,
            requested_model_id="mock-echo-v1",
            served_model_id="mock-echo-v1",
            resolved_model_revision=None,
            provider_request_id="sim-prompt-derived-identifier",
        ),
        "usage": TokenUsage(input_tokens=5, output_tokens=3, total_tokens=8),
        "timing": ProviderTiming(
            software_duration_ms=1.0,
            synthetic_provider_latency_ms=2.0,
        ),
        "finish_reason": FinishReason.STOP,
        "evidence_source": EvidenceSource.SIMULATED,
        "synthetic_cost": None,
        "routing_metadata": None,
    }
    values.update(overrides)
    return NormalizedResponse(**values)


def _registry_with_model(model: Any) -> ModelRegistry:
    base = load_model_registry()
    models = tuple(model if entry.model_key == model.model_key else entry for entry in base.models)
    return ModelRegistry(
        snapshot=base.snapshot.model_copy(update={"models": models}),
        source=base.source,
    )


def _manager(
    adapter: FakeAdapter | None = None,
    *,
    settings: Settings | None = None,
    telemetry: Any = None,
    registry: ModelRegistry | None = None,
) -> tuple[ExecutionManager, Any]:
    active_registry = registry or load_model_registry()
    active_settings = settings or _settings()
    factory = ProviderAdapterFactory(active_registry, active_settings)
    if adapter is not None:
        factory.register(ProviderName.SIMULATION, lambda _model, _config: adapter)
    sink = telemetry or InMemoryTelemetrySink()
    manager = ExecutionManager(
        active_registry,
        active_settings,
        factory=factory,
        telemetry=sink,
    )
    return manager, sink


def test_success_invokes_adapter_once_and_returns_normalized_response() -> None:
    adapter = FakeAdapter()
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.status == "success"
    assert outcome.provider is ProviderName.SIMULATION
    assert outcome.model_key == MODEL_KEY
    assert outcome.response == _response()
    assert outcome.error is None
    assert adapter.calls == 1
    assert adapter.closed == 1


def test_telemetry_omits_prompt_text_and_prompt_derived_request_id() -> None:
    response = _response(
        text=f"Synthetic echo {PROMPT_MARKER}",
        identity=ProviderIdentity(
            provider=ProviderName.SIMULATION,
            requested_model_id="mock-echo-v1",
            served_model_id="mock-echo-v1",
            provider_request_id="sim-prompt-derived-identifier",
        ),
    )
    adapter = FakeAdapter(response=response)
    manager, sink = _manager(adapter)

    asyncio.run(manager.execute(_request()))

    records = sink.records()
    assert len(records) == 1
    dumped = records[0].model_dump()
    assert PROMPT_MARKER not in str(dumped)
    assert "sim-prompt-derived-identifier" not in str(dumped)
    assert dumped["provider_request_id"] is None
    assert dumped["status"].value == "success"
    assert dumped["attempt"] == 1


def test_unknown_model_fails_without_invocation() -> None:
    adapter = FakeAdapter()
    manager, sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request(model_key="simulation/not-registered")))

    assert outcome.status == "failure"
    assert outcome.error is not None
    assert outcome.error.code is FailureCode.UNKNOWN_MODEL
    assert outcome.response is None
    assert adapter.calls == 0
    assert adapter.closed == 0
    assert sink.records()[0].failure_code is FailureCode.UNKNOWN_MODEL


def test_live_registry_model_is_rejected_before_invocation() -> None:
    adapter = FakeAdapter()
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request(model_key="groq/llama-3.1-8b-instant")))

    assert outcome.status == "failure"
    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION
    assert outcome.provider is ProviderName.GROQ
    assert adapter.calls == 0


def test_non_simulation_mode_is_rejected() -> None:
    settings = _settings().model_copy(update={"execution_mode": "live"})
    manager, _sink = _manager(settings=settings)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.status == "failure"
    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_non_simulated_request_evidence_is_rejected() -> None:
    manager, _sink = _manager()
    request = _request(evidence_source=EvidenceSource.PROVIDER_REPORTED)

    outcome = asyncio.run(manager.execute(request))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_unsupported_system_messages_are_rejected() -> None:
    base = load_model_registry().get_model(MODEL_KEY)
    capabilities = base.capabilities.model_copy(update={"supports_system_messages": False})
    registry = _registry_with_model(base.model_copy(update={"capabilities": capabilities}))
    manager, _sink = _manager(registry=registry)
    request = _request(
        messages=(
            ConversationMessage(role=MessageRole.SYSTEM, content="Synthetic system."),
            ConversationMessage(role=MessageRole.USER, content=PROMPT_MARKER),
        )
    )

    outcome = asyncio.run(manager.execute(request))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_unsupported_temperature_is_rejected() -> None:
    base = load_model_registry().get_model(MODEL_KEY)
    capabilities = base.capabilities.model_copy(update={"supports_temperature": False})
    registry = _registry_with_model(base.model_copy(update={"capabilities": capabilities}))
    manager, _sink = _manager(registry=registry)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_configured_output_ceiling_is_enforced() -> None:
    manager, _sink = _manager(settings=_settings(max_output_tokens=8))

    outcome = asyncio.run(manager.execute(_request(max_output_tokens=16)))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_model_output_capability_ceiling_is_enforced() -> None:
    base = load_model_registry().get_model(MODEL_KEY)
    capabilities = base.capabilities.model_copy(update={"max_output_tokens": 8})
    registry = _registry_with_model(
        base.model_copy(update={"capabilities": capabilities, "context_window_tokens": 64})
    )
    manager, _sink = _manager(registry=registry)

    outcome = asyncio.run(manager.execute(_request(max_output_tokens=16)))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_input_ceiling_uses_conservative_character_bound() -> None:
    manager, _sink = _manager(settings=_settings(max_input_tokens=4))

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_response_output_token_ceiling_is_enforced() -> None:
    adapter = FakeAdapter(
        response=_response(usage=TokenUsage(input_tokens=5, output_tokens=16, total_tokens=21))
    )
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request(max_output_tokens=8)))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_response_identity_mismatch_is_rejected() -> None:
    adapter = FakeAdapter(
        response=_response(
            identity=ProviderIdentity(
                provider=ProviderName.GROQ,
                requested_model_id="mock-echo-v1",
            )
        )
    )
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_provider_reported_timing_is_rejected_in_simulation() -> None:
    adapter = FakeAdapter(
        response=_response(
            timing=ProviderTiming(
                software_duration_ms=1.0,
                provider_reported_total_ms=4.0,
            )
        )
    )
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_routing_metadata_is_rejected_in_simulation() -> None:
    adapter = FakeAdapter(response=_response(routing_metadata=ProviderRoutingMetadata(attempt=1)))
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_non_simulated_evidence_is_rejected() -> None:
    adapter = FakeAdapter(response=_response(evidence_source=EvidenceSource.PROVIDER_REPORTED))
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_unlabelled_cost_is_rejected() -> None:
    cost = CostEstimate(amount=Decimal("0.01"), source="estimated", basis="estimated price")
    adapter = FakeAdapter(response=_response(synthetic_cost=cost))
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.POLICY_REJECTION


def test_synthetic_cost_ceiling_is_enforced_without_retries() -> None:
    cost = CostEstimate(
        amount=Decimal("0.01"),
        source="synthetic",
        basis="simulation fixture (not catalog pricing)",
    )
    adapter = FakeAdapter(response=_response(synthetic_cost=cost))
    manager, _sink = _manager(adapter, settings=_settings(per_request_cost_limit_usd=0.001))

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.COST_LIMIT_REJECTION
    assert adapter.calls == 1


def test_unknown_cost_is_not_treated_as_zero_or_rejected() -> None:
    adapter = FakeAdapter(response=_response(synthetic_cost=None))
    manager, _sink = _manager(adapter, settings=_settings(per_request_cost_limit_usd=0.001))

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.status == "success"
    assert outcome.response is not None
    assert outcome.response.synthetic_cost is None


def test_adapter_failure_preserves_retryability_without_retrying() -> None:
    error = ProviderInvocationError(
        build_error(FailureCode.RATE_LIMITING, evidence_source=EvidenceSource.SIMULATED)
    )
    adapter = FakeAdapter(error=error)
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.RATE_LIMITING
    assert outcome.error.retryability is Retryability.RETRYABLE
    assert adapter.calls == 1


def test_unexpected_adapter_exception_is_sanitized() -> None:
    adapter = FakeAdapter(error=RuntimeError("sensitive adapter detail"))
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.UNKNOWN_PROVIDER_ERROR
    assert "sensitive" not in str(outcome)


def test_timeout_is_sanitized_and_adapter_is_closed() -> None:
    adapter = FakeAdapter(delay=0.1)
    manager, _sink = _manager(adapter, settings=_settings(request_timeout_seconds=0.01))

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.TIMEOUT
    assert adapter.calls == 1
    assert adapter.closed == 1


def test_cancellation_is_recorded_and_adapter_is_closed() -> None:
    async def run() -> tuple[Any, int]:
        adapter = BlockingAdapter()
        manager, _sink = _manager(adapter)
        task = asyncio.create_task(manager.execute(_request()))
        await asyncio.wait_for(adapter.started.wait(), timeout=1.0)
        task.cancel()
        outcome = await task
        return outcome, adapter.closed

    outcome, closed = asyncio.run(run())

    assert outcome.error is not None
    assert outcome.error.code is FailureCode.CANCELLATION
    assert outcome.error.retryability is Retryability.NOT_RETRYABLE
    assert closed == 1


def test_bounded_concurrency_limits_active_invocations() -> None:
    async def run() -> FakeAdapter:
        adapter = FakeAdapter(delay=0.02)
        manager, _sink = _manager(adapter, settings=_settings(max_concurrent_requests=2))
        requests = tuple(_request(request_id=f"req-concurrent-{index}") for index in range(6))
        await asyncio.gather(*(manager.execute(request) for request in requests))
        return adapter

    adapter = asyncio.run(run())

    assert adapter.calls == 6
    assert adapter.max_active <= 2


def test_cleanup_failure_does_not_obscure_success() -> None:
    adapter = FakeAdapter(fail_close=True)
    manager, _sink = _manager(adapter)

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.status == "success"
    assert outcome.response is not None


def test_telemetry_failure_does_not_obscure_success() -> None:
    manager, _sink = _manager(telemetry=FailingSink())

    outcome = asyncio.run(manager.execute(_request()))

    assert outcome.status == "success"
    assert outcome.response is not None


def test_factory_only_activates_simulation_adapter() -> None:
    registry = load_model_registry()
    factory = ProviderAdapterFactory(registry, _settings())

    adapter = factory.create(ProviderName.SIMULATION)

    assert isinstance(adapter, SimulationProvider)
    assert adapter.provider_name == ProviderName.SIMULATION.value
    assert asyncio.run(adapter.aclose()) is None


def test_factory_blocks_real_adapters_even_when_registered() -> None:
    registry = load_model_registry()
    factory = ProviderAdapterFactory(registry, _settings())
    calls: list[str] = []

    def _builder(_model: Any, _config: Any) -> Any:
        calls.append("called")
        return FakeAdapter()

    factory.register(ProviderName.GROQ, _builder)

    with pytest.raises(DomainError):
        factory.create(ProviderName.GROQ)
    with pytest.raises(DomainError):
        factory.create_for_model("groq/llama-3.1-8b-instant")

    assert calls == []


def test_factory_blocks_simulation_when_mode_is_not_simulation() -> None:
    registry = load_model_registry()
    settings = _settings().model_copy(update={"execution_mode": "live"})
    factory = ProviderAdapterFactory(registry, settings)

    with pytest.raises(DomainError):
        factory.create(ProviderName.SIMULATION)


def test_policy_helpers_reject_unknown_provider_model() -> None:
    registry = load_model_registry()
    model = registry.get_model("groq/llama-3.1-8b-instant")

    with pytest.raises(DomainError):
        validate_request_policy(_request(), model, _settings())


def test_response_policy_rejects_raw_finish_mismatch() -> None:
    registry = load_model_registry()
    model = registry.get_model(MODEL_KEY)
    settings = _settings()
    request = _request()
    policy = validate_request_policy(request, model, settings)
    response = _response(
        identity=ProviderIdentity(
            provider=ProviderName.SIMULATION,
            requested_model_id="different-model",
        )
    )

    with pytest.raises(DomainError):
        validate_response_policy(response, request, model, settings, policy)
