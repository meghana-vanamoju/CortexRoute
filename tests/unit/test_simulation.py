"""Unit tests for deterministic offline simulation."""

from __future__ import annotations

import asyncio
import random
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from cortexroute.domain import (
    ConversationMessage,
    EvidenceSource,
    ExecutionRequest,
    FailureCode,
    MessageRole,
    ProviderName,
)
from cortexroute.providers import (
    ProviderAdapter,
    ProviderInvocationError,
    SimulationFailure,
    SimulationProvider,
)
from cortexroute.registry import load_model_registry

MODEL_KEY = "simulation/mock-echo-v1"
PROMPT_MARKER = "SyntheticPromptMarker-9f3c21"


def _request(**overrides: Any) -> ExecutionRequest:
    values: dict[str, Any] = {
        "request_id": "req-simulation-1",
        "model_key": MODEL_KEY,
        "messages": (ConversationMessage(role=MessageRole.USER, content=PROMPT_MARKER),),
        "temperature": 0.25,
        "max_output_tokens": 128,
        "evidence_source": EvidenceSource.SIMULATED,
    }
    values.update(overrides)
    return ExecutionRequest(**values)


def _provider(**overrides: Any) -> SimulationProvider:
    model = load_model_registry().get_model(MODEL_KEY)
    values: dict[str, Any] = {"model": model, "seed": 42}
    values.update(overrides)
    return SimulationProvider(**values)


def test_simulation_provider_satisfies_contract() -> None:
    provider = _provider()

    assert isinstance(provider, ProviderAdapter)
    assert provider.provider_name == ProviderName.SIMULATION.value
    assert provider.health().configured is True
    assert provider.health().invocation_allowed is True
    assert provider.health().evidence_source is EvidenceSource.SIMULATED
    assert provider.capabilities().supports_text_generation is True
    assert asyncio.run(provider.aclose()) is None


def test_identical_request_seed_and_configuration_are_deterministic() -> None:
    provider = _provider()
    model = load_model_registry().get_model(MODEL_KEY)
    request = _request()

    first = asyncio.run(provider.execute(request, model))
    second = asyncio.run(provider.execute(request, model))

    assert first.text == second.text
    assert first.identity == second.identity
    assert first.usage == second.usage
    assert first.timing.synthetic_provider_latency_ms == second.timing.synthetic_provider_latency_ms
    assert first.synthetic_cost == second.synthetic_cost


def test_different_seed_changes_simulated_output() -> None:
    request = _request()

    first = asyncio.run(
        _provider(seed=1).execute(request, load_model_registry().get_model(MODEL_KEY))
    )
    second = asyncio.run(
        _provider(seed=2).execute(request, load_model_registry().get_model(MODEL_KEY))
    )

    assert first.text != second.text
    assert first.identity.provider_request_id != second.identity.provider_request_id


def test_simulation_is_deterministic_across_processes(tmp_path: Path) -> None:
    model = load_model_registry().get_model(MODEL_KEY)
    expected = asyncio.run(_provider().execute(_request(), model)).text
    code = (
        "import asyncio\n"
        "from cortexroute.domain import ConversationMessage, ExecutionRequest, "
        "EvidenceSource, MessageRole\n"
        "from cortexroute.providers import SimulationProvider\n"
        "from cortexroute.registry import load_model_registry\n"
        f"marker = {PROMPT_MARKER!r}\n"
        "model = load_model_registry().get_model('simulation/mock-echo-v1')\n"
        "request = ExecutionRequest(request_id='req-simulation-1', "
        "model_key=model.model_key, "
        "messages=(ConversationMessage(role=MessageRole.USER, content=marker),), "
        "temperature=0.25, max_output_tokens=128, evidence_source=EvidenceSource.SIMULATED)\n"
        "provider = SimulationProvider(model=model, seed=42)\n"
        "print(asyncio.run(provider.execute(request, model)).text)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_global_random_state_is_unchanged() -> None:
    provider = _provider()
    model = load_model_registry().get_model(MODEL_KEY)
    state = random.getstate()

    asyncio.run(provider.execute(_request(), model))

    assert random.getstate() == state


def test_simulated_values_are_labelled_and_content_is_not_echoed() -> None:
    provider = _provider()
    model = load_model_registry().get_model(MODEL_KEY)

    response = asyncio.run(provider.execute(_request(), model))

    assert response.evidence_source is EvidenceSource.SIMULATED
    assert response.identity.provider is ProviderName.SIMULATION
    assert response.identity.provider_request_id is not None
    assert response.identity.provider_request_id.startswith("sim-")
    assert response.usage.total_tokens is not None
    assert response.timing.synthetic_provider_latency_ms is not None
    assert response.timing.synthetic_provider_latency_ms > 0
    assert response.timing.software_duration_ms >= 0
    assert response.timing.software_duration_ms != response.timing.synthetic_provider_latency_ms
    assert response.timing.provider_reported_total_ms is None
    assert PROMPT_MARKER not in response.text
    assert PROMPT_MARKER not in str(response.identity.provider_request_id)


def test_synthetic_cost_uses_decimal_fixture() -> None:
    price = Decimal("0.000500")
    provider = _provider(synthetic_price_per_1k_usd=price)
    model = load_model_registry().get_model(MODEL_KEY)

    response = asyncio.run(provider.execute(_request(), model))

    assert response.synthetic_cost is not None
    assert response.synthetic_cost.source == "synthetic"
    assert isinstance(response.synthetic_cost.amount, Decimal)
    expected = (
        (Decimal(response.usage.input_tokens or 0) + Decimal(response.usage.output_tokens or 0))
        * price
        / Decimal(1000)
    ).quantize(Decimal("0.000001"))
    assert response.synthetic_cost.amount == expected
    assert "catalog" in response.synthetic_cost.basis
    assert "not catalog pricing" in response.synthetic_cost.basis


def test_unknown_price_is_not_zero() -> None:
    provider = _provider()
    model = load_model_registry().get_model(MODEL_KEY)

    response = asyncio.run(provider.execute(_request(), model))

    assert response.synthetic_cost is None


def test_synthetic_price_validation() -> None:
    with pytest.raises(ValueError):
        _provider(synthetic_price_per_1k_usd=Decimal("-0.1"))
    with pytest.raises(TypeError):
        _provider(synthetic_price_per_1k_usd=0.1)


@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    [
        (SimulationFailure.MISSING_CREDENTIAL, FailureCode.MISSING_CREDENTIAL),
        (SimulationFailure.TIMEOUT, FailureCode.TIMEOUT),
        (SimulationFailure.RATE_LIMITED, FailureCode.RATE_LIMITING),
        (SimulationFailure.PROVIDER_ERROR, FailureCode.UNKNOWN_PROVIDER_ERROR),
        (SimulationFailure.INVALID_RESPONSE, FailureCode.INVALID_RESPONSE),
        (SimulationFailure.SERVED_MODEL_MISMATCH, FailureCode.SERVED_MODEL_MISMATCH),
        (SimulationFailure.COST_LIMIT_BREACH, FailureCode.COST_LIMIT_REJECTION),
    ],
)
def test_injected_failures_are_deterministic_and_sanitized(
    scenario: SimulationFailure, expected_code: FailureCode
) -> None:
    provider = _provider(failure_scenario=scenario)
    model = load_model_registry().get_model(MODEL_KEY)
    request = _request()

    with pytest.raises(ProviderInvocationError) as first:
        asyncio.run(provider.execute(request, model))
    with pytest.raises(ProviderInvocationError) as second:
        asyncio.run(provider.execute(request, model))

    assert first.value.error is not second.value.error
    assert first.value.error.code is expected_code
    assert first.value.error.evidence_source is EvidenceSource.SIMULATED
    assert first.value.error.message == second.value.error.message
    assert PROMPT_MARKER not in first.value.error.message
