"""Unit tests for provider-neutral typed contracts."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from cortexroute.domain import (
    ConversationMessage,
    CostEstimate,
    EvidenceSource,
    ExecutionOutcome,
    ExecutionRequest,
    MessageRole,
    NormalizedResponse,
    ProviderIdentity,
    ProviderName,
    ProviderRoutingMetadata,
    ProviderTiming,
    TokenUsage,
)


def _request(**overrides: Any) -> ExecutionRequest:
    values: dict[str, Any] = {
        "request_id": "req-contract-1",
        "model_key": "simulation/mock-echo-v1",
        "messages": (ConversationMessage(role=MessageRole.USER, content="hello"),),
    }
    values.update(overrides)
    return ExecutionRequest(**values)


def _identity(**overrides: Any) -> ProviderIdentity:
    values: dict[str, Any] = {
        "provider": ProviderName.SIMULATION,
        "requested_model_id": "mock-echo-v1",
        "served_model_id": None,
        "provider_request_id": None,
    }
    values.update(overrides)
    return ProviderIdentity(**values)


def _response(**overrides: Any) -> NormalizedResponse:
    values: dict[str, Any] = {
        "text": "Synthetic response.",
        "identity": _identity(),
        "usage": TokenUsage(),
        "timing": ProviderTiming(software_duration_ms=1.25),
        "evidence_source": EvidenceSource.SIMULATED,
    }
    values.update(overrides)
    return NormalizedResponse(**values)


def test_request_defaults_are_bounded() -> None:
    request = _request()

    assert request.temperature == 0.0
    assert request.max_output_tokens == 512
    assert request.evidence_source is EvidenceSource.SIMULATED
    assert request.messages[-1].role is MessageRole.USER


@pytest.mark.parametrize(
    "overrides",
    [
        {"request_id": "bad id"},
        {"request_id": "x" * 65},
        {"model_key": "Uppercase/Model"},
        {"messages": ()},
        {"messages": (ConversationMessage(role=MessageRole.SYSTEM, content="instructions"),)},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"max_output_tokens": 0},
        {"max_output_tokens": 32_769},
    ],
)
def test_invalid_request_values_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _request(**overrides)


def test_multiple_system_messages_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _request(
            messages=(
                ConversationMessage(role=MessageRole.SYSTEM, content="first"),
                ConversationMessage(role=MessageRole.SYSTEM, content="second"),
                ConversationMessage(role=MessageRole.USER, content="query"),
            )
        )


def test_optional_usage_metadata_stays_none() -> None:
    usage = TokenUsage(input_tokens=7)

    assert usage.input_tokens == 7
    assert usage.output_tokens is None
    assert usage.cached_tokens is None
    assert usage.total_tokens is None


def test_provider_identity_fields_are_distinct_and_optional() -> None:
    identity = _identity(
        provider_request_id="provider-req-42",
        served_model_id="mock-echo-v1:revision",
        resolved_model_revision="revision-1",
    )

    assert identity.provider_request_id == "provider-req-42"
    assert identity.served_model_id == "mock-echo-v1:revision"
    assert identity.resolved_model_revision == "revision-1"


def test_reported_model_ids_reject_unsafe_characters() -> None:
    with pytest.raises(ValidationError):
        _identity(served_model_id="model?key=secret")


def test_timing_separates_actual_and_synthetic_values() -> None:
    timing = ProviderTiming(
        software_duration_ms=3.5,
        provider_reported_total_ms=12.0,
        provider_reported_load_ms=4.0,
        provider_reported_eval_ms=8.0,
        synthetic_provider_latency_ms=25.0,
    )

    assert timing.software_duration_ms == 3.5
    assert timing.provider_reported_total_ms == 12.0
    assert timing.synthetic_provider_latency_ms == 25.0


def test_non_finite_timing_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ProviderTiming(software_duration_ms=float("inf"))


def test_cost_uses_decimal_and_explicit_source() -> None:
    cost = CostEstimate(amount=Decimal("0.000123"), source="synthetic", basis="test fixture")

    assert isinstance(cost.amount, Decimal)
    assert cost.amount == Decimal("0.000123")
    assert cost.currency == "USD"


def test_unknown_cost_is_not_represented_as_zero() -> None:
    response = _response(synthetic_cost=None)

    assert response.synthetic_cost is None


def test_normalized_response_has_no_provider_raw_fields() -> None:
    response = _response()

    assert "raw" not in response.model_dump()
    with pytest.raises(ValidationError):
        NormalizedResponse.model_validate(
            {
                "text": "ok",
                "identity": _identity().model_dump(),
                "timing": ProviderTiming(software_duration_ms=1.0).model_dump(),
                "raw_provider_payload": {"secret": "value"},
            }
        )


def test_routing_metadata_is_allowlisted_and_rejects_raw_fields() -> None:
    metadata = ProviderRoutingMetadata(
        attempt=1,
        region="iad",
        selected_provider="OpenAI",
        selected_endpoint_model="openai/gpt-oss-20b",
        available_endpoint_count=1,
    )

    dumped = metadata.model_dump()
    assert dumped == {
        "attempt": 1,
        "region": "iad",
        "selected_provider": "OpenAI",
        "selected_endpoint_model": "openai/gpt-oss-20b",
        "available_endpoint_count": 1,
    }
    with pytest.raises(ValidationError):
        ProviderRoutingMetadata.model_validate({**dumped, "generation_time": 2016})

    with pytest.raises(ValidationError):
        ProviderRoutingMetadata(region="sensitive raw metadata text")


def test_execution_outcome_requires_exactly_one_payload() -> None:
    with pytest.raises(ValidationError):
        ExecutionOutcome(request_id="req-1", status="success")
    with pytest.raises(ValidationError):
        ExecutionOutcome(request_id="req-1", status="failure", response=_response())
