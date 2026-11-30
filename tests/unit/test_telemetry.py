"""Unit tests for bounded in-memory telemetry."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from cortexroute.domain import (
    CostEstimate,
    EvidenceSource,
    FailureCode,
    FinishReason,
    ProviderName,
    ProviderTiming,
    Retryability,
    TokenUsage,
)
from cortexroute.telemetry import (
    ExecutionStatus,
    InMemoryTelemetrySink,
    ProviderRoutingMetadata,
    TelemetryRecord,
)
from cortexroute.telemetry.records import utc_now


def _record(**overrides: Any) -> TelemetryRecord:
    values: dict[str, Any] = {
        "telemetry_id": "telemetry-1",
        "request_id": "req-1",
        "execution_id": "execution-1",
        "provider": ProviderName.SIMULATION,
        "model_key": "simulation/mock-echo-v1",
        "requested_model_id": "mock-echo-v1",
        "served_model_id": "mock-echo-v1",
        "status": ExecutionStatus.SUCCESS,
        "usage": TokenUsage(input_tokens=12, output_tokens=8, total_tokens=20),
        "timing": ProviderTiming(software_duration_ms=1.5, synthetic_provider_latency_ms=7.0),
        "cost": CostEstimate(amount=Decimal("0.000010"), source="synthetic", basis="test fixture"),
        "registry_version": "v1",
        "provider_metadata_version": "v1",
        "evidence_source": EvidenceSource.SIMULATED,
        "timestamp_utc": datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
        "redaction_applied": True,
    }
    values.update(overrides)
    return TelemetryRecord(**values)


def test_utc_now_is_timezone_aware_utc() -> None:
    now = utc_now()

    assert now.tzinfo is not None
    assert now.utcoffset() == UTC.utcoffset(None)


def test_telemetry_record_has_no_content_or_hash_fields() -> None:
    fields = set(TelemetryRecord.model_fields)

    assert not any("prompt" in field or "completion" in field for field in fields)
    assert not any("raw" in field or "hash" in field for field in fields)
    assert "redaction_applied" in fields

    with pytest.raises(ValidationError):
        TelemetryRecord.model_validate(
            {
                **_record().model_dump(),
                "raw_prompt": "synthetic-secret-prompt",
            }
        )


def test_telemetry_record_carries_only_allowlisted_routing_metadata() -> None:
    routing = ProviderRoutingMetadata(
        attempt=1,
        region="iad",
        selected_provider="OpenAI",
        selected_endpoint_model="openai/gpt-oss-20b",
        available_endpoint_count=1,
    )
    record = _record(routing_metadata=routing)

    assert record.routing_metadata == routing
    dumped = record.model_dump()
    assert dumped["routing_metadata"]["selected_provider"] == "OpenAI"
    assert "strategy" not in dumped["routing_metadata"]
    assert "summary" not in dumped["routing_metadata"]


def test_telemetry_record_rejects_non_utc_timestamps() -> None:
    with pytest.raises(ValidationError):
        _record(timestamp_utc=datetime(2026, 11, 29, 12, 0))


def test_cost_uses_decimal_and_explicit_source() -> None:
    record = _record()

    assert record.cost is not None
    assert isinstance(record.cost.amount, Decimal)
    assert record.cost.source == "synthetic"
    assert record.execution_mode == "simulation"
    assert record.failure_code is None
    assert record.retryability is None


def test_failure_record_carries_sanitized_code_and_retryability() -> None:
    record = _record(
        status=ExecutionStatus.FAILURE,
        failure_code=FailureCode.TIMEOUT,
        retryability=Retryability.RETRYABLE,
        finish_reason=None,
        served_model_id=None,
        cost=None,
    )

    assert record.status is ExecutionStatus.FAILURE
    assert record.failure_code is FailureCode.TIMEOUT
    assert record.retryability is Retryability.RETRYABLE
    assert record.cost is None


def test_finish_reason_is_optional() -> None:
    record = _record(finish_reason=FinishReason.STOP)

    assert record.finish_reason is FinishReason.STOP


def test_sink_appends_records() -> None:
    sink = InMemoryTelemetrySink(capacity=2)

    assert sink.emit(_record()) is True
    assert len(sink.records()) == 1
    assert sink.records()[0].telemetry_id == "telemetry-1"


def test_sink_evicts_oldest_and_counts_drops() -> None:
    sink = InMemoryTelemetrySink(capacity=2)

    for index in range(3):
        assert sink.emit(_record(telemetry_id=f"telemetry-{index}")) is True

    ids = [record.telemetry_id for record in sink.records()]
    assert ids == ["telemetry-1", "telemetry-2"]
    assert sink.dropped_count == 1
    assert sink.eviction_policy == "oldest"

    sink.clear()
    assert sink.records() == ()
    assert sink.dropped_count == 1


def test_sink_rejects_invalid_records_without_raising() -> None:
    sink = InMemoryTelemetrySink(capacity=1)

    assert sink.emit("not-a-record") is False  # type: ignore[arg-type]
    assert sink.records() == ()
    assert sink.dropped_count == 0


def test_sink_failure_does_not_obscure_execution(monkeypatch: Any) -> None:
    class FailingBuffer:
        def __len__(self) -> int:
            return 0

        def append(self, _record: TelemetryRecord) -> None:
            raise RuntimeError("synthetic sink failure")

        def clear(self) -> None:
            return None

        def __iter__(self) -> Any:
            return iter(())

    sink = InMemoryTelemetrySink(capacity=1)
    monkeypatch.setattr(sink, "_records", FailingBuffer())

    assert sink.emit(_record()) is False
    assert sink.records() == ()


@pytest.mark.parametrize("capacity", [0, -1, 100_001, True])
def test_sink_capacity_validation(capacity: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        InMemoryTelemetrySink(capacity=capacity)
