from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from cortexroute.domain import FailureCode, ProviderName, TokenUsage
from cortexroute.research.schemas.common import (
    EvidenceMode,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.observation import ExecutionObservation


def _base_obs(**kw: Any) -> dict[str, Any]:
    base = dict(
        observation_id="o1",
        experiment_id="exp1",
        query_id="q1",
        repetition=1,
        requested_model_key="ollama/llama3.2:latest",
        requested_provider=ProviderName.OLLAMA,
        execution_mode=EvidenceMode.MOCK,
        evidence_class=ObservationEvidenceClass.MOCK_VERIFIED,
        started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        ended_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        end_to_end_latency_ms=10.0,
        usage=TokenUsage(input_tokens=1, output_tokens=1, total_tokens=2),
        status=ObservationStatus.SUCCESS,
        config_hash="cfg1",
    )
    base.update(kw)
    return base


def test_rejects_negative_latency() -> None:
    with pytest.raises(ValidationError):
        ExecutionObservation.build(**_base_obs(end_to_end_latency_ms=-1.0))


def test_rejects_path_traversal_artifact_ref() -> None:
    with pytest.raises(ValidationError):
        ExecutionObservation.build(**_base_obs(response_artifact_ref="../secret.txt"))
    with pytest.raises(ValidationError):
        ExecutionObservation.build(**_base_obs(response_artifact_ref="/etc/passwd"))


def test_rejects_real_with_mock_evidence() -> None:
    with pytest.raises(ValidationError):
        ExecutionObservation.build(
            **_base_obs(
                execution_mode=EvidenceMode.REAL,
                evidence_class=ObservationEvidenceClass.MOCK_VERIFIED,
            )
        )


def test_rejects_inconsistent_failure_state() -> None:
    with pytest.raises(ValidationError):
        ExecutionObservation.build(
            **_base_obs(status=ObservationStatus.FAILURE)
        )  # missing failure_code
    with pytest.raises(ValidationError):
        ExecutionObservation.build(
            **_base_obs(
                status=ObservationStatus.SUCCESS, failure_code=FailureCode.INTERNAL_ADAPTER_ERROR
            )
        )


def test_rejects_bad_timestamp_order() -> None:
    with pytest.raises(ValidationError):
        ExecutionObservation.build(
            **_base_obs(
                started_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
                ended_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )
