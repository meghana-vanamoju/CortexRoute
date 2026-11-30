"""Allowlisted telemetry records; no prompt, completion, or raw payload fields."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cortexroute.domain import (
    CostEstimate,
    EvidenceSource,
    FailureCode,
    FinishReason,
    ProviderName,
    ProviderRoutingMetadata,
    ProviderTiming,
    Retryability,
    TokenUsage,
)

_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:/-]{1,160}$")


class ExecutionStatus(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"


class TelemetryRecord(BaseModel):
    """Sanitized execution metadata with explicit evidence provenance.

    ``redaction_applied`` is an intent marker for the allowlisted-field policy.
    It is not proof that every sensitive value was removed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)

    telemetry_id: str
    request_id: str
    execution_id: str
    run_id: str | None = None
    provider: ProviderName
    model_key: str
    requested_model_id: str
    served_model_id: str | None = None
    resolved_model_revision: str | None = None
    provider_request_id: str | None = None
    execution_mode: Literal["simulation"] = "simulation"
    attempt: int = Field(default=1, ge=1)
    status: ExecutionStatus
    failure_code: FailureCode | None = None
    retryability: Retryability | None = None
    finish_reason: FinishReason | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    timing: ProviderTiming
    cost: CostEstimate | None = None
    routing_metadata: ProviderRoutingMetadata | None = None
    registry_version: str
    provider_metadata_version: str
    pricing_snapshot_id: str | None = None
    evidence_source: EvidenceSource
    timestamp_utc: datetime
    redaction_applied: bool = True

    @field_validator(
        "telemetry_id",
        "request_id",
        "execution_id",
        "run_id",
        "model_key",
        "requested_model_id",
        "served_model_id",
        "resolved_model_revision",
        "provider_request_id",
        "registry_version",
        "provider_metadata_version",
        "pricing_snapshot_id",
    )
    @classmethod
    def _validate_identifier(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
            raise ValueError("telemetry identifier is invalid")
        return value

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware UTC")
        if value.utcoffset() != timedelta(0):
            raise ValueError("timestamp must use UTC")
        return value

    @field_validator("cost")
    @classmethod
    def _validate_cost(cls, value: Any) -> CostEstimate | None:
        if value is None:
            return None
        if not isinstance(value, CostEstimate):
            raise TypeError("telemetry cost must be a CostEstimate")
        if value.currency != "USD":
            raise ValueError("telemetry cost currency must be USD")
        return value


def utc_now() -> datetime:
    """Return an aware UTC timestamp for telemetry."""

    return datetime.now(UTC)


__all__ = ["ExecutionStatus", "ProviderRoutingMetadata", "TelemetryRecord", "utc_now"]
