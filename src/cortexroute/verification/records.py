"""Sanitized verification records and evidence classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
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
    ProviderTiming,
    TokenUsage,
)
from cortexroute.telemetry.records import _IDENTIFIER

_EVIDENCE_LABEL = re.compile(r"^[a-z][a-z0-9-]{0,63}$")


@dataclass(frozen=True, slots=True)
class OllamaModelInspection:
    """Sanitized Ollama metadata used for pre-execution verification."""

    model_name: str
    digest: str | None = None
    context_length: int | None = None
    loaded_models: tuple[str, ...] = ()
    keep_alive: str | None = None


class EvidenceClassification(StrEnum):
    DOCUMENTATION_VERIFIED = "documentation-verified"
    CATALOG_LISTED = "catalog-listed"
    LOCALLY_OBSERVED = "locally-observed"
    MOCK_VERIFIED = "mock-verified"
    INFERENCE_VERIFIED = "inference-verified"
    NOT_EXECUTED = "not-executed"
    FAILED_REAL_ATTEMPT = "failed-real-attempt"
    SIMULATED = "simulated"
    MEASURED = "measured"
    ESTIMATED = "estimated"
    PROVIDER_REPORTED = "provider-reported"


ExecutionAuthorization = Literal[
    "simulation", "dry_run", "local_authorized", "cloud_authorized", "not_authorized"
]


class ResourceSnapshot(BaseModel):
    """A point-in-time resource observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp_utc: datetime
    available_ram_bytes: int = Field(ge=0)
    swap_total_bytes: int = Field(ge=0)
    swap_used_bytes: int = Field(ge=0)

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware UTC")
        if value.utcoffset() != timedelta(0):
            raise ValueError("timestamp must use UTC")
        return value


class ResourceFailureMeasurements(BaseModel):
    """Bounded sanitized resource measurements for a failed real attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_available_ram_mib: int | None = Field(default=None, ge=0)
    triggering_available_ram_mib: int | None = Field(default=None, ge=0)
    minimum_observed_available_ram_mib: int | None = Field(default=None, ge=0)
    initial_swap_used_mib: int | None = Field(default=None, ge=0)
    triggering_swap_used_mib: int | None = Field(default=None, ge=0)
    maximum_swap_growth_mib: int | None = Field(default=None, ge=0)
    configured_min_available_ram_mib: int = Field(ge=0)
    configured_max_swap_growth_mib: int = Field(ge=0)
    diagnostic_reason: str | None = None

    @field_validator("diagnostic_reason")
    @classmethod
    def _validate_diagnostic_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not re.fullmatch(r"^[a-z][a-z0-9_-]{0,63}$", value):
            raise ValueError("diagnostic reason is invalid")
        return value


class VerificationRecord(BaseModel):
    """Sanitized verification metadata. No raw prompts, completions, or payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)

    record_schema_version: str = "1.2"
    verification_run_id: str
    timestamp_utc: datetime
    git_commit: str | None = None
    git_dirty: bool | None = None
    registry_version: str
    provider_metadata_version: str
    requested_provider: ProviderName
    requested_model_key: str
    requested_model_id: str
    reported_served_model_id: str | None = None
    model_digest: str | None = None
    model_revision: str | None = None
    execution_authorization: ExecutionAuthorization
    synthetic_prompt_id: str
    cloud_authorized: bool = False
    pricing_source_url: str | None = None
    pricing_verified_at: datetime | None = None
    estimated_max_cost: CostEstimate | None = None
    execution_status: Literal["success", "failure", "dry_run", "not_executed"]
    request_count: int = Field(ge=1, le=1)
    adapter_invoked: bool = False
    http_request_dispatched: bool | None = None
    response_received: bool = False
    successful_inference: bool = False
    http_status_code: int | None = Field(default=None, ge=100, le=599)
    diagnostic_reason: str | None = None
    resource_failure_measurements: ResourceFailureMeasurements | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: FinishReason | None = None
    end_to_end_latency_ms: float | None = Field(default=None, ge=0.0)
    provider_timing: ProviderTiming | None = None
    resource_snapshots: tuple[ResourceSnapshot, ...] = ()
    cost: CostEstimate | None = None
    cost_evidence_source: EvidenceSource | None = None
    failure_code: FailureCode | None = None
    evidence_classification: EvidenceClassification
    prompt_compliance: bool | None = None
    redaction_applied: bool = True

    @field_validator(
        "verification_run_id",
        "requested_model_key",
        "requested_model_id",
        "reported_served_model_id",
        "model_digest",
        "model_revision",
        "registry_version",
        "provider_metadata_version",
        "git_commit",
        "synthetic_prompt_id",
    )
    @classmethod
    def _validate_identifier(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
            raise ValueError("verification identifier is invalid")
        return value

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware UTC")
        if value.utcoffset() != timedelta(0):
            raise ValueError("timestamp must use UTC")
        return value

    @field_validator("resource_snapshots", mode="before")
    @classmethod
    def _validate_snapshots(cls, value: Any) -> tuple[ResourceSnapshot, ...]:
        if value is None:
            return ()
        if isinstance(value, list):
            value = tuple(value)
        if not isinstance(value, tuple):
            raise ValueError("resource_snapshots must be a tuple")
        return value

    @field_validator("evidence_classification", mode="before")
    @classmethod
    def _validate_evidence_label(cls, value: Any) -> Any:
        if isinstance(value, EvidenceClassification):
            return value
        if isinstance(value, str) and not _EVIDENCE_LABEL.fullmatch(value):
            raise ValueError("evidence classification is invalid")
        return value

    @field_validator("diagnostic_reason")
    @classmethod
    def _validate_diagnostic_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not re.fullmatch(r"^[a-z][a-z0-9_-]{0,63}$", value):
            raise ValueError("diagnostic reason is invalid")
        return value


def utc_now() -> datetime:
    """Return an aware UTC timestamp for verification records."""

    return datetime.now(UTC)


__all__ = [
    "EvidenceClassification",
    "ResourceSnapshot",
    "VerificationRecord",
    "utc_now",
]
