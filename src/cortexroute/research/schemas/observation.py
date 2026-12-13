"""Execution observation schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.domain import (
    CostEstimate,
    FailureCode,
    ProviderName,
    ProviderTiming,
    TokenUsage,
)
from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    EvidenceMode,
    HashedRecord,
    ObservationEvidenceClass,
    ObservationStatus,
    SchemaVersion,
    bounded_text,
    check_identifier,
    finite_non_negative_float,
    utc_datetime,
)
from cortexroute.research.schemas.manifest import ExecutionPurpose


class ExecutionObservation(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    observation_id: str
    experiment_id: str
    query_id: str
    repetition: int = Field(ge=1, le=10)
    requested_model_key: str
    requested_provider: ProviderName
    actual_provider: ProviderName | None = None
    actual_served_model_id: str | None = None
    model_digest: str | None = None
    model_revision: str | None = None
    execution_mode: EvidenceMode
    execution_purpose: ExecutionPurpose = "empirical"
    evidence_class: ObservationEvidenceClass
    started_at_utc: datetime
    ended_at_utc: datetime | None = None
    end_to_end_latency_ms: float | None = None
    provider_timing: ProviderTiming | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost: CostEstimate | None = None
    provider_reported_cost: CostEstimate | None = None
    pricing_snapshot_ref: str | None = None
    status: ObservationStatus
    failure_code: FailureCode | None = None
    http_status_code: int | None = Field(default=None, ge=100, le=599)
    diagnostic_reason: str | None = None
    response_artifact_ref: str | None = None
    response_sha256: str | None = None
    config_hash: str

    @field_validator(
        "observation_id",
        "experiment_id",
        "query_id",
        "requested_model_key",
        "config_hash",
    )
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator(
        "actual_served_model_id", "model_digest", "model_revision", "pricing_snapshot_ref"
    )
    @classmethod
    def _optional_ids(cls, value: Any, info: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, info.field_name, min_length=1, max_length=256)

    @field_validator("diagnostic_reason")
    @classmethod
    def _diagnostic(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "diagnostic_reason", min_length=1, max_length=128)

    @field_validator("response_artifact_ref")
    @classmethod
    def _artifact_ref(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = bounded_text(value, "response_artifact_ref", min_length=1, max_length=512)
        if ".." in text or text.startswith("/") or "\\" in text:
            raise ValueError("response_artifact_ref must be an opaque safe reference")
        return text

    @field_validator("response_sha256")
    @classmethod
    def _sha(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "response_sha256", min_length=64, max_length=64).lower()

    @field_validator("started_at_utc", "ended_at_utc")
    @classmethod
    def _ts(cls, value: Any, info: Any) -> datetime | None:
        if value is None:
            return None
        return utc_datetime(value, info.field_name)

    @field_validator("end_to_end_latency_ms")
    @classmethod
    def _latency(cls, value: Any) -> float | None:
        if value is None:
            return None
        return finite_non_negative_float(value, "end_to_end_latency_ms")

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> ExecutionObservation:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.ended_at_utc is not None and self.ended_at_utc < self.started_at_utc:
            raise ValueError("ended_at_utc must not be before started_at_utc")
        if self.status is ObservationStatus.SUCCESS and self.failure_code is not None:
            raise ValueError("success observation cannot have failure_code")
        if self.status is ObservationStatus.FAILURE and self.failure_code is None:
            raise ValueError("failure observation requires failure_code")
        if self.evidence_class is ObservationEvidenceClass.SIMULATED and self.execution_mode != (
            EvidenceMode.SIMULATION
        ):
            raise ValueError("simulated evidence requires simulation mode")
        if (
            self.evidence_class is ObservationEvidenceClass.MOCK_VERIFIED
            and self.execution_mode != (EvidenceMode.MOCK)
        ):
            raise ValueError("mock_verified evidence requires mock mode")
        if self.execution_mode is EvidenceMode.REAL and self.evidence_class in {
            ObservationEvidenceClass.SIMULATED,
            ObservationEvidenceClass.MOCK_VERIFIED,
        }:
            raise ValueError("real execution cannot produce simulated/mock evidence")
        if self.provider_reported_cost is not None and self.provider_reported_cost.source != (
            "provider-reported"
        ):
            raise ValueError("provider_reported_cost must have provider-reported source")
        dumped = self.model_dump(mode="json")
        expected = record_checksum(dumped)
        if self.checksum_sha256 != expected:
            # Legacy compat: pre-execution_purpose records were checksummed without this field.
            legacy = dict(dumped)
            legacy.pop("execution_purpose", None)
            if record_checksum(legacy) != self.checksum_sha256:
                raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> ExecutionObservation:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
