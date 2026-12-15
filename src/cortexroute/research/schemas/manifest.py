"""Experiment manifest, state, and reservation schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.domain import ProviderName
from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    EvidenceMode,
    ExperimentStatus,
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    check_identifier,
    finite_decimal,
    finite_non_negative_float,
    utc_datetime,
)


class AuthorizationScope(ResearchStrictModel):
    approval_id: str
    approver: str
    scope: str
    expires_at_utc: datetime
    dry_run: bool = True

    @field_validator("approval_id", "approver", "scope")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("expires_at_utc")
    @classmethod
    def _exp(cls, value: Any) -> datetime:
        return utc_datetime(value, "expires_at_utc")


class ExperimentLimits(ResearchStrictModel):
    max_requests: int = Field(ge=1, le=10_000)
    max_requests_per_model: dict[str, int] = Field(default_factory=dict)
    max_estimated_cost_usd_per_request: str = Field(default="0")
    max_estimated_cost_usd_aggregate: str = Field(default="0")
    timeout_seconds: float = Field(gt=0, le=600)
    max_input_chars: int = Field(ge=1, le=100_000)
    max_output_tokens: int = Field(ge=1, le=4096)
    cloud_concurrency: int = Field(default=1, ge=1, le=4)

    @field_validator("max_estimated_cost_usd_per_request", "max_estimated_cost_usd_aggregate")
    @classmethod
    def _decimal_str(cls, value: Any) -> str:
        amount = finite_decimal(value, "cost_limit")
        return format(amount, "f")

    @field_validator("timeout_seconds")
    @classmethod
    def _timeout(cls, value: Any) -> float:
        return finite_non_negative_float(value, "timeout_seconds")


class EnvironmentPolicy(ResearchStrictModel):
    local_execution_sequential: bool = True
    warm_cold_policy: Literal["cold", "warm", "documented"] = "documented"
    quota_checks_required: bool = True
    retries_enabled: bool = False
    fallback_enabled: bool = False


ExecutionPurpose = Literal["empirical", "verification"]


class ExperimentManifest(HashedRecord):
    """Immutable experiment configuration and authorization (frozen)."""

    schema_version: SchemaVersion = SchemaVersion.V1_0
    experiment_id: str
    git_commit: str
    dataset_version: str
    query_manifest_ref: str
    allowed_models: tuple[str, ...] = Field(min_length=1)
    allowed_providers: tuple[ProviderName, ...] = Field(min_length=1)
    execution_mode: EvidenceMode
    execution_purpose: ExecutionPurpose = "empirical"
    authorization: AuthorizationScope
    limits: ExperimentLimits
    pricing_snapshot_ref: str | None = None
    random_seed: int
    repetitions: int = Field(ge=1, le=10)
    environment_policy: EnvironmentPolicy
    created_at_utc: datetime
    status: ExperimentStatus = ExperimentStatus.PLANNED

    @field_validator("experiment_id", "dataset_version", "git_commit")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("query_manifest_ref")
    @classmethod
    def _query_manifest_ref(cls, value: Any) -> str:
        text = bounded_text(value, "query_manifest_ref", min_length=1, max_length=512)
        if ".." in text or "\\" in text:
            raise ValueError("query_manifest_ref must be a safe relative reference")
        return text

    @field_validator("allowed_models")
    @classmethod
    def _models(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("allowed_models must be a sequence")
        items = [bounded_text(v, "allowed_model", min_length=1, max_length=128) for v in value]
        if len(set(items)) != len(items):
            raise ValueError("allowed_models must be unique")
        return tuple(items)

    @field_validator("allowed_providers")
    @classmethod
    def _providers(cls, value: Any) -> tuple[ProviderName, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("allowed_providers must be a sequence")
        items = tuple(value)
        if len(set(items)) != len(items):
            raise ValueError("allowed_providers must be unique")
        return items

    @field_validator("random_seed")
    @classmethod
    def _seed(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("random_seed must be an integer")
        return value

    @field_validator("pricing_snapshot_ref")
    @classmethod
    def _pricing(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "pricing_snapshot_ref", min_length=1, max_length=256)

    @field_validator("created_at_utc")
    @classmethod
    def _created(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> ExperimentManifest:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.execution_mode is EvidenceMode.REAL and self.authorization.dry_run:
            raise ValueError("real execution mode requires dry_run=false in authorization")
        if self.environment_policy.retries_enabled:
            raise ValueError("retries_enabled must be false for Stage 4A harness")
        if self.environment_policy.fallback_enabled:
            raise ValueError("fallback_enabled must be false for Stage 4A harness")
        dumped = self.model_dump(mode="json")
        expected = record_checksum(dumped)
        if self.checksum_sha256 != expected:
            legacy = dict(dumped)
            legacy.pop("execution_purpose", None)
            if record_checksum(legacy) != self.checksum_sha256:
                raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> ExperimentManifest:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)


class ExperimentState(ResearchStrictModel):
    """Mutable state persisted separately from immutable manifest."""

    schema_version: SchemaVersion = SchemaVersion.V1_0
    experiment_id: str
    status: ExperimentStatus
    completed_requests: int = Field(default=0, ge=0)
    failed_requests: int = Field(default=0, ge=0)
    reserved_requests: int = Field(default=0, ge=0)
    estimated_cost_usd_spent: str = Field(default="0")
    last_updated_utc: datetime
    checkpoint_ref: str | None = None

    @field_validator("experiment_id")
    @classmethod
    def _exp_id(cls, value: Any) -> str:
        return check_identifier(value, "experiment_id")

    @field_validator("estimated_cost_usd_spent")
    @classmethod
    def _cost(cls, value: Any) -> str:
        amount = finite_decimal(value, "estimated_cost_usd_spent")
        return format(amount, "f")

    @field_validator("last_updated_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "last_updated_utc")


class AttemptReservation(HashedRecord):
    """Append-only reservation/attempt event."""

    schema_version: SchemaVersion = SchemaVersion.V1_0
    reservation_id: str
    experiment_id: str
    query_id: str
    model_key: str
    repetition: int = Field(ge=1, le=10)
    config_hash: str
    state: AttemptReservationState
    created_at_utc: datetime
    updated_at_utc: datetime
    note: str | None = None

    @field_validator("reservation_id", "experiment_id", "query_id", "model_key", "config_hash")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("created_at_utc", "updated_at_utc")
    @classmethod
    def _ts(cls, value: Any, info: Any) -> datetime:
        return utc_datetime(value, info.field_name)

    @field_validator("note")
    @classmethod
    def _note(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "note", min_length=1, max_length=512)

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> AttemptReservation:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if self.updated_at_utc < self.created_at_utc:
            raise ValueError("updated_at_utc must not be before created_at_utc")
        dumped = self.model_dump(mode="json")
        expected = record_checksum(dumped)
        if self.checksum_sha256 != expected:
            legacy = dict(dumped)
            legacy.pop("execution_purpose", None)
            if record_checksum(legacy) != self.checksum_sha256:
                raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> AttemptReservation:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
