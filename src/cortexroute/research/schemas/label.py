"""Empirical suitability label schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    DatasetSplit,
    HashedRecord,
    LabelStatus,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    check_identifier,
    finite_non_negative_float,
    utc_datetime,
)


class ModelOutcome(ResearchStrictModel):
    model_key: str
    eligible: bool
    quality_met: bool | None = None
    observation_count: int = Field(ge=0)
    successful_observations: int = Field(ge=0)
    failed_observations: int = Field(ge=0)
    missing_observations: int = Field(ge=0)
    reliability_rate: float | None = None
    median_latency_ms: float | None = None
    estimated_api_cost_usd: str | None = None
    local_computational_cost_usd: str | None = None
    capability_match: bool = True
    reasons: tuple[str, ...] = ()

    @field_validator("model_key")
    @classmethod
    def _model(cls, value: Any) -> str:
        return check_identifier(value, "model_key")

    @field_validator("reliability_rate")
    @classmethod
    def _rate(cls, value: Any) -> float | None:
        if value is None:
            return None
        v = finite_non_negative_float(value, "reliability_rate")
        if v > 1:
            raise ValueError("reliability_rate must be between 0 and 1")
        return v

    @field_validator("median_latency_ms")
    @classmethod
    def _latency(cls, value: Any) -> float | None:
        if value is None:
            return None
        return finite_non_negative_float(value, "median_latency_ms")

    @field_validator("estimated_api_cost_usd", "local_computational_cost_usd")
    @classmethod
    def _cost(cls, value: Any, info: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, info.field_name, min_length=1, max_length=64)

    @field_validator("reasons")
    @classmethod
    def _reasons(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("reasons must be a sequence")
        return tuple(bounded_text(v, "reason", min_length=1, max_length=128) for v in value)

    @model_validator(mode="after")
    def _validate(self) -> ModelOutcome:
        total = self.successful_observations + self.failed_observations + self.missing_observations
        if self.observation_count != total:
            raise ValueError("observation_count must equal success+failed+missing")
        if self.reliability_rate is not None:
            denom = self.successful_observations + self.failed_observations
            if denom == 0:
                raise ValueError("reliability_rate cannot be set without observed attempts")
        return self


class SuitabilityLabel(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    label_id: str
    query_id: str
    dataset_version: str
    label_policy_version: str
    generated_at_utc: datetime
    eligible_models: tuple[str, ...] = ()
    observations_used: tuple[str, ...] = ()
    assessments_used: tuple[str, ...] = ()
    model_outcomes: tuple[ModelOutcome, ...] = ()
    suitable_models: tuple[str, ...] = ()
    selected_models: tuple[str, ...] = ()
    label_status: LabelStatus
    selection_rationale: dict[str, Any] = Field(default_factory=dict)
    split: DatasetSplit = DatasetSplit.UNASSIGNED
    empirical: bool = False

    @field_validator("label_id", "query_id", "dataset_version", "label_policy_version")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("generated_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "generated_at_utc")

    @field_validator(
        "eligible_models",
        "observations_used",
        "assessments_used",
        "suitable_models",
        "selected_models",
    )
    @classmethod
    def _str_tuple(cls, value: Any, info: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence")
        return tuple(bounded_text(v, info.field_name, min_length=1, max_length=128) for v in value)

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> SuitabilityLabel:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        selected = set(self.selected_models)
        suitable = set(self.suitable_models)
        eligible = set(self.eligible_models)
        if not selected.issubset(suitable):
            raise ValueError("selected_models must be a subset of suitable_models")
        if not suitable.issubset(eligible):
            raise ValueError("suitable_models must be a subset of eligible_models")
        if self.label_status is LabelStatus.INSUFFICIENT_EVIDENCE and (suitable or selected):
            raise ValueError("insufficient_evidence cannot have suitable/selected models")
        if self.label_status is LabelStatus.NO_SUITABLE_MODEL and selected:
            raise ValueError("no_suitable_model cannot have selected models")
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> SuitabilityLabel:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
