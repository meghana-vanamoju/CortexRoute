"""Validation report schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    check_identifier,
    utc_datetime,
)


class ValidationIssue(ResearchStrictModel):
    severity: str
    code: str
    message: str
    record_ref: str | None = None

    @field_validator("severity", "code", "message")
    @classmethod
    def _text(cls, value: Any, info: Any) -> str:
        return bounded_text(value, info.field_name, min_length=1, max_length=500)

    @field_validator("record_ref")
    @classmethod
    def _ref(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "record_ref", min_length=1, max_length=256)


class DatasetValidationReport(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    report_id: str
    dataset_version: str
    generated_at_utc: datetime
    status: str
    checks: dict[str, Any] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    issues: tuple[ValidationIssue, ...] = ()
    input_checksums: dict[str, str] = Field(default_factory=dict)

    @field_validator("report_id", "dataset_version", "status")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("generated_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "generated_at_utc")

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> DatasetValidationReport:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> DatasetValidationReport:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
