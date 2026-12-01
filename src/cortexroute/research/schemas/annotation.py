"""Query annotation schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    DatasetSplit,
    ExpectedAnswerType,
    HashedRecord,
    QueryComplexity,
    QueryIntent,
    SchemaVersion,
    SensitivityClass,
    bounded_text,
    check_identifier,
    utc_datetime,
)


class QueryAnnotation(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    annotation_id: str
    query_id: str
    dataset_version: str
    split: DatasetSplit = DatasetSplit.UNASSIGNED
    annotation_version: str
    intent: QueryIntent
    complexity: QueryComplexity
    complexity_rationale: str
    expected_answer_type: ExpectedAnswerType
    reference_answer: str | None = None
    evaluation_criteria: tuple[str, ...] = Field(min_length=1)
    deterministic_checks: tuple[str, ...] = ()
    capability_requirements: tuple[str, ...] = Field(min_length=1)
    sensitivity_class: SensitivityClass = SensitivityClass.LOW
    annotator_id: str
    annotated_at_utc: datetime

    @field_validator(
        "annotation_id",
        "query_id",
        "dataset_version",
        "annotation_version",
        "annotator_id",
    )
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("complexity_rationale")
    @classmethod
    def _rationale(cls, value: Any) -> str:
        return bounded_text(value, "complexity_rationale", min_length=3, max_length=2000)

    @field_validator("reference_answer")
    @classmethod
    def _reference_answer(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "reference_answer", min_length=1, max_length=20_000)

    @field_validator("evaluation_criteria", "deterministic_checks", "capability_requirements")
    @classmethod
    def _str_tuple(cls, value: Any, info: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence")
        items = [bounded_text(v, info.field_name, min_length=1, max_length=128) for v in value]
        if len(set(items)) != len(items):
            raise ValueError(f"{info.field_name} must not contain duplicates")
        return tuple(items)

    @field_validator("annotated_at_utc")
    @classmethod
    def _annotated_at(cls, value: Any) -> datetime:
        return utc_datetime(value, "annotated_at_utc")

    @model_validator(mode="after")
    def _validate_record(self, info: ValidationInfo) -> QueryAnnotation:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> QueryAnnotation:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
