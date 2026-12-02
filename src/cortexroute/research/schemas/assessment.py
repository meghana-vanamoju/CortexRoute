"""Quality assessment schema."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    AssessmentType,
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    check_identifier,
    finite_non_negative_float,
    utc_datetime,
)


class CriterionEvidenceState(StrEnum):
    SCORED = "scored"
    NOT_APPLICABLE = "not_applicable"
    MISSING_EVIDENCE = "missing_evidence"


class CriterionScore(ResearchStrictModel):
    criterion: str
    applicable: bool
    score: float | None = None
    max_score: float = Field(gt=0)
    evidence_state: CriterionEvidenceState
    notes: str | None = None

    @field_validator("criterion")
    @classmethod
    def _criterion(cls, value: Any) -> str:
        return bounded_text(value, "criterion", min_length=1, max_length=128)

    @field_validator("score")
    @classmethod
    def _score(cls, value: Any) -> float | None:
        if value is None:
            return None
        return finite_non_negative_float(value, "score")

    @field_validator("max_score")
    @classmethod
    def _max(cls, value: Any) -> float:
        v = finite_non_negative_float(value, "max_score")
        if v <= 0:
            raise ValueError("max_score must be > 0")
        return v

    @field_validator("notes")
    @classmethod
    def _notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "notes", min_length=1, max_length=1000)

    @model_validator(mode="after")
    def _validate_state(self) -> CriterionScore:
        if self.evidence_state is CriterionEvidenceState.NOT_APPLICABLE:
            if self.applicable or self.score is not None:
                raise ValueError(
                    "not_applicable criteria must have applicable=false and score=null"
                )
        elif self.evidence_state is CriterionEvidenceState.MISSING_EVIDENCE:
            if not self.applicable or self.score is not None:
                raise ValueError("missing_evidence criteria must be applicable with score=null")
        else:
            if not self.applicable or self.score is None:
                raise ValueError("scored criteria must be applicable with a score")
            if self.score > self.max_score:
                raise ValueError("score cannot exceed max_score")
        return self


class QualityAssessment(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    assessment_id: str
    observation_id: str
    query_id: str
    rubric_version: str
    assessment_type: AssessmentType
    assessor_id: str
    assessed_at_utc: datetime
    scores: tuple[CriterionScore, ...] = Field(min_length=1)
    hard_fail_reasons: tuple[str, ...] = ()
    overall_quality_score: float | None = None
    meets_minimum_quality: bool | None = None
    notes_ref: str | None = None
    blind_review: bool = False

    @field_validator("assessment_id", "observation_id", "query_id", "rubric_version", "assessor_id")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("assessed_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "assessed_at_utc")

    @field_validator("hard_fail_reasons")
    @classmethod
    def _reasons(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("hard_fail_reasons must be a sequence")
        items = [bounded_text(v, "hard_fail_reason", min_length=1, max_length=128) for v in value]
        return tuple(dict.fromkeys(items))

    @field_validator("overall_quality_score")
    @classmethod
    def _overall(cls, value: Any) -> float | None:
        if value is None:
            return None
        return finite_non_negative_float(value, "overall_quality_score")

    @field_validator("notes_ref")
    @classmethod
    def _notes_ref(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = bounded_text(value, "notes_ref", min_length=1, max_length=512)
        if ".." in text or text.startswith("/") or "\\" in text:
            raise ValueError("notes_ref must be an opaque safe reference")
        return text

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> QualityAssessment:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        names = [s.criterion for s in self.scores]
        if len(set(names)) != len(names):
            raise ValueError("criterion scores must be unique by criterion")
        if self.hard_fail_reasons and self.meets_minimum_quality is True:
            raise ValueError("hard fail reasons cannot coexist with meets_minimum_quality=true")
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> QualityAssessment:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
