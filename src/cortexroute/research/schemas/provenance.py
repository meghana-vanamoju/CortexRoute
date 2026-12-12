"""Explicit provenance record for AI-assisted pilot datasets.

The record distinguishes an unreviewed AI-assisted draft from content that a
human reviewer has explicitly reviewed and approved. It does not prove the
identity of the reviewer or the originality of the content.

State transitions are intentionally one-way and evidence-bound::

    ai_assisted_draft (human_review_status=pending)
        -> human_approved (human_review_status=completed)

An approved record must bind the exact query and annotation dataset checksums.
If either file changes after approval, the approval no longer applies.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum, validate_sha256
from cortexroute.research.schemas.common import (
    HashedRecord,
    SchemaVersion,
    SourceType,
    bounded_text,
    check_identifier,
    utc_datetime,
)


class PilotProvenanceMode(StrEnum):
    """Declared pilot authorship mode."""

    HUMAN_AUTHORED = "human_authored"
    AI_ASSISTED_DRAFT = "ai_assisted_draft"
    HUMAN_APPROVED = "human_approved"


class PilotProvenanceStatus(StrEnum):
    DRAFT = "draft"
    APPROVED = "approved"


class PilotGenerationMethod(StrEnum):
    AI_ASSISTED = "ai_assisted"


class HumanReviewStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"


class ProvenancePolicyError(ValueError):
    """Raised when provenance does not describe the dataset it claims to bind."""


MODE_SOURCE_TYPE = {
    PilotProvenanceMode.HUMAN_AUTHORED: SourceType.HUMAN_AUTHORED,
    PilotProvenanceMode.AI_ASSISTED_DRAFT: SourceType.AI_ASSISTED_DRAFT,
    PilotProvenanceMode.HUMAN_APPROVED: SourceType.HUMAN_APPROVED,
}


class PilotProvenanceRecord(HashedRecord):
    """Immutable AI-assisted pilot provenance and human-review evidence."""

    schema_version: SchemaVersion = SchemaVersion.V1_0
    record_id: str
    dataset_version: str
    generation_method: PilotGenerationMethod = PilotGenerationMethod.AI_ASSISTED
    generator_id: str
    generated_at_utc: datetime
    source_type: SourceType
    status: PilotProvenanceStatus
    human_review_required: bool = True
    human_review_status: HumanReviewStatus
    reviewer_id: str | None = None
    reviewed_at_utc: datetime | None = None
    approved_at_utc: datetime | None = None
    approval_statement: str | None = None
    query_dataset_sha256: str | None = None
    annotation_dataset_sha256: str | None = None
    limitations: str | None = None

    @field_validator("record_id", "dataset_version", "generator_id")
    @classmethod
    def _ids(cls, value: Any, info: ValidationInfo) -> str:
        return check_identifier(value, info.field_name or "identifier")

    @field_validator("reviewer_id")
    @classmethod
    def _reviewer(cls, value: Any) -> str | None:
        if value is None:
            return None
        return check_identifier(value, "reviewer_id")

    @field_validator("generated_at_utc", "reviewed_at_utc", "approved_at_utc")
    @classmethod
    def _ts(cls, value: Any, info: ValidationInfo) -> datetime | None:
        if value is None:
            return None
        return utc_datetime(value, info.field_name or "timestamp")

    @field_validator("approval_statement", "limitations")
    @classmethod
    def _text(cls, value: Any, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        return bounded_text(value, info.field_name or "text", min_length=1, max_length=4000)

    @field_validator("query_dataset_sha256", "annotation_dataset_sha256")
    @classmethod
    def _sha(cls, value: Any, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        return validate_sha256(value, info.field_name or "checksum")

    @model_validator(mode="after")
    def _validate_record(self, info: ValidationInfo) -> PilotProvenanceRecord:
        if not self.human_review_required:
            raise ValueError("AI-assisted pilot provenance always requires human review")

        if self.status is PilotProvenanceStatus.DRAFT:
            if self.source_type is not SourceType.AI_ASSISTED_DRAFT:
                raise ValueError("draft provenance must use source_type=ai_assisted_draft")
            if self.human_review_status is not HumanReviewStatus.PENDING:
                raise ValueError("draft provenance must keep human_review_status=pending")
            if any(
                value is not None
                for value in (
                    self.reviewer_id,
                    self.reviewed_at_utc,
                    self.approved_at_utc,
                    self.approval_statement,
                )
            ):
                raise ValueError("draft provenance must not contain human approval evidence")
        elif self.status is PilotProvenanceStatus.APPROVED:
            if self.source_type is not SourceType.HUMAN_APPROVED:
                raise ValueError(
                    "approved AI-assisted provenance must use source_type=human_approved"
                )
            if self.human_review_status is not HumanReviewStatus.COMPLETED:
                raise ValueError("approved provenance requires human_review_status=completed")
            missing = [
                name
                for name, value in (
                    ("reviewer_id", self.reviewer_id),
                    ("reviewed_at_utc", self.reviewed_at_utc),
                    ("approved_at_utc", self.approved_at_utc),
                    ("approval_statement", self.approval_statement),
                    ("query_dataset_sha256", self.query_dataset_sha256),
                    ("annotation_dataset_sha256", self.annotation_dataset_sha256),
                )
                if value is None
            ]
            if missing:
                raise ValueError(
                    "approved provenance missing required evidence: " + ", ".join(missing)
                )
            if self.reviewed_at_utc < self.generated_at_utc:  # type: ignore[operator]
                raise ValueError("reviewed_at_utc cannot precede generated_at_utc")
            if self.approved_at_utc < self.reviewed_at_utc:  # type: ignore[operator]
                raise ValueError("approved_at_utc cannot precede reviewed_at_utc")
        else:
            raise ValueError("unsupported provenance status")

        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> PilotProvenanceRecord:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)


def expected_source_type(mode: PilotProvenanceMode) -> SourceType:
    return MODE_SOURCE_TYPE[mode]


def load_pilot_provenance(path: Path) -> PilotProvenanceRecord:
    try:
        return PilotProvenanceRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProvenancePolicyError(f"Invalid pilot provenance record: {exc}") from exc


def validate_pilot_provenance(
    record: PilotProvenanceRecord,
    *,
    mode: PilotProvenanceMode,
    dataset_version: str,
    query_sha256: str,
    annotation_sha256: str,
) -> None:
    """Fail closed unless ``record`` truthfully describes the declared mode."""

    if mode is PilotProvenanceMode.HUMAN_AUTHORED:
        raise ProvenancePolicyError("Human-authored mode must not carry an AI provenance record")
    if record.dataset_version != dataset_version:
        raise ProvenancePolicyError("Provenance dataset_version does not match the dataset")
    if record.status is PilotProvenanceStatus.DRAFT:
        if mode is not PilotProvenanceMode.AI_ASSISTED_DRAFT:
            raise ProvenancePolicyError("Draft provenance cannot support an approved dataset")
        if record.source_type is not SourceType.AI_ASSISTED_DRAFT:
            raise ProvenancePolicyError(
                "Draft provenance must declare source_type=ai_assisted_draft"
            )
        if record.human_review_status is not HumanReviewStatus.PENDING:
            raise ProvenancePolicyError("Draft provenance must remain pending human review")
        if record.query_dataset_sha256 not in (None, query_sha256):
            raise ProvenancePolicyError("Draft provenance query checksum does not match")
        if record.annotation_dataset_sha256 not in (None, annotation_sha256):
            raise ProvenancePolicyError("Draft provenance annotation checksum does not match")
    elif record.status is PilotProvenanceStatus.APPROVED:
        if mode is not PilotProvenanceMode.HUMAN_APPROVED:
            raise ProvenancePolicyError("Only human-approved mode may use approved provenance")
        if record.source_type is not SourceType.HUMAN_APPROVED:
            raise ProvenancePolicyError(
                "Approved provenance must declare source_type=human_approved"
            )
        if record.human_review_status is not HumanReviewStatus.COMPLETED:
            raise ProvenancePolicyError("Approved provenance requires completed human review")
        if record.query_dataset_sha256 != query_sha256:
            raise ProvenancePolicyError("Approval does not bind the current query dataset checksum")
        if record.annotation_dataset_sha256 != annotation_sha256:
            raise ProvenancePolicyError(
                "Approval does not bind the current annotation dataset checksum"
            )
    else:  # pragma: no cover - enum exhaustiveness
        raise ProvenancePolicyError("Unsupported provenance status")


def provenance_report_checks(
    record: PilotProvenanceRecord, mode: PilotProvenanceMode
) -> dict[str, Any]:
    """Build report metadata that cannot be mistaken for human authorship."""

    if mode is PilotProvenanceMode.HUMAN_AUTHORED:
        raise ProvenancePolicyError("Human-authored reports do not use AI provenance metadata")
    approved = record.status is PilotProvenanceStatus.APPROVED
    return {
        "declared_source_type": expected_source_type(mode).value,
        "human_authored": False,
        "synthetic_fixture": False,
        "provenance_status": record.status.value,
        "human_review_status": record.human_review_status.value,
        "provenance_record_sha256": record.checksum_sha256,
        "provenance_basis": "human_review_record" if approved else "declared_source_type_only",
    }


def approval_report_checks(record: PilotProvenanceRecord) -> dict[str, Any]:
    """Build the content-bound approval metadata embedded in a validation report."""

    if record.status is not PilotProvenanceStatus.APPROVED:
        raise ProvenancePolicyError("Draft provenance has no approval evidence")
    return {
        "approval_id": record.record_id,
        "decision": "approved",
        "ai_assisted": True,
        "human_authored": False,
        "reviewer": record.reviewer_id,
        "reviewed_at_utc": record.reviewed_at_utc.isoformat() if record.reviewed_at_utc else None,
        "approved_at_utc": record.approved_at_utc.isoformat() if record.approved_at_utc else None,
        "query_dataset_sha256": record.query_dataset_sha256,
        "annotation_dataset_sha256": record.annotation_dataset_sha256,
        "provenance_record_sha256": record.checksum_sha256,
    }
