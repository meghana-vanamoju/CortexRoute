"""Dataset validation and referential integrity checks."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from cortexroute.research.schemas import (
    BenchmarkQuery,
    DatasetValidationReport,
    ExecutionObservation,
    QualityAssessment,
    QueryAnnotation,
    SuitabilityLabel,
    ValidationIssue,
)


def _issue(
    severity: str, code: str, message: str, record_ref: str | None = None
) -> ValidationIssue:
    return ValidationIssue(severity=severity, code=code, message=message, record_ref=record_ref)


def validate_queries(
    records: list[dict[str, Any]],
) -> tuple[list[BenchmarkQuery], list[ValidationIssue]]:
    valid: list[BenchmarkQuery] = []
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    for i, rec in enumerate(records):
        ref = str(rec.get("query_id", f"line:{i + 1}"))
        try:
            obj = BenchmarkQuery.model_validate(rec)
        except ValidationError as exc:
            issues.append(_issue("error", "query_schema_invalid", str(exc.errors()[0]), ref))
            continue
        if obj.query_id in seen:
            issues.append(_issue("error", "duplicate_query_id", "Duplicate query_id", obj.query_id))
        seen.add(obj.query_id)
        valid.append(obj)
    return valid, issues


def validate_annotations(
    records: list[dict[str, Any]], query_ids: set[str]
) -> tuple[list[QueryAnnotation], list[ValidationIssue]]:
    valid: list[QueryAnnotation] = []
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    for i, rec in enumerate(records):
        ref = str(rec.get("annotation_id", f"line:{i + 1}"))
        try:
            obj = QueryAnnotation.model_validate(rec)
        except ValidationError as exc:
            issues.append(_issue("error", "annotation_schema_invalid", str(exc.errors()[0]), ref))
            continue
        if obj.annotation_id in seen:
            issues.append(
                _issue("error", "duplicate_annotation_id", "Duplicate annotation_id", ref)
            )
        seen.add(obj.annotation_id)
        if obj.query_id not in query_ids:
            issues.append(
                _issue(
                    "error", "broken_reference", "annotation.query_id missing", obj.annotation_id
                )
            )
        valid.append(obj)
    return valid, issues


def validate_observations(
    records: list[dict[str, Any]], query_ids: set[str]
) -> tuple[list[ExecutionObservation], list[ValidationIssue]]:
    valid: list[ExecutionObservation] = []
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    for rec in records:
        ref = str(rec.get("observation_id", "unknown"))
        try:
            obj = ExecutionObservation.model_validate(rec)
        except ValidationError as exc:
            issues.append(_issue("error", "observation_schema_invalid", str(exc.errors()[0]), ref))
            continue
        if obj.observation_id in seen:
            issues.append(
                _issue("error", "duplicate_observation_id", "Duplicate observation_id", ref)
            )
        seen.add(obj.observation_id)
        if obj.query_id not in query_ids:
            issues.append(
                _issue(
                    "error", "broken_reference", "observation.query_id missing", obj.observation_id
                )
            )
        valid.append(obj)
    return valid, issues


def validate_assessments(
    records: list[dict[str, Any]], observation_ids: set[str], query_ids: set[str]
) -> tuple[list[QualityAssessment], list[ValidationIssue]]:
    valid: list[QualityAssessment] = []
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    for rec in records:
        ref = str(rec.get("assessment_id", "unknown"))
        try:
            obj = QualityAssessment.model_validate(rec)
        except ValidationError as exc:
            issues.append(_issue("error", "assessment_schema_invalid", str(exc.errors()[0]), ref))
            continue
        if obj.assessment_id in seen:
            issues.append(
                _issue("error", "duplicate_assessment_id", "Duplicate assessment_id", ref)
            )
        seen.add(obj.assessment_id)
        if obj.observation_id not in observation_ids:
            issues.append(
                _issue("error", "broken_reference", "assessment.observation_id missing", ref)
            )
        if obj.query_id not in query_ids:
            issues.append(_issue("error", "broken_reference", "assessment.query_id missing", ref))
        valid.append(obj)
    return valid, issues


def validate_labels(
    records: list[dict[str, Any]], query_ids: set[str]
) -> tuple[list[SuitabilityLabel], list[ValidationIssue]]:
    valid: list[SuitabilityLabel] = []
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    for rec in records:
        ref = str(rec.get("label_id", "unknown"))
        try:
            obj = SuitabilityLabel.model_validate(rec)
        except ValidationError as exc:
            issues.append(_issue("error", "label_schema_invalid", str(exc.errors()[0]), ref))
            continue
        if obj.label_id in seen:
            issues.append(_issue("error", "duplicate_label_id", "Duplicate label_id", ref))
        seen.add(obj.label_id)
        if obj.query_id not in query_ids:
            issues.append(_issue("error", "broken_reference", "label.query_id missing", ref))
        valid.append(obj)
    return valid, issues


def build_validation_report(
    *,
    report_id: str,
    dataset_version: str,
    issues: list[ValidationIssue],
    counts: dict[str, int],
    checks: dict[str, Any] | None = None,
    input_checksums: dict[str, str] | None = None,
) -> DatasetValidationReport:
    status = "pass" if not any(i.severity == "error" for i in issues) else "fail"
    return DatasetValidationReport.build(
        report_id=report_id,
        dataset_version=dataset_version,
        generated_at_utc=datetime.now(UTC),
        status=status,
        checks=checks or {},
        counts=counts,
        issues=tuple(issues),
        input_checksums=input_checksums or {},
    )
