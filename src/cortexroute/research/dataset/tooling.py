"""Offline dataset authoring, import, validation, and manifest tooling (Stage 4B.1)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cortexroute.research.dataset.checksums import file_sha256
from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.dataset.validation import (
    build_validation_report,
    validate_annotations,
    validate_queries,
)
from cortexroute.research.ids import validate_identifier
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    ExpectedAnswerType,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)
from cortexroute.research.schemas.provenance import (
    PilotProvenanceMode,
    ProvenancePolicyError,
    approval_report_checks,
    expected_source_type,
    load_pilot_provenance,
    provenance_report_checks,
    validate_pilot_provenance,
)
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport, ValidationIssue
from cortexroute.research.splitting.group_split import split_queries
from cortexroute.research.splitting.leakage import LeakageFinding, find_duplicates

STRICT_PILOT_QUERY_COUNT = 24
STRICT_PILOT_ANNOTATION_COUNT = 24

TEMPLATE_COLUMNS = [
    "query_id",
    "group_id",
    "dataset_version",
    "split",
    "language",
    "query_text",
    "source_type",
    "source_ref",
    "created_by",
    "created_at_utc",
    "content_policy",
    "annotation_id",
    "annotation_version",
    "intent",
    "complexity",
    "complexity_rationale",
    "expected_answer_type",
    "reference_answer",
    "evaluation_criteria",
    "deterministic_checks",
    "capability_requirements",
    "sensitivity_class",
    "annotator_id",
    "annotated_at_utc",
]

INTENT_SHORT = {
    "general_knowledge": "gk",
    "math_reasoning": "math",
    "programming_debugging": "prog",
    "logical_reasoning": "logic",
    "summarization": "sum",
    "language_translation": "trans",
    "creative_writing": "cw",
    "instruction_following": "if",
}
COMPLEXITY_SHORT = {"simple": "s", "moderate": "m", "complex": "c"}


class DatasetToolingError(ValueError):
    pass


def _split_pipe(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    text = str(value).strip()
    if not text:
        return ()
    return tuple(part.strip() for part in text.split("|") if part.strip())


def _iso_utc(value: str | None) -> str:
    if value is None or not str(value).strip():
        return datetime.now(UTC).isoformat()
    return str(value).strip()


def generate_query_id(dataset_version: str, intent: str, complexity: str, index: int) -> str:
    ds = validate_identifier(dataset_version, "dataset_version")
    intent_s = INTENT_SHORT.get(intent, intent[:4])
    comp_s = COMPLEXITY_SHORT.get(complexity, complexity[:1])
    return f"q-{ds}-{intent_s}-{comp_s}-{index:03d}"


def generate_annotation_id(query_id: str, annotation_version: str) -> str:
    validate_identifier(query_id, "query_id")
    av = validate_identifier(annotation_version, "annotation_version")
    return f"ann-{query_id}-{av}"


def blank_template_rows(dataset_version: str = "pilot-v1") -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    i = 1
    for intent in QueryIntent:
        for complexity in QueryComplexity:
            qid = generate_query_id(dataset_version, intent.value, complexity.value, i)
            rows.append(
                {
                    "query_id": qid,
                    "group_id": f"grp-{qid}",
                    "dataset_version": dataset_version,
                    "split": DatasetSplit.PILOT.value,
                    "language": "en",
                    "query_text": "",
                    "source_type": SourceType.HUMAN_AUTHORED.value,
                    "source_ref": "",
                    "created_by": "",
                    "created_at_utc": "",
                    "content_policy": ContentPolicy.APPROVED_RESEARCH_PRIVATE.value,
                    "annotation_id": generate_annotation_id(qid, "ann-v1"),
                    "annotation_version": "ann-v1",
                    "intent": intent.value,
                    "complexity": complexity.value,
                    "complexity_rationale": "",
                    "expected_answer_type": ExpectedAnswerType.RUBRIC.value,
                    "reference_answer": "",
                    "evaluation_criteria": (
                        "correctness|completeness|relevance|instruction_compliance"
                    ),
                    "deterministic_checks": "",
                    "capability_requirements": "text",
                    "sensitivity_class": SensitivityClass.LOW.value,
                    "annotator_id": "",
                    "annotated_at_utc": "",
                }
            )
            i += 1
    return rows


def write_template_csv(
    path: Path, *, dataset_version: str = "pilot-v1", overwrite: bool = False
) -> Path:
    if path.exists() and not overwrite:
        raise DatasetToolingError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = blank_template_rows(dataset_version)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def read_authoring_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise DatasetToolingError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise DatasetToolingError("CSV missing header")
        missing = [c for c in TEMPLATE_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise DatasetToolingError(f"CSV missing columns: {missing}")
        return [{k: (v or "").strip() for k, v in row.items()} for row in reader]


def import_csv_to_records(
    csv_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_authoring_csv(csv_path)
    queries: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for i, row in enumerate(rows, start=2):
        if not row.get("query_text"):
            # Skip blank template rows.
            continue
        try:
            q = BenchmarkQuery.build(
                query_id=row["query_id"],
                group_id=row.get("group_id") or f"grp-{row['query_id']}",
                dataset_version=row["dataset_version"],
                split=DatasetSplit(row.get("split") or DatasetSplit.PILOT.value),
                language=row.get("language") or "en",
                query_text=row["query_text"],
                source_type=SourceType(row["source_type"]),
                source_ref=row.get("source_ref") or None,
                created_by=row["created_by"],
                created_at_utc=datetime.fromisoformat(
                    _iso_utc(row.get("created_at_utc")).replace("Z", "+00:00")
                ),
                content_policy=ContentPolicy(row["content_policy"]),
            )
            a = QueryAnnotation.build(
                annotation_id=row.get("annotation_id")
                or generate_annotation_id(
                    row["query_id"], row.get("annotation_version") or "ann-v1"
                ),
                query_id=row["query_id"],
                dataset_version=row["dataset_version"],
                split=DatasetSplit(row.get("split") or DatasetSplit.PILOT.value),
                annotation_version=row.get("annotation_version") or "ann-v1",
                intent=QueryIntent(row["intent"]),
                complexity=QueryComplexity(row["complexity"]),
                complexity_rationale=row["complexity_rationale"],
                expected_answer_type=ExpectedAnswerType(row["expected_answer_type"]),
                reference_answer=row.get("reference_answer") or None,
                evaluation_criteria=_split_pipe(row.get("evaluation_criteria")),
                deterministic_checks=_split_pipe(row.get("deterministic_checks")),
                capability_requirements=_split_pipe(row.get("capability_requirements"))
                or ("text",),
                sensitivity_class=SensitivityClass(row.get("sensitivity_class") or "low"),
                annotator_id=row["annotator_id"],
                annotated_at_utc=datetime.fromisoformat(
                    _iso_utc(row.get("annotated_at_utc")).replace("Z", "+00:00")
                ),
            )
        except Exception as exc:
            raise DatasetToolingError(f"CSV row {i} invalid: {exc}") from exc
        queries.append(q.model_dump(mode="json"))
        annotations.append(a.model_dump(mode="json"))
    return queries, annotations


def coverage_report(
    queries: list[BenchmarkQuery], annotations: list[QueryAnnotation]
) -> dict[str, Any]:
    ann_by_q = {a.query_id: a for a in annotations}
    counts: Counter[tuple[str, str]] = Counter()
    missing = []
    for q in queries:
        ann = ann_by_q.get(q.query_id)
        if ann is None:
            missing.append(q.query_id)
            continue
        counts[(ann.intent.value, ann.complexity.value)] += 1
    expected = {(i.value, c.value) for i in QueryIntent for c in QueryComplexity}
    observed = set(counts)
    return {
        "total_queries": len(queries),
        "total_annotations": len(annotations),
        "missing_annotations": missing,
        "intent_complexity_counts": {f"{i}:{c}": n for (i, c), n in sorted(counts.items())},
        "missing_cells": sorted([f"{i}:{c}" for i, c in expected - observed]),
        "complete_8x3": expected.issubset(observed),
    }


def _strict_pilot_issues(
    queries: list[BenchmarkQuery],
    annotations: list[QueryAnnotation],
    *,
    dataset_version: str,
    raw_query_count: int,
    raw_annotation_count: int,
    expected_source: SourceType = SourceType.HUMAN_AUTHORED,
) -> list[ValidationIssue]:
    """Checks that apply only to the fixed 8x3 human-authored pilot.

    These checks are intentionally separate from the general validation path so
    synthetic fixtures and broader datasets keep their existing behaviour.
    """
    issues: list[ValidationIssue] = []

    def add(code: str, message: str, record_ref: str | None = None) -> None:
        issues.append(
            ValidationIssue(severity="error", code=code, message=message, record_ref=record_ref)
        )

    if raw_query_count != STRICT_PILOT_QUERY_COUNT:
        add(
            "strict_pilot_query_count",
            f"Strict pilot requires exactly {STRICT_PILOT_QUERY_COUNT} query records",
        )
    if raw_annotation_count != STRICT_PILOT_ANNOTATION_COUNT:
        add(
            "strict_pilot_annotation_count",
            f"Strict pilot requires exactly {STRICT_PILOT_ANNOTATION_COUNT} annotation records",
        )

    expected_cells = {(i.value, c.value) for i in QueryIntent for c in QueryComplexity}
    cell_counts: Counter[tuple[str, str]] = Counter(
        (a.intent.value, a.complexity.value) for a in annotations
    )
    for intent, complexity in sorted(expected_cells):
        count = cell_counts.get((intent, complexity), 0)
        if count != 1:
            add(
                "strict_pilot_coverage",
                f"Coverage cell {intent}:{complexity} must have exactly 1 query (found {count})",
            )
    for (intent, complexity), count in sorted(cell_counts.items()):
        if (intent, complexity) not in expected_cells:
            add(
                "strict_pilot_coverage",
                f"Unexpected coverage cell {intent}:{complexity} (found {count})",
            )

    observed_intents = {a.intent for a in annotations}
    if observed_intents != set(QueryIntent):
        missing = sorted(i.value for i in set(QueryIntent) - observed_intents)
        add(
            "strict_pilot_intent_set",
            "Strict pilot must cover all eight canonical intents"
            + (f"; missing: {', '.join(missing)}" if missing else ""),
        )
    observed_complexities = {a.complexity for a in annotations}
    if observed_complexities != set(QueryComplexity):
        missing = sorted(c.value for c in set(QueryComplexity) - observed_complexities)
        add(
            "strict_pilot_complexity_set",
            "Strict pilot must cover all three canonical complexity levels"
            + (f"; missing: {', '.join(missing)}" if missing else ""),
        )

    annotations_per_query = Counter(a.query_id for a in annotations)
    for query in queries:
        count = annotations_per_query.get(query.query_id, 0)
        if count != 1:
            add(
                "strict_pilot_annotation_relationship",
                f"Query must have exactly one annotation (found {count})",
                query.query_id,
            )
    for query_id, count in sorted(annotations_per_query.items()):
        if count > 1:
            add(
                "strict_pilot_annotation_relationship",
                f"Duplicate annotation relationship for query (found {count})",
                query_id,
            )

    for query in queries:
        if query.source_type is not expected_source:
            add(
                "strict_pilot_source_type",
                f"Strict pilot queries must declare source_type={expected_source.value}",
                query.query_id,
            )
        if query.content_policy is not ContentPolicy.APPROVED_RESEARCH_PRIVATE:
            add(
                "strict_pilot_content_policy",
                "Strict pilot queries must declare content_policy=approved_research_private",
                query.query_id,
            )
        if query.dataset_version != dataset_version:
            add(
                "strict_pilot_version_mismatch",
                "Query dataset_version does not match the requested version",
                query.query_id,
            )
        if query.split is not DatasetSplit.PILOT:
            add(
                "strict_pilot_split_mismatch",
                "Strict pilot queries must declare split=pilot",
                query.query_id,
            )

    query_by_id = {q.query_id: q for q in queries}
    for annotation in annotations:
        if annotation.dataset_version != dataset_version:
            add(
                "strict_pilot_version_mismatch",
                "Annotation dataset_version does not match the requested version",
                annotation.annotation_id,
            )
        if annotation.split is not DatasetSplit.PILOT:
            add(
                "strict_pilot_split_mismatch",
                "Strict pilot annotations must declare split=pilot",
                annotation.annotation_id,
            )
        parent_query = query_by_id.get(annotation.query_id)
        if parent_query is None:
            continue
        if annotation.dataset_version != parent_query.dataset_version:
            add(
                "strict_pilot_version_mismatch",
                "Annotation dataset_version does not match its query",
                annotation.annotation_id,
            )
        if annotation.split != parent_query.split:
            add(
                "strict_pilot_split_mismatch",
                "Annotation split does not match its query",
                annotation.annotation_id,
            )

    return issues


def _strict_near_duplicate_group_issues(
    findings: list[LeakageFinding],
    reviews: list[dict[str, Any]],
    queries: list[BenchmarkQuery],
) -> list[ValidationIssue]:
    """Retained near-duplicate pairs must share a group to avoid leakage."""
    reviewed = {
        (str(r.get("finding_kind")), tuple(r.get("query_ids") or [])): r
        for r in reviews
        if str(r.get("review_status")) in {"accepted", "rejected", "merged"}
    }
    query_by_id = {q.query_id: q for q in queries}
    issues: list[ValidationIssue] = []
    for finding in findings:
        if finding.kind != "near_duplicate_candidate":
            continue
        review = reviewed.get((finding.kind, tuple(finding.query_ids)))
        if review is None or str(review.get("review_status")) != "accepted":
            continue
        groups = {query_by_id[qid].group_id for qid in finding.query_ids if qid in query_by_id}
        if len(groups) > 1:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="strict_pilot_group_leakage",
                    message=(
                        "Retained near-duplicate queries must share a group_id "
                        "to prevent split leakage"
                    ),
                    record_ref=",".join(finding.query_ids),
                )
            )
    return issues


def duplicate_review_template(findings: list[LeakageFinding]) -> list[dict[str, Any]]:
    rows = []
    for f in findings:
        rows.append(
            {
                "finding_kind": f.kind,
                "severity": f.severity,
                "message": f.message,
                "query_ids": list(f.query_ids),
                "finding_fingerprint": f.fingerprint or "",
                "review_status": "pending",  # pending|accepted|rejected|merged
                "reviewer": "",
                "reviewed_at_utc": "",
                "notes": "",
            }
        )
    return rows


def load_duplicate_reviews(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise DatasetToolingError("Duplicate review file must be a JSON list")
    return [r for r in data if isinstance(r, dict)]


def unresolved_duplicate_errors(
    findings: list[LeakageFinding],
    reviews: list[dict[str, Any]],
    *,
    strict_pilot: bool = False,
) -> list[str]:
    reviewed = {
        (str(r.get("finding_kind")), tuple(r.get("query_ids") or [])): r
        for r in reviews
        if str(r.get("review_status")) in {"accepted", "rejected", "merged"}
    }
    errors = []
    for f in findings:
        key = (f.kind, tuple(f.query_ids))
        review = reviewed.get(key)
        resolved = review is not None
        if resolved and strict_pilot and review is not None:
            # Exact/normalized duplicates are errors regardless of a review
            # decision. A "merged" decision is only valid once the duplicate
            # content has actually been changed or removed and re-imported.
            if f.kind in {"exact_duplicate", "normalized_duplicate"}:
                resolved = False
            elif str(review.get("review_status")) == "merged":
                resolved = False
            if not str(review.get("reviewer") or "").strip():
                resolved = False
            if not str(review.get("reviewed_at_utc") or "").strip():
                resolved = False
            if not str(review.get("notes") or "").strip():
                resolved = False
            if (
                f.fingerprint is not None
                and str(review.get("finding_fingerprint") or "") != f.fingerprint
            ):
                resolved = False
        if f.severity == "error" and not resolved:
            errors.append(f"Unresolved duplicate finding: {f.kind} {f.query_ids}")
        if f.kind == "near_duplicate_candidate" and not resolved:
            errors.append(f"Unreviewed near-duplicate candidate: {f.query_ids}")
    return errors


def validate_dataset(
    *,
    queries_path: Path,
    annotations_path: Path,
    dataset_version: str,
    duplicate_reviews_path: Path | None = None,
    strict_pilot: bool = False,
    pilot_provenance: PilotProvenanceMode | None = None,
    provenance_record_path: Path | None = None,
) -> tuple[DatasetValidationReport, list[LeakageFinding], dict[str, Any]]:
    # Hash before and after reading so a file replaced mid-validation cannot be
    # bound to a report that appears to describe it.
    q_sha_before = file_sha256(queries_path)
    a_sha_before = file_sha256(annotations_path)
    q_records = read_jsonl(queries_path)
    a_records = read_jsonl(annotations_path)
    q_sha_after = file_sha256(queries_path)
    a_sha_after = file_sha256(annotations_path)

    queries, q_issues = validate_queries(q_records)
    query_ids = {q.query_id for q in queries}
    annotations, a_issues = validate_annotations(a_records, query_ids)
    findings = find_duplicates(queries)
    reviews = load_duplicate_reviews(duplicate_reviews_path) if duplicate_reviews_path else []
    unresolved = unresolved_duplicate_errors(findings, reviews, strict_pilot=strict_pilot)

    issues = [*q_issues, *a_issues]
    if q_sha_before != q_sha_after or a_sha_before != a_sha_after:
        issues.append(
            ValidationIssue(
                severity="error",
                code="input_modified_during_validation",
                message="An input file changed while validation was running",
            )
        )
    for msg in unresolved:
        issues.append(
            ValidationIssue(
                severity="error",
                code="duplicate_review_required",
                message=msg,
            )
        )
    # sensitivity screening metadata check
    by_q = {q.query_id: q for q in queries}
    for a in annotations:
        q = by_q.get(a.query_id)
        if q and a.sensitivity_class.value == "high" and q.content_policy.value == "public_fixture":
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="sensitivity_policy_violation",
                    message="High-sensitivity query cannot be public fixture",
                    record_ref=a.query_id,
                )
            )

    cov = coverage_report(queries, annotations)
    for qid in cov.get("missing_annotations", []):
        issues.append(
            ValidationIssue(
                severity="error",
                code="missing_annotation",
                message="Query is missing annotation",
                record_ref=qid,
            )
        )

    provenance_mode = pilot_provenance
    provenance_record = None
    if provenance_mode is not None and not strict_pilot:
        issues.append(
            ValidationIssue(
                severity="error",
                code="ai_provenance_requires_strict_pilot",
                message="An explicit pilot provenance mode requires --strict-pilot",
            )
        )
        provenance_mode = None
    elif strict_pilot and provenance_mode is None:
        # Legacy `--strict-pilot` remains human-authored-only.
        provenance_mode = PilotProvenanceMode.HUMAN_AUTHORED

    if strict_pilot and provenance_mode is not None:
        if provenance_mode is PilotProvenanceMode.HUMAN_AUTHORED:
            if provenance_record_path is not None:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="ai_provenance_unexpected_record",
                        message="Human-authored mode must not carry an AI provenance record",
                    )
                )
        elif provenance_record_path is None:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="ai_provenance_record_required",
                    message=("AI-assisted pilot validation requires an explicit provenance record"),
                )
            )
        else:
            try:
                provenance_record = load_pilot_provenance(provenance_record_path)
                validate_pilot_provenance(
                    provenance_record,
                    mode=provenance_mode,
                    dataset_version=dataset_version,
                    query_sha256=q_sha_after,
                    annotation_sha256=a_sha_after,
                )
            except (ProvenancePolicyError, OSError) as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="ai_provenance_invalid",
                        message=str(exc),
                    )
                )

    if strict_pilot and provenance_mode is not None:
        issues.extend(
            _strict_pilot_issues(
                queries,
                annotations,
                dataset_version=dataset_version,
                raw_query_count=len(q_records),
                raw_annotation_count=len(a_records),
                expected_source=expected_source_type(provenance_mode),
            )
        )
        issues.extend(_strict_near_duplicate_group_issues(findings, reviews, queries))

    checks: dict[str, Any] = {
        "coverage": cov,
        "duplicate_findings": [
            {
                "kind": f.kind,
                "severity": f.severity,
                "message": f.message,
                "query_ids": list(f.query_ids),
                "finding_fingerprint": f.fingerprint,
            }
            for f in findings
        ],
    }
    if strict_pilot:
        # Only record the marker when enforced. A ``False`` value would be
        # interpreted as a failed check by strict report binding.
        checks["strict_pilot"] = True
    if (
        strict_pilot
        and provenance_mode is PilotProvenanceMode.HUMAN_AUTHORED
        and queries
        and all(q.source_type is SourceType.HUMAN_AUTHORED for q in queries)
    ):
        # This is declared provenance metadata, not independent proof of
        # authorship. It is recorded so future strict bindings can compare it.
        checks["dataset_provenance"] = {
            "declared_source_type": SourceType.HUMAN_AUTHORED.value,
            "human_authored": True,
            "synthetic_fixture": False,
            "provenance_basis": "declared_source_type_only",
        }
    elif (
        strict_pilot
        and provenance_record is not None
        and provenance_mode is not None
        and provenance_mode is not PilotProvenanceMode.HUMAN_AUTHORED
    ):
        checks["dataset_provenance"] = provenance_report_checks(provenance_record, provenance_mode)
        if provenance_mode is PilotProvenanceMode.HUMAN_APPROVED:
            checks["authorship_status"] = "human_approved_ai_assisted"
            checks["authorship_approval"] = approval_report_checks(provenance_record)
        else:
            checks["authorship_status"] = "unapproved_ai_assisted_draft"

    report = build_validation_report(
        report_id=f"val-{dataset_version}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        dataset_version=dataset_version,
        issues=issues,
        counts={
            "queries": len(queries),
            "annotations": len(annotations),
            "duplicate_findings": len(findings),
            "unresolved_duplicate_findings": len(unresolved),
        },
        checks=checks,
        input_checksums={
            "query_dataset_sha256": q_sha_after,
            "annotation_dataset_sha256": a_sha_after,
        },
    )
    return report, findings, cov


def write_validation_outputs(
    *,
    report: DatasetValidationReport,
    findings: list[LeakageFinding],
    report_path: Path,
    duplicate_review_path: Path | None = None,
    overwrite: bool = False,
) -> None:
    if report_path.exists() and not overwrite:
        raise DatasetToolingError(f"Refusing to overwrite {report_path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if duplicate_review_path is not None and not duplicate_review_path.exists():
        duplicate_review_path.parent.mkdir(parents=True, exist_ok=True)
        duplicate_review_path.write_text(
            json.dumps(duplicate_review_template(findings), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def build_split(
    *, queries_path: Path, annotations_path: Path, dataset_version: str, split_id: str, seed: int
) -> dict[str, Any]:
    from cortexroute.research.schemas.split import DatasetSplitManifest, SplitAssignment

    q_records = read_jsonl(queries_path)
    a_records = read_jsonl(annotations_path)
    queries, q_issues = validate_queries(q_records)
    query_ids = {q.query_id for q in queries}
    annotations, a_issues = validate_annotations(a_records, query_ids)
    if q_issues or a_issues:
        raise DatasetToolingError("Cannot build split: dataset has validation issues")
    ann_by_q = {a.query_id: a for a in annotations}
    manifest = split_queries(queries, dataset_version=dataset_version, split_id=split_id, seed=seed)
    enriched = []
    for a in manifest.assignments:
        ann = ann_by_q.get(a.query_id)
        enriched.append(
            SplitAssignment(
                query_id=a.query_id,
                group_id=a.group_id,
                split=a.split,
                intent=ann.intent.value if ann else "unknown",
                complexity=ann.complexity.value if ann else "unknown",
            )
        )
    rebuilt = DatasetSplitManifest.build(
        split_id=manifest.split_id,
        dataset_version=manifest.dataset_version,
        seed=manifest.seed,
        strategy=manifest.strategy,
        created_at_utc=manifest.created_at_utc,
        assignments=tuple(enriched),
        ratios=dict(manifest.ratios),
        notes=manifest.notes,
    )
    return rebuilt.model_dump(mode="json")
