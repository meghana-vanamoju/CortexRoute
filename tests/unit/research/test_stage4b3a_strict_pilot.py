"""Stage 4B.3A WP2-WP4: strict pilot coverage, provenance and duplicate review."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cortexroute.research.dataset.io_jsonl import read_jsonl, write_jsonl
from cortexroute.research.dataset.tooling import (
    duplicate_review_template,
    import_csv_to_records,
    validate_dataset,
    write_template_csv,
)
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport
from cortexroute.research.splitting.leakage import LeakageFinding

NEAR_A = (
    "Summarize this passage: cities that invest in reliable public transit, protected cycling "
    "lanes, and pedestrian-friendly streets can reduce traffic congestion and lower emissions."
)
NEAR_B = NEAR_A.replace("lower emissions", "reduce emissions")

Override = Callable[[dict[str, str], int], None]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _pilot_csv(tmp_path: Path, override: Override | None = None) -> Path:
    csv_path = tmp_path / "authoring.csv"
    write_template_csv(csv_path, dataset_version="pilot-v1", overwrite=True)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    for i, row in enumerate(rows, start=1):
        row["query_text"] = (
            f"Synthetic strict pilot probe {i:02d} "
            + hashlib.sha256(f"strict-{i}".encode()).hexdigest()
        )
        row["created_by"] = "test-owner"
        row["annotator_id"] = "test-owner"
        row["complexity_rationale"] = "Synthetic test rationale."
        row["created_at_utc"] = "2026-01-01T00:00:00+00:00"
        row["annotated_at_utc"] = "2026-01-01T00:00:00+00:00"
        if override is not None:
            override(row, i)
    _write_csv(csv_path, rows)
    return csv_path


def _import(tmp_path: Path, csv_path: Path) -> tuple[Path, Path]:
    queries, annotations = import_csv_to_records(csv_path)
    q_path = tmp_path / "queries.jsonl"
    a_path = tmp_path / "annotations.jsonl"
    write_jsonl(q_path, queries, overwrite=True)
    write_jsonl(a_path, annotations, overwrite=True)
    return q_path, a_path


def _dataset(tmp_path: Path, override: Override | None = None) -> tuple[Path, Path]:
    return _import(tmp_path, _pilot_csv(tmp_path, override))


def _validate(
    q_path: Path,
    a_path: Path,
    *,
    strict: bool = True,
    reviews: Path | None = None,
) -> tuple[DatasetValidationReport, list[LeakageFinding], dict[str, Any]]:
    return validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        duplicate_reviews_path=reviews,
        strict_pilot=strict,
    )


def _mutate_query(path: Path, query_id: str, **changes: object) -> None:
    records = read_jsonl(path)
    for i, rec in enumerate(records):
        if rec.get("query_id") == query_id:
            payload = {k: v for k, v in rec.items() if k != "checksum_sha256"}
            payload.update(changes)
            records[i] = BenchmarkQuery.build(**payload).model_dump(mode="json")
    write_jsonl(path, records, overwrite=True)


def _mutate_annotation(path: Path, annotation_id: str, **changes: object) -> None:
    records = read_jsonl(path)
    for i, rec in enumerate(records):
        if rec.get("annotation_id") == annotation_id:
            payload = {k: v for k, v in rec.items() if k != "checksum_sha256"}
            payload.update(changes)
            records[i] = QueryAnnotation.build(**payload).model_dump(mode="json")
    write_jsonl(path, records, overwrite=True)


def _duplicate_annotation(path: Path, query_id: str, new_annotation_id: str) -> None:
    records = read_jsonl(path)
    source = next(r for r in records if r.get("query_id") == query_id)
    payload = {k: v for k, v in source.items() if k != "checksum_sha256"}
    payload["annotation_id"] = new_annotation_id
    records.append(QueryAnnotation.build(**payload).model_dump(mode="json"))
    write_jsonl(path, records, overwrite=True)


def _review_rows(
    findings: list[LeakageFinding],
    *,
    status: str = "accepted",
    include_fingerprint: bool = True,
    notes: str = "Manual review completed.",
) -> list[dict[str, Any]]:
    reviews = duplicate_review_template(findings)
    for row in reviews:
        row["review_status"] = status
        row["reviewer"] = "test-reviewer"
        row["reviewed_at_utc"] = "2026-01-02T00:00:00+00:00"
        row["notes"] = notes
        if not include_fingerprint:
            row["finding_fingerprint"] = ""
    return reviews


def _write_reviews(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_template_is_blank_private_24_row_authoring_sheet(tmp_path: Path) -> None:
    csv_path = tmp_path / "template.csv"
    write_template_csv(csv_path, dataset_version="pilot-v1", overwrite=True)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 24
    assert len({(r["intent"], r["complexity"]) for r in rows}) == 24
    assert len({r["query_id"] for r in rows}) == 24
    assert len({r["annotation_id"] for r in rows}) == 24
    for row in rows:
        assert row["dataset_version"] == "pilot-v1"
        assert row["split"] == "pilot"
        assert row["source_type"] == "human_authored"
        assert row["content_policy"] == "approved_research_private"
        # Structural defaults may be filled, but no owner authoring metadata
        # may look completed before the owner writes it.
        for field in (
            "query_text",
            "created_by",
            "created_at_utc",
            "complexity_rationale",
            "reference_answer",
            "annotator_id",
            "annotated_at_utc",
        ):
            assert row[field] == ""


def test_strict_pilot_accepts_valid_24_query_metadata(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    report, findings, cov = _validate(q_path, a_path, strict=True)
    assert report.status == "pass"
    assert findings == []
    assert cov["complete_8x3"] is True
    assert report.checks["strict_pilot"] is True
    assert report.checks["dataset_provenance"]["human_authored"] is True


def test_strict_pilot_rejects_wrong_query_count(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    records = read_jsonl(q_path)
    write_jsonl(q_path, records[:-1], overwrite=True)
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_query_count" for i in report.issues)


def test_strict_pilot_rejects_wrong_annotation_count(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    first_query = read_jsonl(q_path)[0]["query_id"]
    _duplicate_annotation(a_path, first_query, "ann-extra-relationship")
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_annotation_count" for i in report.issues)


def test_strict_pilot_rejects_duplicate_coverage_cell(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    first = read_jsonl(a_path)[0]
    _mutate_annotation(a_path, first["annotation_id"], intent="math_reasoning", complexity="simple")
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    coverage_issues = [i for i in report.issues if i.code == "strict_pilot_coverage"]
    assert coverage_issues
    assert any("general_knowledge:simple" in i.message for i in coverage_issues)
    assert any("math_reasoning:simple" in i.message for i in coverage_issues)


def test_strict_pilot_rejects_duplicate_annotation_relationship(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    first_query = read_jsonl(q_path)[0]["query_id"]
    _duplicate_annotation(a_path, first_query, "ann-duplicate-relationship")
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_annotation_relationship" for i in report.issues)


def test_strict_pilot_rejects_synthetic_source_type(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["source_type"] = "synthetic_fixture"
            row["content_policy"] = "public_fixture"

    q_path, a_path = _dataset(tmp_path, override)
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_source_type" for i in report.issues)


def test_strict_pilot_rejects_human_approved_source_type(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["source_type"] = "human_approved"

    q_path, a_path = _dataset(tmp_path, override)
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_source_type" for i in report.issues)


def test_strict_pilot_rejects_public_fixture_content_policy(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["content_policy"] = "public_fixture"

    q_path, a_path = _dataset(tmp_path, override)
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_content_policy" for i in report.issues)


def test_strict_pilot_rejects_dataset_version_mismatch(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["dataset_version"] = "other-v1"

    q_path, a_path = _dataset(tmp_path, override)
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_version_mismatch" for i in report.issues)


def test_strict_pilot_rejects_split_mismatch(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["split"] = "dev_fixture"

    q_path, a_path = _dataset(tmp_path, override)
    report, _findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_split_mismatch" for i in report.issues)


def test_strict_pilot_rejects_exact_duplicate_even_if_reviewed(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index in {1, 2}:
            row["query_text"] = NEAR_A

    q_path, a_path = _dataset(tmp_path, override)
    report, findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(f.kind == "exact_duplicate" for f in findings)

    reviews = _write_reviews(tmp_path / "dups.json", _review_rows(findings))
    reviewed_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=reviews)
    assert reviewed_report.status == "fail"
    assert any(
        i.code == "duplicate_review_required" and "exact_duplicate" in i.message
        for i in reviewed_report.issues
    )


def test_strict_pilot_requires_review_metadata_and_fingerprint(tmp_path: Path) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["query_text"] = NEAR_A
            row["group_id"] = "grp-related"
        if index == 2:
            row["query_text"] = NEAR_B
            row["group_id"] = "grp-related"

    q_path, a_path = _dataset(tmp_path, override)
    report, findings, _cov = _validate(q_path, a_path, strict=True)
    assert report.status == "fail"
    assert any(f.kind == "near_duplicate_candidate" for f in findings)

    good_reviews = _write_reviews(tmp_path / "good.json", _review_rows(findings))
    good_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=good_reviews)
    assert good_report.status == "pass"

    no_fingerprint = _write_reviews(
        tmp_path / "no-fingerprint.json",
        _review_rows(findings, include_fingerprint=False),
    )
    no_fp_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=no_fingerprint)
    assert no_fp_report.status == "fail"
    assert any(
        i.code == "duplicate_review_required" and "near-duplicate" in i.message
        for i in no_fp_report.issues
    )

    no_notes = _write_reviews(tmp_path / "no-notes.json", _review_rows(findings, notes=""))
    no_notes_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=no_notes)
    assert no_notes_report.status == "fail"

    merged = _write_reviews(tmp_path / "merged.json", _review_rows(findings, status="merged"))
    merged_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=merged)
    assert merged_report.status == "fail"


def test_strict_pilot_requires_shared_group_for_accepted_near_duplicate(
    tmp_path: Path,
) -> None:
    def override(row: dict[str, str], index: int) -> None:
        if index == 1:
            row["query_text"] = NEAR_A
        if index == 2:
            row["query_text"] = NEAR_B

    q_path, a_path = _dataset(tmp_path, override)
    _report, findings, _cov = _validate(q_path, a_path, strict=True)
    assert any(f.kind == "near_duplicate_candidate" for f in findings)

    reviews = _write_reviews(tmp_path / "dups.json", _review_rows(findings))
    grouped_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=reviews)
    assert grouped_report.status == "fail"
    assert any(i.code == "strict_pilot_group_leakage" for i in grouped_report.issues)

    first_query = read_jsonl(q_path)[0]["query_id"]
    second_query = read_jsonl(q_path)[1]["query_id"]
    _mutate_query(q_path, first_query, group_id="grp-related")
    _mutate_query(q_path, second_query, group_id="grp-related")
    shared_report, _findings, _cov = _validate(q_path, a_path, strict=True, reviews=reviews)
    assert shared_report.status == "pass"


def test_non_strict_validation_keeps_synthetic_fixture_workflow(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    q_path = root / "data/research/fixtures/benchmark-queries.v1.jsonl"
    a_path = root / "data/research/fixtures/query-annotations.v1.jsonl"
    report, _findings, _cov = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="fixture-v1",
        strict_pilot=False,
    )
    assert report.checks.get("strict_pilot", False) is False
    assert not [i for i in report.issues if i.code.startswith("strict_pilot_")]
