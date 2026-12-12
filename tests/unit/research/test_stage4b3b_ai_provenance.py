"""Stage 4B.3B: explicit AI-assisted pilot provenance policy.

These tests pin the boundary between human-authored, synthetic, unreviewed
AI-assisted drafts, and genuinely human-approved AI-assisted content. They do
not perform provider requests and never fabricate human review evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import socket
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.checksums import file_sha256
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.dataset.tooling import (
    import_csv_to_records,
    validate_dataset,
    write_template_csv,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    ManifestBindingError,
    canonical_jsonl_checksum,
    load_and_validate_bound_inputs,
    sha256_file,
)
from cortexroute.research.ids import verify_record_checksum
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus, SourceType
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.provenance import (
    PilotProvenanceMode,
    PilotProvenanceRecord,
    ProvenancePolicyError,
    validate_pilot_provenance,
)
from cortexroute.research.schemas.report import DatasetValidationReport

FIXTURE_QUERIES_SHA256 = "3ac6d468ee4e6aeab1aef6bc61adcf2932ec632dedccc7ba836e026e663332d9"
FIXTURE_ANNOTATIONS_SHA256 = "8ef3973d18f4ce81063db54947a93d68f37d0e28f86a9c2d04d97d62a4af95bd"
GENERATED_AT = "2026-01-01T00:00:00+00:00"
REVIEWED_AT = "2026-01-02T00:00:00+00:00"
APPROVED_AT = "2026-01-03T00:00:00+00:00"


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _pilot_dataset(tmp_path: Path, *, source_type: str = "human_authored") -> tuple[Path, Path]:
    csv_path = tmp_path / "authoring.csv"
    write_template_csv(csv_path, dataset_version="pilot-v1", overwrite=True)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    for i, row in enumerate(rows, start=1):
        row["query_text"] = (
            f"AI provenance probe {i:02d} " + hashlib.sha256(f"provenance-{i}".encode()).hexdigest()
        )
        row["source_type"] = source_type
        if source_type == "synthetic_fixture":
            row["content_policy"] = "public_fixture"
        row["created_by"] = "test-owner"
        row["annotator_id"] = "test-owner"
        row["complexity_rationale"] = "Synthetic test rationale."
        row["created_at_utc"] = GENERATED_AT
        row["annotated_at_utc"] = GENERATED_AT
    _write_csv(csv_path, rows)
    queries, annotations = import_csv_to_records(csv_path)
    q_path = tmp_path / "queries.jsonl"
    a_path = tmp_path / "annotations.jsonl"
    write_jsonl(q_path, queries, overwrite=True)
    write_jsonl(a_path, annotations, overwrite=True)
    return q_path, a_path


def _draft_record(q_path: Path, a_path: Path, **overrides: object) -> PilotProvenanceRecord:
    payload: dict[str, object] = {
        "record_id": "prov-pilot-v1-draft",
        "dataset_version": "pilot-v1",
        "generator_id": "opencode/big-pickle",
        "generated_at_utc": GENERATED_AT,
        "source_type": SourceType.AI_ASSISTED_DRAFT.value,
        "status": "draft",
        "human_review_status": "pending",
        "query_dataset_sha256": sha256_file(q_path),
        "annotation_dataset_sha256": sha256_file(a_path),
    }
    payload.update(overrides)
    return PilotProvenanceRecord.build(**payload)


def _approved_record(q_path: Path, a_path: Path, **overrides: object) -> PilotProvenanceRecord:
    payload: dict[str, object] = {
        "record_id": "prov-pilot-v1-approved",
        "dataset_version": "pilot-v1",
        "generator_id": "opencode/big-pickle",
        "generated_at_utc": GENERATED_AT,
        "source_type": SourceType.HUMAN_APPROVED.value,
        "status": "approved",
        "human_review_status": "completed",
        "reviewer_id": "test-reviewer",
        "reviewed_at_utc": REVIEWED_AT,
        "approved_at_utc": APPROVED_AT,
        "approval_statement": "Synthetic test approval for policy verification only.",
        "query_dataset_sha256": sha256_file(q_path),
        "annotation_dataset_sha256": sha256_file(a_path),
    }
    payload.update(overrides)
    return PilotProvenanceRecord.build(**payload)


def _write_record(record: PilotProvenanceRecord, path: Path) -> Path:
    path.write_text(json.dumps(record.model_dump(mode="json")), encoding="utf-8")
    return path


def _validate(
    q_path: Path,
    a_path: Path,
    *,
    mode: PilotProvenanceMode,
    record_path: Path,
) -> DatasetValidationReport:
    report, _findings, _coverage = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        strict_pilot=True,
        pilot_provenance=mode,
        provenance_record_path=record_path,
    )
    return report


def _manifest() -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp-stage4b3b",
        git_commit="7b7d9a3",
        dataset_version="pilot-v1",
        query_manifest_ref="queries.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="appr-stage4b3b",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 10},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        ),
        random_seed=42,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )


def _binding(
    manifest: ExperimentManifest,
    q_path: Path,
    a_path: Path,
    *,
    provenance: DatasetProvenance,
    report_path: Path | None = None,
) -> ExperimentInputBinding:
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    payload: dict[str, object] = {
        "binding_id": "b-stage4b3b",
        "experiment_id": manifest.experiment_id,
        "manifest_sha256": manifest.checksum_sha256,
        "query_dataset_path": q_path.name,
        "query_dataset_sha256": sha256_file(q_path),
        "query_dataset_canonical_sha256": canonical_jsonl_checksum(q_records),
        "annotation_dataset_path": a_path.name,
        "annotation_dataset_sha256": sha256_file(a_path),
        "annotation_dataset_canonical_sha256": canonical_jsonl_checksum(a_records),
        "dataset_provenance": provenance,
        "provider_model_pairs": tuple(manifest.allowed_models),
        "resource_policy_ref": "rp-stage4b3b",
        "evaluation_protocol_ref": "ep-stage4b3b",
        "rubric_version": "v1",
        "repetitions": 1,
        "warmup_allowance": 0,
        "max_total_requests": manifest.limits.max_requests,
        "max_requests_per_model": dict(manifest.limits.max_requests_per_model),
        "per_request_cost_ceiling_usd": manifest.limits.max_estimated_cost_usd_per_request,
        "aggregate_cost_ceiling_usd": manifest.limits.max_estimated_cost_usd_aggregate,
        "git_revision": manifest.git_commit,
        "created_at_utc": datetime(2026, 1, 1, tzinfo=UTC),
    }
    if report_path is not None:
        payload["validation_report_path"] = report_path.name
        payload["validation_report_sha256"] = sha256_file(report_path)
    return ExperimentInputBinding.build(**payload)


def _write_report(report: DatasetValidationReport, path: Path) -> Path:
    path.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    return path


# 1. Human-authored strict mode remains intact.
def test_human_authored_strict_pilot_is_unchanged(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    report, findings, coverage = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        strict_pilot=True,
    )
    assert report.status == "pass"
    assert findings == []
    assert coverage["complete_8x3"] is True
    assert report.checks["dataset_provenance"]["human_authored"] is True
    assert "authorship_approval" not in report.checks
    assert "authorship_status" not in report.checks


# 2. Synthetic fixtures remain ineligible for the strict pilot and cannot
#    simultaneously be declared human-authored.
def test_synthetic_fixtures_remain_ineligible(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="synthetic_fixture")
    report, _findings, _coverage = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        strict_pilot=True,
    )
    assert report.status == "fail"
    assert any(i.code == "strict_pilot_source_type" for i in report.issues)
    with pytest.raises(ValidationError):
        DatasetProvenance(
            declared_source_type=SourceType.HUMAN_AUTHORED,
            human_authored=True,
            synthetic_fixture=True,
        )
    with pytest.raises(ValidationError):
        DatasetProvenance(
            declared_source_type=SourceType.AI_ASSISTED_DRAFT,
            human_authored=False,
            synthetic_fixture=True,
        )


# 3. An AI-assisted draft cannot masquerade as human-authored.
def test_ai_draft_cannot_masquerade_as_human_authored(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="ai_assisted_draft")
    human_report, _findings, _coverage = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        strict_pilot=True,
    )
    assert human_report.status == "fail"
    assert any(i.code == "strict_pilot_source_type" for i in human_report.issues)

    with pytest.raises(ValidationError):
        _draft_record(q_path, a_path, source_type=SourceType.HUMAN_AUTHORED.value)
    with pytest.raises(ValidationError):
        DatasetProvenance(
            declared_source_type=SourceType.AI_ASSISTED_DRAFT,
            human_authored=True,
            synthetic_fixture=False,
        )


# 4. An unreviewed draft cannot be represented as approved.
def test_unreviewed_draft_cannot_become_approved(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="ai_assisted_draft")
    with pytest.raises(ValidationError):
        _draft_record(q_path, a_path, reviewer_id="test-reviewer")
    with pytest.raises(ValidationError):
        _draft_record(q_path, a_path, human_review_status="completed")
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, human_review_status="pending")
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, reviewer_id=None)


# 5. A draft is represented accurately as an unapproved AI-assisted draft.
def test_draft_report_is_accurate_and_not_approved(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="ai_assisted_draft")
    record_path = _write_record(_draft_record(q_path, a_path), tmp_path / "provenance.json")
    report = _validate(
        q_path, a_path, mode=PilotProvenanceMode.AI_ASSISTED_DRAFT, record_path=record_path
    )
    assert report.status == "pass"
    provenance = report.checks["dataset_provenance"]
    assert provenance["declared_source_type"] == "ai_assisted_draft"
    assert provenance["human_authored"] is False
    assert provenance["synthetic_fixture"] is False
    assert provenance["provenance_status"] == "draft"
    assert report.checks["authorship_status"] == "unapproved_ai_assisted_draft"
    assert "authorship_approval" not in report.checks


# 6. Approval evidence must be complete and content-bound.
def test_missing_or_mismatched_approval_evidence_is_rejected(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="human_approved")
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, query_dataset_sha256=None)
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, approval_statement=None)
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, reviewed_at_utc=None)

    record = _approved_record(q_path, a_path)
    with pytest.raises(ProvenancePolicyError):
        validate_pilot_provenance(
            record,
            mode=PilotProvenanceMode.HUMAN_APPROVED,
            dataset_version="pilot-v1",
            query_sha256="0" * 64,
            annotation_sha256=sha256_file(a_path),
        )


# 7. Approval transitions cannot run backwards in time.
def test_invalid_approval_transitions_are_rejected(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="human_approved")
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, reviewed_at_utc="2025-12-31T23:59:59+00:00")
    with pytest.raises(ValidationError):
        _approved_record(q_path, a_path, approved_at_utc="2026-01-01T12:00:00+00:00")

    record = _approved_record(q_path, a_path)
    with pytest.raises(ProvenancePolicyError):
        validate_pilot_provenance(
            record,
            mode=PilotProvenanceMode.AI_ASSISTED_DRAFT,
            dataset_version="pilot-v1",
            query_sha256=sha256_file(q_path),
            annotation_sha256=sha256_file(a_path),
        )


# 8. A fully evidenced human-approved AI-assisted dataset is supported.
def test_valid_human_approved_ai_assisted_dataset_is_supported(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="human_approved")
    record_path = _write_record(_approved_record(q_path, a_path), tmp_path / "provenance.json")
    report = _validate(
        q_path, a_path, mode=PilotProvenanceMode.HUMAN_APPROVED, record_path=record_path
    )
    assert report.status == "pass"
    provenance = report.checks["dataset_provenance"]
    assert provenance["declared_source_type"] == "human_approved"
    assert provenance["human_authored"] is False
    assert provenance["provenance_status"] == "approved"
    assert report.checks["authorship_status"] == "human_approved_ai_assisted"
    approval = report.checks["authorship_approval"]
    assert approval["decision"] == "approved"
    assert approval["ai_assisted"] is True
    assert approval["human_authored"] is False
    assert approval["query_dataset_sha256"] == sha256_file(q_path)


# 9. Non-strict synthetic and historical fixture workflows remain compatible.
def test_non_strict_synthetic_workflow_is_backward_compatible() -> None:
    report, findings, _coverage = validate_dataset(
        queries_path=Path("data/research/fixtures/benchmark-queries.v1.jsonl"),
        annotations_path=Path("data/research/fixtures/query-annotations.v1.jsonl"),
        dataset_version="fixture-v1",
        strict_pilot=False,
    )
    assert report.status == "pass"
    assert findings == []


# 10. Strict empirical binding fails closed for drafts and unapproved content.
def test_strict_binding_fails_closed_for_ai_draft(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="ai_assisted_draft")
    record_path = _write_record(_draft_record(q_path, a_path), tmp_path / "provenance.json")
    report = _validate(
        q_path, a_path, mode=PilotProvenanceMode.AI_ASSISTED_DRAFT, record_path=record_path
    )
    report_path = _write_report(report, tmp_path / "report.json")
    manifest = _manifest()
    binding = _binding(
        manifest,
        q_path,
        a_path,
        provenance=DatasetProvenance(
            declared_source_type=SourceType.AI_ASSISTED_DRAFT,
            human_authored=False,
            synthetic_fixture=False,
        ),
        report_path=report_path,
    )
    with pytest.raises(ManifestBindingError, match="not eligible"):
        load_and_validate_bound_inputs(
            manifest=manifest,
            binding=binding,
            base_dir=tmp_path,
            strict_report_binding=True,
        )


# 11. Human-approved AI content is rejected unless approval is explicitly bound.
def test_strict_binding_fails_closed_without_approval_gate(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path, source_type="human_approved")
    record_path = _write_record(_approved_record(q_path, a_path), tmp_path / "provenance.json")
    report = _validate(
        q_path, a_path, mode=PilotProvenanceMode.HUMAN_APPROVED, record_path=record_path
    )
    report_path = _write_report(report, tmp_path / "report.json")
    manifest = _manifest()
    binding = _binding(
        manifest,
        q_path,
        a_path,
        provenance=DatasetProvenance(
            declared_source_type=SourceType.HUMAN_APPROVED,
            human_authored=False,
            synthetic_fixture=False,
        ),
        report_path=report_path,
    )
    with pytest.raises(ManifestBindingError, match="explicit approval"):
        load_and_validate_bound_inputs(
            manifest=manifest,
            binding=binding,
            base_dir=tmp_path,
            strict_report_binding=True,
        )

    snapshot = load_and_validate_bound_inputs(
        manifest=manifest,
        binding=binding,
        base_dir=tmp_path,
        strict_report_binding=True,
        allow_human_approved_ai=True,
    )
    assert snapshot.queries[0].source_type is SourceType.HUMAN_APPROVED


# 12. Validation performs no provider/network dispatch.
def test_validation_performs_no_provider_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_connect(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network dispatch is not permitted during validation")

    monkeypatch.setattr(socket.socket, "connect", _fail_connect)
    q_path, a_path = _pilot_dataset(tmp_path, source_type="ai_assisted_draft")
    record_path = _write_record(_draft_record(q_path, a_path), tmp_path / "provenance.json")
    report = _validate(
        q_path, a_path, mode=PilotProvenanceMode.AI_ASSISTED_DRAFT, record_path=record_path
    )
    assert report.status == "pass"


# 13. Historical synthetic fixtures are byte-for-byte unchanged and still valid.
def test_historical_fixture_evidence_is_unchanged() -> None:
    q_path = Path("data/research/fixtures/benchmark-queries.v1.jsonl")
    a_path = Path("data/research/fixtures/query-annotations.v1.jsonl")
    assert file_sha256(q_path) == FIXTURE_QUERIES_SHA256
    assert file_sha256(a_path) == FIXTURE_ANNOTATIONS_SHA256
    for line in q_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        assert record["source_type"] == "synthetic_fixture"
        assert verify_record_checksum(record)
    for line in a_path.read_text(encoding="utf-8").splitlines():
        assert verify_record_checksum(json.loads(line))
