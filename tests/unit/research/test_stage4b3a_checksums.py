"""Stage 4B.3A WP1: validation reports bind the exact input file checksums."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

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
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus, SourceType
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.report import DatasetValidationReport


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _pilot_dataset(tmp_path: Path) -> tuple[Path, Path]:
    csv_path = tmp_path / "authoring.csv"
    write_template_csv(csv_path, dataset_version="pilot-v1", overwrite=True)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    for i, row in enumerate(rows, start=1):
        row["query_text"] = (
            f"Synthetic checksum probe {i:02d} "
            + hashlib.sha256(f"checksum-{i}".encode()).hexdigest()
        )
        row["created_by"] = "test-owner"
        row["annotator_id"] = "test-owner"
        row["complexity_rationale"] = "Synthetic test rationale."
        row["created_at_utc"] = "2026-01-01T00:00:00+00:00"
        row["annotated_at_utc"] = "2026-01-01T00:00:00+00:00"
    _write_csv(csv_path, rows)
    queries, annotations = import_csv_to_records(csv_path)
    q_path = tmp_path / "queries.jsonl"
    a_path = tmp_path / "annotations.jsonl"
    write_jsonl(q_path, queries, overwrite=True)
    write_jsonl(a_path, annotations, overwrite=True)
    return q_path, a_path


def _manifest() -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp-stage4b3a",
        git_commit="7b7d9a3",
        dataset_version="pilot-v1",
        query_manifest_ref="queries.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="appr-stage4b3a",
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
    report_path: Path | None = None,
) -> ExperimentInputBinding:
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    payload: dict[str, object] = {
        "binding_id": "b-stage4b3a",
        "experiment_id": manifest.experiment_id,
        "manifest_sha256": manifest.checksum_sha256,
        "query_dataset_path": q_path.name,
        "query_dataset_sha256": sha256_file(q_path),
        "query_dataset_canonical_sha256": canonical_jsonl_checksum(q_records),
        "annotation_dataset_path": a_path.name,
        "annotation_dataset_sha256": sha256_file(a_path),
        "annotation_dataset_canonical_sha256": canonical_jsonl_checksum(a_records),
        "dataset_provenance": DatasetProvenance(
            declared_source_type=SourceType.HUMAN_AUTHORED,
            human_authored=True,
            synthetic_fixture=False,
        ),
        "provider_model_pairs": tuple(manifest.allowed_models),
        "resource_policy_ref": "rp-stage4b3a",
        "evaluation_protocol_ref": "ep-stage4b3a",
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


def test_validation_report_contains_input_checksums(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    report, _findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    assert report.status == "pass"
    assert set(report.input_checksums) == {
        "query_dataset_sha256",
        "annotation_dataset_sha256",
    }


def test_validation_report_checksums_match_independent_sha256(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    report, _findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    assert report.input_checksums["query_dataset_sha256"] == file_sha256(q_path)
    assert report.input_checksums["annotation_dataset_sha256"] == file_sha256(a_path)
    assert report.input_checksums["query_dataset_sha256"] == sha256_file(q_path)
    assert report.input_checksums["annotation_dataset_sha256"] == sha256_file(a_path)


def test_modified_input_invalidates_existing_report_binding(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    manifest = _manifest()
    report, _findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    report_path = _write_report(report, tmp_path / "report.json")
    binding = _binding(manifest, q_path, a_path, report_path)

    with q_path.open("a", encoding="utf-8") as f:
        f.write("\n")

    with pytest.raises(ManifestBindingError, match="checksum mismatch"):
        load_and_validate_bound_inputs(
            manifest=manifest, binding=binding, base_dir=tmp_path, strict_report_binding=True
        )

    # Even if the binding is refreshed to the new file, the old report must not
    # be accepted for the changed inputs.
    refreshed = _binding(manifest, q_path, a_path, report_path)
    with pytest.raises(ManifestBindingError, match="query checksum mismatch"):
        load_and_validate_bound_inputs(
            manifest=manifest, binding=refreshed, base_dir=tmp_path, strict_report_binding=True
        )


def test_generated_report_accepted_by_strict_binding(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    manifest = _manifest()
    report, _findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    report_path = _write_report(report, tmp_path / "report.json")
    binding = _binding(manifest, q_path, a_path, report_path)
    snapshot = load_and_validate_bound_inputs(
        manifest=manifest, binding=binding, base_dir=tmp_path, strict_report_binding=True
    )
    assert snapshot.validation_report is not None
    assert snapshot.validation_report.status == "pass"


def test_missing_checksums_fail_strict_binding(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    manifest = _manifest()
    report, _findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    payload = report.model_dump(mode="json")
    payload.pop("checksum_sha256")
    payload["input_checksums"] = {}
    missing = DatasetValidationReport.build(**payload)
    report_path = _write_report(missing, tmp_path / "report.json")
    binding = _binding(manifest, q_path, a_path, report_path)
    with pytest.raises(ManifestBindingError, match="missing required input checksums"):
        load_and_validate_bound_inputs(
            manifest=manifest, binding=binding, base_dir=tmp_path, strict_report_binding=True
        )


def test_mismatched_checksums_fail_strict_binding(tmp_path: Path) -> None:
    q_path, a_path = _pilot_dataset(tmp_path)
    manifest = _manifest()
    report, _findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    payload = report.model_dump(mode="json")
    payload.pop("checksum_sha256")
    payload["input_checksums"] = {
        "query_dataset_sha256": "0" * 64,
        "annotation_dataset_sha256": report.input_checksums["annotation_dataset_sha256"],
    }
    mismatched = DatasetValidationReport.build(**payload)
    report_path = _write_report(mismatched, tmp_path / "report.json")
    binding = _binding(manifest, q_path, a_path, report_path)
    with pytest.raises(ManifestBindingError, match="query checksum mismatch"):
        load_and_validate_bound_inputs(
            manifest=manifest, binding=binding, base_dir=tmp_path, strict_report_binding=True
        )
