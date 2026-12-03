# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    ManifestBindingError,
    canonical_jsonl_checksum,
    load_and_validate_bound_inputs,
    sha256_file,
)
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    EvidenceMode,
    ExpectedAnswerType,
    ExperimentStatus,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport


def _manifest(**kw: object) -> ExperimentManifest:
    base = dict(
        experiment_id="exp-q3",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="appr-1",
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
    base.update(kw)
    return ExperimentManifest.build(**base)


def _dataset(tmp_path: Path) -> tuple[Path, Path]:
    q = BenchmarkQuery.build(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 2+2?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a = QueryAnnotation.build(
        annotation_id="a1",
        query_id="q1",
        dataset_version="pilot-v1",
        annotation_version="v1",
        intent=QueryIntent.MATH_REASONING,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="single-step arithmetic",
        expected_answer_type=ExpectedAnswerType.EXACT,
        evaluation_criteria=("correctness",),
        capability_requirements=("text",),
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="ann1",
        annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    qp, ap = tmp_path / "q.jsonl", tmp_path / "a.jsonl"
    write_jsonl(qp, [q.model_dump(mode="json")], overwrite=True)
    write_jsonl(ap, [a.model_dump(mode="json")], overwrite=True)
    return qp, ap


def _binding(
    m: ExperimentManifest, q_path: Path, a_path: Path, **kw: object
) -> ExperimentInputBinding:
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    base = dict(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q_path.name,
        query_dataset_sha256=sha256_file(q_path),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(q_records),
        annotation_dataset_path=a_path.name,
        annotation_dataset_sha256=sha256_file(a_path),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(a_records),
        dataset_provenance=DatasetProvenance(
            declared_source_type=SourceType.SYNTHETIC_FIXTURE,
            human_authored=False,
            synthetic_fixture=True,
        ),
        provider_model_pairs=tuple(m.allowed_models),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        max_total_requests=m.limits.max_requests,
        max_requests_per_model=dict(m.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=m.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=m.limits.max_estimated_cost_usd_aggregate,
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return ExperimentInputBinding.build(**base)


def _report(
    tmp_path: Path,
    q_path: Path,
    a_path: Path,
    *,
    input_checksums: dict[str, str] | None = None,
    status: str = "pass",
    dataset_version: str = "pilot-v1",
    checks: dict | None = None,
    issues: tuple = (),
) -> Path:
    r = DatasetValidationReport.build(
        report_id="r1",
        dataset_version=dataset_version,
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=status,
        checks=checks or {},
        counts={},
        issues=issues,
        input_checksums=input_checksums
        if input_checksums is not None
        else {
            "query_dataset_sha256": sha256_file(q_path),
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    p = tmp_path / "report.json"
    p.write_text(json.dumps(r.model_dump(mode="json")), encoding="utf-8")
    return p


def _bind_with_report(m, q_path, a_path, report_path, **kw):
    return _binding(
        m,
        q_path,
        a_path,
        validation_report_path=report_path.name,
        validation_report_sha256=sha256_file(report_path),
        **kw,
    )


def test_wp1_missing_query_checksum(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path, q_path, a_path, input_checksums={"annotation_dataset_sha256": sha256_file(a_path)}
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="missing required input checksums"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_missing_annotation_checksum(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path, q_path, a_path, input_checksums={"query_dataset_sha256": sha256_file(q_path)}
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="missing required input checksums"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_missing_both_checksums(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q_path, a_path, input_checksums={})
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="missing required input checksums"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_incorrect_query_checksum(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path,
        q_path,
        a_path,
        input_checksums={
            "query_dataset_sha256": "0" * 64,
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="query checksum mismatch"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_incorrect_annotation_checksum(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path,
        q_path,
        a_path,
        input_checksums={
            "query_dataset_sha256": sha256_file(q_path),
            "annotation_dataset_sha256": "1" * 64,
        },
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="annotation checksum mismatch"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_conflicting_checksum_aliases(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path,
        q_path,
        a_path,
        input_checksums={
            "query_dataset_sha256": sha256_file(q_path),
            "query_sha256": "0" * 64,
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="conflicting query checksum alias"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_malformed_checksum(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path,
        q_path,
        a_path,
        input_checksums={
            "query_dataset_sha256": "not-a-hash",
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="malformed"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_reused_with_different_inputs(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q_path, a_path)
    b = _bind_with_report(m, q_path, a_path, rp)
    # modify query after report/binding
    q_path.write_text(
        q_path.read_text(encoding="utf-8").replace("What is 2+2?", "What is 3+3?"), encoding="utf-8"
    )
    with pytest.raises(ManifestBindingError, match="checksum mismatch"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_different_dataset_version(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q_path, a_path, dataset_version="other-version")
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="dataset_version mismatch"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_inconsistent_duplicate_review_decisions(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    dr_path = tmp_path / "dr.jsonl"
    dr_path.write_text(
        json.dumps({"query_ids": ["q1", "q2"], "review_status": "keep_both"}) + "\n",
        encoding="utf-8",
    )
    rp = _report(
        tmp_path, q_path, a_path, checks={"duplicate_review_decisions": {"q1,q2": "drop_one"}}
    )
    b = _bind_with_report(
        m,
        q_path,
        a_path,
        rp,
        duplicate_reviews_path=dr_path.name,
        duplicate_reviews_sha256=sha256_file(dr_path),
        duplicate_review_decisions={"q1,q2": "keep_both"},
    )
    with pytest.raises(ManifestBindingError, match="duplicate-review decisions mismatch"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_inconsistent_provenance_or_sensitivity(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(
        tmp_path,
        q_path,
        a_path,
        checks={"dataset_provenance": {"synthetic_fixture": False, "human_authored": True}},
    )
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match="provenance metadata mismatch"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_success_despite_failed_applicable_validation(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    # report says pass but carries a failed check; strict binding must reject it.
    # create pass report with failed check
    rp = _report(tmp_path, q_path, a_path, status="pass", checks={"schema_validation": False})
    b = _bind_with_report(m, q_path, a_path, rp)
    with pytest.raises(ManifestBindingError, match=r"declares pass despite failed checks|status"):
        load_and_validate_bound_inputs(
            manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
        )


def test_wp1_correctly_bound_synthetic_validation_report(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q_path, a_path)
    b = _bind_with_report(m, q_path, a_path, rp)
    snap = load_and_validate_bound_inputs(
        manifest=m, binding=b, base_dir=tmp_path, strict_report_binding=True
    )
    assert snap.validation_report is not None
    assert snap.validation_report.status == "pass"
