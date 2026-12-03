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
        experiment_id="exp-q2b",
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
    qp = tmp_path / "q.jsonl"
    ap = tmp_path / "a.jsonl"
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


def test_wp5_report_input_checksum_mismatch_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    report_path = tmp_path / "report.json"
    report = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": "0" * 64,
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    report_path.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    b = _binding(
        m,
        q_path,
        a_path,
        validation_report_path=report_path.name,
        validation_report_sha256=sha256_file(report_path),
    )
    with pytest.raises(ManifestBindingError, match="query checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_modified_dataset_file_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path)
    q_path.write_text(
        q_path.read_text(encoding="utf-8").replace("What is 2+2?", "What is 3+3?"), encoding="utf-8"
    )
    with pytest.raises(ManifestBindingError, match="checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_modified_annotation_file_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path)
    a_path.write_text(
        a_path.read_text(encoding="utf-8").replace("correctness", "style"), encoding="utf-8"
    )
    with pytest.raises(ManifestBindingError, match="checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_manifest_checksum_mismatch_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path, manifest_sha256="0" * 64)
    with pytest.raises(ManifestBindingError, match="Manifest checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_binding_experiment_id_mismatch_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    # build binding with different experiment_id by constructing then expecting mismatch
    b = _binding(m, q_path, a_path)
    # cannot mutate frozen; create a new binding with mismatched experiment by rebuilding raw
    data = b.model_dump(mode="json")
    data["experiment_id"] = "other-exp"
    data["checksum_sha256"] = "0" * 64
    from cortexroute.research.ids import record_checksum

    data["checksum_sha256"] = record_checksum(data)
    b2 = ExperimentInputBinding.model_validate(data)
    with pytest.raises(ManifestBindingError, match="Experiment id mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b2, base_dir=tmp_path)


def test_wp5_report_status_fail_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    report_path = tmp_path / "report.json"
    report = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="fail",
        checks={},
        counts={},
        issues=(),
        input_checksums={},
    )
    report_path.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    b = _binding(
        m,
        q_path,
        a_path,
        validation_report_path=report_path.name,
        validation_report_sha256=sha256_file(report_path),
    )
    with pytest.raises(ManifestBindingError, match="status is not pass"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_report_sha_mismatch_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    report_path = tmp_path / "report.json"
    report = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={},
    )
    report_path.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    b = _binding(
        m,
        q_path,
        a_path,
        validation_report_path=report_path.name,
        validation_report_sha256="1" * 64,
    )
    with pytest.raises(ManifestBindingError, match="Validation report checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_annotation_report_checksum_mismatch_rejected(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    report_path = tmp_path / "report.json"
    report = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(q_path),
            "annotation_dataset_sha256": "0" * 64,
        },
    )
    report_path.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    b = _binding(
        m,
        q_path,
        a_path,
        validation_report_path=report_path.name,
        validation_report_sha256=sha256_file(report_path),
    )
    with pytest.raises(ManifestBindingError, match="annotation checksum mismatch"):
        load_and_validate_bound_inputs(manifest=m, binding=b, base_dir=tmp_path)


def test_wp5_binding_deep_immutability(tmp_path: Path) -> None:
    q_path, a_path = _dataset(tmp_path)
    m = _manifest()
    b = _binding(m, q_path, a_path)
    with pytest.raises(Exception):  # noqa: B017
        b.dataset_provenance.declared_source_type = SourceType.HUMAN_AUTHORED  # type: ignore[misc]
    with pytest.raises(Exception):  # noqa: B017
        b.provider_model_pairs[0] = "x"  # type: ignore[index]
