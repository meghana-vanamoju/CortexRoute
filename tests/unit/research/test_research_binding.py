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
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus, SourceType
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.query import BenchmarkQuery


def _manifest() -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp-bind",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="a1",
            approver="o",
            scope="s",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=1,
            max_estimated_cost_usd_per_request="0",
            max_estimated_cost_usd_aggregate="0",
            timeout_seconds=30,
            max_input_chars=1000,
            max_output_tokens=64,
            cloud_concurrency=1,
        ),
        random_seed=1,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )


def _write_fixture_dataset(tmp_path: Path) -> tuple[Path, Path]:
    from cortexroute.research.schemas.common import (
        ContentPolicy,
        DatasetSplit,
        ExpectedAnswerType,
        QueryComplexity,
        QueryIntent,
        SensitivityClass,
    )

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
    q_path = tmp_path / "q.jsonl"
    a_path = tmp_path / "a.jsonl"
    write_jsonl(q_path, [q.model_dump(mode="json")], overwrite=True)
    write_jsonl(a_path, [a.model_dump(mode="json")], overwrite=True)
    return q_path, a_path


def test_binding_rejects_modified_bound_file(tmp_path: Path) -> None:
    q_path, a_path = _write_fixture_dataset(tmp_path)
    manifest = _manifest()
    q_records = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    a_records = [json.loads(line) for line in a_path.read_text().splitlines() if line.strip()]
    binding = ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
        query_dataset_path="q.jsonl",
        query_dataset_sha256=sha256_file(q_path),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(q_records),
        annotation_dataset_path="a.jsonl",
        annotation_dataset_sha256=sha256_file(a_path),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(a_records),
        dataset_provenance=DatasetProvenance(
            declared_source_type=SourceType.SYNTHETIC_FIXTURE,
            human_authored=False,
            synthetic_fixture=True,
        ),
        provider_model_pairs=("ollama/ollama3.2:latest",),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        max_total_requests=1,
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        git_revision="abc1234",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    # tamper file
    q_path.write_text(q_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ManifestBindingError, match="checksum mismatch"):
        load_and_validate_bound_inputs(manifest=manifest, binding=binding, base_dir=tmp_path)
