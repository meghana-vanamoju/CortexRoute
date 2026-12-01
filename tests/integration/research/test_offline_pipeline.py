from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.dataset.validation import validate_annotations, validate_queries
from cortexroute.research.harness.runner import ResearchRunner
from cortexroute.research.labeling.derive import derive_label
from cortexroute.research.labeling.policy import LabelPolicy
from cortexroute.research.schemas.assessment import (
    CriterionEvidenceState,
    CriterionScore,
    QualityAssessment,
)
from cortexroute.research.schemas.common import (
    AssessmentType,
    DatasetSplit,
    EvidenceMode,
    ExperimentStatus,
)
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.splitting.group_split import split_queries
from cortexroute.research.splitting.leakage import find_duplicates, find_split_leakage


def test_fixture_pipeline(tmp_path: Path) -> None:
    qpath = Path("data/research/fixtures/benchmark-queries.v1.jsonl")
    apath = Path("data/research/fixtures/query-annotations.v1.jsonl")
    qrecs = read_jsonl(qpath)
    arecs = read_jsonl(apath)
    queries, qissues = validate_queries(qrecs)
    assert not any(i.severity == "error" for i in qissues)
    assert len(queries) == 24
    anns, aissues = validate_annotations(arecs, {q.query_id for q in queries})
    assert not any(i.severity == "error" for i in aissues)
    assert len(anns) == 24

    # leakage/split
    findings = find_duplicates(queries, near_threshold=0.95)
    assert not any(f.severity == "error" for f in findings)
    manifest_split = split_queries(
        queries, dataset_version="fixture-v1", split_id="split1", seed=42
    )
    assert find_split_leakage(manifest_split) == []

    # mock/sim harness
    m = ExperimentManifest.build(
        experiment_id="exp1",
        git_commit="abc",
        dataset_version="fixture-v1",
        query_manifest_ref=str(qpath),
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=("ollama",),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="A1",
            approver="r",
            scope="test",
            expires_at_utc=datetime(2026, 12, 31, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=30,
            max_estimated_cost_usd_per_request="0",
            max_estimated_cost_usd_aggregate="0",
            timeout_seconds=30,
            max_input_chars=10000,
            max_output_tokens=256,
        ),
        random_seed=1,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )
    runner = ResearchRunner(m, workspace=tmp_path)
    obs = []
    assessments = []
    for q in queries[:3]:
        o = runner.run_simulation(
            query_id=q.query_id,
            model_key="ollama/llama3.2:latest",
            repetition=1,
            config_hash="cfg",
            input_text=q.query_text,
        )
        obs.append(o)
        assessments.append(
            QualityAssessment.build(
                assessment_id=f"as-{q.query_id}",
                observation_id=o.observation_id,
                query_id=q.query_id,
                rubric_version="v1",
                assessment_type=AssessmentType.DETERMINISTIC,
                assessor_id="tester",
                assessed_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
                scores=(
                    CriterionScore(
                        criterion="relevance",
                        applicable=True,
                        score=2.0,
                        max_score=2.0,
                        evidence_state=CriterionEvidenceState.SCORED,
                    ),
                ),
                hard_fail_reasons=(),
                overall_quality_score=1.0,
                meets_minimum_quality=True,
                blind_review=False,
            )
        )
    label = derive_label(
        query_id=queries[0].query_id,
        dataset_version="fixture-v1",
        split=DatasetSplit.TRAIN,
        label_policy=LabelPolicy(policy_id="p", version="v1"),
        observations=obs,
        assessments=assessments,
        eligible_models=["ollama/llama3.2:latest"],
    )
    assert label.empirical is False  # simulation -> dev-only
