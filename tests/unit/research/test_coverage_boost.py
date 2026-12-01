from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import FailureCode, ProviderName, TokenUsage
from cortexroute.research.dataset.checksums import file_sha256
from cortexroute.research.dataset.io_jsonl import JsonlError, read_jsonl, write_jsonl
from cortexroute.research.dataset.validation import (
    build_validation_report,
    validate_assessments,
    validate_labels,
    validate_observations,
)
from cortexroute.research.evaluation.deterministic import (
    contains_required_terms,
    json_valid,
    length_bounds,
    python_syntax_valid,
    regex_match,
    run_deterministic_checks,
)
from cortexroute.research.evaluation.rubric import Rubric, RubricCriterion, aggregate_scores
from cortexroute.research.harness.policy import HarnessPolicyViolation
from cortexroute.research.harness.runner import MockExecutionResult, ResearchRunner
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
    LabelStatus,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.observation import ExecutionObservation


def _manifest(tmp_path: Path, mode: EvidenceMode = EvidenceMode.MOCK) -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp1",
        git_commit="abc1234",
        dataset_version="fixture-v1",
        query_manifest_ref="data/research/fixtures/benchmark-queries.v1.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=("ollama",),
        execution_mode=mode,
        authorization=AuthorizationScope(
            approval_id="A1",
            approver="r",
            scope="test",
            expires_at_utc=datetime(2026, 12, 31, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=5,
            max_estimated_cost_usd_per_request="1",
            max_estimated_cost_usd_aggregate="2",
            timeout_seconds=30,
            max_input_chars=1000,
            max_output_tokens=128,
        ),
        random_seed=1,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )


def test_file_sha256_and_jsonl_errors(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    p.write_bytes(b"hello")
    assert len(file_sha256(p)) == 64
    with pytest.raises(JsonlError):
        read_jsonl(tmp_path / "missing.jsonl")
    out = tmp_path / "o.jsonl"
    write_jsonl(out, [{"a": 1}])
    with pytest.raises(JsonlError):
        write_jsonl(out, [{"a": 2}])  # no overwrite
    write_jsonl(out, [{"a": 2}], overwrite=True)
    assert read_jsonl(out) == [{"a": 2}]


def test_deterministic_checks() -> None:
    assert contains_required_terms("hello world", ["hello", "mars"]).passed is False
    assert length_bounds("abc", min_chars=1, max_chars=2).passed is False
    assert json_valid('{"a":1}').passed
    assert regex_match("abc", "[").passed is False
    assert python_syntax_valid("x=1").passed
    results = run_deterministic_checks(
        actual='{"a":1}', json_required=True, required_terms=["a"], min_chars=1, max_chars=10
    )
    assert results


def test_rubric_aggregate_scores() -> None:
    rubric = Rubric(
        rubric_id="r1",
        version="v1",
        criteria=(
            RubricCriterion(criterion_id="c1", description="c", required=True),
            RubricCriterion(criterion_id="c2", description="c", required=False),
        ),
        minimum_overall_score=0.5,
    )
    scores = (
        CriterionScore(
            criterion="c1",
            applicable=True,
            score=1.0,
            max_score=2.0,
            evidence_state=CriterionEvidenceState.SCORED,
        ),
    )
    agg = aggregate_scores(rubric, scores)
    assert agg.overall_quality_score == 0.5
    assert agg.meets_minimum_quality is True


def test_validation_report_and_record_validators() -> None:
    report = build_validation_report(
        report_id="r1",
        dataset_version="d1",
        issues=[],
        counts={"q": 1},
        checks={"ok": True},
        input_checksums={"a": "b"},
    )
    assert report.status == "pass"
    # build valid obs via model to get checksum
    valid_obs = ExecutionObservation.build(
        observation_id="o1",
        experiment_id="e1",
        query_id="q-missing",
        repetition=1,
        requested_model_key="ollama/llama3.2:latest",
        requested_provider=ProviderName.OLLAMA,
        execution_mode=EvidenceMode.MOCK,
        evidence_class=ObservationEvidenceClass.MOCK_VERIFIED,
        started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        usage=TokenUsage(),
        status=ObservationStatus.SUCCESS,
        config_hash="cfg",
    ).model_dump(mode="json")
    _, issues = validate_observations([valid_obs], {"q1"})
    assert any(i.code == "broken_reference" for i in issues)

    valid_asmt = QualityAssessment.build(
        assessment_id="a1",
        observation_id="o-missing",
        query_id="q-missing",
        rubric_version="v1",
        assessment_type=AssessmentType.DETERMINISTIC,
        assessor_id="t",
        assessed_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        scores=(
            CriterionScore(
                criterion="c1",
                applicable=True,
                score=1.0,
                max_score=2.0,
                evidence_state=CriterionEvidenceState.SCORED,
            ),
        ),
    ).model_dump(mode="json")
    _, issues = validate_assessments([valid_asmt], {"o1"}, {"q1"})
    assert issues

    from cortexroute.research.schemas import SuitabilityLabel

    label = SuitabilityLabel.build(
        label_id="l1",
        query_id="q-missing",
        dataset_version="d1",
        label_policy_version="v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        label_status=LabelStatus.INSUFFICIENT_EVIDENCE,
    ).model_dump(mode="json")
    _, issues = validate_labels([label], {"q1"})
    assert issues


def test_harness_mock_and_uncertain(tmp_path: Path) -> None:
    m = _manifest(tmp_path, mode=EvidenceMode.MOCK)
    runner = ResearchRunner(m, workspace=tmp_path)
    obs = runner.record_mock_result(
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        config_hash="cfg",
        input_text="hi",
        result=MockExecutionResult(
            success=True, http_status_code=200, usage_prompt=1, usage_completion=1
        ),
        estimated_cost_usd="0",
    )
    assert obs.status == ObservationStatus.SUCCESS
    # duplicate blocked
    with pytest.raises(HarnessPolicyViolation):
        runner.record_mock_result(
            query_id="q1",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            config_hash="cfg",
            input_text="hi",
            result=MockExecutionResult(success=True),
        )
    # failure result
    obs2 = runner.record_mock_result(
        query_id="q2",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        config_hash="cfg2",
        input_text="hi",
        result=MockExecutionResult(
            success=False, failure_code=FailureCode.TIMEOUT, diagnostic_reason="timeout"
        ),
        estimated_cost_usd="0",
    )
    assert obs2.status == ObservationStatus.FAILURE

    # uncertain
    runner2 = ResearchRunner(
        _manifest(tmp_path / "r2", mode=EvidenceMode.SIMULATION), workspace=tmp_path / "r2"
    )
    runner2.run_simulation(
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        config_hash="cfg",
        input_text="hi",
    )
    # mark uncertain on another key
    runner2.mark_uncertain(
        query_id="q2", model_key="ollama/llama3.2:latest", repetition=1, config_hash="cfg2"
    )
    with pytest.raises(HarnessPolicyViolation):
        runner2.run_simulation(
            query_id="q2",
            model_key="ollama/llama3.2:latest",
            repetition=1,
            config_hash="cfg2",
            input_text="hi",
        )


def test_labeling_insufficient_and_no_suitable() -> None:
    policy = LabelPolicy(policy_id="p", version="v1")
    # insufficient - no observations
    label = derive_label(
        query_id="q1",
        dataset_version="d1",
        split=DatasetSplit.TRAIN,
        label_policy=policy,
        observations=[],
        assessments=[],
        eligible_models=["ollama/llama3.2:latest"],
    )
    assert label.label_status == LabelStatus.INSUFFICIENT_EVIDENCE
