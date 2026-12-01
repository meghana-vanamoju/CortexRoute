from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from cortexroute.domain import CostEstimate, FailureCode, ProviderName, TokenUsage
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
    LabelStatus,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.observation import ExecutionObservation


def _obs(
    obs_id: str,
    qid: str,
    model: str,
    provider: ProviderName,
    mode: EvidenceMode,
    evidence: ObservationEvidenceClass,
    status: ObservationStatus,
    failure: FailureCode | None = None,
    cost: CostEstimate | None = None,
) -> ExecutionObservation:
    return ExecutionObservation.build(
        observation_id=obs_id,
        experiment_id="exp1",
        query_id=qid,
        repetition=1,
        requested_model_key=model,
        requested_provider=provider,
        execution_mode=mode,
        evidence_class=evidence,
        started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        ended_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        end_to_end_latency_ms=100.0 if status == ObservationStatus.SUCCESS else None,
        usage=TokenUsage(input_tokens=10, output_tokens=10, total_tokens=20),
        estimated_cost=cost,
        status=status,
        failure_code=failure,
        config_hash="cfg1",
    )


def _assessment(
    aid: str, obs_id: str, qid: str, met: bool | None = True, score: float = 0.8
) -> QualityAssessment:
    return QualityAssessment.build(
        assessment_id=aid,
        observation_id=obs_id,
        query_id=qid,
        rubric_version="v1",
        assessment_type=AssessmentType.DETERMINISTIC,
        assessor_id="tester",
        assessed_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        scores=(
            CriterionScore(
                criterion="relevance",
                applicable=True,
                score=2.0 * score,
                max_score=2.0,
                evidence_state=CriterionEvidenceState.SCORED,
            ),
        ),
        hard_fail_reasons=(),
        overall_quality_score=score,
        meets_minimum_quality=met,
        blind_review=False,
    )


def test_missing_observation_not_negative() -> None:
    policy = LabelPolicy(policy_id="p1", version="v1")
    obs = _obs(
        "o1",
        "q1",
        "ollama/llama3.2:latest",
        ProviderName.OLLAMA,
        EvidenceMode.MOCK,
        ObservationEvidenceClass.MOCK_VERIFIED,
        ObservationStatus.SUCCESS,
        cost=CostEstimate(amount=Decimal("0"), currency="USD", source="estimated", basis="mock"),
    )
    asmt = _assessment("a1", "o1", "q1", True, 0.9)
    label = derive_label(
        query_id="q1",
        dataset_version="d1",
        split=DatasetSplit.TRAIN,
        label_policy=policy,
        observations=[obs],
        assessments=[asmt],
        eligible_models=["ollama/llama3.2:latest", "groq/openai/gpt-oss-20b"],
    )
    # Missing model should be marked missing_observation, not a win for other
    missing = next(o for o in label.model_outcomes if o.model_key == "groq/openai/gpt-oss-20b")
    assert "missing_observation" in missing.reasons
    assert missing.eligible is False
    assert label.label_status in {
        LabelStatus.LABELED,
        LabelStatus.NO_SUITABLE_MODEL,
        LabelStatus.INSUFFICIENT_EVIDENCE,
    }


def test_sim_mock_not_empirical() -> None:
    policy = LabelPolicy(policy_id="p1", version="v1")
    obs = _obs(
        "o1",
        "q1",
        "ollama/llama3.2:latest",
        ProviderName.OLLAMA,
        EvidenceMode.SIMULATION,
        ObservationEvidenceClass.SIMULATED,
        ObservationStatus.SUCCESS,
        cost=CostEstimate(amount=Decimal("0"), currency="USD", source="estimated", basis="mock"),
    )
    asmt = _assessment("a1", "o1", "q1", True, 0.9)
    label = derive_label(
        query_id="q1",
        dataset_version="d1",
        split=DatasetSplit.TRAIN,
        label_policy=policy,
        observations=[obs],
        assessments=[asmt],
        eligible_models=["ollama/llama3.2:latest"],
    )
    assert label.empirical is False
