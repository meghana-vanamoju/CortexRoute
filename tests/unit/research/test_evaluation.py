from __future__ import annotations

from pathlib import Path

from cortexroute.research.evaluation.assessment_workflow import load_rubric
from cortexroute.research.evaluation.deterministic import (
    exact_match,
    json_valid,
    python_syntax_valid,
)
from cortexroute.research.evaluation.rubric import Rubric, RubricCriterion, aggregate_scores
from cortexroute.research.schemas.assessment import CriterionEvidenceState, CriterionScore


def test_exact_match() -> None:
    assert exact_match("42", " 42 ").passed
    assert not exact_match("42", "43").passed


def test_json_and_syntax_checks() -> None:
    assert json_valid('{"a":1}').passed
    assert not json_valid("{").passed
    assert python_syntax_valid("def f():\n    return 1").passed
    assert not python_syntax_valid("def f(:\n    pass").passed


def test_rubric_aggregation_missing_required() -> None:
    rubric = Rubric(
        rubric_id="r1",
        version="v1",
        criteria=(RubricCriterion(criterion_id="relevance", description="r", required=True),),
    )
    scores = (
        CriterionScore(
            criterion="relevance",
            applicable=True,
            score=None,
            max_score=2.0,
            evidence_state=CriterionEvidenceState.MISSING_EVIDENCE,
        ),
    )
    agg = aggregate_scores(rubric, scores)
    assert agg.overall_quality_score is None
    assert agg.meets_minimum_quality is None


def test_rubric_hard_fail() -> None:
    rubric = Rubric(
        rubric_id="r1",
        version="v1",
        criteria=(RubricCriterion(criterion_id="relevance", description="r"),),
    )
    agg = aggregate_scores(rubric, (), hard_fail_reasons=("empty_response",))
    assert agg.meets_minimum_quality is False


def test_creative_writing_correctness_may_be_not_applicable() -> None:
    root = Path(__file__).resolve().parents[3]
    rubric = load_rubric(root / "configs/research/rubric.v1.json")
    scores = (
        CriterionScore(
            criterion="instruction_compliance",
            applicable=True,
            score=2.0,
            max_score=2.0,
            evidence_state=CriterionEvidenceState.SCORED,
        ),
        CriterionScore(
            criterion="correctness",
            applicable=False,
            score=None,
            max_score=2.0,
            evidence_state=CriterionEvidenceState.NOT_APPLICABLE,
        ),
        CriterionScore(
            criterion="completeness",
            applicable=True,
            score=2.0,
            max_score=2.0,
            evidence_state=CriterionEvidenceState.SCORED,
        ),
        CriterionScore(
            criterion="relevance",
            applicable=True,
            score=2.0,
            max_score=2.0,
            evidence_state=CriterionEvidenceState.SCORED,
        ),
    )
    agg = aggregate_scores(rubric, scores)
    assert agg.hard_fail_reasons == ()
    assert agg.overall_quality_score == 1.0
    assert agg.meets_minimum_quality is True
