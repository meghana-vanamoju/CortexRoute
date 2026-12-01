"""Versioned rubric loading and score aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cortexroute.research.schemas.assessment import CriterionEvidenceState, CriterionScore
from cortexroute.research.schemas.common import ResearchStrictModel, bounded_text, check_identifier


class RubricCriterion(ResearchStrictModel):
    criterion_id: str
    description: str
    max_score: float = 2.0
    weight: float = 1.0
    applicable_intents: tuple[str, ...] = ()
    required: bool = True
    hard_fail_on_zero: bool = False

    def model_post_init(self, __context: Any) -> None:
        check_identifier(self.criterion_id, "criterion_id")
        bounded_text(self.description, "description", min_length=1, max_length=500)
        if self.max_score <= 0 or self.weight < 0:
            raise ValueError("invalid rubric criterion bounds")


class Rubric(ResearchStrictModel):
    rubric_id: str
    version: str
    criteria: tuple[RubricCriterion, ...]
    minimum_overall_score: float = 0.6
    hard_fail_reasons_block: bool = True

    def model_post_init(self, __context: Any) -> None:
        check_identifier(self.rubric_id, "rubric_id")
        check_identifier(self.version, "version")
        names = [c.criterion_id for c in self.criteria]
        if len(set(names)) != len(names):
            raise ValueError("duplicate criterion_id")
        if not 0 <= self.minimum_overall_score <= 1:
            raise ValueError("minimum_overall_score must be between 0 and 1")


@dataclass(frozen=True)
class AggregatedAssessment:
    overall_quality_score: float | None
    meets_minimum_quality: bool | None
    hard_fail_reasons: tuple[str, ...]


def aggregate_scores(
    rubric: Rubric,
    scores: tuple[CriterionScore, ...],
    *,
    hard_fail_reasons: tuple[str, ...] = (),
) -> AggregatedAssessment:
    by_id = {s.criterion: s for s in scores}
    if len(by_id) != len(scores):
        raise ValueError("duplicate criterion scores")

    hard_fails = tuple(dict.fromkeys(hard_fail_reasons))
    if hard_fails and rubric.hard_fail_reasons_block:
        return AggregatedAssessment(None, False, hard_fails)

    total_weighted = 0.0
    max_weighted = 0.0
    missing_required = False

    for criterion in rubric.criteria:
        score = by_id.get(criterion.criterion_id)
        if score is None:
            if criterion.required:
                missing_required = True
            continue
        if score.evidence_state is CriterionEvidenceState.NOT_APPLICABLE:
            continue
        if score.evidence_state is CriterionEvidenceState.MISSING_EVIDENCE:
            if criterion.required:
                missing_required = True
            continue
        if score.max_score <= 0:
            raise ValueError("max_score must be positive")
        normalized = score.score / score.max_score  # type: ignore[operator]
        if normalized < 0 or normalized > 1:
            raise ValueError("normalized score out of range")
        total_weighted += normalized * criterion.weight
        max_weighted += criterion.weight
        if criterion.hard_fail_on_zero and score.score == 0:
            hard_fails = (*hard_fails, f"hard_fail:{criterion.criterion_id}")

    if hard_fails and rubric.hard_fail_reasons_block:
        return AggregatedAssessment(None, False, tuple(dict.fromkeys(hard_fails)))
    if missing_required or max_weighted == 0:
        return AggregatedAssessment(None, None, hard_fails)
    overall = total_weighted / max_weighted
    return AggregatedAssessment(overall, overall >= rubric.minimum_overall_score, hard_fails)
