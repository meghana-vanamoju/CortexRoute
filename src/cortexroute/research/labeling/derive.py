"""Empirical suitability label derivation."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from statistics import median

from cortexroute.research.labeling.policy import LabelPolicy
from cortexroute.research.schemas.assessment import QualityAssessment
from cortexroute.research.schemas.common import (
    DatasetSplit,
    LabelStatus,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.label import ModelOutcome, SuitabilityLabel
from cortexroute.research.schemas.observation import ExecutionObservation


def _is_empirical(obs: ExecutionObservation) -> bool:
    # Empirical labels require real inference evidence AND empirical purpose.
    # Verification observations are auditable but never empirical training/benchmark evidence.
    purpose = getattr(obs, "execution_purpose", "empirical")
    return (
        obs.evidence_class == ObservationEvidenceClass.INFERENCE_OBSERVED and purpose == "empirical"
    )


def _is_dev_label_evidence(obs: ExecutionObservation) -> bool:
    return obs.evidence_class in {
        ObservationEvidenceClass.SIMULATED,
        ObservationEvidenceClass.MOCK_VERIFIED,
        ObservationEvidenceClass.OFFLINE_TRANSPORT_TEST,
    }


def _is_real_empirical_attempt(obs: ExecutionObservation) -> bool:
    purpose = getattr(obs, "execution_purpose", "empirical")
    return purpose == "empirical" and obs.evidence_class in {
        ObservationEvidenceClass.INFERENCE_OBSERVED,
        ObservationEvidenceClass.FAILED_REAL_ATTEMPT,
    }


def derive_label(
    *,
    query_id: str,
    dataset_version: str,
    split: DatasetSplit,
    label_policy: LabelPolicy,
    observations: list[ExecutionObservation],
    assessments: list[QualityAssessment],
    eligible_models: list[str],
    capability_by_model: dict[str, bool] | None = None,
) -> SuitabilityLabel:
    capability_by_model = capability_by_model or {m: True for m in eligible_models}
    assessments_by_obs = {a.observation_id: a for a in assessments}
    obs_by_model: dict[str, list[ExecutionObservation]] = defaultdict(list)
    for o in observations:
        if o.query_id != query_id:
            continue
        # Verification/sim/mock/offline-transport excluded from empirical workflows.
        # Failed real empirical attempts retained for reliability/denominator metrics.
        if not _is_real_empirical_attempt(o):
            continue
        obs_by_model[o.requested_model_key].append(o)

    eligible_obs = [
        o for o in observations if o.query_id == query_id and _is_real_empirical_attempt(o)
    ]
    has_real = any(_is_empirical(o) for o in eligible_obs)
    has_dev = any(_is_dev_label_evidence(o) for o in observations if o.query_id == query_id)
    empirical = has_real
    if has_real and has_dev:
        # Do not mix evidence classes silently; treat as insufficient for empirical label.
        empirical = False

    outcomes: list[ModelOutcome] = []
    suitable: list[str] = []
    insufficient_for_all = True

    for model in eligible_models:
        model_obs = obs_by_model.get(model, [])
        capability_match = capability_by_model.get(model, False)
        successful = [o for o in model_obs if o.status == ObservationStatus.SUCCESS]
        failed = [o for o in model_obs if o.status == ObservationStatus.FAILURE]
        missing = [o for o in model_obs if o.status == ObservationStatus.NOT_EXECUTED]
        denom = len(successful) + len(failed)
        reliability = (len(successful) / denom) if denom > 0 else None

        # Missing observation for a candidate model is not negative/auto-win.
        quality_met: bool | None = None
        quality_scores = []
        for o in successful:
            a = assessments_by_obs.get(o.observation_id)
            if a is None:
                quality_met = None
                continue
            if a.meets_minimum_quality is False:
                quality_met = False
            elif a.meets_minimum_quality is True and quality_met is not False:
                quality_met = True
            if a.overall_quality_score is not None:
                quality_scores.append(a.overall_quality_score)

        reasons: list[str] = []
        eligible = True
        if not capability_match:
            eligible = False
            reasons.append("capability_mismatch")
        if not model_obs:
            eligible = False
            reasons.append("missing_observation")
        if denom == 0 and model_obs:
            eligible = False
            reasons.append("no_observed_attempts")
        if successful and any(assessments_by_obs.get(o.observation_id) is None for o in successful):
            eligible = False
            reasons.append("missing_assessment")
        if quality_met is False:
            eligible = False
            reasons.append("quality_not_met")
        if label_policy.require_quality_met and quality_met is not True:
            eligible = False
            if "quality_not_met" not in reasons:
                reasons.append("quality_not_met_or_unknown")

        latencies = [
            o.end_to_end_latency_ms for o in successful if o.end_to_end_latency_ms is not None
        ]
        med_latency = median(latencies) if latencies else None
        if (
            med_latency is not None
            and label_policy.max_latency_ms is not None
            and med_latency > label_policy.max_latency_ms
        ):
            eligible = False
            reasons.append("latency_exceeds_threshold")

        api_costs: list[Decimal] = []
        local_cost_known = False
        local_cost_value: str | None = None
        for o in successful:
            if (
                o.estimated_cost
                and o.estimated_cost.source == "estimated"
                and o.estimated_cost.currency == "USD"
            ):
                if o.requested_provider.value == "ollama":
                    local_cost_known = True
                    local_cost_value = str(o.estimated_cost.amount)
                else:
                    try:
                        api_costs.append(Decimal(str(o.estimated_cost.amount)))
                    except Exception:  # noqa: BLE001
                        pass
        api_cost_str = format(sum(api_costs), "f") if api_costs else None
        if label_policy.max_estimated_api_cost_usd is not None and api_cost_str is not None:
            if Decimal(api_cost_str) > Decimal(str(label_policy.max_estimated_api_cost_usd)):
                eligible = False
                reasons.append("api_cost_exceeds_threshold")
        if label_policy.max_estimated_api_cost_usd is not None and api_cost_str is None:
            # Missing monetary cost is not zero.
            reasons.append("api_cost_unknown")

        if reliability is not None and label_policy.reliability_min is not None:
            if denom < label_policy.reliability_min_denominator:
                reasons.append("reliability_insufficient_denominator")
                eligible = False
            elif reliability < label_policy.reliability_min:
                eligible = False
                reasons.append("reliability_below_threshold")

        if eligible:
            insufficient_for_all = False
            suitable.append(model)
        if model_obs:
            insufficient_for_all = (
                False if reasons != ["missing_assessment"] else insufficient_for_all
            )

        outcomes.append(
            ModelOutcome(
                model_key=model,
                eligible=eligible,
                quality_met=quality_met,
                observation_count=len(model_obs),
                successful_observations=len(successful),
                failed_observations=len(failed),
                missing_observations=len(missing),
                reliability_rate=reliability,
                median_latency_ms=med_latency,
                estimated_api_cost_usd=api_cost_str,
                local_computational_cost_usd=local_cost_value if local_cost_known else None,
                capability_match=capability_match,
                reasons=tuple(reasons),
            )
        )

    # Determine status
    any_obs = any(obs_by_model.get(m) for m in eligible_models)
    if not any_obs:
        status = LabelStatus.INSUFFICIENT_EVIDENCE
    elif not suitable:
        # distinguish insufficient evidence vs no suitable
        all_insufficient = True
        for outcome in outcomes:
            if "missing_observation" in outcome.reasons and outcome.observation_count == 0:
                continue
            if (
                "missing_assessment" in outcome.reasons
                or "quality_not_met_or_unknown" in outcome.reasons
            ):
                continue
            all_insufficient = False
        status = (
            LabelStatus.INSUFFICIENT_EVIDENCE if all_insufficient else LabelStatus.NO_SUITABLE_MODEL
        )
    else:
        status = LabelStatus.LABELED

    # Pareto/tie selection among suitable
    selected: list[str] = []
    if status == LabelStatus.LABELED:
        candidates = [o for o in outcomes if o.model_key in suitable]

        def dominates(a: ModelOutcome, b: ModelOutcome) -> bool:
            better_or_equal = True
            strictly_better = False
            # lower latency better
            if a.median_latency_ms is not None and b.median_latency_ms is not None:
                if a.median_latency_ms > b.median_latency_ms:
                    better_or_equal = False
                elif a.median_latency_ms < b.median_latency_ms:
                    strictly_better = True
            # lower api cost better, unknown is not better
            if a.estimated_api_cost_usd is not None and b.estimated_api_cost_usd is not None:
                if Decimal(a.estimated_api_cost_usd) > Decimal(b.estimated_api_cost_usd):
                    better_or_equal = False
                elif Decimal(a.estimated_api_cost_usd) < Decimal(b.estimated_api_cost_usd):
                    strictly_better = True
            # higher reliability better
            if a.reliability_rate is not None and b.reliability_rate is not None:
                if a.reliability_rate < b.reliability_rate:
                    better_or_equal = False
                elif a.reliability_rate > b.reliability_rate:
                    strictly_better = True
            return better_or_equal and strictly_better

        for c in candidates:
            if not any(dominates(other, c) for other in candidates if other is not c):
                selected.append(c.model_key)

    label_empirical = empirical and has_real and not has_dev
    if has_real and has_dev:
        # mixed evidence - never empirical
        label_empirical = False
    if not has_real and has_dev:
        label_empirical = False

    rationale = {
        "policy_version": label_policy.version,
        "empirical": label_empirical,
        "evidence_mixed": has_real and has_dev,
        "notes": [
            "Missing monetary cost is not treated as zero.",
            "Local API charges are distinguished from computational cost.",
            "Single observations are not established reliability estimates.",
        ],
    }

    # Sim/mock observations may produce explicitly marked development-only labels, never empirical.
    if not label_empirical and has_dev and not has_real:
        rationale["label_kind"] = "development_only"

    return SuitabilityLabel.build(
        label_id=f"lb-{query_id}-{label_policy.version}",
        query_id=query_id,
        dataset_version=dataset_version,
        label_policy_version=label_policy.version,
        generated_at_utc=datetime.now(UTC),
        eligible_models=tuple(eligible_models),
        observations_used=tuple(o.observation_id for o in eligible_obs),
        assessments_used=tuple(a.assessment_id for a in assessments if a.query_id == query_id),
        model_outcomes=tuple(outcomes),
        suitable_models=tuple(suitable),
        selected_models=tuple(selected),
        label_status=status,
        selection_rationale=rationale,
        split=split,
        empirical=label_empirical,
    )
