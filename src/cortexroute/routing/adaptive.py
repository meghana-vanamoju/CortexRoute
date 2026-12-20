"""Conservative adaptive routing (offline-updatable, safe fallback).

Uses observed execution outcomes (success, latency, cost) as bounded feedback.
When insufficient evidence exists, falls back to multi-objective decision.
No live exploration unless explicitly enabled by caller policy.
"""

from __future__ import annotations

from dataclasses import dataclass

from cortexroute.registry import ModelRegistry
from cortexroute.routing.multi_objective import route_multi_objective
from cortexroute.routing.types import (
    CandidateScore,
    QueryFeatures,
    RoutingDecision,
    RoutingPreference,
    RoutingStrategy,
)


@dataclass(frozen=True)
class ModelOutcomeStats:
    samples: int
    success_rate: float
    avg_latency_ms: float | None
    avg_cost_usd: float | None


def _score(stats: ModelOutcomeStats | None, *, preference: RoutingPreference) -> float:
    if stats is None or stats.samples <= 0:
        return 0.5
    # bounded reward components in [0,1]
    success = max(0.0, min(1.0, stats.success_rate))
    latency = stats.avg_latency_ms
    latency_score = 0.5 if latency is None else 1.0 / (1.0 + (latency / 2000.0))
    cost = stats.avg_cost_usd
    cost_score = 0.5 if cost is None else 1.0 / (1.0 + (cost / 0.01))
    # sample confidence dampening
    confidence = min(1.0, stats.samples / 10.0)
    if preference == RoutingPreference.SPEED:
        raw = 0.55 * success + 0.35 * latency_score + 0.10 * cost_score
    elif preference == RoutingPreference.COST:
        raw = 0.55 * success + 0.10 * latency_score + 0.35 * cost_score
    else:
        raw = 0.60 * success + 0.20 * latency_score + 0.20 * cost_score
    return 0.5 * (1.0 - confidence) + raw * confidence


def route_adaptive(
    features: QueryFeatures,
    registry: ModelRegistry,
    *,
    preference: RoutingPreference = RoutingPreference.BALANCED,
    allowed_models: tuple[str, ...],
    evidence_mode: str = "simulated",
    stats_by_model: dict[str, ModelOutcomeStats] | None = None,
    ml_prediction: str | None = None,
    ml_confidence: float | None = None,
) -> RoutingDecision:
    base = route_multi_objective(
        features,
        registry,
        preference=preference,
        allowed_models=allowed_models,
        evidence_mode=evidence_mode,
        ml_prediction=ml_prediction,
        ml_confidence=ml_confidence,
    )
    stats_by_model = stats_by_model or {}
    rescored: list[CandidateScore] = []
    best: CandidateScore | None = None
    for c in base.candidate_models:
        if not c.eligible:
            rescored.append(c)
            continue
        adaptive = _score(stats_by_model.get(c.model_key), preference=preference)
        objective = c.objective_score if c.objective_score is not None else 0.0
        # conservative blend: keep multi-objective dominant until evidence exists
        stats = stats_by_model.get(c.model_key)
        samples = stats.samples if stats is not None else 0
        weight = min(0.35, samples / 50.0)
        blended = (1.0 - weight) * objective + weight * adaptive
        nc = CandidateScore(**{**c.model_dump(), "objective_score": blended})
        rescored.append(nc)
        if best is None or (nc.objective_score or -1) > (best.objective_score or -1):
            best = nc
    selected = best.model_key if best is not None else None
    explanation = (
        (base.selection_explanation or "")
        + "; adaptive_blend=conservative; live_feedback_used="
        + str(
            any((stats_by_model.get(k) and stats_by_model[k].samples > 0) for k in stats_by_model)
        )
    )
    return RoutingDecision(
        selected_model=selected,
        routing_strategy=RoutingStrategy.ADAPTIVE,
        preference=preference,
        candidate_models=tuple(rescored),
        excluded_candidates=base.excluded_candidates,
        feature_summary=base.feature_summary,
        objective_scores={
            "adaptive_blend": best.objective_score if best else None,
            "base_multi_objective": base.objective_scores.get("multi_objective"),
        },
        prediction_confidence=ml_confidence,
        selection_explanation=explanation,
        evidence_mode=evidence_mode,
        model_and_policy_versions={
            **base.model_and_policy_versions,
            "adaptive_policy": "conservative_bandit_v1",
        },
    )
