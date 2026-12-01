"""Multi-objective routing policy (Stage 8)."""

from __future__ import annotations

from cortexroute.registry import ModelRegistry
from cortexroute.routing.rule_based import SYNTHETIC_METRICS, VERIFIED_LIVE_MODELS, detect_intent
from cortexroute.routing.types import (
    CandidateScore,
    QueryFeatures,
    RoutingDecision,
    RoutingPreference,
    RoutingStrategy,
)


def _safe_float_cost(v: str | None) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return None


def route_multi_objective(
    features: QueryFeatures,
    registry: ModelRegistry,
    *,
    preference: RoutingPreference = RoutingPreference.BALANCED,
    allowed_models: tuple[str, ...] = VERIFIED_LIVE_MODELS,
    evidence_mode: str = "simulated",
    ml_prediction: str | None = None,
    ml_confidence: float | None = None,
) -> RoutingDecision:
    intent = detect_intent(features)
    candidates: list[CandidateScore] = []
    excluded: list[CandidateScore] = []

    for key in allowed_models:
        reasons: list[str] = []
        try:
            model = registry.get_model(key)
        except Exception:  # noqa: BLE001
            c = CandidateScore(
                model_key=key,
                eligible=False,
                excluded_reasons=("unknown_model",),
                evidence_mode=evidence_mode,
            )
            candidates.append(c)
            excluded.append(c)
            continue

        caps = model.capabilities
        if not caps.supports_text_generation:
            reasons.append("missing_text_generation_capability")
        if (
            caps.max_context_tokens is not None
            and features.context_length > caps.max_context_tokens
        ):
            reasons.append("context_window_exceeded")
        if not caps.supports_temperature:
            # not a hard exclusion, just note? keep simple
            pass

        is_verified_live = key in VERIFIED_LIVE_MODELS
        availability = (
            "verified_live_option" if is_verified_live else "simulated_only_not_verified_live"
        )
        if not is_verified_live and evidence_mode != "simulated":
            reasons.append("not_verified_live_option")

        metrics = SYNTHETIC_METRICS.get(key, {})
        lat_raw = metrics.get("estimated_latency_ms")
        latency = float(lat_raw) if isinstance(lat_raw, (int, float)) else None
        cost_raw = metrics.get("estimated_cost_usd")
        cost_str = str(cost_raw) if cost_raw is not None else None
        cost = _safe_float_cost(cost_str)
        reliability = str(metrics.get("reliability_evidence", "unknown"))

        suitability = 0.5
        if ml_prediction == key and ml_confidence is not None:
            suitability = 0.5 + 0.5 * float(ml_confidence)
        elif ml_prediction == key:
            suitability = 0.7
        # rule hints
        if (
            intent in {"programming_debugging", "math_reasoning", "logical_reasoning"}
            and key == "groq/openai/gpt-oss-20b"
        ):
            suitability += 0.1
        if (
            intent in {"general_knowledge", "instruction_following"}
            and features.estimated_query_complexity == "simple"
            and key == "ollama/llama3.2:latest"
        ):
            suitability += 0.05
        suitability = max(0.0, min(1.0, suitability))

        eligible = len(reasons) == 0
        c = CandidateScore(
            model_key=key,
            eligible=eligible,
            excluded_reasons=tuple(reasons),
            predicted_suitability=suitability if eligible else None,
            estimated_latency_ms=latency,
            estimated_cost_usd=cost_str,
            availability=availability,
            reliability_evidence=reliability,
            evidence_mode=evidence_mode,
        )
        candidates.append(c)
        if not eligible:
            excluded.append(c)

    eligible_c = [c for c in candidates if c.eligible]

    # Normalize scores; unknowns handled explicitly (not treated as zero)
    def norm_latency(c: CandidateScore) -> float | None:
        if c.estimated_latency_ms is None:
            return None
        vals: list[float] = [
            x.estimated_latency_ms for x in eligible_c if x.estimated_latency_ms is not None
        ]
        if not vals:
            return None
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return 1.0
        return 1.0 - (c.estimated_latency_ms - lo) / (hi - lo)

    def norm_cost(c: CandidateScore) -> float | None:
        v = _safe_float_cost(c.estimated_cost_usd)
        if v is None:
            return None
        vals_c: list[float] = [
            v for v in (_safe_float_cost(x.estimated_cost_usd) for x in eligible_c) if v is not None
        ]
        if not vals_c:
            return None
        lo, hi = min(vals_c), max(vals_c)
        if hi == lo:
            return 1.0
        return 1.0 - (v - lo) / (hi - lo)

    weights = {
        RoutingPreference.SPEED: (0.2, 0.6, 0.2),
        RoutingPreference.COST: (0.2, 0.2, 0.6),
        RoutingPreference.BALANCED: (0.4, 0.3, 0.3),
    }[preference]

    best = None
    best_score = -1.0
    obj_scores: dict[str, float | None] = {}
    for c in eligible_c:
        suit = c.predicted_suitability if c.predicted_suitability is not None else 0.0
        lat = norm_latency(c)
        cost = norm_cost(c)
        # unknowns: penalize mildly, do not treat as zero benefit
        lat_s = lat if lat is not None else 0.5
        cost_s = cost if cost is not None else 0.5
        score = weights[0] * suit + weights[1] * lat_s + weights[2] * cost_s
        obj_scores[c.model_key] = score
        # attach objective score in explanation via candidates later? keep simple
        if score > best_score:
            best_score = score
            best = c

    selected = best.model_key if best else None
    explanation = (
        f"intent={intent}; complexity={features.estimated_query_complexity}; "
        f"preference={preference.value}; selected={selected or 'none'}; "
        "unknowns_not_treated_as_zero=true; "
        f"evidence_mode={evidence_mode}; synthetic_metrics_not_empirical"
    )

    # rebuild candidates with objective scores
    final_candidates = []
    for c in candidates:
        oscore = obj_scores.get(c.model_key)
        final_candidates.append(CandidateScore(**{**c.model_dump(), "objective_score": oscore}))

    return RoutingDecision(
        selected_model=selected,
        routing_strategy=RoutingStrategy.MULTI_OBJECTIVE,
        preference=preference,
        candidate_models=tuple(final_candidates),
        excluded_candidates=tuple(c for c in final_candidates if not c.eligible),
        feature_summary=features.model_dump(),
        objective_scores=obj_scores,
        prediction_confidence=ml_confidence,
        selection_explanation=explanation,
        evidence_mode=evidence_mode,
        model_and_policy_versions={
            "feature_version": features.feature_version,
            "routing_policy": "multi-objective-v1",
            "registry_version": registry.registry_version,
        },
    )
