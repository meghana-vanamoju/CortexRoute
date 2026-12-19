"""Rule-based routing baseline (Stage 6)."""

from __future__ import annotations

from dataclasses import dataclass

from cortexroute.registry import ModelRegistry
from cortexroute.routing.types import (
    CandidateScore,
    QueryFeatures,
    RoutingDecision,
    RoutingPreference,
    RoutingStrategy,
)

VERIFIED_LOCAL_MODELS: tuple[str, ...] = (
    "ollama/qwen2.5:0.5b",
    "ollama/llama3.2:1b",
    "ollama/qwen2.5:1.5b",
)

VERIFIED_LIVE_MODELS: tuple[str, ...] = (
    *VERIFIED_LOCAL_MODELS,
    "ollama/llama3.2:latest",
    "groq/openai/gpt-oss-20b",
)

# Documented synthetic metrics for simulation/development only - NOT empirical measurements.
SYNTHETIC_METRICS: dict[str, dict[str, float | str | None]] = {
    "ollama/qwen2.5:0.5b": {
        "estimated_latency_ms": 700.0,
        "estimated_cost_usd": "0.000000",
        "availability": "local_verified",
        "reliability_evidence": "stage4b_lightweight_verification",
        "cost_basis": "local_api_charge_not_measured;computational_cost_unknown",
    },
    "ollama/llama3.2:1b": {
        "estimated_latency_ms": 900.0,
        "estimated_cost_usd": "0.000000",
        "availability": "local_verified",
        "reliability_evidence": "stage4b_lightweight_verification",
        "cost_basis": "local_api_charge_not_measured;computational_cost_unknown",
    },
    "ollama/qwen2.5:1.5b": {
        "estimated_latency_ms": 1100.0,
        "estimated_cost_usd": "0.000000",
        "availability": "local_verified",
        "reliability_evidence": "stage4b_lightweight_verification",
        "cost_basis": "local_api_charge_not_measured;computational_cost_unknown",
    },
    "ollama/llama3.2:latest": {
        "estimated_latency_ms": 1200.0,
        "estimated_cost_usd": "0.000000",
        "availability": "local_simulated",
        "reliability_evidence": "limited_stage3_verification",
        "cost_basis": "local_api_charge_not_measured;computational_cost_unknown",
    },
    "groq/openai/gpt-oss-20b": {
        "estimated_latency_ms": 900.0,
        "estimated_cost_usd": "0.000050",
        "availability": "cloud_simulated",
        "reliability_evidence": "limited_stage3_verification",
        "cost_basis": "synthetic_estimate_not_provider_billed",
    },
}


@dataclass(frozen=True)
class RuleResult:
    intent: str
    complexity: str
    explanation: str


def detect_intent(features: QueryFeatures) -> str:
    if features.programming_indicator:
        return "programming_debugging"
    if features.mathematical_indicator:
        return "math_reasoning"
    if features.language_related_indicator:
        return "language_translation"
    if features.reasoning_indicator:
        return "logical_reasoning"
    if features.instruction_complexity_indicator:
        return "instruction_following"
    return "general_knowledge"


def route_rule_based(
    features: QueryFeatures,
    registry: ModelRegistry,
    *,
    preference: RoutingPreference = RoutingPreference.BALANCED,
    allowed_models: tuple[str, ...] = VERIFIED_LIVE_MODELS,
    evidence_mode: str = "simulated",
) -> RoutingDecision:
    intent = detect_intent(features)
    complexity = features.estimated_query_complexity
    candidates: list[CandidateScore] = []
    excluded: list[CandidateScore] = []

    for key in allowed_models:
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

        reasons: list[str] = []
        # capability matching
        caps = model.capabilities
        if not caps.supports_text_generation:
            reasons.append("missing_text_generation")
        if (
            features.context_length > 8000
            and caps.max_context_tokens
            and features.context_length > caps.max_context_tokens
        ):
            reasons.append("context_window_exceeded")

        # availability/evidence policy
        is_verified_live = key in VERIFIED_LIVE_MODELS
        availability = (
            "verified_live_option" if is_verified_live else "simulated_only_not_verified_live"
        )
        if not is_verified_live and evidence_mode != "simulated":
            reasons.append("not_verified_live_option")

        metrics = SYNTHETIC_METRICS.get(key, {})
        est_latency = metrics.get("estimated_latency_ms")
        est_cost = metrics.get("estimated_cost_usd")
        reliability = metrics.get("reliability_evidence", "unknown")

        eligible = len(reasons) == 0
        c = CandidateScore(
            model_key=key,
            eligible=eligible,
            excluded_reasons=tuple(reasons),
            estimated_latency_ms=float(est_latency)
            if isinstance(est_latency, (int, float))
            else None,
            estimated_cost_usd=str(est_cost) if est_cost is not None else None,
            availability=availability,
            reliability_evidence=str(reliability),
            evidence_mode=evidence_mode,
        )
        candidates.append(c)
        if not eligible:
            excluded.append(c)

    eligible_candidates = [c for c in candidates if c.eligible]
    selected = None
    explanation_parts = [
        f"intent={intent}",
        f"complexity={complexity}",
        f"preference={preference.value}",
        "evidence=synthetic_simulation_metrics_not_empirical",
    ]

    if eligible_candidates:
        # Simple interpretable rule: prefer groq for code/math/reasoning;
        # prefer ollama for simple/local-cost; else use preference.
        def rule_rank(c: CandidateScore) -> tuple[int, float, float]:
            key = c.model_key
            # base
            score = 0
            if (
                intent in {"programming_debugging", "math_reasoning", "logical_reasoning"}
                and key == "groq/openai/gpt-oss-20b"
            ):
                score -= 2
            if (
                intent in {"general_knowledge", "instruction_following"}
                and complexity == "simple"
                and key == "ollama/llama3.2:latest"
            ):
                score -= 1
            if preference == RoutingPreference.SPEED and key == "groq/openai/gpt-oss-20b":
                score -= 1
            if preference == RoutingPreference.COST and key == "ollama/llama3.2:latest":
                score -= 1
            latency = c.estimated_latency_ms if c.estimated_latency_ms is not None else 999999.0
            cost = float(c.estimated_cost_usd) if c.estimated_cost_usd is not None else 999999.0
            return (score, latency, cost)

        eligible_candidates.sort(key=rule_rank)
        selected = eligible_candidates[0].model_key
        explanation_parts.append(f"selected={selected}")
        explanation_parts.append("no_model_assumed_universally_superior")
    else:
        explanation_parts.append("no_eligible_model")

    return RoutingDecision(
        selected_model=selected,
        routing_strategy=RoutingStrategy.RULE_BASED,
        preference=preference,
        candidate_models=tuple(candidates),
        excluded_candidates=tuple(excluded),
        feature_summary=features.model_dump(),
        objective_scores={"rule_rank_selected": 1.0 if selected else None},
        prediction_confidence=None,
        selection_explanation="; ".join(explanation_parts),
        evidence_mode=evidence_mode,
        model_and_policy_versions={
            "feature_version": features.feature_version,
            "routing_policy": "rule-based-v1",
            "registry_version": registry.registry_version,
        },
    )


def route_fixed(
    model_key: str,
    features: QueryFeatures,
    registry: ModelRegistry,
    *,
    preference: RoutingPreference = RoutingPreference.BALANCED,
    evidence_mode: str = "simulated",
) -> RoutingDecision:
    allowed = (model_key,)
    decision = route_rule_based(
        features,
        registry,
        preference=preference,
        allowed_models=allowed,
        evidence_mode=evidence_mode,
    )
    return RoutingDecision(
        **{
            **decision.model_dump(),
            "routing_strategy": RoutingStrategy.FIXED,
            "selection_explanation": f"fixed_model={model_key}; " + decision.selection_explanation,
        }
    )
