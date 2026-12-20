"""Reusable routing engine orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from cortexroute.registry import ModelRegistry, load_model_registry
from cortexroute.routing.adaptive import ModelOutcomeStats, route_adaptive
from cortexroute.routing.features import extract_features
from cortexroute.routing.ml import MLModelInfo, MLRouter
from cortexroute.routing.multi_objective import route_multi_objective
from cortexroute.routing.rule_based import VERIFIED_LIVE_MODELS, route_fixed, route_rule_based
from cortexroute.routing.types import (
    QueryFeatures,
    RoutingDecision,
    RoutingPreference,
    RoutingStrategy,
)


@dataclass
class RoutingComparison:
    query: str
    features: QueryFeatures
    fixed: RoutingDecision | None
    rule_based: RoutingDecision
    ml: RoutingDecision | None
    multi_objective: RoutingDecision
    ml_info: dict[str, Any]


class RoutingEngine:
    _ml_cache: ClassVar[dict[int, tuple[MLRouter, MLModelInfo]]] = {}

    def __init__(self, registry: ModelRegistry | None = None, *, seed: int = 42) -> None:
        self.registry = registry or load_model_registry()
        cached = self._ml_cache.get(seed)
        if cached is None:
            router = MLRouter(seed=seed)
            info = router.train(prefer="logistic_regression")
            self._ml_cache[seed] = (router, info)
            cached = (router, info)
        self.ml_router, self.ml_info = cached

    def extract(self, query: str) -> QueryFeatures:
        return extract_features(query)

    def route(
        self,
        query: str,
        *,
        strategy: RoutingStrategy = RoutingStrategy.MULTI_OBJECTIVE,
        preference: RoutingPreference = RoutingPreference.BALANCED,
        fixed_model: str | None = None,
        allowed_models: tuple[str, ...] = VERIFIED_LIVE_MODELS,
        evidence_mode: str = "simulated",
        adaptive_stats: dict[str, ModelOutcomeStats] | None = None,
    ) -> RoutingDecision:
        features = self.extract(query)
        if strategy == RoutingStrategy.FIXED:
            model = fixed_model or allowed_models[0]
            return route_fixed(
                model, features, self.registry, preference=preference, evidence_mode=evidence_mode
            )
        if strategy == RoutingStrategy.RULE_BASED:
            return route_rule_based(
                features,
                self.registry,
                preference=preference,
                allowed_models=allowed_models,
                evidence_mode=evidence_mode,
            )
        if strategy == RoutingStrategy.ML:
            pred, conf, status = self.ml_router.predict(features)
            if pred is None:
                # fallback to rule-based, expose limitation
                rb = route_rule_based(
                    features,
                    self.registry,
                    preference=preference,
                    allowed_models=allowed_models,
                    evidence_mode=evidence_mode,
                )
                return RoutingDecision(
                    **{
                        **rb.model_dump(),
                        "routing_strategy": RoutingStrategy.ML,
                        "selection_explanation": rb.selection_explanation
                        + f"; ml_fallback={status}; development_only_synthetic_model",
                    }
                )
            # apply constraints via multi-objective/rule checks by limiting to predicted if eligible
            decision = route_multi_objective(
                features,
                self.registry,
                preference=preference,
                allowed_models=allowed_models,
                evidence_mode=evidence_mode,
                ml_prediction=pred,
                ml_confidence=conf,
            )
            return RoutingDecision(
                **{
                    **decision.model_dump(),
                    "routing_strategy": RoutingStrategy.ML,
                    "prediction_confidence": conf,
                    "selection_explanation": decision.selection_explanation
                    + f"; ml_prediction={pred}; development_only_synthetic_model",
                }
            )
        # multi-objective with ML signal if available
        pred, conf, _ = self.ml_router.predict(features)
        if strategy == RoutingStrategy.ADAPTIVE:
            return route_adaptive(
                features,
                self.registry,
                preference=preference,
                allowed_models=allowed_models,
                evidence_mode=evidence_mode,
                stats_by_model=adaptive_stats,
                ml_prediction=pred,
                ml_confidence=conf,
            )
        return route_multi_objective(
            features,
            self.registry,
            preference=preference,
            allowed_models=allowed_models,
            evidence_mode=evidence_mode,
            ml_prediction=pred,
            ml_confidence=conf,
        )

    def compare(
        self, query: str, *, preference: RoutingPreference = RoutingPreference.BALANCED
    ) -> RoutingComparison:
        features = self.extract(query)
        fixed = self.route(
            query,
            strategy=RoutingStrategy.FIXED,
            preference=preference,
            fixed_model=VERIFIED_LIVE_MODELS[0],
        )
        rb = self.route(query, strategy=RoutingStrategy.RULE_BASED, preference=preference)
        ml = self.route(query, strategy=RoutingStrategy.ML, preference=preference)
        mo = self.route(query, strategy=RoutingStrategy.MULTI_OBJECTIVE, preference=preference)
        info = {
            "algorithm": self.ml_info.algorithm,
            "trained": self.ml_info.trained,
            "training_samples": self.ml_info.training_samples,
            "validation_samples": self.ml_info.validation_samples,
            "test_samples": self.ml_info.test_samples,
            "evaluation": self.ml_info.eval_result.__dict__,
            "development_only": self.ml_info.development_only,
            "evidence_mode": self.ml_info.evidence_mode,
        }
        return RoutingComparison(
            query=query,
            features=features,
            fixed=fixed,
            rule_based=rb,
            ml=ml,
            multi_objective=mo,
            ml_info=info,
        )
