"""Typed routing contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoutingStrategy(StrEnum):
    FIXED = "fixed"
    RULE_BASED = "rule_based"
    ML = "ml"
    MULTI_OBJECTIVE = "multi_objective"
    ADAPTIVE = "adaptive"


class RoutingPreference(StrEnum):
    SPEED = "speed_optimized"
    COST = "cost_optimized"
    BALANCED = "balanced"


class QueryFeatures(_Frozen):
    feature_version: str = "v1"
    character_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    sentence_count: int = Field(ge=0)
    average_word_length: float = Field(ge=0)
    question_indicator: bool
    mathematical_indicator: bool
    programming_indicator: bool
    reasoning_indicator: bool
    instruction_complexity_indicator: bool
    language_related_indicator: bool
    context_length: int = Field(ge=0)
    estimated_query_complexity: str  # simple|moderate|complex

    def ordered_vector(self) -> list[float]:
        # Stable order/version - used by ML pipeline
        complexity_map = {"simple": 0.0, "moderate": 1.0, "complex": 2.0}
        return [
            float(self.character_count),
            float(self.word_count),
            float(self.sentence_count),
            float(self.average_word_length),
            1.0 if self.question_indicator else 0.0,
            1.0 if self.mathematical_indicator else 0.0,
            1.0 if self.programming_indicator else 0.0,
            1.0 if self.reasoning_indicator else 0.0,
            1.0 if self.instruction_complexity_indicator else 0.0,
            1.0 if self.language_related_indicator else 0.0,
            float(self.context_length),
            complexity_map[self.estimated_query_complexity],
        ]


FEATURE_ORDER: tuple[str, ...] = (
    "character_count",
    "word_count",
    "sentence_count",
    "average_word_length",
    "question_indicator",
    "mathematical_indicator",
    "programming_indicator",
    "reasoning_indicator",
    "instruction_complexity_indicator",
    "language_related_indicator",
    "context_length",
    "estimated_query_complexity",
)
FEATURE_VERSION = "v1"


class CandidateScore(_Frozen):
    model_key: str
    eligible: bool
    excluded_reasons: tuple[str, ...] = ()
    predicted_suitability: float | None = None
    estimated_latency_ms: float | None = None
    estimated_cost_usd: str | None = None
    availability: str = "unknown"
    reliability_evidence: str = "unknown"
    objective_score: float | None = None
    evidence_mode: str = "simulated"


class RoutingDecision(_Frozen):
    selected_model: str | None
    routing_strategy: RoutingStrategy
    preference: RoutingPreference
    candidate_models: tuple[CandidateScore, ...]
    excluded_candidates: tuple[CandidateScore, ...]
    feature_summary: dict[str, Any]
    objective_scores: dict[str, float | None]
    prediction_confidence: float | None = None
    selection_explanation: str
    evidence_mode: str
    model_and_policy_versions: dict[str, str]
