"""Versioned labeling policy."""

from __future__ import annotations

from cortexroute.research.schemas.common import ResearchStrictModel, check_identifier


class LabelPolicy(ResearchStrictModel):
    policy_id: str
    version: str
    minimum_quality_score: float = 0.6
    require_quality_met: bool = True
    max_latency_ms: float | None = None
    max_estimated_api_cost_usd: float | None = None
    reliability_min: float | None = None
    reliability_min_denominator: int = 2
    prefer_lower_latency: bool = True
    prefer_lower_cost: bool = True
    allow_dev_only_labels: bool = True

    def model_post_init(self, __context: object) -> None:
        check_identifier(self.policy_id, "policy_id")
        check_identifier(self.version, "version")
        if not 0 <= self.minimum_quality_score <= 1:
            raise ValueError("minimum_quality_score must be 0-1")
        if self.reliability_min is not None and not 0 <= self.reliability_min <= 1:
            raise ValueError("reliability_min must be 0-1")
        if self.reliability_min_denominator < 1:
            raise ValueError("reliability_min_denominator must be >=1")
