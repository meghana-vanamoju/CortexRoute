"""Research harness policy and safety checks (Stage 4A)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from cortexroute.domain import ProviderName
from cortexroute.research.schemas.common import EvidenceMode
from cortexroute.research.schemas.manifest import ExperimentManifest

ALLOWED_MODEL_KEYS: frozenset[str] = frozenset(
    {"ollama/llama3.2:latest", "ollama/phi4-mini:latest", "groq/openai/gpt-oss-20b"}
)


class HarnessPolicyViolation(RuntimeError):
    pass


@dataclass(frozen=True)
class CostAccounting:
    estimated_usd_spent: Decimal
    requests_used: int


def validate_manifest_allowlist(manifest: ExperimentManifest) -> None:
    for model in manifest.allowed_models:
        if model not in ALLOWED_MODEL_KEYS:
            raise HarnessPolicyViolation(f"Model not allowed for Stage 4A: {model}")
    allowed_providers = {ProviderName.OLLAMA, ProviderName.GROQ}
    for p in manifest.allowed_providers:
        if p not in allowed_providers:
            raise HarnessPolicyViolation(f"Provider not allowed for Stage 4A: {p.value}")


def validate_execution_mode_allowed(manifest: ExperimentManifest) -> None:
    if manifest.execution_mode is EvidenceMode.REAL:
        raise HarnessPolicyViolation(
            "Real research execution is disabled at implementation boundary. "
            "Separate authorization and safety review required."
        )


def check_budget_before_request(
    manifest: ExperimentManifest, accounting: CostAccounting, estimated_request_cost_usd: Decimal
) -> None:
    if accounting.requests_used >= manifest.limits.max_requests:
        raise HarnessPolicyViolation("max_requests exhausted")
    limit = Decimal(manifest.limits.max_estimated_cost_usd_aggregate)
    if estimated_request_cost_usd < 0:
        raise HarnessPolicyViolation("estimated_request_cost_usd must be non-negative")
    if accounting.estimated_usd_spent + estimated_request_cost_usd > limit:
        raise HarnessPolicyViolation("aggregate estimated cost budget would be exceeded")


def enforce_input_bounds(text: str, manifest: ExperimentManifest) -> None:
    if len(text) > manifest.limits.max_input_chars:
        raise HarnessPolicyViolation("input exceeds max_input_chars bound")
