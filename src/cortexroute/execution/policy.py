"""Internal request, policy, and output gates for simulation-only execution.

The gates never claim an exact input-token count. When a token ceiling is
configured, the check uses a conservative character-count ceiling instead: a
character count is an upper bound for ordinary tokenization, not a tokenizer
measurement. No provider payloads, prompts, or computed content hashes leave
these functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from cortexroute.config.settings import Settings
from cortexroute.domain import (
    CostEstimate,
    EvidenceSource,
    ExecutionRequest,
    MessageRole,
    ModelSpec,
    NormalizedResponse,
    PolicyRejectionError,
    ProviderName,
)


class CostLimitViolation(ValueError):
    """A synthetic cost exceeded a non-production budget ceiling."""


@dataclass(frozen=True, slots=True)
class RequestPolicy:
    """Derived, value-free limits for one invocation."""

    output_limit: int
    input_character_bound: int


def validate_request_policy(
    request: ExecutionRequest, model: ModelSpec, settings: Settings
) -> RequestPolicy:
    """Validate request shape, capabilities, and configured ceilings."""

    if settings.execution_mode != "simulation":
        raise PolicyRejectionError.single("execution_mode", "unsupported")
    if request.evidence_source is not EvidenceSource.SIMULATED:
        raise PolicyRejectionError.single("evidence_source", "not_simulated")
    if model.provider is not ProviderName.SIMULATION:
        raise PolicyRejectionError.single("provider", "live_execution_disabled")

    capabilities = model.capabilities
    if not capabilities.supports_text_generation:
        raise PolicyRejectionError.single("capability", "text_generation_unsupported")
    if (
        any(message.role is MessageRole.SYSTEM for message in request.messages)
        and not capabilities.supports_system_messages
    ):
        raise PolicyRejectionError.single("capability", "system_messages_unsupported")
    if request.temperature != 0.0 and not capabilities.supports_temperature:
        raise PolicyRejectionError.single("capability", "temperature_unsupported")
    if request.max_output_tokens != 512 and not capabilities.supports_max_output_tokens:
        raise PolicyRejectionError.single("capability", "output_limit_unsupported")

    output_limit = request.max_output_tokens
    if settings.max_output_tokens is not None and output_limit > settings.max_output_tokens:
        raise PolicyRejectionError.single("max_output_tokens", "ceiling_exceeded")
    if capabilities.max_output_tokens is not None and output_limit > capabilities.max_output_tokens:
        raise PolicyRejectionError.single("max_output_tokens", "capability_exceeded")

    # This is a conservative upper bound, not an exact or estimated token count.
    input_character_bound = sum(len(message.content) for message in request.messages)
    if settings.max_input_tokens is not None and input_character_bound > settings.max_input_tokens:
        raise PolicyRejectionError.single("max_input_tokens", "ceiling_exceeded")

    return RequestPolicy(output_limit=output_limit, input_character_bound=input_character_bound)


def validate_response_policy(
    response: NormalizedResponse,
    request: ExecutionRequest,
    model: ModelSpec,
    settings: Settings,
    policy: RequestPolicy,
) -> None:
    """Validate a normalized simulation response without reading raw payloads."""

    if response.identity.provider is not model.provider:
        raise PolicyRejectionError.single("response_provider", "mismatch")
    if response.identity.requested_model_id != model.provider_model_id:
        raise PolicyRejectionError.single("requested_model_id", "mismatch")
    if response.evidence_source is not EvidenceSource.SIMULATED:
        raise PolicyRejectionError.single("evidence_source", "not_simulated")
    if (
        response.timing.provider_reported_total_ms is not None
        or response.timing.provider_reported_load_ms is not None
        or response.timing.provider_reported_eval_ms is not None
    ):
        raise PolicyRejectionError.single("timing", "provider_reported_in_simulation")
    if response.routing_metadata is not None:
        raise PolicyRejectionError.single("routing_metadata", "not_simulated")

    output_tokens = response.usage.output_tokens
    if output_tokens is not None and output_tokens > policy.output_limit:
        raise PolicyRejectionError.single("output_tokens", "ceiling_exceeded")

    cost = response.synthetic_cost
    if cost is not None:
        _validate_synthetic_cost(cost)
        if settings.enable_cost_enforcement:
            ceiling = Decimal(str(settings.per_request_cost_limit_usd))
            if ceiling > 0 and cost.amount > ceiling:
                raise CostLimitViolation("synthetic cost ceiling exceeded")


def _validate_synthetic_cost(cost: CostEstimate) -> None:
    if cost.source != "synthetic" or cost.currency != "USD":
        raise PolicyRejectionError.single("synthetic_cost", "not_simulated")
    if "simulation" not in cost.basis:
        raise PolicyRejectionError.single("synthetic_cost", "basis_not_labelled")


__all__ = [
    "CostLimitViolation",
    "RequestPolicy",
    "validate_request_policy",
    "validate_response_policy",
]
