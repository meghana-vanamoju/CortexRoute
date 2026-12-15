"""Provider readiness and eligibility classifications for controlled empirical execution.

No historical smoke test independently establishes real-execution eligibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from cortexroute.domain import ProviderName


class ReadinessClass(StrEnum):
    VERIFIED_CANDIDATE = "verified_candidate"
    OFFLINE_IMPLEMENTATION_READY = "offline_implementation_ready"
    OPERATIONAL_PREREQUISITES_UNRESOLVED = "operational_prerequisites_unresolved"
    FINANCIAL_BOUND_UNRESOLVED = "financial_bound_unresolved"
    HARDWARE_RESOURCE_DEFERRED = "hardware_resource_deferred"
    PROVIDER_AVAILABILITY_DEFERRED = "provider_availability_deferred"
    ELIGIBLE_FOR_SEPARATELY_AUTHORIZED_EXECUTION = "eligible_for_separately_authorized_execution"


@dataclass(frozen=True)
class ProviderReadinessAssessment:
    provider: ProviderName
    model_key: str
    readiness: ReadinessClass
    dispatch_allowed: bool
    reason: str
    blockers: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dispatch_allowed and self.readiness != (
            ReadinessClass.ELIGIBLE_FOR_SEPARATELY_AUTHORIZED_EXECUTION
        ):
            raise ValueError(
                "dispatch_allowed requires ELIGIBLE_FOR_SEPARATELY_AUTHORIZED_EXECUTION"
            )


# Initial offline-tested architecture candidate only. No operational eligibility.
OLLAMA_LLAMA32_MODEL_KEY = "ollama/llama3.2:latest"
OLLAMA_LLAMA32_ENDPOINT = "http://127.0.0.1:11434"
OLLAMA_LLAMA32_PROVIDER = ProviderName.OLLAMA

OLLAMA_QWEN3_8B_MODEL_KEY = "ollama/qwen3:8b"

# Lightweight cohort (owner-authorized 2026-12-15 scope revision).
OLLAMA_QWEN25_05B_MODEL_KEY = "ollama/qwen2.5:0.5b"
OLLAMA_LLAMA32_1B_MODEL_KEY = "ollama/llama3.2:1b"
OLLAMA_QWEN25_15B_MODEL_KEY = "ollama/qwen2.5:1.5b"
LIGHTWEIGHT_COHORT_MODELS: frozenset[str] = frozenset(
    {OLLAMA_QWEN25_05B_MODEL_KEY, OLLAMA_LLAMA32_1B_MODEL_KEY, OLLAMA_QWEN25_15B_MODEL_KEY}
)

INITIAL_REAL_ARCHITECTURE_ALLOWLIST: frozenset[str] = frozenset(
    {
        OLLAMA_LLAMA32_MODEL_KEY,
        OLLAMA_QWEN3_8B_MODEL_KEY,
        OLLAMA_QWEN25_05B_MODEL_KEY,
        OLLAMA_LLAMA32_1B_MODEL_KEY,
        OLLAMA_QWEN25_15B_MODEL_KEY,
    }
)
GROQ_GPT_OSS_20B_MODEL_KEY = "groq/openai/gpt-oss-20b"

DEFERRED_REAL_MODELS: frozenset[str] = frozenset(
    {
        "gemini/gemini-3.5-flash-lite",
        "openrouter/google/gemma-4-26b-a4b-it:free",
    }
)


def assess_provider_readiness(
    *, provider: ProviderName, model_key: str
) -> ProviderReadinessAssessment:
    """Assess readiness. Never grants eligibility from historical smoke tests alone."""
    if model_key in DEFERRED_REAL_MODELS:
        if model_key == "openrouter/google/gemma-4-26b-a4b-it:free":
            return ProviderReadinessAssessment(
                provider=provider,
                model_key=model_key,
                readiness=ReadinessClass.PROVIDER_AVAILABILITY_DEFERRED,
                dispatch_allowed=False,
                reason="OpenRouter Gemma free deferred due to availability/rate-limit constraints.",
                blockers=("provider_availability_deferred",),
            )
        if model_key == "gemini/gemini-3.5-flash-lite":
            return ProviderReadinessAssessment(
                provider=provider,
                model_key=model_key,
                readiness=ReadinessClass.FINANCIAL_BOUND_UNRESOLVED,
                dispatch_allowed=False,
                reason="Gemini Flash Lite deferred: unresolved output/thinking-token financial bound.",  # noqa: E501
                blockers=("gemini_financial_bound_unresolved",),
            )
        return ProviderReadinessAssessment(
            provider=provider,
            model_key=model_key,
            readiness=ReadinessClass.OPERATIONAL_PREREQUISITES_UNRESOLVED,
            dispatch_allowed=False,
            reason="Deferred model.",
            blockers=("deferred",),
        )

    if model_key == "ollama/qwen3:8b" and provider is ProviderName.OLLAMA:
        return ProviderReadinessAssessment(
            provider=provider,
            model_key=model_key,
            readiness=ReadinessClass.OFFLINE_IMPLEMENTATION_READY,
            dispatch_allowed=False,
            reason=(
                "Ollama Qwen3 8B is locally installed but resource-tight (CPU-only, 8B Q4_K_M). "
                "Controlled execution support is engineering-only: separately authorized "
                "sequential verification required (min 8192 MiB available RAM, bounded "
                "context/output, keep_alive=0, no parallel model load, explicit think policy). "
                "No inference verified."
            ),
            blockers=(
                "hardware_resource_constraints_require_authorized_verification",
                "separate_owner_authorization_required",
                "thinking_mode_policy_required",
                "operational_verification_unproven",
            ),
        )

    if model_key == GROQ_GPT_OSS_20B_MODEL_KEY and provider is ProviderName.GROQ:
        return ProviderReadinessAssessment(
            provider=provider,
            model_key=model_key,
            readiness=ReadinessClass.FINANCIAL_BOUND_UNRESOLVED,
            dispatch_allowed=False,
            reason=(
                "Groq gpt-oss-20b has documented token pricing and max-output controls for a "
                "conservative engineering cost estimate, but not a provider-enforced "
                "per-request cap (monthly spend limit is org-wide and delayed). Default "
                "remains fail-closed; dispatch requires explicit owner authorization with "
                "financial_bounds_applicable=true, strict ceilings, bounded max_output_tokens, "
                "and verified credentials."
            ),
            blockers=(
                "groq_cost_bound_unresolved",
                "separate_owner_authorization_required",
                "financial_bounds_authorization_required",
                "credentials_unverified",
            ),
        )

    if model_key == OLLAMA_LLAMA32_MODEL_KEY and provider is ProviderName.OLLAMA:
        return ProviderReadinessAssessment(
            provider=provider,
            model_key=model_key,
            readiness=ReadinessClass.OFFLINE_IMPLEMENTATION_READY,
            dispatch_allowed=False,
            reason=(
                "Ollama Llama 3.2 (3B) architecture is offline-implementation ready only; "
                "deferred in lightweight-cohort scope (resource pressure). No dispatch unless "
                "separately re-authorized."
            ),
            blockers=(
                "operational_prerequisites_unresolved",
                "separate_owner_authorization_required",
                "private_evidence_root_unapproved",
                "local_integrity_trust_unaccepted",
            ),
        )

    if model_key in LIGHTWEIGHT_COHORT_MODELS and provider is ProviderName.OLLAMA:
        return ProviderReadinessAssessment(
            provider=provider,
            model_key=model_key,
            readiness=ReadinessClass.OFFLINE_IMPLEMENTATION_READY,
            dispatch_allowed=False,
            reason=(
                f"{model_key} is in owner-authorized lightweight cohort (2026-12-15). "
                "Offline-implementation ready; real dispatch requires validated "
                "manifest/binding/auth, resource gates, and explicit controlled-run "
                "dispatch. Sequential only."
            ),
            blockers=(
                "operational_prerequisites_unresolved",
                "separate_owner_authorization_required",
                "private_evidence_root_unapproved",
                "local_integrity_trust_unaccepted",
            ),
        )

    return ProviderReadinessAssessment(
        provider=provider,
        model_key=model_key,
        readiness=ReadinessClass.OPERATIONAL_PREREQUISITES_UNRESOLVED,
        dispatch_allowed=False,
        reason="Unknown or unsupported provider/model for real empirical execution.",
        blockers=("unsupported_provider_model",),
    )
