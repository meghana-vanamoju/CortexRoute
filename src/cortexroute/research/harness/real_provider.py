"""Closed provider selection for controlled empirical execution.

No arbitrary executable adapter injection, no arbitrary URLs, no unsupported endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

from cortexroute.domain import ProviderName
from cortexroute.research.harness.readiness import (
    DEFERRED_REAL_MODELS,
    INITIAL_REAL_ARCHITECTURE_ALLOWLIST,
    OLLAMA_LLAMA32_ENDPOINT,
    OLLAMA_LLAMA32_MODEL_KEY,
    ReadinessClass,
    assess_provider_readiness,
)
from cortexroute.research.harness.real_authorization import RealProviderModelPin


class RealProviderSelectionError(ValueError):
    pass


@dataclass(frozen=True)
class AllowedRealProvider:
    provider: ProviderName
    model_key: str
    provider_model_id: str
    allowed_endpoint: str


OLLAMA_QWEN3_8B_MODEL_KEY = "ollama/qwen3:8b"
OLLAMA_QWEN25_05B_MODEL_KEY = "ollama/qwen2.5:0.5b"
OLLAMA_LLAMA32_1B_MODEL_KEY = "ollama/llama3.2:1b"
OLLAMA_QWEN25_15B_MODEL_KEY = "ollama/qwen2.5:1.5b"
GROQ_GPT_OSS_20B_MODEL_KEY = "groq/openai/gpt-oss-20b"
GROQ_GPT_OSS_20B_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

ALLOWED_REAL_PROVIDERS: dict[str, AllowedRealProvider] = {
    OLLAMA_LLAMA32_MODEL_KEY: AllowedRealProvider(
        provider=ProviderName.OLLAMA,
        model_key=OLLAMA_LLAMA32_MODEL_KEY,
        provider_model_id="llama3.2:latest",
        allowed_endpoint=OLLAMA_LLAMA32_ENDPOINT,
    ),
    OLLAMA_QWEN3_8B_MODEL_KEY: AllowedRealProvider(
        provider=ProviderName.OLLAMA,
        model_key=OLLAMA_QWEN3_8B_MODEL_KEY,
        provider_model_id="qwen3:8b",
        allowed_endpoint=OLLAMA_LLAMA32_ENDPOINT,
    ),
    OLLAMA_QWEN25_05B_MODEL_KEY: AllowedRealProvider(
        provider=ProviderName.OLLAMA,
        model_key=OLLAMA_QWEN25_05B_MODEL_KEY,
        provider_model_id="qwen2.5:0.5b",
        allowed_endpoint=OLLAMA_LLAMA32_ENDPOINT,
    ),
    OLLAMA_LLAMA32_1B_MODEL_KEY: AllowedRealProvider(
        provider=ProviderName.OLLAMA,
        model_key=OLLAMA_LLAMA32_1B_MODEL_KEY,
        provider_model_id="llama3.2:1b",
        allowed_endpoint=OLLAMA_LLAMA32_ENDPOINT,
    ),
    OLLAMA_QWEN25_15B_MODEL_KEY: AllowedRealProvider(
        provider=ProviderName.OLLAMA,
        model_key=OLLAMA_QWEN25_15B_MODEL_KEY,
        provider_model_id="qwen2.5:1.5b",
        allowed_endpoint=OLLAMA_LLAMA32_ENDPOINT,
    ),
    GROQ_GPT_OSS_20B_MODEL_KEY: AllowedRealProvider(
        provider=ProviderName.GROQ,
        model_key=GROQ_GPT_OSS_20B_MODEL_KEY,
        provider_model_id="openai/gpt-oss-20b",
        allowed_endpoint=GROQ_GPT_OSS_20B_ENDPOINT,
    ),
}


def validate_real_provider_pin(pin: RealProviderModelPin) -> AllowedRealProvider:
    assessment = assess_provider_readiness(provider=pin.provider, model_key=pin.model_key)
    if pin.model_key in DEFERRED_REAL_MODELS and pin.model_key != GROQ_GPT_OSS_20B_MODEL_KEY:
        raise RealProviderSelectionError(
            f"Deferred/blocked model: {pin.model_key} ({assessment.readiness.value})"
        )
    if (
        pin.model_key not in INITIAL_REAL_ARCHITECTURE_ALLOWLIST
        and pin.model_key != GROQ_GPT_OSS_20B_MODEL_KEY
    ):
        raise RealProviderSelectionError(
            f"Model not in initial real architecture allowlist: {pin.model_key}"
        )
    allowed = ALLOWED_REAL_PROVIDERS.get(pin.model_key)
    if allowed is None:
        raise RealProviderSelectionError(f"Unsupported provider/model: {pin.model_key}")
    if pin.provider != allowed.provider:
        raise RealProviderSelectionError("Provider mismatch")
    if pin.provider_model_id != allowed.provider_model_id:
        raise RealProviderSelectionError("Provider model id mismatch")
    if pin.endpoint != allowed.allowed_endpoint:
        raise RealProviderSelectionError("Endpoint not allowed")
    if not pin.model_digest or not pin.model_digest.strip():
        raise RealProviderSelectionError("Missing model digest")
    if assessment.readiness in {
        ReadinessClass.HARDWARE_RESOURCE_DEFERRED,
        ReadinessClass.PROVIDER_AVAILABILITY_DEFERRED,
    }:
        raise RealProviderSelectionError(
            f"Provider/model not dispatch-eligible: {assessment.reason}"
        )
    # Groq is a closed pinned provider but default-dispatch ineligible.
    # Runner requires explicit real dispatch + financial_bounds_applicable authorization.
    if pin.model_key == GROQ_GPT_OSS_20B_MODEL_KEY:
        if assessment.readiness not in {
            ReadinessClass.FINANCIAL_BOUND_UNRESOLVED,
            ReadinessClass.OFFLINE_IMPLEMENTATION_READY,
        }:
            raise RealProviderSelectionError(
                f"Provider/model not dispatch-eligible: {assessment.reason}"
            )
        return allowed
    if assessment.readiness == ReadinessClass.FINANCIAL_BOUND_UNRESOLVED:
        raise RealProviderSelectionError(
            f"Provider/model not dispatch-eligible: {assessment.reason}"
        )
    # Offline implementation ready allowed for architecture testing only; not operationally eligible
    # separate authorization/prerequisites required; normal runtime dispatch hard-disabled.
    return allowed
