# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
"""Stage 4B.5 lightweight cohort wiring tests (owner scope revision 2026-12-15).

Offline only. No inference, no network, no dispatch.
"""

from __future__ import annotations

import pytest

from cortexroute.domain import ProviderName
from cortexroute.registry import load_model_registry
from cortexroute.research.harness.preflight import INITIAL_RESEARCH_ALLOWLIST
from cortexroute.research.harness.readiness import (
    LIGHTWEIGHT_COHORT_MODELS,
    ReadinessClass,
    assess_provider_readiness,
)
from cortexroute.research.harness.real_authorization import RealProviderModelPin
from cortexroute.research.harness.real_provider import (
    RealProviderSelectionError,
    validate_real_provider_pin,
)
from cortexroute.research.harness.real_runner import _MODEL_EXECUTION_CAPS

_DIGESTS = {
    "ollama/qwen2.5:0.5b": (
        "sha256:a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67"
    ),
    "ollama/llama3.2:1b": (
        "sha256:baf6a787fdffd633537aa2eb51cfd54cb93ff08e28040095462bb63daf552878"
    ),
    "ollama/qwen2.5:1.5b": (
        "sha256:65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b"
    ),
}


@pytest.mark.parametrize("model_key", sorted(LIGHTWEIGHT_COHORT_MODELS))
def test_lightweight_readiness(model_key: str) -> None:
    assert model_key in INITIAL_RESEARCH_ALLOWLIST
    assessment = assess_provider_readiness(provider=ProviderName.OLLAMA, model_key=model_key)
    assert assessment.readiness == ReadinessClass.OFFLINE_IMPLEMENTATION_READY
    assert assessment.dispatch_allowed is False
    assert model_key in _MODEL_EXECUTION_CAPS
    caps = _MODEL_EXECUTION_CAPS[model_key]
    assert caps.max_context_tokens <= 2048
    assert caps.max_output_tokens <= 256
    assert caps.min_available_ram_bytes >= 4 * 1024**3
    assert caps.max_swap_growth_bytes <= 512 * 1024**2
    assert caps.keep_alive == 0


@pytest.mark.parametrize("model_key", sorted(LIGHTWEIGHT_COHORT_MODELS))
def test_lightweight_provider_pin_validation(model_key: str) -> None:
    provider_model_id = model_key.split("/", 1)[1]
    pin = RealProviderModelPin(
        provider=ProviderName.OLLAMA,
        model_key=model_key,
        provider_model_id=provider_model_id,
        endpoint="http://127.0.0.1:11434",
        model_digest=_DIGESTS[model_key],
    )
    allowed = validate_real_provider_pin(pin)
    assert allowed.model_key == model_key
    assert allowed.provider_model_id == provider_model_id

    bad = RealProviderModelPin(
        provider=ProviderName.OLLAMA,
        model_key=model_key,
        provider_model_id="wrong-model",
        endpoint="http://127.0.0.1:11434",
        model_digest=_DIGESTS[model_key],
    )
    with pytest.raises(RealProviderSelectionError):
        validate_real_provider_pin(bad)


def test_lightweight_models_in_packaged_registry() -> None:
    registry = load_model_registry()
    by_key = {m.model_key: m for m in registry.models}
    for model_key in sorted(LIGHTWEIGHT_COHORT_MODELS):
        assert model_key in by_key
        spec = by_key[model_key]
        assert spec.provider is ProviderName.OLLAMA
        assert spec.provider_model_id == model_key.split("/", 1)[1]
        assert spec.evidence.locally_observed is True
        assert spec.evidence.inference_verified is False


def test_heavy_models_still_deferred_not_deleted() -> None:
    for model_key in ("ollama/llama3.2:latest", "ollama/qwen3:8b"):
        assessment = assess_provider_readiness(provider=ProviderName.OLLAMA, model_key=model_key)
        assert assessment.dispatch_allowed is False
