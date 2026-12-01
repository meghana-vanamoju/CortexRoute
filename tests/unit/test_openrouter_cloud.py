"""Focused regression tests for OpenRouter cloud verification."""

from __future__ import annotations

from decimal import Decimal

import pytest

from cortexroute.domain import PolicyRejectionError, ProviderName
from cortexroute.registry import load_pricing_snapshot
from cortexroute.verification import VerificationMode, VerificationPolicy


def test_openrouter_allowlist_pair() -> None:
    snap = load_pricing_snapshot()
    entry = snap.get("openrouter", "openrouter/google/gemma-4-26b-a4b-it:free")
    assert entry is not None
    assert snap.is_usable(entry) is True
    assert entry.input_price_per_1m_usd == Decimal("0")
    assert entry.output_price_per_1m_usd == Decimal("0")


def test_openrouter_zero_price_policy_executes() -> None:
    from datetime import UTC, datetime


    policy = VerificationPolicy(
        mode=VerificationMode.CLOUD,
        provider=ProviderName.OPENROUTER,
        model_key="openrouter/google/gemma-4-26b-a4b-it:free",
        cloud_authorized=True,
        cloud_credential_available=True,
        max_authorized_cost_usd=Decimal("0.001"),
        verified_input_price_per_1m_usd=Decimal("0"),
        verified_output_price_per_1m_usd=Decimal("0"),
        pricing_source_url="https://openrouter.ai/api/v1/models",
        pricing_verified_at=datetime.now(UTC),
        timeout_seconds=30.0,
        max_output_tokens=64,
        max_input_characters=512,
    )
    assert policy.mode is VerificationMode.CLOUD
    assert policy.executes is True
    assert policy.provider is ProviderName.OPENROUTER



def test_historical_llama_rejected_for_openrouter() -> None:
    with pytest.raises(PolicyRejectionError):
        VerificationPolicy(
            mode=VerificationMode.CLOUD,
            provider=ProviderName.OPENROUTER,
            model_key="groq/llama-3.1-8b-instant",
            cloud_authorized=True,
            cloud_credential_available=True,
            max_authorized_cost_usd=Decimal("0.001"),
        )
