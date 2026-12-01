"""Unit tests for versioned domain metadata validation."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from pydantic import HttpUrl, ValidationError

from cortexroute.domain import (
    EvidenceSource,
    ModelCapabilities,
    ModelEvidence,
    ModelRegistrySnapshot,
    ModelSpec,
    ProviderName,
    ProviderSpec,
)

RETRIEVED = date(2026, 11, 29)
SOURCE = HttpUrl("https://console.groq.com/docs/models")


def _provider(**overrides: Any) -> ProviderSpec:
    values: dict[str, Any] = {
        "provider": ProviderName.GROQ,
        "metadata_version": "v1",
        "source_url": SOURCE,
        "retrieved_at": RETRIEVED,
        "requires_https": True,
        "requires_credential": True,
        "allowed_hosts": ("api.groq.com",),
        "allowed_ports": (443,),
        "allowed_path_prefixes": ("/openai/v1",),
    }
    values.update(overrides)
    return ProviderSpec(**values)


def _capabilities(**overrides: Any) -> ModelCapabilities:
    values: dict[str, Any] = {
        "supports_text_generation": True,
        "supports_system_messages": True,
        "supports_temperature": True,
        "supports_max_output_tokens": True,
        "supports_tools": False,
        "supports_json_mode": False,
        "max_context_tokens": 8192,
        "max_output_tokens": 1024,
        "modalities": ("text",),
        "source_url": SOURCE,
        "retrieved_at": RETRIEVED,
        "evidence_source": EvidenceSource.CATALOG_LISTED,
    }
    values.update(overrides)
    return ModelCapabilities(**values)


def _evidence(**overrides: Any) -> ModelEvidence:
    values: dict[str, Any] = {
        "configured": True,
        "catalog_listed": True,
        "locally_observed": False,
        "evidence_source": EvidenceSource.CATALOG_LISTED,
    }
    values.update(overrides)
    return ModelEvidence(**values)


def _model(**overrides: Any) -> ModelSpec:
    values: dict[str, Any] = {
        "model_key": "groq/llama-3.1-8b-instant",
        "provider": ProviderName.GROQ,
        "provider_model_id": "llama-3.1-8b-instant",
        "context_window_tokens": 8192,
        "capabilities": _capabilities(),
        "evidence": _evidence(),
        "provider_metadata_version": "v1",
        "source_urls": (SOURCE,),
        "retrieved_at": RETRIEVED,
        "registry_schema_version": "1.0",
    }
    values.update(overrides)
    return ModelSpec(**values)


def _snapshot(**overrides: Any) -> ModelRegistrySnapshot:
    values: dict[str, Any] = {
        "schema_version": "1.0",
        "registry_version": "v1",
        "generated_at": RETRIEVED,
        "provider_metadata_version": "v1",
        "providers": (_provider(),),
        "models": (_model(),),
    }
    values.update(overrides)
    return ModelRegistrySnapshot(**values)


def test_valid_provider_spec() -> None:
    provider = _provider()

    assert provider.provider is ProviderName.GROQ
    assert provider.allowed_hosts == ("api.groq.com",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"metadata_version": "Bad Version"},
        {"allowed_hosts": ()},
        {"allowed_hosts": ("api.groq.com", "api.groq.com")},
        {"allowed_hosts": ("*.groq.com",)},
        {"allowed_ports": ()},
        {"allowed_ports": (0,)},
        {"allowed_ports": (443, 443)},
        {"allowed_path_prefixes": ()},
        {"allowed_path_prefixes": ("api/v1",)},
        {"requires_https": True, "allowed_ports": (80,)},
    ],
)
def test_invalid_provider_policy_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _provider(**overrides)


def test_capabilities_require_unique_known_modalities() -> None:
    assert _capabilities(modalities=("text", "image")).modalities == ("text", "image")

    with pytest.raises(ValidationError):
        _capabilities(modalities=("text", "text"))
    with pytest.raises(ValidationError):
        _capabilities(modalities=("Bad!",))


def test_evidence_states_are_explicit() -> None:
    observed = _evidence(
        configured=True,
        catalog_listed=False,
        locally_observed=True,
        evidence_source=EvidenceSource.LOCALLY_OBSERVED,
    )

    assert observed.locally_observed is True
    assert observed.account_accessible is False
    assert observed.inference_verified is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"configured": False, "catalog_listed": False, "locally_observed": False},
        {"account_accessible": True},
        {"inference_verified": True},
        {"quality_evidence_ref": "quality-v1"},
        {"reliability_evidence_ref": "reliability-v1"},
    ],
)
def test_unsupported_evidence_claims_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _evidence(**overrides)


def test_valid_model_spec() -> None:
    model = _model()

    assert model.model_key == "groq/llama-3.1-8b-instant"
    assert model.pricing_snapshot_id is None
    assert model.evidence.quality_evidence_ref is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_key": "Groq/Model"},
        {"provider_model_id": "model?key=secret"},
        {"provider_model_id": "../model"},
        {"model_revision": "bad revision"},
        {"pricing_snapshot_id": "Bad ID"},
        {"registry_schema_version": "2.0"},
        {"source_urls": ()},
    ],
)
def test_invalid_model_identifiers_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _model(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"supports_text_generation": False},
        {"max_context_tokens": 4096},
        {"max_output_tokens": 9000},
        {"evidence_source": EvidenceSource.PROVIDER_REPORTED},
    ],
)
def test_inconsistent_model_capabilities_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _model(capabilities=_capabilities(**overrides))


def test_valid_snapshot() -> None:
    snapshot = _snapshot()

    assert snapshot.schema_version == "1.0"
    assert len(snapshot.models) == 1
    assert len(snapshot.providers) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": "2.0"},
        {"registry_version": "Bad Version"},
        {"providers": ()},
        {"models": ()},
        {"providers": (_provider(), _provider())},
        {"models": (_model(), _model())},
        {"models": (_model(provider=ProviderName.OPENROUTER),)},
        {"models": (_model(provider_metadata_version="v2"),)},
        {"models": (_model(retrieved_at=date(2026, 11, 1)),)},
    ],
)
def test_invalid_snapshot_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _snapshot(**overrides)
