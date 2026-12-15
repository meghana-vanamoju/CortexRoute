"""Unit tests for versioned registry validation and resource loading."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from cortexroute.domain import DomainError, EvidenceSource, ProviderName, RegistryError
from cortexroute.registry import (
    DEFAULT_MODEL_REGISTRY_RESOURCE,
    DEFAULT_PROVIDER_METADATA_RESOURCE,
    load_model_registry,
)

RETRIEVAL_DATE = date(2026, 11, 29)
LIGHTWEIGHT_RETRIEVAL_DATE = date(2026, 12, 15)


def _copy_resources(tmp_path: Path) -> tuple[Path, Path]:
    package = resources.files("cortexroute.registry.resources")
    model_path = tmp_path / DEFAULT_MODEL_REGISTRY_RESOURCE
    provider_path = tmp_path / DEFAULT_PROVIDER_METADATA_RESOURCE
    model_path.write_bytes(package.joinpath(DEFAULT_MODEL_REGISTRY_RESOURCE).read_bytes())
    provider_path.write_bytes(package.joinpath(DEFAULT_PROVIDER_METADATA_RESOURCE).read_bytes())
    return model_path, provider_path


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def test_packaged_registry_loads_without_cwd_dependency(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)

    registry = load_model_registry()

    assert registry.source == "packaged"
    assert registry.schema_version == "1.0"
    assert registry.registry_version == "v1"
    assert registry.provider_metadata_version == "v1"
    assert len(registry.models) == 16
    assert len(registry.providers) == 5


def test_packaged_registry_loads_in_separate_process_from_other_cwd(tmp_path: Path) -> None:
    code = (
        "from cortexroute.registry import load_model_registry; "
        "registry = load_model_registry(); "
        "assert registry.source == 'packaged'; "
        "assert registry.get_model('simulation/mock-echo-v1').provider_model_id == 'mock-echo-v1'"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_explicit_absolute_path_loads(tmp_path: Path) -> None:
    model_path, _ = _copy_resources(tmp_path)

    registry = load_model_registry(model_path)

    assert registry.source == "explicit_path"
    assert registry.get_model("groq/llama-3.1-8b-instant").provider is ProviderName.GROQ


def test_relative_path_is_rejected() -> None:
    with pytest.raises(RegistryError) as error:
        load_model_registry(Path(DEFAULT_MODEL_REGISTRY_RESOURCE))

    assert "relative_path_not_allowed" in str(error.value)


def test_missing_explicit_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(RegistryError) as error:
        load_model_registry(tmp_path / DEFAULT_MODEL_REGISTRY_RESOURCE)

    assert "not_readable" in str(error.value)


def test_symlinked_registry_path_is_rejected(tmp_path: Path) -> None:
    model_path, _ = _copy_resources(tmp_path)
    link = tmp_path / "registry-link.json"
    link.symlink_to(model_path)

    with pytest.raises(RegistryError) as error:
        load_model_registry(link)

    assert "symlink_not_allowed" in str(error.value)


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        (lambda doc: doc.update({"schema_version": "2.0"}), "provider_schema_mismatch"),
        (lambda doc: doc.update({"provider_metadata_version": "v2"}), "metadata_version_mismatch"),
        (lambda doc: doc.update({"extra": True}), "invalid_keys"),
        (lambda doc: doc["models"].append(doc["models"][0]), "schema_validation_failed"),
        (
            lambda doc: doc["models"][0].update({"provider": "unknown"}),
            "schema_validation_failed",
        ),
        (
            lambda doc: doc["models"][0].update({"provider_model_id": "../bad"}),
            "schema_validation_failed",
        ),
        (
            lambda doc: doc["models"][0]["capabilities"].update(
                {"source_url": "http://example.com/docs"}
            ),
            "insecure_source",
        ),
        (
            lambda doc: doc["models"][0]["source_urls"].append(
                "https://user:pass@example.com/docs"
            ),
            "credentialed_source",
        ),
    ],
)
def test_invalid_registry_documents_are_rejected(
    tmp_path: Path, mutate: Any, expected_code: str
) -> None:
    model_path, _ = _copy_resources(tmp_path)
    document = json.loads(model_path.read_text(encoding="utf-8"))
    mutate(document)
    _write_json(model_path, document)

    with pytest.raises(RegistryError) as error:
        load_model_registry(model_path)

    assert expected_code in str(error.value)


def test_invalid_provider_document_is_rejected(tmp_path: Path) -> None:
    model_path, provider_path = _copy_resources(tmp_path)
    document = json.loads(provider_path.read_text(encoding="utf-8"))
    document["metadata_version"] = "v2"
    _write_json(provider_path, document)

    with pytest.raises(RegistryError) as error:
        load_model_registry(model_path)

    assert "metadata_version_mismatch" in str(error.value)


def test_unsupported_schema_version_in_both_documents_is_rejected(tmp_path: Path) -> None:
    model_path, provider_path = _copy_resources(tmp_path)
    model_document = json.loads(model_path.read_text(encoding="utf-8"))
    provider_document = json.loads(provider_path.read_text(encoding="utf-8"))
    model_document["schema_version"] = "2.0"
    provider_document["schema_version"] = "2.0"
    _write_json(model_path, model_document)
    _write_json(provider_path, provider_document)

    with pytest.raises(RegistryError) as error:
        load_model_registry(model_path)

    assert "schema_validation_failed" in str(error.value)


def test_registry_errors_do_not_include_submitted_values(tmp_path: Path) -> None:
    model_path, _ = _copy_resources(tmp_path)
    document = json.loads(model_path.read_text(encoding="utf-8"))
    document["models"][0]["provider_model_id"] = "synthetic model secret?"
    _write_json(model_path, document)

    with pytest.raises(RegistryError) as error:
        load_model_registry(model_path)

    assert "synthetic model secret?" not in str(error.value)


def test_registry_entries_have_explicit_evidence_and_no_pricing() -> None:
    registry = load_model_registry()

    for model in registry.models:
        assert model.retrieved_at in {RETRIEVAL_DATE, LIGHTWEIGHT_RETRIEVAL_DATE}
        assert model.pricing_snapshot_id is None
        assert model.evidence.account_accessible is False
        assert model.evidence.inference_verified is False
        assert model.evidence.quality_evidence_ref is None
        assert model.evidence.reliability_evidence_ref is None
        assert model.source_urls
        assert model.capabilities.source_url in model.source_urls or model.source_urls
        assert isinstance(model.evidence.evidence_source, EvidenceSource)
        assert model.evidence.evidence_source is model.capabilities.evidence_source


def test_evidence_states_match_expected_provider_classes() -> None:
    registry = load_model_registry()

    simulation = registry.get_model("simulation/mock-echo-v1")
    ollama = registry.get_model("ollama/llama3.2:latest")
    groq = registry.get_model("groq/llama-3.1-8b-instant")
    gemini = registry.get_model("gemini/gemini-4-carbon")
    openrouter = registry.get_model("openrouter/openai/gpt-oss-20b")

    assert simulation.evidence.evidence_source is EvidenceSource.SIMULATED
    assert ollama.evidence.evidence_source is EvidenceSource.LOCALLY_OBSERVED
    assert ollama.evidence.locally_observed is True
    assert groq.evidence.evidence_source is EvidenceSource.CATALOG_LISTED
    assert gemini.evidence.evidence_source is EvidenceSource.CATALOG_LISTED
    assert openrouter.evidence.evidence_source is EvidenceSource.CATALOG_LISTED
    assert all(model.context_window_tokens is None for model in (ollama, groq, gemini, openrouter))


def test_unknown_model_and_provider_lookups_are_sanitized() -> None:
    registry = load_model_registry()

    with pytest.raises(DomainError) as model_error:
        registry.get_model("not/registered")
    with pytest.raises(DomainError) as provider_error:
        registry.get_provider("unknown-provider")
    assert "not/registered" not in str(model_error.value)
    assert "unknown-provider" not in str(provider_error.value)

    assert registry.get_provider(ProviderName.OPENROUTER).provider is ProviderName.OPENROUTER
