"""Versioned registry metadata models with explicit evidence states."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

_MODEL_KEY = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,127}$")
_PROVIDER_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,191}$")
_VERSION = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_MODALITY = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_HOST = re.compile(r"^[a-z0-9.:-]{1,253}$")


class ProviderName(StrEnum):
    SIMULATION = "simulation"
    OLLAMA = "ollama"
    GROQ = "groq"
    GEMINI = "gemini"
    OPENROUTER = "openrouter"


class EvidenceSource(StrEnum):
    SIMULATED = "simulated"
    MOCK_VERIFIED = "mock-verified"
    CATALOG_LISTED = "catalog-listed"
    LOCALLY_OBSERVED = "locally-observed"
    PROVIDER_REPORTED = "provider-reported"
    LIVE_API = "live_api"
    ESTIMATED = "estimated"
    UNVERIFIED = "unverified"
    UNKNOWN = "unknown"


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        populate_by_name=True,
    )


def _text(value: Any, field: str, maximum: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip()
    if not text or len(text) > maximum:
        raise ValueError(f"{field} has invalid length")
    if any(ord(char) < 32 for char in text):
        raise ValueError(f"{field} contains control characters")
    return text


def _version(value: Any, field: str) -> str:
    text = _text(value, field, 64)
    if not _VERSION.fullmatch(text):
        raise ValueError(f"{field} is not a valid version")
    return text


def _model_identifier(value: Any, field: str, maximum: int) -> str:
    text = _text(value, field, maximum)
    if not _PROVIDER_MODEL_ID.fullmatch(text):
        raise ValueError(f"{field} is not a valid model identifier")
    if any(part in text for part in ("://", "@", "?", "#", "\\", "..")):
        raise ValueError(f"{field} contains unsafe characters")
    return text


class ProviderSpec(_StrictFrozenModel):
    """Transport and metadata policy for one provider."""

    provider: ProviderName
    metadata_version: str
    source_url: HttpUrl
    retrieved_at: date
    requires_https: bool
    requires_credential: bool
    allowed_hosts: tuple[str, ...]
    allowed_ports: tuple[int, ...]
    allowed_path_prefixes: tuple[str, ...] = ("/",)

    @field_validator("metadata_version")
    @classmethod
    def _validate_metadata_version(cls, value: Any) -> str:
        return _version(value, "metadata_version")

    @field_validator("allowed_hosts")
    @classmethod
    def _validate_hosts(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("allowed_hosts must not be empty")
        hosts: list[str] = []
        for item in value:
            host = _text(item, "allowed_host", 253).lower()
            if not _HOST.fullmatch(host) or "*" in host or "@" in host:
                raise ValueError("allowed_host is invalid")
            hosts.append(host)
        return tuple(hosts)

    @field_validator("allowed_ports")
    @classmethod
    def _validate_ports(cls, value: Any) -> tuple[int, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("allowed_ports must not be empty")
        ports: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= 65535:
                raise ValueError("allowed_port is invalid")
            ports.append(item)
        return tuple(ports)

    @field_validator("allowed_path_prefixes")
    @classmethod
    def _validate_path_prefixes(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("allowed_path_prefixes must not be empty")
        prefixes: list[str] = []
        for item in value:
            prefix = _text(item, "allowed_path_prefix", 256)
            if not prefix.startswith("/") or any(char in prefix for char in "?#@\\"):
                raise ValueError("allowed_path_prefix is invalid")
            prefixes.append(prefix)
        return tuple(prefixes)

    @model_validator(mode="after")
    def _validate_provider_policy(self) -> ProviderSpec:
        if self.requires_https and 443 not in self.allowed_ports:
            raise ValueError("HTTPS provider must allow port 443")
        if len(set(self.allowed_hosts)) != len(self.allowed_hosts):
            raise ValueError("allowed_hosts must be unique")
        if len(set(self.allowed_ports)) != len(self.allowed_ports):
            raise ValueError("allowed_ports must be unique")
        return self


class ModelCapabilities(_StrictFrozenModel):
    """Declared, documented capabilities; unsupported capabilities stay false."""

    supports_text_generation: bool
    supports_system_messages: bool
    supports_temperature: bool
    supports_max_output_tokens: bool
    supports_tools: bool
    supports_json_mode: bool
    max_context_tokens: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
    modalities: tuple[str, ...]
    source_url: HttpUrl
    retrieved_at: date
    evidence_source: EvidenceSource

    @field_validator("modalities")
    @classmethod
    def _validate_modalities(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("modalities must not be empty")
        modalities: list[str] = []
        for item in value:
            modality = _text(item, "modality", 32).lower()
            if not _MODALITY.fullmatch(modality):
                raise ValueError("modality is invalid")
            modalities.append(modality)
        if len(set(modalities)) != len(modalities):
            raise ValueError("modalities must be unique")
        return tuple(modalities)


class ModelEvidence(_StrictFrozenModel):
    """Evidence state flags; empirical evidence remains unset in Stage 3A."""

    configured: bool
    catalog_listed: bool
    locally_observed: bool
    account_accessible: bool = False
    inference_verified: bool = False
    evidence_source: EvidenceSource
    quality_evidence_ref: None = None
    reliability_evidence_ref: None = None

    @model_validator(mode="after")
    def _validate_evidence(self) -> ModelEvidence:
        if not any(
            (self.configured, self.catalog_listed, self.locally_observed, self.account_accessible)
        ):
            raise ValueError("at least one evidence state must be true")
        if self.account_accessible or self.inference_verified:
            raise ValueError("account and inference evidence are unavailable in Stage 3A")
        if self.quality_evidence_ref is not None or self.reliability_evidence_ref is not None:
            raise ValueError("quality and reliability evidence must remain unset")
        return self


class ModelSpec(_StrictFrozenModel):
    """A provider-neutral model catalog entry."""

    model_key: str
    provider: ProviderName
    provider_model_id: str
    model_revision: str | None = None
    context_window_tokens: int | None = Field(default=None, ge=1)
    capabilities: ModelCapabilities
    evidence: ModelEvidence
    pricing_snapshot_id: str | None = None
    provider_metadata_version: str
    source_urls: tuple[HttpUrl, ...]
    retrieved_at: date
    last_verified_at: date | None = None
    registry_schema_version: str

    @field_validator("model_key")
    @classmethod
    def _validate_model_key(cls, value: Any) -> str:
        text = _text(value, "model_key", 128)
        if not _MODEL_KEY.fullmatch(text):
            raise ValueError("model_key is invalid")
        return text

    @field_validator("provider_model_id")
    @classmethod
    def _validate_provider_model_id(cls, value: Any) -> str:
        return _model_identifier(value, "provider_model_id", 192)

    @field_validator("model_revision", "pricing_snapshot_id")
    @classmethod
    def _validate_optional_identifier(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _version(value, "optional_identifier")

    @field_validator("provider_metadata_version", "registry_schema_version")
    @classmethod
    def _validate_version(cls, value: Any) -> str:
        return _version(value, "version")

    @field_validator("registry_schema_version")
    @classmethod
    def _validate_registry_schema_version(cls, value: Any) -> str:
        version = _version(value, "registry_schema_version")
        if version != "1.0":
            raise ValueError("unsupported registry schema version")
        return version

    @field_validator("source_urls")
    @classmethod
    def _validate_source_urls(cls, value: Any) -> tuple[HttpUrl, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("source_urls must not be empty")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_metadata_consistency(self) -> ModelSpec:
        if not self.capabilities.supports_text_generation:
            raise ValueError("text generation must be declared")
        if self.context_window_tokens != self.capabilities.max_context_tokens:
            raise ValueError("context window and capability context must match")
        if (
            self.capabilities.max_output_tokens is not None
            and self.capabilities.max_output_tokens > (self.context_window_tokens or 2**31)
        ):
            raise ValueError("max output exceeds context window")
        permitted = {
            EvidenceSource.SIMULATED,
            EvidenceSource.MOCK_VERIFIED,
            EvidenceSource.CATALOG_LISTED,
            EvidenceSource.LOCALLY_OBSERVED,
            EvidenceSource.UNVERIFIED,
        }
        if self.capabilities.evidence_source not in permitted:
            raise ValueError("capability evidence source is not permitted")
        if self.evidence.evidence_source is not self.capabilities.evidence_source:
            raise ValueError("model and capability evidence sources must match")
        return self


class ModelRegistrySnapshot(_StrictFrozenModel):
    """Immutable registry snapshot loaded from packaged JSON or a validated path."""

    schema_version: str
    registry_version: str
    generated_at: date
    provider_metadata_version: str
    providers: tuple[ProviderSpec, ...]
    models: tuple[ModelSpec, ...]

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> str:
        version = _version(value, "schema_version")
        if version != "1.0":
            raise ValueError("unsupported registry schema version")
        return version

    @field_validator("registry_version", "provider_metadata_version")
    @classmethod
    def _validate_versions(cls, value: Any) -> str:
        return _version(value, "version")

    @field_validator("providers")
    @classmethod
    def _validate_providers(cls, value: Any) -> tuple[ProviderSpec, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("providers must not be empty")
        providers = tuple(value)
        names = [provider.provider for provider in providers]
        if len(set(names)) != len(names):
            raise ValueError("provider entries must be unique")
        return providers

    @field_validator("models")
    @classmethod
    def _validate_models(cls, value: Any) -> tuple[ModelSpec, ...]:
        if not isinstance(value, (tuple, list)) or not value:
            raise ValueError("models must not be empty")
        models = tuple(value)
        keys = [model.model_key for model in models]
        if len(set(keys)) != len(keys):
            raise ValueError("model keys must be unique")
        return models

    @model_validator(mode="after")
    def _validate_references(self) -> ModelRegistrySnapshot:
        provider_names = {provider.provider for provider in self.providers}
        provider_versions = {provider.metadata_version for provider in self.providers}
        for model in self.models:
            if model.provider not in provider_names:
                raise ValueError("model provider is not registered")
            if model.provider_metadata_version not in provider_versions:
                raise ValueError("provider metadata version is not registered")
            if model.registry_schema_version != self.schema_version:
                raise ValueError("model schema version does not match snapshot")
            if model.retrieved_at < self.generated_at:
                raise ValueError("model retrieval date precedes snapshot date")
        return self
