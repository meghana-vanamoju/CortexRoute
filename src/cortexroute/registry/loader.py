"""Load and validate versioned registry resources without network or CWD access."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import HttpUrl, ValidationError

from cortexroute.domain import (
    ModelRegistrySnapshot,
    ModelSpec,
    ProviderName,
    ProviderSpec,
    RegistryError,
    UnknownModelError,
    UnsupportedProviderError,
)

DEFAULT_MODEL_REGISTRY_RESOURCE = "model-registry.v1.json"
DEFAULT_PROVIDER_METADATA_RESOURCE = "provider-metadata.v1.json"
_RESOURCE_PACKAGE = "cortexroute.registry.resources"
_MAX_FILE_BYTES = 1_000_000
_REGISTRY_KEYS = frozenset(
    {
        "schema_version",
        "registry_version",
        "generated_at",
        "provider_metadata_version",
        "models",
    }
)
_PROVIDER_KEYS = frozenset({"schema_version", "metadata_version", "generated_at", "providers"})


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    """Immutable, validated registry snapshot and its loading source class."""

    snapshot: ModelRegistrySnapshot
    source: Literal["packaged", "explicit_path"]

    @property
    def schema_version(self) -> str:
        return self.snapshot.schema_version

    @property
    def registry_version(self) -> str:
        return self.snapshot.registry_version

    @property
    def provider_metadata_version(self) -> str:
        return self.snapshot.provider_metadata_version

    @property
    def models(self) -> tuple[ModelSpec, ...]:
        return self.snapshot.models

    @property
    def providers(self) -> tuple[ProviderSpec, ...]:
        return self.snapshot.providers

    def get_model(self, model_key: str) -> ModelSpec:
        """Return a registered model or raise a sanitized unknown-model error."""

        for model in self.models:
            if model.model_key == model_key:
                return model
        raise UnknownModelError.single("model_key", "not_registered")

    def get_provider(self, provider: ProviderName | str) -> ProviderSpec:
        """Return a registered provider or raise a sanitized unsupported-provider error."""

        try:
            normalized = ProviderName(provider)
        except ValueError:
            raise UnsupportedProviderError.single("provider", "not_registered") from None
        for entry in self.providers:
            if entry.provider is normalized:
                return entry
        raise UnsupportedProviderError.single("provider", "not_registered")


def load_model_registry(path: str | Path | None = None) -> ModelRegistry:
    """Load packaged defaults or an explicit absolute path pair of JSON resources.

    The default source is resolved through ``importlib.resources``. An explicit
    path is accepted only when it is absolute, regular, non-symlinked, bounded in
    size, and named ``model-registry.v1.json``. Its companion provider metadata
    resource must be present in the same directory.
    """

    if path is None:
        document = _load_packaged_json(DEFAULT_MODEL_REGISTRY_RESOURCE, "registry_file")
        provider_document = _load_packaged_json(
            DEFAULT_PROVIDER_METADATA_RESOURCE, "provider_metadata_file"
        )
        source: Literal["packaged", "explicit_path"] = "packaged"
    else:
        model_path = _validate_explicit_path(Path(path))
        provider_path = _validate_explicit_path(
            model_path.with_name(DEFAULT_PROVIDER_METADATA_RESOURCE)
        )
        document = _load_path_json(model_path, "registry_file")
        provider_document = _load_path_json(provider_path, "provider_metadata_file")
        source = "explicit_path"

    snapshot = _build_snapshot(document, provider_document)
    return ModelRegistry(snapshot=snapshot, source=source)


def _validate_explicit_path(path: Path) -> Path:
    if not path.is_absolute():
        raise RegistryError.single("registry_path", "relative_path_not_allowed")
    if path.is_symlink():
        raise RegistryError.single("registry_path", "symlink_not_allowed")
    if path.name not in {DEFAULT_MODEL_REGISTRY_RESOURCE, DEFAULT_PROVIDER_METADATA_RESOURCE}:
        raise RegistryError.single("registry_path", "unsupported_resource_name")
    try:
        stat = path.stat()
    except OSError:
        raise RegistryError.single("registry_path", "not_readable") from None
    if not path.is_file() or stat.st_size > _MAX_FILE_BYTES or stat.st_size == 0:
        raise RegistryError.single("registry_path", "invalid_file")
    return path


def _load_packaged_json(resource_name: str, field: str) -> dict[str, Any]:
    try:
        traversable = resources.files(_RESOURCE_PACKAGE).joinpath(resource_name)
        payload = traversable.read_bytes()
    except (OSError, TypeError, ValueError, ModuleNotFoundError):
        raise RegistryError.single(field, "resource_unavailable") from None
    if not payload or len(payload) > _MAX_FILE_BYTES:
        raise RegistryError.single(field, "invalid_size")
    return _decode_json(payload, field)


def _load_path_json(path: Path, field: str) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
    except OSError:
        raise RegistryError.single(field, "not_readable") from None
    if not payload or len(payload) > _MAX_FILE_BYTES:
        raise RegistryError.single(field, "invalid_size")
    return _decode_json(payload, field)


def _decode_json(payload: bytes, field: str) -> dict[str, Any]:
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RegistryError.single(field, "invalid_json") from None
    if not isinstance(document, dict):
        raise RegistryError.single(field, "invalid_document")
    return document


def _build_snapshot(
    document: dict[str, Any], provider_document: dict[str, Any]
) -> ModelRegistrySnapshot:
    if set(document) != _REGISTRY_KEYS:
        raise RegistryError.single("registry_file", "invalid_keys")
    if set(provider_document) != _PROVIDER_KEYS:
        raise RegistryError.single("provider_metadata_file", "invalid_keys")
    if document["schema_version"] != provider_document["schema_version"]:
        raise RegistryError.single("schema_version", "provider_schema_mismatch")
    if document["provider_metadata_version"] != provider_document["metadata_version"]:
        raise RegistryError.single("provider_metadata_version", "metadata_version_mismatch")
    if document["generated_at"] != provider_document["generated_at"]:
        raise RegistryError.single("generated_at", "generation_date_mismatch")

    snapshot_data: dict[str, Any] = {
        "schema_version": document["schema_version"],
        "registry_version": document["registry_version"],
        "generated_at": document["generated_at"],
        "provider_metadata_version": document["provider_metadata_version"],
        "providers": provider_document["providers"],
        "models": document["models"],
    }

    try:
        snapshot = ModelRegistrySnapshot.model_validate(snapshot_data)
    except ValidationError:
        raise RegistryError.single("registry", "schema_validation_failed") from None

    for provider in snapshot.providers:
        if provider.metadata_version != snapshot.provider_metadata_version:
            raise RegistryError.single("provider_metadata_version", "provider_version_mismatch")
        _validate_source_url(provider.source_url, "provider_source_url")
    for model in snapshot.models:
        for source_url in model.source_urls:
            _validate_source_url(source_url, "model_source_url")
        _validate_source_url(model.capabilities.source_url, "capability_source_url")
    return snapshot


def _validate_source_url(url: HttpUrl, field: str) -> None:
    parts = urlsplit(str(url))
    if parts.scheme != "https" or not parts.hostname:
        raise RegistryError.single(field, "insecure_source")
    if parts.username is not None or parts.password is not None:
        raise RegistryError.single(field, "credentialed_source")
