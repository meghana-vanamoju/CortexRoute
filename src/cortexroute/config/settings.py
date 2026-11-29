"""Safe, typed configuration for the CortexRoute application.

The environment variable names match ``.env.example`` exactly. No ``.env`` file
is created by this project, and unsupported execution modes are rejected before
any application component can use them.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    Field,
    HttpUrl,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SUPPORTED_PROVIDERS = frozenset({"ollama", "groq", "gemini", "openrouter"})
EXECUTION_MODES = ("simulation", "offline_replay", "live")
SUPPORTED_EXECUTION_MODES = frozenset({"simulation"})
APP_ENVIRONMENTS = ("dev", "test", "prod")
_DSN_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_DSN_CREDENTIALS = re.compile(r"://[^/@\s]+@")


@dataclass(frozen=True, slots=True)
class ConfigurationIssue:
    """A validation issue without submitted values or context."""

    field: str
    code: str


class ConfigurationError(ValueError):
    """Sanitized configuration error safe for logs and error responses."""

    def __init__(self, issues: tuple[ConfigurationIssue, ...]) -> None:
        self.issues = issues
        parts = [f"{issue.field} ({issue.code})" for issue in issues]
        detail = "; ".join(parts) if parts else "unknown issue"
        super().__init__(f"Invalid configuration: {detail}")

    @classmethod
    def from_validation_error(cls, error: ValidationError) -> ConfigurationError:
        issues = tuple(
            ConfigurationIssue(
                field=".".join(str(part) for part in item["loc"]) or "configuration",
                code=str(item["type"]),
            )
            for item in error.errors(
                include_url=False,
                include_context=False,
                include_input=False,
            )
        )
        return cls(issues)


def _blank_to_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value.strip() if isinstance(value, str) else value


def _require_non_blank(value: Any, field_name: str) -> Any:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{field_name} must not be blank.")
    return value


def _valid_loopback_host(value: Any) -> str:
    host = _require_non_blank(value, "host")
    if not isinstance(host, str):
        raise TypeError("Host must be a string.")
    normalized = host.strip().lower()
    if normalized in LOOPBACK_HOSTS:
        return normalized
    try:
        parsed = ipaddress.ip_address(normalized)
    except ValueError:
        raise ValueError("Binding host must be loopback only.") from None
    if not parsed.is_loopback:
        raise ValueError("Binding host must be loopback only.")
    return normalized


def _valid_port(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Port must be an integer.")
    if not 1 <= value <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    return value


class Settings(BaseSettings):
    """Application settings with environment names from ``.env.example``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        alias_generator=lambda field_name: field_name.upper(),
        populate_by_name=True,
        case_sensitive=True,
        enable_decoding=False,
        extra="ignore",
        frozen=True,
        validate_assignment=True,
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    timezone: str = "UTC"
    random_seed: int = 42

    execution_mode: Literal["simulation", "offline_replay", "live"] = "simulation"
    enabled_providers: tuple[str, ...] = Field(default_factory=tuple)

    adaptive_routing_enabled: bool = False
    raw_io_logging_enabled: bool = False
    pii_redaction_enabled: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8501

    database_url: str = "sqlite:///./data/cortexroute.db"
    artifact_checksum_algorithm: str = "sha256"
    raw_evidence_dir: Path = Path("evidence/raw")
    generated_artifact_dir: Path = Path("artifacts")
    approved_summary_dir: Path = Path("results/summaries/approved")

    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0
    max_concurrent_requests: int = 4
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    per_request_cost_limit_usd: float = 0.0
    daily_cost_limit_usd: float = 0.0
    enable_cost_enforcement: bool = True

    dataset_version: str | None = None
    dataset_manifest: str | None = None
    dataset_seed: int = 42
    benchmark_run_id: str | None = None
    feature_schema_version: str | None = None
    task_taxonomy_version: str | None = None
    complexity_taxonomy_version: str | None = None
    quality_rubric_version: str | None = None
    quality_score_source: str | None = "none"
    judge_model: str | None = None
    model_registry_version: str | None = None
    provider_metadata_version: str | None = None
    pricing_snapshot_id: str | None = None
    utility_config_version: str | None = None

    ollama_base_url: HttpUrl | None = None
    ollama_model: str | None = None
    ollama_timeout_seconds: float | None = None

    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    groq_base_url: HttpUrl | None = None
    gemini_api_key: SecretStr | None = None
    gemini_model: str | None = None
    gemini_base_url: HttpUrl | None = None
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str | None = None
    openrouter_base_url: HttpUrl | None = None

    def __init__(self, **values: Any) -> None:
        try:
            super().__init__(**values)
        except ValidationError as error:
            raise ConfigurationError.from_validation_error(error) from None

    def __repr__(self) -> str:
        return (
            f"Settings(app_env={self.app_env!r}, execution_mode={self.execution_mode!r}, "
            f"api_host={self.api_host!r}, api_port={self.api_port!r}, "
            f"adaptive_routing_enabled={self.adaptive_routing_enabled!r}, "
            f"raw_io_logging_enabled={self.raw_io_logging_enabled!r}, "
            f"pii_redaction_enabled={self.pii_redaction_enabled!r}, "
            f"enabled_providers={len(self.enabled_providers)})"
        )

    __str__ = __repr__

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, value: Any) -> str:
        level = _require_non_blank(value, "log level")
        if not isinstance(level, str):
            raise TypeError("Log level must be a string.")
        normalized = level.strip().upper()
        if normalized not in logging.getLevelNamesMapping():
            raise ValueError("Log level is not a standard Python level name.")
        return normalized

    @field_validator("timezone", mode="before")
    @classmethod
    def _validate_timezone(cls, value: Any) -> str:
        name = _require_non_blank(value, "timezone")
        if not isinstance(name, str):
            raise TypeError("Timezone must be a string.")
        normalized = name.strip()
        try:
            ZoneInfo(normalized)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Timezone is not a valid IANA zone.") from None
        return normalized

    @field_validator("random_seed", "dataset_seed")
    @classmethod
    def _validate_seed(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Seed must be non-negative.")
        return value

    @field_validator("enabled_providers", mode="before")
    @classmethod
    def _parse_providers(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            parts = value.split(",")
        elif isinstance(value, (list, tuple, set, frozenset)):
            parts = list(value)
        else:
            raise TypeError("Providers must be a comma-separated list.")

        providers: list[str] = []
        for part in parts:
            if part is None:
                continue
            if not isinstance(part, str):
                raise TypeError("Each provider must be a string.")
            normalized = part.strip().lower()
            if not normalized:
                continue
            if normalized not in SUPPORTED_PROVIDERS:
                raise ValueError("Provider is not supported.")
            if normalized in providers:
                raise ValueError("Providers must not contain duplicates.")
            providers.append(normalized)
        return tuple(providers)

    @field_validator("api_host", "dashboard_host", mode="before")
    @classmethod
    def _validate_host(cls, value: Any) -> str:
        return _valid_loopback_host(value)

    @field_validator("api_port", "dashboard_port")
    @classmethod
    def _validate_port(cls, value: int) -> int:
        return _valid_port(value)

    @field_validator("database_url", mode="before")
    @classmethod
    def _validate_database_url(cls, value: Any) -> str:
        url = _require_non_blank(value, "database URL")
        if not isinstance(url, str):
            raise TypeError("Database URL must be a string.")
        normalized = url.strip()
        if not _DSN_SCHEME.match(normalized) or any(
            char.isspace() for char in normalized
        ):
            raise ValueError("Database URL must be a non-empty DSN.")
        if _DSN_CREDENTIALS.search(normalized):
            raise ValueError("Database URL must not contain embedded credentials.")
        return normalized

    @field_validator("artifact_checksum_algorithm", mode="before")
    @classmethod
    def _validate_checksum_algorithm(cls, value: Any) -> str:
        algorithm = _require_non_blank(value, "checksum algorithm")
        if not isinstance(algorithm, str):
            raise TypeError("Checksum algorithm must be a string.")
        normalized = algorithm.strip().lower()
        try:
            hashlib.new(normalized)
        except ValueError:
            raise ValueError("Checksum algorithm is not available.") from None
        return normalized

    @field_validator(
        "raw_evidence_dir",
        "generated_artifact_dir",
        "approved_summary_dir",
        mode="before",
    )
    @classmethod
    def _validate_path(cls, value: Any) -> Path:
        path = _require_non_blank(value, "artifact path")
        if not isinstance(path, (str, Path)):
            raise TypeError("Artifact path must be a string or path.")
        return Path(path)

    @field_validator("request_timeout_seconds", "ollama_timeout_seconds", mode="before")
    @classmethod
    def _validate_positive_float(cls, value: Any) -> Any:
        value = _blank_to_none(value)
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("Timeout must be a number.") from None
        if number <= 0:
            raise ValueError("Timeout must be positive.")
        return number

    @field_validator("retry_backoff_seconds", mode="before")
    @classmethod
    def _validate_non_negative_float(cls, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("Backoff must be a number.") from None
        if number < 0:
            raise ValueError("Backoff must be non-negative.")
        return number

    @field_validator("max_retries")
    @classmethod
    def _validate_max_retries(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Max retries must be non-negative.")
        return value

    @field_validator("max_concurrent_requests")
    @classmethod
    def _validate_concurrency(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Concurrency must be positive.")
        return value

    @field_validator("max_input_tokens", "max_output_tokens", mode="before")
    @classmethod
    def _validate_optional_positive_int(cls, value: Any) -> int | None:
        value = _blank_to_none(value)
        if value is None:
            return None
        if isinstance(value, bool):
            raise TypeError("Token limit must be an integer.")
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ValueError("Token limit must be an integer.") from None
        if number <= 0:
            raise ValueError("Token limit must be positive.")
        return number

    @field_validator(
        "per_request_cost_limit_usd", "daily_cost_limit_usd", mode="before"
    )
    @classmethod
    def _validate_cost_limit(cls, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("Cost limit must be a number.") from None
        if number < 0:
            raise ValueError("Cost limit must be non-negative.")
        return number

    @field_validator(
        "dataset_version",
        "dataset_manifest",
        "benchmark_run_id",
        "feature_schema_version",
        "task_taxonomy_version",
        "complexity_taxonomy_version",
        "quality_rubric_version",
        "quality_score_source",
        "judge_model",
        "model_registry_version",
        "provider_metadata_version",
        "pricing_snapshot_id",
        "utility_config_version",
        "ollama_model",
        "groq_model",
        "gemini_model",
        "openrouter_model",
        mode="before",
    )
    @classmethod
    def _validate_optional_text(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @field_validator(
        "groq_api_key",
        "gemini_api_key",
        "openrouter_api_key",
        mode="before",
    )
    @classmethod
    def _validate_api_key(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @field_validator(
        "ollama_base_url",
        "groq_base_url",
        "gemini_base_url",
        "openrouter_base_url",
        mode="before",
    )
    @classmethod
    def _validate_base_url(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @model_validator(mode="after")
    def _validate_safety_contract(self) -> Settings:
        if self.execution_mode != "simulation":
            raise ValueError(
                "Only simulation mode is supported in Stage 2; "
                "live and offline_replay execution are not implemented."
            )
        if self.adaptive_routing_enabled:
            raise ValueError("Adaptive routing is not supported in Stage 2.")
        if self.raw_io_logging_enabled:
            raise ValueError("Raw prompt/response logging is not supported in Stage 2.")
        if not self.pii_redaction_enabled:
            raise ValueError("PII redaction must remain enabled.")
        if self.api_port == self.dashboard_port:
            raise ValueError("API and dashboard ports must differ.")
        if not self.enable_cost_enforcement and (
            self.per_request_cost_limit_usd > 0 or self.daily_cost_limit_usd > 0
        ):
            raise ValueError("Cost limits require cost enforcement.")
        return self


def load_settings(**values: Any) -> Settings:
    """Build settings without leaking raw Pydantic validation errors."""

    return Settings(**values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""

    return load_settings()
