"""Stage 2 configuration regression tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from dotenv import dotenv_values
from pydantic import HttpUrl, SecretStr

from cortexroute.config import ConfigurationError, Settings, get_settings

ENV_TEMPLATE = Path(__file__).resolve().parents[2] / ".env.example"


def _settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


def test_defaults_are_safe() -> None:
    settings = _settings()

    assert settings.execution_mode == "simulation"
    assert settings.enabled_providers == ()
    assert settings.api_host == "127.0.0.1"
    assert settings.dashboard_host == "127.0.0.1"
    assert settings.pii_redaction_enabled is True
    assert settings.adaptive_routing_enabled is False
    assert settings.raw_io_logging_enabled is False
    assert settings.max_input_tokens is None
    assert settings.groq_api_key is None


def test_env_template_names_and_defaults_parse() -> None:
    values = {key: value for key, value in dotenv_values(ENV_TEMPLATE).items() if key}
    settings = _settings(**values)

    assert settings.execution_mode == "simulation"
    assert settings.random_seed == 42
    assert settings.retry_backoff_seconds == 1.0
    assert settings.database_url == "sqlite:///./data/cortexroute.db"
    assert settings.dataset_seed == 42
    assert settings.ollama_base_url is None
    assert settings.groq_api_key is None


@pytest.mark.parametrize(
    "values",
    [
        {"api_host": "0.0.0.0"},
        {"dashboard_host": "192.168.1.10"},
        {"api_port": 70000},
        {"api_port": 8000, "dashboard_port": 8000},
        {"execution_mode": "offline_replay"},
        {"raw_io_logging_enabled": True},
        {"pii_redaction_enabled": False},
        {"enabled_providers": "groq,groq"},
        {"enabled_providers": "unknown-provider"},
        {"enable_cost_enforcement": False, "per_request_cost_limit_usd": 1.0},
        {"request_timeout_seconds": 0},
        {"timezone": "Not/AZone"},
    ],
)
def test_unsafe_or_invalid_values_are_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        _settings(**values)

    message = str(exc_info.value)
    assert "Invalid configuration" in message
    for value in values.values():
        assert str(value) not in message


def test_live_mode_and_adaptive_flag_are_explicitly_allowed() -> None:
    settings = _settings(execution_mode="live", adaptive_routing_enabled=True)
    assert settings.execution_mode == "live"
    assert settings.adaptive_routing_enabled is True


def test_environment_list_and_boolean_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLED_PROVIDERS", " Ollama, groq ")
    monkeypatch.setenv("PII_REDACTION_ENABLED", "yes")
    monkeypatch.setenv("API_PORT", "8765")

    settings = get_settings()

    assert settings.enabled_providers == ("ollama", "groq")
    assert settings.pii_redaction_enabled is True
    assert settings.api_port == 8765


def test_blank_optionals_and_typed_values() -> None:
    blank = _settings(
        max_input_tokens="",
        dataset_version="",
        ollama_base_url="",
        groq_api_key="",
    )
    assert blank.max_input_tokens is None
    assert blank.dataset_version is None
    assert blank.ollama_base_url is None
    assert blank.groq_api_key is None

    populated = _settings(
        max_input_tokens="128",
        ollama_base_url="http://127.0.0.1:11434",
        groq_base_url="https://api.example.invalid/v1",
        raw_evidence_dir="evidence/test",
    )
    assert populated.max_input_tokens == 128
    assert isinstance(populated.ollama_base_url, HttpUrl)
    assert isinstance(populated.groq_base_url, HttpUrl)
    assert populated.raw_evidence_dir == Path("evidence/test")


def test_synthetic_secret_is_masked_everywhere() -> None:
    secret = "synthetic-only-token-42"

    settings = _settings(groq_api_key=secret)
    assert isinstance(settings.groq_api_key, SecretStr)
    assert settings.groq_api_key.get_secret_value() == secret
    assert secret not in repr(settings)
    assert secret not in str(settings)

    with pytest.raises(ConfigurationError) as exc_info:
        _settings(groq_api_key=secret, api_host="0.0.0.0")

    assert secret not in str(exc_info.value)
    assert secret not in repr(exc_info.value)
