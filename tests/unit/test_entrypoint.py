"""Supported local entry point tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import uvicorn

from cortexroute import __main__ as entrypoint
from cortexroute.config import ConfigurationError, Settings


def test_check_mode_prints_enforced_loopback_binding(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("API_HOST", "127.0.0.1")
    monkeypatch.setenv("API_PORT", "8765")

    entrypoint.main(["--check"])

    assert capsys.readouterr().out.strip() == "127.0.0.1:8765"


def test_main_uses_factory_without_access_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    def fake_run(app: str, **kwargs: Any) -> None:
        calls["app"] = app
        calls.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setenv("API_HOST", "localhost")
    monkeypatch.setenv("API_PORT", "8766")

    entrypoint.main([])

    assert calls["app"] == "cortexroute.api.app:create_app"
    assert calls["factory"] is True
    assert calls["host"] == "localhost"
    assert calls["port"] == 8766
    assert calls["access_log"] is False
    assert calls["log_config"] is None


def test_non_loopback_binding_is_rejected() -> None:
    fake = SimpleNamespace(api_host="0.0.0.0", api_port=8000, log_level="INFO")

    with pytest.raises(ConfigurationError, match="non_loopback_binding"):
        entrypoint.resolve_bind(cast(Settings, fake))
