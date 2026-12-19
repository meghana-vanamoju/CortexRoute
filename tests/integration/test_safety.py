"""Cross-component safety regression tests."""

from __future__ import annotations

import json
import logging

import pytest

from cortexroute.api.app import create_app
from cortexroute.config import ConfigurationError
from cortexroute.logging import RedactionFilter, SafeFormatter


def test_app_factory_rejects_unsupported_mode_without_leaking_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "synthetic-app-secret-42"
    monkeypatch.setenv("EXECUTION_MODE", "offline_replay")
    monkeypatch.setenv("GROQ_API_KEY", secret)

    with pytest.raises(ConfigurationError) as exc_info:
        create_app()

    assert "offline_replay" not in str(exc_info.value)
    assert secret not in str(exc_info.value)


def test_json_logging_emits_only_allowlisted_fields() -> None:
    record = logging.LogRecord(
        name="cortexroute.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request.completed",
        args=(),
        exc_info=None,
    )
    record.__dict__["event"] = "request.completed"
    record.__dict__["request_id"] = "req-json"
    record.__dict__["credential"] = "synthetic-log-secret-42"
    RedactionFilter().filter(record)

    payload = json.loads(SafeFormatter(json_format=True).format(record))

    assert payload["event"] == "request.completed"
    assert payload["request_id"] == "req-json"
    assert "credential" not in payload
    assert "synthetic-log-secret-42" not in json.dumps(payload)
