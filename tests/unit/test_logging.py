"""Structured logging and redaction regression tests."""

from __future__ import annotations

import io
import logging

import pytest

from cortexroute.logging import (
    RedactionFilter,
    SafeFormatter,
    configure_logging,
    emit,
    sanitize_text,
)

MANAGED_HANDLER = "_cortexroute_managed_handler"


def _capture_logger(name: str) -> tuple[logging.Logger, io.StringIO, logging.Handler]:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(SafeFormatter(json_format=False))
    handler.addFilter(RedactionFilter())
    logger.handlers.clear()
    logger.addHandler(handler)
    return logger, stream, handler


def test_sanitize_text_masks_common_secret_shapes() -> None:
    text = "groq_api_key=synthetic-secret-42 Authorization: Bearer abcdefghijklmnop"
    cleaned = sanitize_text(text)

    assert "synthetic-secret-42" not in cleaned
    assert "abcdefghijklmnop" not in cleaned
    assert "<redacted>" in cleaned


def test_emit_uses_allowlisted_fields_only() -> None:
    logger, stream, handler = _capture_logger("cortexroute.test.allowlist")
    try:
        emit(
            logger,
            "request.completed",
            request_id="req-1",
            credential="synthetic-secret-42",
        )
        output = stream.getvalue()
        assert "req-1" in output
        assert "credential" not in output
        assert "synthetic-secret-42" not in output
    finally:
        logger.removeHandler(handler)


def test_formatter_never_emits_exception_text() -> None:
    logger, stream, handler = _capture_logger("cortexroute.test.exception")
    try:
        logger.error("failed", exc_info=RuntimeError("synthetic-secret-42"))
        output = stream.getvalue()
        assert "synthetic-secret-42" not in output
        assert "Traceback" not in output
    finally:
        logger.removeHandler(handler)


def test_configure_logging_is_idempotent() -> None:
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        configure_logging("INFO", "dev")
        configure_logging("INFO", "dev")
        managed = [
            handler
            for handler in root.handlers
            if getattr(handler, MANAGED_HANDLER, False)
        ]
        assert len(managed) == 1
        assert root.level == logging.INFO
    finally:
        for handler in list(root.handlers):
            if handler not in original_handlers:
                root.removeHandler(handler)
        root.handlers[:] = original_handlers
        root.setLevel(original_level)


def test_unknown_event_is_rejected() -> None:
    logger, _stream, handler = _capture_logger("cortexroute.test.events")
    try:
        with pytest.raises(ValueError, match="Unsupported structured log event"):
            emit(logger, "unapproved.event")
    finally:
        logger.removeHandler(handler)
