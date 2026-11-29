"""Standard-library structured logging with explicit field allowlisting."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

ALLOWED_EVENTS = frozenset(
    {
        "app.startup",
        "app.shutdown",
        "configuration.invalid",
        "request.started",
        "request.completed",
        "request.failed",
        "error.unhandled",
    }
)
ALLOWED_FIELDS = frozenset(
    {
        "event",
        "message",
        "request_id",
        "duration_ms",
        "status_code",
        "method",
        "environment",
        "execution_mode",
    }
)
_HANDLER_MARKER = "_cortexroute_managed_handler"
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(?:[a-z0-9]+[_-])?(api[_-]?key|access[_-]?token|token|secret|password|authorization)\b"
    r"\s*[:=]\s*([^\s,;\"']+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_TOKEN_LITERALS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{8,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{10,}\b"),
    re.compile(r"\bxoxb-[A-Za-z0-9-]{8,}\b"),
)


def sanitize_text(value: object) -> str:
    """Defense-in-depth redaction for free-form diagnostic text."""

    text = str(value)
    text = _BEARER_TOKEN.sub("Bearer <redacted>", text)
    text = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}=<redacted>", text)
    for pattern in _TOKEN_LITERALS:
        text = pattern.sub("<redacted>", text)
    return text


class RedactionFilter(logging.Filter):
    """Remove unsanitized messages, exception text, and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg is not None:
            message = record.getMessage() if record.args else str(record.msg)
            record.msg = sanitize_text(message)
            record.args = ()
        record.exc_info = None
        record.exc_text = None
        return True


class SafeFormatter(logging.Formatter):
    """Render only allowlisted fields from a log record."""

    def __init__(self, *, json_format: bool) -> None:
        super().__init__()
        self._json_format = json_format

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
        }
        extra = getattr(record, "__dict__", {})
        for field in sorted(ALLOWED_FIELDS):
            if field in extra and extra[field] is not None:
                payload[field] = sanitize_text(extra[field])
        if "message" not in payload and record.msg is not None:
            payload["message"] = sanitize_text(record.getMessage())

        if self._json_format:
            return json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return " ".join(f"{key}={value}" for key, value in payload.items())


def configure_logging(level: str, environment: str) -> None:
    """Install exactly one managed root handler without duplicating handlers."""

    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(SafeFormatter(json_format=environment != "dev"))
    handler.addFilter(RedactionFilter())
    setattr(handler, _HANDLER_MARKER, True)
    root.addHandler(handler)
    root.setLevel(logging.getLevelNamesMapping()[level.upper()])


def emit(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: object,
) -> None:
    """Emit an allowlisted structured event with sanitized field values."""

    if event not in ALLOWED_EVENTS:
        raise ValueError("Unsupported structured log event.")
    safe_fields: dict[str, object] = {"event": event}
    for name, value in fields.items():
        if name in ALLOWED_FIELDS and name != "event":
            safe_fields[name] = value
    logger.log(level, event, extra=safe_fields)
