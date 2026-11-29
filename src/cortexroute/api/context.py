"""Bounded request identity propagated through structured logs."""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar, Token

REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
REQUEST_ID_SCOPE_KEY = "cortexroute.request_id"

_request_id: ContextVar[str | None] = ContextVar("cortexroute_request_id", default=None)


def new_request_id() -> str:
    """Return a fresh UUID4 request identifier."""

    return str(uuid.uuid4())


def normalize_request_id(value: str | None) -> str:
    """Accept only bounded safe identifiers; generate a new ID otherwise."""

    if value is None:
        return new_request_id()
    candidate = value.strip()
    if not REQUEST_ID_PATTERN.fullmatch(candidate):
        return new_request_id()
    return candidate


def set_request_id(value: str) -> Token[str | None]:
    """Set the current request ID and return the reset token."""

    return _request_id.set(value)


def reset_request_id(token: Token[str | None]) -> None:
    """Reset the request ID to the previous context value."""

    _request_id.reset(token)


def get_request_id() -> str | None:
    """Return the current request ID, when a request is active."""

    return _request_id.get()
