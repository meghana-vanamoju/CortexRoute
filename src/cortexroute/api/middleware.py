"""Pure ASGI middleware for bounded request identity and safe request logs."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from cortexroute.api.context import (
    REQUEST_ID_SCOPE_KEY,
    get_request_id,
    normalize_request_id,
    reset_request_id,
    set_request_id,
)
from cortexroute.logging import emit

logger = logging.getLogger("cortexroute.request")


def error_payload(code: str, message: str, request_id: str) -> dict[str, Any]:
    """Build the shared, value-free error envelope."""

    return {"error": {"code": code, "message": message, "request_id": request_id}}


class RequestContextMiddleware:
    """Set and propagate a safe request ID without relying on task locals alone."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied = Headers(scope=scope).get("x-request-id")
        request_id = normalize_request_id(supplied)
        token = set_request_id(request_id)
        scope[REQUEST_ID_SCOPE_KEY] = request_id
        started = time.perf_counter()
        status_code: int | None = None
        response_started = False
        method = str(scope.get("method", "UNKNOWN"))

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
            await send(message)

        emit(logger, "request.started", request_id=request_id, method=method)
        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:  # noqa: BLE001 - all downstream failures must be contained
            emit(
                logger,
                "request.failed",
                level=logging.ERROR,
                request_id=get_request_id() or request_id,
                method=method,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
            )
            if not response_started:
                await self._send_internal_error(send_with_request_id, request_id)
            return
        else:
            event = (
                "request.failed"
                if status_code is not None and status_code >= 500
                else "request.completed"
            )
            emit(
                logger,
                event,
                request_id=request_id,
                method=method,
                status_code=status_code,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        finally:
            reset_request_id(token)
            scope.pop(REQUEST_ID_SCOPE_KEY, None)

    @staticmethod
    async def _send_internal_error(send: Send, request_id: str) -> None:
        body = json.dumps(
            error_payload("internal_error", "Internal server error.", request_id),
            separators=(",", ":"),
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def request_id_from_scope(scope: dict[str, Any]) -> str | None:
    """Read the request ID recorded for the active ASGI scope."""

    value = scope.get(REQUEST_ID_SCOPE_KEY)
    return value if isinstance(value, str) else None
