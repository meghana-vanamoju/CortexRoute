"""Consistent, value-free HTTP error envelopes."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from cortexroute.api.context import get_request_id, new_request_id
from cortexroute.api.middleware import error_payload

_STATUS_MESSAGES = {
    400: ("bad_request", "Request could not be processed."),
    401: ("unauthorized", "Authentication is required."),
    403: ("forbidden", "Request is not permitted."),
    404: ("not_found", "Resource not found."),
    405: ("method_not_allowed", "Method not allowed."),
    409: ("conflict", "Request conflicts with current state."),
}


def _current_request_id() -> str:
    return get_request_id() or new_request_id()


async def validation_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return JSONResponse(
        status_code=422,
        content=error_payload(
            "validation_error", "Request validation failed.", _current_request_id()
        ),
    )


async def http_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code, message = _STATUS_MESSAGES.get(
        exc.status_code, ("http_error", "Request could not be processed.")
    )
    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content=error_payload(code, message, _current_request_id()),
    )


async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=error_payload(
            "internal_error", "Internal server error.", _current_request_id()
        ),
    )


def register_error_handlers(app: FastAPI) -> None:
    """Register safe handlers without including submitted values."""

    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)
