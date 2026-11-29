"""HTTP error envelope and request ID regression tests."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

from cortexroute.api.app import create_app
from cortexroute.config import Settings


class EchoBody(BaseModel):
    value: int


class EchoResponse(BaseModel):
    value: int


def _settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


def _build_app() -> FastAPI:
    app = create_app(_settings())

    @app.post("/echo", response_model=EchoResponse)
    async def echo(body: EchoBody) -> EchoResponse:
        return EchoResponse(value=body.value)

    @app.get("/ok")
    async def ok() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/explode")
    async def explode() -> dict[str, bool]:
        raise RuntimeError("synthetic-sensitive-exception")

    return app


def _request(
    app: FastAPI,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.request(method, path, headers=headers, json=json_body)

    return asyncio.run(run())


def _assert_envelope(response: httpx.Response, code: str, message: str) -> str:
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == code
    assert body["error"]["message"] == message
    request_id = str(body["error"]["request_id"])
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", request_id)
    assert response.headers["X-Request-ID"] == request_id
    return request_id


def test_validation_error_is_generic_and_request_scoped() -> None:
    response = _request(
        _build_app(),
        "POST",
        "/echo",
        headers={"X-Request-ID": "validation.1"},
        json_body={"value": "bad", "secret": "synthetic-validation-secret"},
    )

    assert response.status_code == 422
    request_id = _assert_envelope(
        response, "validation_error", "Request validation failed."
    )
    assert request_id == "validation.1"
    assert "synthetic-validation-secret" not in response.text
    assert "bad" not in response.text


def test_not_found_and_method_not_allowed_keep_status_and_headers() -> None:
    app = _build_app()

    missing = _request(app, "GET", "/missing")
    assert missing.status_code == 404
    _assert_envelope(missing, "not_found", "Resource not found.")

    wrong_method = _request(app, "POST", "/ok")
    assert wrong_method.status_code == 405
    assert "GET" in wrong_method.headers["allow"]
    _assert_envelope(wrong_method, "method_not_allowed", "Method not allowed.")


def test_unexpected_exception_is_generic_and_request_scoped() -> None:
    response = _request(
        _build_app(),
        "GET",
        "/explode",
        headers={"X-Request-ID": "failure.42"},
    )

    assert response.status_code == 500
    request_id = _assert_envelope(response, "internal_error", "Internal server error.")
    assert request_id == "failure.42"
    assert "synthetic-sensitive-exception" not in response.text
