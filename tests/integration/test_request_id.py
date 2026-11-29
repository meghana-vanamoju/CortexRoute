"""Request identity, context isolation, and exception-path tests."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from cortexroute.api.context import REQUEST_ID_PATTERN, get_request_id
from cortexroute.api.middleware import RequestContextMiddleware

SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")


async def _context_endpoint(request: Request) -> JSONResponse:
    assert request.url.path == "/context"
    return JSONResponse({"request_id": get_request_id()})


async def _failing_endpoint(request: Request) -> JSONResponse:
    raise RuntimeError("synthetic-secret-exception-value")


def _app() -> Starlette:
    return Starlette(
        routes=[
            Route("/context", _context_endpoint),
            Route("/failure", _failing_endpoint),
        ],
        middleware=[Middleware(RequestContextMiddleware)],
    )


def _get(path: str, headers: dict[str, str] | None = None) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get(path, headers=headers)

    return asyncio.run(run())


def test_request_id_generated_validated_and_returned() -> None:
    generated = _get("/context")
    generated_id = generated.headers["X-Request-ID"]
    assert SAFE_REQUEST_ID.fullmatch(generated_id)
    assert generated.json()["request_id"] == generated_id

    supplied = "trace.valid-id_1"
    echoed = _get("/context", {"X-Request-ID": supplied})
    assert echoed.headers["X-Request-ID"] == supplied
    assert echoed.json()["request_id"] == supplied

    replaced = _get("/context", {"X-Request-ID": "bad id!"})
    replacement_id = replaced.headers["X-Request-ID"]
    assert replacement_id != "bad id!"
    assert SAFE_REQUEST_ID.fullmatch(replacement_id)
    assert replaced.json()["request_id"] == replacement_id
    assert replacement_id != generated_id


def test_concurrent_request_contexts_are_isolated() -> None:
    supplied_ids = ["alpha.1", "beta.2", "gamma.3"]

    async def run() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            responses: list[httpx.Response] = list(
                await asyncio.gather(
                    *(
                        client.get("/context", headers={"X-Request-ID": request_id})
                        for request_id in supplied_ids
                    )
                )
            )
            return responses

    responses = asyncio.run(run())
    for request_id, response in zip(supplied_ids, responses, strict=True):
        assert response.headers["X-Request-ID"] == request_id
        assert response.json()["request_id"] == request_id


def test_exception_path_is_generic_and_keeps_request_id() -> None:
    response = _get("/failure", {"X-Request-ID": "failure.1"})

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "failure.1"
    expected: dict[str, Any] = {
        "error": {
            "code": "internal_error",
            "message": "Internal server error.",
            "request_id": "failure.1",
        }
    }
    assert response.json() == expected
    assert "synthetic-secret-exception-value" not in response.text


def test_request_id_pattern_is_bounded() -> None:
    assert REQUEST_ID_PATTERN.fullmatch("a" * 64)
    assert REQUEST_ID_PATTERN.fullmatch("a" * 65) is None
    assert REQUEST_ID_PATTERN.fullmatch("bad id") is None
