"""Health endpoint schema and safety tests."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx
from fastapi import FastAPI

from cortexroute import __version__
from cortexroute.api.app import create_app
from cortexroute.config import Settings


def _settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


def _get(app: FastAPI, path: str) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get(path)

    return asyncio.run(run())


def test_health_response_is_allowlisted_and_secret_free() -> None:
    app = create_app(_settings(groq_api_key="synthetic-health-secret-42"))

    response = _get(app, "/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "cortexroute",
        "version": __version__,
        "environment": "dev",
        "execution_mode": "simulation",
        "adaptive_routing_enabled": False,
        "raw_io_logging_enabled": False,
        "pii_redaction_enabled": True,
        "checks": {"configuration": "ok"},
    }
    assert "synthetic-health-secret-42" not in response.text
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", response.headers["X-Request-ID"])
