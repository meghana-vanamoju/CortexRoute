"""Safe lifespan behavior tests."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import sqlite3
from pathlib import Path
from typing import Any, NoReturn

import httpx
import pytest

from cortexroute.api.app import create_app
from cortexroute.config import Settings


def _forbid(*args: Any, **kwargs: Any) -> NoReturn:
    raise AssertionError("Unexpected startup side effect")


def _settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


def test_lifespan_logs_once_without_external_side_effects(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(socket.socket, "connect", _forbid)
    monkeypatch.setattr(sqlite3, "connect", _forbid)
    monkeypatch.setattr(httpx.Client, "request", _forbid)
    monkeypatch.setattr(httpx.AsyncClient, "request", _forbid)
    monkeypatch.setattr(os, "makedirs", _forbid)
    monkeypatch.setattr(Path, "mkdir", _forbid)

    app = create_app(_settings())

    async def run_lifespan() -> None:
        async with app.router.lifespan_context(app):
            pass

    with caplog.at_level(logging.INFO, logger="cortexroute.app"):
        asyncio.run(run_lifespan())

    events = [record.__dict__.get("event") for record in caplog.records]
    assert events.count("app.startup") == 1
    assert events.count("app.shutdown") == 1
