"""Shared pytest fixtures for independent, environment-safe tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from cortexroute.config import get_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_TEMPLATE = REPO_ROOT / ".env.example"


def _template_names() -> tuple[str, ...]:
    names: list[str] = []
    for line in ENV_TEMPLATE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        names.append(stripped.split("=", 1)[0].strip())
    return tuple(names)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove developer environment values before every test."""

    for name in _template_names():
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
