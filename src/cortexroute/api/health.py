"""Application-only health endpoint with an explicitly allowlisted schema."""

from __future__ import annotations

from typing import Literal, cast

from fastapi import APIRouter, Request
from pydantic import BaseModel

from cortexroute import __version__
from cortexroute.config import Settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Allowlisted health fields; no provider or model readiness is implied."""

    status: Literal["ok"]
    service: Literal["cortexroute"]
    version: str
    environment: str
    execution_mode: str
    adaptive_routing_enabled: bool
    raw_io_logging_enabled: bool
    pii_redaction_enabled: bool
    checks: dict[str, Literal["ok"]]


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application configuration health",
)
async def health(request: Request) -> HealthResponse:
    settings = cast(Settings, request.app.state.settings)
    return HealthResponse(
        status="ok",
        service="cortexroute",
        version=__version__,
        environment=settings.app_env,
        execution_mode=settings.execution_mode,
        adaptive_routing_enabled=settings.adaptive_routing_enabled,
        raw_io_logging_enabled=settings.raw_io_logging_enabled,
        pii_redaction_enabled=settings.pii_redaction_enabled,
        checks={"configuration": "ok"},
    )
