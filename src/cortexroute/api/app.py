"""FastAPI application factory and safe lifespan."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

from fastapi import FastAPI

from cortexroute import __version__
from cortexroute.api.errors import register_error_handlers
from cortexroute.api.health import router as health_router
from cortexroute.api.middleware import RequestContextMiddleware
from cortexroute.config import Settings, get_settings
from cortexroute.logging import configure_logging, emit

logger = logging.getLogger("cortexroute.app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Emit lifecycle events without initializing external resources."""

    settings = cast(Settings, app.state.settings)
    configure_logging(settings.log_level, settings.app_env)
    emit(
        logger,
        "app.startup",
        environment=settings.app_env,
        execution_mode=settings.execution_mode,
    )
    try:
        yield
    finally:
        emit(
            logger,
            "app.shutdown",
            environment=settings.app_env,
            execution_mode=settings.execution_mode,
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the Stage 2 application with injectable, prevalidated settings."""

    effective = get_settings() if settings is None else settings
    configure_logging(effective.log_level, effective.app_env)

    app = FastAPI(title="CortexRoute", version=__version__, lifespan=lifespan)
    app.state.settings = effective
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health_router)
    register_error_handlers(app)
    return app
