"""FastAPI application factory and safe lifespan."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from fastapi import FastAPI

from cortexroute import __version__
from cortexroute.api.errors import register_error_handlers
from cortexroute.api.health import router as health_router
from cortexroute.api.middleware import RequestContextMiddleware
from cortexroute.api.routes import router as api_router
from cortexroute.config import Settings, get_settings
from cortexroute.execution.service import RoutingExecutionService
from cortexroute.logging import configure_logging, emit
from cortexroute.storage import SQLiteStore

logger = logging.getLogger("cortexroute.app")


def _db_path(settings: Settings) -> Path:
    url = settings.database_url
    if url.startswith("sqlite:///"):
        p = url[len("sqlite:///") :]
        return Path(p)
    return Path("./data/cortexroute.db")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Emit lifecycle events without initializing external resources."""

    settings = cast(Settings, app.state.settings)
    configure_logging(settings.log_level, settings.app_env)
    db_path = _db_path(settings)
    store = SQLiteStore(db_path)
    app.state.store = store
    from cortexroute.routing.engine import RoutingEngine

    routing_engine = RoutingEngine()
    app.state.routing_engine = routing_engine
    app.state.execution_service = RoutingExecutionService(
        store=store, engine=routing_engine, settings=settings
    )
    emit(
        logger,
        "app.startup",
        environment=settings.app_env,
        execution_mode=settings.execution_mode,
    )
    try:
        yield
    finally:
        store.close()
        emit(
            logger,
            "app.shutdown",
            environment=settings.app_env,
            execution_mode=settings.execution_mode,
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application with injectable, prevalidated settings."""

    effective = get_settings() if settings is None else settings
    configure_logging(effective.log_level, effective.app_env)

    app = FastAPI(title="CortexRoute", version=__version__, lifespan=lifespan)
    app.state.settings = effective
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health_router)
    app.include_router(api_router, prefix="/api/v1")
    register_error_handlers(app)
    return app
