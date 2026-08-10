"""FastAPI application factory; this is the only HTTP composition point."""
from __future__ import annotations
from typing import Any
from config.settings import APISettings
from .lifespan import application_lifespan
from .app_logging import configure_application_logger
from .middleware import register_middleware
from .observability import RequestObservability
from .routes import create_chat_router, create_health_router, create_memory_router, create_tools_router

def create_app(settings: APISettings | None = None, *, dependency_factory: Any | None = None):
    """Create an unstarted FastAPI application with explicit, overrideable dependencies."""
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    config = settings or APISettings()
    app = FastAPI(title=config.app_name, version=config.version, debug=config.debug, lifespan=application_lifespan, docs_url="/docs", redoc_url="/redoc", openapi_url="/openapi.json")
    app.state.settings, app.state.logger = config, configure_application_logger(config.log_level)
    app.state.observability = RequestObservability(app.state.logger)
    if dependency_factory is not None: app.state.dependency_factory = dependency_factory
    register_middleware(app, config)
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Return safe consistent validation errors without framework exception internals."""
        return JSONResponse(status_code=422, content={"success": False, "data": None, "error": {"code": "validation_error", "message": "Request validation failed", "details": exc.errors()}, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": 0}})
    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        """Contain unexpected exceptions while logging diagnostics server-side only."""
        app.state.logger.exception("unhandled_request_error", extra={"request_id": request.headers.get("X-Request-ID")})
        return JSONResponse(status_code=500, content={"success": False, "data": None, "error": {"code": "internal_error", "message": "An internal error occurred."}, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": 0}})
    app.include_router(create_chat_router())
    app.include_router(create_health_router())
    app.include_router(create_tools_router())
    app.include_router(create_memory_router())
    return app
