"""FastAPI lifespan composition root and graceful resource shutdown."""
from __future__ import annotations
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator, Callable
from typing import Any
from config.settings import APISettings
from .agent_runtime import build_agent_runtime
from .dependencies import BackendDependencies

DependencyFactory = Callable[[APISettings, Any], Any]

async def build_dependencies(settings: APISettings, logger: Any) -> BackendDependencies:
    """Compose production collaborators once during startup without HTTP coupling."""
    runtime = await build_agent_runtime(settings)
    return BackendDependencies(settings, logger, runtime.llm_manager, runtime.prompt_engineer, runtime.planner, runtime.registry, runtime.transport, runtime.mcp_client, runtime.memory, runtime.orchestrator, runtime.report_service, runtime.attachment_store)

@asynccontextmanager
async def application_lifespan(app: Any) -> AsyncIterator[None]:
    """Initialize resources, discover tools, wire the Orchestrator, then tear down safely."""
    settings: APISettings = app.state.settings
    logger = app.state.logger
    factory: DependencyFactory = getattr(app.state, "dependency_factory", build_dependencies)
    dependencies = factory(settings, logger)
    if hasattr(dependencies, "__await__"):
        dependencies = await dependencies
    app.state.dependencies = dependencies
    logger.info("application_started", extra={"version": settings.version})
    try:
        yield
    finally:
        close = getattr(dependencies.llm_manager, "shutdown", None)
        if close is not None: await close()
        logger.info("application_stopped")
