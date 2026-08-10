"""Explicit dependency container used by lifespan and route factories."""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Any
from config.settings import APISettings

try:  # Keep the core composition modules importable before API dependencies install.
    from fastapi import Request
except ImportError:  # pragma: no cover - FastAPI is required by the deployed API.
    Request = Any  # type: ignore[misc,assignment]

@dataclass(slots=True)
class BackendDependencies:
    """Lifecycle-owned application collaborators; never a module-level singleton."""
    settings: APISettings
    logger: logging.Logger
    llm_manager: Any
    prompt_engineer: Any
    planner: Any
    registry: Any
    transport: Any
    mcp_client: Any
    memory: Any
    orchestrator: Any
    report_service: Any | None = None
    attachment_store: Any | None = None

def get_dependencies(request: Request) -> BackendDependencies:
    """Resolve initialized dependencies from FastAPI application state.

    Raises:
        RuntimeError: If a route is called before lifespan startup completed.
    """
    dependencies = getattr(request.app.state, "dependencies", None)
    if dependencies is None: raise RuntimeError("Application dependencies are not initialized")
    return dependencies
