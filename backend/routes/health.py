"""Readiness route aggregating injected component health."""
from __future__ import annotations
import time
from typing import Any
from backend.dependencies import get_dependencies

def create_health_router():
    """Return the ``/health`` API router."""
    from fastapi import APIRouter, Depends
    router = APIRouter(tags=["health"])
    @router.get("/health")
    async def health(dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Report application, agent, MCP, transport, memory, and tool health."""
        start = time.monotonic()
        orchestrator = await dependencies.orchestrator.health_check()
        mcp = await dependencies.mcp_client.health_check()
        data = {"application": "healthy", "version": dependencies.settings.version, "orchestrator": orchestrator, "mcp": mcp, "memory": await dependencies.memory.health_check()}
        return {"success": True, "data": data, "error": None, "metadata": {"latency_ms": (time.monotonic()-start)*1000}}
    return router
