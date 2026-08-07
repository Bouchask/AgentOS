"""FastAPI-compatible aggregated health endpoint factory."""
from __future__ import annotations
import time
from api.models import ApplicationDependencies
from schemas.response import HealthResponse

def create_health_router(dependencies: ApplicationDependencies):
    """Create a GET ``/health`` router with no application-global state."""
    from fastapi import APIRouter
    router = APIRouter(tags=["health"])
    @router.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Aggregate Orchestrator, MCP, and memory health without failing closed."""
        start = time.monotonic(); components = {"orchestrator": await dependencies.orchestrator.health_check()}
        for name, component in (("mcp", dependencies.mcp_client), ("memory", dependencies.memory)):
            if component is None: continue
            try: components[name] = await component.health_check()
            except Exception as exc: components[name] = {"status": "unhealthy", "error": str(exc)}
        healthy = all(bool(item) for item in components.values())
        return HealthResponse(status="healthy" if healthy else "degraded", components=components, latency_ms=(time.monotonic()-start)*1000)
    return router
