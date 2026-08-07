"""Dependency containers shared by FastAPI router factories."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Protocol

class OrchestratorLike(Protocol):
    """Minimal orchestration contract consumed by the HTTP boundary."""
    async def process(self, request: Any) -> Any: ...
    async def health_check(self) -> dict[str, Any]: ...

@dataclass(frozen=True, slots=True)
class ApplicationDependencies:
    """Explicit application composition root injected into API routers."""
    orchestrator: OrchestratorLike
    mcp_client: Any | None = None
    memory: Any | None = None
