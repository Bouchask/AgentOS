"""Session memory routes over the injected memory-service abstraction."""
from __future__ import annotations
from typing import Any
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from backend.dependencies import get_dependencies

class MemoryAppendRequest(BaseModel):
    """Immutable request for appending a completed conversation turn."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    user_message: str = Field(min_length=1)
    assistant_message: str = Field(min_length=1)

def create_memory_router():
    """Return memory inspection and management routes."""
    router = APIRouter(prefix="/memory", tags=["memory"])

    def scoped(session_id: str, request: Request) -> str:
        """Namespace session identifiers by authenticated tenant."""
        tenant = getattr(getattr(request, "state", None), "tenant", None)
        return f"{tenant.tenant_id}:{session_id}" if tenant is not None else session_id

    def visible_sessions(session_ids: Any, request: Request) -> list[str]:
        """Filter tenant-prefixed storage keys and expose public session IDs."""
        tenant = getattr(getattr(request, "state", None), "tenant", None)
        values = [str(session_id) for session_id in session_ids]
        if tenant is None:
            return values
        prefix = f"{tenant.tenant_id}:"
        return [session_id.removeprefix(prefix) for session_id in values if session_id.startswith(prefix)]

    @router.get("")
    async def sessions(request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """List sessions visible to the authenticated tenant."""
        values = visible_sessions(await dependencies.memory.sessions(), request)
        return {"success": True, "data": values, "error": None, "metadata": {"count": len(values)}}

    @router.get("/{session_id}")
    async def history(session_id: str, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Retrieve role/content history for one session."""
        return {"success": True, "data": await dependencies.memory.get_history(scoped(session_id, request)), "error": None, "metadata": {"session_id": session_id}}
    @router.post("/{session_id}")
    async def append(session_id: str, payload: MemoryAppendRequest, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Append a caller-supplied completed turn."""
        await dependencies.memory.append_turn(scoped(session_id, request), user_message=payload.user_message, assistant_message=payload.assistant_message)
        return {"success": True, "data": {}, "error": None, "metadata": {"session_id": session_id}}
    @router.delete("/{session_id}")
    async def clear(session_id: str, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Clear one conversation session."""
        await dependencies.memory.clear(scoped(session_id, request))
        return {"success": True, "data": {}, "error": None, "metadata": {"session_id": session_id}}
    return router
