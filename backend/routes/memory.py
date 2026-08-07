"""Session memory routes over the injected memory-service abstraction."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, ConfigDict, Field
from backend.dependencies import get_dependencies

class MemoryAppendRequest(BaseModel):
    """Immutable request for appending a completed conversation turn."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    user_message: str = Field(min_length=1)
    assistant_message: str = Field(min_length=1)

def create_memory_router():
    """Return memory inspection and management routes."""
    from fastapi import APIRouter, Depends
    router = APIRouter(prefix="/memory", tags=["memory"])
    @router.get("/{session_id}")
    async def history(session_id: str, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Retrieve role/content history for one session."""
        return {"success": True, "data": await dependencies.memory.get_history(session_id), "error": None, "metadata": {"session_id": session_id}}
    @router.post("/{session_id}")
    async def append(session_id: str, payload: MemoryAppendRequest, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Append a caller-supplied completed turn."""
        await dependencies.memory.append_turn(session_id, user_message=payload.user_message, assistant_message=payload.assistant_message)
        return {"success": True, "data": {}, "error": None, "metadata": {"session_id": session_id}}
    @router.delete("/{session_id}")
    async def clear(session_id: str, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Clear one conversation session."""
        await dependencies.memory.clear(session_id)
        return {"success": True, "data": {}, "error": None, "metadata": {"session_id": session_id}}
    return router
