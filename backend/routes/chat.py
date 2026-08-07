"""Chat route delegating requests to the injected Orchestrator."""
from __future__ import annotations
from typing import Any
from fastapi import APIRouter, Depends, Request
from agents.orchestrator import AgentRequest
from schemas.chat import ChatRequest
from backend.dependencies import get_dependencies

def create_chat_router():
    """Return the ``/chat`` API router; all work remains in the Orchestrator."""
    router = APIRouter(prefix="/chat", tags=["chat"])
    @router.post("")
    async def chat(payload: ChatRequest, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Process one validated conversation turn and normalize its API envelope."""
        result = await dependencies.orchestrator.process(AgentRequest(**payload.model_dump()))
        return {"success": result.success, "data": {"message": result.message, "model": result.model, "tool_used": result.tool_used}, "error": None if result.success else {"code": "orchestration_failed", "message": result.error}, "metadata": {"request_id": result.metadata.get("request_id", request.headers.get("X-Request-ID")), "latency_ms": result.latency * 1000, **result.metadata}}
    return router
