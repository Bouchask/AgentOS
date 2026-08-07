"""FastAPI-compatible chat endpoint factory."""
from __future__ import annotations
import json
from collections.abc import AsyncIterator
from api.models import ApplicationDependencies
from schemas.chat import ChatRequest, ChatResponse
from schemas.response import ErrorResponse

def create_chat_router(dependencies: ApplicationDependencies):
    """Create an isolated POST ``/chat`` router from injected application services.

    FastAPI is imported here rather than at package import time so core services
    remain importable in worker processes that do not host HTTP endpoints.
    """
    from fastapi import APIRouter
    from fastapi.responses import JSONResponse, StreamingResponse
    from agents.orchestrator import AgentRequest
    router = APIRouter(tags=["chat"])
    @router.post("/chat", response_model=ChatResponse | ErrorResponse)
    async def chat(request: ChatRequest):
        """Delegate exactly one validated turn to the Orchestrator."""
        response = await dependencies.orchestrator.process(AgentRequest(**request.model_dump()))
        request_id = response.metadata.get("request_id") if getattr(response, "metadata", None) else None
        if not response.success:
            return JSONResponse(status_code=502, content=ErrorResponse(error=response.error or "orchestration failed", request_id=request_id).model_dump())
        payload = ChatResponse(success=True, message=response.message, model=response.model, tool_used=response.tool_used, latency_ms=response.latency * 1000, request_id=request_id, metadata=response.metadata)
        if not request.stream: return payload
        async def events() -> AsyncIterator[str]:
            yield f"data: {json.dumps(payload.model_dump(mode='json'))}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    return router
