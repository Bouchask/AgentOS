"""MCP capability listing and execution routes."""
from __future__ import annotations
from typing import Any
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from backend.dependencies import get_dependencies

class ToolExecutionRequest(BaseModel):
    """Validated explicit tool invocation for trusted API clients."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    arguments: dict[str, Any] = Field(default_factory=dict)

def create_tools_router():
    """Return the ``/tools`` router using the MCP client boundary, never a transport."""
    router = APIRouter(prefix="/tools", tags=["tools"])
    @router.get("")
    async def list_tools(dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """List enabled tool metadata without executing any capability."""
        return {"success": True, "data": [item.model_dump(mode="json") for item in await dependencies.registry.list_tools()], "error": None, "metadata": {}}
    @router.post("/{tool_name}")
    async def execute(tool_name: str, payload: ToolExecutionRequest, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Execute through the MCP Client's policy boundary, not a concrete transport."""
        result = await dependencies.mcp_client.execute_tool(tool_name, payload.arguments)
        return {"success": result.success, "data": result.output if result.success else None, "error": None if result.success else {"code": "tool_execution_failed", "message": result.error}, "metadata": {"request_id": result.request_id or request.headers.get("X-Request-ID"), "latency_ms": result.latency_ms, "tool_name": tool_name}}
    return router
