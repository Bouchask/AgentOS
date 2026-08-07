"""MCP capability listing and execution routes."""
from __future__ import annotations
import re
from pathlib import Path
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

    @router.get("/latex/artifacts/{filename}")
    async def latex_artifact(filename: str, download: bool = False, dependencies: Any = Depends(get_dependencies)) -> Any:
        """Preview or download a compiled PDF without exposing arbitrary files."""
        from fastapi import HTTPException
        from fastapi.responses import FileResponse
        if re.fullmatch(r"[a-zA-Z0-9_-]{1,80}\.pdf", filename) is None:
            raise HTTPException(status_code=400, detail="Invalid PDF filename")
        try:
            info = await dependencies.registry.get("latex")
        except Exception as exc:
            raise HTTPException(status_code=404, detail="LaTeX tool is unavailable") from exc
        output_dir = Path(str(info.metadata.get("output_dir", Path.cwd() / "generated_pdfs"))).resolve()
        path = (output_dir / filename).resolve()
        if not path.is_relative_to(output_dir) or not path.is_file():
            raise HTTPException(status_code=404, detail="PDF artifact not found")
        disposition = "attachment" if download else "inline"
        return FileResponse(path, media_type="application/pdf", filename=filename, content_disposition_type=disposition)

    @router.get("")
    async def list_tools(dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """List enabled tool metadata without executing any capability."""
        return {"success": True, "data": [item.model_dump(mode="json") for item in await dependencies.registry.list_tools()], "error": None, "metadata": {}}
    @router.post("/{tool_name}")
    async def execute(tool_name: str, payload: ToolExecutionRequest, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Execute through the MCP Client's policy boundary, not a concrete transport."""
        result = await dependencies.mcp_client.execute_tool(tool_name, payload.arguments)
        data = result.output if result.success else None
        if tool_name == "latex" and isinstance(data, dict) and isinstance(data.get("filename"), str):
            artifact = data["filename"]
            data = {**data, "preview_url": f"/tools/latex/artifacts/{artifact}", "download_url": f"/tools/latex/artifacts/{artifact}?download=true"}
        return {"success": result.success, "data": data, "error": None if result.success else {"code": "tool_execution_failed", "message": result.error}, "metadata": {"request_id": result.request_id or request.headers.get("X-Request-ID"), "latency_ms": result.latency_ms, "tool_name": tool_name}}
    return router
