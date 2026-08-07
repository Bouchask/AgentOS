"""Line-delimited JSON-RPC MCP adapter for local tool discovery.

This adapter intentionally keeps protocol I/O separate from tool handlers.  It
implements the small MCP surface needed by local clients (`initialize`,
`tools/list`, and `tools/call`) and can later be replaced by an official SDK
server without changing the registry or tool plugins.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from .client import MCPClient
from .discovery import discover_tools
from .registry import ToolRegistry
from .transport import LocalPythonTransport


async def dispatch(message: dict[str, Any], client: MCPClient, registry: ToolRegistry) -> dict[str, Any] | None:
    """Dispatch one JSON-RPC request and return a protocol response."""
    request_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "local-agent-mcp", "version": "1.0.0"}}}
    if method == "tools/list":
        tools = await registry.list_tools()
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": [{"name": item.name, "description": item.description, "inputSchema": item.input_schema} for item in tools]}}
    if method == "tools/call":
        name = params.get("name")
        result = await client.execute_tool(name, params.get("arguments", {}))
        if result.success:
            content = [{"type": "text", "text": json.dumps(result.output, default=str)}]
            return {"jsonrpc": "2.0", "id": request_id, "result": {"content": content, "isError": False}}
        return {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": result.error or "Tool execution failed"}], "isError": True}}
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


async def serve_stdio() -> None:
    """Discover local tools and serve JSON-RPC requests until stdin closes."""
    registry = ToolRegistry()
    await discover_tools(registry)
    client = MCPClient(registry, LocalPythonTransport(registry))
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            response = await dispatch(json.loads(line), client, registry)
            if response is not None:
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(exc)}}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(serve_stdio())
