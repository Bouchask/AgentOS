"""Protocol adapter tests."""
import pytest
from mcp.client import MCPClient
from mcp.registry import ToolRegistry
from mcp.transport import LocalPythonTransport
from mcp.discovery import discover_tools
from mcp.stdio_server import dispatch

@pytest.mark.asyncio
async def test_stdio_adapter_lists_and_calls_tools():
    registry = ToolRegistry(); await discover_tools(registry); client = MCPClient(registry, LocalPythonTransport(registry))
    listed = await dispatch({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, client, registry)
    called = await dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "analysis", "arguments": {"action": "classify", "text": "Is this useful?"}}}, client, registry)
    assert any(tool["name"] == "latex" for tool in listed["result"]["tools"])
    assert called["result"]["isError"] is False
