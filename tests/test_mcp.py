"""Integration-level unit tests for the dependency-injected local MCP layer."""

from __future__ import annotations

import shutil

import pytest
import pytest_asyncio

from mcp.client import MCPClient
from mcp.discovery import discover_tools
from mcp.exceptions import RegistryError
from mcp.models import HealthStatus, ToolInfo, ToolRequest, ToolResult
from mcp.registry import ToolRegistry
from mcp.transport import LocalPythonTransport


@pytest_asyncio.fixture
async def local_client() -> MCPClient:
    """Build a fully discovered local client without external services."""
    registry = ToolRegistry()
    await discover_tools(registry)
    return MCPClient(registry, LocalPythonTransport(registry))


@pytest.mark.asyncio
async def test_discovery_registers_every_built_in_tool() -> None:
    """Plugin discovery recursively finds each ``tools/<plugin>/server.py`` module."""
    registry = ToolRegistry()

    discovered = await discover_tools(registry)

    assert [tool.name for tool in discovered] == ["analysis", "filesystem", "gmail", "latex", "mongodb", "pdf", "search"]
    assert [tool.name for tool in await registry.list_tools()] == ["analysis", "filesystem", "gmail", "latex", "mongodb", "pdf", "search"]


@pytest.mark.asyncio
async def test_local_client_executes_discovered_analysis_tool(local_client: MCPClient) -> None:
    """The client, registry, transport, and server collaborate through public APIs."""
    result = await local_client.execute_tool(
        "analysis", {"action": "keywords", "text": "MCP tools provide structured context to agents."}
    )

    assert result.success is True
    assert result.tool_name == "analysis"
    assert "keywords" in result.output
    assert result.request_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "text", "expected_key", "expected_value"),
    [
        ("summary", "First sentence. Second sentence. Third sentence.", "summary", "First sentence. Second sentence."),
        ("keywords", "MCP tools give agents structured context.", "keywords", None),
        ("classify", "Can this tool classify text?", "classification", "question"),
    ],
)
async def test_analysis_tool_supports_its_public_actions(
    local_client: MCPClient,
    action: str,
    text: str,
    expected_key: str,
    expected_value: str | None,
) -> None:
    """Every documented deterministic analysis action returns its advertised shape."""
    result = await local_client.execute_tool("analysis", {"action": action, "text": text})

    assert result.success is True
    assert expected_key in result.output
    if expected_value is not None:
        assert result.output[expected_key] == expected_value


@pytest.mark.asyncio
async def test_analysis_tool_rejects_invalid_actions(local_client: MCPClient) -> None:
    """Server-level input validation returns a structured failure, not an exception."""
    result = await local_client.execute_tool("analysis", {"action": "execute", "text": "safe input"})

    assert result.success is False
    assert "action must be" in (result.error or "")


@pytest.mark.asyncio
async def test_search_tool_returns_deterministic_placeholder_result(local_client: MCPClient) -> None:
    """The search contract is usable now without making network calls."""
    result = await local_client.execute_tool("search", {"query": "  Model Context Protocol  "})

    assert result.success is True
    assert result.output["query"] == "Model Context Protocol"
    assert result.output["results"][0]["url"] == "https://example.invalid/search"
    assert result.metadata["provider"] == "dummy"


@pytest.mark.asyncio
async def test_filesystem_tool_is_read_only_and_confined_to_its_root(local_client: MCPClient) -> None:
    """Safe filesystem operations work inside the project and reject traversal."""
    read_result = await local_client.execute_tool("filesystem", {"action": "read", "path": "requirements.txt"})
    escape_result = await local_client.execute_tool("filesystem", {"action": "read", "path": "../outside.txt"})

    assert read_result.success is True
    assert "pydantic" in read_result.output["content"]
    assert escape_result.success is False
    assert "escapes the configured filesystem sandbox" in (escape_result.error or "")


@pytest.mark.asyncio
async def test_filesystem_tool_rejects_path_like_find_patterns(local_client: MCPClient) -> None:
    """Find patterns cannot be used to escape the selected directory."""
    result = await local_client.execute_tool(
        "filesystem", {"action": "find", "path": ".", "pattern": "../*.py"}
    )

    assert result.success is False
    assert "filename glob" in (result.error or "")


@pytest.mark.asyncio
async def test_mongodb_tool_is_explicitly_non_persistent(local_client: MCPClient) -> None:
    """Mock writes acknowledge their shape but never claim to have changed data."""
    query = await local_client.execute_tool("mongodb", {"operation": "query", "collection": "users", "filter": {"id": 1}})
    mutation = await local_client.execute_tool("mongodb", {"operation": "insert", "collection": "users", "document": {"id": 1}})

    assert query.success is True
    assert query.output == {"mock": True, "collection": "users", "filter": {"id": 1}, "documents": []}
    assert mutation.success is True
    assert mutation.output["mock"] is True
    assert mutation.output["applied"] is False


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected_at_the_client_boundary(local_client: MCPClient) -> None:
    """Unregistered capabilities never reach a transport or server implementation."""
    result = await local_client.execute_tool("unknown", {})

    assert result.success is False
    assert "was not found" in (result.error or "")


@pytest.mark.asyncio
async def test_disabled_tool_cannot_be_executed(local_client: MCPClient) -> None:
    """Registry enablement remains the capability-policy boundary."""
    await local_client._registry.set_enabled("search", False)

    result = await local_client.execute_tool("search", {"query": "MCP"})

    assert result.success is False
    assert "disabled" in (result.error or "")


@pytest.mark.asyncio
async def test_client_health_contains_each_discovered_server(local_client: MCPClient) -> None:
    """Health is structured, JSON-ready, and includes individual tool state."""
    health = await local_client.health_check()

    assert health["status"] in {HealthStatus.HEALTHY.value, HealthStatus.DEGRADED.value}
    assert [tool["name"] for tool in health["tools"]] == ["analysis", "filesystem", "gmail", "latex", "mongodb", "pdf", "search"]
    for tool in health["tools"]:
        if tool["name"] == "latex" and shutil.which("pdflatex") is None:
            assert tool["status"] == HealthStatus.UNHEALTHY.value
        else:
            assert tool["status"] in {HealthStatus.HEALTHY.value, HealthStatus.DEGRADED.value}


@pytest.mark.asyncio
async def test_registry_rejects_synchronous_handlers() -> None:
    """Invalid extension contracts fail at registration instead of first execution."""
    registry = ToolRegistry()

    def invalid_handler(request: ToolRequest) -> ToolResult:
        return ToolResult(success=True)

    with pytest.raises(RegistryError, match="async callable"):
        await registry.register(ToolInfo(name="invalid", description="Invalid extension."), invalid_handler)  # type: ignore[arg-type]
