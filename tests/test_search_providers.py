"""Provider and validation tests for the web-search MCP tool."""

import pytest

from mcp.models import ToolRequest
from mcp.tools.search.server import DuckDuckGoProvider, SearchToolServer, StaticSearchProvider, create_server


class FakeProvider:
    """Injected provider proving the server does not own network policy."""

    name = "fake"

    async def search(self, query, *, max_results):
        return ({"title": query, "url": "https://example.test", "snippet": f"max={max_results}"},)


@pytest.mark.asyncio
async def test_search_server_uses_injected_provider():
    """A provider result is normalized through the public ToolResult contract."""
    server = SearchToolServer(FakeProvider())
    result = await server.execute(ToolRequest(tool_name="search", arguments={"query": "MCP", "max_results": 2}, request_id="test"))

    assert result.success is True
    assert result.output["results"][0]["title"] == "MCP"
    assert result.metadata["provider"] == "fake"


@pytest.mark.asyncio
async def test_static_search_is_offline_by_default():
    """The default provider preserves deterministic, no-network development."""
    result = await SearchToolServer(StaticSearchProvider()).execute(ToolRequest(tool_name="search", arguments={"query": "MCP"}, request_id="test"))
    assert result.success is True
    assert result.metadata["provider"] == "dummy"


def test_duckduckgo_provider_rejects_non_https_endpoints():
    """Provider configuration cannot silently become an insecure HTTP client."""
    with pytest.raises(ValueError, match="HTTPS"):
        DuckDuckGoProvider(endpoint="http://example.test")


def test_factory_can_enable_open_web_provider_without_calling_network(monkeypatch):
    """Configuration selects the adapter while execution remains explicit."""
    monkeypatch.setenv("MCP_WEB_SEARCH_ENABLED", "true")
    server = create_server()
    assert server.info.metadata["provider"] == "duckduckgo"
    assert server.info.metadata["network_enabled"] is True
