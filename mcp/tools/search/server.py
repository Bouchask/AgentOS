"""Dummy search server with a future-compatible MCP server factory."""

from __future__ import annotations

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class SearchToolServer:
    """Return deterministic placeholder search results without network access."""

    @property
    def info(self) -> ToolInfo:
        """Expose public capability metadata for discovery and planners."""
        return ToolInfo(
            name="search",
            description="Search current public information using a configured provider.",
            input_schema={"type": "object", "required": ["query"], "properties": {"query": {"type": "string", "minLength": 1}}},
            server_name="search",
            metadata={"provider": "dummy", "future_providers": ["Brave", "SerpAPI", "DuckDuckGo"]},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Validate a query and return deterministic data suitable for unit tests."""
        query = request.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, tool_name="search", error="'query' must be a non-empty string")
        return ToolResult(
            success=True,
            tool_name="search",
            output={"query": query.strip(), "results": [{"title": "Demo search result", "url": "https://example.invalid/search", "snippet": f"Placeholder result for: {query.strip()}"}]},
            metadata={"provider": "dummy"},
        )

    async def health_check(self) -> ToolHealth:
        """Report local dummy-server availability."""
        return ToolHealth(name="search", status=HealthStatus.HEALTHY)


def create_server() -> SearchToolServer:
    """Factory discovered by the MCP plugin loader."""
    return SearchToolServer()
