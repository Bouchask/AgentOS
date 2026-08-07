"""Injectable web-search MCP server with deterministic offline fallback."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class SearchProvider(Protocol):
    """Provider contract separating search policy from MCP transport."""

    @property
    def name(self) -> str:
        """Return a safe provider identifier for metadata and observability."""

    async def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, str]]:
        """Return normalized search results for a bounded query."""


class StaticSearchProvider:
    """Offline provider used by default for deterministic local development."""

    @property
    def name(self) -> str:
        """Identify the non-network fallback provider."""
        return "dummy"

    async def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, str]]:
        """Return a predictable result without making network calls."""
        del max_results
        return ({
            "title": "Demo search result",
            "url": "https://example.invalid/search",
            "snippet": f"Placeholder result for: {query}",
        },)


class DuckDuckGoProvider:
    """Open web-search adapter using DuckDuckGo's public Instant Answer API.

    The HTTP client is created per request and the endpoint is fixed.  This
    prevents a tool argument from turning the search capability into an
    arbitrary HTTP proxy while keeping the provider replaceable by Brave,
    SearXNG, SerpAPI, or an injected enterprise provider later.
    """

    def __init__(self, *, endpoint: str = "https://api.duckduckgo.com/", timeout_seconds: float = 10.0) -> None:
        """Configure the fixed endpoint and bounded request timeout."""
        if not endpoint.startswith("https://") or timeout_seconds <= 0:
            raise ValueError("search endpoint must use HTTPS and timeout must be positive")
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds

    @property
    def name(self) -> str:
        """Identify DuckDuckGo in tool metadata."""
        return "duckduckgo"

    async def search(self, query: str, *, max_results: int) -> Sequence[Mapping[str, str]]:
        """Query DuckDuckGo and normalize abstract/related-topic results."""
        import httpx

        params = {"q": query, "format": "json", "no_html": "1", "no_redirect": "1"}
        async with httpx.AsyncClient(timeout=self._timeout_seconds, follow_redirects=True) as client:
            response = await client.get(self._endpoint, params=params)
            response.raise_for_status()
            payload: dict[str, Any] = response.json()

        results: list[dict[str, str]] = []
        abstract = self._result(payload.get("AbstractText"), payload.get("Heading"), payload.get("AbstractURL"))
        if abstract is not None:
            results.append(abstract)
        for topic in self._topics(payload.get("RelatedTopics", [])):
            if len(results) >= max_results:
                break
            results.append(topic)
        return tuple(results)

    @staticmethod
    def _result(snippet: object, title: object, url: object) -> dict[str, str] | None:
        """Normalize one provider response entry when it contains usable text."""
        if not isinstance(snippet, str) or not snippet.strip():
            return None
        return {
            "title": str(title or "DuckDuckGo result"),
            "url": str(url or ""),
            "snippet": snippet.strip(),
        }

    def _topics(self, topics: object) -> Sequence[dict[str, str]]:
        """Flatten DuckDuckGo's nested related-topic representation."""
        if not isinstance(topics, list):
            return ()
        results: list[dict[str, str]] = []
        for item in topics:
            if isinstance(item, dict) and "Topics" in item:
                results.extend(self._topics(item["Topics"]))
                continue
            if isinstance(item, dict):
                result = self._result(item.get("Text"), item.get("Text"), item.get("FirstURL"))
                if result is not None:
                    results.append(result)
        return tuple(results)


class SearchToolServer:
    """Validate search requests and delegate them to an injected provider."""

    def __init__(self, provider: SearchProvider | None = None, *, max_query_characters: int = 4_000, default_max_results: int = 5) -> None:
        """Configure provider and resource limits without global state."""
        if max_query_characters < 1 or not 1 <= default_max_results <= 20:
            raise ValueError("search limits are invalid")
        self._provider = provider or StaticSearchProvider()
        self._max_query_characters = max_query_characters
        self._default_max_results = default_max_results

    @property
    def info(self) -> ToolInfo:
        """Expose the provider-neutral search schema and operational mode."""
        return ToolInfo(
            name="search",
            description="Search public web information through an injectable provider.",
            input_schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": self._max_query_characters},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 20},
                },
            },
            server_name="search",
            metadata={"provider": self._provider.name, "network_enabled": self._provider.name != "dummy", "future_providers": ["Brave", "SearXNG", "SerpAPI"]},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Validate a bounded query, invoke the provider, and normalize output."""
        query = request.arguments.get("query")
        max_results = request.arguments.get("max_results", self._default_max_results)
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, tool_name="search", error="'query' must be a non-empty string")
        if len(query.strip()) > self._max_query_characters:
            return ToolResult(success=False, tool_name="search", error="'query' exceeds the configured character limit")
        if not isinstance(max_results, int) or isinstance(max_results, bool) or not 1 <= max_results <= 20:
            return ToolResult(success=False, tool_name="search", error="'max_results' must be an integer from 1 to 20")
        try:
            results = await self._provider.search(query.strip(), max_results=max_results)
            return ToolResult(success=True, tool_name="search", output={"query": query.strip(), "results": [dict(result) for result in results][:max_results]}, metadata={"provider": self._provider.name})
        except Exception as exc:  # Provider failures become structured MCP failures.
            return ToolResult(success=False, tool_name="search", error=f"Search provider failed: {exc}", metadata={"provider": self._provider.name})

    async def health_check(self) -> ToolHealth:
        """Report configuration health without triggering a live web request."""
        return ToolHealth(name="search", status=HealthStatus.HEALTHY, metadata={"provider": self._provider.name, "network_enabled": self._provider.name != "dummy"})


def create_server() -> SearchToolServer:
    """Create the provider selected by environment without hardcoding it in the planner."""
    enabled = os.getenv("MCP_WEB_SEARCH_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return SearchToolServer()
    timeout = float(os.getenv("MCP_WEB_SEARCH_TIMEOUT", "10"))
    return SearchToolServer(DuckDuckGoProvider(timeout_seconds=timeout))
