"""Gmail-shaped MCP server that never accesses an account without OAuth."""

from __future__ import annotations

from typing import Any, Protocol

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class GmailProvider(Protocol):
    """Provider boundary for Google Gmail API or another mail backend."""

    @property
    def name(self) -> str:
        """Return a provider identifier for metadata."""

    async def execute(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute an authorized mail operation."""


class UnconfiguredGmailProvider:
    """Safe local provider used until OAuth credentials are explicitly wired."""

    @property
    def name(self) -> str:
        """Identify the non-network provider."""
        return "mock"

    async def execute(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return a truthful no-op response without touching a mailbox."""
        del arguments
        return {
            "configured": False,
            "operation": operation,
            "applied": False,
            "messages": [],
            "message": "Gmail OAuth is not configured; no external mailbox was accessed.",
        }


class GmailToolServer:
    """Validate Gmail-shaped operations and delegate to an injected provider."""

    _operations = {"search", "read", "send", "draft"}

    def __init__(self, provider: GmailProvider | None = None) -> None:
        """Configure a provider; defaults to a safe non-network implementation."""
        self._provider = provider or UnconfiguredGmailProvider()

    @property
    def info(self) -> ToolInfo:
        """Expose the operation contract without exposing credentials."""
        return ToolInfo(
            name="gmail",
            description="Search, read, draft, or send Gmail through an authorized provider.",
            input_schema={
                "type": "object",
                "required": ["operation"],
                "properties": {
                    "operation": {"enum": sorted(self._operations)},
                    "query": {"type": "string", "maxLength": 4_000},
                    "to": {"type": "string", "maxLength": 320},
                    "subject": {"type": "string", "maxLength": 500},
                    "body": {"type": "string", "maxLength": 20_000},
                },
            },
            server_name="gmail",
            metadata={"provider": self._provider.name, "oauth_required": True, "mutations_enabled": self._provider.name != "mock"},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Validate an operation and return a safe structured provider result."""
        operation = request.arguments.get("operation")
        if operation not in self._operations:
            return ToolResult(success=False, tool_name="gmail", error="operation must be search, read, draft, or send")
        if operation in {"search", "read"} and request.arguments.get("query") is not None and not isinstance(request.arguments.get("query"), str):
            return ToolResult(success=False, tool_name="gmail", error="query must be a string")
        if operation in {"send", "draft"}:
            for field in ("to", "subject", "body"):
                value = request.arguments.get(field)
                if value is not None and (not isinstance(value, str) or len(value) > {"to": 320, "subject": 500, "body": 20_000}[field]):
                    return ToolResult(success=False, tool_name="gmail", error=f"{field} must be a bounded string")
        try:
            output = await self._provider.execute(operation, dict(request.arguments))
            return ToolResult(success=True, tool_name="gmail", output=output, metadata={"provider": self._provider.name})
        except Exception as exc:
            return ToolResult(success=False, tool_name="gmail", error=f"Gmail provider failed: {exc}", metadata={"provider": self._provider.name})

    async def health_check(self) -> ToolHealth:
        """Expose degraded status until an OAuth-backed provider is configured."""
        configured = self._provider.name != "mock"
        return ToolHealth(name="gmail", status=HealthStatus.HEALTHY if configured else HealthStatus.DEGRADED, message=None if configured else "Gmail OAuth provider is not configured.", metadata={"provider": self._provider.name, "oauth_required": True})


def create_server() -> GmailToolServer:
    """Create a safe Gmail capability; OAuth providers can be injected at composition time."""
    return GmailToolServer()
