"""Mock MongoDB server with no database driver or network connection."""

from __future__ import annotations

from typing import Any

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class MongoDBToolServer:
    """Return clearly labelled mock responses for future database operations.

    The server validates operation shapes but intentionally never connects to a
    database or mutates data.  This keeps local development and tests safe.
    """

    @property
    def info(self) -> ToolInfo:
        """Expose planned MongoDB operations as a mock-only capability."""
        return ToolInfo(
            name="mongodb",
            description="Mock MongoDB query and mutation interface; no database connection.",
            input_schema={"type": "object", "required": ["operation", "collection"], "properties": {"operation": {"enum": ["query", "insert", "update", "delete"]}, "collection": {"type": "string", "minLength": 1}, "filter": {"type": "object"}, "document": {"type": "object"}}},
            server_name="mongodb",
            metadata={"mode": "mock", "mutations_enabled": False},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Validate a mock database request and return a non-persistent result."""
        operation = request.arguments.get("operation")
        collection = request.arguments.get("collection")
        if operation not in {"query", "insert", "update", "delete"}:
            return ToolResult(success=False, tool_name="mongodb", error="operation must be query, insert, update, or delete")
        if not isinstance(collection, str) or not collection.strip():
            return ToolResult(success=False, tool_name="mongodb", error="collection must be a non-empty string")
        if operation == "query":
            filter_value = request.arguments.get("filter", {})
            if not isinstance(filter_value, dict):
                return ToolResult(success=False, tool_name="mongodb", error="filter must be an object")
            output: dict[str, Any] = {"mock": True, "collection": collection, "filter": filter_value, "documents": []}
        else:
            output = {"mock": True, "operation": operation, "collection": collection, "applied": False, "message": "Mutations are disabled in the mock server."}
        return ToolResult(success=True, tool_name="mongodb", output=output)

    async def health_check(self) -> ToolHealth:
        """Report that the mock capability is available without a database."""
        return ToolHealth(name="mongodb", status=HealthStatus.HEALTHY, metadata={"mode": "mock"})


def create_server() -> MongoDBToolServer:
    """Factory used by automatic MCP discovery."""
    return MongoDBToolServer()
