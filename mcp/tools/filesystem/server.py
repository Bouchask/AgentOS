"""Read-only, root-confined filesystem MCP server."""

from __future__ import annotations

import os
from pathlib import Path

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class FilesystemToolServer:
    """Provide safe read/list/find operations within one injected directory root."""

    def __init__(self, root: Path | None = None, max_read_bytes: int = 256_000) -> None:
        """Set an explicit filesystem sandbox; writes are intentionally absent."""
        self._root = (root or Path.cwd()).resolve()
        self._max_read_bytes = max_read_bytes

    @property
    def info(self) -> ToolInfo:
        """Expose only read-only sandboxed operations."""
        return ToolInfo(
            name="filesystem",
            description="Safely read, list, and find files inside a configured sandbox.",
            input_schema={"type": "object", "required": ["action"], "properties": {"action": {"enum": ["read", "list", "find"]}, "path": {"type": "string"}, "pattern": {"type": "string"}}},
            server_name="filesystem",
            metadata={"read_only": True},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Perform one safe operation after resolving the path inside the sandbox."""
        action = request.arguments.get("action")
        try:
            path = self._resolve(request.arguments.get("path", "."))
            if action == "list":
                if not path.is_dir():
                    raise ValueError("list requires a directory")
                return ToolResult(success=True, tool_name="filesystem", output={"path": str(path.relative_to(self._root)), "entries": sorted(item.name for item in path.iterdir())})
            if action == "read":
                if not path.is_file():
                    raise ValueError("read requires a file")
                if path.stat().st_size > self._max_read_bytes:
                    raise ValueError("file exceeds configured read limit")
                return ToolResult(success=True, tool_name="filesystem", output={"path": str(path.relative_to(self._root)), "content": path.read_text(encoding="utf-8")})
            if action == "find":
                if not path.is_dir():
                    raise ValueError("find requires a directory")
                pattern = request.arguments.get("pattern", "*")
                if not isinstance(pattern, str) or "/" in pattern or "\\" in pattern:
                    raise ValueError("pattern must be a filename glob, not a path")
                return ToolResult(success=True, tool_name="filesystem", output={"matches": sorted(str(item.relative_to(self._root)) for item in path.rglob(pattern) if item.is_file())[:200]})
            raise ValueError("action must be one of: read, list, find")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return ToolResult(success=False, tool_name="filesystem", error=str(exc))

    async def health_check(self) -> ToolHealth:
        """Verify the configured sandbox remains a readable directory."""
        status = HealthStatus.HEALTHY if self._root.is_dir() else HealthStatus.UNHEALTHY
        return ToolHealth(name="filesystem", status=status, metadata={"root": str(self._root)})

    def _resolve(self, relative_path: object) -> Path:
        """Resolve a relative path and reject absolute and traversal attempts."""
        if not isinstance(relative_path, str):
            raise ValueError("path must be a string")
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise ValueError("absolute paths are not allowed")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise ValueError("path escapes the configured filesystem sandbox")
        return resolved


def create_server() -> FilesystemToolServer:
    """Create the default sandboxed server for automatic discovery."""
    return FilesystemToolServer(root=Path(os.getenv("MCP_FILESYSTEM_ROOT", Path.cwd())))
