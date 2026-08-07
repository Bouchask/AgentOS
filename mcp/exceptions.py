"""Domain exceptions for the MCP infrastructure layer."""


class MCPError(Exception):
    """Base error for all MCP client, registry, and transport failures."""


class ToolNotFoundError(MCPError):
    """Raised when a requested tool is absent or disabled."""


class TransportError(MCPError):
    """Raised when a transport cannot communicate with a tool endpoint."""


class RegistryError(MCPError):
    """Raised when a registry operation violates its consistency contract."""


class ToolExecutionError(MCPError):
    """Raised when a discovered tool cannot safely complete a request."""


class DiscoveryError(MCPError):
    """Raised when dynamic tool discovery encounters an invalid plugin."""


class ValidationError(MCPError):
    """Raised when untrusted MCP input violates a domain validation rule."""
