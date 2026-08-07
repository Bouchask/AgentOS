"""Route factories kept thin over application services."""
from .chat import create_chat_router
from .health import create_health_router
from .memory import create_memory_router
from .tools import create_tools_router
__all__ = ["create_chat_router", "create_health_router", "create_memory_router", "create_tools_router"]
