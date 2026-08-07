"""FastAPI chat router tests; skipped until optional HTTP dependency is installed."""
import pytest
pytest.importorskip("fastapi")
from api.chat import create_chat_router
from api.models import ApplicationDependencies
class Orchestrator:
    async def process(self, request): raise AssertionError("not called during route construction")
    async def health_check(self): return {"status": "healthy"}
def test_chat_router_has_chat_route(): assert any(route.path == "/chat" for route in create_chat_router(ApplicationDependencies(Orchestrator())).routes)
