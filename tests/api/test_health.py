"""FastAPI health router tests; skipped until optional HTTP dependency is installed."""
import pytest
pytest.importorskip("fastapi")
from api.health import create_health_router
from api.models import ApplicationDependencies
class Orchestrator:
    async def process(self, request): raise AssertionError
    async def health_check(self): return {"status": "healthy"}
def test_health_router_has_health_route(): assert any(route.path == "/health" for route in create_health_router(ApplicationDependencies(Orchestrator())).routes)
