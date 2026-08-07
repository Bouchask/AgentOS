"""Application startup tests; FastAPI is an optional runtime dependency in this environment."""
import pytest
pytest.importorskip("fastapi")
from backend.app import create_app
from config.settings import APISettings
def test_factory_registers_openapi_and_routes():
    app = create_app(APISettings(environment="test") if False else APISettings())
    assert app.openapi_url == "/openapi.json"
    paths = {route.path for route in app.routes if hasattr(route, "path")}
    paths.update(path for router in app.router.routes if hasattr(router, "original_router") for path in (route.path for route in router.original_router.routes))
    assert {"/chat", "/chat/upload", "/health", "/tools", "/memory", "/memory/{session_id}"}.issubset(paths)
