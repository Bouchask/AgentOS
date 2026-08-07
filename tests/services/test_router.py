"""Model routing tests."""
from dataclasses import dataclass
from services.router import ModelRouter
@dataclass
class Plan: preferred_model: str; metadata: dict
def test_router_selects_registered_provider():
    provider = object(); router = ModelRouter({"qwen": provider})
    assert router.route(Plan("qwen", {})) is provider
