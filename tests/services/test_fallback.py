"""Model failover tests."""
import pytest
from types import SimpleNamespace
from services.fallback import ModelFallbackClient

class Manager:
    def __init__(self): self.calls = []
    async def chat(self, prompt, **kwargs):
        self.calls.append(kwargs.get("model_name")); return SimpleNamespace(success=len(self.calls) > 1, model=kwargs.get("model_name"), error="down")
    async def health_check(self): return True
    async def shutdown(self): pass

@pytest.mark.asyncio
async def test_failed_primary_uses_fallback_model():
    manager = Manager(); result = await ModelFallbackClient(manager).chat("hello", model_name="creative")
    assert result.success is True; assert manager.calls == ["creative", "qwen2.5:3b"]
