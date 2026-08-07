"""Unit tests for the injected Ollama adapter."""
import pytest
from llm.base import ChatMessage, ProviderConfig
from llm.ollama import OllamaProvider
class FakeClient:
    async def chat(self, **kwargs): return {"message": {"content": "reply"}}
    async def generate(self, **kwargs): return {"response": "generated"}
    async def list(self): return {"models": []}
@pytest.mark.asyncio
async def test_ollama_adapter_normalizes_client_results():
    provider = OllamaProvider(FakeClient(), ProviderConfig(provider_name="ollama", model_name="test"))
    assert (await provider.chat([ChatMessage(role="user", content="hi")])).content == "reply"
    assert (await provider.generate("hi")).content == "generated"
    assert await provider.health_check() is True
