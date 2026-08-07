"""Fable policy tests."""
from llm.fable import FableProvider
class Client: pass
def test_fable_declares_creative_capabilities():
    provider = FableProvider(Client())
    assert "prompt_rewriting" in provider.capabilities
    assert provider.config.temperature == 0.7
