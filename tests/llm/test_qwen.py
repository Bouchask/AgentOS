"""Qwen policy tests."""
from llm.qwen import QwenProvider
class Client: pass
def test_qwen_declares_capabilities_and_defaults():
    provider = QwenProvider(Client())
    assert "reasoning" in provider.capabilities
    assert provider.config.provider_name == "qwen"
