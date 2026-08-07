"""Contract tests for provider primitives."""
import pytest
from llm.base import ChatMessage, ProviderConfig
def test_provider_models_are_immutable():
    message = ChatMessage(role="user", content="hello")
    with pytest.raises(Exception): message.content = "changed"  # type: ignore[misc]
    assert ProviderConfig(provider_name="test", model_name="model").temperature == 0.2
