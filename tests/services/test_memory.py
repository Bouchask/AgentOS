"""Memory service tests."""
import pytest
from services.memory import InMemoryConversationRepository, MemoryService
@pytest.mark.asyncio
async def test_memory_preserves_order_and_can_clear():
    service = MemoryService(InMemoryConversationRepository())
    await service.append_turn("s", user_message="hello", assistant_message="hi")
    assert await service.get_history("s") == [{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]
    await service.clear("s"); assert await service.get_history("s") == []
