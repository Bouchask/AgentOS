"""Memory-schema tests."""
from schemas.memory import MemoryResponse
def test_memory_response_uses_immutable_turns(): assert MemoryResponse(session_id="s").turns == ()
