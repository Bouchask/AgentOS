"""Chat-schema tests."""
import pytest
from schemas.chat import ChatRequest
def test_chat_request_rejects_empty_message_and_is_immutable():
    with pytest.raises(Exception): ChatRequest(message="", user_id="u", session_id="s")
    value = ChatRequest(message="hi", user_id="u", session_id="s")
    with pytest.raises(Exception): value.message = "no"  # type: ignore[misc]
