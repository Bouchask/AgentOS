"""Response-builder tests."""
import pytest
from services.response import ResponseBuilder
def test_response_builder_normalizes_success_and_error():
    assert ResponseBuilder.success("ok").success
    assert ResponseBuilder.error("bad").success is False
@pytest.mark.asyncio
async def test_stream_passes_chunks():
    async def chunks(): yield "a"; yield "b"
    assert [item async for item in ResponseBuilder.stream(chunks())] == ["a", "b"]
