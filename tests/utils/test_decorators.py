"""Operational decorator tests."""
import pytest
from utils.decorators import async_cache, retry, timed, wrap_exceptions
@pytest.mark.asyncio
async def test_timing_and_retry_are_async_safe():
    calls = 0
    @retry(attempts=2)
    async def operation():
        nonlocal calls; calls += 1
        if calls == 1: raise TimeoutError()
        return "ok"
    @timed
    async def value(): return 1
    assert await operation() == "ok"; assert (await value())[0] == 1
@pytest.mark.asyncio
async def test_cache_and_exception_translation():
    calls = 0
    @async_cache
    async def cached(value: int):
        nonlocal calls; calls += 1; return value
    @wrap_exceptions(ValueError, "operation failed")
    async def broken(): raise RuntimeError("cause")
    assert await cached(1) == await cached(1) == 1; assert calls == 1
    with pytest.raises(ValueError, match="operation failed"): await broken()
