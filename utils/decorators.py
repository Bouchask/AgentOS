"""Small async-safe operational decorators."""
from __future__ import annotations
import asyncio, functools, time
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar
P = ParamSpec("P"); T = TypeVar("T")
def timed(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[tuple[T, float]]]:
    """Return an async wrapper yielding the result and elapsed milliseconds."""
    @functools.wraps(fn)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> tuple[T, float]:
        start = time.monotonic(); result = await fn(*args, **kwargs); return result, (time.monotonic()-start)*1000
    return wrapped
def retry(*, attempts: int = 3, delay_seconds: float = 0.1, retryable: tuple[type[Exception], ...] = (TimeoutError,)) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Retry explicitly transient async failures with bounded linear backoff."""
    if attempts < 1: raise ValueError("attempts must be positive")
    def decorate(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        @functools.wraps(fn)
        async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            for attempt in range(attempts):
                try: return await fn(*args, **kwargs)
                except retryable:
                    if attempt == attempts - 1: raise
                    await asyncio.sleep(delay_seconds * (attempt + 1))
            raise RuntimeError("unreachable")
        return wrapped
    return decorate
def async_cache(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    """Memoize successful async calls by arguments; use only for immutable inputs."""
    cache: dict[tuple[object, ...], T] = {}
    @functools.wraps(fn)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        key = (*args, *sorted(kwargs.items()))
        if key not in cache: cache[key] = await fn(*args, **kwargs)
        return cache[key]
    return wrapped
def wrap_exceptions(error_type: type[Exception], message: str) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Translate implementation errors into a stable domain exception at a boundary."""
    def decorate(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        @functools.wraps(fn)
        async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            try: return await fn(*args, **kwargs)
            except error_type: raise
            except Exception as exc: raise error_type(f"{message}: {exc}") from exc
        return wrapped
    return decorate
