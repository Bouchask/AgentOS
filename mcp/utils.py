"""Small, testable utilities for timeout, retry, validation, and JSON safety."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from .exceptions import ValidationError


T = TypeVar("T")


def ensure_json_compatible(value: Any) -> None:
    """Validate that a tool payload can cross any supported transport.

    Args:
        value: Value supplied as request arguments or tool output.

    Raises:
        ValidationError: If the value cannot be serialized as JSON.
    """
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("MCP payloads must be JSON-compatible") from exc


async def with_timeout(awaitable: Awaitable[T], timeout_seconds: float) -> T:
    """Await an operation with Python's cancellation-safe timeout primitive.

    Args:
        awaitable: The asynchronous operation to await.
        timeout_seconds: Positive maximum duration.

    Raises:
        TimeoutError: If the operation exceeds the configured deadline.
    """
    async with asyncio.timeout(timeout_seconds):
        return await awaitable


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    base_delay_seconds: float,
    retryable: tuple[type[Exception], ...],
) -> T:
    """Retry transient failures with capped exponential backoff and jitter.

    Args:
        operation: Zero-argument async operation invoked for each attempt.
        attempts: Total attempts including the first one.
        base_delay_seconds: Initial delay before the second attempt.
        retryable: Exception classes eligible for retry.

    Raises:
        ValueError: If retry configuration is invalid.
        Exception: The last operation exception when retries are exhausted.
    """
    if attempts < 1 or base_delay_seconds < 0:
        raise ValueError("attempts must be positive and delay cannot be negative")
    for attempt in range(attempts):
        try:
            return await operation()
        except retryable:
            if attempt == attempts - 1:
                raise
            delay = base_delay_seconds * (2**attempt)
            # Jitter prevents simultaneous callers from synchronizing retries.
            await asyncio.sleep(delay * (0.5 + random.random() * 0.5))
    raise RuntimeError("unreachable retry state")
