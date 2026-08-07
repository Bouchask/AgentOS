"""Tests for durable local conversation storage."""

import pytest

from services.memory import MemoryService
from services.persistence import SQLiteConversationRepository


@pytest.mark.asyncio
async def test_sqlite_history_survives_repository_recreation(tmp_path):
    """A new repository instance reads turns written by an earlier instance."""
    database = tmp_path / "sessions.sqlite3"
    first = MemoryService(SQLiteConversationRepository(str(database)))
    await first.append_turn("session-1", user_message="hello", assistant_message="hi")

    second = MemoryService(SQLiteConversationRepository(str(database)))
    assert await second.get_history("session-1") == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]


@pytest.mark.asyncio
async def test_sqlite_clear_only_removes_requested_session(tmp_path):
    """Clearing one session leaves other conversations untouched."""
    repository = SQLiteConversationRepository(str(tmp_path / "sessions.sqlite3"))
    service = MemoryService(repository)
    await service.append_turn("keep", user_message="a", assistant_message="b")
    await service.append_turn("remove", user_message="c", assistant_message="d")

    await service.clear("remove")

    assert await service.get_history("remove") == []
    assert await service.sessions() == ("keep",)
    assert await service.get_history("keep")


@pytest.mark.asyncio
async def test_sqlite_turn_limit_keeps_latest_turns(tmp_path):
    """The bounded history policy prevents unbounded growth per session."""
    repository = SQLiteConversationRepository(str(tmp_path / "sessions.sqlite3"), turn_limit=2)
    service = MemoryService(repository)
    for index in range(3):
        await service.append_turn("session", user_message=f"u{index}", assistant_message=f"a{index}")

    assert await service.get_history("session") == [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]


@pytest.mark.asyncio
async def test_sqlite_memory_path_is_supported_for_unit_tests():
    """The standard SQLite in-memory mode remains useful for isolated tests."""
    service = MemoryService(SQLiteConversationRepository(":memory:"))
    await service.append_turn("session", user_message="hello", assistant_message="hi")

    assert await service.summary("session") == "User: hello\nAssistant: hi"
    assert await service.health_check() is True
