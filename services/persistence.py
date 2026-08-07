"""Durable conversation repositories for local and remote deployments."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .memory import MemoryTurn


class SQLiteConversationRepository:
    """SQLite-backed conversation repository for durable local sessions.

    SQLite is deliberately kept behind the same repository protocol as the
    in-memory, Redis, and MongoDB implementations.  Database work is run in
    worker threads because the standard-library driver is synchronous; this
    keeps FastAPI's event loop responsive while retaining a zero-service local
    deployment option.
    """

    def __init__(self, path: str = "data/chat_sessions.sqlite3", *, turn_limit: int = 100) -> None:
        """Create the database file and initialize its schema.

        Args:
            path: SQLite file path. Parent directories are created as needed.
            turn_limit: Maximum number of turns retained per session.

        Raises:
            ValueError: If ``turn_limit`` is not positive or the path is empty.
            OSError: If the database directory cannot be created.
            sqlite3.Error: If the schema cannot be initialized.
        """
        if turn_limit < 1:
            raise ValueError("turn_limit must be positive")
        if not path.strip():
            raise ValueError("path must be non-empty")

        self._path = Path(path).expanduser()
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._turn_limit = turn_limit
        self._lock = asyncio.Lock()
        self._shared_connection: sqlite3.Connection | None = (
            sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
            if str(self._path) == ":memory:"
            else None
        )
        self._initialize()

    def _configure(self, connection: sqlite3.Connection) -> sqlite3.Connection:
        """Apply connection settings used for predictable local persistence."""
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured connection and close file connections reliably."""
        if self._shared_connection is not None:
            yield self._configure(self._shared_connection)
            return
        connection = self._configure(sqlite3.connect(str(self._path), timeout=30.0))
        try:
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        """Create the schema and index exactly once per repository startup."""
        with self._connection() as connection:
            if self._shared_connection is None:
                connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    assistant_message TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_chat_turns_session
                    ON chat_turns (session_id, id);
                """
            )
            connection.commit()

    def _append_sync(self, session_id: str, turn: MemoryTurn) -> None:
        """Insert a turn and trim older turns for the same session."""
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chat_turns (session_id, user_message, assistant_message) VALUES (?, ?, ?)",
                (session_id, turn.user_message, turn.assistant_message),
            )
            connection.execute(
                """
                DELETE FROM chat_turns
                WHERE session_id = ?
                  AND id NOT IN (
                      SELECT id FROM chat_turns
                      WHERE session_id = ?
                      ORDER BY id DESC LIMIT ?
                  )
                """,
                (session_id, session_id, self._turn_limit),
            )
            connection.commit()

    def _history_sync(self, session_id: str) -> tuple[MemoryTurn, ...]:
        """Read turns in insertion order."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT user_message, assistant_message FROM chat_turns WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return tuple(MemoryTurn(row["user_message"], row["assistant_message"]) for row in rows)

    async def append(self, session_id: str, turn: MemoryTurn) -> None:
        """Persist a turn without blocking the asyncio event loop."""
        async with self._lock:
            await asyncio.to_thread(self._append_sync, session_id, turn)

    async def history(self, session_id: str) -> Sequence[MemoryTurn]:
        """Return the retained turns for one session."""
        async with self._lock:
            return await asyncio.to_thread(self._history_sync, session_id)

    async def clear(self, session_id: str) -> None:
        """Delete all turns belonging to one session."""
        async with self._lock:
            await asyncio.to_thread(self._clear_sync, session_id)

    def _clear_sync(self, session_id: str) -> None:
        """Delete one session in a worker thread."""
        with self._connection() as connection:
            connection.execute("DELETE FROM chat_turns WHERE session_id = ?", (session_id,))
            connection.commit()

    def _sessions_sync(self) -> tuple[str, ...]:
        """Read distinct session identifiers in stable order."""
        with self._connection() as connection:
            rows = connection.execute("SELECT session_id FROM chat_turns GROUP BY session_id ORDER BY MAX(id) DESC").fetchall()
        return tuple(str(row["session_id"]) for row in rows)

    async def sessions(self) -> Sequence[str]:
        """Return all sessions that currently contain at least one turn."""
        async with self._lock:
            return await asyncio.to_thread(self._sessions_sync)

    def _health_sync(self) -> bool:
        """Verify that the configured database can execute a read query."""
        with self._connection() as connection:
            connection.execute("SELECT 1").fetchone()
        return True

    async def health_check(self) -> bool:
        """Return whether SQLite is reachable and responsive."""
        async with self._lock:
            return await asyncio.to_thread(self._health_sync)


class RedisConversationRepository:
    """Redis-backed conversation repository with bounded list history."""

    def __init__(self, url: str, *, prefix: str = "agent:memory:", turn_limit: int = 100, client: Any | None = None) -> None:
        """Inject an async Redis client or create one lazily from a URL."""
        if turn_limit < 1:
            raise ValueError("turn_limit must be positive")
        self._prefix, self._turn_limit = prefix, turn_limit
        if client is not None:
            self._client = client
        else:
            try:
                from redis.asyncio import from_url
            except ImportError as exc:  # pragma: no cover - optional deployment dependency
                raise RuntimeError("Install redis to use RedisConversationRepository") from exc
            self._client = from_url(url, decode_responses=True)

    def _key(self, session_id: str) -> str:
        """Namespace session keys to avoid collisions with unrelated data."""
        return f"{self._prefix}{session_id}"

    async def append(self, session_id: str, turn: MemoryTurn) -> None:
        """Append a serialized turn and trim history atomically enough for a single key."""
        import json
        key = self._key(session_id)
        await self._client.rpush(key, json.dumps({"user_message": turn.user_message, "assistant_message": turn.assistant_message}))
        await self._client.ltrim(key, -self._turn_limit, -1)

    async def history(self, session_id: str) -> Sequence[MemoryTurn]:
        """Read and deserialize session turns."""
        import json
        return tuple(MemoryTurn(**json.loads(item)) for item in await self._client.lrange(self._key(session_id), 0, -1))

    async def clear(self, session_id: str) -> None:
        """Delete one namespaced session."""
        await self._client.delete(self._key(session_id))

    async def sessions(self) -> Sequence[str]:
        """Return session identifiers discovered under the configured prefix."""
        keys = [key async for key in self._client.scan_iter(match=f"{self._prefix}*")]
        return tuple(sorted(key.removeprefix(self._prefix) for key in keys))


class MongoConversationRepository:
    """MongoDB-backed repository using an injected async collection."""

    def __init__(self, collection: Any) -> None:
        """Inject a Motor/PyMongo async collection to keep connection policy external."""
        self._collection = collection

    async def append(self, session_id: str, turn: MemoryTurn) -> None:
        """Append a turn to one session document."""
        await self._collection.update_one({"_id": session_id}, {"$push": {"turns": {"user_message": turn.user_message, "assistant_message": turn.assistant_message}}}, upsert=True)

    async def history(self, session_id: str) -> Sequence[MemoryTurn]:
        """Read turns from one session document."""
        document = await self._collection.find_one({"_id": session_id})
        return tuple(MemoryTurn(**turn) for turn in (document or {}).get("turns", []))

    async def clear(self, session_id: str) -> None:
        """Delete one session document."""
        await self._collection.delete_one({"_id": session_id})

    async def sessions(self) -> Sequence[str]:
        """Return known session identifiers."""
        return tuple(document["_id"] async for document in self._collection.find({}, {"_id": 1}))
