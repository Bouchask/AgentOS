"""Concurrency-safe in-memory conversation memory service."""
from __future__ import annotations
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

@dataclass(frozen=True, slots=True)
class MemoryTurn:
    """One immutable user/assistant turn persisted in a session."""
    user_message: str
    assistant_message: str

class ConversationRepository(Protocol):
    """Storage boundary replaceable by Redis, MongoDB, or a vector store."""
    async def append(self, session_id: str, turn: MemoryTurn) -> None: ...
    async def history(self, session_id: str) -> Sequence[MemoryTurn]: ...
    async def clear(self, session_id: str) -> None: ...
    async def sessions(self) -> Sequence[str]: ...

class InMemoryConversationRepository:
    """Lock-protected development repository with bounded per-session history."""
    def __init__(self, turn_limit: int = 100) -> None:
        if turn_limit < 1: raise ValueError("turn_limit must be positive")
        self._turn_limit, self._data, self._lock = turn_limit, {}, asyncio.Lock()
    async def append(self, session_id: str, turn: MemoryTurn) -> None:
        async with self._lock:
            turns = self._data.setdefault(session_id, []); turns.append(turn); del turns[:-self._turn_limit]
    async def history(self, session_id: str) -> Sequence[MemoryTurn]:
        async with self._lock: return tuple(self._data.get(session_id, ()))
    async def clear(self, session_id: str) -> None:
        async with self._lock: self._data.pop(session_id, None)
    async def sessions(self) -> Sequence[str]:
        async with self._lock: return tuple(sorted(self._data))

class MemoryService:
    """Application-facing memory service that owns summary policy, not storage."""
    def __init__(self, repository: ConversationRepository) -> None: self._repository = repository
    async def append_turn(self, session_id: str, *, user_message: str, assistant_message: str) -> None:
        """Persist a completed turn after basic non-empty validation."""
        if not session_id or not user_message or not assistant_message: raise ValueError("session and messages must be non-empty")
        await self._repository.append(session_id, MemoryTurn(user_message, assistant_message))
    async def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return Orchestrator-compatible role/content messages."""
        turns = await self._repository.history(session_id)
        return [item for turn in turns for item in ({"role": "user", "content": turn.user_message}, {"role": "assistant", "content": turn.assistant_message})]
    async def summary(self, session_id: str) -> str:
        """Return a deterministic compact summary pending an LLM summarizer strategy."""
        turns = await self._repository.history(session_id)
        return "\n".join(f"User: {turn.user_message}\nAssistant: {turn.assistant_message}" for turn in turns)
    async def clear(self, session_id: str) -> None: """Delete one session from the injected repository."""; await self._repository.clear(session_id)
    async def sessions(self) -> tuple[str, ...]: """Return known session identifiers."""; return tuple(await self._repository.sessions())
    async def health_check(self) -> bool:
        """Report storage health when the injected repository exposes a check."""
        checker = getattr(self._repository, "health_check", None)
        if checker is None:
            return True
        return bool(await checker())
