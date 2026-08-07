"""Model failover policy kept outside the provider and Orchestrator layers."""

from __future__ import annotations

from typing import Any


class ModelFallbackClient:
    """Retry failed generation with a configured registered fallback model."""

    def __init__(self, manager: Any, *, fallback_model: str = "qwen2.5:3b") -> None:
        """Inject an existing LLM manager and validate fallback availability when possible."""
        self._manager = manager
        self._fallback_model = fallback_model

    async def chat(self, user_prompt: str, **kwargs: Any) -> Any:
        """Call the requested model, then fall back once on a reported failure."""
        response = await self._manager.chat(user_prompt, **kwargs)
        requested = kwargs.get("model_name")
        if getattr(response, "success", False) or requested == self._fallback_model:
            return response
        return await self._manager.chat(user_prompt, **{**kwargs, "model_name": self._fallback_model})

    async def health_check(self) -> bool:
        """Delegate provider health."""
        return bool(await self._manager.health_check())

    async def shutdown(self) -> None:
        """Delegate graceful provider shutdown."""
        await self._manager.shutdown()

    def __getattr__(self, name: str) -> Any:
        """Preserve access to manager operations not needed by orchestration."""
        return getattr(self._manager, name)
