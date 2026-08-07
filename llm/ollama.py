"""Ollama adapter; all HTTP SDK interaction is isolated in this module."""
from __future__ import annotations
from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol
from .base import ChatMessage, LLMProvider, ProviderConfig, ProviderResponse

class OllamaClient(Protocol):
    """Minimal official-client surface, allowing deterministic test doubles."""
    async def chat(self, *, model: str, messages: list[dict[str, str]], options: dict[str, Any], stream: bool = False) -> Any: ...
    async def generate(self, *, model: str, prompt: str, system: str | None, options: dict[str, Any]) -> Any: ...
    async def list(self) -> Any: ...

class OllamaProvider(LLMProvider):
    """Adapt an injected Ollama client into the platform provider contract."""
    def __init__(self, client: OllamaClient, configuration: ProviderConfig) -> None:
        self._client, self._config = client, configuration
    @property
    def config(self) -> ProviderConfig: return self._config
    def _options(self, temperature: float | None) -> dict[str, Any]: return {"temperature": self._config.temperature if temperature is None else temperature}
    async def chat(self, messages: Sequence[ChatMessage], *, temperature: float | None = None) -> ProviderResponse:
        try:
            result = await self._client.chat(model=self._config.model_name, messages=[item.model_dump() for item in messages], options=self._options(temperature))
            content = result["message"]["content"] if isinstance(result, dict) else result.message.content
            return ProviderResponse(success=True, content=content, model=self._config.model_name)
        except Exception as exc: return ProviderResponse(success=False, model=self._config.model_name, error=str(exc))
    async def generate(self, prompt: str, *, system_prompt: str | None = None, temperature: float | None = None) -> ProviderResponse:
        try:
            result = await self._client.generate(model=self._config.model_name, prompt=prompt, system=system_prompt, options=self._options(temperature))
            content = result["response"] if isinstance(result, dict) else result.response
            return ProviderResponse(success=True, content=content, model=self._config.model_name)
        except Exception as exc: return ProviderResponse(success=False, model=self._config.model_name, error=str(exc))
    async def stream(self, messages: Sequence[ChatMessage], *, temperature: float | None = None) -> AsyncIterator[str]:
        try:
            result = await self._client.chat(model=self._config.model_name, messages=[item.model_dump() for item in messages], options=self._options(temperature), stream=True)
            async for part in result:
                yield part["message"]["content"] if isinstance(part, dict) else part.message.content
        except Exception as exc: raise RuntimeError(f"Ollama streaming failed: {exc}") from exc
    async def health_check(self) -> bool:
        try: await self._client.list(); return True
        except Exception: return False

    async def embed(self, text: str) -> tuple[float, ...]:
        """Reserve a typed embedding seam until the provider contract adopts embeddings.

        Keeping this explicit prevents callers from assuming embeddings are
        available merely because a provider can generate text.
        """
        raise NotImplementedError("Embeddings are not configured for this provider")
