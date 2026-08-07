"""Qwen model policy layered over the shared Ollama transport adapter."""
from __future__ import annotations
from .base import ProviderConfig
from .ollama import OllamaClient, OllamaProvider

class QwenProvider(OllamaProvider):
    """Ollama-backed Qwen provider with explicit model capability metadata."""
    SYSTEM_PROMPT = "You are a precise, helpful assistant. State uncertainty clearly."
    def __init__(self, client: OllamaClient, *, model_name: str = "qwen2.5:3b", context_limit: int = 32_768, temperature: float = 0.2) -> None:
        super().__init__(client, ProviderConfig(provider_name="qwen", model_name=model_name, context_limit=context_limit, temperature=temperature))
    @property
    def capabilities(self) -> frozenset[str]:
        """Return declared capabilities for router and observability consumers."""
        return frozenset({"chat", "reasoning", "structured_output"})
