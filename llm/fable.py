"""Fable model policy layered over the shared Ollama transport adapter."""
from __future__ import annotations
from .base import ProviderConfig
from .ollama import OllamaClient, OllamaProvider

class FableProvider(OllamaProvider):
    """Ollama-backed policy for creative writing and prompt transformation."""
    SYSTEM_PROMPT = "You improve prompts and write imaginative, coherent content while preserving user intent."
    def __init__(self, client: OllamaClient, *, model_name: str = "fable:latest", context_limit: int = 16_384, temperature: float = 0.7) -> None:
        super().__init__(client, ProviderConfig(provider_name="fable", model_name=model_name, context_limit=context_limit, temperature=temperature))
    @property
    def capabilities(self) -> frozenset[str]: return frozenset({"creative_writing", "prompt_optimization", "prompt_rewriting"})
