"""Typed application configuration loaded at the composition root."""
from __future__ import annotations
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from .constants import DEFAULT_MEMORY_TURN_LIMIT, DEFAULT_OLLAMA_BASE_URL, DEFAULT_REQUEST_TIMEOUT_SECONDS

class Settings(BaseSettings):
    """Validated settings; instantiate explicitly and inject into application factories."""
    model_config = SettingsConfigDict(env_prefix="AI_PLATFORM_", env_file=".env", extra="ignore", frozen=True)
    environment: str = Field(default="development", pattern=r"^(development|test|staging|production)$")
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    request_timeout_seconds: float = Field(default=DEFAULT_REQUEST_TIMEOUT_SECONDS, gt=0, le=300)
    memory_turn_limit: int = Field(default=DEFAULT_MEMORY_TURN_LIMIT, ge=1, le=10_000)
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
