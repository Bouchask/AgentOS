"""Pydantic settings used exclusively at the API composition root."""
from __future__ import annotations
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class APISettings(BaseSettings):
    """Immutable runtime settings loaded explicitly from environment variables."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)
    app_name: str = Field(default="AI Agent Platform", validation_alias="APP_NAME")
    version: str = Field(default="0.1.0", validation_alias="VERSION")
    host: str = Field(default="127.0.0.1", validation_alias="HOST")
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="PORT")
    debug: bool = Field(default=False, validation_alias="DEBUG")
    ollama_url: str = Field(default="http://127.0.0.1:11434", validation_alias="OLLAMA_URL")
    default_model: str = Field(default="qwen2.5:3b", validation_alias="DEFAULT_MODEL")
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$", validation_alias="LOG_LEVEL")
    cors_origins: tuple[str, ...] = Field(default=("http://localhost:3000",), validation_alias="CORS_ORIGINS")
    request_timeout: float = Field(default=30, gt=0, le=300, validation_alias="REQUEST_TIMEOUT")
    max_request_size: int = Field(default=1_048_576, ge=1024, le=104_857_600, validation_alias="MAX_REQUEST_SIZE")
    max_upload_size: int = Field(default=10_485_760, ge=1_048_576, le=104_857_600, validation_alias="MAX_UPLOAD_SIZE")
    api_key: str | None = Field(default=None, min_length=16, validation_alias="API_KEY")
    require_api_key: bool = Field(default=False, validation_alias="REQUIRE_API_KEY")
    artifact_ttl_seconds: int = Field(default=86_400, ge=60, le=2_592_000, validation_alias="ARTIFACT_TTL_SECONDS")
    sqlite_path: str = Field(default="data/chat_sessions.sqlite3", min_length=1, validation_alias="SQLITE_PATH")
    mongo_url: str | None = Field(default=None, validation_alias="MONGO_URL")
    redis_url: str | None = Field(default=None, validation_alias="REDIS_URL")
    trusted_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "testserver")
