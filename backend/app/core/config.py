from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized application configuration."""

    app_name: str = "Production LLMOps Platform"
    app_version: str = "0.1.0"

    environment: Literal[
        "development", "testing", "staging", "production"
    ] = "development"

    debug: bool = False

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8002, ge=1, le=65535)

    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    ollama_base_url: str = "http://127.0.0.1:11434"
    default_model: str = "qwen3:4b"

    inference_timeout: float = Field(default=120.0, gt=0)
    max_concurrent_requests: int = Field(default=1, ge=1)
    model_context_window: int = Field(default=4096, ge=1)

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()