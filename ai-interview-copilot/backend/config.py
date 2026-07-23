"""
Configuration for Phase 2 - pydantic-settings based config with secrets management.

Supports environment variables and .env files. In production, swap to
a secrets manager (AWS Secrets Manager, HashiCorp Vault, etc.).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # =========================================================================
    # Server Configuration
    # =========================================================================
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    log_level: str = "INFO"

    # =========================================================================
    # Redis Configuration
    # =========================================================================
    redis_url: str = "redis://localhost:6379"
    redis_password: str | None = None
    redis_db: int = 0

    # =========================================================================
    # Postgres Configuration
    # =========================================================================
    database_url: str = "postgresql://copilot:copilot_secret@localhost:5432/interview_copilot"
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # =========================================================================
    # LLM Provider Configuration
    # =========================================================================
    llm_provider: Literal["anthropic", "groq", "ollama", "mock"] = "mock"
    
    # Anthropic
    anthropic_api_key: str = ""
    anthropic_model_fast: str = "claude-3-5-haiku-20241022"  # Fast tier
    anthropic_model_reasoning: str = "claude-sonnet-4-20250514"  # Reasoning tier
    
    # Groq
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    
    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # =========================================================================
    # Deepgram STT Configuration
    # =========================================================================
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-2"
    deepgram_language: str = "en-US"
    deepgram_punctuate: bool = True
    deepgram_diarize: bool = True
    deepgram_smart_format: bool = True

    # =========================================================================
    # Zoom Integration Configuration
    # =========================================================================
    zoom_account_id: str = ""
    zoom_client_id: str = ""
    zoom_client_secret: str = ""
    zoom_webhook_secret: str = ""
    zoom_verification_token: str = ""

    # Dedicated Zoom participant bot credentials
    bot_email: str = ""
    bot_password: str = ""
    bot_name: str = "Eazy Recruit Bot"
    bot_user_data_dir: str = ".playwright/zoom-bot"
    bot_headless: bool = False
    bot_login_required: bool = False
    bot_debug_dir: str = "data/zoom-debug"
    # TEMP DEBUG SETTINGS: keep Playwright join runs short while diagnosing Zoom UI.
    # Restore to 90 seconds / 3 retries after the join workflow is stable.
    bot_join_timeout_seconds: int = 30
    bot_max_join_retries: int = 1

    # =========================================================================
    # LangGraph Configuration
    # =========================================================================
    langgraph_checkpointer: Literal["memory", "postgres", "redis"] = "redis"
    langgraph_max_concurrency: int = 5

    # =========================================================================
    # Prompt Caching Configuration
    # =========================================================================
    prompt_cache_ttl: int = 3600  # 1 hour
    prompt_cache_max_size: int = 1000

    # =========================================================================
    # RAG Configuration
    # =========================================================================
    embedding_model: str = "text-embedding-3-small"  # OpenAI embedding model
    embedding_dimension: int = 1536
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 100
    rag_top_k: int = 5

    # =========================================================================
    # Agent Configuration
    # =========================================================================
    agent_timeout_seconds: int = 30
    transcript_window_size: int = 50
    report_output_dir: str = "data/reports"
    report_upload_endpoint: str = ""

    # =========================================================================
    # Computed Properties
    # =========================================================================

    @property
    def mock_mode(self) -> bool:
        """Check if running in mock mode (no real LLM calls)."""
        return self.llm_provider == "mock" or (
            self.llm_provider == "anthropic" and not self.anthropic_api_key
        ) or (
            self.llm_provider == "groq" and not self.groq_api_key
        )

    @property
    def async_database_url(self) -> str:
        """Get async database URL for asyncpg."""
        if self.database_url.startswith("postgresql://"):
            return self.database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
        return self.database_url

    @field_validator("llm_provider", mode="before")
    @classmethod
    def infer_provider(cls, v: str | None) -> str:
        """Infer provider from available API keys if not explicitly set."""
        if v:
            return v.lower()
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        if os.environ.get("GROQ_API_KEY"):
            return "groq"
        return "mock"

    @field_validator("debug", mode="before")
    @classmethod
    def parse_debug(cls, v: str | bool | None) -> bool:
        """Accept common deployment labels in DEBUG without crashing settings."""
        if isinstance(v, bool):
            return v
        if v is None:
            return False
        normalized = str(v).strip().lower()
        if normalized in {"1", "true", "yes", "on", "debug", "dev", "development"}:
            return True
        if normalized in {"0", "false", "no", "off", "release", "prod", "production"}:
            return False
        return False


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# For backwards compatibility with Phase 1 imports
settings = get_settings()

# Export individual settings for Phase 1 compatibility
HOST = settings.host
PORT = settings.port
LLM_PROVIDER = settings.llm_provider
MOCK_MODE = settings.mock_mode

ANTHROPIC_API_KEY = settings.anthropic_api_key
MODEL_NAME = settings.anthropic_model_reasoning

GROQ_API_KEY = settings.groq_api_key
GROQ_MODEL = settings.groq_model

OLLAMA_BASE_URL = settings.ollama_base_url
OLLAMA_MODEL = settings.ollama_model
