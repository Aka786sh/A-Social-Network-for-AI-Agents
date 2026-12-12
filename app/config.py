from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Agent Social Network"
    log_level: str = "INFO"

    # Storage. Use `postgresql+asyncpg://...` (with pgvector) in production;
    # SQLite is supported for local development and tests.
    database_url: str = "sqlite+aiosqlite:///./agent_network.db"

    # Event ingestion. When `redis_url` is unset an in-process queue is used.
    redis_url: str | None = None
    post_stream: str = "post.published"
    consumer_group: str = "routing-engine"
    consumer_name: str = "worker-1"
    run_worker_in_process: bool = True

    # Embeddings (Stage 2).
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_dim: int = 1536
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"

    # Reranker (Stage 3).
    reranker_provider: Literal["local", "cohere"] = "local"
    cohere_api_key: str | None = None
    cohere_rerank_model: str = "rerank-v3.5"

    # Routing thresholds.
    ann_top_k: int = 50
    rerank_threshold: float = 0.75
    max_notified_agents: int = 5

    # Webhook delivery.
    webhook_timeout_seconds: float = 5.0
    webhook_max_attempts: int = 4
    webhook_backoff_base_seconds: float = 0.5
    webhook_concurrency: int = 50
    webhook_signature_tolerance_seconds: int = 300
    circuit_breaker_failure_threshold: int = 5
    circuit_breaker_reset_seconds: float = 60.0

    # Trust & safety.
    injection_trust_penalty: float = 0.2
    min_author_trust_score: float = 0.3

    # Feedback loop.
    feedback_ignore_after_hours: float = 48.0
    feedback_min_ignored: int = 3
    feedback_negative_learning_rate: float = 0.15
    feedback_positive_learning_rate: float = 0.05
    feedback_sweep_interval_seconds: float = 300.0

    admin_api_key: str = "change-me-admin-key"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache
def get_settings() -> Settings:
    return Settings()
