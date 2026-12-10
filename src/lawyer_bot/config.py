"""Application settings, read from environment variables and `.env`.

The answering model is a configuration choice (brief R6): a local Ollama model for
development, or Claude Haiku for demos. Switching needs only an environment change.
Embeddings are computed locally with an open model (brief R17).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LlmProvider = Literal["ollama", "anthropic"]
EmbeddingDevice = Literal["auto", "cuda", "cpu"]

DEFAULT_DATABASE_URL = "postgresql://lawyer_bot:lawyer_bot_local@127.0.0.1:5432/lawyer_bot"


class Settings(BaseSettings):
    """Typed settings. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Validation errors must never echo input values (API key, database password).
        hide_input_in_errors=True,
    )

    llm_provider: LlmProvider = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    # qwen2:7b needs no extra download on the dev machine; qwen2.5:7b gives steadier JSON.
    ollama_model: str = "qwen2:7b"
    # Ollama's default context is small and silently cuts long prompts (the sources).
    ollama_num_ctx: int = Field(default=8192, gt=0)
    anthropic_model: str = "claude-haiku-5-5"
    anthropic_api_key: SecretStr | None = None
    # Read timeout for one answering-model request, for both providers.
    llm_timeout_seconds: float = Field(default=120, gt=0)
    # The URL carries the database password, so keep it out of repr()/str().
    database_url: str = Field(default=DEFAULT_DATABASE_URL, repr=False)
    # Downloaded and processed legal data (git-ignored, brief R7).
    data_dir: Path = Path("data")
    embedding_model: str = "BAAI/bge-m3"
    # "auto": CUDA when available, otherwise the CPU (slow) with a warning.
    embedding_device: EmbeddingDevice = "auto"
    embedding_batch_size: int = Field(default=8, gt=0)
    # Postgres statement_timeout for one search, so a slow query cannot hang a turn.
    search_statement_timeout_ms: int = Field(default=10_000, gt=0)
    # Plain-http Ollama on another machine sends prompts unencrypted; refused unless true.
    ollama_allow_remote_http: bool = False
    # Web chat (python -m lawyer_bot.web): chat requests per minute per client address,
    # answers that may run at once, and the Host header values the server accepts.
    web_rate_limit_per_minute: int = Field(default=10, gt=0)
    web_max_concurrent_answers: int = Field(default=2, gt=0)
    web_allowed_hosts: str = "127.0.0.1,localhost"

    @model_validator(mode="after")
    def _anthropic_needs_key(self) -> Self:
        if self.llm_provider == "anthropic":
            key = self.anthropic_api_key
            if key is None or not key.get_secret_value().strip():
                raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        return self

    @property
    def allowed_hosts(self) -> list[str]:
        """WEB_ALLOWED_HOSTS as a list, without blanks."""
        return [host.strip() for host in self.web_allowed_hosts.split(",") if host.strip()]

    @property
    def answering_model(self) -> tuple[LlmProvider, str]:
        """The (provider, model name) pair that writes answers."""
        if self.llm_provider == "anthropic":
            return ("anthropic", self.anthropic_model)
        return ("ollama", self.ollama_model)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
