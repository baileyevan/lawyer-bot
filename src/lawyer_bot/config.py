"""Application settings, read from environment variables and `.env`.

The answering model is a configuration choice (brief R6): a local Ollama model for
development, or Claude Haiku for demos. Switching needs only an environment change.
"""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LlmProvider = Literal["ollama", "anthropic"]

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
    ollama_model: str = "llama3.1:8b"
    anthropic_model: str = "claude-haiku-5-5"
    anthropic_api_key: SecretStr | None = None
    # The URL carries the database password, so keep it out of repr()/str().
    database_url: str = Field(default=DEFAULT_DATABASE_URL, repr=False)

    @model_validator(mode="after")
    def _anthropic_needs_key(self) -> Self:
        if self.llm_provider == "anthropic":
            key = self.anthropic_api_key
            if key is None or not key.get_secret_value().strip():
                raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        return self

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
