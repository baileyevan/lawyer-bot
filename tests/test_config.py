import pytest
from pydantic import ValidationError

from lawyer_bot.config import Settings

SETTING_VARS = [
    "LLM_PROVIDER",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_API_KEY",
    "DATABASE_URL",
    "DATA_DIR",
    "EMBEDDING_MODEL",
    "EMBEDDING_DEVICE",
    "EMBEDDING_BATCH_SIZE",
    "OLLAMA_NUM_CTX",
    "LLM_TIMEOUT_SECONDS",
    "SEARCH_STATEMENT_TIMEOUT_MS",
]
FAKE_KEY = "sk-test-not-a-real-key-123"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in SETTING_VARS:
        monkeypatch.delenv(name, raising=False)


def make_settings() -> Settings:
    # _env_file=None so a developer's local .env cannot change the results.
    return Settings(_env_file=None)


def test_defaults():
    settings = make_settings()
    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "qwen2:7b"  # already pulled on the dev machine
    assert settings.anthropic_model == "claude-haiku-5-5"
    assert settings.anthropic_api_key is None
    assert settings.database_url.startswith("postgresql://")
    assert "@127.0.0.1:5432/" in settings.database_url  # the Compose db on loopback


def test_default_answering_model_is_ollama():
    settings = make_settings()
    assert settings.answering_model == ("ollama", settings.ollama_model)


def test_ollama_model_comes_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    assert make_settings().answering_model == ("ollama", "qwen2.5:7b")


def test_anthropic_answering_model_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    settings = make_settings()
    assert settings.answering_model == ("anthropic", "claude-haiku-5-5")
    assert settings.anthropic_api_key.get_secret_value() == FAKE_KEY


def test_settings_read_dotenv_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f"LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY={FAKE_KEY}\n")
    settings = Settings(_env_file=env_file)
    assert settings.answering_model == ("anthropic", "claude-haiku-5-5")


@pytest.mark.parametrize("key", [None, "", "   "])
def test_anthropic_without_key_fails(monkeypatch, key):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    if key is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        make_settings()


def test_unknown_provider_fails(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError) as exc_info:
        make_settings()
    assert "llm_provider" in str(exc_info.value)


@pytest.mark.parametrize("provider", ["ollama", "anthropic"])
def test_key_never_in_repr_or_str(monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    settings = make_settings()
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)


def test_database_password_not_in_repr_or_str(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2-secret@db.example:6543/x")
    settings = make_settings()
    assert "hunter2-secret" not in repr(settings)
    assert "hunter2-secret" not in str(settings)


def test_validation_error_does_not_echo_inputs(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2-secret@db.example:6543/x")
    with pytest.raises(ValidationError) as exc_info:
        make_settings()
    message = str(exc_info.value)
    assert FAKE_KEY not in message
    assert "hunter2-secret" not in message


def test_ingestion_defaults():
    settings = make_settings()
    assert str(settings.data_dir) == "data"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_device == "auto"
    assert settings.embedding_batch_size == 8


def test_ingestion_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "2")
    settings = make_settings()
    assert settings.data_dir == tmp_path
    assert settings.embedding_model == "Qwen/Qwen3-Embedding-0.6B"
    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size == 2


@pytest.mark.parametrize(
    ("var", "value"), [("EMBEDDING_DEVICE", "tpu"), ("EMBEDDING_BATCH_SIZE", "0")]
)
def test_invalid_ingestion_settings(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError):
        make_settings()


# --- Milestone 6 AC2, AC4, AC5, AC29: answering and search limits ---


def test_answering_and_search_limit_defaults():
    settings = make_settings()
    assert settings.ollama_num_ctx == 8192
    assert settings.llm_timeout_seconds == 120
    assert settings.search_statement_timeout_ms == 10_000


def test_limits_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("SEARCH_STATEMENT_TIMEOUT_MS", "500")
    settings = make_settings()
    assert settings.ollama_num_ctx == 4096
    assert settings.llm_timeout_seconds == 30
    assert settings.search_statement_timeout_ms == 500


@pytest.mark.parametrize(
    "var", ["OLLAMA_NUM_CTX", "LLM_TIMEOUT_SECONDS", "SEARCH_STATEMENT_TIMEOUT_MS"]
)
@pytest.mark.parametrize("value", ["0", "-1"])
def test_limits_must_be_positive(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError):
        make_settings()


def test_env_example_matches_the_defaults():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "OLLAMA_MODEL=qwen2:7b" in text
    assert "ollama pull qwen2.5:7b" in text and "12 GB" in text
    assert "OLLAMA_NUM_CTX=8192" in text
    assert "LLM_TIMEOUT_SECONDS=120" in text
    assert "SEARCH_STATEMENT_TIMEOUT_MS=10000" in text
