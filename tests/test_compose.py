import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def compose() -> str:
    return (ROOT / "docker-compose.yml").read_text(encoding="utf-8")


def test_single_db_service(compose):
    services = compose.split("\nservices:\n", 1)[1].split("\nvolumes:\n", 1)[0]
    names = re.findall(r"^  (\w[\w-]*):\s*$", services, flags=re.MULTILINE)
    assert names == ["db"]


def test_image(compose):
    assert re.search(r"^\s+image: pgvector/pgvector:pg17\s*$", compose, flags=re.MULTILINE)


def test_healthcheck_uses_pg_isready(compose):
    assert "healthcheck:" in compose
    assert "pg_isready" in compose


def test_schema_mounted_into_initdb(compose):
    assert "./src/lawyer_bot/schema.sql:/docker-entrypoint-initdb.d/" in compose
    assert (ROOT / "src" / "lawyer_bot" / "schema.sql").is_file()


def test_named_data_volume(compose):
    assert "- pgdata:/var/lib/postgresql/data" in compose
    assert re.search(r"^volumes:\n  pgdata:", compose, flags=re.MULTILINE)


@pytest.mark.parametrize("var", ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"])
def test_credentials_from_env_with_defaults(compose, var):
    assert re.search(rf"{var}: \$\{{{var}:-[^}}]+\}}", compose)


def test_host_port_from_env_default_5432(compose):
    assert "${POSTGRES_PORT:-5432}:5432" in compose


def test_env_example_lists_every_setting_and_compose_var():
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    keys = set(re.findall(r"^([A-Z_]+)=", env_example, flags=re.MULTILINE))
    assert keys >= {
        "LLM_PROVIDER",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_API_KEY",
        "DATABASE_URL",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DB",
        "POSTGRES_PORT",
        "DATA_DIR",
        "EMBEDDING_MODEL",
        "EMBEDDING_DEVICE",
        "EMBEDDING_BATCH_SIZE",
    }
    assert re.search(r"^ANTHROPIC_API_KEY=\s*$", env_example, flags=re.MULTILINE)
