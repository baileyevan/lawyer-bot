import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        pytest.fail(f"git check-ignore failed: {result.stderr.decode(errors='replace')}")
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/x.zip",
        "data/processed/x.json",
        ".env",
        ".env.local",
        ".venv/x",
        "src/lawyer_bot/__pycache__/x.pyc",
        ".pytest_cache/x",
        ".ruff_cache/x",
    ],
)
def test_ignored(path):
    assert is_ignored(path)


@pytest.mark.parametrize("path", [".env.example", "src/lawyer_bot/schema.sql", "uv.lock"])
def test_not_ignored(path):
    assert not is_ignored(path)


def test_no_data_dir_tracked():
    result = subprocess.run(
        ["git", "ls-files", "--", "data"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""
