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


FIXTURE_LIMIT_BYTES = 16 * 1024  # helper code that builds fixtures; no data files


def test_fixtures_are_small_code_only():
    # AC20: fixtures are synthetic and built in code; no legal data files in the repo.
    fixtures = ROOT / "tests" / "fixtures"
    files = [p for p in fixtures.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert files
    for path in files:
        assert path.suffix == ".py", path
        assert path.stat().st_size < FIXTURE_LIMIT_BYTES, path


def test_no_legal_data_files_tracked():
    result = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    suspicious = [
        name
        for name in result.stdout.splitlines()
        if name.endswith((".odt", ".rtf", ".jsonl")) or name.startswith("data/")
    ]
    assert suspicious == []
