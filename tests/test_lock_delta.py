"""tools/lock_delta.py: the lock may change only when the dependency tables change, and then only
by a reviewed delta. Synthetic repositories; the one real-lock plant reuses this repository's own
pyproject.toml and uv.lock as the base."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "lock_delta.py"
AT = "@"

PYPROJECT = """\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "demo"
version = "0.1.0.dev0"
description = "A demo."
dependencies = ["httpx>=0.27,<1"]

[dependency-groups]
dev = ["ruff>=0.6"]
"""
LOCK = """\
version = 1
requires-python = ">=3.11"

[[package]]
name = "demo"
version = "0.1.0.dev0"
source = { editable = "." }
dependencies = [
    { name = "httpx" },
]

[[package]]
name = "httpx"
version = "0.27.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "ruff"
version = "0.6.1"
source = { registry = "https://pypi.org/simple" }
"""


def _env(home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CONFIG_NOSYSTEM="1",
        HOME=str(home),
        GIT_AUTHOR_NAME="synthetic",
        GIT_AUTHOR_EMAIL=f"synthetic{AT}example.invalid",
        GIT_COMMITTER_NAME="synthetic",
        GIT_COMMITTER_EMAIL=f"synthetic{AT}example.invalid",
    )
    return env


class Repo:
    def __init__(self, tmp: Path, pyproject: str = PYPROJECT, lock: str = LOCK) -> None:
        self.dir = tmp / "repo"
        self.dir.mkdir()
        self.home = tmp / "home"
        self.home.mkdir()
        self.env = _env(self.home)
        self.git("init", "-q", "-b", "main")
        self.base = self.commit(pyproject, lock)

    def git(self, *args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixed argv
            ["git", "-C", str(self.dir), *args],  # noqa: S607 - git from PATH
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def commit(self, pyproject: str, lock: str) -> str:
        # Bytes, not write_text: a text-mode write turns \n into \r\n on Windows, and then the
        # digest below (of bytes) and the tool's (of bytes) would cover other text than the repo's.
        (self.dir / "pyproject.toml").write_bytes(pyproject.encode("utf-8"))
        (self.dir / "uv.lock").write_bytes(lock.encode("utf-8"))
        self.git("add", "pyproject.toml", "uv.lock")
        self.git("commit", "-q", "--allow-empty", "-m", "synthetic")
        return self.git("rev-parse", "HEAD").strip()

    def delta_digest(self) -> str:
        diff = subprocess.run(  # noqa: S603 - fixed argv
            ["git", "-C", str(self.dir), "diff", self.base, "HEAD", "--", "uv.lock"],  # noqa: S607
            env=self.env,
            capture_output=True,
            check=True,
        ).stdout  # raw bytes, as the tool hashes them (text mode would fold \r\n)
        return hashlib.sha256(diff).hexdigest()

    def run(self, reviewed: str | None) -> subprocess.CompletedProcess[str]:
        argv = [sys.executable, str(SCRIPT), "--repo", str(self.dir), "--base", self.base]
        if reviewed is not None:
            argv += ["--reviewed", reviewed]
        # The tool's git sees the same configuration as the git that made the commits.
        return subprocess.run(  # noqa: S603 - fixed argv, this interpreter
            argv, capture_output=True, text=True, check=False, timeout=60, env=self.env
        )


ZEROS = "0" * 64


def test_the_synthetic_repository_files_have_unix_line_endings(tmp_path: Path) -> None:
    """The digest of the reviewed delta is of bytes: a CRLF write (Windows text mode) would make
    it differ from what the tool computes from the same repository."""
    repo = Repo(tmp_path)
    for name in ("pyproject.toml", "uv.lock"):
        assert b"\r" not in (repo.dir / name).read_bytes()


def test_unchanged_tables_and_identical_lock_pass(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    repo.commit(PYPROJECT, LOCK)
    done = repo.run(ZEROS)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "LOCK-DELTA OK" in done.stdout


def test_own_version_bump_alone_in_the_lock_passes(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    repo.commit(
        PYPROJECT.replace("0.1.0.dev0", "0.1.0"),
        LOCK.replace('name = "demo"\nversion = "0.1.0.dev0"', 'name = "demo"\nversion = "0.1.0"'),
    )
    done = repo.run(ZEROS)
    assert done.returncode == 0, done.stdout + done.stderr


def test_lock_drift_with_unrelated_pyproject_edit(tmp_path: Path) -> None:
    """Plant: an unrelated pyproject field changes and the lock drifts consistently (a dev
    dependency moves within its range). The tables are unchanged, so the lock must be identical."""
    repo = Repo(tmp_path)
    repo.commit(
        PYPROJECT.replace("A demo.", "A demo, reworded."),
        LOCK.replace('name = "ruff"\nversion = "0.6.1"', 'name = "ruff"\nversion = "0.6.9"'),
    )
    for reviewed in (
        ZEROS,
        repo.delta_digest(),
    ):  # even the digest of its own drift cannot bless it
        done = repo.run(reviewed)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "LOCK-DELTA FAIL" in done.stdout


def test_lock_drift_with_unrelated_edit_in_the_real_lock(tmp_path: Path) -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    repo = Repo(tmp_path, pyproject, lock)
    marker = 'name = "ruff"\nversion = "'
    assert marker in lock
    start = lock.index(marker) + len(marker)
    end = lock.index('"', start)
    repo.commit(
        pyproject.replace("Check whether", "Verify whether", 1),
        lock[:start] + "99.0.0" + lock[end:],
    )
    done = repo.run(repo.delta_digest())
    assert done.returncode == 1, done.stdout + done.stderr


def _with_new_dev_dependency(repo: Repo) -> None:
    repo.commit(
        PYPROJECT.replace('dev = ["ruff>=0.6"]', 'dev = ["ruff>=0.6", "mypy>=1.11"]'),
        LOCK
        + '\n[[package]]\nname = "mypy"\nversion = "1.11.0"\n'
        + 'source = { registry = "https://pypi.org/simple" }\n',
    )


def test_lock_changes_match_reviewed_delta(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    _with_new_dev_dependency(repo)
    ok = repo.run(repo.delta_digest())
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "reviewed" in ok.stdout
    for wrong in (ZEROS, "", repo.delta_digest().upper()[:-1] + "0", "not-a-digest"):
        bad = repo.run(wrong)
        assert bad.returncode == 1, (wrong, bad.stdout + bad.stderr)
    assert repo.run(None).returncode == 2  # the digest is mandatory


@pytest.mark.parametrize(
    "edit",
    [
        ('dependencies = ["httpx>=0.27,<1"]', 'dependencies = ["httpx>=0.28,<1"]'),
        ('dev = ["ruff>=0.6"]', 'dev = ["ruff>=0.7"]'),
        ('requires = ["hatchling"]', 'requires = ["hatchling>=1.26"]'),
        ("[project]\n", '[project]\nrequires-python = ">=3.12"\n'),
        (
            "\n[dependency-groups]",
            '\n[tool.uv]\nconstraint-dependencies = ["h11>=0.14"]\n\n[dependency-groups]',
        ),
    ],
)
def test_every_dependency_table_counts_as_a_change(tmp_path: Path, edit: tuple[str, str]) -> None:
    repo = Repo(tmp_path)
    repo.commit(PYPROJECT.replace(*edit), LOCK.replace("0.6.1", "0.7.0"))
    assert repo.run(ZEROS).returncode == 1  # tables changed, unreviewed delta
    assert repo.run(repo.delta_digest()).returncode == 0


def test_unknown_base_fails(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    repo.base = "0" * 40
    done = repo.run(ZEROS)
    assert done.returncode in (1, 2), done.stdout + done.stderr
    assert "LOCK-DELTA OK" not in done.stdout
