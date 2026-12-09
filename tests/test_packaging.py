"""The built distributions hold only what is meant to ship.

The build runs on a copy of the tracked files with caches planted in it (what a checkout
holds after the suite ran), offline, with the hatchling of the test environment.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import pytest

from provcheck.envelope import SCHEMA_VERSIONS
from public_scrub import scan

ROOT = Path(__file__).resolve().parent.parent
SDIST_TOP = {
    "PKG-INFO",
    ".gitignore",  # hatchling always adds it
    "pyproject.toml",
    "mkdocs.yml",
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
}
SDIST_DIRS = {"src", "tests", "tools", "docs", "examples", "changes"}
CACHE_PARTS = {"__pycache__", ".hypothesis", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],  # noqa: S607 - git from PATH, fixed argv
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    return [n for n in out if n and (ROOT / n).is_file()]


@pytest.fixture(scope="module")
def dists(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    work = tmp_path_factory.mktemp("build")
    src = work / "checkout"
    for name in _tracked():
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    # What a checkout holds after a test run: caches, one with an absolute path in it.
    planted = "/" + "home/someone/checkout\n"
    for cache in (
        ".hypothesis/constants/0123abcd",
        "src/provcheck/__pycache__/cli.cpython-312.pyc",
        "tests/__pycache__/conftest.cpython-312.pyc",
        ".pytest_cache/v/cache/lastfailed",
        "tests/.hypothesis/examples/x",
    ):
        (src / cache).parent.mkdir(parents=True, exist_ok=True)
        (src / cache).write_text(planted, encoding="utf-8")
    out = work / "dist"
    subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, "-m", "hatchling", "build", "-t", "sdist", "-t", "wheel", "-d", str(out)],
        cwd=src,
        check=True,
        capture_output=True,
    )
    [sdist] = out.glob("*.tar.gz")
    [wheel] = out.glob("*.whl")
    return sdist, wheel, work


def _no_cache(names: list[str]) -> None:
    for name in names:
        parts = PurePosixPath(name).parts
        assert not CACHE_PARTS & set(parts), name
        assert not name.endswith(".pyc"), name
        assert not name.startswith("/") and ".." not in parts, name


def test_sdist_holds_only_the_allowlist(dists: tuple[Path, Path, Path]) -> None:
    sdist, _, work = dists
    with tarfile.open(sdist) as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        names = [m.name for m in members]
        unpacked = work / "sdist"
        tar.extractall(unpacked, filter="data")
    top = {PurePosixPath(n).parts[0] for n in names}
    assert len(top) == 1
    inner = [PurePosixPath(*PurePosixPath(n).parts[1:]) for n in names]
    for path in inner:
        if len(path.parts) == 1:
            assert path.name in SDIST_TOP, path
        else:
            assert path.parts[0] in SDIST_DIRS, path
    _no_cache(names)
    for version in SCHEMA_VERSIONS:
        assert PurePosixPath(f"src/provcheck/schemas/envelope-{version}.json") in inner
    files = sorted((p for p in unpacked.rglob("*") if p.is_file()), key=str)
    assert files and scan(files) == []  # no absolute path, key or id


def test_wheel_holds_the_package_only(dists: tuple[Path, Path, Path]) -> None:
    _, wheel, work = dists
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        zf.extractall(work / "wheel")  # noqa: S202 - our own wheel, built just now, into a tmp dir
    for name in names:
        first = PurePosixPath(name).parts[0]
        assert first == "provcheck" or first.startswith("provcheck-"), name
    _no_cache(names)
    for version in SCHEMA_VERSIONS:
        assert f"provcheck/schemas/envelope-{version}.json" in names
    assert "provcheck/py.typed" in names
    assert "provcheck/probe/tasks.json" in names
    shipped = json.loads((work / "wheel" / "provcheck" / "probe" / "tasks.json").read_text())
    assert set(shipped) == {"short-text", "short-json", "long-text", "capped-text"}
    files = [p for p in (work / "wheel").rglob("*") if p.is_file()]
    assert scan(files) == []
