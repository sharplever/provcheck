"""The release candidate carries one version in every file that states it."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import provcheck

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "pyproject.toml",
    "src/provcheck/__init__.py",
    "CITATION.cff",
    "README.md",
    "docs/index.md",
    "docs/limits.md",
    "uv.lock",
    "CHANGELOG.md",
    *[f"examples/{p.name}" for p in sorted((ROOT / "examples").glob("*.json"))],
]
STATEMENT = re.compile(r"^This is version (\d\S*?)[:.]\s", re.M)


def _lock_version(text: str, name: str) -> str:
    match = re.search(
        rf'^\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "([^"]+)"', text, re.M
    )
    assert match, "the project's own entry is missing from uv.lock"
    return match.group(1)


def _released(changelog: str) -> list[str]:
    return re.findall(r"^## \[(\d[^\]]*)\]", changelog, re.M)


def collect(root: Path) -> dict[str, str]:
    """Every stated version under `root`, by where it is stated."""
    found: dict[str, str] = {}
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    found["pyproject.toml"] = project["version"]
    init = (root / "src/provcheck/__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    assert match
    found["src/provcheck/__init__.py"] = match.group(1)
    cff = (root / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r"^version: (\S+)$", cff, re.M)
    assert match
    found["CITATION.cff"] = match.group(1)
    for name in ("README.md", "docs/index.md", "docs/limits.md"):
        match = STATEMENT.search((root / name).read_text(encoding="utf-8"))
        assert match, f"{name} does not state the version"
        found[name] = match.group(1)
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    found["uv.lock"] = _lock_version(lock, project["name"])
    for path in sorted((root / "examples").glob("*.json")):
        found[f"examples/{path.name}"] = json.loads(path.read_text(encoding="utf-8"))[
            "tool_version"
        ]
    # The changelog: the newest release heading is this version once the release notes are built;
    # until then the unreleased fragments are still in changes/ and no heading names it.
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    pending = [p for p in (root / "changes").iterdir() if p.name != ".gitkeep"]
    headings = _released(changelog)
    if pending:
        built = found["pyproject.toml"] in headings
        found["CHANGELOG.md"] = "heading-and-fragments" if built else found["pyproject.toml"]
    else:
        found["CHANGELOG.md"] = headings[0] if headings else "no-release-heading"
    return found


def test_version_consistent_across_files() -> None:
    found = collect(ROOT)
    assert len(set(found.values())) == 1, found
    cli = subprocess.run(
        [
            sys.executable,
            "-c",
            "from provcheck.cli import main; raise SystemExit(main(['--version']))",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert cli.stdout.strip() == f"provcheck {found['pyproject.toml']}", cli.stdout + cli.stderr
    assert provcheck.__version__ == found["pyproject.toml"]


def _copy(tmp: Path) -> Path:
    for name in (*FILES, "changes"):
        src = ROOT / name
        dst = tmp / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    return tmp


ANOTHER = "9.9.9"
EDITS = {  # file -> (pattern, replacement) stating another version in that one file
    "pyproject.toml": (r'^version = "[^"]+"', f'version = "{ANOTHER}"'),
    "src/provcheck/__init__.py": (r'^__version__ = "[^"]+"', f'__version__ = "{ANOTHER}"'),
    "CITATION.cff": (r"^version: \S+", f"version: {ANOTHER}"),
    "README.md": (r"This is version \d\S*?([:.]\s)", rf"This is version {ANOTHER}\1"),
    "docs/index.md": (r"This is version \d\S*?([:.]\s)", rf"This is version {ANOTHER}\1"),
    "docs/limits.md": (r"This is version \d\S*?([:.]\s)", rf"This is version {ANOTHER}\1"),
    "uv.lock": (r'(name = "provcheck"\nversion = ")[^"]+', rf"\g<1>{ANOTHER}"),
    "examples/check.json": (r'"tool_version": "[^"]+"', f'"tool_version": "{ANOTHER}"'),
}


@pytest.mark.parametrize("name", sorted(EDITS))
def test_one_file_with_another_version_is_caught(name: str, tmp_path: Path) -> None:
    """Plant: one file states another version; the consistency check sees it."""
    root = _copy(tmp_path)
    assert len(set(collect(root).values())) == 1
    pattern, replacement = EDITS[name]
    path = root / name
    text, count = re.subn(
        pattern, replacement, path.read_text(encoding="utf-8"), count=1, flags=re.M
    )
    assert count == 1
    path.write_text(text, encoding="utf-8")
    assert len(set(collect(root).values())) > 1, name


def test_changelog_heading_missing_is_caught(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    for p in (root / "changes").iterdir():
        if p.name != ".gitkeep":
            p.unlink()
    (root / "CHANGELOG.md").write_text("# Changelog\n\n## [0.0.1] - 2020-01-01\n", encoding="utf-8")
    assert len(set(collect(root).values())) > 1
