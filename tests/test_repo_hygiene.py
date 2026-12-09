"""Repository hygiene: reads the CI files, the lock and the git checkout (not in the sdist)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent


def test_minimum_constraints_are_the_declared_floors() -> None:
    """The minimum-versions job pins exactly the floors pyproject declares."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    floors = {}
    for spec in [*project["dependencies"], *project["optional-dependencies"]["schema"]]:
        req = Requirement(spec)
        [low] = [s.version for s in req.specifier if s.operator == ">="]
        floors[req.name] = low
    pinned = {}
    for line in (ROOT / "ci" / "minimum-constraints.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = line.split("==")
            pinned[name] = version
    assert {k: Version(v) for k, v in pinned.items()} == {k: Version(v) for k, v in floors.items()}
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "--group test" in ci and "ci/minimum-constraints.txt" in ci
    groups = data["dependency-groups"]
    assert {"include-group": "test"} in groups["dev"]
    assert any(Requirement(d).name == "hypothesis" for d in groups["test"])


def test_quality_and_security_tools_are_wired_and_pinned() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    hooks = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    pins = {
        "pip-audit": "2.10.1",
        "codespell": "2.4.3",
        "zizmor": "1.32.0",
    }
    for tool, version in pins.items():
        assert f'"{tool}=={version}"' in ci, tool
        assert f"| {version} |" in contributing, tool
    # Built and checked by the local release gate only: CI never builds, so no pin in ci.yml.
    assert (
        "| check-wheel-contents | 0.6.3 |" in contributing and "| twine | 7.0.0 |" in contributing
    )
    assert 'GITLEAKS_VERSION: "8.30.1"' in ci and "--redact" in ci
    assert 'SHELLCHECK_VERSION: "0.12.0"' in ci and "| shellcheck | 0.12.0 |" in contributing
    assert 'grep -Fx "version: $SHELLCHECK_VERSION"' in ci
    assert "sha256sum -c -" in ci
    assert "defaults:\n  run:\n    shell: bash\n" in ci  # pipefail in every run step
    assert "fetch-depth: 0" in ci and "persist-credentials: false" in ci
    assert "permissions: {}" in ci and "schedule:" in ci
    assert "gitleaks/gitleaks" in hooks and "codespell-project/codespell" in hooks
    assert "# frozen: v8.30.1" in hooks and "# frozen: v2.4.3" in hooks
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "S" in data["tool"]["ruff"]["lint"]["select"]


# What a public file must not carry: labels from the project's private planning and review
# trail. A comment says the plain reason instead. The VERIFY row ids (V1 to V17) are the tool's
# own public table and stay.
_PRIVATE = re.compile(
    r"\bruling \d|\bP\d-\d|"
    r"gate (?:fix|review)|gate after|fix round|fix wave|carry-over|\bplan [0-9]|\btasks? \d+|"
    r"\bround \d|probe q[a-z0-9]|\bcontroller\b|\bledger\b|\.superpowers|§|"
    r"\bspec (?:§|section|\d)",
    re.IGNORECASE,
)
# Case-sensitive on purpose: a one-letter label such as I6, F3 or C2 is not a word.
_LABELS = re.compile(r"\bD\d{1,2}\b|\b[CINF]\d{1,2}\b|\bRulings?\b")
_VERIFY_IDS = re.compile(r"\bV(?:1[0-7]|[1-9])\b")
_PUBLIC_TEXT = {".py", ".md", ".toml", ".yml", ".yaml", ".sh", ".txt", ".cff", ".cfg", ".json"}
# The one line that may name the private working folder: the ignore rule that keeps it out.
_ALLOWED = {(".gitignore", ".superpowers/")}


def _public_files() -> list[Path]:
    import subprocess

    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],  # noqa: S607 - git from PATH, fixed argv
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    skip = ("tests/vectors/", "uv.lock", "tests/test_repo_hygiene.py")
    return [
        ROOT / n
        for n in out
        if n
        and not n.startswith(skip)
        and Path(n).suffix in _PUBLIC_TEXT | {""}
        and (ROOT / n).is_file()
    ]


def test_no_private_planning_references_in_public_files() -> None:
    found = []
    for path in _public_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.split("\n"), start=1):
            line = _VERIFY_IDS.sub("", line)
            if (path.name, line.strip()) in _ALLOWED:
                continue
            if _PRIVATE.search(line) or _LABELS.search(line):
                found.append(f"{path.relative_to(ROOT)}:{number}")
    assert found == []


def test_the_private_reference_check_catches_what_it_should() -> None:
    for line in (
        "# Ruling 12: a partial input",
        "reviewed in P9-99",
        "the identity basis (D15)",
        "# --- I6: anonymity ---",
        "# gate fix F4: lines",
        "(Task 99's shape)",
        "the dry run and watch output, Tasks 98-99",
        "before any policy lookup or grouping (C2)",
        "until Plan 9 fills them",
        "see spec §6.1",
        "(spec 6.8: notify)",
        "the controller said so",
        "recorded in the ledger",
        "a fix wave",
        "after round 2",
        "plan 9 fills it",
        "# Controller ruling",
        "(ruling 5)",
        "Ruling: what",
        ".superpowers/notes",
    ):
        assert _PRIVATE.search(line) or _LABELS.search(line), line
    for line in ("# VERIFY: V3, V14 (unit and wire type)", "def load(spec: str) -> None:"):
        text = _VERIFY_IDS.sub("", line)
        assert not _PRIVATE.search(text) and not _LABELS.search(text), line
