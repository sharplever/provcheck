"""CI runs tests and lint only: no workflow uploads, publishes or releases anything."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

# Matched on every string scalar anywhere in a workflow (run, env, with, defaults, keys), after
# YAML scalar folding, line continuations and whitespace runs are collapsed to one space.
_FORBIDDEN = {
    "upload-artifact": re.compile(r"upload-artifact", re.IGNORECASE),
    "pypi publish action": re.compile(r"pypa/gh-action-pypi-publish", re.IGNORECASE),
    "twine": re.compile(r"\btwine\b", re.IGNORECASE),
    "uv publish": re.compile(r"\buv publish\b"),
    "gh release": re.compile(r"\bgh release\b"),
}
_WRITE_SCOPES = {"contents", "id-token"}


def _scalar_violations(text: str, where: str) -> list[str]:
    flat = re.sub(r"\s+", " ", re.sub(r"\\\s*\n", " ", text))
    return [f"{where}: {name}" for name, rx in _FORBIDDEN.items() if rx.search(flat)]


def _walk(node: object, where: str) -> list[str]:
    found: list[str] = []
    if isinstance(node, str):
        found += _scalar_violations(node, where)
    elif isinstance(node, dict):
        for key, value in node.items():
            here = f"{where}/{key}"
            found += _scalar_violations(str(key), f"{here} (key)")
            if key == "permissions":
                found += _permission_violations(value, here)
            found += _walk(value, here)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found += _walk(item, f"{where}[{index}]")
    return found


def _permission_violations(value: object, where: str) -> list[str]:
    if isinstance(value, str):
        return [f"{where}: {value}"] if value == "write-all" else []
    if isinstance(value, dict):
        return [
            f"{where}: {scope}: write"
            for scope, level in value.items()
            if scope in _WRITE_SCOPES and str(level).strip().lower() == "write"
        ]
    return []


def violations(text: str) -> list[str]:
    return _walk(yaml.safe_load(text), "")


def _workflow_files() -> list[Path]:
    return sorted(p for p in WORKFLOWS.iterdir() if p.suffix in {".yml", ".yaml"})


def test_ci_never_publishes() -> None:
    files = _workflow_files()
    assert files, "no workflow files found"
    found = {p.name: violations(p.read_text(encoding="utf-8")) for p in files}
    assert {k: v for k, v in found.items() if v} == {}


def _step(body: str) -> str:
    return f"jobs:\n  x:\n    steps:\n      - {body}\n"


def test_the_publish_check_catches_planted_defects() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    base = violations(ci)
    planted = (
        ci + "\n      - uses: actions/upload-artifact@v4\n        with:\n          path: dist\n"
    )
    assert any("upload-artifact" in v for v in violations(planted))
    assert violations(ci + "\n      # upload-artifact would be refused here\n") == base
    cases = {
        "flow mapping": 'permissions: {"contents": "write", "id-token": "write"}\njobs: {}\n',
        "block mapping": "permissions:\n  id-token: write\njobs: {}\n",
        "job level": "jobs:\n  x:\n    permissions: {contents: write}\n    steps: []\n",
        "write-all": "jobs:\n  x:\n    permissions: write-all\n    steps: []\n",
        "folded uv publish": _step("run: >-\n          uv\n          publish"),
        "continued uv publish": _step("run: |\n          uv \\\n            publish"),
        "gh release": _step("run: gh   release create v1"),
        "twine": _step("run: uv tool run twine upload dist/*"),
        "env command": "env:\n  COMMAND: uv publish\n" + _step("run: $COMMAND"),
        "job env folded": "jobs:\n  x:\n    env:\n      C: >-\n        gh\n        release\n",
        "with value": _step("uses: acme/x@v1\n        with:\n          cmd: twine upload"),
        "pypi action": _step("uses: pypa/gh-action-pypi-publish@v1"),
    }
    for name, text in cases.items():
        assert violations(text), name
    assert violations("permissions: {contents: read}\njobs: {}\n") == []


def test_ci_has_the_kept_jobs_and_no_build_jobs() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(r"^  ([a-z][a-z-]*):\n", ci.split("\njobs:\n", 1)[1], flags=re.MULTILINE)
    assert jobs == [
        "lint",
        "secrets",
        "audit",
        "workflows",
        "changelog",
        "test",
        "test-os",
        "minimum-versions",
        "fresh-resolution",
        "docs",
    ]
