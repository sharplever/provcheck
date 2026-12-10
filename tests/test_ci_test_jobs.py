"""The CI jobs that run the whole suite provide what the export tests need offline."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
SUITE_JOBS = ("test", "test-os", "minimum-versions", "fresh-resolution")


def _steps_before_pytest(job: str) -> list[dict]:
    steps = CI["jobs"][job]["steps"]
    i = next(n for n, s in enumerate(steps) if "pytest" in str(s.get("run", "")))
    return steps[:i]


def test_every_suite_job_puts_gitleaks_on_path_before_pytest() -> None:
    for job in SUITE_JOBS:
        assert any(
            "GITHUB_PATH" in str(s.get("run", "")) and "gitleaks" in str(s.get("run", ""))
            for s in _steps_before_pytest(job)
        ), job


def test_every_suite_job_caches_the_pinned_zizmor_before_pytest() -> None:
    # tools/export_public.sh runs zizmor with `uv tool run --offline`; a fresh runner has no copy
    for job in SUITE_JOBS:
        assert any(
            'uv tool run "$ZIZMOR" --version' in str(s.get("run", ""))
            for s in _steps_before_pytest(job)
        ), job


def test_the_minimum_versions_job_caches_the_locked_docs_group() -> None:
    # tests/test_gate.py runs the gate's docs step (`uv run --offline --only-group docs`), and this
    # job installs the floors without the docs group, so a fresh runner has no locked mkdocs
    assert any(
        "uv sync --locked --only-group docs" in str(s.get("run", ""))
        for s in _steps_before_pytest("minimum-versions")
    )


def test_no_step_needs_unzip() -> None:
    # The hosted Windows image of 2026-12-07 no longer ships unzip; the gitleaks step there
    # failed with "unzip: command not found" before any test ran.
    for name, job in CI["jobs"].items():
        for step in job.get("steps", []):
            assert "unzip " not in str(step.get("run", "")), name
