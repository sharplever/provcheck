"""Release notes: towncrier builds CHANGELOG.md; ci/release_notes.py cuts one version out of it."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "ci" / "release_notes.py"
TYPES = ["added", "changed", "deprecated", "removed", "fixed", "security"]  # rendering order


def _run(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argument lists, no shell
        [*args], cwd=cwd, capture_output=True, text=True, check=False
    )


def _notes(changelog: Path, version: str) -> subprocess.CompletedProcess[str]:
    return _run(sys.executable, str(SCRIPT), version, "--changelog", str(changelog))


def test_draft_renders_all_types(tmp_path: Path) -> None:
    """A scratch copy with one fragment of every type renders one section per type."""
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy(ROOT / "CHANGELOG.md", tmp_path / "CHANGELOG.md")
    (tmp_path / "changes").mkdir()
    for kind in TYPES:
        (tmp_path / "changes" / f"+{kind}.{kind}.md").write_text(
            f"Sample {kind} entry.\n", encoding="utf-8"
        )
    done = _run(
        sys.executable, "-m", "towncrier", "build", "--draft", "--version", "0.1.0", cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    headings = re.findall(r"^### (.+)$", done.stdout, flags=re.MULTILINE)
    assert headings == [k.capitalize() for k in TYPES]
    for kind in TYPES:
        assert f"Sample {kind} entry." in done.stdout
    assert re.search(r"^## \[0\.1\.0\] - \d{4}-\d{2}-\d{2}$", done.stdout, flags=re.MULTILINE)
    # a draft writes nothing and consumes nothing
    assert len(list((tmp_path / "changes").iterdir())) == len(TYPES)
    assert (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8") == (
        ROOT / "CHANGELOG.md"
    ).read_text(encoding="utf-8")


def test_release_notes_extracts_section(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n\n"
        "## [0.1.0] - 2026-01-01\n\n### Added\n\n- One.\n\n### Fixed\n\n- Fix.\n\n"
        "## [0.0.9] - 2025-12-01\n\n- Older.\n\n"
        "[0.1.0]: https://example.invalid/0.1.0\n",
        encoding="utf-8",
    )
    done = _notes(changelog, "0.1.0")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "### Added\n\n- One.\n\n### Fixed\n\n- Fix.\n"
    assert "Older." not in done.stdout
    # the strict parser takes only the first version heading: an older one is refused
    assert _notes(changelog, "0.0.9").returncode == 2
    assert _notes(changelog, "0.1").returncode == 2  # a prefix of a version is not that version
    # a link definition at the foot of the file is not part of the last section
    changelog.write_text(
        "## [0.1.0] - 2026-01-01\n\n- One.\n\n[0.1.0]: https://example.invalid/0.1.0\n",
        encoding="utf-8",
    )
    assert _notes(changelog, "0.1.0").stdout == "- One.\n"


def test_missing_or_empty_exit_2(tmp_path: Path) -> None:
    assert SCRIPT.is_file()
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n\n## [0.3.0] - 2026-03-01\n\n   \n\n## [0.1.0] - 2026-01-01\n\n- One.\n",
        encoding="utf-8",
    )
    for version in ("0.3.0", "9.9.9", "Unreleased"):
        done = _notes(changelog, version)
        assert done.returncode == 2, version
        assert done.stdout == ""
        assert done.stderr.strip()
    assert _notes(tmp_path / "absent.md", "0.1.0").returncode == 2


def test_the_real_changelog_keeps_the_towncrier_marker() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.count("<!-- towncrier release notes start -->") == 1
    assert os.path.isdir(ROOT / "changes")


CI = ROOT / ".github" / "workflows" / "ci.yml"


def _changelog_job(text: str) -> str:
    return text.split("\n  changelog:\n", 1)[1].split("\n  test:\n", 1)[0]


def _uses(job: str) -> list[str]:
    """Every `uses` of every step of the job, wherever the key sits in the step."""
    parsed = yaml.safe_load("  changelog:\n" + job)["changelog"]
    return [step["uses"] for step in parsed["steps"] if "uses" in step]


def _job_problems(job: str) -> list[str]:
    problems = []
    runs = re.findall(r"^\s+run: \|?\n?(.*?)(?=\n\s{6}- |\Z)", job, flags=re.MULTILINE | re.DOTALL)
    if "${{" in "\n".join(runs):
        problems.append("expression interpolated inside run")
    uses = _uses(job)
    if len(uses) != 2 or not all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u) for u in uses):
        problems.append("an action is not pinned to a 40-hex SHA")
    for needle, label in (
        ("fetch-depth: 0", "full base history"),
        ("persist-credentials: false", "credentials kept"),
        ("contents: read", "least privilege"),
        ("LABELS: ${{ toJSON(github.event.pull_request.labels.*.name) }}", "label from env"),
        ('towncrier check --compare-with "origin/$BASE"', "the check itself"),
        ("no-changelog", "label exemption"),
    ):
        if needle not in job:
            problems.append(f"missing: {label}")
    return problems


def test_changelog_job_reads_the_label_from_env_and_fetches_history() -> None:
    job = _changelog_job(CI.read_text(encoding="utf-8"))
    assert _job_problems(job) == []
    uses = _uses(job)
    assert len(uses) == 2
    assert all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u) for u in uses), uses
    assert _job_problems(job.replace("@3d3c42e5aac5ba805825da76410c181273ba90b1", "@v7"))
    # plants: an interpolated label and a shallow checkout are both caught
    assert _job_problems(job.replace("jq -e", "test ${{ github.event.pull_request.labels }}"))
    assert _job_problems(job.replace("fetch-depth: 0", "fetch-depth: 1"))


def _exempts(job: str, labels_json: str) -> bool:
    """Run the job's own jq expression on a label list: True when the PR is exempt."""
    expr = re.search(r"jq -e '([^']+)'", job)
    assert expr, "the exemption must parse the label list with jq"
    done = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        ["jq", "-e", expr.group(1)],  # noqa: S607
        input=labels_json,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0


def test_label_exemption_is_exact_membership() -> None:
    job = _changelog_job(CI.read_text(encoding="utf-8"))
    assert "grep -Fq" not in job
    assert _exempts(job, '["no-changelog"]')
    assert _exempts(job, '[\n  "docs",\n  "no-changelog"\n]')
    assert not _exempts(job, "[]")
    assert not _exempts(job, '["no-changelog-yet"]')
    # plant: a label that merely contains the text must not exempt the pull request
    assert not _exempts(job, json.dumps(['team"no-changelog']))


def test_headings_inside_fenced_code_do_not_end_a_section(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "## [0.1.0] - 2026-01-01\n\n### Added\n\n- Example:\n\n```markdown\n## example\n```\n\n"
        "~~~\n## also example\n~~~\n\n- Kept after the fence.\n\n"
        "## [0.0.1] - 2025-01-01\n\n- Old.\n",
        encoding="utf-8",
    )
    done = _notes(changelog, "0.1.0")
    assert done.returncode == 0, done.stderr
    assert "## example" in done.stdout and "- Kept after the fence." in done.stdout
    assert "Old." not in done.stdout


def test_a_third_unpinned_action_in_any_key_order_is_caught() -> None:
    job = _changelog_job(CI.read_text(encoding="utf-8"))
    extra = "      - name: late\n        uses: actions/cache@v4\n"
    assert _job_problems(job.rstrip("\n") + "\n" + extra)


def test_fence_rules_follow_commonmark(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"

    def notes(body: str) -> str:
        changelog.write_text(
            f"## [0.1.0] - 2026-01-01\n\n{body}\n## [0.0.1] - 2025-01-01\n\n- Old.\n",
            encoding="utf-8",
        )
        done = _notes(changelog, "0.1.0")
        assert done.returncode == 0, done.stderr
        return done.stdout

    # a shorter fence line inside a longer fence does not close it
    out = notes("````\n```\n## example\n````\n\n- After.\n")
    assert "## example" in out and "- After." in out and "Old." not in out
    # a closer with text after it is not a closer
    out = notes("```\n``` not closing\n## example\n```\n\n- After.\n")
    assert "## example" in out and "- After." in out and "Old." not in out
    # a backtick line with an inline span is ambiguous: the strict parser refuses it
    changelog.write_text(
        "## [0.1.0] - 2026-01-01\n\n``` inline ``` span\n\n- After.\n", encoding="utf-8"
    )
    assert _notes(changelog, "0.1.0").returncode == 2
    # a tilde fence is not closed by backticks
    out = notes("~~~\n```\n## example\n~~~\n\n- After.\n")
    assert "## example" in out and "- After." in out and "Old." not in out
