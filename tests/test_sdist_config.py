"""The sdist ships the tests that run from an unpacked sdist, and leaves out the rest."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SDIST = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["hatch"]["build"][
    "targets"
]["sdist"]
LISTED = set((ROOT / "ci" / "expected_members" / "sdist.txt").read_text("utf-8").split())
# Every test file here reads the repository (CI files, the lock, the git checkout, tools/, ci/).
LEAVES_OUT = {
    "test_agent_files",
    "test_acceptance",
    "test_allowed_signers",
    "test_changelog_date",
    "test_ci_never_publishes",
    "test_ci_test_jobs",
    "test_docs_site",
    "test_export_public",
    "test_gate",
    "test_lock_delta",
    "test_members",
    "test_packaging",
    "test_pinned_shellcheck",
    "test_public_scrub",
    "test_readme_links",
    "test_release_notes",
    "test_repo_hygiene",
    "test_sdist_config",
    "test_smoke_dist",
    "test_version",
    "test_wheelhouse",
}


def test_the_sdist_excludes_exactly_the_repository_tests_and_no_tools() -> None:
    assert "tools" not in SDIST["only-include"]
    assert set(SDIST["exclude"]) == {f"tests/{n}.py" for n in LEAVES_OUT}


def test_the_member_list_matches_the_config() -> None:
    on_disk = {p.stem for p in (ROOT / "tests").glob("test_*.py")}
    assert on_disk >= LEAVES_OUT
    assert {f"tests/{n}.py" for n in on_disk - LEAVES_OUT} <= LISTED
    assert not {f"tests/{n}.py" for n in LEAVES_OUT} & LISTED
    assert not [m for m in LISTED if m.startswith("tools/")]


def test_a_shipped_test_never_imports_the_tooling_it_leaves_out() -> None:
    for path in (ROOT / "tests").glob("test_*.py"):
        if path.stem in LEAVES_OUT:
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import) (public_scrub|lock_delta)\b", text, re.M), path
        assert not re.search(r"from tests\.(" + "|".join(LEAVES_OUT) + r")\b", text), path
