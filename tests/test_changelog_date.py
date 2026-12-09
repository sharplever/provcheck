"""ci/changelog_date.py and ci/release_notes.py agree on which heading is the release heading."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "ci" / "changelog_date.py"
NOTES = ROOT / "ci" / "release_notes.py"
DAY = "2026-12-10"  # injected: no test reads the clock


def _load():  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(SCRIPT.parent))  # the sibling module the script imports
    try:
        spec = importlib.util.spec_from_file_location("changelog_date", SCRIPT)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPT.parent))
    return module


V = "0.1.0"


def _check(text: str, day: str = DAY, version: str = V, require_date: bool = False) -> str | None:
    return _load().check(text, day, version, require_date)


def _log(heading: str) -> str:
    return f"# Changelog\n\nintro\n\n{heading}\n\n- One.\n\n## [0.0.1] - 2020-01-01\n\n- Old.\n"


def _notes(text: str, tmp_path: Path, version: str = V) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(text, encoding="utf-8")
    return subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(NOTES), version, "--changelog", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "heading",
    ["## [0.1.0] - UNRELEASED", f"## [0.1.0] - {DAY}"],
)
def test_accepted_headings(heading: str) -> None:
    assert _check(_log(heading)) is None


@pytest.mark.parametrize(
    "heading",
    [
        "## [0.1.0] - 2026-12-09",  # yesterday
        "## [0.1.0] - 2026-12-11",  # tomorrow
        "## [0.1.0] - 2026-13-10",  # malformed: no such month
        "## [0.1.0] - 2026-1-10",
        "## [0.1.0] - unreleased",
        "## [0.1.0] - Unreleased",
        "## [0.1.0] - UNRELEASED (soon)",
        "## [0.1.0] -",
        "## [0.1.0]",
        "## [0.1.0] - 20261210",
        f"## [0.1.0] - {DAY} ",  # strict: the line is exactly the heading
        f"##  [0.1.0] - {DAY}",
    ],
)
def test_refused_headings(heading: str) -> None:
    assert _check(_log(heading)) is not None


def test_missing_heading_is_refused() -> None:
    assert _check("# Changelog\n\nno releases\n") is not None
    assert _check("") is not None


def test_a_dated_changelog_passes_both_tools(tmp_path: Path) -> None:
    """The same candidate goes through the date check and the release-notes cut."""
    text = _log(f"## [0.1.0] - {DAY}")
    assert _check(text) is None
    done = _notes(text, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "- One.\n"
    # the placeholder is accepted by the check too, and the notes are cut the same way
    text = _log("## [0.1.0] - UNRELEASED")
    assert _check(text) is None
    assert _notes(text, tmp_path).stdout == "- One.\n"


def test_the_checked_version_must_be_the_first_version_heading() -> None:
    assert _check(f"## [0.1.0] - {DAY}\n\n- x\n\n## [0.0.1] - 2020-01-01\n") is None
    newer = f"## [0.2.0] - {DAY}\n\n- x\n\n## [0.1.0] - {DAY}\n"
    assert "first" in (_check(newer) or "")
    assert _check(f"## [0.2.0] - {DAY}\n\n## [0.1.0] - 2020-01-01\n") is not None
    assert _check(f"## [0.2.0] - {DAY}\n", version="0.2.0") is None


def test_version_mismatch_is_refused() -> None:
    assert _check(_log(f"## [0.2.0] - {DAY}")) is not None  # the project is 0.1.0
    assert _check(_log(f"## [0.1.0] - {DAY}"), version="0.3.0") is not None


def test_a_duplicate_heading_is_refused() -> None:
    text = f"## [0.1.0] - {DAY}\n\n- x\n\n## [0.1.0] - 2020-01-01\n"
    assert "more than one" in (_check(text) or "")


def test_headings_inside_a_fence_are_text() -> None:
    text = f"## [0.1.0] - {DAY}\n\n```\n## [9.9.9] - 1999-01-01\n```\n"
    assert _check(text) is None
    # a heading that only appears inside a fence is not a heading
    assert _check(f"```\n## [0.1.0] - {DAY}\n```\n") is not None
    assert _check(f"~~~\n## [0.1.0] - {DAY}\n~~~\n") is not None
    assert _check(f"   ```\n## [0.1.0] - {DAY}\n   ```\n") is not None


@pytest.mark.parametrize(
    "closer",
    ["``` trailing", "~~~", "``", "    ```", "```x"],  # none of these closes a ``` fence
)
def test_a_bad_closing_fence_leaves_the_fence_open(closer: str, tmp_path: Path) -> None:
    text = f"```\ncode\n{closer}\n## [0.1.0] - {DAY}\n"
    assert _check(text) is not None  # the fence stays open: refused
    assert _notes(text, tmp_path).returncode == 2  # the cut agrees


@pytest.mark.parametrize("closer", ["```", "````", "   ```", "```  ", "```\t"])
def test_a_good_closing_fence_closes(closer: str, tmp_path: Path) -> None:
    text = f"```\ncode\n{closer}\n## [0.1.0] - {DAY}\n\n- One.\n"
    assert _check(text) is None
    assert _notes(text, tmp_path).stdout == "- One.\n"


def test_a_longer_opening_fence_needs_a_longer_closer(tmp_path: Path) -> None:
    text = f"````\n```\n## [0.1.0] - {DAY}\n"
    assert _check(text) is not None
    assert _notes(text, tmp_path).returncode == 2


def test_four_space_indent_is_not_a_fence() -> None:
    assert _check(f"    ```\n## [0.1.0] - {DAY}\n") is None


def test_the_only_html_comment_is_the_towncrier_marker() -> None:
    marker = "<!-- towncrier release notes start -->"
    assert _check(f"{marker}\n\n## [0.1.0] - {DAY}\n") is None
    for text in (
        f"## [0.1.0] - {DAY}\n\nuse `<!--` here\n\n## [0.0.1] - 2020-01-01\n",  # inline code
        f"## [0.1.0] - {DAY}\n\n```\n<!--\n```\n",  # in a code block
        f"<!--\n## [0.1.0] - {DAY}\n-->\n## [0.1.0] - 2020-01-01\n",  # heading in a comment
        f"<!-- ## [0.1.0] - {DAY} -->\n## [0.1.0] - {DAY}\n",
        f"{marker}\n{marker}\n## [0.1.0] - {DAY}\n",  # the marker twice
        f"{marker} \n## [0.1.0] - {DAY}\n",  # not exactly the marker line
        f"{marker} <!-- x -->\n## [0.1.0] - {DAY}\n",
    ):
        assert "<!--" in (_check(text) or ""), text


def test_a_backtick_run_followed_by_a_backtick_is_refused() -> None:
    text = f"## [0.1.0] - {DAY}\n\n``` inline ``` span\n\n## [0.0.1] - 2020-01-01\n"
    assert "ambiguous" in (_check(text) or "")
    assert _check(f"## [0.1.0] - {DAY}\n\n   ```a`b\n```\n") is not None
    # a tilde line holding a backtick is a fence (the rule is for backtick fences)
    assert _check(f"## [0.1.0] - {DAY}\n\n~~~ a`b\n~~~\n") is None


def test_an_unclosed_fence_is_refused() -> None:
    assert "still open" in (_check(f"## [0.1.0] - {DAY}\n\n```\ncode\n") or "")
    assert _check(f"## [0.1.0] - {DAY}\n\n~~~\ncode\n``` \n") is not None


def test_require_date_refuses_the_placeholder() -> None:
    text = _log("## [0.1.0] - UNRELEASED")
    assert _check(text) is None
    assert "date is required" in (_check(text, require_date=True) or "")
    assert _check(_log(f"## [0.1.0] - {DAY}"), require_date=True) is None
    assert _check(_log("## [0.1.0] - 2026-12-09"), require_date=True) is not None


def test_release_section_returns_suffix_and_body() -> None:
    mod = _load()
    suffix, body = mod.release_section(_log(f"## [0.1.0] - {DAY}"), V)
    assert (suffix, body) == (DAY, "- One.")
    assert issubclass(mod.Refused, ValueError)
    with pytest.raises(mod.Refused):
        mod.release_section("", V)


def test_a_towncrier_shaped_changelog_is_accepted_and_cut_identically(tmp_path: Path) -> None:
    text = (
        "# Changelog\n\nAll notable changes.\n\n<!-- towncrier release notes start -->\n\n"
        f"## [0.1.0] - {DAY}\n\n### Added\n\n- One, with `code`.\n\n"
        "```sh\n## not a heading\n```\n\n"
        "### Fixed\n\n- Two.\n\n## [0.0.1] - 2020-01-01\n\n- Old.\n"
    )
    assert _check(text) is None
    mod = _load()
    expected = mod.release_section(text, V)[1]
    done = _notes(text, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == expected + "\n"
    assert "Old." not in done.stdout and "## not a heading" in done.stdout


def test_release_notes_refuses_where_the_parser_refuses(tmp_path: Path) -> None:
    for text in (
        f"## [0.2.0] - {DAY}\n\n- x\n\n## [0.1.0] - {DAY}\n\n- y\n",  # newer above
        f"## [0.1.0] - {DAY}\n\n- x\n\n## [0.1.0] - {DAY}\n\n- y\n",  # duplicate
        f"## [0.1.0] - {DAY}\n\nuse `<!--`\n\n## [0.0.1] - 2020-01-01\n",
        f"## [0.1.0] - {DAY}\n\n```\nunclosed\n",
        "## [0.1.0] - 2026-13-40\n\n- x\n",
    ):
        done = _notes(text, tmp_path)
        assert done.returncode == 2 and done.stdout == "", text
        assert done.stderr.startswith("release_notes:"), text


def test_the_real_changelog_is_accepted_for_the_project_version() -> None:
    import tomllib

    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    suffix, body = _load().release_section((ROOT / "CHANGELOG.md").read_text("utf-8"), version)
    assert suffix and body.strip()  # structure only: the date state is the gate's business


def _cli(tmp_path: Path, heading: str, day: str, *extra: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(_log(heading), encoding="utf-8")
    return subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(SCRIPT), str(path), "--today", day, "--version", V, *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_exit_codes(tmp_path: Path) -> None:
    assert _cli(tmp_path, "## [0.1.0] - UNRELEASED", DAY).returncode == 0
    assert _cli(tmp_path, f"## [0.1.0] - {DAY}", DAY).returncode == 0
    bad = _cli(tmp_path, "## [0.1.0] - 2026-12-09", DAY)
    assert bad.returncode == 1 and "changelog_date" in bad.stderr
    assert _cli(tmp_path, "## [0.1.0] - UNRELEASED", "yesterday").returncode == 2
    strict = _cli(tmp_path, "## [0.1.0] - UNRELEASED", DAY, "--require-date")
    assert strict.returncode == 1 and strict.stderr.count("\n") == 1
    assert _cli(tmp_path, f"## [0.1.0] - {DAY}", DAY, "--require-date").returncode == 0


def test_cli_requires_the_version(tmp_path: Path) -> None:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(_log("## [0.1.0] - UNRELEASED"), encoding="utf-8")
    done = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(SCRIPT), str(path), "--today", DAY],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2 and "--version" in done.stderr


def test_cli_missing_file(tmp_path: Path) -> None:
    done = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(SCRIPT), str(tmp_path / "absent.md"), "--today", DAY, "--version", V],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2
