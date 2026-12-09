"""The documentation site: the nav lists the files, the strict build passes, the quickstart runs."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
INDEX = DOCS / "index.md"
_QUICKSTART = re.compile(
    r"<!-- quickstart:begin -->\n```console\n(?P<body>.*?)\n```\n<!-- quickstart:end -->",
    re.DOTALL,
)


def _nav_files(nav: object) -> list[str]:
    if isinstance(nav, str):
        return [nav]
    if isinstance(nav, list):
        return [f for item in nav for f in _nav_files(item)]
    if isinstance(nav, dict):
        return [f for value in nav.values() for f in _nav_files(value)]
    raise AssertionError(f"unexpected nav entry: {nav!r}")


def test_nav_matches_files() -> None:
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    listed = _nav_files(config["nav"])
    assert len(listed) == len(set(listed)), "a page is listed twice"
    on_disk = sorted(p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md"))
    assert sorted(listed) == on_disk
    assert config["strict"] is True


def test_quickstart_executes(tmp_path: Path) -> None:
    """Run the documented command as a process, from the repository root, like a reader."""
    match = _QUICKSTART.search(INDEX.read_text(encoding="utf-8"))
    assert match, "docs/index.md has no tested quickstart block"
    lines = match.group("body").split("\n")
    assert lines[0].startswith("$ provcheck check "), lines[0]
    assert lines[-2] == "$ echo $?"
    documented_code = int(lines[-1])
    argv = lines[0].removeprefix("$ provcheck ").split()
    expected = "\n".join(lines[1:-2]) + "\n"
    script = Path(sysconfig.get_path("scripts")) / (
        "provcheck.exe" if os.name == "nt" else "provcheck"
    )
    assert script.is_file(), f"the installed console script is missing: {script}"
    done = subprocess.run(  # noqa: S603
        [str(script), *argv], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.stdout.splitlines() == expected.splitlines()
    assert done.returncode == documented_code


def _build(site: Path, source: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "mkdocs",
            "build",
            "--strict",
            "-f",
            str(source / "mkdocs.yml"),
            "-d",
            str(site),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_strict_build_passes_and_a_broken_link_fails(tmp_path: Path) -> None:
    pytest.importorskip("mkdocs")
    good = _build(tmp_path / "site")
    assert good.returncode == 0, good.stderr
    copy = tmp_path / "copy"
    copy.mkdir()
    shutil.copy(ROOT / "mkdocs.yml", copy / "mkdocs.yml")
    shutil.copytree(DOCS, copy / "docs")
    page = copy / "docs" / "check.md"
    page.write_text(page.read_text(encoding="utf-8") + "\n[gone](no-such-page.md)\n", "utf-8")
    bad = _build(tmp_path / "site2", copy)
    assert bad.returncode != 0
    assert "no-such-page.md" in bad.stderr + bad.stdout


def _words(name: str) -> str:
    return " ".join((DOCS / name).read_text(encoding="utf-8").split())


def test_select_exit_codes_match_the_code() -> None:
    from provcheck.envelope import SelectEnvelope, read_envelope
    from provcheck.exitcodes import exit_code

    env = read_envelope(ROOT / "examples" / "select.json")
    assert isinstance(env, SelectEnvelope)
    assert exit_code(env) == 0
    unranked = env.model_copy(
        update={
            "payload": env.payload.model_copy(
                update={"groups": [g.model_copy(update={"ranked": []}) for g in env.payload.groups]}
            )
        }
    )
    assert exit_code(unranked) == 3  # complete evidence, no endpoint qualified
    text = _words("select.md")
    assert "no shape group has a ranked endpoint (even if all evidence is complete" in text
    assert "never exits 1" in text


def test_report_exit_codes_match_the_code() -> None:
    from provcheck.envelope import ReportEnvelope, read_envelope
    from provcheck.exitcodes import exit_code

    env = read_envelope(ROOT / "examples" / "report.json")
    assert isinstance(env, ReportEnvelope)
    assert exit_code(env) == 1  # the example holds a flagged row
    empty = env.model_copy(
        update={"payload": env.payload.model_copy(update={"rows": [], "aggregates": []})}
    )
    assert exit_code(empty) == 3  # nothing published, nothing flagged
    text = _words("report.md")
    assert "nothing is published" in text and "excluded by policy" in text
    assert "`--json PATH` also writes the report envelope" in text
    assert "`--json -` writes the envelope to stdout instead of the rendered report" in text


def test_check_docs_say_one_violation_is_non_severe() -> None:
    assert "and not severely" in _words("check.md")


def test_report_exit_one_and_three_conditions_match_the_code(tmp_path: Path) -> None:
    """The two conditions the table states: partial input counts only with surviving calls, and a
    key with no derivable provider gives 1 only when it is flagged."""
    from provcheck.envelope import Completion, CompletionStatus
    from provcheck.exitcodes import exit_code
    from tests.test_report import calls, checked, dnp, named_entry, plus, policy, rep, run_recs

    runs = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    base = [checked(tmp_path, r) for r in runs]
    assert exit_code(rep(base, policy(tmp_path))) == 0
    # no derivable provider: unflagged and short -> 3; flagged -> 1
    short = plus(tmp_path, runs, calls(seed=700, endpoint=None, n=3, provider=None), [])
    assert exit_code(rep(short, policy(tmp_path))) == 3
    flagged = plus(tmp_path, runs, calls(seed=701, endpoint=None, k=2, provider=None), [])
    assert exit_code(rep(flagged, policy(tmp_path))) == 1
    # a partial input whose every call is excluded by policy leaves no trace; with surviving
    # calls it makes the evidence incomplete
    partial = checked(tmp_path, calls(seed=702, endpoint="zed/fp8", day=6, provider="zed"))
    partial = partial.model_copy(
        update={"completion": Completion(status=CompletionStatus.partial, reason="stopped")}
    )
    excluded = rep([*base, partial], policy(tmp_path, dnp("zed")))
    assert exit_code(excluded) == 0
    surviving = rep([*base, partial], policy(tmp_path, named_entry("acme")))
    assert exit_code(surviving) == 3
    text = _words("report.md")
    assert "has no derivable provider and is flagged" in text
    assert "an input with surviving calls was not complete" in text
