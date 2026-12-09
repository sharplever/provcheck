"""`llms.txt` and `AGENTS.md`: files for readers that are models. Repository-only tests (the
files are not in the sdist)."""

from __future__ import annotations

import argparse
import re
import subprocess
import tomllib
from pathlib import Path

from provcheck import cli
from tests.test_readme_links import BASE, _link_problems, _scan, _tracked

ROOT = Path(__file__).resolve().parent.parent
LLMS = (ROOT / "llms.txt").read_text(encoding="utf-8")
AGENTS = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
DESCRIPTION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
    "description"
]
BANNED = re.compile(
    r"\bbackends?\b|\bhosts?\b|\bhosted\b|\blawyers?\b|\blegal\s+advice\b", re.IGNORECASE
)


def test_llms_txt_has_the_llmstxt_form() -> None:
    lines = LLMS.split("\n")
    assert lines[0] == "# provcheck"
    assert lines[2] == f"> {DESCRIPTION}"
    assert "## Docs" in lines and "## Optional" in lines


def test_llms_txt_links_name_tracked_paths_and_cover_the_pages() -> None:
    urls, bad = _scan(LLMS)
    assert bad == []
    assert _link_problems(urls, _tracked()) == []
    for path in sorted(p.name for p in (ROOT / "docs").glob("*.md")):
        if path in ("releasing.md", "design.md"):
            continue  # maintainer pages
        assert f"{BASE}/blob/main/docs/{path}" in urls, path
    for needle in (
        "src/provcheck/schemas/envelope-1.1.0.json",
        "examples/logs/quickstart.csv",
        "CHANGELOG.md",
        "AGENTS.md",
    ):
        assert f"{BASE}/blob/main/{needle}" in urls, needle


EXIT_CODES = "0 nothing flagged, 1 something flagged, 3 evidence incomplete, 2 refused or failed"


def _json_commands() -> list[str]:
    """The commands whose parser really has a `--json` option, read from the CLI itself."""
    parser = cli._parser()
    (sub,) = (a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return sorted(
        name
        for name, p in sub.choices.items()
        if any("--json" in a.option_strings for a in p._actions)
    )


def _agents_problems(text: str) -> list[str]:
    """Claims AGENTS.md makes about paid paths, exit codes and `--json`, as a list of failures."""
    out = []
    for needle in (
        "provcheck check",
        "provcheck schema",
        "Do not run `probe` without `--dry-run`",
        "do not run `provcheck watch --liveness`",
        "Paid calls are refused in 0.1 by design",
        "no paid call",
        "`OPENROUTER_API_KEY`",
        EXIT_CODES,
        "`--json PATH|-` on " + ", ".join(f"`{c}`" for c in _json_commands()),
        "may contain account-linkable identifiers",
        "`report --public --policy FILE`",
    ):
        if needle not in text:
            out.append(needle)
    if re.search(r"only `probe`", text):
        out.append("ambiguous: only `probe`")
    for tool in ("pytest", "ruff", "mypy"):
        if tool not in text:
            out.append(tool)
    return out


def _llms_problems(text: str) -> list[str]:
    out = [
        n
        for n in (
            "paid calls are off in version 0.1",
            "Nothing is stable in 0.1",
            "Exit codes: " + EXIT_CODES,
            "`check`, `select`, `report` and `schema` work offline",
        )
        if n not in text
    ]
    if re.search(r"paid calls are on", text):
        out.append("paid calls are on")
    return out


def test_agents_md_states_the_rules_an_agent_needs() -> None:
    assert _agents_problems(AGENTS) == []
    assert len(AGENTS.split("\n")) <= 45


def test_llms_txt_states_the_paid_boundary_and_the_exit_codes() -> None:
    assert _llms_problems(LLMS) == []


def test_the_cli_help_carries_the_same_claims() -> None:
    assert _json_commands() == ["check", "probe", "report", "select", "watch"]
    for fragment in (
        "0 nothing flagged",
        "1 something is flagged",
        "3 nothing flagged but the evidence is incomplete",
        "2 the input or the arguments were",
    ):
        assert fragment in cli._EXIT_CODES, fragment
    assert "--json PATH|- on check, probe, select, report and watch" in cli._epilog("x")


def test_the_claims_checks_fail_on_mutated_text() -> None:
    mutations = [
        ("Do not run `probe` without `--dry-run`", "Run only `probe`"),
        ("2 refused or failed", "9 refused or failed"),
        ("`report --public --policy FILE`", "`report`"),
        ("Paid calls are refused in 0.1 by design", "Paid calls are allowed"),
        ("`OPENROUTER_API_KEY`", "no key"),
        ("on `check`, `probe`, `report`, `select`, `watch`", "on `check`, `select`"),
    ]
    for old, new in mutations:
        assert old in AGENTS, old
        assert _agents_problems(AGENTS.replace(old, new)), (old, new)
    assert _llms_problems(LLMS.replace("paid calls are off", "paid calls are on"))
    assert _llms_problems(LLMS.replace("2 refused or failed", "9 refused or failed"))


def test_the_examples_wording_does_not_call_network_commands_offline() -> None:
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    for text in (index, LLMS):
        assert not re.search(r"\ball offline\b", text, re.IGNORECASE)
    assert "need network access and `OPENROUTER_API_KEY`" in index
    assert "scripted" in index.split("`watch.json`")[1].split("\n")[0]


def test_the_agent_files_use_the_public_terms() -> None:
    assert not BANNED.search(LLMS)
    assert not BANNED.search(AGENTS)
    for text in (LLMS, AGENTS):
        assert not re.search(r"/home/|/srv/|/Users/", text)


def test_the_agent_files_are_exported_and_not_in_the_sdist() -> None:
    exported = (ROOT / "ci" / "export_paths.txt").read_text(encoding="utf-8").split("\n")
    tracked = subprocess.run(
        ["git", "ls-files"],  # noqa: S607 - git from PATH
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    for name in ("llms.txt", "AGENTS.md"):
        assert name in exported and name in tracked
    members = (ROOT / "ci" / "expected_members" / "sdist.txt").read_text(encoding="utf-8")
    only = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"][
        "build"
    ]["targets"]["sdist"]["only-include"]
    for name in ("llms.txt", "AGENTS.md"):
        assert name not in members.split() and name not in only


def test_the_report_help_example_names_the_tracked_policy() -> None:
    assert (ROOT / "examples" / "policy.toml").is_file()
    sub = next(a for a in cli._parser()._actions if isinstance(a, argparse._SubParsersAction))
    epilog = sub.choices["report"].epilog or ""
    assert "--policy examples/policy.toml" in epilog
    assert "reviewed_on" in epilog


def test_the_json_privacy_wording_is_not_overbroad() -> None:
    schema = (ROOT / "docs" / "schema.md").read_text(encoding="utf-8")
    for text in (AGENTS, schema):
        assert "may contain account-linkable identifiers" in text
        assert "they hold call ids" not in text and "it holds call ids" not in text


def _help(command: str) -> str:
    parser = cli._parser()
    (sub,) = (a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return " ".join(sub.choices[command].format_help().split())


def test_help_says_the_examples_directory_is_in_the_repository() -> None:
    label = "`examples/` is in the repository, not in the installed package"
    assert label in " ".join(cli._epilog("x").split())
    assert label in " ".join(cli._parser().format_help().split())
    assert label in _help("check")
    assert label in _help("report")


def test_help_exit_lines_are_true_for_select_and_schema() -> None:
    assert "select never exits 1" in _help("select")
    assert "excluded" in _help("select").split("select never exits 1", 1)[1]
    # --ignore-other-flags can rank an endpoint flagged only outside the requested checks
    assert "by default" in _help("select").split("select never exits 1", 1)[1]
    assert "schema exits 0, or 2 on a bad argument" in _help("schema")
    assert "select never exits 1" not in _help("check")


def test_the_report_example_uses_two_runs() -> None:
    text = _help("report")
    assert "report run-1.json run-2.json --public" in text
    assert "a row needs two independent runs" in text


def test_agents_md_rules_section_holds_a_prohibition() -> None:
    assert "\n## Rules\n" in AGENTS
    assert "## Do not" not in AGENTS
    assert "Do not run `probe` without `--dry-run`" in AGENTS


def test_agents_md_tells_the_agent_gitleaks_is_needed() -> None:
    assert "`gitleaks`" in AGENTS
    assert "tests/test_export_public.py" in AGENTS
    assert "CONTRIBUTING.md" in AGENTS


def test_security_md_does_not_contradict_itself() -> None:
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "provcheck is alpha software (0.x)." in security
    assert "pre-release" not in security
