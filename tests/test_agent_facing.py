"""What a reader (or a model) sees first: the README's first screen, the package summary, the
`--help` texts, the library example. Everything shown is checked against a real offline run."""

from __future__ import annotations

import doctest
import re
import tomllib
from pathlib import Path

import pytest

from provcheck import api, cli

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
QUICKSTART_LOG = "examples/logs/quickstart.csv"


def _description() -> str:
    return str(PYPROJECT["description"])


def _first_lines(n: int) -> list[str]:
    return README.read_text(encoding="utf-8").split("\n")[:n]


def test_the_package_summary_is_the_readme_sentence_and_the_cli_description() -> None:
    description = _description()
    assert _first_lines(3)[2].startswith(description)
    assert cli._parser().description == description
    mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert f"site_description: {description}" in mkdocs


def test_the_keywords_use_the_words_a_user_would_type() -> None:
    for word in ("litellm", "reasoning", "max-tokens", "json-mode", "audit", "openrouter", "llm"):
        assert word in PYPROJECT["keywords"], word


def _first_screen_block() -> list[str]:
    lines = _first_lines(25)
    start = next(i for i, line in enumerate(lines) if line.startswith("```console"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "```")
    return lines[start + 1 : end]


def test_the_first_screen_has_the_command_and_real_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    head = "\n".join(_first_lines(25))
    assert "pip install provcheck" in head
    assert f"provcheck check {QUICKSTART_LOG}" in head
    block = _first_screen_block()
    assert f"$ provcheck check {QUICKSTART_LOG}" in block
    monkeypatch.chdir(ROOT)
    code = cli.main(["check", QUICKSTART_LOG])
    real = capsys.readouterr().out.split("\n")
    shown = [
        line
        for line in block
        if not line.startswith("$ ") and line.strip() != "..." and line not in ("0", "1", "2", "3")
    ]
    assert len(shown) >= 3
    for line in shown:
        assert line in real, line
    assert block[-2:] == ["$ echo $?", str(code)]
    assert "flagged" in "\n".join(shown)


# --- --help: an example and the exit codes on every command a model would run first -----------

_PARSER = cli._parser()
_SUBPARSERS = next(a for a in _PARSER._actions if getattr(a, "choices", None)).choices


def _help(command: str | None) -> str:
    parser = _PARSER if command is None else _SUBPARSERS[command]
    return " ".join(parser.format_help().split())


@pytest.mark.parametrize("command", [None, "check", "select", "report", "schema"])
def test_help_has_an_example_and_the_exit_codes(command: str | None) -> None:
    text = _help(command)
    assert "Example" in text
    assert "Exit codes: 0 " in text and "1 " in text and "2 " in text and "3 " in text
    assert "--json PATH|-" in text
    assert "provcheck schema" in text


@pytest.mark.parametrize("command", [None, "check", "select", "report", "schema"])
def test_no_help_example_runs_a_paid_path(command: str | None) -> None:
    parser = _PARSER if command is None else _SUBPARSERS[command]
    text = " ".join((parser.epilog or "").split())
    assert text
    assert "watch --liveness" not in text
    for match in re.finditer(r"provcheck probe[^.]*", text):
        assert "--dry-run" in match.group(0)


def test_probe_attribution_help_says_it_is_not_asked_in_a_dry_run() -> None:
    assert "never asked with --dry-run" in _help("probe")


# --- the library example is real code ----------------------------------------------------------


@pytest.mark.parametrize("doc", [api.__doc__, api.check.__doc__])
def test_the_library_example_runs_offline(doc: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    assert doc
    monkeypatch.chdir(ROOT)
    examples = doctest.DocTestParser().get_examples(doc)
    assert examples, "the docstring carries an example"
    assert any(QUICKSTART_LOG in e.source for e in examples)
    test = doctest.DocTest(examples, {}, "api", None, 0, doc)
    runner = doctest.DocTestRunner(verbose=False)
    runner.run(test)
    assert runner.failures == 0
    assert runner.tries == len(examples)
