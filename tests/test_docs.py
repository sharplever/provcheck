"""The documentation states what the tool actually does: commands, output, limits, numbers."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from provcheck import cli
from provcheck.report import LIMITS_TEXT
from provcheck.verdict import miss_range

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
INDEX = ROOT / "docs" / "index.md"
VERDICTS = ROOT / "docs" / "verdicts.md"

_QUICKSTART = re.compile(
    r"<!-- quickstart:begin -->\n```console\n(?P<body>.*?)\n```\n<!-- quickstart:end -->",
    re.DOTALL,
)


def _quickstart() -> tuple[list[str], str, int]:
    """The README's tested block: one command, its exact stdout, then `echo $?` and the code."""
    match = _QUICKSTART.search(INDEX.read_text(encoding="utf-8"))
    assert match, "docs/index.md has no tested quickstart block"
    lines = match.group("body").split("\n")
    assert lines[0].startswith("$ provcheck "), "the block starts with one provcheck command"
    assert lines[-2] == "$ echo $?", "the block ends with the exit code"
    argv = shlex.split(lines[0].removeprefix("$ "))[1:]
    output = "\n".join(lines[1:-2]) + "\n"
    return argv, output, int(lines[-1])


def test_quickstart_matches_readme(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, expected, expected_code = _quickstart()
    assert argv[0] == "check", "only `check` is run here: `report` depends on today's date"
    monkeypatch.chdir(ROOT)
    code = cli.main(argv)
    out = capsys.readouterr().out
    assert out.split("\n", 1)[0] == expected.split("\n", 1)[0]
    assert code == expected_code
    assert out == expected


def _collapse(text: str) -> str:
    return " ".join(text.replace("\n> ", "\n").split())


def test_readme_quotes_the_report_limits() -> None:
    assert _collapse(LIMITS_TEXT) in _collapse(README.read_text(encoding="utf-8"))


def test_readme_states_scope_and_policy_age() -> None:
    text = _collapse(README.read_text(encoding="utf-8"))
    assert "90 days" in text
    assert "today's date" in text
    assert "does not prevent identification" in text
    for planned in ("`probe`", "`watch`"):
        assert planned in text


def test_verdicts_miss_table_matches_the_code() -> None:
    text = VERDICTS.read_text(encoding="utf-8")
    for n in (8, 16, 32):
        cells = " | ".join(
            f"{lo:.2f}-{hi:.2f}" for lo, hi in (miss_range(n, r) for r in (0.10, 0.25, 0.50))
        )
        assert f"| {n} | {cells} |" in text, n


# --- probe.md and watch.md state what the code does ----------------------------------------------

PROBE_DOC = ROOT / "docs" / "probe.md"
WATCH_DOC = ROOT / "docs" / "watch.md"


def _block(path: Path, name: str) -> str:
    """The text of the fenced block between `<!-- NAME:begin -->` and `<!-- NAME:end -->`."""
    pattern = re.compile(
        rf"<!-- {name}:begin -->\n```text\n(?P<body>.*?)\n```\n<!-- {name}:end -->", re.DOTALL
    )
    match = pattern.search(path.read_text(encoding="utf-8"))
    assert match, f"{path.name} has no tested {name} block"
    return match.group("body")


def test_docs_attribution_matches_code() -> None:
    from provcheck.net.attribution import ATTRIBUTION_HEADERS, headers_for

    assert headers_for(True) == ATTRIBUTION_HEADERS and headers_for(False) == {}
    expected = "\n".join(f"{name}: {value}" for name, value in ATTRIBUTION_HEADERS.items())
    assert _block(PROBE_DOC, "attribution") == expected


def test_docs_reservation_example() -> None:
    """The worked example is computed by `money`, from the numbers the doc states."""
    from datetime import UTC, datetime
    from decimal import Decimal

    from provcheck.catalogue import parse_catalogue
    from provcheck.money import (
        BoundProof,
        Message,
        decimal_text,
        input_bound,
        max_price,
        reservation,
    )

    cells = {
        line[:26].strip(): line[26:].strip()
        for line in _block(PROBE_DOC, "reservation").split("\n")
    }
    framing = re.fullmatch(r"(\d+) per request, (\d+) per message", cells["framing allowance"])
    assert framing is not None
    proof = BoundProof("Other", int(framing[1]), int(framing[2]), "documentation example")
    messages: list[Message] = [
        {"role": "system", "content": "s" * 490},
        {"role": "user", "content": "u" * 500},
    ]
    assert cells["messages"] == "2 (roles and contents: 1000 bytes)"
    assert sum(len(m["role"]) + len(m["content"]) for m in messages) == 1000
    bound = input_bound(messages, schema=None, proof=proof)
    assert cells["input_bound"] == f"{bound} tokens"
    prices = {
        "prompt": cells["prompt price"].split()[0],
        "completion": cells["completion price"].split()[0],
        "request": cells["request price"].split()[0],
    }
    body = {
        "data": {
            "id": "labx/alpha-70b",
            "architecture": {"tokenizer": "Other"},
            "endpoints": [
                {
                    "tag": "acme",
                    "provider_name": "Acme",
                    "service_tier": None,
                    "max_completion_tokens": int(cells["max_completion_tokens"]),
                    "pricing": prices,
                }
            ],
        }
    }
    snapshot = parse_catalogue(
        "labx/alpha-70b", body, fetched_at=datetime(2026, 11, 25, tzinfo=UTC)
    )
    endpoint = snapshot.endpoints[0]
    ceilings = max_price(endpoint)
    assert cells["prompt ceiling"] == f"{decimal_text(ceilings['prompt'])} USD per million tokens"
    assert (
        cells["completion ceiling"]
        == f"{decimal_text(ceilings['completion'])} USD per million tokens"
    )
    assert reservation(endpoint, bound) == Decimal(cells["reservation"].split()[0])
    text = PROBE_DOC.read_text(encoding="utf-8")
    assert "`1096 x 1 / 1,000,000 = 0.001096`" in text
    assert "`8192 x 4 / 1,000,000 = 0.032768`" in text


def test_docs_dry_run_sample_is_the_shipped_output() -> None:
    from provcheck import api
    from provcheck.cli import render_probe
    from provcheck.money import SHIPPED_PREREQUISITES
    from tests.fixtures.probenet import Clock, Net, catalogue, ep, seeded

    net = Net(catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", quantization="bf16")))
    env = api.probe(
        "labx/alpha-70b",
        dry_run=True,
        transport=net,
        prereq=SHIPPED_PREREQUISITES,
        now=Clock(),
        rng=seeded(),
        sleep=lambda _s: None,
    )
    assert net.posts() == 0
    assert render_probe(env) == _block(PROBE_DOC, "dry-run") + "\n"


def test_docs_watch_sample_is_the_rendered_example() -> None:
    from provcheck.cli import render_watch
    from provcheck.envelope import WatchEnvelope, read_envelope

    env = read_envelope(ROOT / "examples" / "watch.json")
    assert isinstance(env, WatchEnvelope)
    assert render_watch(env) == _block(WATCH_DOC, "watch-sample") + "\n"


def test_docs_state_the_limits_the_code_enforces() -> None:
    from provcheck.envelope import PUBLIC_PROBE
    from provcheck.money import MAX_CAP, SCOPE, SHIPPED_PREREQUISITES
    from provcheck.watch.state import LOCK_FILE, STATE_FILE

    probe = _collapse(PROBE_DOC.read_text(encoding="utf-8"))
    watch = _collapse(WATCH_DOC.read_text(encoding="utf-8"))
    assert f"a cap on {SCOPE}" in probe
    assert f"at most {MAX_CAP}" in probe
    assert PUBLIC_PROBE in probe and "text of a custom shape is sent" in probe
    assert "--allow-byok" in probe and "BYOK" in probe
    assert "Paid calls are off in this version" in probe
    assert not SHIPPED_PREREQUISITES.bounds  # the reason the doc gives
    assert "verdicts.md#in-the-public-report" in PROBE_DOC.read_text(encoding="utf-8")
    assert STATE_FILE in watch and LOCK_FILE in watch
    assert "provcheck: interrupted" in watch
    assert "complete report while the exit code is 2" in watch
    assert "exits 3" in watch or "exit 3" in watch
    assert "refused (exit 2)" in watch and "nothing needs removing by hand" in watch


def test_docs_have_no_forbidden_words() -> None:
    forbidden = re.compile(r"clean|compliant", re.IGNORECASE)
    for path in (README, PROBE_DOC, WATCH_DOC, VERDICTS, ROOT / "docs" / "input-formats.md"):
        assert not forbidden.search(path.read_text(encoding="utf-8")), path.name


def test_readme_no_longer_calls_probe_and_watch_planned() -> None:
    text = _collapse(README.read_text(encoding="utf-8"))
    assert "offline only" not in text.lower() and "planned and **not present**" not in text
    assert "docs/probe.md" in text and "docs/watch.md" in text


def test_docs_say_when_paid_calls_are_refused() -> None:
    for path in (PROBE_DOC, WATCH_DOC):
        text = _collapse(path.read_text(encoding="utf-8"))
        assert "before any request is sent" not in text, path.name
        assert "before any paid call is made" in text, path.name
    assert "the catalogue is read first" in _collapse(PROBE_DOC.read_text(encoding="utf-8"))
    assert "the catalogue is read first" in _collapse(WATCH_DOC.read_text(encoding="utf-8"))
    assert "hook failed" in _collapse(WATCH_DOC.read_text(encoding="utf-8"))


_PUBLIC_TEXT_FILES = [README, *sorted((ROOT / "docs").glob("*.md"))]
_BANNED_TERMS = re.compile(
    r"\bbackends?\b|\bhosts?\b|\bhosted\b|\blawyers?\b|\blegal\s+advice\b", re.IGNORECASE
)


def _public_texts() -> dict[str, str]:
    from provcheck.report import LIMITS_TEXT_LOGS

    texts = {p.name: p.read_text(encoding="utf-8") for p in _PUBLIC_TEXT_FILES}
    texts["limits_text"] = LIMITS_TEXT + "\n" + LIMITS_TEXT_LOGS
    texts["cli --help"] = _all_cli_help()
    return texts


def _all_cli_help() -> str:
    parser = cli._parser()
    out = [parser.format_help()]
    for action in parser._actions:
        for sub in getattr(action, "choices", None) or {}:
            if hasattr(action.choices[sub], "format_help"):
                out.append(action.choices[sub].format_help())
    return "\n".join(out)


def _scrub_allowed(text: str) -> str:
    # `hosted_vllm` is a LiteLLM provider value in the input-formats table, not a wording choice.
    return text.replace("hosted_vllm", "")


def test_public_text_terms() -> None:
    for name, text in _public_texts().items():
        found = _BANNED_TERMS.findall(_scrub_allowed(text))
        assert not found, (name, found)


def test_public_text_terms_catch_a_planted_word() -> None:
    assert _BANNED_TERMS.search("Backend A") and _BANNED_TERMS.search("the host serves it")


def test_aliases_provider_letters() -> None:
    from provcheck.report import _pseudonyms

    assert "Provider A" in (ROOT / "examples" / "report.md").read_text(encoding="utf-8")
    src = (ROOT / "src" / "provcheck" / "report.py").read_text(encoding="utf-8")
    assert 'f"Provider {_letters(i)}"' in src and "Backend" not in src
    assert callable(_pseudonyms)
    # frozen wire field names stay as they are: the row and stub definitions both keep `label`
    for version in ("1.0.0", "1.1.0"):
        schema = json.loads(
            (ROOT / "src" / "provcheck" / "schemas" / f"envelope-{version}.json").read_text("utf-8")
        )
        labelled = [
            name
            for name, d in schema.get("$defs", {}).items()
            if "label" in d.get("properties", {})
        ]
        assert len(labelled) >= 2, (version, labelled)


def test_policy_text_lists_steps() -> None:
    text = _collapse((ROOT / "docs" / "publication.md").read_text(encoding="utf-8")).lower()
    for needle in (
        "read the provider's terms",
        "published practice of comparable",
        "courtesy notice",
        "seven days",
        "provider a",
        "corrections",
        "exact model id as called",
        "month",
    ):
        assert needle in text, needle
    assert not _BANNED_TERMS.search(text)
    assert "lawyer" not in text and "legal" not in text


def test_docs_say_paid_probes_are_off_and_unreachable() -> None:
    for path in (README, PROBE_DOC):
        text = _collapse(path.read_text(encoding="utf-8"))
        assert "no command and no documented api function makes" in text.lower(), path.name
    probe = _collapse(PROBE_DOC.read_text(encoding="utf-8"))
    assert "this release makes no paid call" in probe
    assert "`unknown`" in probe and "not a documented fact" in probe


def test_policy_forbidden_publication_means_do_not_publish() -> None:
    text = _collapse((ROOT / "docs" / "publication.md").read_text(encoding="utf-8")).lower()
    assert "do-not-publish" in text
    assert "forbid publishing" in text or "forbid the publication" in text
    assert "anonymous publication is allowed" in text or "may be published anonymously" in text


def test_docs_state_the_reasoning_mandatory_limit() -> None:
    for path in (README, PROBE_DOC):
        text = _collapse(path.read_text(encoding="utf-8")).lower()
        assert "recorded as mandatory" in text, path.name
        assert "cannot establish" in text, path.name
    probe = _collapse(PROBE_DOC.read_text(encoding="utf-8"))
    assert "read a flag that every endpoint of a model shares as the model's property" not in probe
