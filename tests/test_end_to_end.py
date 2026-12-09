"""End to end through the CLI: CSV log -> `check --json` -> `select` / `report`.

The findings these pin live between modules, so each test writes CSV logs, checks them with
the real CLI and reads the saved results back with the real CLI. Providers are invented.
Policies are dated today (UTC) because the CLI dates its policy check with the system clock.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from provcheck import cli

FORBIDDEN = re.compile(r"clean|compliant", re.IGNORECASE)

BASE: dict[str, str] = dict(
    model="acme/m1",
    provider="",
    endpoint_confirmed="true",
    response_format="none",
    max_tokens="1000",
    reasoning_enabled="false",
    reasoning_encoding="enabled:false",
    streaming="false",
    tools="false",
    status="ok",
    completion_tokens="8",
    reasoning_tokens="0",
    content="Paris is the capital of France.",
    finish_reason="stop",
    supported_parameters='["reasoning","max_tokens"]',
    source="openrouter",
)
SEVERE = dict(completion_tokens="400", reasoning_tokens="300")
MILD = dict(completion_tokens="400", reasoning_tokens="60")


def rows(prefix: str, day: str, endpoint: str, n: int, **over: Any) -> list[dict[str, str]]:
    out = []
    for i in range(n):
        row = dict(
            BASE,
            call_id=f"{prefix}-{i:03d}",
            collected_at=f"{day}T12:{i % 60:02d}:00Z",
            endpoint=endpoint,
        )
        row.update({k: str(v) for k, v in over.items()})
        out.append(row)
    return out


def write(path: Path, records: Sequence[dict[str, str]]) -> Path:
    columns = ["call_id", "collected_at", "endpoint", *BASE]
    columns += list(dict.fromkeys(k for r in records for k in r if k not in columns))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    return path


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    assert not FORBIDDEN.search(out + err)
    return code, out, err


def checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, records: Sequence[dict[str, str]]
) -> Path:
    log = write(tmp_path / f"{name}.csv", records)
    result = tmp_path / f"{name}.json"
    code, _, err = run(capsys, "check", log, "--json", result)
    assert code in (0, 1, 3), err
    return result


def policy(tmp_path: Path, body: str = "", name: str = "policy.toml") -> Path:
    today = datetime.now(UTC).date().isoformat()
    path = tmp_path / name
    path.write_text(
        f"version = 1\nreviewed_on = {today}\n" + body.replace("TODAY", today), encoding="utf-8"
    )
    return path


NAMED = """
[providers.acme]
status = "named"
tags = ["acme/fp8", "acme/int4"]
read_on = TODAY
[providers.bravo]
status = "named"
tags = ["bravo/fp8", "bravo/int4"]
read_on = TODAY
"""


def report(
    capsys: pytest.CaptureFixture[str], results: Sequence[Path], pol: Path
) -> tuple[int, dict[str, Any], str]:
    code, out, err = run(capsys, "report", *results, "--public", "--policy", pol, "--json", "-")
    assert code in (0, 1, 3), err
    md_code, md, _ = run(capsys, "report", *results, "--public", "--policy", pol)
    assert md_code == code
    return code, json.loads(out), md


def rows_of(env: dict[str, Any], check: str = "reasoning_off") -> list[dict[str, Any]]:
    return [r for r in env["payload"]["rows"] if r["check"] == check]


# --- a flagged run below the evidence minimum is never dropped from a row ---------------


def _short_run_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], third: dict[str, str], k: int
) -> list[Path]:
    r1 = rows("r1a", "2026-11-01", "acme/fp8", 12) + rows("r1b", "2026-11-01", "bravo/int4", 12)
    r2 = rows("r2a", "2026-11-08", "acme/fp8", 12) + rows("r2b", "2026-11-08", "bravo/int4", 12)
    r3 = rows("r3v", "2026-11-15", "acme/fp8", k, **third)
    r3 += rows("r3h", "2026-11-15", "acme/fp8", 5 - k)
    return [
        checked(tmp_path, capsys, "r1", r1),
        checked(tmp_path, capsys, "r2", r2),
        checked(tmp_path, capsys, "r3", r3),
    ]


@pytest.mark.parametrize(("third", "k"), [(SEVERE, 5), (MILD, 1)], ids=["severe", "one-mild"])
def test_a_short_violating_run_makes_the_anonymised_row_inconsistent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], third: dict[str, str], k: int
) -> None:
    results = _short_run_results(tmp_path, capsys, third, k)
    code, env, md = report(capsys, results, policy(tmp_path))
    rows = rows_of(env)
    assert [r["verdict"] for r in rows] == ["inconsistent_across_runs", "no_violation_observed"]
    [row] = [r for r in rows if r["verdict"] == "inconsistent_across_runs"]
    assert sorted((s["k"], s["n"]) for s in row["runs"]) == [(0, 12), (0, 12), (k, 5)]
    assert env["payload"]["window"] == "2026-11-01..2026-11-15"  # the short run's day too
    assert "inconsistent across runs" in md
    assert code == (1 if k == 5 else 3)  # a flagged run among the inputs exits 1


@pytest.mark.parametrize(("third", "k"), [(SEVERE, 5), (MILD, 1)], ids=["severe", "one-mild"])
def test_a_short_violating_run_stubs_the_named_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], third: dict[str, str], k: int
) -> None:
    """The evidence rule covers every shown run: a named row with a violation needs n >= n_min on
    the promised basis in each, which a short run never has, so the key is a stub."""
    results = _short_run_results(tmp_path, capsys, third, k)
    code, env, _md = report(capsys, results, policy(tmp_path, NAMED))
    acme = [r for r in rows_of(env) if r["label"] == "acme/fp8"]
    assert acme == []
    stubs = [
        s
        for s in env["payload"]["withheld"]
        if s["label"] == "acme/fp8" and s["check"] == "reasoning_off"
    ]
    assert [s["reason"] for s in stubs] == ["evidence below the standard"]
    if k == 5:
        assert code == 1  # the withheld key has a flagged run


# --- a published label is the validated identity, never a saved derived field -----------

CANARY_KEY = "CANARY" + "-ACCOUNT-" + "7f3a"


def _two_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> list[Path]:
    r1 = rows("a1", "2026-11-01", "acme/fp8", 12) + rows("b1", "2026-11-01", "bravo/int4", 12)
    r2 = rows("a2", "2026-11-08", "acme/fp8", 12) + rows("b2", "2026-11-08", "bravo/int4", 12)
    return [checked(tmp_path, capsys, "r1", r1), checked(tmp_path, capsys, "r2", r2)]


def _tamper_endpoint_key(path: Path, which: str = "acme/fp8") -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for call in data["payload"]["calls"]:
        if call["endpoint_key"] == which:
            call["endpoint_key"] = CANARY_KEY
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("command", ["report", "select"])
@pytest.mark.parametrize("both_runs", [True, False], ids=["both-runs", "one-run"])
def test_a_saved_endpoint_key_that_disagrees_with_its_identity_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, both_runs: bool
) -> None:
    results = _two_runs(tmp_path, capsys)
    for path in results if both_runs else results[:1]:
        _tamper_endpoint_key(path)
    if command == "report":
        argv: list[str | Path] = ["report", *results, "--public", "--policy"]
        argv += [policy(tmp_path, NAMED), "--json", "-"]
    else:
        argv = ["select", *results, "--need", "reasoning-off", "--json", "-"]
    code, out, err = run(capsys, *argv)
    assert code == 2
    assert out == ""
    assert "CANARY" not in err
    assert "endpoint key" in err


# --- the measurable share reaches check, select and the public row ------------------


def _i1_records(r: str, day: str) -> list[dict[str, str]]:
    # acme/fp8: 8 honoured, 40 with reasoning > completion, 20 billed with a blank answer.
    return (
        rows(f"a{r}h", day, "acme/fp8", 8)
        + rows(f"a{r}u", day, "acme/fp8", 40, completion_tokens="100", reasoning_tokens="900")
        + rows(f"a{r}e", day, "acme/fp8", 20, content=" ", completion_tokens="500")
        + rows(f"b{r}h", day, "bravo/int4", 12)
    )


def _i1_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> list[Path]:
    return [
        checked(tmp_path, capsys, "r1", _i1_records("1", "2026-11-01")),
        checked(tmp_path, capsys, "r2", _i1_records("2", "2026-11-08")),
    ]


def test_check_text_shows_the_measurable_share_per_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = write(tmp_path / "r1.csv", _i1_records("1", "2026-11-01"))
    _, out, _ = run(capsys, "check", log)
    [line] = [
        ln
        for ln in out.splitlines()
        if ln.startswith("acme/m1  acme/fp8  ") and "reasoning_off" in ln and "pooled" not in ln
    ]
    assert "measurable 8/68" in line


def test_select_shows_counts_and_the_applicable_share(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _i1_results(tmp_path, capsys)
    code, out, _ = run(capsys, "select", *results, "--need", "reasoning-off", "--json", "-")
    env = json.loads(out)
    [rank] = [
        r
        for g in env["payload"]["groups"]
        for r in g["ranked"] + g["insufficient"] + g["below"]
        if r["endpoint_key"] == "acme/fp8"
    ]
    assert rank["counts"]["reasoning-off"] == {
        "k": 0,
        "n": 16,
        "n_applicable": 136,
        "measurable_share": 16 / 136,
    }
    _, text, _ = run(capsys, "select", *results, "--need", "reasoning-off")
    [line] = [ln for ln in text.splitlines() if "acme/fp8" in ln]
    assert "0/16, 16 of 136 applicable measurable" in line
    assert code in (0, 3)


def test_select_text_keeps_the_one_observed_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = rows("h", "2026-11-01", "acme/fp8", 4) + rows(
        "v", "2026-11-01", "acme/fp8", 1, **MILD
    )
    result = checked(tmp_path, capsys, "r1", records)
    _, text, _ = run(capsys, "select", result, "--need", "reasoning-off")
    assert "reasoning-off: insufficient evidence (1 observed)" in text


def test_a_mostly_unmeasurable_key_is_a_stub_not_a_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _i1_results(tmp_path, capsys)
    _, env, md = report(capsys, results, policy(tmp_path, NAMED))
    assert [r["label"] for r in rows_of(env)] == ["bravo/int4"]
    [bravo] = rows_of(env)
    assert [(s["n"], s["n_applicable"], s["measurable_share"]) for s in bravo["runs"]] == [
        (12, 12, 1.0),
        (12, 12, 1.0),
    ]
    assert "measurable 12 of 12 applicable" in md
    stubs = {
        (s["label"], s["reason"])
        for s in env["payload"]["withheld"]
        if s["check"] == "reasoning_off"
    }
    assert stubs == {("acme/fp8", "most calls unmeasurable")}
    _, anon, _ = report(capsys, results, policy(tmp_path, name="empty.toml"))
    assert rows_of(anon) == []
    assert ("unnamed endpoint", "most calls unmeasurable") in {
        (s["label"], s["reason"]) for s in anon["payload"]["withheld"]
    }


def _g1_run(prefix: str, day: str, honoured: int, unmeasurable: int = 0, **over: Any) -> list[Any]:
    # max_tokens not sent, so only reasoning_off applies; unmeasurable = billed, blank answer.
    base = dict(max_tokens="", **over)
    return rows(f"{prefix}h", day, "acme/fp8", honoured, **base) + rows(
        f"{prefix}e", day, "acme/fp8", unmeasurable, content=" ", completion_tokens="500", **base
    )


def _g1_withheld(env: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (s["label"], s["reason"])
        for s in env["payload"]["withheld"]
        if s["check"] == "reasoning_off"
    }


def test_short_mostly_unmeasurable_run_stubs_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = [
        checked(tmp_path, capsys, "r1", _g1_run("1", "2026-11-01", 12)),
        checked(tmp_path, capsys, "r2", _g1_run("2", "2026-11-08", 12)),
        checked(tmp_path, capsys, "r3", _g1_run("3", "2026-11-15", 7, 60)),
    ]
    code, env, _ = report(capsys, results, policy(tmp_path, NAMED))
    assert rows_of(env) == []
    assert _g1_withheld(env) == {("acme/fp8", "most calls unmeasurable")}
    assert code == 3
    code, anon, _ = report(capsys, results, policy(tmp_path, name="empty.toml"))
    assert rows_of(anon) == []
    assert _g1_withheld(anon) == {("unnamed endpoint", "most calls unmeasurable")}
    assert code == 3


def test_run_with_no_applicable_calls_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Same shape as runs 1-2 (mandatory reasoning is no shape field), so the key is present in
    # run 3 with n_applicable == 0: reasoning_off is excluded for every call.
    excluded = _g1_run("3", "2026-11-15", 12, reasoning_mandatory="true")
    results = [
        checked(tmp_path, capsys, "r1", _g1_run("1", "2026-11-01", 12)),
        checked(tmp_path, capsys, "r2", _g1_run("2", "2026-11-08", 12)),
        checked(tmp_path, capsys, "r3", excluded),
    ]
    code, env, _ = report(capsys, results, policy(tmp_path, NAMED))
    assert [r["label"] for r in rows_of(env)] == ["acme/fp8"]
    assert code == 0
    key_runs = [
        k
        for path in results
        for k in json.loads(path.read_text(encoding="utf-8"))["payload"]["keys"]
        if k["check"] == "reasoning_off" and k["shape_hash"] is not None
    ]
    assert sorted(k["n_applicable"] for k in key_runs) == [0, 12, 12]


@pytest.mark.parametrize(("unmeasurable", "published"), [(7, True), (8, False)])
def test_measurable_share_boundary_in_an_unshown_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], unmeasurable: int, published: bool
) -> None:
    results = [
        checked(tmp_path, capsys, "r1", _g1_run("1", "2026-11-01", 12)),
        checked(tmp_path, capsys, "r2", _g1_run("2", "2026-11-08", 12)),
        checked(tmp_path, capsys, "r3", _g1_run("3", "2026-11-15", 7, unmeasurable)),
    ]
    code, env, _ = report(capsys, results, policy(tmp_path, NAMED))
    assert bool(rows_of(env)) is published
    assert code == (0 if published else 3)
    if not published:
        assert _g1_withheld(env) == {("acme/fp8", "most calls unmeasurable")}


# --- an empty content cell is "not captured", visibly; content_captured says otherwise


def test_an_empty_content_cell_is_judged_on_counts_only_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = write(
        tmp_path / "r.csv",
        rows("e", "2026-11-01", "acme/fp8", 12, content="", completion_tokens=500),
    )
    _, out, _ = run(capsys, "check", log)
    assert "reasoning_off: 12/12 measurable (100%); counts only (content not captured) 12" in out
    result = checked(tmp_path, capsys, "r", rows("e", "2026-11-01", "acme/fp8", 12, content=""))
    env = json.loads(result.read_text(encoding="utf-8"))
    [key] = [
        k
        for k in env["payload"]["keys"]
        if k["check"] == "reasoning_off" and k["shape_hash"] is not None
    ]
    assert key["labels"] == {"counts only": 12}


def test_content_captured_true_makes_an_empty_cell_an_empty_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = rows(
        "e",
        "2026-11-01",
        "acme/fp8",
        12,
        content="",
        completion_tokens=500,
        content_captured="true",
    )
    code, out, _ = run(capsys, "check", write(tmp_path / "r.csv", records))
    assert "billed, empty answer, no reasoning reported 12" in out
    assert "answers: empty 12" in out
    assert code == 3


def test_content_captured_false_with_content_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = rows("e", "2026-11-01", "acme/fp8", 2, content_captured="false")
    code, out, err = run(capsys, "check", write(tmp_path / "r.csv", records))
    assert code == 2 and out == ""
    assert "content_captured" in err and "Paris" not in err
    records = rows("e", "2026-11-01", "acme/fp8", 2, content="", content_captured="false")
    code, out, _ = run(capsys, "check", write(tmp_path / "r2.csv", records))
    assert "answers: not_captured 2" in out


# --- think-tag structure is content-side evidence; a mention is ambiguous ------------


def test_think_variants_through_the_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    variants = [
        "<think>\nplan the answer step by step and never close",
        "plan the answer step by step\n</think>\nParis.",
        "<THINK>\nplan\n</THINK>\nParis.",
        "<thinking>\nplan\n</thinking>\nParis.",
        "<think>\nplan\n</think>\nParis.",
        "<think >\nplan\n</think>\nParis.",
    ]
    records = [
        r
        for i, v in enumerate(variants)
        for r in rows(f"v{i}", "2026-11-01", "acme/fp8", 1, content=v, completion_tokens=300)
    ]
    result = checked(tmp_path, capsys, "think", records)
    env = json.loads(result.read_text(encoding="utf-8"))
    outcomes = [c["outcomes"]["reasoning_off"] for c in env["payload"]["calls"]]
    assert [o["cls"] for o in outcomes] == ["not_honoured"] * len(variants)
    assert {o["reason"] for o in outcomes} == {"think block in content"}

    mentions = ["<think>plan</think>Paris.", "models wrap hidden reasoning in a <think> tag"]
    records = [
        r
        for i, v in enumerate(mentions)
        for r in rows(f"m{i}", "2026-11-01", "acme/fp8", 1, content=v, completion_tokens=300)
    ]
    result = checked(tmp_path, capsys, "mention", records)
    env = json.loads(result.read_text(encoding="utf-8"))
    outcomes = [c["outcomes"]["reasoning_off"] for c in env["payload"]["calls"]]
    assert {(o["cls"], o["reason"]) for o in outcomes} == {
        ("unmeasurable", "think tag in answer, ambiguous")
    }


# --- pseudonym letters restart per model --------------------------------------------


def test_letters_are_assigned_per_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = []
    for r, day in (("1", "2026-11-01"), ("2", "2026-11-08")):
        records = (
            rows(f"{r}a1", day, "acme/fp8", 9)
            + rows(f"{r}a1v", day, "acme/fp8", 3, **SEVERE)
            + rows(f"{r}b1", day, "bravo/fp8", 12)
            + rows(f"{r}a2", day, "acme/fp8", 12, model="acme/m2")
            + rows(f"{r}c2", day, "cirrus/fp8", 12, model="acme/m2")
        )
        results.append(checked(tmp_path, capsys, f"r{r}", records))
    _, env, md = report(capsys, results, policy(tmp_path))
    by_model: dict[str, set[str]] = {}
    for row in rows_of(env):
        by_model.setdefault(row["model"], set()).add(row["label"])
    assert by_model == {
        "acme/m1": {"Provider A", "Provider B"},
        "acme/m2": {"Provider A", "Provider B"},
    }
    assert "Letters are assigned per model" in md


# --- one company under two names is one provider once its aliases are listed --------


def test_aliases_merge_one_providers_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = []
    for r, day in (("1", "2026-11-01"), ("2", "2026-11-08")):
        records = (
            rows(f"{r}g1", day, "delta-cloud/us", 9)
            + rows(f"{r}g1v", day, "delta-cloud/us", 3, **SEVERE)
            + rows(f"{r}g2", day, "delta-studio", 12, provider="Delta Studio")
        )
        results.append(checked(tmp_path, capsys, f"r{r}", records))
    _, without, _ = report(capsys, results, policy(tmp_path, name="empty.toml"))
    assert {r["label"] for r in rows_of(without)} == {"Provider A", "Provider B"}  # two "providers"
    aliased = policy(
        tmp_path,
        '[providers.delta]\nstatus = "anonymised"\n'
        'aliases = ["delta-cloud", "delta-studio", "Delta Studio"]\n',
    )
    code, merged, _ = report(capsys, results, aliased)
    assert merged["payload"]["rows"] == []
    assert merged["payload"]["withheld_count"] == 4
    assert "aliases" in Path(__file__).parents[1].joinpath("examples", "policy.toml").read_text(
        encoding="utf-8"
    )
    assert code != 0


# --- anonymity stubs say why; the exit code counts every key considered -------------


def test_all_flagged_anonymised_keys_are_withheld_for_anonymity_and_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = []
    for r, day in (("1", "2026-11-01"), ("2", "2026-11-08")):
        records = (
            rows(f"{r}a", day, "acme/fp8", 9)
            + rows(f"{r}av", day, "acme/fp8", 3, **SEVERE)
            + rows(f"{r}b", day, "bravo/fp8", 9)
            + rows(f"{r}bv", day, "bravo/fp8", 3, **SEVERE)
        )
        results.append(checked(tmp_path, capsys, f"r{r}", records))
    code, env, md = report(capsys, results, policy(tmp_path))
    assert rows_of(env) == [] and len(rows_of(env, "max_tokens")) == 2
    stubs = [s for s in env["payload"]["withheld"] if s["check"] == "reasoning_off"]
    assert [(s["label"], s["reason"]) for s in stubs] == [
        ("unnamed endpoint", "would identify an unnamed provider")
    ] * 2
    assert "not shown: would identify an unnamed provider" in md
    assert "evidence below the standard" not in md
    assert code == 1
    assert "flagged" not in json.dumps(env).replace("flag_at", "")  # nothing public says so


def test_the_saved_public_json_alone_gives_the_public_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The private signal (a withheld key was flagged) is not in the public envelope: a
    report read back from its JSON exits on what it publishes."""
    from provcheck.envelope import read_envelope
    from provcheck.exitcodes import exit_code

    results = _short_run_results(tmp_path, capsys, SEVERE, 5)
    out = tmp_path / "public.json"
    code, _, _ = run(
        capsys, "report", *results, "--public", "--policy", policy(tmp_path, NAMED), "--json", out
    )
    assert code == 1
    assert exit_code(read_envelope(out)) == 0  # bravo's row is the only one published


# --- select never ranks a key that names no endpoint ---------------------------------


def test_unidentified_and_provider_only_keys_are_never_ranked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = (
        rows("u", "2026-11-01", "", 12)
        + rows("p", "2026-11-01", "", 12, provider="bravo")
        + rows("e", "2026-11-01", "acme/fp8", 12)
    )
    result = checked(tmp_path, capsys, "r1", records)
    code, out, _ = run(capsys, "select", result, "--need", "reasoning-off", "--json", "-")
    [group] = json.loads(out)["payload"]["groups"]
    assert [r["endpoint_key"] for r in group["ranked"]] == ["acme/fp8"]
    assert {r["endpoint_key"]: r["not_rankable"] for r in group["insufficient"]} == {
        "bravo (variant not distinguishable)": "variant not distinguishable",
        "unidentified": "no endpoint identified",
    }
    assert code == 0
    _, text, _ = run(capsys, "select", result, "--need", "reasoning-off")
    assert "1. acme/fp8" in text and "2." not in text
    assert "(not rankable: no endpoint identified)" in text
    assert "(not rankable: variant not distinguishable)" in text


# --- free text in categorical fields never survives; unpublishable models withheld --


def test_free_text_in_categorical_fields_reaches_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    canary = dict(finish_reason="CANARY-FIN", arm="CANARY-ARM", reasoning_encoding="CANARY-ENC")
    results = []
    for r, day in (("1", "2026-11-01"), ("2", "2026-11-08")):
        records = rows(f"a{r}", day, "acme/fp8", 12, **canary) + rows(
            f"b{r}", day, "bravo/int4", 12, **canary
        )
        log = write(tmp_path / f"r{r}.csv", records)
        _, text, _ = run(capsys, "check", log)
        assert "CANARY" not in text
        results.append(checked(tmp_path, capsys, f"r{r}", records))
        saved = results[-1].read_text(encoding="utf-8")
        assert "CANARY" not in saved
        assert '"finish_reason": "other"' in saved and '"arm": "other"' in saved
    for argv in (["--json", "-"], []):
        _, out, _ = run(capsys, "select", *results, "--need", "reasoning-off", *argv)
        assert "CANARY" not in out
    _, env, md = report(capsys, results, policy(tmp_path, NAMED))
    assert "CANARY" not in json.dumps(env) + md
    assert rows_of(env)  # the rows are published, with the encoding as "other"
    assert {r["shape"]["reasoning_encoding"] for r in rows_of(env)} == {"other"}


def test_known_categorical_values_are_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = rows("a", "2026-11-01", "acme/fp8", 2, finish_reason="length", arm="default")
    records += rows("b", "2026-11-01", "acme/fp8", 2, reasoning_encoding="effort:none")
    env = json.loads(checked(tmp_path, capsys, "r", records).read_text(encoding="utf-8"))
    calls = env["payload"]["calls"]
    assert {c["info"]["finish_reason"] for c in calls} == {"length", "stop"}
    assert {c["attrs"]["arm"] for c in calls} == {"default", None}
    assert any('"reasoning_encoding":"effort:none"' in s for s in env["run"]["shapes"].values())


@pytest.mark.parametrize(
    "model",
    [
        "/" + "home/someone/models/local.gguf",
        "C:\\models\\local",
        "acme/m1 @someone",
        "https://example.invalid/m",
        "x" * 101,
    ],
)
def test_a_model_name_that_is_not_publishable_is_withheld(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], model: str
) -> None:
    results = []
    for r, day in (("1", "2026-11-01"), ("2", "2026-11-08")):
        records = rows(f"a{r}", day, "acme/fp8", 12, model=model) + rows(
            f"b{r}", day, "bravo/int4", 12, model=model
        )
        results.append(checked(tmp_path, capsys, f"r{r}", records))
    for pol in (policy(tmp_path, NAMED), policy(tmp_path, name="empty.toml")):
        _, env, md = report(capsys, results, pol)
        assert env["payload"]["rows"] == [] and env["payload"]["aggregates"] == []
        assert {(s["model"], s["reason"]) for s in env["payload"]["withheld"]} == {
            ("(not shown)", "model name not publishable")
        }
        text = json.dumps(env) + md
        assert model not in text and "someone" not in text and "models" not in text


# --- schema-valid but unusable input is a value-free InputError --------------------

EXAMPLES = Path(__file__).parents[1] / "examples"


def _mutated_example(tmp_path: Path, name: str, mutate: Any) -> Path:
    data = json.loads((EXAMPLES / "check.json").read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _empty_outcomes(data: dict[str, Any]) -> None:
    data["payload"]["calls"][0]["outcomes"] = {}


def _array_in_enum(data: dict[str, Any]) -> None:
    data["payload"]["calls"][0]["outcomes"]["reasoning_off"]["cls"] = ["CANARY"]


def _array_in_literal(data: dict[str, Any]) -> None:
    data["payload"]["calls"][0]["source"] = ["CANARY"]


@pytest.mark.parametrize("mutate", [_empty_outcomes, _array_in_enum, _array_in_literal])
def test_unusable_results_are_refused_with_a_value_free_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mutate: Any
) -> None:
    from provcheck import api
    from provcheck.envelope import read_envelope
    from provcheck.errors import InputError

    path = _mutated_example(tmp_path, "bad.json", mutate)
    for argv in (
        ["select", path, "--need", "reasoning-off"],
        ["report", path, "--public", "--policy", policy(tmp_path)],
    ):
        code, out, err = run(capsys, *argv)
        assert code == 2 and out == ""
        assert "internal error" not in err and "CANARY" not in err
    with pytest.raises(InputError):
        api.select([read_envelope(path)], needs=["reasoning-off"])


def test_an_envelope_with_missing_outcomes_is_refused_by_the_library(tmp_path: Path) -> None:
    from provcheck import api
    from provcheck.envelope import read_envelope
    from provcheck.errors import InputError

    env = read_envelope(EXAMPLES / "check.json")
    call = env.payload.calls[0].model_copy(update={"outcomes": {}})
    payload = env.payload.model_copy(update={"calls": [call, *env.payload.calls[1:]]})
    forged = env.model_copy(update={"payload": payload})
    with pytest.raises(InputError, match="outcome"):
        api.select([forged], needs=["reasoning-off"])


@pytest.mark.parametrize(
    ("column", "value"), [("max_tokens", "9" * 5000), ("completion_tokens", "1" + "0" * 30)]
)
def test_an_oversized_csv_integer_is_an_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], column: str, value: str
) -> None:
    log = write(tmp_path / "big.csv", rows("a", "2026-11-01", "acme/fp8", 1, **{column: value}))
    code, out, err = run(capsys, "check", log)
    assert code == 2 and out == ""
    assert f"column {column} is not a valid integer" in err and value not in err


def test_an_oversized_policy_integer_is_an_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "big.toml"
    path.write_text("version = " + "9" * 5000 + "\nreviewed_on = 2026-11-24\n", encoding="utf-8")
    code, _, err = run(capsys, "report", EXAMPLES / "check.json", "--public", "--policy", path)
    assert code == 2 and "policy: not valid TOML" in err


# --- input order never changes completion or shape metadata ------------------------


def _copy_with(tmp_path: Path, src: Path, name: str, mutate: Any) -> Path:
    data = json.loads(src.read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _partial(data: dict[str, Any]) -> None:
    data["completion"] = {"status": "partial", "reason": "CANARY stopped by a cap"}


@pytest.mark.parametrize("command", ["select", "report"])
def test_one_result_id_with_two_completions_takes_the_worst_in_any_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    results = _two_runs(tmp_path, capsys)
    partial = _copy_with(tmp_path, results[0], "partial.json", _partial)
    outcomes = []
    for order in ([results[0], partial, results[1]], [partial, results[0], results[1]]):
        if command == "select":
            argv: list[str | Path] = ["select", *order, "--need", "reasoning-off", "--merge"]
        else:
            argv = ["report", *order, "--public", "--policy", policy(tmp_path)]
        argv += ["--json", "-"]
        code, out, _ = run(capsys, *argv)
        env = json.loads(out)
        outcomes.append((code, env["completion"]))
        assert "CANARY" not in out
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][1] == {"status": "partial", "reason": "an input result was partial"}
    assert outcomes[0][0] == 3


def _conflicting_shape(data: dict[str, Any]) -> None:
    data["result_id"] = "00000000-0000-4000-8000-000000000000"
    data["payload"]["calls"] = data["payload"]["calls"][:0]  # no call overlap
    data["payload"]["keys"] = []
    for shape_hash in data["run"]["shapes"]:
        data["run"]["shapes"][shape_hash] = '{"v":1,"CANARY":true}'


@pytest.mark.parametrize("command", ["select", "report"])
def test_conflicting_shape_definitions_are_refused_in_any_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    results = _two_runs(tmp_path, capsys)
    other = _copy_with(tmp_path, results[1], "conflict.json", _conflicting_shape)
    for order in ([results[0], other], [other, results[0]]):
        if command == "select":
            argv: list[str | Path] = ["select", *order, "--need", "reasoning-off"]
        else:
            argv = ["report", *order, "--public", "--policy", policy(tmp_path)]
        code, out, err = run(capsys, *argv)
        assert code == 2 and out == "" and "CANARY" not in err
        assert "shape" in err


def test_a_shape_text_that_does_not_match_its_hash_is_refused_by_select(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _two_runs(tmp_path, capsys)

    def tamper(data: dict[str, Any]) -> None:
        for shape_hash in data["run"]["shapes"]:
            data["run"]["shapes"][shape_hash] = '{"v":1,"CANARY":true}'

    bad = _copy_with(tmp_path, results[0], "bad.json", tamper)
    code, out, err = run(capsys, "select", bad, "--need", "reasoning-off", "--json", "-")
    assert code == 2 and out == "" and "does not match its hash" in err


# --- an output path that aliases an input, or the other output, is refused ---------


def test_outputs_never_overwrite_inputs_or_each_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os

    results = _two_runs(tmp_path, capsys)
    log = write(tmp_path / "own.csv", rows("a", "2026-11-01", "acme/fp8", 12))
    before = log.read_bytes()
    pol = policy(tmp_path)
    (tmp_path / "sub").mkdir()
    alias = tmp_path / "sub" / ".." / "own.csv"
    link = tmp_path / "link.json"
    try:
        os.symlink(results[0], link)
    except OSError:  # symlinks need a privilege on Windows: alias by `..` only there
        link = tmp_path / "sub" / ".." / results[0].name
    cases: list[list[str | Path]] = [
        ["check", log, "--json", log],
        ["check", log, "--json", alias],
        ["select", *results, "--need", "reasoning-off", "--json", results[1]],
        ["select", *results, "--need", "reasoning-off", "--json", link],
        ["report", *results, "--public", "--policy", pol, "--json", pol],
        ["report", *results, "--public", "--policy", pol, "--out", results[0]],
        ["report", *results, "--public", "--policy", pol, "--out", "x.md", "--json", "x.md"],
        [
            "report",
            *results,
            "--public",
            "--policy",
            pol,
            "--out",
            tmp_path / "x.md",
            "--json",
            tmp_path / "sub" / ".." / "x.md",
        ],
    ]
    saved = {p: p.read_bytes() for p in [*results, pol]}
    for argv in cases:
        code, out, err = run(capsys, *argv)
        assert code == 2 and out == "", argv
        assert "same file" in err and str(tmp_path) not in err
    assert log.read_bytes() == before
    assert {p: p.read_bytes() for p in saved} == saved
    assert not (tmp_path / "x.md").exists()


# --- a failed write to stdout exits 2 cleanly, in the installed executable ---------


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full (Linux)")
@pytest.mark.parametrize(
    "argv",
    [
        ["check", "examples/logs/quickstart.csv"],
        ["check", "examples/logs/quickstart.csv", "--json", "-"],
        ["schema"],
        ["--version"],
        ["--help"],
    ],
)
def test_stdout_on_a_full_device_exits_2(argv: list[str]) -> None:
    import subprocess
    import sys

    exe = Path(sys.executable).parent / "provcheck"
    assert exe.exists()
    with open("/dev/full", "w") as full:
        done = subprocess.run(  # noqa: S603 - the installed console script, fixed argv
            [str(exe), *argv],
            cwd=Path(__file__).parents[1],
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    assert done.returncode == 2
    assert done.stderr == "provcheck: error: cannot write to standard output\n"
