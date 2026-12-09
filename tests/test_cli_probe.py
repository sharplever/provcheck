"""`probe`: refusals, the exit matrix, the envelope, text and JSON output, canaries. Offline: every
request goes to a scripted `Net`; paid paths use injected verified prerequisites."""

from __future__ import annotations

import json
import os
import signal
import sys
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck import api, cli
from provcheck.catalogue import parse_catalogue
from provcheck.envelope import (
    NOTICE,
    SCHEMA_VERSION,
    CompletionStatus,
    ProbeEnvelope,
    read_envelope,
)
from provcheck.errors import InputError, RefusedError
from provcheck.exitcodes import exit_code
from provcheck.money import SHIPPED_PREREQUISITES, Spend, decimal_text, reservation
from provcheck.net.attribution import ATTRIBUTION_HEADERS
from provcheck.net.http import HttpResponse, dumps_json
from provcheck.probe.run import NO_ROUTE, STOP_ACCOUNT, STOP_CAP, UNRESOLVED
from provcheck.probe.shapes import load_shape, shape_input_bound
from tests.fixtures.probenet import (
    CATALOGUE_PATH,
    COST,
    MISSING,
    MODEL,
    NOW,
    PROOF,
    TIMEOUT,
    VERIFIED,
    Clock,
    Net,
    catalogue,
    chat,
    ep,
    gen,
    probe,
    seeded,
    severe,
)

pytestmark = pytest.mark.below_paid_boundary

KEY = "sk-or-v1-" + "c4n4ry" * 8
PROMPT = "CANARY-PROMPT"
CANARIES = (KEY, PROMPT, "C4N4RY", "CANARY", "c4n4ry")
PUBLIC_LABEL = "public probe: special-casing possible"
ONE = catalogue(ep("acme/fp8", "acme"))
TWO = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo"))
SHAPE = load_shape("builtin:short-text")
GOOD_POLICY = 'version = 1\nreviewed_on = 2026-11-20\n[providers.bravo]\nstatus = "do-not-probe"\n'
STALE_POLICY = "version = 1\nreviewed_on = 2026-06-01\n"


def one_reservation(body: dict[str, Any] = ONE, tag: str = "acme/fp8") -> Decimal:
    snapshot = parse_catalogue(MODEL, body, fetched_at=NOW)
    endpoint = next(e for e in snapshot.endpoints if e.tag == tag)
    value = reservation(endpoint, shape_input_bound(SHAPE, PROOF))
    assert value is not None
    return value


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Point the CLI at a `Net` over `body`; returns a setter so a test picks its catalogue."""
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    keys: list[str] = []

    def install(net: Net, *, prereq: Any = VERIFIED, tty: bool = False, answer: str = "") -> Net:
        def make(*, api_key: str) -> Net:
            keys.append(api_key)
            return net

        asked: list[str] = []
        monkeypatch.setattr(api, "HttpxTransport", make)
        monkeypatch.setattr(
            cli,
            "_SEAMS",
            cli.ProbeSeams(
                prereq=prereq,
                now=Clock(),
                rng=seeded(),
                sleep=lambda _s: None,
                isatty=lambda: tty,
                ask=lambda prompt: asked.append(prompt) or answer,
            ),
        )
        net.asked = asked  # type: ignore[attr-defined]
        net.keys = keys  # type: ignore[attr-defined]
        return net

    return install


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


PAID = ("--cap", "1", "--attribution", "off", "--allow-byok")


def probe_json(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, ProbeEnvelope]:
    code, out, err = run(capsys, "probe", MODEL, *argv, "--json", "-")
    assert err == "", err
    env = ProbeEnvelope.model_validate(json.loads(out))
    return code, env


# --- dry run --------------------------------------------------------------------------------


def test_dry_run_makes_one_get_and_no_post(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    net = wire(Net(TWO), prereq=SHIPPED_PREREQUISITES)
    code, out, err = run(capsys, "probe", MODEL, "--dry-run")
    assert code == 0, err
    assert [(s.method, s.path) for s in net.sent] == [("GET", CATALOGUE_PATH)]
    assert net.keys == [KEY] and net.closed
    assert "dry run" in out and "no paid call" in out
    assert "billable bound not proven for this tokenizer" in out  # why paid would be refused
    assert "acme/fp8" in out and "bravo/bf16" in out
    assert "completion $4.00/M  reservation per call not computable" in out
    assert net.asked == []  # the dry run needs no attribution answer


def test_dry_run_with_a_requested_endpoint_skipped_exits_3(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    net = wire(Net(TWO), prereq=SHIPPED_PREREQUISITES)
    code, env = probe_json(capsys, "--dry-run", "--endpoints", "acme/fp8,cirrus/x")
    assert code == 3 and net.posts() == 0
    [row] = env.payload.plan.skipped
    assert (row.tag, row.reason, row.requested) == ("cirrus/x", "not in catalogue", True)


def test_dry_run_envelope(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    wire(Net(TWO), prereq=SHIPPED_PREREQUISITES)
    code, env = probe_json(capsys, "--dry-run", "--calls", "3", "--arms", "default")
    assert code == 0
    plan = env.payload.plan
    assert (plan.shape, plan.arms, plan.calls_per_endpoint) == (
        "builtin:short-text",
        ["default"],
        3,
    )
    assert (plan.planned, plan.posts) == (6, 0)
    assert plan.reservation_per_call == {
        "acme/fp8": "reservation not computable",
        "bravo/bf16": "reservation not computable",
    }
    assert env.payload.calls == [] and env.payload.keys == []
    assert env.payload.label == PUBLIC_LABEL
    assert env.run.spend == Spend.none().as_json()
    assert env.completion.status is CompletionStatus.complete
    assert [f.tag for f in env.payload.endpoints] == ["acme/fp8", "bravo/bf16"]
    facts = env.payload.endpoints[0]
    assert (facts.provider_name, facts.quantization, facts.service_tier) == ("acme", "fp8", None)
    assert (facts.price_prompt, facts.price_completion) == ("0.000001", "0.000004")
    assert facts.max_completion_tokens == 1000
    assert facts.supported_parameters == ["max_tokens", "reasoning", "response_format"]


def test_dry_run_with_verified_prereq_shows_the_reservation(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    wire(Net(ONE))
    code, env = probe_json(capsys, "--dry-run")
    assert code == 0
    assert env.payload.plan.reservation_per_call == {"acme/fp8": decimal_text(one_reservation())}


def test_dry_run_needs_no_cap_attribution_or_byok_flag(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    net = wire(Net(ONE))
    code, _out, err = run(capsys, "probe", MODEL, "--dry-run")
    assert code == 0, err
    assert net.posts() == 0


# --- refusals before any request --------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (("probe", MODEL, "--attribution", "off", "--allow-byok"), "needs a cap"),
        (("probe", MODEL, "--cap", "1", "--allow-byok"), "pass --attribution on or off"),
        (("probe", MODEL, "--cap", "1", "--attribution", "off"), "needs --allow-byok"),
        (("probe", MODEL, "--cap", "0", *PAID[2:]), "above 0"),
        (("probe", MODEL, "--cap", "1.0000001", *PAID[2:]), "at most 6 decimal places"),
        (("probe", "not-a-model", "--dry-run"), "author/slug"),
        (("probe", MODEL, "--dry-run", "--endpoints", "acme/fp8,,"), "endpoint tag must look"),
        (("probe", MODEL, "--dry-run", "--endpoints", "Bad Tag"), "endpoint tag must look"),
        (("probe", MODEL, "--dry-run", "--shape", "builtin:nope"), "unknown built-in shape"),
        (("probe", MODEL, "--dry-run", "--calls", "0"), "calls must be from 1 to 200"),
        (("probe", MODEL, "--dry-run", "--arms", "default,default"), "arms must be distinct"),
        (("probe", MODEL, "--dry-run", "--arms", "fast"), "arms must be distinct"),
    ],
)
def test_refusals_before_any_request(
    wire: Any, capsys: pytest.CaptureFixture[str], argv: tuple[str, ...], why: str
) -> None:
    net = wire(Net(ONE))
    code, out, err = run(capsys, *argv)
    assert code == 2 and out == ""
    assert net.sent == [] and net.keys == []
    assert err.startswith("provcheck: error: ") and why in err, err


def test_without_key_refused_before_any_request(
    wire: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    net = wire(Net(ONE))
    monkeypatch.delenv("OPENROUTER_API_KEY")
    for argv in (("--dry-run",), PAID):
        code, out, err = run(capsys, "probe", MODEL, *argv)
        assert code == 2 and out == ""
        assert "OPENROUTER_API_KEY is not set" in err
    assert net.sent == []


def test_stale_policy_refused_before_any_request(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    net = wire(Net(ONE))
    stale = tmp_path / "stale.toml"
    stale.write_text(STALE_POLICY, encoding="utf-8")
    for argv in (("--dry-run",), PAID):
        code, out, err = run(capsys, "probe", MODEL, *argv, "--policy", stale)
        assert code == 2 and out == ""
        assert "older than 90 days" in err
    assert net.sent == []


def test_fresh_policy_skips_do_not_probe_endpoints(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    net = wire(Net(TWO))
    policy = tmp_path / "policy.toml"
    policy.write_text(GOOD_POLICY, encoding="utf-8")
    code, env = probe_json(capsys, *PAID, "--policy", policy)
    assert code == 0  # the user's own do-not-probe policy does not raise the code
    assert set(net.pinned()) == {"acme/fp8"} and net.posts() == 8
    [row] = env.payload.plan.skipped
    assert (row.tag, row.reason, row.requested) == ("bravo/bf16", "do-not-probe (policy)", False)
    assert env.run.args["policy"] == "yes"


def test_output_path_naming_an_input_refused(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    net = wire(Net(ONE))
    policy = tmp_path / "policy.toml"
    policy.write_text(GOOD_POLICY, encoding="utf-8")
    code, out, _err = run(capsys, "probe", MODEL, "--dry-run", "--policy", policy, "--json", policy)
    assert code == 2 and out == "" and net.sent == []
    assert policy.read_text(encoding="utf-8") == GOOD_POLICY


# --- refusals after the catalogue GET, before any POST ----------------------------------------


def test_shipped_prereq_refuses_a_paid_run_after_one_get(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    net = wire(Net(TWO), prereq=SHIPPED_PREREQUISITES)
    code, out, err = run(capsys, "probe", MODEL, *PAID)
    assert code == 2 and out == ""
    assert [(s.method, s.path) for s in net.sent] == [("GET", CATALOGUE_PATH)]
    assert "paid calls are not available" in err
    assert "billable bound not proven" in err


def test_a_refused_catalogue_exits_2(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    net = wire(Net(ONE, catalogue_reply=HttpResponse(500, None)))
    code, out, err = run(capsys, "probe", MODEL, "--dry-run")
    assert code == 2 and out == "" and "catalogue request failed" in err
    assert net.posts() == 0 and net.closed


def test_all_default_skipped_dry_3_paid_2(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    body = catalogue(ep("acme/fp8", None), ep("bravo/bf16", "bravo", pricing={"prompt": "1"}))
    net = wire(Net(body))
    code, env = probe_json(capsys, "--dry-run")
    assert code == 3 and env.payload.plan.planned == 0
    assert {r.requested for r in env.payload.plan.skipped} == {False}
    net = wire(Net(body))
    code, out, err = run(capsys, "probe", MODEL, *PAID)
    assert code == 2 and out == "" and "no endpoint can be probed" in err
    assert net.posts() == 0


def test_one_runnable_one_default_skipped(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    body = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", pricing={"prompt": "0"}))
    wire(Net(body))
    code, env = probe_json(capsys, "--dry-run")
    assert code == 0 and env.payload.plan.planned == 8
    net = wire(Net(body))
    code, env = probe_json(capsys, *PAID)
    assert code == 3 and net.posts() == 8  # 8 honoured calls, but bravo/bf16 had none
    [row] = env.payload.plan.skipped
    assert (row.tag, row.requested) == ("bravo/bf16", False)
    assert row.reason.startswith("unbounded pricing")
    net = wire(Net(body, chat_reply=lambda n, _b: severe(f"gen-{n}")))
    code, env = probe_json(capsys, *PAID)
    assert code == 1  # by the evidence: flagged


# --- paid runs ----------------------------------------------------------------------------------


def test_paid_run_with_honoured_calls_exits_0(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    net = wire(Net(ONE))
    code, env = probe_json(capsys, *PAID)
    assert code == 0 and net.posts() == 8
    assert env.command == "probe" and env.schema_version == SCHEMA_VERSION
    assert env.notice == NOTICE
    assert env.completion.status is CompletionStatus.complete
    assert len(env.payload.calls) == 8 and env.payload.plan.posts == 8
    assert env.payload.measurable_share["reasoning_off"] == 1.0
    assert env.run.spend is not None and env.run.spend["confirmed"] == "0.00008"
    assert env.run.spend["reserved"] == "0" and env.run.spend["cap"] == "1"
    shapes = {c.shape_hash for c in env.payload.calls}
    assert set(env.run.shapes) == shapes
    assert exit_code(env) == 0


def test_flagged_exits_1(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    wire(Net(ONE, chat_reply=lambda n, _b: severe(f"gen-{n}") if n == 3 else None))
    code, env = probe_json(capsys, *PAID)
    assert code == 1
    assert any(k.verdict.value == "flagged" for k in env.payload.keys if not k.is_pooled)


def _cap_for_three_calls() -> str:
    """A cap that admits three calls of `COST` each and refuses the fourth reservation."""
    cap = (one_reservation() + Decimal("0.000025")).quantize(Decimal("0.000001"), ROUND_DOWN)
    return format(cap, "f")


@pytest.mark.parametrize(("finding", "expected"), [(False, 3), (True, 1)])
def test_cap_reached(
    wire: Any, capsys: pytest.CaptureFixture[str], finding: bool, expected: int
) -> None:
    reply = (lambda n, _b: severe(f"gen-{n}")) if finding else None
    net = wire(Net(ONE, chat_reply=reply))
    argv = ("--cap", _cap_for_three_calls(), "--attribution", "off", "--allow-byok")
    code, env = probe_json(capsys, *argv)
    assert code == expected and net.posts() == 3
    assert env.completion.status is CompletionStatus.stopped
    assert env.completion.reason == STOP_CAP


def test_bound_exceeded_exits_3(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    over = one_reservation() * 2
    net = wire(Net(ONE, gen_reply=lambda n, rid: gen(rid, "acme", total_cost=over)))
    code, env = probe_json(capsys, *PAID)
    assert code == 3 and net.posts() == 1
    assert env.completion.status is CompletionStatus.stopped
    assert env.completion.reason == "verified charge exceeds its reservation"


def test_unresolved_spend_exits_3(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    # 9 calls, one without a generation record: 8 measurable honoured calls are enough
    # evidence, so only the unresolved spend makes the run incomplete.
    net = wire(Net(ONE, gen_reply=lambda n, _rid: MISSING if n <= 3 else None))
    code, env = probe_json(capsys, *PAID, "--calls", "9")
    assert code == 3 and net.posts() == 9
    assert env.completion.status is CompletionStatus.partial
    assert env.completion.reason == UNRESOLVED
    [key] = [k for k in env.payload.keys if not k.is_pooled and k.check == "reasoning_off"]
    assert (key.n_measurable, key.verdict.value) == (8, "no_violation_observed")
    assert env.run.spend is not None and env.run.spend["unresolved"] != "0"


def test_401_first_exits_2(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    net = wire(Net(ONE, chat_reply=lambda _n, _b: HttpResponse(401, None)))
    code, out, err = run(capsys, "probe", MODEL, *PAID)
    assert code == 2 and out == "" and STOP_ACCOUNT in err
    assert net.posts() == 1 and net.closed


def test_401_after_a_success_is_a_stop(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    wire(Net(ONE, chat_reply=lambda n, _b: HttpResponse(402, None) if n == 2 else None))
    code, env = probe_json(capsys, *PAID)
    assert code == 3 and env.completion.reason == STOP_ACCOUNT


def test_no_route_endpoint_exits_3(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    def reply(_n: int, body: Any) -> HttpResponse | None:
        return MISSING if body["provider"]["order"][0] == "bravo/bf16" else None

    net = wire(Net(TWO, chat_reply=reply))
    code, env = probe_json(capsys, *PAID)
    assert code == 3
    assert env.payload.plan.no_route == ["bravo/bf16"]
    assert env.completion.status is CompletionStatus.partial  # the 404 attempt stays unresolved
    assert net.pinned().count("bravo/bf16") == 1  # dropped after the first 404
    wire(Net(TWO, chat_reply=reply))
    code, out, _err = run(capsys, "probe", MODEL, *PAID)
    assert code == 3 and f"{NO_ROUTE}: bravo/bf16" in out


def test_no_route_alone_exits_3() -> None:
    env = probe(Net(ONE))
    assert exit_code(env) == 0
    plan = env.payload.plan.model_copy(update={"no_route": ["acme/fp8"]})
    payload = env.payload.model_copy(update={"plan": plan})
    assert exit_code(env.model_copy(update={"payload": payload})) == 3


def test_expensive_endpoint_skipped_at_plan_time(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    dear = {"prompt": "0.001", "completion": "0.01"}
    body = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", pricing=dear))
    net = wire(Net(body))
    code, env = probe_json(capsys, "--cap", "0.5", *PAID[2:])
    assert code == 3  # a tool-side default skip in a paid run: the model was not fully probed
    assert set(net.pinned()) == {"acme/fp8"} and net.posts() == 8
    [row] = env.payload.plan.skipped
    assert (row.tag, row.reason, row.requested) == (
        "bravo/bf16",
        "reservation exceeds the cap",
        False,
    )
    net = wire(Net(body))
    code, env = probe_json(capsys, "--cap", "0.5", *PAID[2:], "--endpoints", "acme/fp8,bravo/bf16")
    assert code == 3 and set(net.pinned()) == {"acme/fp8"}  # named and skipped: 3
    assert env.payload.plan.skipped[0].requested is True


# --- attribution --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "sent"), [("y", True), ("yes", True), ("", False), ("n", False)]
)
def test_attribution_asked_once_on_a_tty(
    wire: Any, capsys: pytest.CaptureFixture[str], answer: str, sent: bool
) -> None:
    net = wire(Net(ONE), tty=True, answer=answer)
    code, env = probe_json(capsys, "--cap", "1", "--allow-byok")
    assert code == 0 and len(net.asked) == 1
    headers = [s.headers for s in net.sent if s.method == "POST"]
    assert all(h == (ATTRIBUTION_HEADERS if sent else {}) for h in headers)
    assert env.run.args["attribution"] == ("on" if sent else "off")


def test_attribution_flag_is_not_asked(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    net = wire(Net(ONE), tty=True, answer="y")
    code, env = probe_json(capsys, "--cap", "1", "--allow-byok", "--attribution", "on")
    assert code == 0 and net.asked == []
    assert all(s.headers == ATTRIBUTION_HEADERS for s in net.sent if s.method == "POST")
    code, env = probe_json(capsys, "--dry-run")
    assert code == 0
    assert env.run.args["attribution"] == "unset" and net.asked == []


# --- output -------------------------------------------------------------------------------------


def test_run_args_are_strings(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    wire(Net(ONE))
    code, out, _err = run(capsys, "probe", MODEL, *PAID, "--calls", "8", "--json", "-")
    data = json.loads(out)
    args = data["run"]["args"]
    assert all(isinstance(v, str) for v in args.values())
    assert args == {
        "command": "probe",
        "dry_run": "no",
        "calls": "8",
        "arms": "default",
        "attribution": "off",
        "allow_byok": "yes",
        "shape": "builtin:short-text",
        "policy": "no",
        "think_tags": "on",
        "json": "stdout",
    }
    assert code == 0


def test_json_dash_puts_only_json_on_stdout(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    wire(Net(ONE))
    code, out, err = run(capsys, "probe", MODEL, *PAID, "--json", "-")
    assert code == 0 and err == ""
    assert json.loads(out)["command"] == "probe"


def test_json_path_writes_file_and_text(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    wire(Net(ONE))
    path = tmp_path / "probe.json"
    code, out, _err = run(capsys, "probe", MODEL, *PAID, "--json", path)
    assert code == 0 and out.startswith("provcheck probe:")
    env = read_envelope(path)
    assert isinstance(env, ProbeEnvelope) and env.run.args["json"] == "file"
    assert PUBLIC_LABEL in out and "spend:" in out


def test_text_output_is_ascii_and_cuts_catalogue_strings(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    body = catalogue(ep("acme/fp8", "acme\u00e9\n" + "x" * 300, quantization="q\u2028" * 80))
    wire(Net(body))
    code, out, _err = run(capsys, "probe", MODEL, "--dry-run")
    assert code == 0
    out.encode("ascii")
    assert all(len(line) < 400 for line in out.splitlines())


def test_custom_shape_label_and_literal_think_tags(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    shape = tmp_path / "shape.json"
    shape.write_text(
        json.dumps({"tasks": ["Answer in <think> tags."], "literal_think_tags_requested": True})
    )
    wire(Net(ONE))
    code, env = probe_json(capsys, *PAID, "--shape", shape)
    assert env.payload.label == "custom probe"
    assert env.run.args["shape"] == "custom"
    assert env.run.args["think_tags"] == "off"
    assert code == 0  # counts and the reasoning field still judged: 8 honoured calls
    code, env = probe_json(capsys, "--dry-run", "--shape", shape)
    assert env.run.args["think_tags"] == "off" and code == 0


# --- canaries -----------------------------------------------------------------------------------


def _assert_no_canary(*texts: str) -> None:
    for text in texts:
        for canary in CANARIES:
            assert canary not in text


def test_canaries_absent_from_a_run(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    folder = tmp_path / "CANARY-DIR"
    folder.mkdir()
    shape = folder / "CANARY-shape.json"
    shape.write_text(json.dumps({"tasks": [PROMPT]}), encoding="utf-8")
    out_path = folder / "out.json"
    net = wire(Net(ONE, chat_reply=lambda n, _b: chat(f"gen-{n}", content=f"{PROMPT} {KEY}")))
    code, out, err = run(capsys, "probe", MODEL, *PAID, "--shape", shape, "--json", out_path)
    assert code == 0, err
    _assert_no_canary(out, err, out_path.read_text(encoding="utf-8"))
    assert any(PROMPT in dumps_json(s.body) for s in net.sent if s.body)  # it was sent


def test_canaries_absent_from_refusals(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    wire(Net(ONE))
    for argv in (
        ("probe", "CANARY " + KEY, "--dry-run"),
        ("probe", MODEL, "--dry-run", "--endpoints", "CANARY " + KEY),
        ("probe", MODEL, "--dry-run", "--shape", str(tmp_path / "CANARY-missing.json")),
        ("probe", MODEL, "--dry-run", "--policy", str(tmp_path / "CANARY-missing.toml")),
        ("probe", MODEL, "--cap", "c4n4ry", *PAID[2:]),
    ):
        code, out, err = run(capsys, *argv)
        assert code == 2 and out == ""
        _assert_no_canary(err)


def test_key_never_in_the_envelope() -> None:
    net = Net(ONE)
    env = probe(net)
    assert KEY not in env.model_dump_json()


# --- the envelope ---------------------------------------------------------------------------------


def test_probe_envelope_carries_spend_and_snapshot() -> None:
    env = probe(Net(TWO))
    assert env.catalogue_snapshot_ref is not None
    fetched = datetime.fromisoformat(env.catalogue_snapshot_ref["fetched_at"])
    assert env.catalogue_snapshot_ref == parse_catalogue(MODEL, TWO, fetched_at=fetched).ref()
    assert env.run.spend is not None
    assert set(env.run.spend) == {
        "cap",
        "confirmed",
        "reserved",
        "unresolved",
        "byok_subtotal",
        "over_limit",
        "currency",
        "scope",
    }
    assert env.run.spend["confirmed"] == decimal_text(COST * 16) == "0.00016"
    # an unresolved POST: kept reserved
    env = probe(Net(ONE, chat_reply=lambda n, _b: TIMEOUT if n == 1 else None))
    assert env.run.spend is not None
    assert env.run.spend["unresolved"] == decimal_text(one_reservation())
    assert env.run.spend["reserved"] == env.run.spend["unresolved"]
    assert env.catalogue_snapshot_ref is not None and env.catalogue_snapshot_ref["model"] == MODEL
    # a dry run
    env = probe(Net(ONE), dry_run=True, cap=None, attribution=None, allow_byok=False)
    assert env.run.spend == Spend.none().as_json()
    assert (
        env.catalogue_snapshot_ref is not None and len(env.catalogue_snapshot_ref["sha256"]) == 64
    )


def test_api_probe_refusals() -> None:
    with pytest.raises(InputError, match="cap"):
        probe(Net(ONE), cap=None)
    with pytest.raises(RefusedError, match="attribution"):
        probe(Net(ONE), attribution=None)
    with pytest.raises(RefusedError, match="allow-byok"):
        probe(Net(ONE), allow_byok=False)
    with pytest.raises(InputError, match="cap"):
        probe(Net(ONE), cap="0")
    with pytest.raises(InputError):
        probe(Net(ONE), cap=Decimal("0.0000001"))


def test_api_probe_cap_as_text_and_policy_object(tmp_path: Path) -> None:
    from provcheck.policy import Policy

    policy = Policy.load(_write(tmp_path, GOOD_POLICY), today=NOW.date())
    env = probe(Net(TWO), cap="1", policy=policy)
    assert env.run.spend is not None and env.run.spend["cap"] == "1"
    assert [r.tag for r in env.payload.plan.skipped] == ["bravo/bf16"]
    stale = Policy.load(_write(tmp_path, GOOD_POLICY), today=NOW.date())
    later = lambda: NOW.replace(year=2027)  # noqa: E731
    net = Net(ONE)
    with pytest.raises(RefusedError, match="older than"):
        probe(net, policy=stale, now=later)
    assert net.sent == []


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "p.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_report_refuses_a_probe(tmp_path: Path) -> None:
    env = probe(Net(ONE))
    policy = _write(tmp_path, GOOD_POLICY)
    with pytest.raises(InputError) as info:
        api.report([env], policy=policy, today=NOW.date())
    assert str(info.value) == "report reads check results only"
    path = tmp_path / "probe.json"
    path.write_text(env.model_dump_json(), encoding="utf-8")
    with pytest.raises(InputError) as info:
        api.report([path], policy=policy, today=NOW.date())
    assert str(info.value) == "report reads check results only"


def test_probe_help_reads_as_an_acknowledgement(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["probe", "--help"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert (
        "I understand calls may be served on my own provider key; "
        "the provider's bill is outside the cap" in out
    )


def test_text_lists_skips_no_route_and_spend(wire: Any, capsys: pytest.CaptureFixture[str]) -> None:
    wire(Net(TWO), prereq=SHIPPED_PREREQUISITES)
    code, out, _err = run(capsys, "probe", MODEL, "--dry-run", "--endpoints", "acme/fp8,cirrus/x")
    assert code == 3
    assert "skipped:\n  cirrus/x  not in catalogue  [named with --endpoints]" in out
    assert "spend: cap none; confirmed 0; reserved 0; unresolved 0; byok subtotal 0" in out
    env = probe(Net(ONE))
    bare = env.model_copy(update={"run": env.run.model_copy(update={"spend": None})})
    assert "spend: not recorded" in cli.render_probe(bare)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(cap=1.5), "cap"),
        (dict(cap=Decimal("Infinity")), "cap"),
        (dict(arms="default"), "arms"),
        (dict(arms=()), "arms"),
        (dict(endpoints="acme/fp8"), "endpoints"),
        (dict(endpoints=[]), "endpoint"),
        (dict(calls=True), "calls"),
        (dict(calls=201), "calls"),
    ],
)
def test_api_probe_bad_arguments(kwargs: dict[str, Any], match: str) -> None:
    net = Net(ONE)
    with pytest.raises(InputError, match=match):
        probe(net, **kwargs)
    assert net.sent == []


def test_default_seams_ask_on_stderr_only(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("yes\n"))
    assert cli._stdin_isatty() is False  # a pipe or a file is not a terminal
    assert cli._ask_stderr(cli.ATTRIBUTION_QUESTION) == "yes\n"
    out, err = capsys.readouterr()
    assert out == "" and err == cli.ATTRIBUTION_QUESTION
    assert "HTTP-Referer" in err and "X-OpenRouter-Title" in err

    class Broken:
        def isatty(self) -> bool:
            raise ValueError("closed")

    monkeypatch.setattr("sys.stdin", Broken())
    assert cli._stdin_isatty() is False


def test_interrupt_at_the_attribution_question_exits_2(
    wire: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C before any POST is a refusal: exit 2, one line on stderr."""
    net = wire(Net(ONE), tty=True)

    def interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli._SEAMS, "ask", interrupt)
    code, out, err = run(capsys, "probe", MODEL, "--cap", "1", "--allow-byok")
    assert (code, out, err) == (2, "", "provcheck: interrupted\n")
    assert net.sent == [] and net.keys == []


def test_interrupt_during_the_catalogue_get_exits_2(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    for argv in (("--dry-run",), PAID):
        net = wire(Net(ONE, catalogue_reply=KeyboardInterrupt()))
        code, out, err = run(capsys, "probe", MODEL, *argv)
        assert (code, out, err) == (2, "", "provcheck: interrupted\n")
        assert [(s.method, s.path) for s in net.sent] == [("GET", CATALOGUE_PATH)]
        assert net.posts() == 0 and net.closed


def test_interrupt_in_the_run_loop_keeps_its_precedence(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    net = wire(Net(ONE, chat_reply=lambda n, _b: KeyboardInterrupt() if n == 3 else None))
    code, env = probe_json(capsys, *PAID)
    assert code == 3 and net.posts() == 3
    assert env.completion.reason == "interrupted"
    net = wire(
        Net(
            ONE,
            chat_reply=lambda n, _b: (
                KeyboardInterrupt() if n == 3 else (severe(f"gen-{n}") if n == 1 else None)
            ),
        )
    )
    code, env = probe_json(capsys, *PAID)
    assert code == 1 and env.completion.reason == "interrupted"


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (("probe", "bad/", "--cap", "1", "--allow-byok"), "author/slug"),
        (("probe", MODEL, "--cap", "c4n4ry", "--allow-byok"), "plain decimal"),
        (("probe", MODEL, "--cap", "1"), "needs --allow-byok"),
        (("probe", MODEL, "--cap", "1", "--allow-byok", "--shape", "builtin:nope"), "built-in"),
        (("probe", MODEL, "--cap", "1", "--allow-byok", "--calls", "999"), "calls must be"),
        (("probe", MODEL, "--cap", "1", "--allow-byok", "--endpoints", "Bad Tag"), "tag must"),
        (("probe", MODEL, "--cap", "1", "--allow-byok", "--arms", "fast"), "arms must"),
        (("probe", MODEL, "--allow-byok"), "needs a cap"),
    ],
)
def test_a_refused_run_is_never_asked(
    wire: Any, capsys: pytest.CaptureFixture[str], argv: tuple[str, ...], why: str
) -> None:
    net = wire(Net(ONE), tty=True, answer="y")
    code, out, err = run(capsys, *argv)
    assert code == 2 and out == "" and why in err, err
    assert net.asked == [] and net.sent == []


def test_a_stale_policy_or_a_missing_key_is_never_asked(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    net = wire(Net(ONE), tty=True, answer="y")
    stale = tmp_path / "stale.toml"
    stale.write_text(STALE_POLICY, encoding="utf-8")
    code, out, err = run(capsys, "probe", MODEL, "--cap", "1", "--allow-byok", "--policy", stale)
    assert code == 2 and "older than 90 days" in err and net.asked == []
    monkeypatch.delenv("OPENROUTER_API_KEY")
    code, out, err = run(capsys, "probe", MODEL, "--cap", "1", "--allow-byok")
    assert code == 2 and out == "" and "OPENROUTER_API_KEY is not set" in err
    assert net.asked == []
    assert net.sent == []


def test_endpoint_facts_strings_are_capped() -> None:
    long = "x" * 300
    body = catalogue(
        ep(
            "acme/fp8",
            long,
            quantization=long,
            service_tier=long,
            supported_parameters=[long, "max_tokens"],
            pricing={"prompt": "0." + "0" * 300 + "1", "completion": "0.000004"},
        )
    )
    env = probe(Net(body), dry_run=True, cap=None)
    [facts] = env.payload.endpoints
    assert facts.provider_name == "x" * 256
    assert facts.quantization == "x" * 256 and facts.service_tier == "x" * 256
    assert facts.supported_parameters == ["max_tokens", "x" * 256]
    assert all(
        len(v) <= 256 for v in (facts.tag, facts.price_prompt or "", facts.price_completion or "")
    )


def test_probe_label_is_one_of_two() -> None:
    from typing import get_args

    from provcheck.envelope import CUSTOM_PROBE, PUBLIC_PROBE, ProbeLabel

    assert get_args(ProbeLabel) == (PUBLIC_PROBE, CUSTOM_PROBE)
    env = probe(Net(ONE), dry_run=True, cap=None)
    data = env.model_dump(mode="json")
    data["payload"]["label"] = "trust me"
    with pytest.raises(Exception, match="label"):
        ProbeEnvelope.model_validate(data)


@pytest.mark.parametrize(
    "body",
    [
        catalogue(ep("acme/fp8", "acme"), ep("acme/int4", "acme"), ep("bravo/bf16", "bravo")),
        catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", pricing={"prompt": "x"})),
    ],
)
def test_a_tool_side_default_skip_makes_a_paid_probe_incomplete(
    wire: Any, capsys: pytest.CaptureFixture[str], body: dict[str, Any]
) -> None:
    wire(Net(body))
    code, env = probe_json(capsys, *PAID)
    assert env.payload.plan.skipped and not any(r.requested for r in env.payload.plan.skipped)
    assert code == 3
    wire(Net(body))
    code, _ = probe_json(capsys, "--dry-run")
    assert code == 0  # the dry run keeps its rule: it measures nothing either way


def test_a_flag_still_wins_over_a_tool_side_skip(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    body = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", pricing={"prompt": "x"}))
    wire(Net(body, chat_reply=lambda n, _b: severe(f"gen-{n}")))
    code, _ = probe_json(capsys, *PAID)
    assert code == 1


# --- interrupts through the CLI -----------------------------------------------------------------

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def test_an_interrupt_before_the_first_post_is_a_refusal(
    wire: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from provcheck.money import Budget

    net = wire(Net(ONE))
    real = Budget.reserve

    def reserve(self: Budget, attempt: str, amount: Decimal) -> bool:
        real(self, attempt, amount)
        raise KeyboardInterrupt

    monkeypatch.setattr(Budget, "reserve", reserve)
    code, out, err = run(capsys, "probe", MODEL, *PAID)
    assert code == 2 and out == "" and "interrupted" in err
    assert net.posts() == 0


def test_an_interrupt_in_flight_keeps_the_envelope(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    wire(Net(ONE, chat_reply=lambda n, _b: KeyboardInterrupt() if n == 2 else None))
    code, env = probe_json(capsys, *PAID)
    assert code == 3
    assert env.completion.reason == "interrupted"
    assert env.payload.plan.posts == 2
    assert env.run.spend is not None and env.run.spend["unresolved"] != "0"


@POSIX
def test_a_real_sigterm_during_a_post_is_an_interrupt_with_the_envelope(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    def term(n: int, _b: Any) -> None:
        if n == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return None

    wire(Net(ONE, chat_reply=term))
    seen: list[int] = []
    guard = signal.signal(signal.SIGTERM, lambda s, _f: seen.append(s))  # never the default kill
    try:
        code, env = probe_json(capsys, *PAID)
        assert signal.getsignal(signal.SIGTERM) is not None
        after = signal.getsignal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, guard)
    assert seen == []  # the command's own handler took it
    assert code == 3
    assert env.completion.reason == "interrupted"
    assert env.run.spend is not None and env.run.spend["unresolved"] != "0"
    assert after is not guard and callable(after)  # restored to the test's guard


def test_a_long_catalogue_tag_is_capped_on_every_text_row(tmp_path: Path) -> None:
    from provcheck.probe.plan import printable

    long_tag = "/".join(["a" * 64, "b" * 64, "c" * 64, "d" * 64])
    body = catalogue(ep(long_tag, "acme"))
    env = probe(Net(body))
    assert any(c.endpoint_key == long_tag for c in env.payload.calls)
    assert [f.tag for f in env.payload.endpoints] == [long_tag]
    capped = printable(long_tag)
    texts = {"probe": cli.render_probe(env)}
    selected = api.select([env], needs=["reasoning-off"])
    ranked = [r for g in selected.payload.groups for r in g.ranked]
    assert ranked and all(r.price is not None for r in ranked)  # the price joins on the full tag
    texts["select"] = cli.render_select(selected)
    watched = api.watch(
        [MODEL],
        state=tmp_path / "s",
        results=[env],
        transport=Net(body),
        now=lambda: NOW + timedelta(hours=1),  # after the probe's calls
        sleep=lambda _s: None,
    )
    assert watched.payload.behaviour
    texts["watch"] = cli.render_watch(watched)
    for name, text in texts.items():
        assert long_tag not in text, name
        assert capped in text, name


@pytest.mark.parametrize("command", ["probe", "watch"])
def test_the_cap_help_states_its_scope(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([command, "--help"]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "cap on aggregator spend as reserved, USD" in text
    assert "hard cap" not in text.lower()


# --- a reply with a choice but no text, judged end to end --------------------------------------


def _no_text(content: Any, reasoning: int) -> Net:
    return Net(
        ONE,
        chat_reply=lambda n, _b: chat(
            f"gen-{n}", content=content, completion_tokens=200, reasoning_tokens=reasoning
        ),
    )


@pytest.mark.parametrize("content", [None, ""])
def test_billed_tokens_no_text_and_no_reasoning_reported_are_never_honoured(
    content: Any,
) -> None:
    env = probe(_no_text(content, 0))
    calls = [c for c in env.payload.calls]
    assert calls and all(
        c.outcomes["reasoning_off"].reason == "billed, empty answer, no reasoning reported"
        for c in calls
    )
    [key] = [k for k in env.payload.keys if k.check == "reasoning_off" and not k.is_pooled]
    assert key.verdict.value == "insufficient_evidence"
    assert exit_code(env) == 3


@pytest.mark.parametrize("content", [None, ""])
def test_billed_reasoning_and_no_text_is_flagged_as_no_answer(content: Any) -> None:
    env = probe(_no_text(content, 200))
    assert {c.outcomes["reasoning_off"].reason for c in env.payload.calls} == {"billed, no answer"}
    assert exit_code(env) == 1


# --- stops on the lookup and after an unsuccessful POST, by exit code -------------------------


@pytest.mark.parametrize("status", [429, 401, 402])
def test_a_lookup_stop_exits_3_with_the_spend(
    wire: Any, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    net = wire(Net(ONE, gen_reply=lambda _n, _rid: HttpResponse(status, None)))
    code, env = probe_json(capsys, *PAID)
    assert code == 3 and net.posts() == 1
    assert env.completion.status is CompletionStatus.stopped
    assert env.run.spend is not None and env.run.spend["unresolved"] != "0"


def test_a_402_after_a_timed_out_post_exits_3_not_2(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    replies = {1: TIMEOUT, 2: HttpResponse(402, {"error": {"code": 402}})}
    wire(Net(ONE, chat_reply=lambda n, _b: replies.get(n)))
    code, env = probe_json(capsys, *PAID)
    assert code == 3 and env.completion.reason == STOP_ACCOUNT
    assert env.run.spend is not None and env.run.spend["unresolved"] != "0"


def test_a_402_on_the_first_post_exits_2_without_a_result(
    wire: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    wire(Net(ONE, chat_reply=lambda _n, _b: HttpResponse(402, {"error": {"code": 402}})))
    code, out, err = run(capsys, "probe", MODEL, *PAID, "--json", "-")
    assert (code, out) == (2, "") and STOP_ACCOUNT in err
