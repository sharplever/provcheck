from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pytest

from provcheck import api, cli
from provcheck.core.model import CallRecord, Verdict
from provcheck.envelope import (
    MIXED_THINK_TAGS,
    NOTICE,
    CheckEnvelope,
    ProbeEnvelope,
    SelectEnvelope,
    read_envelope,
)
from provcheck.errors import InputError
from provcheck.exitcodes import exit_code
from provcheck.select import MEANING, NEEDS, select
from provcheck.verdict import cp_upper
from tests.fixtures.csvlog import write_csv
from tests.fixtures.probenet import MISSING, MODEL, TIMEOUT, Net, catalogue, ep, probe
from tests.fixtures.synth import make_calls

pytestmark = pytest.mark.below_paid_boundary

FORBIDDEN = re.compile(r"clean|compliant", re.IGNORECASE)


def ok_calls(n: int, *, seed: int = 0, endpoint: str = "acme/fp8", **over: Any) -> list[CallRecord]:
    """Calls where all three checks apply and are honoured."""
    base: dict[str, Any] = dict(response_format="json_mode", content='{"city": "Paris"}')
    base.update(over)
    return make_calls(n, rate=0.0, severe_share=0.0, seed=seed, endpoint=endpoint, **base)


def with_violations(calls: list[CallRecord], k: int, *, severe: bool = False) -> list[CallRecord]:
    tokens = 60 if severe else 40
    return [
        c.model_copy(update={"reasoning_tokens": tokens}) if i < k else c
        for i, c in enumerate(calls)
    ]


def checked(tmp_path: Path, calls: list[CallRecord], name: str) -> CheckEnvelope:
    return api.check([write_csv(tmp_path / f"{name}.csv", calls)])


def saved(tmp_path: Path, env: CheckEnvelope | ProbeEnvelope | SelectEnvelope, name: str) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(env.model_dump_json(), encoding="utf-8")
    return path


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def names(ranks: list[Any]) -> list[str]:
    return [r.endpoint_key for r in ranks]


# --- the worked example --------------------------------------------------------


def worked_example() -> list[CallRecord]:
    """One shape, five endpoints: two zero-violation (12 and 8 calls), one with a single
    non-severe violation, one without usable evidence (3 calls), one flagged."""
    return (
        ok_calls(8, seed=1, endpoint="acme/fp8")
        + ok_calls(12, seed=2, endpoint="bravo/int4")
        + with_violations(ok_calls(8, seed=3, endpoint="acme/int4"), 1)
        + ok_calls(3, seed=4, endpoint="cirrus/x")
        + with_violations(ok_calls(8, seed=5, endpoint="delta/y"), 2)
    )


def test_worked_example(tmp_path: Path) -> None:
    env = select([checked(tmp_path, worked_example(), "w")], needs=["reasoning-off"])
    assert env.command == "select"
    assert env.notice == NOTICE
    [group] = env.payload.groups
    assert names(group.ranked) == ["bravo/int4", "acme/fp8"]  # 0/12 bound below 0/8 bound
    assert names(group.below) == ["acme/int4"]
    assert names(group.insufficient) == ["cirrus/x"]  # without usable evidence: never ranked
    assert names(group.excluded) == ["delta/y"]
    first = group.ranked[0]
    assert first.per_need == {"reasoning-off": Verdict.no_violation_observed}
    assert first.worst_upper == pytest.approx(cp_upper(0, 12))
    assert first.price is None
    assert first.flags_elsewhere == []
    assert group.insufficient[0].per_need == {"reasoning-off": Verdict.insufficient_evidence}
    assert group.excluded[0].per_need == {"reasoning-off": Verdict.flagged}
    assert env.payload.meaning == MEANING
    assert exit_code(env) == 0


def test_meaning_sentence() -> None:
    assert MEANING == (
        "ordered by the worst-case violation rate the evidence allows, then by price"
        " — not by quality"
    )
    assert NEEDS == {
        "reasoning-off": "reasoning_off",
        "max-tokens": "max_tokens",
        "json": "structured_output",
    }


def test_worst_upper_is_the_largest_across_needs(tmp_path: Path) -> None:
    # 4 of 12 answers blank: max_tokens measures 12 calls, the other two checks fewer.
    calls = ok_calls(12, seed=1)
    calls = [c.model_copy(update={"content": " "}) if i < 4 else c for i, c in enumerate(calls)]
    env = select([checked(tmp_path, calls, "u")], needs=["reasoning-off", "max-tokens", "json"])
    keys = [k for k in env_keys(tmp_path, calls) if not k.is_pooled]
    n = {k.check: k.n_measurable for k in keys}
    assert n["max_tokens"] == 12 and n["structured_output"] < 12
    [rank] = env.payload.groups[0].ranked
    smallest_n = min(n.values())
    assert rank.worst_upper == pytest.approx(cp_upper(0, smallest_n))
    assert set(rank.per_need) == {"reasoning-off", "max-tokens", "json"}


def env_keys(tmp_path: Path, calls: list[CallRecord]) -> list[Any]:
    return list(checked(tmp_path, calls, "keys").payload.keys)


# --- eligibility --------------------------------------------------------------------------


def test_need_without_applicable_calls_is_insufficient(tmp_path: Path) -> None:
    # Response_format none -> structured_output has no applicable call.
    calls = ok_calls(10, response_format="none", content="Paris.")
    env = select([checked(tmp_path, calls, "n")], needs=["reasoning-off", "json"])
    [group] = env.payload.groups
    assert group.ranked == [] and group.below == []
    assert names(group.insufficient) == ["acme/fp8"]
    assert group.insufficient[0].per_need["json"] is Verdict.insufficient_evidence
    assert exit_code(env) == 3


def test_endpoint_absent_from_a_shape_is_insufficient_there(tmp_path: Path) -> None:
    calls = ok_calls(8, seed=1) + ok_calls(8, seed=2, endpoint="bravo/int4", max_tokens=2000)
    env = select([checked(tmp_path, calls, "a")], needs=["reasoning-off"])
    assert len(env.payload.groups) == 2
    for group in env.payload.groups:
        assert len(group.ranked) == 1
        assert len(group.insufficient) == 1
        assert group.insufficient[0].endpoint_key != group.ranked[0].endpoint_key


def test_flag_in_another_shape_excludes_the_endpoint(tmp_path: Path) -> None:
    calls = ok_calls(8, seed=1) + with_violations(ok_calls(8, seed=2, max_tokens=2000), 2)
    env = select([checked(tmp_path, calls, "f")], needs=["reasoning-off"])
    groups = {g.shape_hash: g for g in env.payload.groups}
    assert len(groups) == 2
    honoured_shape = next(c.shape_hash for c in checked(tmp_path, calls[:8], "h").payload.calls)
    other = next(h for h in groups if h != honoured_shape)
    here = groups[honoured_shape]
    assert here.ranked == []
    [rank] = here.excluded
    assert rank.per_need == {"reasoning-off": Verdict.no_violation_observed}
    assert rank.flags_elsewhere == [f"reasoning-off in shape {other}"]  # need names
    assert names(groups[other].excluded) == ["acme/fp8"]
    assert exit_code(env) == 3


def test_flag_on_another_check_in_the_same_shape_excludes(tmp_path: Path) -> None:
    # Two invalid JSON answers flag structured_output; reasoning-off alone is needed.
    calls = ok_calls(8, seed=1)
    calls = [
        c.model_copy(update={"content": "not json"}) if i < 2 else c for i, c in enumerate(calls)
    ]
    env = select([checked(tmp_path, calls, "j")], needs=["reasoning-off"])
    [group] = env.payload.groups
    [rank] = group.excluded
    assert rank.flags_elsewhere == [f"json in shape {group.shape_hash}"]


def test_ignore_other_flags_lifts_only_the_other_flags(tmp_path: Path) -> None:
    calls = ok_calls(8, seed=1) + with_violations(ok_calls(8, seed=2, max_tokens=2000), 2)
    env = select([checked(tmp_path, calls, "i")], needs=["reasoning-off"], ignore_other_flags=True)
    ranked = [g for g in env.payload.groups if g.ranked]
    excluded = [g for g in env.payload.groups if g.excluded]
    assert len(ranked) == 1 and len(excluded) == 1  # a needed key flagged here stays excluded
    assert len(ranked[0].ranked[0].flags_elsewhere) == 1  # listed either way
    assert exit_code(env) == 0


def test_pooled_keys_play_no_part(tmp_path: Path) -> None:
    # One non-severe violation in each of two shapes: the pooled key is flagged, no shape is.
    calls = with_violations(ok_calls(8, seed=1), 1) + with_violations(
        ok_calls(8, seed=2, max_tokens=2000), 1
    )
    env = select([checked(tmp_path, calls, "p")], needs=["reasoning-off"])
    for group in env.payload.groups:
        assert group.excluded == []
        [rank] = group.below
        assert rank.flags_elsewhere == []


def test_top_applies_per_shape_group(tmp_path: Path) -> None:
    calls = (
        ok_calls(8, seed=1)
        + ok_calls(12, seed=2, endpoint="bravo/int4")
        + ok_calls(9, seed=3, endpoint="cirrus/x", max_tokens=2000)
        + ok_calls(10, seed=4, endpoint="delta/y", max_tokens=2000)
    )
    env = select([checked(tmp_path, calls, "t")], needs=["reasoning-off"], top=1)
    assert sorted(n for g in env.payload.groups for n in names(g.ranked)) == [
        "bravo/int4",
        "delta/y",
    ]


def test_ties_order_by_endpoint_key(tmp_path: Path) -> None:
    calls = ok_calls(8, seed=1, endpoint="cirrus/x") + ok_calls(8, seed=2, endpoint="bravo/int4")
    env = select([checked(tmp_path, calls, "o")], needs=["reasoning-off"])
    assert names(env.payload.groups[0].ranked) == ["bravo/int4", "cirrus/x"]


# --- inputs -------------------------------------------------------------------------------


def test_same_result_twice_counted_once(tmp_path: Path) -> None:
    env = checked(tmp_path, worked_example(), "w")
    once = select([env], needs=["reasoning-off"])
    twice = select([env, read_envelope(saved(tmp_path, env, "copy"))], needs=["reasoning-off"])
    assert twice.payload == once.payload


def test_disjoint_results_are_pooled_from_their_calls(tmp_path: Path) -> None:
    # 1 non-severe violation in each result: pooled from the calls the key is flagged.
    a = checked(tmp_path, with_violations(ok_calls(8, seed=1), 1), "a")
    b = checked(tmp_path, with_violations(ok_calls(8, seed=2), 1), "b")
    env = select([a, b], needs=["reasoning-off"])
    [rank] = env.payload.groups[0].excluded
    assert rank.per_need == {"reasoning-off": Verdict.flagged}


def test_overlap_refused_without_merge(tmp_path: Path) -> None:
    shared = ok_calls(1, seed=9)
    a = checked(tmp_path, ok_calls(8, seed=1) + shared, "a")
    b = checked(tmp_path, ok_calls(8, seed=2) + shared, "b")
    with pytest.raises(InputError, match="--merge"):
        select([a, b], needs=["reasoning-off"])


@pytest.mark.parametrize("severe", [False, True])
def test_merge_counts_a_shared_call_once(tmp_path: Path, severe: bool) -> None:
    shared = with_violations(ok_calls(1, seed=9), 1, severe=severe)
    a = checked(tmp_path, ok_calls(8, seed=1) + shared, "a")
    b = checked(tmp_path, ok_calls(8, seed=2) + shared, "b")
    env = select([a, b], needs=["reasoning-off"], merge=True)
    group = env.payload.groups[0]
    [rank] = group.excluded if severe else group.below  # summed, 2 non-severe would flag
    assert rank.worst_upper == pytest.approx(cp_upper(1, 17))
    assert env.run.args["merge"] == "true"


def test_merge_refuses_conflicting_evidence(tmp_path: Path) -> None:
    a = checked(tmp_path, ok_calls(8, seed=1) + ok_calls(1, seed=9), "a")
    b = checked(tmp_path, ok_calls(8, seed=2) + with_violations(ok_calls(1, seed=9), 1), "b")
    with pytest.raises(InputError, match="differ"):
        select([a, b], needs=["reasoning-off"], merge=True)


def test_same_result_id_with_different_contents_refused(tmp_path: Path) -> None:
    a = checked(tmp_path, ok_calls(8, seed=1), "a")
    b = checked(tmp_path, ok_calls(8, seed=2), "b").model_copy(update={"result_id": a.result_id})
    with pytest.raises(InputError, match="result id"):
        select([a, b], needs=["reasoning-off"])


def test_select_conflicting_run_shapes_refused_both_orders(tmp_path: Path) -> None:
    a = checked(tmp_path, ok_calls(8, seed=1), "a")
    b = a.model_copy(update={"run": a.run.model_copy(update={"shapes": {"0" * 16: "other"}})})
    assert a.run.shapes != b.run.shapes and a.payload == b.payload
    for order in ([a, b], [b, a]):
        with pytest.raises(InputError, match="result id"):
            select(order, needs=["reasoning-off"])


def test_mixed_models_refused(tmp_path: Path) -> None:
    calls = ok_calls(8, seed=1) + ok_calls(8, seed=2, model="bravo/m2")
    with pytest.raises(InputError, match="model"):
        select([checked(tmp_path, calls, "m")], needs=["reasoning-off"])
    a = checked(tmp_path, ok_calls(8, seed=1), "a")
    b = checked(tmp_path, ok_calls(8, seed=2, model="bravo/m2"), "b")
    with pytest.raises(InputError, match="model"):
        select([a, b], needs=["reasoning-off"])


def _with_thresholds(env: CheckEnvelope, **changes: float) -> CheckEnvelope:
    run = env.run.model_copy(update={"thresholds": {**env.run.thresholds, **changes}})
    return env.model_copy(update={"run": run})


def test_mixed_thresholds_refused(tmp_path: Path) -> None:
    a = checked(tmp_path, ok_calls(8, seed=1), "a")
    b = _with_thresholds(checked(tmp_path, ok_calls(8, seed=2), "b"), n_min=10)
    with pytest.raises(InputError, match="thresholds"):
        select([a, b], needs=["reasoning-off"])


def test_thresholds_other_than_this_tools_refused(tmp_path: Path) -> None:
    a = _with_thresholds(checked(tmp_path, ok_calls(8, seed=1), "a"), n_min=10)
    with pytest.raises(InputError, match="thresholds"):
        select([a], needs=["reasoning-off"])


def test_only_check_results_accepted(tmp_path: Path) -> None:
    env = select([checked(tmp_path, ok_calls(8), "a")], needs=["reasoning-off"])
    back = read_envelope(saved(tmp_path, env, "sel"))
    assert isinstance(back, SelectEnvelope) and back == env
    with pytest.raises(InputError, match="check"):
        select([back], needs=["reasoning-off"])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(needs=[]), "need"),
        (dict(needs=["fast"]), "need"),
        (dict(needs=["reasoning-off"], top=0), "top"),
    ],
)
def test_bad_arguments_refused(tmp_path: Path, kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(InputError, match=match):
        select([checked(tmp_path, ok_calls(8), "a")], **kwargs)


def test_no_results_refused() -> None:
    with pytest.raises(InputError):
        select([], needs=["reasoning-off"])


def test_api_select_reads_paths(tmp_path: Path) -> None:
    path = saved(tmp_path, checked(tmp_path, worked_example(), "w"), "w")
    env = api.select([path], needs=["reasoning-off"])
    assert names(env.payload.groups[0].ranked) == ["bravo/int4", "acme/fp8"]


# --- CLI ----------------------------------------------------------------------------------


def test_cli_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = saved(tmp_path, checked(tmp_path, worked_example(), "w"), "w")
    code, out, err = run(capsys, "select", path, "--need", "reasoning-off")
    assert code == 0, err
    assert err == ""
    assert "ordered by the worst-case violation rate the evidence allows, then by price" in out
    assert "not by quality" in out
    for word in ("ranked", "below", "insufficient", "excluded"):
        assert word in out
    lines = out.splitlines()
    assert lines.index(next(x for x in lines if "bravo/int4" in x)) < lines.index(
        next(x for x in lines if "acme/fp8" in x)
    )
    assert any("delta/y" in x and "flagged" in x for x in lines)
    assert not FORBIDDEN.search(out + err)
    assert out.isascii()


def test_cli_text_shows_flags_elsewhere(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calls = ok_calls(8, seed=1) + with_violations(ok_calls(8, seed=2, max_tokens=2000), 2)
    path = saved(tmp_path, checked(tmp_path, calls, "f"), "f")
    code, out, _ = run(capsys, "select", path, "--need", "reasoning-off", "--ignore-other-flags")
    assert code == 0
    assert "flagged elsewhere: reasoning-off in shape" in out
    assert not FORBIDDEN.search(out)


def test_cli_nothing_eligible_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = saved(tmp_path, checked(tmp_path, ok_calls(3), "s"), "s")
    code, out, _ = run(capsys, "select", path, "--need", "reasoning-off,json")
    assert code == 3
    assert "insufficient" in out
    assert not FORBIDDEN.search(out)


def test_cli_findings_never_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calls = with_violations(ok_calls(8), 2) + ok_calls(8, seed=1, endpoint="bravo/int4")
    path = saved(tmp_path, checked(tmp_path, calls, "x"), "x")
    assert run(capsys, "select", path, "--need", "reasoning-off")[0] == 0
    path = saved(tmp_path, checked(tmp_path, with_violations(ok_calls(8), 2), "y"), "y")
    assert run(capsys, "select", path, "--need", "reasoning-off")[0] == 3


def test_cli_merge_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shared = ok_calls(1, seed=9)
    a = saved(tmp_path, checked(tmp_path, ok_calls(8, seed=1) + shared, "a"), "a")
    b = saved(tmp_path, checked(tmp_path, ok_calls(8, seed=2) + shared, "b"), "b")
    code, out, err = run(capsys, "select", a, b, "--need", "reasoning-off")
    assert code == 2 and out == ""
    assert "--merge" in err
    code, out, _ = run(capsys, "select", a, b, "--need", "reasoning-off", "--merge")
    assert code == 0
    assert "merged" in out and "each call id counted once" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["--need", "SECRET-NEED"],
        ["--need", "reasoning-off", "--top", "0"],
        ["--need", "reasoning-off", "--top", "SECRET"],
        [],
    ],
)
def test_cli_bad_arguments_exit_2_without_echo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    path = saved(tmp_path, checked(tmp_path, ok_calls(8), "a"), "a")
    code, out, err = run(capsys, "select", path, *argv)
    assert code == 2
    assert out == ""
    assert "SECRET" not in err and str(tmp_path) not in err


def test_cli_check_result_required(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_csv(tmp_path / "log.csv", ok_calls(8))
    code, out, err = run(capsys, "select", log, "--need", "reasoning-off")
    assert code == 2 and out == ""
    assert str(tmp_path) not in err


def test_cli_json_dash(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = saved(tmp_path, checked(tmp_path, worked_example(), "w"), "w")
    code, out, _ = run(
        capsys, "select", path, "--need", "json,reasoning-off", "--top", "1", "--json", "-"
    )
    assert code == 0
    data = json.loads(out)
    assert data["command"] == "select"
    assert data["run"]["args"] == {
        "command": "select",
        "need": "reasoning-off,json",
        "top": "1",
        "merge": "false",
        "ignore_other_flags": "false",
        "think_tags": "on",
        "json": "stdout",
    }
    assert str(tmp_path) not in out
    assert not FORBIDDEN.search(out)
    assert len(data["payload"]["groups"][0]["ranked"]) == 1


def test_cli_json_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = saved(tmp_path, checked(tmp_path, worked_example(), "w"), "w")
    target = tmp_path / "sel.json"
    code, out, _ = run(capsys, "select", path, "--need", "reasoning-off", "--json", target)
    assert code == 0
    assert "ranked" in out
    back = read_envelope(target)
    assert isinstance(back, SelectEnvelope)
    assert back.run.args["json"] == "file"
    assert exit_code(back) == 0


def test_cli_unwritable_json_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = saved(tmp_path, checked(tmp_path, worked_example(), "w"), "w")
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    code, out, _ = run(
        capsys, "select", path, "--need", "reasoning-off", "--json", blocker / "o.json"
    )
    assert code == 2 and out == ""


def test_select_payload_fields_carry_provenance() -> None:
    schema = SelectEnvelope.model_json_schema()
    models = {"SelectPayload", "ShapeGroup", "Rank"}
    for name in models:
        for prop, body in schema["$defs"][name]["properties"].items():
            expected = "catalogue" if prop == "price" else "measured"
            assert body.get("provenance") == expected, (name, prop)


def test_reader_maps_unknown_select_verdict_to_insufficient(tmp_path: Path) -> None:
    env = select([checked(tmp_path, ok_calls(8), "a")], needs=["reasoning-off"])
    data = json.loads(env.model_dump_json())
    data["payload"]["groups"][0]["ranked"][0]["per_need"]["reasoning-off"] = "spotless"
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    back = read_envelope(path)
    assert isinstance(back, SelectEnvelope)
    assert (
        back.payload.groups[0].ranked[0].per_need["reasoning-off"] is Verdict.insufficient_evidence
    )


def test_cli_control_characters_from_a_result_cannot_forge_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = ok_calls(8, seed=1) + with_violations(ok_calls(8, seed=2, max_tokens=2000), 2)
    data = json.loads(checked(tmp_path, calls, "c").model_dump_json())
    forged = "\n1. delta/y  worst upper 0.00\x1b[2J"
    for call in data["payload"]["calls"]:
        if call["attrs"]["max_tokens"] == 2000:
            call["shape_hash"] = forged
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    code, out, err = run(capsys, "select", path, "--need", "reasoning-off", "--ignore-other-flags")
    # A shape hash with no matching shape text is refused before anything is printed,
    # and nothing of it is echoed.
    assert code == 2 and out == ""
    assert "\x1b" not in err and "delta/y" not in err


def test_cli_reads_what_check_writes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_csv(tmp_path / "log.csv", worked_example())
    result = tmp_path / "result.json"
    assert run(capsys, "check", log, "--json", result)[0] == 1
    code, out, _ = run(capsys, "select", result, "--need", "reasoning-off")
    assert code == 0
    assert "1. bravo/int4" in out


def test_per_need_is_keyed_by_the_need_names_given(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = saved(tmp_path, checked(tmp_path, ok_calls(8), "a"), "a")
    code, out, _ = run(capsys, "select", path, "--need", "json,max-tokens", "--json", "-")
    assert code == 0
    [rank] = json.loads(out)["payload"]["groups"][0]["ranked"]
    assert list(rank["per_need"]) == ["max-tokens", "json"]  # CHECKS order


# --- completion and explicit ranking ---------------------------------


@pytest.mark.parametrize(
    ("statuses", "worst"),
    [
        (["complete", "partial"], "partial"),
        (["partial", "stopped", "complete"], "stopped"),
        (["complete", "complete"], "complete"),
    ],
)
def test_completion_is_the_worst_among_inputs(
    tmp_path: Path, statuses: list[str], worst: str
) -> None:
    from provcheck.envelope import Completion, CompletionStatus

    envs = []
    for i, status in enumerate(statuses):
        env = checked(tmp_path, ok_calls(8, seed=i + 1), f"c{i}")
        envs.append(
            env.model_copy(
                update={
                    "completion": Completion(
                        status=CompletionStatus(status),
                        reason=None if status == "complete" else "CANARY reason from a file",
                    )
                }
            )
        )
    out = select(envs, needs=["reasoning-off"])
    assert out.completion.status.value == worst
    if worst == "complete":
        assert out.completion.reason is None
    else:
        assert out.completion.reason is not None and "CANARY" not in out.completion.reason
        # Incomplete evidence exits 3 even when something is ranked.
        assert out.payload.groups[0].ranked
        assert exit_code(out) == 3


def test_an_endpoint_without_any_needed_verdict_is_never_ranked() -> None:
    from provcheck.select import _group

    group = _group("abc", ["acme/fp8"], [], {}, {}, {}, top=None, ignore_other_flags=False)
    assert group.ranked == []
    assert names(group.insufficient) == ["acme/fp8"]


# --- think-tag judgement bases and the rule version -------------------------------------

MIXED = "the results mix think-tag judgement bases"


def test_mixed_opt_out_refused_by_select_merged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    on = checked(tmp_path, ok_calls(8), "on")
    off_path = write_csv(tmp_path / "off.csv", ok_calls(8, seed=1, endpoint="bravo/int4"))
    off = api.check([off_path], think_tags=False)
    with pytest.raises(InputError, match=MIXED):
        select([on, off], needs=["reasoning-off"])
    assert select([off], needs=["reasoning-off"]).payload.groups
    # The same log judged on both bases, merged: the bases are refused, before the calls are
    # compared (which would report a conflict instead).
    same_off = api.check([write_csv(tmp_path / "on.csv", ok_calls(8))], think_tags=False)
    with pytest.raises(InputError, match=MIXED):
        select([on, same_off], needs=["reasoning-off"], merge=True)
    code, out, err = run(
        capsys, "select", saved(tmp_path, on, "a"), saved(tmp_path, off, "b"), "--need", "json"
    )
    assert code == 2 and out == "" and MIXED in err


def test_a_result_without_calls_takes_no_part_in_the_basis(tmp_path: Path) -> None:
    on = checked(tmp_path, ok_calls(8), "on")
    empty = api.check([write_csv(tmp_path / "empty.csv", [])], think_tags=False)
    assert empty.payload.calls == []
    assert select([on, empty], needs=["reasoning-off"]).payload.groups


VECTORS = Path(__file__).parent / "vectors" / "envelope-1.0.0"


def test_rules_version_1_result_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from provcheck.envelope import EARLIER_RULE, RULES_VERSION, THRESHOLDS

    assert RULES_VERSION == 2 and THRESHOLDS["rules_version"] == RULES_VERSION
    for name in ("check", "select", "report"):
        assert read_envelope(VECTORS / f"{name}.json").command == name  # each still parses
    plan1 = read_envelope(VECTORS / "check.json")
    assert isinstance(plan1, CheckEnvelope)
    fresh = checked(tmp_path, ok_calls(8), "fresh")
    for inputs in ([plan1], [fresh, plan1], [plan1, fresh]):
        # The rule version is checked before thresholds are compared.
        with pytest.raises(InputError) as info:
            select(inputs, needs=["reasoning-off"])
        assert str(info.value) == EARLIER_RULE
    code, out, err = run(capsys, "select", VECTORS / "check.json", "--need", "reasoning-off")
    assert code == 2 and out == "" and EARLIER_RULE in err


def test_a_later_rule_version_is_refused_as_other_thresholds(tmp_path: Path) -> None:
    env = checked(tmp_path, ok_calls(8), "later")
    later = env.model_copy(
        update={
            "run": env.run.model_copy(
                update={"thresholds": {**env.run.thresholds, "rules_version": 3}}
            )
        }
    )
    with pytest.raises(InputError, match="thresholds other than this tool's"):
        select([later], needs=["reasoning-off"])


@pytest.mark.parametrize("value", ["zz_new_basis", 1, None])
def test_an_unknown_think_tag_basis_is_refused(tmp_path: Path, value: Any) -> None:
    env = checked(tmp_path, ok_calls(8), "basis")
    calls = [
        c.model_copy(update={"attrs": {**c.attrs, "think_tags": value}}) for c in env.payload.calls
    ]
    forged = env.model_copy(update={"payload": env.payload.model_copy(update={"calls": calls})})
    with pytest.raises(InputError, match="unknown think-tag judgement basis") as info:
        select([forged], needs=["reasoning-off"])
    assert "zz_new_basis" not in str(info.value)


# --- run and call bases must agree -----------------------------------------


def _with_run_args(env: CheckEnvelope, args: dict[str, str]) -> CheckEnvelope:
    return env.model_copy(update={"run": env.run.model_copy(update={"args": args})})


def test_a_run_basis_that_disagrees_with_its_calls_is_refused(tmp_path: Path) -> None:
    from provcheck.envelope import BASIS_DISAGREES

    on = checked(tmp_path, ok_calls(8), "on")
    off = api.check([write_csv(tmp_path / "off.csv", ok_calls(8, seed=1))], think_tags=False)
    claims_off = _with_run_args(on, {**on.run.args, "think_tags": "off"})
    claims_on = _with_run_args(off, {**off.run.args, "think_tags": "on"})
    for forged in (claims_off, claims_on):
        with pytest.raises(InputError) as info:
            select([forged], needs=["reasoning-off"])
        assert str(info.value) == BASIS_DISAGREES


@pytest.mark.parametrize("value", [None, "zz_new_basis", ""])
def test_a_run_without_a_known_basis_is_refused(tmp_path: Path, value: str | None) -> None:
    from provcheck.envelope import BASIS_NOT_RECORDED

    env = checked(tmp_path, ok_calls(8), "nobasis")
    args = {k: v for k, v in env.run.args.items() if k != "think_tags"}
    if value is not None:
        args["think_tags"] = value
    empty = api.check([write_csv(tmp_path / "empty.csv", [])])
    for base in (env, empty):  # a result without calls must record its basis too
        forged = _with_run_args(base, {**args, "command": "check"})
        with pytest.raises(InputError) as info:
            select([forged], needs=["reasoning-off"])
        assert str(info.value) == BASIS_NOT_RECORDED
        assert "zz_new_basis" not in str(info.value)


# --- the measurable share gates the ranking -------------------

INLINE_THINK = "<think>brief plan</think>The answer is 4."  # ambiguous: unmeasurable


def share_calls(endpoint: str, n_plain: int, n_inline: int, seed: int) -> list[CallRecord]:
    plain = make_calls(n_plain, rate=0.0, severe_share=0.0, seed=seed, endpoint=endpoint)
    inline = make_calls(
        n_inline, rate=0.0, severe_share=0.0, seed=seed + 1, endpoint=endpoint, content=INLINE_THINK
    )
    return plain + inline


def test_mostly_unmeasurable_unit_is_never_ranked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = checked(tmp_path, share_calls("acme/fp8", 8, 90, seed=10), "f1")
    out = select([env], needs=["reasoning-off"])
    [group] = out.payload.groups
    assert group.ranked == [] and names(group.insufficient) == ["acme/fp8"]
    [rank] = group.insufficient
    assert rank.not_rankable == "most calls unmeasurable: reasoning-off"
    assert rank.not_rankable_code == "mostly_unmeasurable"
    assert rank.counts["reasoning-off"].measurable_share == pytest.approx(8 / 98)
    assert exit_code(out) == 3
    path = saved(tmp_path, env, "f1")
    code, text, _ = run(capsys, "select", path, "--need", "reasoning-off")
    assert code == 3
    assert "(not rankable: most calls unmeasurable: reasoning-off)" in text
    code, raw, _ = run(capsys, "select", path, "--need", "reasoning-off", "--json", "-")
    assert code == 3
    [jrank] = json.loads(raw)["payload"]["groups"][0]["insufficient"]
    assert jrank["not_rankable"] == "most calls unmeasurable: reasoning-off"


def test_half_measurable_unit_is_ranked_beside_a_short_one(tmp_path: Path) -> None:
    calls = share_calls("acme/fp8", 8, 8, seed=20) + share_calls("bravo/int4", 8, 9, seed=30)
    out = select([checked(tmp_path, calls, "f1b")], needs=["reasoning-off"])
    [group] = out.payload.groups
    assert names(group.ranked) == ["acme/fp8"]  # exactly half: ranked
    assert names(group.insufficient) == ["bravo/int4"]
    assert group.insufficient[0].not_rankable == "most calls unmeasurable: reasoning-off"
    assert exit_code(out) == 0


def test_identity_reason_wins_over_the_share(tmp_path: Path) -> None:
    calls = [
        c.model_copy(update={"endpoint": None, "provider": None})
        for c in share_calls("acme/fp8", 8, 90, seed=40)
    ]
    out = select([checked(tmp_path, calls, "f1c")], needs=["reasoning-off"])
    [rank] = out.payload.groups[0].insufficient
    assert rank.not_rankable == "no endpoint identified"
    assert rank.not_rankable_code == "no_endpoint"
    assert exit_code(out) == 3


def test_not_rankable_codes(tmp_path: Path) -> None:
    calls = ok_calls(8, seed=50, endpoint="acme/fp8") + [
        c.model_copy(update={"endpoint": None}) for c in ok_calls(8, seed=51, provider="bravo")
    ]
    out = select([checked(tmp_path, calls, "codes")], needs=["reasoning-off"])
    [group] = out.payload.groups
    assert [r.not_rankable_code for r in group.ranked] == [None]
    [rank] = group.insufficient
    assert (rank.not_rankable, rank.not_rankable_code) == (
        "variant not distinguishable",
        "not_distinguishable",
    )


# --- probe results -------------------------------------------------------------------

PUBLIC_LABEL = "public probe: special-casing possible"


def priced(**completion: str) -> dict[str, Any]:
    return catalogue(
        *(
            ep(tag, tag.split("/")[0], pricing={"prompt": "0.000001", "completion": price})
            for tag, price in completion.items()
        )
    )


def two_priced(acme: str, bravo: str, *, prefix: str = "") -> Any:
    body = catalogue(
        ep("acme/fp8", "acme", pricing={"prompt": "0.000001", "completion": acme}),
        ep("bravo/bf16", "bravo", pricing={"prompt": "0.000001", "completion": bravo}),
    )
    return probe(Net(body, prefix=prefix))


def test_select_ranks_probe_results_by_upper_then_price(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = two_priced("0.000004", "0.000002")
    out = select([env], needs=["reasoning-off"])
    [group] = out.payload.groups
    assert names(group.ranked) == ["bravo/bf16", "acme/fp8"]  # equal uppers: cheaper first
    assert [r.price for r in group.ranked] == [pytest.approx(2.0), pytest.approx(4.0)]
    assert out.payload.labels == [PUBLIC_LABEL]
    assert out.payload.meaning == MEANING
    assert out.run.args["think_tags"] == "on"
    assert exit_code(out) == 0
    path = saved(tmp_path, env, "probe")
    code, text, _ = run(capsys, "select", path, "--need", "reasoning-off")
    assert code == 0
    assert "price $2.00/M" in text and PUBLIC_LABEL in text
    assert "then by price -- not by quality" in text
    assert "think tags" not in text


def test_a_lower_upper_beats_a_lower_price(tmp_path: Path) -> None:
    body = catalogue(
        ep("acme/fp8", "acme", pricing={"prompt": "0.000001", "completion": "0.000009"}),
        ep("bravo/bf16", "bravo", pricing={"prompt": "0.000001", "completion": "0.000001"}),
    )

    # acme gets 16 calls (a lower upper bound), bravo 8: the dearer acme ranks first.
    env_a = probe(Net(body, prefix="a"), calls=16, endpoints=["acme/fp8"])
    env_b = probe(Net(body, prefix="b"), calls=8, endpoints=["bravo/bf16"])
    out = select([env_a, env_b], needs=["reasoning-off"])
    assert names(out.payload.groups[0].ranked) == ["acme/fp8", "bravo/bf16"]


def test_price_is_the_highest_when_inputs_disagree() -> None:
    a = two_priced("0.000004", "0.000002", prefix="a")
    b = two_priced("0.000003", "0.000005", prefix="b")
    out = select([a, b], needs=["reasoning-off"])
    prices = {r.endpoint_key: r.price for r in out.payload.groups[0].ranked}
    assert prices == {"acme/fp8": pytest.approx(4.0), "bravo/bf16": pytest.approx(5.0)}
    assert names(out.payload.groups[0].ranked) == ["acme/fp8", "bravo/bf16"]


@pytest.mark.parametrize("bad", ["unusable", None, "-1", "NaN", "1e400", "0x10", ""])
def test_an_unknown_price_ranks_last(bad: str | None) -> None:
    env = two_priced("0.000004", "0.000002")
    facts = [
        f.model_copy(update={"price_completion": bad}) if f.tag == "bravo/bf16" else f
        for f in env.payload.endpoints
    ]
    env = env.model_copy(update={"payload": env.payload.model_copy(update={"endpoints": facts})})
    out = select([env], needs=["reasoning-off"])
    ranked = out.payload.groups[0].ranked
    assert names(ranked) == ["acme/fp8", "bravo/bf16"]
    assert ranked[1].price is None


def test_select_over_a_check_and_a_probe(tmp_path: Path) -> None:
    probe_env = two_priced("0.000004", "0.000002")
    check_env = checked(tmp_path, ok_calls(8, seed=60, endpoint="cirrus/x", model=MODEL), "c")
    out = select([check_env, probe_env], needs=["reasoning-off"])
    every = [r for g in out.payload.groups for r in [*g.ranked, *g.insufficient]]
    assert {r.endpoint_key: r.price for r in every if r.endpoint_key == "cirrus/x"} == {
        "cirrus/x": None
    }
    assert out.payload.labels == [PUBLIC_LABEL]


def test_a_dry_run_only_select(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = probe(Net(priced(**{"acme/fp8": "0.000004"})), dry_run=True, cap=None)
    out = select([env], needs=["reasoning-off"])
    assert out.payload.groups == [] and out.payload.model is None
    assert out.payload.labels == [PUBLIC_LABEL]
    assert exit_code(out) == 3
    code, text, _ = run(capsys, "select", saved(tmp_path, env, "dry"), "--need", "json")
    assert code == 3 and "no endpoint is eligible" in text


def _literal_shape(tmp_path: Path) -> Path:
    path = tmp_path / "literal.json"
    path.write_text(
        json.dumps({"tasks": ["Answer in tags."], "literal_think_tags_requested": True}),
        encoding="utf-8",
    )
    return path


def test_a_literal_tag_probe_beside_a_plain_one_is_refused(tmp_path: Path) -> None:
    body = priced(**{"acme/fp8": "0.000004"})
    literal = probe(Net(body, prefix="l"), shape=str(_literal_shape(tmp_path)))
    plain = probe(Net(body, prefix="p"))
    assert literal.run.args["think_tags"] == "off" and plain.run.args["think_tags"] == "on"
    for inputs in ([literal, plain], [plain, literal]):
        with pytest.raises(InputError, match=MIXED_THINK_TAGS):
            select(inputs, needs=["reasoning-off"])


def test_select_states_an_unjudged_basis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    literal = probe(Net(priced(**{"acme/fp8": "0.000004"})), shape=str(_literal_shape(tmp_path)))
    out = select([literal], needs=["reasoning-off"])
    assert out.run.args["think_tags"] == "off"
    assert out.payload.labels == ["custom probe"]
    code, text, _ = run(
        capsys, "select", saved(tmp_path, literal, "lit"), "--need", "reasoning-off"
    )
    assert "think tags were not judged" in text
    assert code == exit_code(out) == 0
    assert names(out.payload.groups[0].ranked) == ["acme/fp8"]


def test_select_basis_of_check_results(tmp_path: Path) -> None:
    out = select([checked(tmp_path, ok_calls(8), "plain")], needs=["reasoning-off"])
    assert out.run.args["think_tags"] == "on"
    opted = api.check([write_csv(tmp_path / "o.csv", ok_calls(8))], think_tags=False)
    assert select([opted], needs=["reasoning-off"]).run.args["think_tags"] == "off"
    empty = api.check([write_csv(tmp_path / "e.csv", [])], think_tags=False)
    assert select([empty], needs=["reasoning-off"]).run.args["think_tags"] == "off"


def test_probe_measurable_share_rule() -> None:
    # 5 of 8 calls without a generation record: unconfirmed, so unmeasurable (3 of 8 measured).
    net = Net(
        priced(**{"acme/fp8": "0.000004"}), gen_reply=lambda n, _r: MISSING if n <= 15 else None
    )
    env = probe(net)
    out = select([env], needs=["reasoning-off"])
    [group] = out.payload.groups
    [rank] = group.insufficient
    assert rank.not_rankable_code == "mostly_unmeasurable"
    assert rank.price == pytest.approx(4.0)
    assert exit_code(out) == 3


def test_a_legacy_rule_probe_is_refused() -> None:
    env = two_priced("0.000004", "0.000002")
    old = {**env.run.thresholds, "rules_version": 1}
    env = env.model_copy(update={"run": env.run.model_copy(update={"thresholds": old})})
    with pytest.raises(InputError, match="earlier rule version"):
        select([env], needs=["reasoning-off"])


def test_api_select_accepts_in_memory_probes_and_paths(tmp_path: Path) -> None:
    env = two_priced("0.000004", "0.000002")
    by_object = api.select([env], needs=["reasoning-off"])
    by_path = api.select([saved(tmp_path, env, "p")], needs=["reasoning-off"])
    assert by_object.payload == by_path.payload


OTHER = "other/beta-1b"


def _other_dry_run(price: str = "0.000099") -> ProbeEnvelope:
    body = catalogue(
        ep("acme/fp8", "acme", pricing={"prompt": "0.000001", "completion": price}), model=OTHER
    )
    return probe(Net(body), model=OTHER, dry_run=True, cap=None)


def test_a_probe_of_another_model_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The review's reproduction: a check of one model beside a dry-run probe of another must
    not price or label the first model's ranks from the second's catalogue."""
    check_env = checked(tmp_path, ok_calls(8, seed=70, endpoint="acme/fp8", model=MODEL), "a")
    other = _other_dry_run()
    for inputs in ([check_env, other], [other, check_env]):
        with pytest.raises(InputError, match="more than one model"):
            select(inputs, needs=["reasoning-off"])
    paths = [saved(tmp_path, check_env, "a"), saved(tmp_path, other, "b")]
    code, out, err = run(capsys, "select", *paths, "--need", "reasoning-off")
    assert code == 2 and out == ""
    assert "more than one model" in err


def test_two_probes_of_different_models_without_calls_are_refused() -> None:
    mine = probe(Net(catalogue(ep("acme/fp8", "acme"))), dry_run=True, cap=None)
    with pytest.raises(InputError, match="more than one model"):
        select([mine, _other_dry_run()], needs=["reasoning-off"])


def test_a_probe_without_a_catalogue_model_is_refused() -> None:
    env = two_priced("0.000004", "0.000002")
    for ref in (None, {}, {"model": 7}):
        broken = env.model_copy(update={"catalogue_snapshot_ref": ref})
        with pytest.raises(InputError, match="catalogue model"):
            select([broken], needs=["reasoning-off"])


def test_a_probe_of_the_same_model_beside_a_check_is_accepted(tmp_path: Path) -> None:
    check_env = checked(tmp_path, ok_calls(8, seed=71, endpoint="cirrus/x", model=MODEL), "c")
    dry = probe(Net(catalogue(ep("cirrus/x", "cirrus"))), dry_run=True, cap=None)
    out = select([check_env, dry], needs=["reasoning-off"])
    [rank] = out.payload.groups[0].ranked
    assert (rank.endpoint_key, rank.price) == ("cirrus/x", pytest.approx(4.0))
    assert exit_code(out) == 0


def test_independent_runs_with_synthesised_ids_do_not_overlap() -> None:
    """Two runs that each time out on their first POST get disjoint ids."""
    body = catalogue(ep("acme/fp8", "acme"))

    def timed_out(prefix: str, seed: int) -> ProbeEnvelope:
        net = Net(body, prefix=prefix, chat_reply=lambda n, _b: TIMEOUT if n == 1 else None)
        # One call each: both runs time out on the same attempt id.
        return probe(net, calls=1, rng=random.Random(seed))  # noqa: S311 - seeded generator

    a, b = timed_out("a", 1), timed_out("b", 2)
    syn = [{c.call_id for c in e.payload.calls if c.call_id_synthesised} for e in (a, b)]
    assert all(len(ids) == 1 for ids in syn) and not syn[0] & syn[1]
    out = select([a, b], needs=["reasoning-off"])  # not refused as overlapping
    assert names(out.payload.groups[0].insufficient) == ["acme/fp8"]
    assert out.payload.groups[0].insufficient[0].counts["reasoning-off"].n_applicable == 2
    assert exit_code(out) == 3


def test_any_unusable_price_observation_makes_the_price_unknown() -> None:
    a = two_priced("0.000004", "0.000002", prefix="a")
    b = two_priced("0.000004", "0.000001", prefix="b")
    facts = [
        f.model_copy(update={"price_completion": "unusable"}) if f.tag == "bravo/bf16" else f
        for f in b.payload.endpoints
    ]
    b = b.model_copy(update={"payload": b.payload.model_copy(update={"endpoints": facts})})
    for inputs in ([a, b], [b, a]):
        ranked = select(inputs, needs=["reasoning-off"]).payload.groups[0].ranked
        assert names(ranked) == ["acme/fp8", "bravo/bf16"]  # unknown sorts last
        assert [r.price for r in ranked] == [pytest.approx(4.0), None]


# --- provenance under one result id -----------------------------------------------------------

EXAMPLE_PROBE = Path(__file__).resolve().parent.parent / "examples" / "probe.json"


def _variant(tmp_path: Path, name: str, change: Any) -> Path:
    data = json.loads(EXAMPLE_PROBE.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _set_basis(data: dict[str, Any]) -> None:
    data["run"]["args"]["think_tags"] = "off"  # disagrees with the calls (judged: on)


def _set_ref(data: dict[str, Any]) -> None:
    data["catalogue_snapshot_ref"]["sha256"] = "0" * 64


@pytest.mark.parametrize("change", [_set_basis, _set_ref])
@pytest.mark.parametrize("reverse", [False, True])
def test_one_result_id_with_other_provenance_is_refused_in_either_order(
    tmp_path: Path, change: Any, reverse: bool
) -> None:
    original = read_envelope(EXAMPLE_PROBE)
    altered = read_envelope(_variant(tmp_path, "altered", change))
    assert original.result_id == altered.result_id
    inputs = [altered, original] if reverse else [original, altered]
    with pytest.raises(InputError):
        select(inputs, needs=["reasoning-off"])
