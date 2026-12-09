"""`watch`: the windowed behavioural diff, liveness and the session, through the API. Offline:
every request goes to a scripted `Net`; paid paths use injected verified prerequisites."""

from __future__ import annotations

import json
import os
import signal
import sys
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck import api
from provcheck.catalogue import parse_catalogue
from provcheck.core.aggregate import evidence
from provcheck.core.model import CallRecord, Verdict
from provcheck.envelope import (
    EARLIER_RULE,
    MIXED_THINK_TAGS,
    CheckEnvelope,
    CompletionStatus,
    WatchEnvelope,
    read_envelope,
)
from provcheck.errors import InputError, RefusedError, StateError
from provcheck.exitcodes import exit_code
from provcheck.money import SHIPPED_PREREQUISITES, BoundProof, PaidPrerequisites, reservation
from provcheck.net.http import HttpResponse, TransportFailure
from provcheck.probe.run import NO_ROUTE
from provcheck.probe.shapes import load_shape, shape_input_bound
from provcheck.watch.run import (
    INSUFFICIENT,
    NEWLY_FLAGGED,
    RATE_MOVED,
    SKIP_PAID,
    UNCHANGED,
    VERDICT_CHANGED,
    WatchInterrupted,
    behaviour_diff,
)
from provcheck.watch.state import STATE_FILE, StateDir
from tests.fixtures.csvlog import write_csv
from tests.fixtures.probenet import (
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
    ep,
    gen,
    probe,
    seeded,
)
from tests.fixtures.synth import make_calls
from tests.fixtures.watchnet import Router, lock_free

pytestmark = pytest.mark.below_paid_boundary

OTHER = "labx/beta-8b"
ONE = catalogue(ep("acme/fp8", "acme"))
PRICIER = catalogue(ep("acme/fp8", "acme", pricing={"prompt": "0.000002", "completion": "4e-6"}))
DAY = timedelta(days=1)
LIVE: dict[str, Any] = dict(
    liveness=True, cap=Decimal(1), attribution=False, allow_byok=True, prereq=VERIFIED
)
SHAPE = "builtin:short-text"
POSIX_SIGNALS = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def watch(net: Any, state: Path, models: tuple[str, ...] = (MODEL,), **kw: Any) -> WatchEnvelope:
    args: dict[str, Any] = dict(
        state=state, transport=net, now=Clock(), sleep=lambda _s: None, rng=seeded()
    )
    args.update(kw)
    return api.watch(list(models), **args)


def stored(state: Path) -> str:
    return (state / STATE_FILE).read_text(encoding="utf-8")


def calls(
    n: int,
    *,
    at: datetime,
    seed: int,
    bad: int = 0,
    severe: bool = False,
    endpoint: str = "acme/fp8",
    **over: Any,
) -> list[CallRecord]:
    """`n` reasoning-off calls of `MODEL` collected at `at`, the first `bad` not honoured."""
    out = make_calls(n, rate=0.0, severe_share=0.0, seed=seed, endpoint=endpoint, model=MODEL)
    tokens = 60 if severe else 40
    return [
        c.model_copy(
            update={"collected_at": at, **over, **({"reasoning_tokens": tokens} if i < bad else {})}
        )
        for i, c in enumerate(out)
    ]


def checked(tmp_path: Path, records: list[CallRecord], name: str, **kw: Any) -> CheckEnvelope:
    return api.check([write_csv(tmp_path / f"{name}.csv", records)], **kw)


def diff(records: list[CallRecord], *, now: datetime = NOW, days: int = 7) -> list[Any]:
    return behaviour_diff(evidence(records), models=[MODEL], now=now, window_days=days)


def reasoning(changes: list[Any]) -> list[Any]:
    return [c for c in changes if c.check == "reasoning_off"]


CURRENT = NOW - DAY  # inside (now - 7d, now]
PREVIOUS = NOW - 8 * DAY  # inside (now - 14d, now - 7d]


# --- behaviour_diff ---------------------------------------------------------------------------


def test_windows_are_half_open_and_naive_times_are_utc() -> None:
    edge = calls(8, at=NOW - 7 * DAY, seed=1)  # exactly now - 7d: the previous window
    naive = calls(8, at=(NOW - DAY).replace(tzinfo=None), seed=2)
    future = calls(3, at=NOW + timedelta(seconds=1), seed=3, bad=3, severe=True)
    old = calls(3, at=NOW - 14 * DAY, seed=4, bad=3, severe=True)  # outside both windows
    [change] = reasoning(diff(edge + naive + future + old))
    assert change.previous is not None and change.previous.n == 8
    assert change.current is not None and change.current.n == 8
    assert (change.changed, change.reason) == (False, UNCHANGED)


def test_excluded_only_check_has_no_window_key() -> None:
    changes = diff(calls(8, at=PREVIOUS, seed=1) + calls(8, at=CURRENT, seed=2))
    assert {c.check for c in changes} == {"reasoning_off", "max_tokens"}  # json never applied


def test_rate_inside_the_interval_is_no_change() -> None:
    records = calls(10, at=PREVIOUS, seed=1, bad=1) + calls(12, at=CURRENT, seed=2, bad=1)
    [change] = reasoning(diff(records))
    assert change.previous.verdict is change.current.verdict
    assert (change.changed, change.reason) == (False, UNCHANGED)


def test_a_rate_beyond_the_interval_is_a_change() -> None:
    records = calls(40, at=PREVIOUS, seed=1, bad=2) + calls(40, at=CURRENT, seed=2, bad=20)
    [change] = reasoning(diff(records))
    assert change.previous.verdict is change.current.verdict is Verdict.flagged
    assert (change.changed, change.reason) == (True, RATE_MOVED)


def test_a_verdict_change_at_n_min_is_a_change() -> None:
    records = calls(8, at=PREVIOUS, seed=1) + calls(8, at=CURRENT, seed=2, bad=1)
    [change] = reasoning(diff(records))
    assert (change.changed, change.reason) == (True, VERDICT_CHANGED)


def test_a_thin_window_newly_flagged_is_a_change() -> None:
    records = calls(5, at=PREVIOUS, seed=1) + calls(5, at=CURRENT, seed=2, bad=5, severe=True)
    [change] = reasoning(diff(records))
    assert change.current.verdict is Verdict.flagged and change.current.n == 5
    assert (change.changed, change.reason) == (True, NEWLY_FLAGGED)


def test_an_undersized_window_is_insufficient_never_a_change() -> None:
    records = calls(5, at=PREVIOUS, seed=1) + calls(5, at=CURRENT, seed=2, bad=1)
    [change] = reasoning(diff(records))
    assert (change.changed, change.reason) == (False, INSUFFICIENT)


def test_missing_previous_window_with_an_applicable_current_one_is_insufficient() -> None:
    [change] = reasoning(diff(calls(20, at=CURRENT, seed=2)))
    assert change.previous is None and change.current is not None
    assert (change.changed, change.reason) == (False, INSUFFICIENT)


def test_a_mostly_unmeasurable_window_is_insufficient_unless_newly_flagged() -> None:
    previous = calls(8, at=PREVIOUS, seed=1)
    unconfirmed = calls(9, at=CURRENT, seed=3, endpoint_confirmed=False)
    [change] = reasoning(diff(previous + calls(8, at=CURRENT, seed=2) + unconfirmed))
    assert change.current.n == 8 and change.current.n_applicable == 17
    assert (change.changed, change.reason) == (False, INSUFFICIENT)
    # a flag is evidence whatever the share (as in check and select)
    flagged = calls(8, at=CURRENT, seed=2, bad=2)
    [change] = reasoning(diff(previous + flagged + unconfirmed))
    assert (change.changed, change.reason) == (True, NEWLY_FLAGGED)


def test_window_counts_are_the_local_counts() -> None:
    [change] = reasoning(diff(calls(8, at=PREVIOUS, seed=1) + calls(9, at=CURRENT, seed=2, bad=1)))
    cur = change.current
    assert (cur.k, cur.n, cur.n_applicable) == (1, 9, 9)
    assert cur.verdict is Verdict.violation_observed_not_flagged
    assert cur.upper is not None and 0 < cur.upper < 1


def test_repeated_calls_count_once_and_other_models_are_left_out() -> None:
    once = calls(5, at=CURRENT, seed=2)
    other = [c.model_copy(update={"model": OTHER}) for c in calls(20, at=CURRENT, seed=9)]
    [change] = reasoning(diff(once + once + other))
    assert change.current.n == 5 and change.model == MODEL


def test_window_days_is_at_least_one() -> None:
    with pytest.raises(InputError, match="window"):
        diff(calls(1, at=CURRENT, seed=1), days=0)
    [change] = reasoning(diff(calls(8, at=NOW - timedelta(hours=1), seed=1), days=1))
    assert change.current is not None


def test_a_think_tag_switch_between_windows_is_refused() -> None:
    records = calls(8, at=PREVIOUS, seed=1) + calls(
        8, at=CURRENT, seed=2, literal_think_tags_requested=True
    )
    with pytest.raises(InputError) as info:
        diff(records)
    assert str(info.value) == MIXED_THINK_TAGS


# --- the session: catalogue, results, state ---------------------------------------------------


def test_init_writes_the_baseline_and_exits_0(tmp_path: Path) -> None:
    net = Net(ONE)
    env = watch(net, tmp_path)
    assert env.command == "watch" and env.payload.initialised
    assert env.payload.models == [MODEL]
    assert env.payload.catalogue_changes == [] and env.payload.behaviour == []
    assert exit_code(env) == 0
    assert [(s.method, s.path) for s in net.sent] == [("GET", "/models/labx/alpha-70b/endpoints")]
    assert (tmp_path / STATE_FILE).exists() and lock_free(tmp_path)
    again = watch(Net(ONE), tmp_path)
    assert not again.payload.initialised and exit_code(again) == 0


def test_a_price_change_exits_1(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path)
    pricier = catalogue(
        ep("acme/fp8", "acme", pricing={"prompt": "0.000002", "completion": "4e-6"})
    )
    env = watch(Net(pricier), tmp_path)
    [change] = env.payload.catalogue_changes
    assert (change.tag, change.kind, change.field) == ("acme/fp8", "changed", "pricing.prompt")
    assert exit_code(env) == 1
    assert exit_code(watch(Net(pricier), tmp_path)) == 0  # the baseline advanced


def test_catalogue_gets_are_a_second_apart(tmp_path: Path) -> None:
    slept: list[float] = []
    net = Router(Net(ONE), Net(catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b"))
    watch(net, tmp_path, (MODEL, OTHER), sleep=slept.append)
    assert slept == [1.0]


def test_a_refused_catalogue_exits_2_and_keeps_the_baseline(tmp_path: Path) -> None:
    net = Router(Net(ONE), Net(catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b"))
    watch(net, tmp_path, (MODEL, OTHER))
    before = stored(tmp_path)
    broken = Net(catalogue(ep("acme/fp8", "acme"), ep("acme/fp8", "acme"), model=OTHER), prefix="b")
    with pytest.raises(RefusedError, match="twice"):
        watch(Router(Net(ONE), broken), tmp_path, (MODEL, OTHER))
    wrong = Net(catalogue(ep("acme/fp8", "acme"), model=MODEL), prefix="b")
    wrong._catalogue_path = "/models/labx/beta-8b/endpoints"  # answers with another model's list
    with pytest.raises(RefusedError, match="different model"):
        watch(Router(Net(ONE), wrong), tmp_path, (MODEL, OTHER))
    assert stored(tmp_path) == before and lock_free(tmp_path)


def test_newer_or_foreign_state_and_a_held_lock_are_refused(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path)
    before = stored(tmp_path)
    with pytest.raises(StateError, match="another model set"):
        watch(Net(catalogue(ep("acme/fp8", "acme"), model=OTHER)), tmp_path, (OTHER,))
    data = json.loads(before)
    data["tool_version"] = "99.0"
    (tmp_path / STATE_FILE).write_text(json.dumps(data), encoding="utf-8")
    net = Net(ONE)
    with pytest.raises(StateError, match="newer"):
        watch(net, tmp_path, reset_baseline=True)
    assert net.sent == []
    (tmp_path / STATE_FILE).write_text(before, encoding="utf-8")
    with StateDir(tmp_path).lock(), pytest.raises(StateError, match="locked"):
        watch(Net(ONE), tmp_path)


def test_reset_baseline_starts_afresh(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path)
    other = Net(catalogue(ep("bravo/x", "bravo"), model=OTHER))
    env = watch(other, tmp_path, (OTHER,), reset_baseline=True)
    assert env.payload.initialised and env.payload.catalogue_changes == []
    assert json.loads(stored(tmp_path))["models"] == [OTHER]


def test_an_undersized_window_exits_3(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(4, at=CURRENT, seed=1), "r")
    env = watch(Net(ONE), tmp_path / "s", results=[result])
    [change] = reasoning(env.payload.behaviour)
    assert change.reason == INSUFFICIENT and exit_code(env) == 3


def test_a_repeated_result_file_is_counted_once(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(4, at=CURRENT, seed=1), "r")
    path = tmp_path / "r.json"
    path.write_text(result.model_dump_json(), encoding="utf-8")
    env = watch(Net(ONE), tmp_path / "s", results=[path, path, result])
    [change] = reasoning(env.payload.behaviour)
    assert change.current is not None and change.current.n == 4


def test_results_from_an_earlier_rule_or_other_thresholds_are_refused(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(4, at=CURRENT, seed=1), "r")
    old = {**result.run.thresholds, "rules_version": 1}
    legacy = result.model_copy(update={"run": result.run.model_copy(update={"thresholds": old})})
    net = Net(ONE)
    with pytest.raises(InputError) as info:
        watch(net, tmp_path / "s", results=[legacy])
    assert str(info.value) == EARLIER_RULE
    other = {**result.run.thresholds, "n_min": 4}
    odd = result.model_copy(update={"run": result.run.model_copy(update={"thresholds": other})})
    with pytest.raises(InputError, match="thresholds"):
        watch(Net(ONE), tmp_path / "s", results=[odd])
    assert not (tmp_path / "s" / STATE_FILE).exists()


def test_a_result_without_a_known_basis_is_refused(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(4, at=CURRENT, seed=1), "r")
    args = {k: v for k, v in result.run.args.items() if k != "think_tags"}
    bare = result.model_copy(update={"run": result.run.model_copy(update={"args": args})})
    with pytest.raises(InputError, match="basis"):
        watch(Net(ONE), tmp_path / "s", results=[bare])


def test_a_think_tag_switch_between_result_files_is_refused(tmp_path: Path) -> None:
    judged = checked(tmp_path, calls(8, at=PREVIOUS, seed=1), "a")
    opted = checked(tmp_path, calls(8, at=CURRENT, seed=2), "b", think_tags=False)
    with pytest.raises(InputError) as info:
        watch(Net(ONE), tmp_path / "s", results=[judged, opted])
    assert str(info.value) == MIXED_THINK_TAGS


def test_a_partial_input_makes_the_run_partial(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(8, at=PREVIOUS, seed=1) + calls(8, at=CURRENT, seed=2), "r")
    partial = result.model_copy(
        update={"completion": result.completion.model_copy(update={"status": "partial"})}
    )
    env = watch(Net(ONE), tmp_path / "s", results=[partial])
    assert env.completion.status is CompletionStatus.partial
    assert exit_code(env) == 3


def test_probe_results_are_read_and_another_models_probe_is_refused(tmp_path: Path) -> None:
    later = lambda: NOW + timedelta(hours=1)  # noqa: E731 - after the probe's calls
    paid = probe(Net(ONE))
    env = watch(Net(ONE), tmp_path / "s", results=[paid], now=later)
    assert {c.endpoint_key for c in env.payload.behaviour} == {"acme/fp8"}
    assert set(env.run.shapes) == {c.shape_hash for c in env.payload.behaviour}
    forged = paid.model_copy(
        update={"catalogue_snapshot_ref": {**(paid.catalogue_snapshot_ref or {}), "model": OTHER}}
    )
    with pytest.raises(InputError, match="model"):
        watch(Net(ONE), tmp_path / "t", results=[forged], now=later)


def test_only_check_and_probe_results_are_read(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(8, at=CURRENT, seed=1), "r")
    chosen = api.select([result], needs=["reasoning-off"])
    with pytest.raises(InputError, match="check and probe"):
        watch(Net(ONE), tmp_path / "s", results=[chosen])
    with pytest.raises(InputError, match="list"):
        watch(Net(ONE), tmp_path / "s", results="r.json")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(window_days=0), "window"),
        (dict(window_days=True), "window"),
        (dict(window_days=100000), "window"),
        (dict(models=()), "model"),
        (dict(models=("not-a-model",)), "model"),
    ],
)
def test_bad_arguments_are_refused_before_any_request(
    tmp_path: Path, kwargs: dict[str, Any], match: str
) -> None:
    net = Net(ONE)
    models = kwargs.pop("models", (MODEL,))
    with pytest.raises(InputError, match=match):
        watch(net, tmp_path, models, **kwargs)
    assert net.sent == [] and not (tmp_path / STATE_FILE).exists()


def test_the_envelope_reads_back_and_carries_the_snapshots(tmp_path: Path) -> None:
    env = watch(Net(ONE), tmp_path / "s")
    path = tmp_path / "w.json"
    path.write_text(env.model_dump_json(), encoding="utf-8")
    assert read_envelope(path) == env
    ref = (env.catalogue_snapshot_ref or {})[MODEL]
    assert isinstance(ref, dict) and len(ref["sha256"]) == 64
    assert env.run.spend is not None and env.run.spend["cap"] == "none"
    assert env.run.args["command"] == "watch" and env.run.args["liveness"] == "no"


# --- liveness ----------------------------------------------------------------------------------


def one_reservation() -> Decimal:
    snapshot = parse_catalogue(MODEL, ONE, fetched_at=NOW)
    value = reservation(snapshot.endpoints[0], shape_input_bound(load_shape(SHAPE), PROOF))
    assert value is not None
    return value.normalize()  # a cap takes at most 6 places


def statuses(env: WatchEnvelope) -> list[tuple[str, str, str, str | None]]:
    return [(r.model, r.tag, r.status, r.previous) for r in env.payload.liveness]


def no_route(_n: int, _body: Any) -> HttpResponse:
    return MISSING


def test_liveness_without_a_cap_or_consent_is_refused_before_any_request(tmp_path: Path) -> None:
    for missing, error in (("cap", InputError), ("allow_byok", RefusedError)):
        net = Net(ONE)
        kw = {**LIVE, missing: None if missing == "cap" else False}
        with pytest.raises(error):
            watch(net, tmp_path, **kw)
        assert net.sent == []
    net = Net(ONE)
    with pytest.raises(RefusedError, match="attribution"):
        watch(net, tmp_path, **{**LIVE, "attribution": None})
    assert net.sent == [] and not (tmp_path / STATE_FILE).exists()


def test_shipped_prerequisites_refuse_liveness_with_zero_posts(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path)
    before = stored(tmp_path)
    net = Net(ONE)
    with pytest.raises(RefusedError, match="paid calls are not available"):
        watch(net, tmp_path, **{**LIVE, "prereq": SHIPPED_PREREQUISITES})
    assert net.posts() == 0 and stored(tmp_path) == before
    assert lock_free(tmp_path)


def test_usable_endpoint_exits_0_and_is_stored(tmp_path: Path) -> None:
    net = Net(ONE)
    env = watch(net, tmp_path, **LIVE)
    assert statuses(env) == [(MODEL, "acme/fp8", "usable", None)]
    assert net.posts() == 1 and exit_code(env) == 0
    assert env.run.spend is not None and env.run.spend["confirmed"] == str(COST)
    entry = json.loads(stored(tmp_path))["liveness"][f"{MODEL} acme/fp8"]
    assert entry["status"] == "usable"


def test_usable_then_404_exits_1_then_still_404_exits_3(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path, **LIVE)
    env = watch(Net(ONE, chat_reply=no_route), tmp_path, **LIVE)
    [result] = env.payload.liveness
    assert (result.status, result.previous, result.reason) == ("unusable", "usable", NO_ROUTE)
    assert exit_code(env) == 1
    env = watch(Net(ONE, chat_reply=no_route), tmp_path, **LIVE)
    assert statuses(env) == [(MODEL, "acme/fp8", "unusable", "unusable")]
    assert exit_code(env) == 3


def test_404_at_initialisation_exits_3(tmp_path: Path) -> None:
    env = watch(Net(ONE, chat_reply=no_route), tmp_path, **LIVE)
    assert statuses(env) == [(MODEL, "acme/fp8", "unusable", None)]
    assert env.payload.initialised and exit_code(env) == 3


def test_an_unobserved_run_keeps_the_stored_status(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path, **LIVE)
    quiet = watch(Net(ONE), tmp_path)  # no --liveness: nothing observed
    assert quiet.payload.liveness == [] and exit_code(quiet) == 0
    env = watch(Net(ONE, chat_reply=no_route), tmp_path, **LIVE)
    assert statuses(env) == [(MODEL, "acme/fp8", "unusable", "usable")]
    assert exit_code(env) == 1


def test_timeout_and_unconfirmed_are_unreachable(tmp_path: Path) -> None:
    env = watch(Net(ONE, chat_reply=lambda _n, _b: TIMEOUT), tmp_path / "a", **LIVE)
    assert [r.status for r in env.payload.liveness] == ["unreachable"]
    assert exit_code(env) == 3
    byok = Net(ONE, gen_reply=lambda _n, rid: _byok(rid))
    env = watch(byok, tmp_path / "b", **LIVE)
    assert [r.status for r in env.payload.liveness] == ["unreachable"]
    assert exit_code(env) == 3


def _byok(rid: str) -> HttpResponse:
    reply = gen(rid, "acme")
    return HttpResponse(200, {"data": {**reply.body["data"], "is_byok": True}})


def test_the_same_tag_on_two_models_is_kept_apart(tmp_path: Path) -> None:
    other = Net(catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b")
    watch(Router(Net(ONE), other), tmp_path, (MODEL, OTHER), **LIVE)
    other = Net(catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b", chat_reply=no_route)
    env = watch(Router(Net(ONE), other), tmp_path, (MODEL, OTHER), **LIVE)
    assert statuses(env) == [
        (MODEL, "acme/fp8", "usable", "usable"),
        (OTHER, "acme/fp8", "unusable", "usable"),
    ]
    assert exit_code(env) == 1
    keys = json.loads(stored(tmp_path))["liveness"]
    assert keys[f"{MODEL} acme/fp8"]["status"] == "usable"
    assert keys[f"{OTHER} acme/fp8"]["status"] == "unusable"


def _policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.toml"
    path.write_text(
        'version = 1\nreviewed_on = 2026-11-20\n[providers.acme]\nstatus = "do-not-probe"\n',
        encoding="utf-8",
    )
    return path


def test_a_do_not_probe_endpoint_gets_zero_posts_and_skipped_alone_exits_0(
    tmp_path: Path,
) -> None:
    net = Net(ONE)
    env = watch(net, tmp_path / "s", **LIVE, policy=_policy(tmp_path))
    [result] = env.payload.liveness
    assert (result.status, result.reason) == ("skipped", "do-not-probe (policy)")
    assert net.posts() == 0 and exit_code(env) == 0


def test_a_skip_is_not_stored(tmp_path: Path) -> None:
    state = tmp_path / "s"
    watch(Net(ONE, chat_reply=no_route), state, **LIVE)
    skipped = watch(Net(ONE), state, **LIVE, policy=_policy(tmp_path))
    assert statuses(skipped) == [(MODEL, "acme/fp8", "skipped", "unusable")]
    env = watch(Net(ONE, chat_reply=no_route), state, **LIVE)
    assert statuses(env) == [(MODEL, "acme/fp8", "unusable", "unusable")]
    assert exit_code(env) == 3


def test_a_cap_for_one_post_leaves_the_second_model_without_posts(tmp_path: Path) -> None:
    other = Net(catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b")
    net = Router(Net(ONE), other)
    env = watch(net, tmp_path, (MODEL, OTHER), **{**LIVE, "cap": one_reservation()})
    assert net.pinned() == [(MODEL, "acme/fp8")]
    assert statuses(env) == [
        (MODEL, "acme/fp8", "usable", None),
        (OTHER, "acme/fp8", "skipped", None),
    ]
    assert env.completion.status is CompletionStatus.stopped
    assert env.completion.reason == "cap reached"
    assert exit_code(env) == 3


def test_a_first_model_overcharge_stops_every_later_post(tmp_path: Path) -> None:
    first = Net(catalogue(ep("acme/fp8", "acme"), ep("bravo/x", "bravo")))
    first._gen_reply = lambda _n, rid: gen(  # the pinned provider, charged above the bound
        rid, first._providers[first._tags[rid]], total_cost=Decimal(1)
    )
    other = Net(catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b")
    net = Router(first, other)
    env = watch(net, tmp_path, (MODEL, OTHER), **{**LIVE, "cap": Decimal(5)})
    assert net.posts() == 1
    assert env.completion.reason == "verified charge exceeds its reservation"
    assert {r.status for r in env.payload.liveness if r.model == OTHER} == {"skipped"}
    assert exit_code(env) == 3


def test_a_mixed_watch_probes_the_eligible_model_only(tmp_path: Path) -> None:
    unproven = catalogue(ep("acme/fp8", "acme"), model=OTHER)
    unproven["data"]["architecture"] = {"tokenizer": "Llama3"}
    net = Router(Net(ONE), Net(unproven, prefix="b"))
    env = watch(net, tmp_path, (MODEL, OTHER), **LIVE)
    assert net.pinned() == [(MODEL, "acme/fp8")]
    assert statuses(env) == [
        (MODEL, "acme/fp8", "usable", None),
        (OTHER, "acme/fp8", "skipped", None),
    ]
    assert env.payload.liveness[1].reason == SKIP_PAID
    assert exit_code(env) == 3  # Liveness that could not run is incomplete


def test_a_later_models_401_is_a_stop_not_a_refusal(tmp_path: Path) -> None:
    denied = HttpResponse(401, {"error": {"code": 401, "message": "no"}})
    other = Net(
        catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b", chat_reply=lambda *_: denied
    )
    env = watch(Router(Net(ONE), other), tmp_path, (MODEL, OTHER), **LIVE)
    assert env.completion.status is CompletionStatus.stopped
    assert statuses(env)[1][2] == "skipped" and exit_code(env) == 3
    with pytest.raises(RefusedError):  # before any POST of the command: a refusal
        watch(Net(ONE, chat_reply=lambda *_: denied), tmp_path / "t", **LIVE)


def test_a_401_after_a_timed_out_post_is_a_stop_with_the_spend(tmp_path: Path) -> None:
    """The first model's only POST timed out (it may have been billed); the second's 401 is
    not the command's first POST: a stop with the open reservation shown, not a refusal."""
    denied = HttpResponse(401, {"error": {"code": 401, "message": "no"}})
    first = Net(ONE, chat_reply=lambda *_: TransportFailure("timeout"))
    other = Net(
        catalogue(ep("acme/fp8", "acme"), model=OTHER), prefix="b", chat_reply=lambda *_: denied
    )
    env = watch(Router(first, other), tmp_path, (MODEL, OTHER), **LIVE)
    assert env.completion.status is CompletionStatus.stopped
    assert env.completion.reason == "account: authentication or credit"
    assert env.run.spend is not None and env.run.spend["unresolved"] != "0"
    assert exit_code(env) == 3


def test_a_proof_for_another_tokenizer_does_not_count(tmp_path: Path) -> None:
    prereq = PaidPrerequisites(
        bounds={"Llama3": BoundProof("Llama3", 1, 1, "synthetic")},
        routing_slug_verified=True,
        max_price_verified=True,
        identity_vocab_verified=True,
        schema_wrapper_verified=True,
    )
    net = Net(ONE)
    with pytest.raises(RefusedError):
        watch(net, tmp_path, **{**LIVE, "prereq": prereq})
    assert net.posts() == 0


# --- interrupts -------------------------------------------------------------------------------


def _sigint(_n: int, _body: Any) -> BaseException:
    return KeyboardInterrupt()


def _sigterm(_n: int, _body: Any) -> None:
    os.kill(os.getpid(), signal.SIGTERM)  # the lock's handler raises SystemExit here


@POSIX_SIGNALS
@pytest.mark.parametrize("how", ["sigint", "sigterm"])
def test_an_interrupt_during_a_liveness_post_never_commits(tmp_path: Path, how: str) -> None:
    watch(Net(ONE), tmp_path)
    before, handler = stored(tmp_path), signal.getsignal(signal.SIGTERM)
    reply = _sigint if how == "sigint" else _sigterm
    with pytest.raises(WatchInterrupted) as info:
        watch(Net(ONE, chat_reply=reply), tmp_path, **LIVE)
    partial = info.value.envelope
    assert partial.completion.status is CompletionStatus.stopped
    assert partial.completion.reason == "interrupted"
    assert partial.run.spend is not None and partial.run.spend["unresolved"] != "0"
    assert stored(tmp_path) == before and lock_free(tmp_path)
    assert signal.getsignal(signal.SIGTERM) == handler


def test_an_interrupt_during_a_catalogue_get_never_commits(tmp_path: Path) -> None:
    with pytest.raises(WatchInterrupted) as info:
        watch(Net(ONE, catalogue_reply=KeyboardInterrupt()), tmp_path)
    assert info.value.envelope.completion.reason == "interrupted"
    assert not (tmp_path / STATE_FILE).exists() and lock_free(tmp_path)


def test_a_rate_limit_stop_says_nothing_about_the_endpoint_it_hit(tmp_path: Path) -> None:
    limited = HttpResponse(429, {"error": {"code": 429, "message": "slow down"}})
    two = catalogue(ep("acme/fp8", "acme"), ep("bravo/x", "bravo"))
    net = Net(two, chat_reply=lambda n, _b: limited if n == 2 else None)
    env = watch(net, tmp_path, **LIVE)
    assert net.posts() == 2
    [hit] = [r for r in env.payload.liveness if r.status == "skipped"]
    assert hit.reason == "rate limited"
    assert {r.status for r in env.payload.liveness} == {"usable", "skipped"}
    assert env.completion.reason == "rate limited" and exit_code(env) == 3
    assert f"{MODEL} {hit.tag}" not in json.loads(stored(tmp_path))["liveness"]


def test_a_result_with_a_broken_shape_is_refused_before_any_post(tmp_path: Path) -> None:
    result = checked(tmp_path, calls(8, at=CURRENT, seed=1), "r")
    bare = result.model_copy(update={"run": result.run.model_copy(update={"shapes": {}})})
    net = Net(ONE)
    with pytest.raises(InputError, match="request shape"):
        watch(net, tmp_path / "s", results=[bare], **LIVE)
    assert net.posts() == 0 and not (tmp_path / "s" / STATE_FILE).exists()


def test_an_unprobeable_endpoint_skip_exits_3(tmp_path: Path) -> None:
    body = catalogue(ep("acme/fp8", "acme"), ep("bravo/x", "bravo", pricing=None))
    net = Net(body)
    env = watch(net, tmp_path, **LIVE)
    [skipped] = [r for r in env.payload.liveness if r.status == "skipped"]
    assert skipped.tag == "bravo/x" and skipped.reason.startswith("unbounded pricing")
    assert net.posts() == 1 and exit_code(env) == 3


def test_thin_newly_flagged_exits_1_and_missing_previous_exits_3(tmp_path: Path) -> None:
    flagged = calls(5, at=PREVIOUS, seed=1) + calls(5, at=CURRENT, seed=2, bad=5, severe=True)
    env = watch(Net(ONE), tmp_path / "a", results=[checked(tmp_path, flagged, "f")])
    assert exit_code(env) == 1
    alone = checked(tmp_path, calls(20, at=CURRENT, seed=3), "m")
    env = watch(Net(ONE), tmp_path / "b", results=[alone])
    assert reasoning(env.payload.behaviour)[0].previous is None
    assert exit_code(env) == 3


def test_a_call_at_exactly_now_is_in_the_current_window() -> None:
    [change] = reasoning(diff(calls(8, at=NOW, seed=1)))
    assert change.previous is None and change.current is not None and change.current.n == 8


def test_an_interrupt_in_the_callers_block_is_watch_interrupted(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path)
    before = stored(tmp_path)
    pricier = catalogue(
        ep("acme/fp8", "acme", pricing={"prompt": "0.000002", "completion": "4e-6"})
    )
    session = api.watch_session([MODEL], state=tmp_path, transport=Net(pricier), now=Clock())
    with pytest.raises(WatchInterrupted) as info, session:
        raise KeyboardInterrupt
    assert info.value.envelope.completion.reason == "interrupted"
    assert info.value.envelope.payload.catalogue_changes  # what the run had found
    assert stored(tmp_path) == before and lock_free(tmp_path)


@pytest.mark.parametrize("direction", ["null to absent", "absent to null"])
def test_a_tier_that_disappears_or_appears_is_a_catalogue_change(
    tmp_path: Path, direction: str
) -> None:
    null = catalogue(ep("acme/fp8", "acme"))
    absent = catalogue(ep("acme/fp8", "acme"))
    del absent["data"]["endpoints"][0]["service_tier"]
    first, second = (null, absent) if direction == "null to absent" else (absent, null)
    watch(Net(first), tmp_path)
    env = watch(Net(second), tmp_path)
    assert [c.field for c in env.payload.catalogue_changes] == ["service_tier_present"]
    assert exit_code(env) == 1


# --- the commit capability, the commit point, teardown under the lock --------------------------


def test_a_retained_run_cannot_commit_after_its_session(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path)
    with api.watch_session(
        [MODEL], state=tmp_path, transport=Net(PRICIER), now=Clock(), sleep=lambda _s: None
    ) as kept:
        pass  # reported, never committed
    newer = watch(Net(PRICIER), tmp_path)
    assert newer.payload.catalogue_changes
    after = stored(tmp_path)
    with pytest.raises(StateError, match="session has ended"):
        kept.commit()
    assert stored(tmp_path) == after
    assert not kept.landed()


def test_a_second_commit_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[object] = []
    real = StateDir.commit

    def counted(self: StateDir, state: Any, **kw: Any) -> None:
        writes.append(state)
        real(self, state, **kw)

    monkeypatch.setattr(StateDir, "commit", counted)
    with api.watch_session(
        [MODEL], state=tmp_path, transport=Net(ONE), now=Clock(), sleep=lambda _s: None
    ) as run:
        run.commit()
        run.commit()
    assert len(writes) == 1 and run.committed and run.landed()


def _fixed() -> datetime:
    return NOW


@pytest.mark.parametrize("side", ["before", "after"])
def test_the_commit_point_is_found_even_when_two_baselines_are_equal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    from provcheck import io as pio

    watch(Net(ONE), tmp_path, now=_fixed)
    before = stored(tmp_path)
    real = pio.os.replace

    def replace(src: Any, dst: Any) -> None:
        if side == "after":
            real(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(pio.os, "replace", replace)
    if side == "before":
        with pytest.raises(WatchInterrupted):
            watch(Net(ONE), tmp_path, now=_fixed)  # an identical baseline, never written
    else:
        env = watch(Net(ONE), tmp_path, now=_fixed)  # past the commit point: the report stands
        assert env.completion.status is CompletionStatus.complete
    monkeypatch.undo()
    assert stored(tmp_path) == before  # equal either way; only the identity tells them apart
    assert lock_free(tmp_path)


@POSIX_SIGNALS
def test_a_sigterm_while_closing_the_transport_after_the_commit_is_an_exit_not_a_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owned transport is closed inside the lock, under its SIGTERM handler."""
    watch(Net(ONE), tmp_path)
    net = Net(PRICIER)

    def close() -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    net.close = close  # type: ignore[method-assign]
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-0000")
    monkeypatch.setattr(api, "HttpxTransport", lambda *, api_key: net)
    seen: list[int] = []
    guard = signal.signal(signal.SIGTERM, lambda s, _f: seen.append(s))
    try:
        with pytest.raises(SystemExit):
            api.watch([MODEL], state=tmp_path, now=Clock(), sleep=lambda _s: None)
    finally:
        signal.signal(signal.SIGTERM, guard)
    assert seen == []
    assert "0.000002" in stored(tmp_path)  # committed before the close
    assert lock_free(tmp_path)


# --- an empty current window, labels and the think-tag basis ----------------------------------


NO_CURRENT = "no call of a watched model in the current window"


def _results_case(tmp_path: Path, case: str) -> Any:
    if case == "old calls":
        return checked(tmp_path, calls(16, at=NOW - 30 * DAY, seed=1, bad=16, severe=True), "old")
    if case == "unwatched model":
        records = [c.model_copy(update={"model": OTHER}) for c in calls(16, at=CURRENT, seed=2)]
        return checked(tmp_path, records, "other")
    if case == "future calls":
        return checked(tmp_path, calls(16, at=NOW + 2 * DAY, seed=3), "future")
    return probe(Net(ONE), dry_run=True, cap=None)  # a dry run: no call at all


@pytest.mark.parametrize("case", ["old calls", "unwatched model", "future calls", "dry run"])
def test_results_with_no_current_call_of_a_watched_model_are_incomplete(
    tmp_path: Path, case: str
) -> None:
    watch(Net(ONE), tmp_path / "s", now=lambda: NOW)
    env = watch(Net(ONE), tmp_path / "s", results=[_results_case(tmp_path, case)], now=lambda: NOW)
    assert env.completion.status is CompletionStatus.partial
    assert env.completion.reason == NO_CURRENT
    assert exit_code(env) == 3


def test_results_with_a_current_call_are_not_marked(tmp_path: Path) -> None:
    watch(Net(ONE), tmp_path / "s", now=lambda: NOW)
    current = checked(tmp_path, calls(16, at=CURRENT, seed=5), "now")
    env = watch(Net(ONE), tmp_path / "s", results=[current], now=lambda: NOW)
    assert env.completion.reason != NO_CURRENT


def test_watch_carries_the_probe_labels_and_says_when_think_tags_were_not_judged(
    tmp_path: Path,
) -> None:
    from provcheck import cli

    watch(Net(ONE), tmp_path / "s", now=lambda: NOW)
    dry = probe(Net(ONE), dry_run=True, cap=None)
    opted_out = checked(tmp_path, calls(16, at=CURRENT, seed=6), "nt", think_tags=False)
    env = watch(Net(ONE), tmp_path / "s", results=[dry, opted_out], now=lambda: NOW)
    assert env.payload.labels == ["public probe: special-casing possible"]
    text = cli.render_watch(env)
    assert "inputs include a public probe: special-casing possible result" in text
    assert "think tags were not judged" in text
    plain = watch(Net(ONE), tmp_path / "s", results=[], now=lambda: NOW)
    assert plain.payload.labels == []
    assert "think tags were not judged" not in cli.render_watch(plain)
