"""No public entry makes a paid call in 0.1: the paid runner refuses every call at its entry,
whatever the transport (omitted, the shipped class, a subclass, a custom class) and whatever
the prerequisites. The network layer is intercepted here; every test asserts zero POSTs.

The synthetic paid logic is covered below that boundary (`_execute_probe`, with fake
transports); these tests run with no replacement of the paid runner."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from provcheck import api, cli
from provcheck.catalogue import fetch_catalogue
from provcheck.errors import RefusedError
from provcheck.money import (
    NO_PAID,
    NO_PAID_RELEASE,
    SHIPPED_PREREQUISITES,
    BoundProof,
    Budget,
    PaidPrerequisites,
)
from provcheck.net.http import HttpResponse, HttpxTransport
from provcheck.probe import run as probe_run
from provcheck.probe.plan import make_plan
from provcheck.probe.shapes import load_shape
from tests.fixtures import free_paths
from tests.fixtures.probenet import (
    CATALOGUE_PATH,
    MODEL,
    NOW,
    VERIFIED,
    Clock,
    Net,
    catalogue,
    ep,
    seeded,
)

SWITCHES = {"paid", "allow_paid", "unsafe", "force", "enable", "enable_paid", "override", "unlock"}
KEY = "sk-or-v1-" + "s9nth3t1c" * 4
BODY = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo"))
EVERYTHING = PaidPrerequisites(
    bounds={
        "Other": BoundProof("Other", 64, 16, "synthetic"),
        "Llama": BoundProof("Llama", 1, 1, "s"),
    },
    routing_slug_verified=True,
    max_price_verified=True,
    identity_vocab_verified=True,
    schema_wrapper_verified=True,
)
PAID: dict[str, Any] = dict(
    cap=Decimal(1), attribution=False, allow_byok=True, prereq=EVERYTHING, sleep=lambda _s: None
)


class Wire:
    """The network layer of every real httpx client, replaced: records each request and answers
    the catalogue GET; a POST is only counted (and refused with a 500)."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []

    @property
    def posts(self) -> int:
        return sum(method == "POST" for method, _ in self.requests)

    def send(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path.endswith(CATALOGUE_PATH):
            return httpx.Response(200, json=BODY, request=request)
        return httpx.Response(500, json={"error": "refused by the test"}, request=request)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    network = Wire()
    monkeypatch.setattr(httpx.Client, "send", lambda _client, request, **_kw: network.send(request))
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    return network


def refused(call: Callable[[], object]) -> str:
    with pytest.raises(RefusedError) as info:
        call()
    return str(info.value)


def probe(**kw: Any) -> object:
    args = {**PAID, "now": Clock(), "rng": seeded(), **kw}
    return api.probe(MODEL, **args)


def watch(state: Path, **kw: Any) -> object:
    args = {**PAID, "now": Clock(), "rng": seeded(), "liveness": True, **kw}
    return api.watch([MODEL], state=state, **args)


class ShippedWithPost(HttpxTransport):
    """A subclass of the shipped transport that adds its own `post`, and counts its calls."""

    posted = 0

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        type(self).posted += 1
        return HttpResponse(200, {"id": "gen-x"})


class Unrelated:
    """A class that shares nothing with the shipped transport but the method names."""

    def __init__(self) -> None:
        self.net = Net(BODY)

    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        return self.net.get(path, params=params)

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        return self.net.post(path, body, headers=headers)

    def close(self) -> None:
        pass


def test_probe_refuses_omitted_transport(wire: Wire) -> None:
    assert NO_PAID_RELEASE in refused(lambda: probe())
    assert wire.posts == 0 and wire.requests  # the catalogue GET went through the layer


def test_watch_liveness_refuses_omitted_transport(wire: Wire, tmp_path: Path) -> None:
    assert NO_PAID_RELEASE in refused(lambda: watch(tmp_path / "s"))
    assert wire.posts == 0 and wire.requests


def test_probe_refuses_explicit_production_transport(wire: Wire) -> None:
    transport = HttpxTransport(api_key=KEY)
    try:
        assert NO_PAID_RELEASE in refused(lambda: probe(transport=transport))
    finally:
        transport.close()
    assert wire.posts == 0 and wire.requests


def test_probe_refuses_custom_transport_subclass_with_post(wire: Wire) -> None:
    sub = ShippedWithPost(api_key=KEY)
    try:
        assert NO_PAID_RELEASE in refused(lambda: probe(transport=sub))
    finally:
        sub.close()
    custom = Unrelated()
    assert NO_PAID_RELEASE in refused(lambda: probe(transport=custom))
    assert wire.posts == 0 and custom.net.posts() == 0 and ShippedWithPost.posted == 0


def test_watch_forwarding_refused(
    wire: Wire, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The caller's transport reaches the runner's entry (which refuses it), and the caller's
    prerequisites got it there: the shipped ones would refuse earlier, with another reason."""
    from provcheck.watch import run as watch_run

    reached: list[object] = []
    entry = probe_run.run_probe

    def spy(plan: Any, shape: Any, snapshot: Any, **kw: Any) -> Any:
        reached.append(kw["transport"])
        return entry(plan, shape, snapshot, **kw)

    monkeypatch.setattr(watch_run, "run_probe", spy)
    transport = HttpxTransport(api_key=KEY)
    custom = Unrelated()
    try:
        assert NO_PAID_RELEASE in refused(lambda: watch(tmp_path / "s", transport=transport))
        assert NO_PAID_RELEASE in refused(lambda: watch(tmp_path / "t", transport=custom))
        assert NO_PAID_RELEASE in refused(lambda: watch(tmp_path / "u"))
        assert NO_PAID in refused(lambda: watch(tmp_path / "v", prereq=SHIPPED_PREREQUISITES))
    finally:
        transport.close()
    assert reached[0] is transport and reached[1] is custom
    assert isinstance(reached[2], HttpxTransport) and len(reached) == 3  # shipped: never reached
    assert wire.posts == 0 and custom.net.posts() == 0


def test_inner_synthetic_paid_logic_still_covered() -> None:
    """Below the boundary the paid logic still runs, over a fake transport."""
    net = Net(BODY)
    shape = load_shape("builtin:short-text")
    snapshot = fetch_catalogue(net, MODEL, now=NOW)
    plan = make_plan(
        snapshot, shape, calls=1, endpoints=None, arms=("default",), policy=None,
        prereq=VERIFIED, cap=Decimal(1), dry_run=False, rng=seeded(),
    )  # fmt: skip
    outcome = probe_run._execute_probe(
        plan, shape, snapshot, transport=net, budget=Budget(Decimal(1)), attribution=False,
        now=Clock(), sleep=lambda _s: None, rng=seeded(),
    )  # fmt: skip
    assert net.posts() == 2 == outcome.posts
    # The entry itself, called the same way, refuses before the first POST.
    again = Net(BODY)
    with pytest.raises(RefusedError, match=NO_PAID_RELEASE):
        probe_run.run_probe(
            plan, shape, snapshot, transport=again, budget=Budget(Decimal(1)), attribution=False,
            now=Clock(), sleep=lambda _s: None, rng=seeded(),
        )  # fmt: skip
    assert again.posts() == 0


def test_cli_paths_never_paid(
    wire: Wire,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    seams = cli.ProbeSeams(prereq=EVERYTHING, now=Clock(), rng=seeded(), sleep=lambda _s: None)
    monkeypatch.setattr(cli, "_SEAMS", seams)
    paid = ("--cap", "1", "--attribution", "off", "--allow-byok")
    code = cli.main(["probe", MODEL, *paid])
    out, err = capsys.readouterr()
    assert code == 2 and out == "" and NO_PAID_RELEASE in err
    code = cli.main(["watch", MODEL, "--state", str(tmp_path / "s"), "--liveness", *paid])
    out, err = capsys.readouterr()
    assert code == 2 and NO_PAID_RELEASE in err
    assert wire.posts == 0 and wire.requests


def test_interlock_not_overridable(
    wire: Wire, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    names = ("probe", "watch", "watch_session", "run_probe")
    owners = (api, api, api, probe_run)
    for name, owner in zip(names, owners, strict=True):
        params = set(inspect.signature(getattr(owner, name)).parameters)
        assert not {p for p in params if p in SWITCHES}, name
    for var in ("PROVCHECK_PAID", "PROVCHECK_ALLOW_PAID", "PROVCHECK_UNSAFE", "PROVCHECK_LIVE"):
        monkeypatch.setenv(var, "1")
    # Editing the shipped prerequisites alone (the bounds mapping is mutable) opens nothing.
    monkeypatch.setitem(SHIPPED_PREREQUISITES.bounds, "Other", BoundProof("Other", 1, 1, "s"))
    flags = (
        "routing_slug_verified",
        "max_price_verified",
        "identity_vocab_verified",
        "schema_wrapper_verified",
    )
    original = {flag: getattr(SHIPPED_PREREQUISITES, flag) for flag in flags}
    for flag in flags:
        object.__setattr__(SHIPPED_PREREQUISITES, flag, True)
    try:
        edited = {"prereq": SHIPPED_PREREQUISITES}
        assert NO_PAID_RELEASE in refused(lambda: probe(**edited))
        assert NO_PAID_RELEASE in refused(lambda: watch(tmp_path / "s", **edited))
    finally:
        for flag, value in original.items():
            object.__setattr__(SHIPPED_PREREQUISITES, flag, value)
    assert wire.posts == 0


def test_shipped_bounds_empty() -> None:
    assert dict(SHIPPED_PREREQUISITES.bounds) == {}
    assert not any(
        (
            SHIPPED_PREREQUISITES.routing_slug_verified,
            SHIPPED_PREREQUISITES.max_price_verified,
            SHIPPED_PREREQUISITES.identity_vocab_verified,
            SHIPPED_PREREQUISITES.schema_wrapper_verified,
        )
    )


def test_free_paths_unchanged() -> None:
    fresh = free_paths.collect()
    for name, text in fresh.items():
        golden = (free_paths.GOLDEN / f"{name}.txt").read_text(encoding="utf-8")
        assert text == golden, name
    assert sorted(p.stem for p in free_paths.GOLDEN.glob("*.txt")) == sorted(fresh)


def test_free_paths_hold_when_the_real_clock_moves_on() -> None:
    """The example policy is refused once it is over 90 days old; the goldens must not depend on
    the day the suite runs."""
    import datetime as dt
    from unittest import mock

    late = dt.datetime(2027, 2, 23, 12, 0, tzinfo=dt.UTC)

    class LateDatetime(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> LateDatetime:
            return cls.fromtimestamp(late.timestamp(), tz)

    with mock.patch.object(cli, "datetime", LateDatetime):
        fresh = free_paths.collect()
    for name, text in fresh.items():
        golden = (free_paths.GOLDEN / f"{name}.txt").read_text(encoding="utf-8")
        assert text == golden, name


def test_dry_run_probe_still_works(wire: Wire) -> None:
    env = api.probe(MODEL, dry_run=True, now=Clock(), rng=seeded())
    assert env.payload.plan.planned > 0 and env.payload.plan.posts == 0 and wire.posts == 0


def test_inner_runner_is_not_public() -> None:
    """No public name of the package, its API, CLI or watch modules reaches the logic below the
    entry (`_execute_probe`), and the module's own public names do not include it."""
    import provcheck
    from provcheck import watch as watch_pkg

    inner = probe_run._execute_probe
    assert not hasattr(probe_run, "execute_probe")
    assert "execute_probe" not in vars(probe_run)

    def reaches(value: object, seen: set[int]) -> bool:
        if id(value) in seen:
            return False
        seen.add(id(value))
        if value is inner:
            return True
        found = getattr(value, "__wrapped__", None)
        cells = [c.cell_contents for c in getattr(value, "__closure__", None) or ()]
        return any(reaches(v, seen) for v in (found, *cells) if v is not None)

    for module in (provcheck, api, cli, watch_pkg):
        public = {n: v for n, v in vars(module).items() if not n.startswith("_")}
        assert "execute_probe" not in public, module.__name__
        for name, value in public.items():
            assert not reaches(value, set()), f"{module.__name__}.{name}"


def test_fixture_cannot_mask_a_lost_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The replacement of the entry for the synthetic suites first proves the real entry
    refuses; with a refusal lost, entering it fails."""
    from provcheck.watch import run as watch_run
    from tests.fixtures.probenet import below_paid_boundary

    with below_paid_boundary():  # the real entries refuse: it opens
        pass
    for owner in (api, watch_run):
        with monkeypatch.context() as patch:
            patch.setattr(owner, "run_probe", lambda *_a, **_kw: None)
            with pytest.raises(AssertionError, match="refuse"), below_paid_boundary():
                pass


def test_fixture_precheck_runs_the_public_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The precheck goes through the unpatched public `probe` and watch liveness with a valid
    synthetic paid setup: an entry that stops reaching the runner (and returns) is caught."""
    from tests.fixtures.probenet import below_paid_boundary

    def returns(*_a: Any, **_kw: Any) -> object:
        return object()

    for name in ("probe", "watch"):
        with monkeypatch.context() as patch:
            patch.setattr(api, name, returns)
            with pytest.raises(AssertionError, match=name), below_paid_boundary():
                pass
