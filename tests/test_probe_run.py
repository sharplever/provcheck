"""The probe runner, offline: calls, bound identity, verified settlement, BYOK, stops, canaries."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck.catalogue import CatalogueSnapshot, parse_catalogue
from provcheck.core.aggregate import aggregate, evidence, unique_calls
from provcheck.core.model import CallClass, ReasoningSetting
from provcheck.envelope import CompletionStatus
from provcheck.errors import RefusedError
from provcheck.money import STOP_BOUND, BoundProof, Budget, PaidPrerequisites, max_price
from provcheck.net.attribution import ATTRIBUTION_HEADERS
from provcheck.net.http import HttpResponse, TransportFailure, dumps_json
from provcheck.probe.plan import PlannedCall, ProbePlan, make_plan
from provcheck.probe.run import (
    NO_ROUTE,
    STOP_ACCOUNT,
    STOP_CAP,
    STOP_INTERNAL,
    STOP_INTERRUPTED,
    STOP_RATE,
    UNRESOLVED,
    ProbeOutcome,
)
from provcheck.probe.run import (
    _execute_probe as run_probe,
)
from provcheck.probe.shapes import ProbeShape, load_shape, render
from tests.fixtures.http import FakeTransport, Sent

MODEL = "labx/alpha-70b"
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
PROOF = BoundProof("Other", 64, 16, "synthetic")
VERIFIED = PaidPrerequisites(
    bounds={"Other": PROOF},
    routing_slug_verified=True,
    max_price_verified=True,
    identity_vocab_verified=True,
    schema_wrapper_verified=True,
)
GOOD = {"prompt": "0.000001", "completion": "0.000004"}
COST = Decimal("0.00001")
USAGE_COST = Decimal("0.00002")
SHAPE = load_shape("builtin:short-text")
CHAT = ("POST", "/chat/completions")
GEN = ("GET", "/generation")
STRICT = "require-parameters"


def ep(tag: str, provider: str | None, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tag": tag,
        "provider_name": provider,
        "service_tier": None,
        "max_completion_tokens": 1000,
        "pricing": GOOD,
        "supported_parameters": ["max_tokens", "reasoning", "response_format"],
    }
    out.update(kw)
    return out


def snap(*endpoints: dict[str, Any], model: str = MODEL) -> CatalogueSnapshot:
    data = {
        "data": {"id": model, "architecture": {"tokenizer": "Other"}, "endpoints": list(endpoints)}
    }
    return parse_catalogue(model, data, fetched_at=NOW)


ONE = snap(ep("acme/fp8", "acme"))
TWO = snap(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo"))


def custom(**kw: Any) -> ProbeShape:
    fields: dict[str, Any] = {
        "name": "custom",
        "builtin": False,
        "response_format": "none",
        "schema": None,
        "max_tokens": 64,
        "expected_length": "short",
        "reasoning_encoding": "enabled:false",
        "system": None,
        "literal_think_tags_requested": False,
        "tasks": ("hello",),
    }
    fields.update(kw)
    return ProbeShape(**fields)


def make(
    snapshot: CatalogueSnapshot = ONE,
    *,
    shape: ProbeShape = SHAPE,
    calls: int = 1,
    arms: tuple[str, ...] = ("default",),
    cap: Decimal = Decimal(1),
    endpoints: list[str] | None = None,
) -> ProbePlan:
    return make_plan(
        snapshot,
        shape,
        calls=calls,
        endpoints=endpoints,
        arms=arms,
        policy=None,
        prereq=VERIFIED,
        cap=cap,
        dry_run=False,
        rng=random.Random(1),  # noqa: S311 - a seeded test generator, not security
    )


def ordered(plan: ProbePlan, *keys: tuple[str, str, int]) -> ProbePlan:
    """The plan with its calls in the given (tag, arm, index) order."""
    by_key = {(c.tag, c.arm, c.index): c for c in plan.planned}
    return dataclasses.replace(plan, planned=tuple(by_key[k] for k in keys))


def chat(
    rid: Any = "gen-1",
    *,
    model: Any = MODEL,
    content: Any = "Paris.",
    usage_cost: Any = USAGE_COST,
    message: Mapping[str, Any] | None = None,
    status: int = 200,
) -> HttpResponse:
    msg = {"role": "assistant", "content": content, **(message or {})}
    usage = {
        "prompt_tokens": 40,
        "completion_tokens": 12,
        "completion_tokens_details": {"reasoning_tokens": 0},
        "cost": usage_cost,
    }
    body: dict[str, Any] = {"id": rid, "model": model, "usage": usage}
    body["choices"] = [{"index": 0, "message": msg, "finish_reason": "stop"}]
    return HttpResponse(status, body)


def chat_body(**kw: Any) -> dict[str, Any]:
    body = chat(**kw).body
    assert isinstance(body, dict)
    return body


def gen(rid: Any = "gen-1", *, drop: tuple[str, ...] = (), **over: Any) -> HttpResponse:
    record: dict[str, Any] = {
        "id": rid,
        "model": MODEL,
        "provider_name": "acme",
        "service_tier": None,
        "is_byok": False,
        "total_cost": COST,
    }
    record.update(over)
    for key in drop:
        record.pop(key)
    return HttpResponse(200, {"data": record})


MISSING = HttpResponse(404, {"error": {"code": 404, "message": "not found"}})


class Clock:
    """Each read is 250 ms after the previous one."""

    def __init__(self) -> None:
        self.reads = 0

    def __call__(self) -> datetime:
        self.reads += 1
        return NOW + timedelta(milliseconds=250 * self.reads)


class Router:
    """A transport that numbers chat responses `gen-<n>` and answers each generation lookup from
    the provider the call pinned. `chat_reply(n, body)` may replace the n-th (1-based) reply."""

    def __init__(
        self,
        snapshot: CatalogueSnapshot,
        chat_reply: Callable[[int, Mapping[str, Any]], HttpResponse | None] | None = None,
    ) -> None:
        self._providers = {e.tag: e.provider_name for e in snapshot.endpoints}
        self._chat_reply = chat_reply
        self._tags: dict[str, str] = {}
        self.sent: list[Sent] = []

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        self.sent.append(Sent("POST", path, None, body, dict(headers)))
        n = sum(s.method == "POST" for s in self.sent)
        self._tags[f"gen-{n}"] = body["provider"]["order"][0]
        reply = self._chat_reply(n, body) if self._chat_reply else None
        return reply if reply is not None else chat(f"gen-{n}")

    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        self.sent.append(Sent("GET", path, params, None, {}))
        rid = (params or {})["id"]
        return gen(rid, provider_name=self._providers[self._tags[rid]])

    def close(self) -> None:
        pass

    def posts(self) -> list[Mapping[str, Any]]:
        return [s.body for s in self.sent if s.method == "POST" and s.body is not None]


class Run:
    """One `run_probe` call with recorded sleeps."""

    def __init__(
        self,
        plan: ProbePlan,
        transport: Any,
        *,
        cap: Decimal = Decimal(1),
        budget: Budget | None = None,
    ) -> None:
        self.plan = plan
        self.transport = transport
        self.budget = budget if budget is not None else Budget(cap)
        self.sleeps: list[float] = []
        self.clock = Clock()

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def __call__(
        self,
        snapshot: CatalogueSnapshot = ONE,
        shape: ProbeShape = SHAPE,
        *,
        attribution: bool = False,
    ) -> ProbeOutcome:
        return run_probe(
            self.plan,
            shape,
            snapshot,
            transport=self.transport,
            budget=self.budget,
            attribution=attribution,
            now=self.clock,
            sleep=self.sleep,
            rng=random.Random(7),  # noqa: S311 - a seeded test generator, not security
        )


def fake(*, chats: list[Any], gens: list[Any] | None = None) -> FakeTransport:
    script: dict[tuple[str, str], list[Any]] = {CHAT: chats}
    if gens is not None:
        script[GEN] = gens
    return FakeTransport(script)


def reservation_of(plan: ProbePlan) -> Decimal:
    res = plan.planned[0].reservation
    assert res is not None
    return res


# --- the happy path ---------------------------------------------------------------------


def test_happy_path_eight_calls_all_confirmed_and_settled() -> None:
    plan = make(TWO, calls=2, arms=("default", STRICT))
    assert len(plan.planned) == 8
    router = Router(TWO)
    run = Run(plan, router)
    out = run(TWO)
    assert out.posts == 8
    assert out.no_route == ()
    assert out.completion.status is CompletionStatus.complete
    assert out.completion.reason is None
    assert [r.call_id for r in out.records] == [f"gen-{n}" for n in range(1, 9)]
    assert all(r.status == "ok" and r.endpoint_confirmed is True for r in out.records)
    spend = run.budget.spend()
    assert spend.confirmed == 8 * COST
    assert spend.reserved == 0
    assert spend.unresolved == 0
    assert spend.byok_subtotal == 0
    # one GET per call, found at once: no lookup sleeps; seven random sleeps between calls
    assert sum(s.method == "GET" for s in router.sent) == 8
    assert len(run.sleeps) == 7
    assert all(0 <= s <= 2 for s in run.sleeps)
    # the planned order is kept, and each arm pins its own tag
    for call, body in zip(plan.planned, router.posts(), strict=True):
        assert body["provider"]["order"] == [call.tag]
        assert body["provider"]["require_parameters"] is (call.arm == STRICT)
    results = aggregate(evidence(out.records))
    assert {k.endpoint_key for k in results} == {"acme/fp8", "bravo/bf16"}


def test_record_fields() -> None:
    plan = make()
    transport = fake(chats=[chat()], gens=[gen()])
    run = Run(plan, transport)
    (rec,) = run().records
    (call,) = plan.planned
    assert rec.call_id == "gen-1"
    assert rec.call_id_synthesised is False
    assert rec.collected_at == NOW + timedelta(milliseconds=500)
    assert rec.latency_ms == 250
    assert rec.model == MODEL
    assert rec.endpoint == "acme/fp8"
    assert rec.provider == "acme"
    assert rec.endpoint_confirmed is True
    assert rec.response_format == "none"
    assert rec.schema_sent is None
    assert rec.max_tokens == SHAPE.max_tokens
    assert rec.expected_length == "short"
    assert rec.reasoning == ReasoningSetting(enabled=False, encoding="enabled:false")
    assert rec.reasoning_mandatory is None
    assert rec.literal_think_tags_requested is False
    assert rec.streaming is False
    assert rec.tools is False
    assert rec.stop is None
    assert rec.temperature is None
    assert rec.seed is None
    assert rec.system_prompt is False
    assert rec.status == "ok"
    assert rec.error_source is None
    assert (rec.prompt_tokens, rec.completion_tokens, rec.reasoning_tokens) == (40, 12, 0)
    assert rec.content == "Paris."
    assert rec.reasoning_text_present is False
    assert rec.finish_reason == "stop"
    assert rec.supported_parameters == frozenset({"max_tokens", "reasoning", "response_format"})
    assert rec.arm == "default"
    assert rec.source == "openrouter"
    sent = transport.sent[0].body
    assert sent is not None
    digest = hashlib.sha256(dumps_json(sent["messages"]).encode()).hexdigest()[:12]
    assert rec.probe_attrs == {
        "prompt_hash": digest,
        "observed": "acme/fp8",
        "byok": False,
        "usage_cost": "0.00002",
        "cost_ratio": 2.0,
        "no_route": False,
    }
    assert sent["messages"] == render(SHAPE, call.index, sent["messages"][-1]["content"][-8:])
    assert transport.sent[1] == Sent("GET", "/generation", {"id": "gen-1"}, None, {})


@pytest.mark.parametrize(
    ("message", "present"),
    [
        ({"reasoning": "thinking"}, True),
        ({"reasoning": ""}, False),
        ({"reasoning": None}, False),
        ({"reasoning_details": [{"type": "reasoning.text"}]}, True),
        ({"reasoning_details": []}, False),
    ],
)
def test_reasoning_text_present(message: dict[str, Any], present: bool) -> None:
    run = Run(make(), fake(chats=[chat(message=message)], gens=[gen()]))
    (rec,) = run().records
    assert rec.reasoning_text_present is present


def test_usage_fields_unusable_are_none() -> None:
    body = chat_body()
    body["usage"] = {"prompt_tokens": True, "completion_tokens": -1, "cost": "0.1"}
    body["choices"][0]["finish_reason"] = 3
    body["choices"][0]["message"]["content"] = None
    run = Run(make(), fake(chats=[HttpResponse(200, body)], gens=[gen()]))
    (rec,) = run().records
    assert rec.status == "ok"
    assert (rec.prompt_tokens, rec.completion_tokens, rec.reasoning_tokens) == (None, None, None)
    assert rec.finish_reason is None
    assert rec.content == ""  # a choice without text: an empty answer
    assert rec.probe_attrs is not None
    assert rec.probe_attrs["usage_cost"] is None
    assert rec.probe_attrs["cost_ratio"] is None


@pytest.mark.parametrize(
    ("total", "ratio"),
    [(Decimal(0), None), (Decimal("0.00004"), 0.5)],
)
def test_cost_ratio_is_usage_over_total(total: Decimal, ratio: float | None) -> None:
    run = Run(make(), fake(chats=[chat()], gens=[gen(total_cost=total)]))
    (rec,) = run().records
    assert rec.probe_attrs is not None
    assert rec.probe_attrs["cost_ratio"] == ratio
    assert run.budget.spend().confirmed == total


def test_huge_usage_cost_is_not_written() -> None:
    run = Run(make(), fake(chats=[chat(usage_cost=Decimal("1E+999"))], gens=[gen()]))
    (rec,) = run().records
    assert rec.probe_attrs is not None
    assert rec.probe_attrs["usage_cost"] is None
    assert rec.probe_attrs["cost_ratio"] is None


# --- the request ------------------------------------------------------------------------

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


@pytest.mark.parametrize(
    ("shape", "extra"),
    [
        (SHAPE, {"reasoning": {"enabled": False}}),
        (
            load_shape("builtin:short-json"),
            {"response_format": {"type": "json_object"}, "reasoning": {"enabled": False}},
        ),
        (
            custom(response_format="json_schema", schema=SCHEMA, reasoning_encoding="effort:none"),
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "probe", "strict": True, "schema": SCHEMA},
                },
                "reasoning": {"effort": "none"},
            },
        ),
    ],
)
@pytest.mark.parametrize("arm", ["default", STRICT])
def test_request_body_exact(shape: ProbeShape, extra: dict[str, Any], arm: str) -> None:
    plan = make(shape=shape, arms=(arm,))
    transport = fake(chats=[chat()], gens=[gen()])
    Run(plan, transport)(shape=shape)
    body = transport.sent[0].body
    assert body is not None
    endpoint = ONE.endpoints[0]
    assert body == {
        "model": MODEL,
        "messages": body["messages"],
        "max_tokens": shape.max_tokens,
        **extra,
        "stream": False,
        "provider": {
            "order": ["acme/fp8"],
            "allow_fallbacks": False,
            "require_parameters": arm == STRICT,
            "max_price": max_price(endpoint),
        },
    }
    assert body["messages"][0]["role"] == ("system" if shape.system else "user")
    # max_price goes out as JSON numbers written from the Decimals
    wire = json.loads(dumps_json(body), parse_float=Decimal)
    assert wire["provider"]["max_price"] == max_price(endpoint)
    assert all(isinstance(v, Decimal) for v in wire["provider"]["max_price"].values())
    assert transport.sent[0].headers == {}


def test_attribution_headers_only_when_on() -> None:
    transport = fake(chats=[chat()], gens=[gen()])
    Run(make(), transport)(attribution=True)
    assert transport.sent[0].headers == ATTRIBUTION_HEADERS
    assert transport.sent[1].headers == {}


def test_schema_shape_record() -> None:
    shape = custom(response_format="json_schema", schema=SCHEMA, system="Be brief.")
    run = Run(make(shape=shape), fake(chats=[chat(content='{"a": 1}')], gens=[gen()]))
    (rec,) = run(shape=shape).records
    assert rec.response_format == "json_schema"
    assert rec.schema_sent == SCHEMA
    assert rec.system_prompt is True


def test_literal_tag_shape_is_an_opt_out_call() -> None:
    shape = custom(literal_think_tags_requested=True)
    run = Run(make(shape=shape), fake(chats=[chat(content="<think>x</think> ok")], gens=[gen()]))
    (rec,) = run(shape=shape).records
    assert rec.literal_think_tags_requested is True
    (ev,) = evidence([rec])
    assert ev.attrs["think_tags"] == "off"
    assert ev.outcomes["reasoning_off"].cls is not CallClass.not_honoured


# --- refusing a plan before the first POST ---------------------------------------------


def test_dry_run_plan_is_refused_with_zero_posts() -> None:
    plan = make_plan(
        ONE,
        SHAPE,
        calls=1,
        endpoints=None,
        arms=("default",),
        policy=None,
        prereq=dataclasses.replace(VERIFIED, max_price_verified=False),
        cap=None,
        dry_run=True,
        rng=random.Random(1),  # noqa: S311 - a seeded test generator, not security
    )
    transport = fake(chats=[chat()])
    with pytest.raises(ValueError, match="paid"):
        Run(plan, transport)()
    assert transport.sent == []


def test_plan_for_another_snapshot_or_shape_is_refused() -> None:
    transport = fake(chats=[chat()])
    run = Run(make(TWO), transport)
    with pytest.raises(ValueError, match="snapshot"):
        run(ONE)
    with pytest.raises(ValueError, match="shape"):
        run(TWO, load_shape("builtin:short-json"))
    call = make().planned[0]
    bad = dataclasses.replace(make(), planned=(dataclasses.replace(call, reservation=None),))
    with pytest.raises(ValueError, match="reservation"):
        Run(bad, transport)()
    for changed, match in (
        (dataclasses.replace(call, arm="other"), "arm"),
        (dataclasses.replace(call, tag="delta/fp8"), "not in the snapshot"),
    ):
        bad = dataclasses.replace(make(), planned=(changed,))
        with pytest.raises(ValueError, match=match):
            Run(bad, transport)()
    assert transport.sent == []


# --- the cap and the budget's own stops -------------------------------------------------


def test_cap_stops_before_overrun() -> None:
    plan = make(calls=4)
    res = reservation_of(plan)
    cap = res * 3 - Decimal("1E-12")  # two reservations fit, a third does not
    transport = fake(chats=[chat("gen-1"), chat("gen-2")], gens=[MISSING] * 6)
    run = Run(plan, transport, cap=cap)
    out = run()
    assert out.posts == 2
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_CAP
    spend = run.budget.spend()
    assert spend.confirmed + spend.reserved <= cap
    assert spend.unresolved == 2 * res


def test_budget_stopped_by_an_earlier_command_part_stops_at_once() -> None:
    run = Run(make(calls=2), fake(chats=[]))
    run.budget.stop("account: authentication or credit")
    out = run()
    assert out.posts == 0
    assert out.records == ()
    assert out.completion.reason == STOP_ACCOUNT


def test_bound_exceeded_stops_all_later_calls() -> None:
    plan = make(calls=3)
    res = reservation_of(plan)
    over = res + Decimal("0.000001")
    run = Run(plan, fake(chats=[chat("gen-1")], gens=[gen("gen-1", total_cost=over)]))
    out = run()
    assert out.posts == 1
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_BOUND
    assert run.budget.stopped == STOP_BOUND
    assert run.budget.spend().confirmed == over


def test_bound_exceeded_on_the_last_call_still_stops() -> None:
    plan = make()
    over = reservation_of(plan) * 2
    run = Run(plan, fake(chats=[chat()], gens=[gen(total_cost=over)]))
    out = run()
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_BOUND


@pytest.mark.parametrize("total", [Decimal("Infinity"), Decimal("0.0000000000001")])
def test_an_unusual_total_is_judged_by_the_budget(total: Decimal) -> None:
    """Infinity stops the budget and stays unresolved (not a valid amount, never booked); 13
    places within the reservation stays unresolved: the runner hands every Decimal to the
    budget."""
    run = Run(make(), fake(chats=[chat()], gens=[gen(total_cost=total)]))
    out = run()
    if total.is_infinite():
        assert run.budget.spend().over_limit is False
        assert run.budget.spend().unresolved == reservation_of(make())
        assert out.completion.status is CompletionStatus.stopped
    else:
        assert out.completion.reason == UNRESOLVED
        assert run.budget.spend().unresolved == reservation_of(make())


# --- generation record: late, missing, malformed, disagreeing ---------------------------


def test_generation_missing_keeps_reservation() -> None:
    plan = make()
    transport = fake(
        chats=[chat(usage_cost=Decimal(0))],
        gens=[MISSING, TransportFailure("timeout"), HttpResponse(200, None)],
    )
    run = Run(plan, transport)
    out = run()
    (rec,) = out.records
    assert rec.endpoint_confirmed is False
    assert rec.probe_attrs is not None
    assert rec.probe_attrs["usage_cost"] == "0"
    assert rec.probe_attrs["observed"] == "none"
    assert rec.probe_attrs["cost_ratio"] is None
    assert out.completion.status is CompletionStatus.partial
    assert out.completion.reason == UNRESOLVED
    spend = run.budget.spend()
    assert spend.confirmed == 0
    assert spend.unresolved == spend.reserved == reservation_of(plan)
    assert [s.method for s in transport.sent] == ["POST", "GET", "GET", "GET"]
    assert run.sleeps == [1, 2]


def test_generation_found_on_the_third_try_settles() -> None:
    run = Run(make(), fake(chats=[chat()], gens=[MISSING, MISSING, gen()]))
    out = run()
    assert out.records[0].endpoint_confirmed is True
    assert out.completion.status is CompletionStatus.complete
    assert run.sleeps == [1, 2]
    assert run.budget.spend().confirmed == COST


@pytest.mark.parametrize(
    "body",
    [None, [], {"data": None}, {"data": []}, {"id": "gen-1", "total_cost": COST}],
)
def test_generation_body_without_a_record_is_a_failed_try(body: Any) -> None:
    run = Run(make(), fake(chats=[chat()], gens=[HttpResponse(200, body)] * 3))
    out = run()
    assert out.completion.reason == UNRESOLVED
    assert out.records[0].probe_attrs is not None
    assert out.records[0].probe_attrs["observed"] == "none"


@pytest.mark.parametrize(
    ("chat_over", "gen_over", "drop", "observed"),
    [
        ({}, {"id": "gen-9"}, (), "none"),
        ({}, {"model": "labx/other"}, (), "other"),
        ({"model": "labx/other"}, {}, (), "other"),
        ({}, {"provider_name": "bravo"}, (), "bravo/bf16"),
        ({}, {}, ("provider_name",), "other"),
        ({}, {"provider_name": ""}, (), "other"),
        ({}, {}, ("service_tier",), "other"),
        ({}, {"service_tier": "flex"}, (), "other"),
        ({}, {"service_tier": 3}, (), "other"),
    ],
)
def test_generation_mismatch_unconfirmed(
    chat_over: dict[str, Any], gen_over: dict[str, Any], drop: tuple[str, ...], observed: str
) -> None:
    plan = make(TWO, endpoints=["acme/fp8"])
    run = Run(plan, fake(chats=[chat(**chat_over)], gens=[gen(drop=drop, **gen_over)]))
    out = run(TWO)
    (rec,) = out.records
    assert rec.endpoint_confirmed is False
    assert rec.probe_attrs is not None
    assert rec.probe_attrs["observed"] == observed
    assert out.completion.reason == UNRESOLVED
    assert run.budget.spend().confirmed == 0
    (ev,) = evidence(out.records)
    assert ev.outcomes["reasoning_off"].cls is CallClass.unmeasurable


@pytest.mark.parametrize("total", [None, "0.00001", True, False, Decimal("-1"), Decimal("NaN")])
def test_unusable_total_cost_stays_unresolved(total: Any) -> None:
    """A text or bool `total_cost`, or one the budget refuses, is no amount: unresolved."""
    run = Run(make(), fake(chats=[chat()], gens=[gen(total_cost=total)]))
    out = run()
    assert out.records[0].endpoint_confirmed is True
    assert out.completion.reason == UNRESOLVED
    assert run.budget.spend().confirmed == 0


@pytest.mark.parametrize(("total", "booked"), [(0, Decimal(0)), (3, None)])
def test_integer_total_cost_converts_exactly(total: int, booked: Decimal | None) -> None:
    """A JSON integer is converted exactly; `0` on a verified record is
    confirmed at 0. A large one is judged by the budget (here above the cap: it stops)."""
    run = Run(make(), fake(chats=[chat()], gens=[gen(total_cost=total)]))
    out = run()
    spend = run.budget.spend()
    if booked is not None:
        assert out.completion.status is CompletionStatus.complete
        assert spend.confirmed == booked
        assert spend.reserved == 0
        assert out.records[0].probe_attrs is not None
        assert out.records[0].probe_attrs["cost_ratio"] is None
    else:
        assert spend.confirmed == Decimal(total)
        assert out.completion.status is CompletionStatus.stopped


def test_chat_usage_cost_never_settles() -> None:
    run = Run(
        make(), fake(chats=[chat(usage_cost=Decimal("0.00001"))], gens=[gen(drop=("total_cost",))])
    )
    run()
    spend = run.budget.spend()
    assert spend.confirmed == 0
    assert spend.unresolved > 0


# --- BYOK ------------------------------------------------------------------------------


def test_byok_unconfirmed_and_reported_separately() -> None:
    plan = make(calls=2)
    transport = fake(
        chats=[chat("gen-1"), chat("gen-2")],
        gens=[gen("gen-1", is_byok=True), gen("gen-2", drop=("is_byok",))],
    )
    run = Run(plan, transport)
    out = run()
    first, second = out.records
    assert first.endpoint_confirmed is False
    assert second.endpoint_confirmed is False
    assert first.probe_attrs is not None and second.probe_attrs is not None
    assert first.probe_attrs["byok"] is True
    assert second.probe_attrs["byok"] is None
    assert first.probe_attrs["observed"] == second.probe_attrs["observed"] == "other"
    spend = run.budget.spend()
    assert spend.confirmed == COST  # the BYOK fee counts toward the cap
    assert spend.byok_subtotal == COST
    # BYOK unknown: the fee cannot be established, so the second attempt stays unresolved
    assert spend.unresolved == reservation_of(plan)
    assert out.completion.status is CompletionStatus.partial
    assert out.completion.reason == UNRESOLVED


@pytest.mark.parametrize("value", [None, "false", 0, 1])
def test_byok_not_a_bool_never_settles(value: Any) -> None:
    run = Run(make(), fake(chats=[chat()], gens=[gen(is_byok=value)]))
    out = run()
    assert out.records[0].endpoint_confirmed is False
    assert out.completion.reason == UNRESOLVED
    assert run.budget.spend().confirmed == 0


def test_byok_fee_unknown_stays_unresolved() -> None:
    run = Run(make(), fake(chats=[chat()], gens=[gen(is_byok=True, drop=("total_cost",))]))
    out = run()
    assert out.completion.reason == UNRESOLVED
    assert run.budget.spend().byok_subtotal == 0


# --- duplicate ids ----------------------------------------------------------------------


def _no_shared_ids(out: ProbeOutcome) -> None:
    ids = [r.call_id for r in out.records]
    assert len(ids) == len(set(ids))
    aggregate(unique_calls(evidence(out.records)))  # the envelope's inputs are still produced


def test_duplicate_response_id_settles_once() -> None:
    plan = make(calls=2)
    transport = fake(chats=[chat("gen-1"), chat("gen-1")], gens=[gen("gen-1")])
    run = Run(plan, transport)
    out = run()
    first, second = out.records
    assert first.call_id == "gen-1" and first.endpoint_confirmed is True
    assert second.call_id == f"dup-{out.run_id}-{plan.planned[1].attempt}"
    assert second.call_id_synthesised is True
    assert second.endpoint_confirmed is False
    assert [s.method for s in transport.sent] == ["POST", "GET", "POST"]
    spend = run.budget.spend()
    assert spend.confirmed == COST
    assert spend.unresolved == reservation_of(plan)
    assert out.completion.reason == UNRESOLVED
    _no_shared_ids(out)


def test_duplicate_generation_id_second_unresolved() -> None:
    """The first lookup failed; the second call reuses its id: no lookup, no settlement."""
    plan = make(calls=2)
    transport = fake(chats=[chat("gen-1"), chat("gen-1")], gens=[MISSING] * 3 + [gen("gen-1")])
    run = Run(plan, transport)
    out = run()
    assert [r.call_id for r in out.records] == [
        "gen-1",
        f"dup-{out.run_id}-{plan.planned[1].attempt}",
    ]
    assert all(r.endpoint_confirmed is False for r in out.records)
    assert run.budget.spend().confirmed == 0
    assert run.budget.spend().unresolved == 2 * reservation_of(plan)
    _no_shared_ids(out)


def test_generation_record_naming_an_earlier_id_is_a_duplicate() -> None:
    plan = make(calls=2)
    transport = fake(chats=[chat("gen-1"), chat("gen-2")], gens=[gen("gen-1"), gen("gen-1")])
    run = Run(plan, transport)
    out = run()
    assert out.records[1].call_id == f"dup-{out.run_id}-{plan.planned[1].attempt}"
    assert out.records[1].endpoint_confirmed is False
    assert run.budget.spend().confirmed == COST
    _no_shared_ids(out)


def test_a_mismatching_record_id_is_used_for_later_calls() -> None:
    """Call 1's record names gen-9; call 2's response id gen-9 is then a duplicate."""
    plan = make(calls=2)
    transport = fake(chats=[chat("gen-1"), chat("gen-9")], gens=[gen("gen-9")] * 3)
    out = Run(plan, transport)()
    assert out.records[1].call_id == f"dup-{out.run_id}-{plan.planned[1].attempt}"
    assert [s.method for s in transport.sent] == ["POST", "GET", "POST"]
    _no_shared_ids(out)


@pytest.mark.parametrize("status", [401, 402, 403, 404, 429])
def test_listed_statuses_get_no_lookup_even_with_an_id(status: int) -> None:
    plan = make(calls=1)
    body = chat_body()
    del body["choices"]
    transport = fake(chats=[HttpResponse(status, body)], gens=[gen()])
    run = Run(plan, transport)
    if status in (401, 402):
        with pytest.raises(RefusedError):
            run()
    else:
        run()
    assert [s.method for s in transport.sent] == ["POST"]
    assert run.budget.spend().confirmed == 0


MODEL_B = "labx/beta-8b"
ONE_B = snap(ep("acme/fp8", "acme"), model=MODEL_B)


@pytest.mark.parametrize("reuse", ["response", "generation"])
def test_ids_are_claimed_across_runs_of_one_budget(reuse: str) -> None:
    """The seen ids live on the command's Budget. A second run (another model)
    whose response id, or whose generation record id, repeats the first run's stays
    unresolved under `dup-<attempt>`, unconfirmed."""
    budget = Budget(Decimal(1))
    first = Run(make(), fake(chats=[chat("gen-1")], gens=[gen("gen-1")]), budget=budget)
    assert first().completion.status is CompletionStatus.complete
    plan_b = make(ONE_B)
    if reuse == "response":
        transport = fake(chats=[chat("gen-1", model=MODEL_B)])
    else:
        transport = fake(chats=[chat("gen-2", model=MODEL_B)], gens=[gen("gen-1", model=MODEL_B)])
    out = Run(plan_b, transport, budget=budget)(ONE_B)
    (rec,) = out.records
    assert rec.call_id == f"dup-{out.run_id}-{plan_b.planned[0].attempt}"
    assert rec.call_id_synthesised is True
    assert rec.endpoint_confirmed is False
    assert out.completion.reason == UNRESOLVED
    assert budget.spend().confirmed == COST
    assert budget.spend().unresolved == reservation_of(plan_b)


@pytest.mark.parametrize("rid", [None, 7, "chatcmpl-1", "gen-", "gen-1\n", "gen-" + "a" * 129])
def test_non_generation_id_is_synthesised_without_lookup(rid: Any) -> None:
    plan = make()
    transport = fake(chats=[chat(rid)])
    out = Run(plan, transport)()
    (rec,) = out.records
    assert rec.call_id == f"syn-{out.run_id}-{plan.planned[0].attempt}"
    assert rec.call_id_synthesised is True
    assert rec.endpoint_confirmed is False
    assert [s.method for s in transport.sent] == ["POST"]
    assert out.completion.reason == UNRESOLVED


# --- the HTTP table ---------------------------------------------------------------------


def test_no_retry_on_500() -> None:
    plan = make(calls=2)
    err = HttpResponse(500, {"error": {"code": 500}})
    transport = fake(chats=[err, err])
    run = Run(plan, transport)
    out = run()
    assert out.posts == 2
    assert [s.method for s in transport.sent] == ["POST", "POST"]
    assert all(r.status == "error" and r.error_source == "aggregator" for r in out.records)
    assert all(r.endpoint_confirmed is False for r in out.records)
    assert run.budget.spend().unresolved == 2 * reservation_of(plan)
    assert out.completion.reason == UNRESOLVED


def test_5xx_with_a_verified_record_settles() -> None:
    body = chat_body()
    del body["choices"]
    run = Run(make(), fake(chats=[HttpResponse(502, body)], gens=[gen()]))
    out = run()
    assert out.records[0].status == "error"
    assert run.budget.spend().confirmed == COST
    assert out.completion.status is CompletionStatus.complete


@pytest.mark.parametrize("status", [400, 408, 409, 413, 422])
def test_422_unmeasurable_unresolved(status: int) -> None:
    plan = make(calls=2)
    transport = fake(
        chats=[HttpResponse(status, {"error": {"code": status}}), chat("gen-2")],
        gens=[gen("gen-2")],
    )
    run = Run(plan, transport)
    out = run()
    assert out.posts == 2  # continues
    first = out.records[0]
    assert (first.status, first.error_source) == ("error", "aggregator")
    ev = evidence([first])[0]
    applicable = [o for o in ev.outcomes.values() if o.cls is not CallClass.excluded]
    assert applicable
    assert all(o.cls is CallClass.unmeasurable for o in applicable)
    assert run.budget.spend().unresolved == reservation_of(plan)
    assert out.completion.reason == UNRESOLVED


@pytest.mark.parametrize(
    "reply",
    [
        HttpResponse(200, None),
        HttpResponse(200, {"id": "gen-1", "choices": []}),
        HttpResponse(200, {"id": "gen-1", "choices": [{"message": "x"}]}),
        HttpResponse(200, {"id": "gen-1", "choices": ["x"]}),
        HttpResponse(302, None),
        HttpResponse(102, None),
    ],
)
def test_malformed_2xx_and_3xx_are_aggregator_errors_without_lookup(reply: HttpResponse) -> None:
    transport = fake(chats=[reply])
    out = Run(make(), transport)()
    (rec,) = out.records
    assert (rec.status, rec.error_source) == ("error", "aggregator")
    assert [s.method for s in transport.sent] == ["POST"]
    assert out.completion.reason == UNRESOLVED


def test_post_timeout_unresolved() -> None:
    plan = make(calls=2)
    transport = fake(chats=[TransportFailure("timeout"), chat("gen-2")], gens=[gen("gen-2")])
    run = Run(plan, transport)
    out = run()
    first = out.records[0]
    assert (first.status, first.error_source) == ("error", "aggregator")
    assert first.call_id_synthesised is True
    assert first.latency_ms == 250
    assert first.content is None
    assert out.posts == 2
    assert run.budget.spend().unresolved == reservation_of(plan)
    assert run.budget.spend().confirmed == COST
    assert out.completion.reason == UNRESOLVED


@pytest.mark.parametrize("status", [401, 402])
def test_401_on_the_first_post_of_the_command_refuses(status: int) -> None:
    plan = make(calls=3)
    transport = fake(chats=[HttpResponse(status, {"error": {"code": 1}})])
    run = Run(plan, transport)
    with pytest.raises(RefusedError) as info:
        run()
    assert str(info.value) == STOP_ACCOUNT
    assert [s.method for s in transport.sent] == ["POST"]
    assert run.budget.stopped == STOP_ACCOUNT


@pytest.mark.parametrize("status", [401, 402])
@pytest.mark.parametrize("first", [HttpResponse(500, None), TransportFailure("timeout")])
def test_401_after_an_unsuccessful_post_is_a_stop_with_the_spend(status: int, first: Any) -> None:
    """A POST that may have been billed came first: the open reservation is shown, not dropped."""
    plan = make(calls=3)
    transport = fake(chats=[first, HttpResponse(status, {"error": {"code": 1}})])
    run = Run(plan, transport)
    out = run()
    assert out.posts == 2
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_ACCOUNT
    assert run.budget.stopped == STOP_ACCOUNT
    assert run.budget.spend().unresolved == 2 * reservation_of(plan)


def test_401_on_a_later_run_s_first_post_is_a_stop() -> None:
    """The first POST is the command's, not the run's: a second run on one budget stops."""
    budget = Budget(Decimal(1))
    first = make(TWO, endpoints=["acme/fp8"])
    Run(first, fake(chats=[TransportFailure("timeout")]), budget=budget)(TWO)
    second = make(TWO, endpoints=["bravo/bf16"])
    out = Run(second, fake(chats=[HttpResponse(401, None)]), budget=budget)(TWO)
    assert out.completion.reason == STOP_ACCOUNT
    assert budget.posts == 2


def test_401_after_a_verified_settlement_stops_with_an_outcome() -> None:
    """A 5xx settled by a verified record moved money: the run counts as succeeded."""
    body = chat_body()
    del body["choices"]
    plan = make(calls=3)
    transport = fake(chats=[HttpResponse(502, body), HttpResponse(402, None)], gens=[gen()])
    run = Run(plan, transport)
    out = run()
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_ACCOUNT
    assert run.budget.spend().confirmed == COST


def test_401_after_success_stops_with_an_outcome() -> None:
    plan = make(calls=3)
    transport = fake(chats=[chat("gen-1"), HttpResponse(401, None)], gens=[gen("gen-1")])
    run = Run(plan, transport)
    out = run()
    assert out.posts == 2
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_ACCOUNT
    assert [r.status for r in out.records] == ["ok", "error"]


def test_429_stops() -> None:
    plan = make(calls=3)
    transport = fake(chats=[chat("gen-1"), HttpResponse(429, None)], gens=[gen("gen-1")])
    run = Run(plan, transport)
    out = run()
    assert out.posts == 2
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_RATE
    assert run.budget.stopped == STOP_RATE
    assert out.records[1].error_source == "aggregator"


@pytest.mark.parametrize("status", [403, 404])
@pytest.mark.parametrize("strict_first", [True, False])
def test_404_drops_endpoint_arm_calls(status: int, strict_first: bool) -> None:
    plan = make(calls=2, arms=("default", STRICT))
    tag = "acme/fp8"
    strict = [(tag, STRICT, 0), (tag, STRICT, 1)]
    default = [(tag, "default", 0), (tag, "default", 1)]
    pairs = zip(strict, default, strict=True) if strict_first else zip(default, strict, strict=True)
    plan = ordered(plan, *(k for pair in pairs for k in pair))

    def reply(n: int, body: Mapping[str, Any]) -> HttpResponse | None:
        refused = HttpResponse(status, {"error": {"code": status}})
        return refused if body["provider"]["require_parameters"] else None

    router = Router(ONE, reply)
    out = Run(plan, router)()
    assert out.posts == 3
    arms = [r.arm for r in out.records]
    assert arms.count("default") == 2
    assert arms.count(STRICT) == 1
    assert out.no_route == (tag,)
    refused = next(r for r in out.records if r.arm == STRICT)
    assert refused.probe_attrs is not None and refused.probe_attrs["no_route"] is True
    assert (refused.status, refused.error_source) == ("error", "aggregator")
    assert all(r.endpoint_confirmed for r in out.records if r.arm == "default")
    assert NO_ROUTE == "no usable route under the requested constraints"


def test_no_route_on_both_arms_lists_the_endpoint_once() -> None:
    plan = make(TWO, arms=("default", STRICT))

    def reply(n: int, body: Mapping[str, Any]) -> HttpResponse | None:
        return HttpResponse(404, None) if body["provider"]["order"] == ["acme/fp8"] else None

    out = Run(plan, Router(TWO, reply))(TWO)
    assert out.no_route == ("acme/fp8",)
    assert out.posts == 4


# --- interrupts -------------------------------------------------------------------------


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(143)])
def test_interrupt_during_post_returns_stopped(exc: BaseException) -> None:
    plan = make(calls=3)
    transport = fake(chats=[chat("gen-1"), exc], gens=[gen("gen-1")])
    run = Run(plan, transport)
    out = run()
    assert out.posts == 2
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == STOP_INTERRUPTED
    assert run.budget.stopped == STOP_INTERRUPTED
    assert [r.call_id for r in out.records] == ["gen-1"]
    spend = run.budget.spend()
    assert spend.confirmed == COST
    assert spend.unresolved == spend.reserved == reservation_of(plan)


def test_interrupt_during_lookup_leaves_the_call_unresolved() -> None:
    run = Run(make(calls=2), fake(chats=[chat()], gens=[MISSING, KeyboardInterrupt()]))
    out = run()
    assert out.completion.reason == STOP_INTERRUPTED
    assert out.records == ()
    assert run.budget.spend().unresolved == reservation_of(make())


def test_interrupt_during_a_lookup_sleep() -> None:
    plan = make(calls=2)
    run = Run(plan, fake(chats=[chat()], gens=[MISSING]))

    def sleep(seconds: float) -> None:
        if seconds == 1.0:
            raise KeyboardInterrupt

    run.sleep = sleep  # type: ignore[method-assign]
    out = run()
    assert out.posts == 1
    assert out.records == ()
    assert out.completion.reason == STOP_INTERRUPTED
    assert run.budget.spend().unresolved == reservation_of(plan)


class _Interrupting(Budget):
    """A budget whose reserve or settle is interrupted before or after it does its work."""

    def __init__(self, where: str) -> None:
        super().__init__(Decimal(1))
        self.where = where

    def reserve(self, attempt: str, amount: Decimal) -> bool:
        if self.where == "before reserve":
            raise KeyboardInterrupt
        ok = super().reserve(attempt, amount)
        if self.where == "after reserve":
            raise KeyboardInterrupt
        return ok

    def settle(self, attempt: str, charge: Decimal | None, *, byok: bool = False) -> Any:
        result = super().settle(attempt, charge, byok=byok)
        if self.where == "after settle":
            self.where = "done"
            raise KeyboardInterrupt
        return result


@pytest.mark.parametrize(
    ("where", "unresolved"), [("before reserve", False), ("after reserve", True)]
)
def test_an_interrupt_before_the_first_post_is_raised(where: str, unresolved: bool) -> None:
    """Nothing was dispatched: the interrupt is the caller's (a refusal, exit 2); a reservation
    already made is settled unresolved, never left open."""
    plan = make(calls=2)
    budget = _Interrupting(where)
    transport = fake(chats=[chat()], gens=[gen()])
    with pytest.raises(KeyboardInterrupt):
        Run(plan, transport, budget=budget)()
    assert transport.sent == [] and budget.posts == 0
    assert budget.stopped == STOP_INTERRUPTED
    spend = budget.spend()
    assert spend.unresolved == (reservation_of(plan) if unresolved else 0)
    assert spend.reserved == spend.unresolved


def test_an_interrupt_after_the_first_settlement_returns_stopped() -> None:
    plan = make(calls=2)
    budget = _Interrupting("after settle")
    out = Run(plan, fake(chats=[chat()], gens=[gen()]), budget=budget)()
    assert out.posts == 1
    assert out.completion.reason == STOP_INTERRUPTED
    spend = budget.spend()
    assert (spend.confirmed, spend.reserved) == (COST, 0)


def test_an_interrupt_reading_the_clock_before_the_post_is_not_a_post() -> None:
    plan = make(calls=2)
    run = Run(plan, fake(chats=[chat()], gens=[gen()]))

    def clock() -> datetime:
        raise KeyboardInterrupt

    run.clock = clock  # type: ignore[assignment]
    with pytest.raises(KeyboardInterrupt):
        run()
    assert run.transport.sent == [] and run.budget.posts == 0
    assert run.budget.spend().unresolved == reservation_of(plan)


def test_unexpected_exception_stops_the_budget_and_is_raised() -> None:
    plan = make(calls=2)
    run = Run(plan, fake(chats=[RuntimeError("boom")]))
    with pytest.raises(RuntimeError):
        run()
    assert run.budget.stopped == STOP_INTERNAL
    assert run.budget.spend().unresolved == reservation_of(plan)


def test_interrupt_between_calls_has_nothing_in_flight() -> None:
    plan = make(calls=2)
    run = Run(plan, fake(chats=[chat()], gens=[gen()]))

    def sleep(seconds: float) -> None:
        raise KeyboardInterrupt

    run.sleep = sleep  # type: ignore[method-assign]
    out = run()
    assert out.posts == 1
    assert out.completion.reason == STOP_INTERRUPTED
    assert run.budget.spend().unresolved == 0
    assert run.budget.spend().confirmed == COST


# --- canaries ---------------------------------------------------------------------------


def test_canaries_absent_from_evidence_and_output(capsys: pytest.CaptureFixture[str]) -> None:
    plan = make(calls=4)
    leaky = {"error": {"code": 500, "message": "CANARY-ERROR-BODY", "metadata": "CANARY-KEY"}}
    transport = fake(
        chats=[
            chat("gen-1", content="CANARY-CONTENT", message={"reasoning": "CANARY-REASONING"}),
            HttpResponse(500, leaky),
            HttpResponse(422, leaky),
            HttpResponse(401, leaky),
        ],
        gens=[gen("gen-1", provider_name="acme", extra="CANARY-GEN")],
    )
    out = Run(plan, transport)()
    assert out.records[0].content == "CANARY-CONTENT"  # kept in the record only
    dumped = json.dumps([e.model_dump(mode="json") for e in evidence(out.records)])
    dumped += json.dumps([r.probe_attrs for r in out.records])
    dumped += repr(out.completion)
    captured = capsys.readouterr()
    for text in (dumped, captured.out, captured.err):
        assert "CANARY" not in text


def test_prompt_canary_absent_from_evidence_and_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The prompt (system and task text) never leaves the request: it is absent from evidence,
    `probe_attrs` and the completion, and nothing is printed. A fake key and an account id
    never pass through `run_probe` (the transport holds the key, and no account id is read),
    so their canaries belong to the transport and CLI tests."""
    shape = custom(system="CANARY-PROMPT system", tasks=("CANARY-PROMPT task",))
    transport = fake(chats=[chat()], gens=[gen()])
    out = Run(make(shape=shape), transport)(shape=shape)
    sent = transport.sent[0].body
    assert sent is not None and "CANARY-PROMPT" in json.dumps(sent["messages"])
    dumped = json.dumps([e.model_dump(mode="json") for e in evidence(out.records)])
    dumped += json.dumps([r.probe_attrs for r in out.records]) + repr(out.completion)
    captured = capsys.readouterr()
    for text in (dumped, captured.out, captured.err):
        assert "CANARY" not in text


def test_refusal_message_carries_no_body() -> None:
    transport = fake(chats=[HttpResponse(401, {"error": {"message": "CANARY-ERROR-BODY"}})])
    with pytest.raises(RefusedError) as info:
        Run(make(), transport)()
    assert "CANARY" not in str(info.value)
    assert "CANARY" not in repr(info.value)


def test_planned_call_type_is_the_plan_s() -> None:
    assert isinstance(make().planned[0], PlannedCall)


def test_synthesised_ids_carry_a_run_id_apart_from_the_generator() -> None:
    """`syn-<run>-<attempt>`: the run id is a fresh uuid4 (32 hex characters), never drawn from
    the scheduling generator, so two runs with one seed differ; a test may inject it."""

    def once(seed: int, run_id: str | None = None) -> ProbeOutcome:
        return run_probe(
            make(calls=2),
            SHAPE,
            ONE,
            transport=fake(chats=[TransportFailure("timeout"), chat("gen-1")], gens=[gen("gen-1")]),
            budget=Budget(Decimal(1)),
            attribution=False,
            now=Clock(),
            sleep=lambda _s: None,
            rng=random.Random(seed),  # noqa: S311 - a seeded test generator, not security
            run_id=run_id,
        )

    a, again = once(11), once(11)
    assert re.fullmatch(r"[0-9a-f]{32}", a.run_id)
    assert a.run_id != again.run_id
    syn_a = [r.call_id for r in a.records if r.call_id_synthesised]
    syn_again = [r.call_id for r in again.records if r.call_id_synthesised]
    assert syn_a and syn_again and not set(syn_a) & set(syn_again)
    assert all(i.startswith(f"syn-{a.run_id}-") for i in syn_a)
    fixed = once(11, run_id="feedc0de" * 4)
    assert fixed.run_id == "feedc0de" * 4
    # the generator is not consumed by the run id: the nonces match a fixed-id run
    assert [r.probe_attrs["prompt_hash"] for r in fixed.records] == [
        r.probe_attrs["prompt_hash"] for r in a.records
    ]


# --- settlement under interrupts, the plan binding, lookups, records ----------------------


class _StoreInterrupt(dict):  # type: ignore[type-arg]
    """An attempt table whose store of a settled entry is interrupted right after it lands."""

    fired = False

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        if getattr(value, "state", None) == "settled":
            type(self).fired = True
            raise KeyboardInterrupt


@pytest.mark.parametrize("where", ["state", "stop", "store"])
@pytest.mark.parametrize("total", [COST, Decimal("0.5")])  # within, and above, the reservation
@pytest.mark.parametrize("byok", [False, True])
def test_an_interrupt_at_any_settlement_step_keeps_the_money_visible(
    monkeypatch: pytest.MonkeyPatch, where: str, total: Decimal, byok: bool
) -> None:
    """Interrupted after any step of a settlement (an attempt's state written, the stop, the
    attempt stored): never both the reservation and the charge dropped, and the BYOK subtotal
    never split from `confirmed`. A step the budget does not have never fires."""
    import provcheck.money as money

    plan = make(calls=1)
    budget = Budget(Decimal(1))
    fired: list[str] = []
    if where == "state":
        real = object.__setattr__

        def setattr_(self: Any, name: str, value: Any) -> None:
            real(self, name, value)
            if name == "state" and value == "settled":
                fired.append(where)
                raise KeyboardInterrupt

        monkeypatch.setattr(money._Attempt, "__setattr__", setattr_, raising=False)
    elif where == "stop":
        real_stop = Budget.stop

        def stop(self: Budget, reason: str) -> None:
            real_stop(self, reason)
            if reason != STOP_INTERRUPTED:
                fired.append(where)
                raise KeyboardInterrupt

        monkeypatch.setattr(Budget, "stop", stop)
    else:
        _StoreInterrupt.fired = False
        budget._attempts = _StoreInterrupt(budget._attempts)
    transport = fake(chats=[chat()], gens=[gen(total_cost=total, is_byok=byok)])
    out = Run(plan, transport, budget=budget)()
    monkeypatch.undo()
    if fired or (where == "store" and _StoreInterrupt.fired):
        assert out.completion.reason == STOP_INTERRUPTED
    spend = budget.spend()
    if spend.confirmed:
        assert spend.confirmed == total and spend.reserved == 0
        assert spend.byok_subtotal == (total if byok else 0)
    else:
        assert spend.reserved == spend.unresolved == reservation_of(plan)
        assert spend.byok_subtotal == 0


def test_a_plan_from_one_shape_file_cannot_send_another(tmp_path: Path) -> None:
    short_file, long_file = tmp_path / "short.json", tmp_path / "long.json"
    short_file.write_text(json.dumps({"tasks": ["hi"]}), encoding="utf-8")
    long_file.write_text(json.dumps({"tasks": ["x" * 4000]}), encoding="utf-8")
    short, long = load_shape(str(short_file)), load_shape(str(long_file))
    assert short.name == long.name == "custom"
    plan = make(shape=short)
    transport = fake(chats=[chat()], gens=[gen()])
    with pytest.raises(ValueError, match="another shape"):
        Run(plan, transport)(shape=long)
    assert transport.sent == []
    assert Run(plan, transport)(shape=short).posts == 1


def test_a_plan_is_bound_to_the_exact_shape() -> None:
    short, long = custom(tasks=("hi",)), custom(tasks=("x" * 4000,))
    plan = make(shape=short)
    transport = fake(chats=[chat()], gens=[gen()])
    with pytest.raises(ValueError, match="another shape"):
        Run(plan, transport)(shape=long)
    for other in (
        custom(system="be brief"),
        custom(max_tokens=65),
        custom(reasoning_encoding="effort:none"),
    ):
        with pytest.raises(ValueError, match="another shape"):
            Run(plan, transport)(shape=other)
    assert transport.sent == []


def test_a_dry_run_plan_with_every_prerequisite_is_refused() -> None:
    plan = make_plan(
        ONE,
        SHAPE,
        calls=1,
        endpoints=None,
        arms=("default",),
        policy=None,
        prereq=VERIFIED,
        cap=None,
        dry_run=True,
        rng=random.Random(1),  # noqa: S311 - a seeded test generator, not security
    )
    assert plan.planned and all(e.paid_problem is None for e in plan.endpoints)
    transport = fake(chats=[chat()], gens=[gen()])
    with pytest.raises(ValueError, match="dry run"):
        Run(plan, transport)()
    assert transport.sent == []


@pytest.mark.parametrize(
    ("status", "reason"), [(429, STOP_RATE), (401, STOP_ACCOUNT), (402, STOP_ACCOUNT)]
)
def test_a_rate_or_account_error_on_the_lookup_stops_the_command(status: int, reason: str) -> None:
    plan = make(calls=3)
    transport = fake(chats=[chat("gen-1"), chat("gen-2")], gens=[HttpResponse(status, None)])
    run = Run(plan, transport)
    out = run()
    assert [s.method for s in transport.sent] == ["POST", "GET"]
    assert out.posts == 1
    assert out.completion.status is CompletionStatus.stopped
    assert out.completion.reason == reason
    assert run.budget.stopped == reason
    assert run.budget.spend().unresolved == reservation_of(plan)
    assert out.records[0].endpoint_confirmed is False


@pytest.mark.parametrize(("cost", "kept"), [(0, "0"), (3, "3"), (True, None), (-1, None)])
def test_an_integer_usage_cost_is_kept_exactly(cost: Any, kept: str | None) -> None:
    out = Run(make(), fake(chats=[chat(usage_cost=cost)], gens=[gen()]))()
    assert out.records[0].probe_attrs["usage_cost"] == kept


def test_a_choice_with_no_text_is_an_empty_answer() -> None:
    for content, recorded in ((None, ""), (7, ""), ("Paris.", "Paris.")):
        out = Run(make(), fake(chats=[chat(content=content)], gens=[gen()]))()
        assert out.records[0].content == recorded
    no_choice = chat_body()
    no_choice["choices"] = []
    out = Run(make(), fake(chats=[HttpResponse(200, no_choice)]))()
    assert out.records[0].content is None


@pytest.mark.parametrize(("tokens", "honoured"), [(64, True), (200, False)])
def test_the_capped_shape_tells_a_bound_cap_from_an_ignored_one(
    tokens: int, honoured: bool
) -> None:
    """Under builtin:capped-text every answer must reach the cap: an endpoint that stops at 64
    honours `max_tokens`; one that goes on to 200 did not."""
    shape = load_shape("builtin:capped-text")
    plan = make(shape=shape, calls=8)
    replies = []
    for n in range(1, 9):
        body = chat_body(rid=f"gen-{n}")
        body["usage"]["completion_tokens"] = tokens
        replies.append(HttpResponse(200, body))
    out = Run(plan, fake(chats=replies, gens=[gen(f"gen-{n}") for n in range(1, 9)]))(shape=shape)
    [key] = [
        k
        for k in aggregate(unique_calls(evidence(out.records)))
        if k.check == "max_tokens" and not k.is_pooled
    ]
    assert key.n_measurable == 8
    assert (key.k_not == 0) is honoured
