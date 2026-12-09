"""The probe runner: executes a `ProbePlan` through the `Transport` seam, one call at a time.

Every call becomes an ordinary `CallRecord`, so evidence, aggregation and the verdict rules apply
unchanged. Money moves only through the command's one `Budget`: a call is reserved before its
POST and settled only with the `total_cost` of a verified generation record; chat
`usage.cost` never settles (V9). Every reserved attempt is settled exactly once: with the
verified charge, or with `None`, which marks it unresolved and keeps its reservation.

Identity (V13): a call is `endpoint_confirmed` only when the generation record carries the
response id, it and the response name the requested model, `is_byok` is `False`, and its provider
name and service tier resolve, uniquely in this catalogue, to the requested tag. What the record
showed is kept apart in `probe_attrs["observed"]`: that tag, `"none"` (no record under the
response id) or `"other"` (a record that does not resolve to one non-BYOK tag of this model).

Nothing read from a response body other than the record fields reaches `probe_attrs`, an
exception or any output; the answer text is kept in the record only, as for a log.
"""

from __future__ import annotations

import hashlib
import random
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast

from provcheck.catalogue import CatalogueEndpoint, CatalogueSnapshot, observed_endpoint
from provcheck.core.model import STATUS_ERROR, STATUS_OK, Attr, CallRecord, ReasoningSetting
from provcheck.envelope import Completion, CompletionStatus
from provcheck.errors import RefusedError
from provcheck.money import (
    MAX_CAP,
    MONEY_CONTEXT,
    NO_PAID,
    NO_PAID_RELEASE,
    Budget,
    Settled,
    amount_ok,
    decimal_text,
    max_price,
)
from provcheck.net.attribution import headers_for
from provcheck.net.http import HttpResponse, Transport, TransportFailure, dumps_json
from provcheck.net.verify import (
    CHAT_PATH,
    F_CHAT_ID,
    F_CHOICES,
    F_COMPLETION_TOKENS,
    F_COMPLETION_TOKENS_DETAILS,
    F_CONTENT,
    F_COST,
    F_FINISH_REASON,
    F_GEN_DATA,
    F_GEN_ID,
    F_GEN_MODEL,
    F_GEN_PROVIDER_NAME,
    F_GEN_SERVICE_TIER,
    F_IS_BYOK,
    F_MESSAGE,
    F_MODEL,
    F_PROMPT_TOKENS,
    F_REASONING,
    F_REASONING_DETAILS,
    F_REASONING_TOKENS,
    F_TOTAL_COST,
    F_USAGE,
    GENERATION_PATH,
    Q_ID,
)
from provcheck.probe.plan import ARMS, PlannedCall, ProbePlan
from provcheck.probe.shapes import ProbeShape, make_nonce, render, shape_digest, wire_fields

# Completion reasons and the no-route listing, for the `probe` command.
STOP_CAP = "cap reached"
STOP_RATE = "rate limited"
STOP_ACCOUNT = "account: authentication or credit"
STOP_INTERRUPTED = "interrupted"
STOP_INTERNAL = "internal error"
UNRESOLVED = "spend unresolved"
NO_ROUTE = "no usable route under the requested constraints"

OBSERVED_NONE = "none"
OBSERVED_OTHER = "other"
STRICT_ARM = ARMS[1]

GENERATION_ID = re.compile(r"gen-[0-9A-Za-z-]{1,128}", re.ASCII)  # matched in full
LOOKUP_SLEEPS = (1.0, 2.0)  # between the three generation lookups (V17)
MAX_GAP_S = 2.0  # between calls: a uniform sleep from 0 to this
PROMPT_HASH_CHARS = 12
DUP_PREFIX = "dup-"
SYN_PREFIX = "syn-"

Kind = Literal["ok", "failed", "malformed", "transport", "account", "rate", "no_route"]
LookupStop = Literal["account", "rate"]


@dataclass(frozen=True)
class ProbeOutcome:
    """The records of the calls made (an interrupted call has none), the completion, the number
    of POSTs sent, the endpoints that had no usable route on some arm (in first-seen order,
    each once), and the run's id, the per-run part of every synthesised call id. Spend is read
    from the command's `Budget`."""

    records: tuple[CallRecord, ...]
    completion: Completion
    posts: int
    no_route: tuple[str, ...] = field(default=())
    run_id: str = ""


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _kind(resp: HttpResponse | None) -> Kind:
    if resp is None:
        return "transport"
    status = resp.status
    if 200 <= status < 300:
        return "ok" if _choice(resp.body) is not None else "malformed"
    if status in (401, 402):
        return "account"
    if status == 429:
        return "rate"
    if status in (403, 404):
        return "no_route"
    if 400 <= status < 600:
        return "failed"  # an aggregator error that a verified record can still settle
    return "malformed"  # 1xx, 3xx and anything else


def _choice(body: Any) -> dict[str, Any] | None:
    """The first choice when it holds a message object, else None."""
    choices = body.get(F_CHOICES) if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict) or not isinstance(first.get(F_MESSAGE), dict):
        return None
    return first


def _response_id(body: Any) -> str | None:
    rid = body.get(F_CHAT_ID) if isinstance(body, dict) else None
    return rid if isinstance(rid, str) and GENERATION_ID.fullmatch(rid) else None


def _lookup(
    transport: Transport, rid: str, sleep: Callable[[float], None]
) -> tuple[dict[str, Any] | None, LookupStop | None]:
    """The generation record (the `data` object) for `rid`, three tries; None when none came.
    A 429 or 401/402 ends the lookup at once and is returned as a command-wide stop."""
    for attempt in range(len(LOOKUP_SLEEPS) + 1):
        if attempt:
            sleep(LOOKUP_SLEEPS[attempt - 1])
        try:
            resp = transport.get(GENERATION_PATH, params={Q_ID: rid})
        except TransportFailure:
            continue
        if resp.status == 429:
            return None, "rate"
        if resp.status in (401, 402):
            return None, "account"
        data = resp.body.get(F_GEN_DATA) if isinstance(resp.body, dict) else None
        if resp.status == 200 and isinstance(data, dict):
            return data, None
    return None, None


@dataclass(frozen=True)
class _Identity:
    """What a generation record proves about one call."""

    observed: str
    verified: bool  # id, both models and the tag
    confirmed: bool  # verified and `is_byok is False`
    byok: bool | None  # None: absent or not a bool, so the fee cannot be established


def _identity(
    record: dict[str, Any] | None,
    rid: str | None,
    response_model: Any,
    model: str,
    tag: str,
    snapshot: CatalogueSnapshot,
) -> _Identity:
    if record is None or rid is None or record.get(F_GEN_ID) != rid:
        return _Identity(OBSERVED_NONE, verified=False, confirmed=False, byok=None)
    byok_raw = record.get(F_IS_BYOK)
    byok = byok_raw if isinstance(byok_raw, bool) else None
    provider = record.get(F_GEN_PROVIDER_NAME)
    tier = record.get(F_GEN_SERVICE_TIER)
    found = observed_endpoint(
        snapshot,
        provider if isinstance(provider, str) and provider else None,
        tier if isinstance(tier, str) else None,
        tier_present=F_GEN_SERVICE_TIER in record and (tier is None or isinstance(tier, str)),
    )
    models_match = record.get(F_GEN_MODEL) == model and response_model == model
    verified = models_match and found == tag
    observed = found if found is not None and models_match and byok is False else OBSERVED_OTHER
    return _Identity(observed, verified=verified, confirmed=verified and byok is False, byok=byok)


def _usage_cost(usage: Any) -> Decimal | None:
    cost = usage.get(F_COST) if isinstance(usage, dict) else None
    if isinstance(cost, int) and not isinstance(cost, bool):
        cost = Decimal(cost)  # a JSON `0` is an integer; exact
    # A huge amount is never written out: its decimal text could be arbitrarily long.
    return cost if isinstance(cost, Decimal) and amount_ok(cost) and cost <= MAX_CAP else None


def _total_cost(record: dict[str, Any] | None) -> Decimal | None:
    """The record's `total_cost` for `Budget.settle`: a `Decimal` as decoded, or a non-bool
    integer converted exactly (a JSON `0` is an integer); anything else is None (unresolved).
    The budget judges the amount itself (places, sign, limits)."""
    total = record.get(F_TOTAL_COST) if record is not None else None
    if isinstance(total, int) and not isinstance(total, bool):
        return Decimal(total)
    return total if isinstance(total, Decimal) else None


def _cost_ratio(usage_cost: Decimal | None, total: Decimal | None) -> float | None:
    """`usage.cost / total_cost`, both the aggregator's own figures (credits over USD), for
    information only: computed in Decimal, converted at the end. Always finite: the usage cost
    is at most `MAX_CAP` and a non-zero valid total at least 1e-12, so the ratio is at most 1e16."""
    if usage_cost is None or total is None or not amount_ok(total) or total == 0:
        return None
    return float(MONEY_CONTEXT.divide(usage_cost, total))


@dataclass
class _Run:
    plan: ProbePlan
    shape: ProbeShape
    snapshot: CatalogueSnapshot
    transport: Transport
    budget: Budget
    headers: dict[str, str]
    now: Callable[[], datetime]
    sleep: Callable[[float], None]
    rng: random.Random
    endpoints: dict[str, CatalogueEndpoint]
    run_id: str
    records: list[CallRecord] = field(default_factory=list)
    posts: int = 0
    attempts: list[str] = field(default_factory=list)
    no_route: list[str] = field(default_factory=list)
    dropped: set[tuple[str, str]] = field(default_factory=set)
    pending: str | None = None

    def settle(self, attempt: str, charge: Decimal | None, *, byok: bool = False) -> Settled:
        """Settle once; `pending` is cleared only after the budget has the result."""
        result = self.budget.settle(attempt, charge, byok=byok)
        self.pending = None
        return result

    def unresolved(self) -> int:
        """This run's attempts left unresolved, read from the budget (the one record of them)."""
        return sum(self.budget.state(a) == "unresolved" for a in self.attempts)

    def call(self, call: PlannedCall) -> tuple[Kind, LookupStop | None]:
        """One reserved call: POST, lookup, record, settlement. Returns how the POST ended, and
        a stop the generation lookup met."""
        endpoint = self.endpoints[call.tag]
        messages = render(self.shape, call.index, make_nonce(self.rng))
        body: dict[str, Any] = {
            F_MODEL: self.plan.model,
            "messages": messages,
            **wire_fields(self.shape),
            "stream": False,
            "provider": {
                "order": [call.tag],
                "allow_fallbacks": False,
                "require_parameters": call.arm == STRICT_ARM,
                "max_price": max_price(endpoint),
            },
        }
        started = self.now()
        # Counted immediately before the request: a POST that was never started is not one.
        self.budget.note_post()
        self.posts += 1
        try:
            resp: HttpResponse | None = self.transport.post(CHAT_PATH, body, headers=self.headers)
        except TransportFailure:
            resp = None
        finished = self.now()
        kind = _kind(resp)
        data = resp.body if resp is not None else None

        rid = _response_id(data)
        # Claimed on the command's budget: one id is never looked up, settled or recorded twice
        # across every run of the command, whatever happened to its first attempt.
        duplicate = rid is not None and not self.budget.claim_id(rid)
        record: dict[str, Any] | None = None
        lookup_stop: LookupStop | None = None
        if rid is not None and not duplicate and kind in ("ok", "failed"):
            record, lookup_stop = _lookup(self.transport, rid, self.sleep)
        record_id = record.get(F_GEN_ID) if record is not None else None
        if isinstance(record_id, str) and GENERATION_ID.fullmatch(record_id) and record_id != rid:
            duplicate = not self.budget.claim_id(record_id) or duplicate

        response_model = data.get(F_MODEL) if isinstance(data, dict) else None
        ident = _identity(record, rid, response_model, self.plan.model, call.tag, self.snapshot)
        total = _total_cost(record)
        usage = data.get(F_USAGE) if isinstance(data, dict) else None
        usage_cost = _usage_cost(usage)
        # BYOK aside, but known: a record without a bool `is_byok` cannot establish the fee.
        settles = ident.verified and ident.byok is not None and not duplicate and total is not None

        self.records.append(
            self._record(
                call,
                endpoint,
                kind=kind,
                data=data,
                rid=None if duplicate else rid,
                duplicate=duplicate,
                confirmed=ident.confirmed and not duplicate,
                collected_at=finished,
                latency=finished - started,
                probe_attrs={
                    "prompt_hash": hashlib.sha256(dumps_json(messages).encode()).hexdigest()[
                        :PROMPT_HASH_CHARS
                    ],
                    "observed": ident.observed,
                    "byok": ident.byok,
                    "usage_cost": None if usage_cost is None else decimal_text(usage_cost),
                    "cost_ratio": _cost_ratio(usage_cost, total) if settles else None,
                    "no_route": kind == "no_route",
                },
            )
        )
        self.settle(call.attempt, total if settles else None, byok=ident.byok is True)
        return kind, lookup_stop

    def _record(
        self,
        call: PlannedCall,
        endpoint: CatalogueEndpoint,
        *,
        kind: Kind,
        data: Any,
        rid: str | None,
        duplicate: bool,
        confirmed: bool,
        collected_at: datetime,
        latency: timedelta,
        probe_attrs: dict[str, Attr],
    ) -> CallRecord:
        if rid is not None:
            call_id, synthesised = rid, False
        else:
            prefix = DUP_PREFIX if duplicate else SYN_PREFIX
            call_id, synthesised = f"{prefix}{self.run_id}-{call.attempt}", True
        choice = _choice(data) if kind == "ok" else None
        message: dict[str, Any] = choice[F_MESSAGE] if choice is not None else {}
        usage = data.get(F_USAGE) if choice is not None else None
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get(F_COMPLETION_TOKENS_DETAILS)
        details = details if isinstance(details, dict) else {}
        content = message.get(F_CONTENT)
        finish = choice.get(F_FINISH_REASON) if choice is not None else None
        reasoning = message.get(F_REASONING)
        reasoning_details = message.get(F_REASONING_DETAILS)
        shape = self.shape
        return CallRecord(
            call_id=call_id,
            call_id_synthesised=synthesised,
            collected_at=collected_at,
            model=self.plan.model,
            endpoint=call.tag,
            provider=endpoint.provider_name,
            endpoint_confirmed=confirmed,
            response_format=shape.response_format,
            schema_sent=shape.schema,
            max_tokens=shape.max_tokens,
            expected_length=shape.expected_length,
            reasoning=ReasoningSetting(enabled=False, encoding=shape.reasoning_encoding),
            reasoning_mandatory=None,
            literal_think_tags_requested=shape.literal_think_tags_requested,
            streaming=False,
            tools=False,
            stop=None,
            status=STATUS_OK if kind == "ok" else STATUS_ERROR,
            error_source=None if kind == "ok" else "aggregator",
            completion_tokens=_count(usage.get(F_COMPLETION_TOKENS)),
            reasoning_tokens=_count(details.get(F_REASONING_TOKENS)),
            prompt_tokens=_count(usage.get(F_PROMPT_TOKENS)),
            # A probe saw the whole message: a choice without text is an empty answer.
            content=None if choice is None else (content if isinstance(content, str) else ""),
            reasoning_text_present=(
                None
                if choice is None
                else (isinstance(reasoning, str) and bool(reasoning))
                or (isinstance(reasoning_details, list) and bool(reasoning_details))
            ),
            finish_reason=finish if isinstance(finish, str) else None,
            supported_parameters=endpoint.supported_parameters,
            latency_ms=max(0, latency // timedelta(milliseconds=1)),
            temperature=None,
            seed=None,
            system_prompt=shape.system is not None,
            arm=call.arm,
            source="openrouter",
            probe_attrs=probe_attrs,
        )

    def loop(self) -> str | None:
        """Every planned call in order; the reason the run stopped early, or None."""
        for call in self.plan.planned:
            if (call.tag, call.arm) in self.dropped:
                continue
            if self.posts:
                self.sleep(self.rng.uniform(0, MAX_GAP_S))
            reservation = cast(Decimal, call.reservation)  # never None: see `_endpoints`
            self.pending = call.attempt  # set first: an interrupt inside reserve is covered
            if not self.budget.reserve(call.attempt, reservation):
                self.pending = None
                return self.budget.stopped or STOP_CAP
            self.attempts.append(call.attempt)
            kind, lookup_stop = self.call(call)
            if lookup_stop is not None:  # a POST is out: a stop with the spend, never a refusal
                reason = STOP_RATE if lookup_stop == "rate" else STOP_ACCOUNT
                self.budget.stop(reason)
                return reason
            if kind == "no_route":
                self.dropped.add((call.tag, call.arm))
                if call.tag not in self.no_route:
                    self.no_route.append(call.tag)
            elif kind == "account":
                self.budget.stop(STOP_ACCOUNT)
                if self.budget.posts == 1:  # the command's first POST: nothing else went out
                    raise RefusedError(STOP_ACCOUNT)
                return STOP_ACCOUNT
            elif kind == "rate":
                self.budget.stop(STOP_RATE)
                return STOP_RATE
        return None


def _endpoints(
    plan: ProbePlan, shape: ProbeShape, snapshot: CatalogueSnapshot
) -> dict[str, CatalogueEndpoint]:
    """The catalogue endpoint of every planned tag; `ValueError` before any POST when the plan
    is not a paid plan for this snapshot and shape."""
    if plan.model != snapshot.model or plan.snapshot_ref != snapshot.ref():
        raise ValueError("the plan was made for another catalogue snapshot")
    if plan.shape_name != shape.name or plan.shape_digest != shape_digest(shape):
        raise ValueError("the plan was made for another shape")
    if plan.dry_run or any(e.paid_problem is not None for e in plan.endpoints):
        raise ValueError("a dry run plan, or one with a paid problem, makes no call")
    by_tag = {e.tag: e for e in snapshot.endpoints}
    out: dict[str, CatalogueEndpoint] = {}
    for call in plan.planned:
        if call.reservation is None or call.input_bound is None:
            raise ValueError("a planned call has no reservation")
        if call.arm not in ARMS:
            raise ValueError("a planned call has an unknown arm")
        endpoint = by_tag.get(call.tag)
        if endpoint is None:
            raise ValueError("a planned call names an endpoint not in the snapshot")
        max_price(endpoint)  # raises ValueError when no routing ceiling can be sent
        out[call.tag] = endpoint
    return out


def run_probe(
    plan: ProbePlan,
    shape: ProbeShape,
    snapshot: CatalogueSnapshot,
    *,
    transport: Transport,
    budget: Budget,
    attribution: bool,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    rng: random.Random,
    run_id: str | None = None,
) -> ProbeOutcome:
    """The paid runner's entry, reached by `probe` and by `watch` liveness. In 0.1 it refuses
    every call, before any request: whatever the transport (the shipped class, a subclass, any
    object with `post`) and whatever the prerequisites. The check is a constant: no argument,
    environment variable or setting reopens it. `_execute_probe` is the logic below it."""
    raise RefusedError(f"{NO_PAID}: {NO_PAID_RELEASE}")


def _execute_probe(
    plan: ProbePlan,
    shape: ProbeShape,
    snapshot: CatalogueSnapshot,
    *,
    transport: Transport,
    budget: Budget,
    attribution: bool,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    rng: random.Random,
    run_id: str | None = None,
) -> ProbeOutcome:
    """Run the plan's calls in order, sequentially (the `Budget` is single-threaded).

    Response and generation ids are claimed on the command's `Budget` (`claim_id`), so a later
    attempt of any run of the command that reuses one stays unresolved under
    `dup-<run>-<attempt>`. A call without a usable response id is recorded as
    `syn-<run>-<attempt>`; `<run>` is `run_id`, by default a fresh uuid4 (32 hex characters),
    never drawn from `rng`, so independent runs never share one.

    Refused before any POST (`ValueError`): a plan for another snapshot or shape (its digest),
    a dry-run plan, a planned call without a reservation. Stops: a refused reservation
    (`"cap reached"`, or the budget's own stop reason); 401/402 on a POST (`RefusedError` when
    it is the command's first POST, counted on the budget over every run; else a stopped
    outcome); 429 on a POST, and 429 or 401/402 on a generation lookup (a stopped outcome, the
    call unresolved); `KeyboardInterrupt`, or `SystemExit` from a SIGTERM handler the caller
    installed: re-raised when the command has dispatched no POST yet (nothing was sent: the
    caller's refusal), else `"interrupted"` (the call in flight gets no record and stays
    unresolved). Every stop also stops the budget, so a command's later runs stop too; so
    does any unexpected exception (`"internal error"`), which is re-raised.
    403/404 drop the rest of that endpoint and arm. Completion: stopped (that reason, or the
    budget's stop reason when it stopped during the run), else partial `"spend unresolved"`
    when any attempt stayed unresolved, else complete."""
    endpoints = _endpoints(plan, shape, snapshot)
    run = _Run(
        plan=plan,
        shape=shape,
        snapshot=snapshot,
        transport=transport,
        budget=budget,
        headers=headers_for(attribution),
        now=now,
        sleep=sleep,
        rng=rng,
        endpoints=endpoints,
        # Apart from `rng`: one seed must never give two runs one id.
        run_id=uuid.uuid4().hex if run_id is None else run_id,
    )
    try:
        stop = run.loop()
    except (KeyboardInterrupt, SystemExit):
        budget.stop(STOP_INTERRUPTED)
        if budget.posts == 0:
            raise  # nothing was dispatched: the caller's interrupt (a refusal)
        stop = STOP_INTERRUPTED
    except RefusedError:
        raise  # 401/402 on the command's first POST: the budget is already stopped
    except Exception:
        budget.stop(STOP_INTERNAL)  # a caller that goes on to another run makes no more POSTs
        raise
    finally:
        # Interrupted with a reservation open (in flight or not yet sent): keep it unresolved.
        if run.pending is not None and budget.state(run.pending) == "open":
            run.settle(run.pending, None)
    reason = stop or budget.stopped
    if reason is not None:
        completion = Completion(status=CompletionStatus.stopped, reason=reason)
    elif run.unresolved():
        completion = Completion(status=CompletionStatus.partial, reason=UNRESOLVED)
    else:
        completion = Completion(status=CompletionStatus.complete, reason=None)
    return ProbeOutcome(
        records=tuple(run.records),
        completion=completion,
        posts=run.posts,
        no_route=tuple(run.no_route),
        run_id=run.run_id,
    )
