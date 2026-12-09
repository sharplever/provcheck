"""Money: the proven input bound, the routing-time ceilings, the reservation, one budget.

Every amount is a `Decimal` and every operation runs in `MONEY_CONTEXT`; no float enters the
arithmetic here (the `max_price` wire value becomes a JSON number in `net.http.dumps_json`).
Operands are bounded: a price is at most `MAX_PRICE_PER_TOKEN` USD per token, a token count at
most `MAX_TOKENS`, a cap at most `MAX_CAP` USD. Paid calls need `PaidPrerequisites`; the shipped
ones refuse every paid call until each prerequisite has been verified against the aggregator.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import (
    ROUND_CEILING,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
)
from typing import Any, Literal, Protocol, TypedDict

from provcheck.catalogue import (
    MAX_DECIMAL_PLACES,
    MAX_PRICE_PER_TOKEN,
    CatalogueEndpoint,
    CatalogueSnapshot,
)
from provcheck.errors import InputError
from provcheck.net.http import dumps_json
from provcheck.net.verify import F_PRICE_COMPLETION, F_PRICE_PROMPT, F_PRICE_REQUEST

MONEY_CONTEXT = Context(
    prec=40, rounding=ROUND_CEILING, traps=[InvalidOperation, Overflow, DivisionByZero]
)
# The catalogue applies one 0.01 ceiling to every live price key, the per-request price included.
MAX_PRICE_PER_REQUEST = MAX_PRICE_PER_TOKEN
MAX_TOKENS = 10**8
MAX_CAP = Decimal(10000)
PER_MILLION = Decimal(10**6)
# The wire precision of `max_price`: token ceilings in USD per million, the request in USD.
TOKEN_CEILING_QUANTUM = Decimal("0.000001")
AMOUNT_QUANTUM = Decimal(1).scaleb(-MAX_DECIMAL_PLACES)
CAP_PLACES = 6

NO_PAID = "paid calls are not available"  # followed by the `paid_problem` reason
NO_PAID_RELEASE = "this release makes no paid call"
NO_BOUND = "billable bound not proven for this tokenizer"
NO_ROUTING = "routing not verified"
NO_MAX_PRICE = "max_price not verified"
NO_IDENTITY_VOCAB = "identity vocabulary not verified"
NO_SCHEMA_WRAPPER = "schema wrapper not verified"

STOP_OVER_CAP = "verified charge exceeds the cap"
STOP_BOUND = "verified charge exceeds its reservation"

CURRENCY = "USD"
SCOPE = "aggregator spend as reserved"

_CAP = re.compile(rf"[0-9]+(?:\.[0-9]{{1,{CAP_PLACES}}})?", re.ASCII)


class Message(TypedDict):
    role: str
    content: str


def _count_ok(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def amount_ok(value: object) -> bool:
    """A valid amount: a `Decimal`, finite, >= 0, at most 12 decimal places."""
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        return False
    _sign, digits, raw_exp = value.as_tuple()
    extra = -MAX_DECIMAL_PLACES - int(raw_exp)  # places beyond 12; each must be a trailing zero
    return extra <= 0 or not any(digits[-extra:])


# --- the proven bound and the paid prerequisites ---------------------------------------------


@dataclass(frozen=True)
class BoundProof:
    """A verified upper bound on the billable framing of one tokenizer: tokens added per request
    and per message on top of one token per UTF-8 byte of roles, contents and schema."""

    tokenizer: str
    framing_tokens_per_request: int
    framing_tokens_per_message: int
    source: str

    def __post_init__(self) -> None:
        if not self.tokenizer:
            raise ValueError("a bound proof names its tokenizer")
        if not (
            _count_ok(self.framing_tokens_per_request)
            and _count_ok(self.framing_tokens_per_message)
        ):
            raise ValueError("framing token counts are non-negative integers")


@dataclass(frozen=True)
class PaidPrerequisites:
    """`max_price_verified` covers its unit, its wire type and that it caps every billed
    component (V3, V14); `schema_wrapper_verified` is V15, `bounds` V16."""

    bounds: Mapping[str, BoundProof]
    routing_slug_verified: bool
    max_price_verified: bool
    identity_vocab_verified: bool
    schema_wrapper_verified: bool


SHIPPED_PREREQUISITES = PaidPrerequisites(
    bounds={},
    routing_slug_verified=False,  # VERIFY: V2
    max_price_verified=False,  # VERIFY: V3, V14
    identity_vocab_verified=False,  # VERIFY: V11, V12
    schema_wrapper_verified=False,  # VERIFY: V15
)


class ShapeLike(Protocol):
    """What `paid_problem` reads of a probe shape (`ProbeShape` satisfies it)."""

    @property
    def response_format(self) -> str: ...


def paid_problem(
    prereq: PaidPrerequisites, snapshot: CatalogueSnapshot, shape: ShapeLike
) -> str | None:
    """Why no paid call may be made for this model and shape, else `None`; one fixed reason."""
    proof = prereq.bounds.get(snapshot.tokenizer) if snapshot.tokenizer else None
    if proof is None or proof.tokenizer != snapshot.tokenizer:
        return NO_BOUND
    if not prereq.routing_slug_verified:
        return NO_ROUTING
    if not prereq.max_price_verified:
        return NO_MAX_PRICE
    if not prereq.identity_vocab_verified:
        return NO_IDENTITY_VOCAB
    if shape.response_format == "json_schema" and not prereq.schema_wrapper_verified:
        return NO_SCHEMA_WRAPPER
    return None


def input_bound(
    messages: Sequence[Message], *, schema: Mapping[str, Any] | None, proof: BoundProof
) -> int:
    """Billable input tokens at most: the UTF-8 bytes of every role and content, plus the schema
    as the wire writes it (`dumps_json`, ASCII-escaped), plus the proof's framing (V16)."""
    total = proof.framing_tokens_per_request
    for message in messages:
        total += len(message["role"].encode("utf-8")) + len(message["content"].encode("utf-8"))
        total += proof.framing_tokens_per_message
    if schema is not None:
        total += len(dumps_json(schema).encode("utf-8"))
    return total


# --- routing ceilings and the reservation ---------------------------------------------------


def _usable_rates(endpoint: CatalogueEndpoint) -> tuple[Decimal, Decimal, Decimal] | None:
    pricing = endpoint.pricing
    if pricing is None or not pricing.bounded:
        return None
    rates = (pricing.input_rate, pricing.output_rate, pricing.request)
    limits = (MAX_PRICE_PER_TOKEN, MAX_PRICE_PER_TOKEN, MAX_PRICE_PER_REQUEST)
    for rate, limit in zip(rates, limits, strict=True):
        # 13+ places are allowed here: the ceilings round them up
        if not isinstance(rate, Decimal) or not rate.is_finite() or rate < 0 or rate > limit:
            return None
    return rates


def max_price(endpoint: CatalogueEndpoint) -> dict[str, Decimal]:
    """The routing-time ceilings sent with a paid call, rounded up to the wire precision:
    prompt and completion in USD per million tokens (6 places), request in USD (12 places).
    `ValueError` when the endpoint's pricing is missing or unbounded: check `bounded` first."""
    rates = _usable_rates(endpoint)
    if rates is None:
        raise ValueError("no routing ceiling for an unbounded endpoint")
    prompt, completion, request = rates
    ctx = MONEY_CONTEXT
    return {  # VERIFY: V3, V14 (unit and wire type; paid calls off until verified)
        F_PRICE_PROMPT: ctx.multiply(prompt, PER_MILLION).quantize(
            TOKEN_CEILING_QUANTUM, rounding=ROUND_CEILING, context=ctx
        ),
        F_PRICE_COMPLETION: ctx.multiply(completion, PER_MILLION).quantize(
            TOKEN_CEILING_QUANTUM, rounding=ROUND_CEILING, context=ctx
        ),
        F_PRICE_REQUEST: request.quantize(AMOUNT_QUANTUM, rounding=ROUND_CEILING, context=ctx),
    }


def reservation(endpoint: CatalogueEndpoint, input_tokens: int) -> Decimal | None:
    """The most one call can cost, from the serialised `max_price` ceilings:
    input_tokens * prompt / 1e6 + max_completion_tokens * completion / 1e6 + request, rounded
    up to 12 places. `None` when not computable: unbounded or missing pricing, a null
    `max_completion_tokens`, or a token count above `MAX_TOKENS`."""
    if not _count_ok(input_tokens):
        raise ValueError("input tokens are a non-negative integer")
    out = endpoint.max_completion_tokens
    if out is None or input_tokens > MAX_TOKENS or out > MAX_TOKENS:
        return None
    if _usable_rates(endpoint) is None:
        return None
    ceilings = max_price(endpoint)
    ctx = MONEY_CONTEXT
    total = ctx.add(
        ctx.add(
            ctx.divide(ctx.multiply(Decimal(input_tokens), ceilings[F_PRICE_PROMPT]), PER_MILLION),
            ctx.divide(ctx.multiply(Decimal(out), ceilings[F_PRICE_COMPLETION]), PER_MILLION),
        ),
        ceilings[F_PRICE_REQUEST],
    )
    return total.quantize(AMOUNT_QUANTUM, rounding=ROUND_CEILING, context=ctx)


# --- the budget -----------------------------------------------------------------------------


def decimal_text(amount: Decimal) -> str:
    """A decimal string without exponent or trailing zeros."""
    if amount == 0:
        return "0"
    text = format(amount, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


@dataclass(frozen=True)
class Spend:
    """Totals in USD. `reserved` is every open reservation, in flight or unresolved;
    `unresolved` is the part of it whose charge could not be established; `byok_subtotal` is
    the part of `confirmed` billed as BYOK fees (reporting only). `over_limit`: a verified
    charge above `MAX_CAP` was not added to `confirmed`. `cap` is None for a dry run."""

    cap: Decimal | None
    confirmed: Decimal
    reserved: Decimal
    unresolved: Decimal
    byok_subtotal: Decimal
    over_limit: bool

    @classmethod
    def none(cls) -> Spend:
        """The spend of a run that makes no paid call (dry run): no cap, all totals zero."""
        zero = Decimal(0)
        return cls(None, zero, zero, zero, zero, over_limit=False)

    def as_json(self) -> dict[str, str]:
        return {
            "cap": "none" if self.cap is None else decimal_text(self.cap),
            "confirmed": decimal_text(self.confirmed),
            "reserved": decimal_text(self.reserved),
            "unresolved": decimal_text(self.unresolved),
            "byok_subtotal": decimal_text(self.byok_subtotal),
            "over_limit": "true" if self.over_limit else "false",
            "currency": CURRENCY,
            "scope": SCOPE,
        }


Settled = Literal["confirmed", "unresolved", "bound_exceeded"]
AttemptState = Literal["refused", "open", "unresolved", "settled"]


@dataclass(frozen=True)
class _Attempt:
    """One attempt's whole accounting, replaced in one assignment: `booked` is what it adds to
    `confirmed` (under `byok` also to the BYOK subtotal); `over_limit` a valid charge above
    `MAX_CAP` that was not booked. Every total is derived from these, so an interrupt between
    two steps can never leave a total that disagrees with its attempts."""

    amount: Decimal
    state: AttemptState
    booked: Decimal = Decimal(0)
    byok: bool = False
    over_limit: bool = False


class Budget:
    """One per command: every paid call of the command, across all models, reserves here first.

    Invariant while every verified charge stays within its reservation:
    `confirmed + reserved <= cap` (`reserved` includes unresolved reservations). A valid charge
    above its reservation is still booked, and stops the budget. `posts` counts the POSTs the
    command dispatched (`note_post`), so "the command's first POST" is known across runs.
    Single-threaded: the probe loop reserves and settles one call at a time, so there is no
    lock."""

    def __init__(self, cap: Decimal) -> None:
        if not amount_ok(cap) or cap == 0 or cap > MAX_CAP:
            raise ValueError("a cap is a decimal above 0 and at most 10000 USD")
        self._cap = cap
        self._stopped: str | None = None
        self._attempts: dict[str, _Attempt] = {}
        self._ids: set[str] = set()
        self._posts = 0

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def stopped(self) -> str | None:
        """Why the budget stopped, or None; set by `stop` or an overcharge, never cleared."""
        return self._stopped

    @property
    def posts(self) -> int:
        """POSTs the command dispatched so far, over every run."""
        return self._posts

    def note_post(self) -> None:
        """Count one POST, immediately before it is sent."""
        self._posts += 1

    def state(self, attempt: str) -> AttemptState | None:
        entry = self._attempts.get(attempt)
        return None if entry is None else entry.state

    def _sum(self, values: Sequence[Decimal]) -> Decimal:
        ctx = MONEY_CONTEXT
        total = Decimal(0)
        for value in values:
            total = ctx.add(total, value)
        return total

    def _open(self, *states: str) -> Decimal:
        return self._sum([a.amount for a in self._attempts.values() if a.state in states])

    def claim_id(self, call_id: str) -> bool:
        """Claim a response or generation id for this command: True the first time, False when
        an earlier attempt of the command (any model, any outcome) already saw it. Never
        cleared, a stop included, so one id is never settled or recorded twice."""
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("an id is non-empty text")
        if call_id in self._ids:
            return False
        self._ids.add(call_id)
        return True

    def stop(self, reason: str) -> None:
        """Stop the budget: no reservation succeeds afterwards. The first reason is kept."""
        if self._stopped is None:
            self._stopped = reason

    def reserve(self, attempt: str, amount: Decimal) -> bool:
        """Reserve `amount` for `attempt`; False when stopped or the cap would be passed.
        An id is used once per command, even when the reservation is refused."""
        if attempt in self._attempts:
            raise ValueError("attempt id already used in this command")
        if not amount_ok(amount):
            raise ValueError("a reservation is a valid amount")
        refused = self._stopped is not None or amount > self._cap  # never adds a huge amount
        if not refused:
            committed = MONEY_CONTEXT.add(self.confirmed(), self._open("open", "unresolved"))
            refused = MONEY_CONTEXT.add(committed, amount) > self._cap
        self._attempts[attempt] = _Attempt(amount, "refused" if refused else "open")
        return not refused

    def confirmed(self) -> Decimal:
        return self._sum([a.booked for a in self._attempts.values()])

    def settle(self, attempt: str, charge: Decimal | None, *, byok: bool = False) -> Settled:
        """Settle a reserved attempt once with its verified aggregator charge (a BYOK fee
        included, `byok=True`).

        Unresolved, the reservation kept: None, a non-`Decimal`, NaN, a negative charge, and
        any charge that is not a valid amount (more than 12 places, infinite); one of those
        above the reservation also stops the budget. A valid charge settles: booked, or, above
        10000 USD, flagged `over_limit` and not added; above the cap or the reservation it
        stops the budget. The stop comes first and the settlement is one assignment: an
        interrupt between them leaves the attempt open, which the caller settles unresolved."""
        entry = self._attempts.get(attempt)
        if entry is None or entry.state != "open":
            raise ValueError("attempt not reserved, or already settled")
        if (
            charge is None
            or not isinstance(charge, Decimal)
            or charge.is_nan()
            or charge < 0
            or not amount_ok(charge)
        ):
            if isinstance(charge, Decimal) and not charge.is_nan() and charge > entry.amount:
                self.stop(STOP_OVER_CAP if charge > self._cap else STOP_BOUND)
            self._attempts[attempt] = _Attempt(entry.amount, "unresolved")
            return "unresolved"
        over_limit = charge > MAX_CAP  # compared exactly, never rounded
        booked = (
            Decimal(0)
            if over_limit
            else charge.quantize(AMOUNT_QUANTUM, rounding=ROUND_CEILING, context=MONEY_CONTEXT)
        )
        if charge > self._cap:
            self.stop(STOP_OVER_CAP)
        elif charge > entry.amount:
            self.stop(STOP_BOUND)
        self._attempts[attempt] = _Attempt(
            entry.amount, "settled", booked=booked, byok=byok, over_limit=over_limit
        )
        return "bound_exceeded" if charge > entry.amount else "confirmed"

    def spend(self) -> Spend:
        attempts = list(self._attempts.values())
        return Spend(
            cap=self._cap,
            confirmed=self.confirmed(),
            reserved=self._open("open", "unresolved"),
            unresolved=self._open("unresolved"),
            byok_subtotal=self._sum([a.booked for a in attempts if a.byok]),
            over_limit=any(a.over_limit for a in attempts),
        )


def parse_cap(text: str) -> Decimal:
    """A `--cap` value: a plain decimal above 0 with at most 6 places, at most 10000 USD;
    else `InputError` (the value is not echoed)."""
    if not isinstance(text, str) or not _CAP.fullmatch(text):
        raise InputError("a cap must be a plain decimal with at most 6 decimal places")
    cap = Decimal(text)
    if cap == 0 or cap > MAX_CAP:
        raise InputError("a cap must be above 0 and at most 10000 USD")
    return cap
