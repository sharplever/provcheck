"""Money: the proven input bound, the routing ceilings, the reservation and one budget, offline."""

from __future__ import annotations

import ast
import dataclasses
from datetime import UTC, datetime
from decimal import Decimal, DivisionByZero, Inexact, InvalidOperation, Overflow, Rounded
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from provcheck import money
from provcheck.catalogue import CatalogueEndpoint, CatalogueSnapshot, parse_catalogue
from provcheck.errors import InputError
from provcheck.money import (
    MONEY_CONTEXT,
    SHIPPED_PREREQUISITES,
    BoundProof,
    Budget,
    Message,
    PaidPrerequisites,
    Spend,
    input_bound,
    max_price,
    paid_problem,
    parse_cap,
    reservation,
)

Z = Decimal(0)
MODEL = "labx/alpha-70b"
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
PROOF = BoundProof(
    tokenizer="Other",
    framing_tokens_per_request=64,
    framing_tokens_per_message=16,
    source="synthetic",
)
VERIFIED = PaidPrerequisites(
    bounds={"Other": PROOF},
    routing_slug_verified=True,
    max_price_verified=True,
    identity_vocab_verified=True,
    schema_wrapper_verified=True,
)


def snapshot(
    pricing: dict[str, Any] | None = None,
    *,
    max_completion: int | None = 8192,
    tokenizer: str | None = "Other",
) -> CatalogueSnapshot:
    entry: dict[str, Any] = {
        "tag": "acme",
        "provider_name": "Acme",
        "service_tier": None,
        "max_completion_tokens": max_completion,
    }
    if pricing is not None:
        entry["pricing"] = pricing
    data = {
        "data": {
            "id": MODEL,
            "architecture": {"tokenizer": tokenizer},
            "endpoints": [entry],
        }
    }
    return parse_catalogue(MODEL, data, fetched_at=NOW)


def endpoint(pricing: dict[str, Any] | None = None, **kw: Any) -> CatalogueEndpoint:
    if pricing is None:
        pricing = {"prompt": "0.000001", "completion": "0.000004"}
    return snapshot(pricing, **kw).endpoints[0]


@dataclasses.dataclass(frozen=True)
class Shape:
    response_format: str = "none"


# --- the worked example ----------------------------------------------------------------------


def test_worked_example() -> None:
    # roles 6 + 4 bytes, contents 490 + 500 bytes: 1 000 bytes in all
    messages: list[Message] = [
        {"role": "system", "content": "s" * 490},
        {"role": "user", "content": "u" * 500},
    ]
    bound = input_bound(messages, schema=None, proof=PROOF)
    assert bound == 1096  # 1 000 + 64 + 16 x 2
    ep = endpoint()
    assert max_price(ep) == {
        "prompt": Decimal("1"),
        "completion": Decimal("4"),
        "request": Decimal("0"),
    }
    assert reservation(ep, bound) == Decimal("0.033864")


def test_input_bound_counts_utf8_bytes_and_the_wire_schema() -> None:
    messages: list[Message] = [{"role": "user", "content": "é"}]  # 2 UTF-8 bytes
    assert input_bound(messages, schema=None, proof=PROOF) == 4 + 2 + 64 + 16
    schema = {"type": "object", "title": "é"}
    # the wire form escapes non-ASCII: {"type":"object","title":"é"} is 34 bytes
    assert input_bound(messages, schema=schema, proof=PROOF) == 4 + 2 + 34 + 64 + 16


def test_input_bound_empty_and_bad_proof() -> None:
    assert input_bound([], schema=None, proof=PROOF) == 64
    with pytest.raises(ValueError):
        BoundProof("Other", -1, 0, "x")
    with pytest.raises(ValueError):
        BoundProof("", 0, 0, "x")
    with pytest.raises(ValueError):
        BoundProof("Other", True, 0, "x")


# --- max_price and the reservation ---------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {"input_cache_read": "0.0000001"},
        {"input_cache_write": "0.0000001"},
        {"internal_reasoning": "0.000004"},
    ],
)
def test_cache_or_reasoning_price_not_computable(extra: dict[str, str]) -> None:
    ep = endpoint({"prompt": "0.000001", "completion": "0.000004", **extra})
    assert ep.pricing is not None and not ep.pricing.bounded
    assert reservation(ep, 100) is None
    with pytest.raises(ValueError):
        max_price(ep)


def test_zero_cache_price_still_computable() -> None:
    ep = endpoint({"prompt": "0.000001", "completion": "0.000004", "input_cache_read": "0"})
    assert reservation(ep, 1096) == Decimal("0.033864")


def test_no_pricing_or_no_max_completion_not_computable() -> None:
    bare = snapshot(None).endpoints[0]
    assert bare.pricing is None
    assert reservation(bare, 100) is None
    with pytest.raises(ValueError):
        max_price(bare)
    assert reservation(endpoint(max_completion=None), 100) is None


def test_request_price_is_reserved_once() -> None:
    ep = endpoint({"prompt": "0.000001", "completion": "0.000004", "request": "0.0005"})
    assert max_price(ep)["request"] == Decimal("0.0005")
    assert reservation(ep, 1096) == Decimal("0.034364")


def test_reservation_from_serialised_ceilings() -> None:
    ep = endpoint()
    assert ep.pricing is not None
    # 13 places: never through the catalogue, but the ceiling must still round up
    fine = dataclasses.replace(
        ep,
        pricing=dataclasses.replace(
            ep.pricing,
            input_rate=Decimal("0.0000010000001"),
            output_rate=Decimal("0.0000040000001"),
            request=Decimal("0.0000000000001"),
        ),
    )
    ceilings = max_price(fine)
    assert ceilings == {
        "prompt": Decimal("1.000001"),
        "completion": Decimal("4.000001"),
        "request": Decimal("0.000000000001"),
    }
    got = reservation(fine, 1096)
    exact_rates = 1096 * Decimal("0.0000010000001") + 8192 * Decimal("0.0000040000001")
    assert got == Decimal("0.033864009289")  # 1096 x 1.000001e-6 + 8192 x 4.000001e-6 + 1e-12
    assert got is not None and got > exact_rates


def test_magnitude_bounds() -> None:
    for price in ("0.02", "1e400"):
        ep = endpoint({"prompt": price, "completion": "0.000004"})
        assert reservation(ep, 100) is None
    ep = endpoint()
    assert ep.pricing is not None
    # a hand-built Pricing that claims to be bounded is still checked
    loud = dataclasses.replace(
        ep, pricing=dataclasses.replace(ep.pricing, output_rate=Decimal("0.02"))
    )
    assert reservation(loud, 100) is None
    with pytest.raises(ValueError):
        max_price(loud)
    negative = dataclasses.replace(
        ep, pricing=dataclasses.replace(ep.pricing, request=Decimal("-0.001"))
    )
    assert reservation(negative, 100) is None
    assert reservation(ep, 10**8) is not None
    assert reservation(ep, 10**8 + 1) is None
    assert reservation(endpoint(max_completion=10**8 + 1), 1) is None
    for bad in (-1, True, 1.0):
        with pytest.raises(ValueError):
            reservation(ep, bad)  # type: ignore[arg-type]


# --- paid prerequisites ------------------------------------------------------------------------


def test_shipped_prerequisites_refuse_paid() -> None:
    assert SHIPPED_PREREQUISITES.bounds == {}
    assert paid_problem(SHIPPED_PREREQUISITES, snapshot(), Shape()) == money.NO_BOUND
    assert money.NO_BOUND == "billable bound not proven for this tokenizer"
    assert not any(
        (
            SHIPPED_PREREQUISITES.routing_slug_verified,
            SHIPPED_PREREQUISITES.max_price_verified,
            SHIPPED_PREREQUISITES.identity_vocab_verified,
            SHIPPED_PREREQUISITES.schema_wrapper_verified,
        )
    )


def test_paid_problem_order() -> None:
    snap = snapshot()
    schema_shape = Shape("json_schema")
    assert paid_problem(VERIFIED, snap, schema_shape) is None
    assert paid_problem(VERIFIED, snapshot(tokenizer=None), Shape()) == money.NO_BOUND
    other = dataclasses.replace(
        VERIFIED, bounds={"Other": dataclasses.replace(PROOF, tokenizer="X")}
    )
    assert paid_problem(other, snap, Shape()) == money.NO_BOUND
    steps = [
        ("routing_slug_verified", "routing not verified"),
        ("max_price_verified", "max_price not verified"),
        ("identity_vocab_verified", "identity vocabulary not verified"),
        ("schema_wrapper_verified", "schema wrapper not verified"),
    ]
    prereq = VERIFIED
    for name, _ in steps:
        off: dict[str, Any] = {name: False}
        prereq = dataclasses.replace(prereq, **off)
    for name, reason in steps:
        assert paid_problem(prereq, snap, schema_shape) == reason
        on: dict[str, Any] = {name: True}
        prereq = dataclasses.replace(prereq, **on)
    no_wrapper = dataclasses.replace(VERIFIED, schema_wrapper_verified=False)
    assert paid_problem(no_wrapper, snap, Shape("json_mode")) is None
    assert paid_problem(no_wrapper, snap, Shape("none")) is None


# --- the budget -----------------------------------------------------------------------------


def test_reserve_release() -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.4"))
    assert b.spend().reserved == Decimal("0.4")
    assert b.settle("m#1", Decimal("0.1")) == "confirmed"
    s = b.spend()
    assert (s.confirmed, s.reserved, s.unresolved) == (Decimal("0.1"), Z, Z)
    assert b.reserve("m#2", Decimal("0.9"))
    assert b.settle("m#2", Decimal("0")) == "confirmed"
    assert b.spend().reserved == 0
    assert b.stopped is None


def test_reserve_refused_over_cap() -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.6"))
    assert not b.reserve("m#2", Decimal("0.5"))
    assert b.reserve("m#3", Decimal("0.4"))
    assert b.stopped is None  # a refused reservation does not stop the budget
    assert b.spend().reserved == Decimal("1.0")


def test_unresolved_stays_reserved() -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.6"))
    assert b.settle("m#1", None) == "unresolved"
    s = b.spend()
    assert (s.reserved, s.unresolved, s.confirmed) == (Decimal("0.6"), Decimal("0.6"), Z)
    assert not b.reserve("m#2", Decimal("0.5"))
    with pytest.raises(ValueError):
        b.settle("m#1", Decimal("0.1"))  # once per attempt


@pytest.mark.parametrize(
    "charge",
    [
        Decimal("-0.1"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("-Infinity"),
        Decimal("0.0000000000001"),  # 13 places, within the reservation
        Decimal("0.4999999999999"),  # 13 places, within the reservation
        0.1,
        1,
        True,
        "0.1",
    ],
)
def test_invalid_charge_is_unresolved(charge: Any) -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.5"))
    assert b.settle("m#1", charge) == "unresolved"
    assert b.spend().unresolved == Decimal("0.5")
    assert b.stopped is None


def test_bound_exceeded_stops_budget() -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.1"))
    assert b.reserve("m#2", Decimal("0.1"))
    assert b.settle("m#1", Decimal("0.2")) == "bound_exceeded"
    assert b.stopped == money.STOP_BOUND
    s = b.spend()
    assert (s.confirmed, s.reserved) == (Decimal("0.2"), Decimal("0.1"))
    assert not b.reserve("m#3", Decimal("0.01"))
    assert not b.reserve("m#4", Decimal("0"))
    assert b.settle("m#2", Decimal("0.05")) == "confirmed"  # in-flight calls still settle


@pytest.mark.parametrize(
    ("cap", "reserve", "charge", "reason"),
    [
        ("1", "0.5", "5.0000000000001", money.STOP_OVER_CAP),
        ("1", "0.033864", "0.0400000000001", money.STOP_BOUND),
        ("1", "0.1", "0.1000000000001", money.STOP_BOUND),
        ("1", "0.5", "Infinity", money.STOP_OVER_CAP),
        ("1", "0.5", "10000.0000000000001", money.STOP_OVER_CAP),
    ],
)
def test_an_invalid_overcharge_stops_the_budget_and_stays_unresolved(
    cap: str, reserve: str, charge: str, reason: str
) -> None:
    """Above its reservation but not a valid amount (13+ places, infinite): the budget stops,
    nothing is booked, and the reservation stays open as unresolved."""
    b = Budget(Decimal(cap))
    assert b.reserve("m#1", Decimal(reserve))
    assert b.settle("m#1", Decimal(charge), byok=True) == "unresolved"
    assert b.stopped == reason
    s = b.spend()
    assert (s.confirmed, s.byok_subtotal) == (Z, Z)
    assert s.reserved == s.unresolved == Decimal(reserve)
    assert not s.over_limit
    assert not b.reserve("m#2", Decimal("0"))


@pytest.mark.parametrize("charge", ["10000.000000000001", "1e400"])
def test_a_valid_charge_above_the_limit_is_flagged_not_booked(charge: str) -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.5"))
    assert b.settle("m#1", Decimal(charge), byok=True) == "bound_exceeded"
    assert b.stopped == money.STOP_OVER_CAP
    s = b.spend()
    assert s.over_limit
    assert (s.confirmed, s.byok_subtotal, s.reserved) == (Z, Z, Z)
    assert not b.reserve("m#2", Decimal("0"))


def test_reserve_above_max_cap_refused() -> None:
    b = Budget(Decimal("10000"))
    assert not b.reserve("m#1", Decimal("10000.000000000001"))
    assert not b.reserve("m#2", Decimal("1E+999999"))
    assert b.reserve("m#3", Decimal("10000"))
    assert b.stopped is None


def test_cap_and_stopped_read_only() -> None:
    b = Budget(Decimal("1"))
    with pytest.raises(AttributeError):
        b.cap = Decimal("2")  # type: ignore[misc]
    with pytest.raises(AttributeError):
        b.stopped = "x"  # type: ignore[misc]
    assert b.cap == Decimal("1") and b.stopped is None


def test_stop_by_reason_keeps_the_first() -> None:
    b = Budget(Decimal("1"))
    b.stop("rate limited")
    b.stop("other")
    assert b.stopped == "rate limited"
    assert not b.reserve("m#1", Decimal("0.1"))


def test_attempt_id_reuse_refused() -> None:
    b = Budget(Decimal("1"))
    assert b.reserve("m#1", Decimal("0.1"))
    with pytest.raises(ValueError):
        b.reserve("m#1", Decimal("0.1"))
    assert not b.reserve("m#2", Decimal("5"))
    with pytest.raises(ValueError):
        b.reserve("m#2", Decimal("0.1"))  # a refused attempt still used its id
    with pytest.raises(ValueError):
        b.settle("m#2", Decimal("0"))  # never reserved
    with pytest.raises(ValueError):
        b.settle("m#9", Decimal("0"))


def test_byok_fee_counts_toward_cap() -> None:
    b = Budget(Decimal("0.05"))
    assert b.reserve("m#1", Decimal("0.03"))
    assert b.settle("m#1", Decimal("0.03"), byok=True) == "confirmed"
    assert not b.reserve("m#2", Decimal("0.03"))
    s = b.spend()
    assert (s.confirmed, s.byok_subtotal, s.reserved) == (Decimal("0.03"), Decimal("0.03"), Z)


def test_verified_overcharge_stops_budget() -> None:
    cap = Decimal("1")
    b = Budget(cap)
    assert b.reserve("m#1", Decimal("0.5"))
    assert b.settle("m#1", cap + Decimal("0.01")) == "bound_exceeded"
    assert b.stopped == "verified charge exceeds the cap"
    assert b.spend().confirmed == Decimal("1.01")
    assert not b.spend().over_limit
    assert not b.reserve("m#2", Decimal("0.01"))

    b = Budget(cap)
    assert b.reserve("m#1", Decimal("0.5"))
    assert b.reserve("m#2", Decimal("0.1"))
    assert b.settle("m#1", Decimal("1e5"), byok=True) == "bound_exceeded"
    assert b.stopped == "verified charge exceeds the cap"
    s = b.spend()
    assert s.over_limit
    assert (s.confirmed, s.byok_subtotal, s.reserved) == (Z, Z, Decimal("0.1"))
    assert not b.reserve("m#3", Decimal("0.01"))
    assert b.settle("m#2", Decimal("1e400")) == "bound_exceeded"  # huge, never unresolved
    assert b.spend().confirmed == 0


def test_budget_refuses_bad_cap_and_amounts() -> None:
    for cap in (Decimal(0), Decimal("-1"), Decimal("10000.01"), Decimal("NaN"), 1, 1.0):
        with pytest.raises(ValueError):
            Budget(cap)  # type: ignore[arg-type]
    b = Budget(Decimal("10000"))
    for amount in (Decimal("-1"), Decimal("NaN"), Decimal("1e-13"), 0.1, 1, True):
        with pytest.raises(ValueError):
            b.reserve("m#1", amount)  # type: ignore[arg-type]


OUTCOMES = st.sampled_from(["full", "part", "none", "open", "byok"])


@st.composite
def budget_runs(draw: st.DrawFn) -> tuple[Decimal, list[tuple[Decimal, str]]]:
    """A cap and steps whose first amount fits the cap; later amounts reach up to twice it."""
    cap = draw(st.decimals(min_value=Decimal("0.000001"), max_value=Decimal("10000"), places=6))
    first = draw(st.decimals(min_value=0, max_value=cap, places=12))
    rest = draw(
        st.lists(
            st.tuples(st.decimals(min_value=0, max_value=cap * 2, places=12), OUTCOMES),
            max_size=30,
        )
    )
    return cap, [(first, draw(OUTCOMES)), *rest]


@given(budget_runs())
def test_cap_holds_when_charges_within_reservations(
    run: tuple[Decimal, list[tuple[Decimal, str]]],
) -> None:
    cap, steps = run
    b = Budget(cap)
    granted = 0
    for i, (amount, outcome) in enumerate(steps):
        attempt = f"m#{i}"
        before = b.spend()
        fits = before.confirmed + before.reserved + amount <= cap
        assert b.reserve(attempt, amount) == fits  # granted exactly when it fits
        if not fits:
            continue
        granted += 1
        if outcome == "full":
            assert b.settle(attempt, amount) == "confirmed"
        elif outcome == "part":
            assert b.settle(attempt, (amount / 3).quantize(Decimal("1e-12"))) == "confirmed"
        elif outcome == "byok":
            assert b.settle(attempt, amount, byok=True) == "confirmed"
        elif outcome == "none":
            assert b.settle(attempt, None) == "unresolved"
        s = b.spend()
        assert s.confirmed + s.reserved <= cap
        assert s.unresolved <= s.reserved
        assert s.byok_subtotal <= s.confirmed
    assert b.stopped is None
    assert granted >= 1


# --- Spend and the cap flag -----------------------------------------------------------------


def test_spend_as_json() -> None:
    b = Budget(Decimal("2.50"))
    assert b.reserve("m#1", Decimal("0.033864"))
    assert b.reserve("m#2", Decimal("0.10"))
    assert b.settle("m#1", Decimal("0.0100"), byok=True) == "confirmed"
    assert b.settle("m#2", None) == "unresolved"
    assert b.spend().as_json() == {
        "cap": "2.5",
        "confirmed": "0.01",
        "reserved": "0.1",
        "unresolved": "0.1",
        "byok_subtotal": "0.01",
        "over_limit": "false",
        "currency": "USD",
        "scope": "aggregator spend as reserved",
    }
    assert Budget(Decimal("10000")).spend().as_json()["cap"] == "10000"


def test_spend_none_for_dry_run() -> None:
    assert Spend.none().as_json() == {
        "cap": "none",
        "confirmed": "0",
        "reserved": "0",
        "unresolved": "0",
        "byok_subtotal": "0",
        "over_limit": "false",
        "currency": "USD",
        "scope": "aggregator spend as reserved",
    }


@pytest.mark.parametrize(("text", "value"), [("2", "2"), ("0.5", "0.5"), ("10000", "10000")])
def test_parse_cap_accepts(text: str, value: str) -> None:
    assert parse_cap(text) == Decimal(value)
    assert parse_cap("1.000001") == Decimal("1.000001")


@pytest.mark.parametrize(
    "text",
    ["0", "-1", "1e3", "1E+3", "1e400", "nan", "inf", "0.0000001", "", " 1", "1.", ".5", "10000.5"],
)
def test_parse_cap_refuses(text: str) -> None:
    with pytest.raises(InputError) as exc:
        parse_cap(text)
    assert len(text) < 3 or text not in str(exc.value)  # the value is not echoed


# --- no float -------------------------------------------------------------------------------


def test_money_never_float() -> None:
    tree = ast.parse(Path(money.__file__).read_text("utf-8"))
    floats = [
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Constant) and isinstance(node.value, float))
        or (isinstance(node, ast.Name) and node.id == "float")
        or (isinstance(node, ast.Import | ast.ImportFrom) and _imports_math(node))
    ]
    assert floats == []
    # and a float operand never gets in: refused, or treated as unusable
    b = Budget(Decimal("1"))
    with pytest.raises(ValueError):
        b.reserve("m#1", 0.5)  # type: ignore[arg-type]
    assert b.reserve("m#2", Decimal("0.5"))
    assert b.settle("m#2", 0.5) == "unresolved"  # type: ignore[arg-type]
    got = reservation(endpoint(), 1096)
    assert type(got) is Decimal
    assert all(type(v) is Decimal for v in max_price(endpoint()).values())
    assert all(
        type(v) is Decimal for v in dataclasses.astuple(b.spend()) if not isinstance(v, bool)
    )


def _imports_math(node: ast.Import | ast.ImportFrom) -> bool:
    if isinstance(node, ast.ImportFrom):
        return node.module == "math"
    return any(alias.name == "math" for alias in node.names)


def test_money_context() -> None:
    assert MONEY_CONTEXT.prec == 40
    assert MONEY_CONTEXT.rounding == "ROUND_CEILING"
    for trapped in (InvalidOperation, Overflow, DivisionByZero):
        assert MONEY_CONTEXT.traps[trapped]
    for quiet in (Inexact, Rounded):
        assert not MONEY_CONTEXT.traps[quiet]


# --- public helpers and the command's seen ids --------------------------


def test_claim_id_is_once_per_command() -> None:
    b = Budget(Decimal("1"))
    assert b.claim_id("gen-1") is True
    assert b.claim_id("gen-2") is True
    assert b.claim_id("gen-1") is False
    assert b.claim_id("gen-1") is False
    with pytest.raises(ValueError):
        b.claim_id("")


def test_claim_id_survives_a_stop() -> None:
    b = Budget(Decimal("1"))
    assert b.claim_id("gen-1")
    b.stop("rate limited")
    assert b.claim_id("gen-1") is False
    assert b.claim_id("gen-2") is True


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        (Decimal("0"), True),
        (Decimal("0.000000000001"), True),
        (Decimal("0.0000000000001"), False),
        (Decimal("-1"), False),
        (Decimal("Infinity"), False),
        (1, False),
        (None, False),
    ],
)
def test_amount_ok_is_public(value: Any, ok: bool) -> None:
    assert money.amount_ok(value) is ok


@pytest.mark.parametrize(
    ("amount", "text"),
    [(Decimal(0), "0"), (Decimal("1.500"), "1.5"), (Decimal("1E+2"), "100"), (Decimal("2"), "2")],
)
def test_decimal_text_is_public(amount: Decimal, text: str) -> None:
    assert money.decimal_text(amount) == text
