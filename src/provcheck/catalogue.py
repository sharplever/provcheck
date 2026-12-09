"""One model's endpoint list from the aggregator catalogue, and the rules for endpoint identity.

Everything here is a pure function over a decoded response (floats are `Decimal`), plus one
`fetch_catalogue` that makes a single GET through the `Transport` seam. Field names come from
`provcheck.net.verify`. Nothing here prints: a catalogue string shown to a terminal must pass
through `text.ascii_only` and be cut to 120 characters at the printing site (the `probe`,
`select` and `watch` output). Error messages never echo a model id or a catalogue value
that failed validation.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from provcheck.core.tags import SEGMENT, is_tag
from provcheck.errors import InputError, RefusedError
from provcheck.net.http import Transport, TransportFailure
from provcheck.net.redact import error_summary
from provcheck.net.verify import (
    F_ARCHITECTURE,
    F_CAT_ID,
    F_CONTEXT_LENGTH,
    F_DATA,
    F_ENDPOINTS,
    F_MAX_COMPLETION_TOKENS,
    F_MAX_PROMPT_TOKENS,
    F_MODEL,
    F_PRICE_CACHE_READ,
    F_PRICE_CACHE_WRITE,
    F_PRICE_CACHE_WRITE_1H,
    F_PRICE_COMPLETION,
    F_PRICE_DISCOUNT,
    F_PRICE_IGNORED,
    F_PRICE_INTERNAL_REASONING,
    F_PRICE_OVERRIDES,
    F_PRICE_PROMPT,
    F_PRICE_REQUEST,
    F_PRICING,
    F_PROVIDER_NAME,
    F_QUANTIZATION,
    F_SERVICE_TIER,
    F_STATUS,
    F_SUPPORTED_PARAMETERS,
    F_TAG,
    F_TOKENIZER,
    F_UPTIME,
    SEG_ENDPOINTS,
    SEG_MODELS,
)

MAX_PRICE_PER_TOKEN = Decimal("0.01")
MAX_DECIMAL_PLACES = 12

# Not a catalogue field: whether `service_tier` was there (a null tier is present). Identity
# depends on it, so a change must diff even when the tier reads null both times.
SERVICE_TIER_PRESENT = "service_tier_present"

# The per-tag fields `normalise` emits, in order. A test pins this tuple to `STATE_VERSION`
# with a vector: change it only together with a new state version.
NORMALISE_FIELDS: tuple[str, ...] = (
    F_PROVIDER_NAME,  # the identity basis: a change must diff
    F_STATUS,
    F_QUANTIZATION,
    F_CONTEXT_LENGTH,
    F_MAX_COMPLETION_TOKENS,
    F_SUPPORTED_PARAMETERS,
    F_SERVICE_TIER,
    SERVICE_TIER_PRESENT,
    F_PRICING,
)

REASON_OVERRIDES = "pricing overrides present"
REASON_NO_CEILING = "a price has no routing-time ceiling"
REASON_UNKNOWN_KEY = "unknown non-zero price key"
REASON_ABOVE_CEILING = "price above the per-token ceiling"
REASON_BAD_VALUE = "price value unusable"
REASON_MISSING = "prompt or completion price missing"
RAW_UNUSABLE = "unusable"

PROBLEM_MALFORMED = "tag missing or malformed"
PROBLEM_NOT_UNIQUE = "tag not unique"
PROBLEM_SIBLINGS = "routes to sibling endpoints"
PROBLEM_IDENTITY = "identity not confirmable"

_AUTHOR = re.compile(SEGMENT, re.ASCII)
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}", re.ASCII)
# The exponent is bounded: Decimal raises on an absurd one, and no price needs more than 4 digits.
_AMOUNT = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,4})?", re.ASCII)

_CACHE_KEYS = frozenset(
    {F_PRICE_CACHE_READ, F_PRICE_CACHE_WRITE, F_PRICE_CACHE_WRITE_1H, F_PRICE_INTERNAL_REASONING}
)
_IGNORED_KEYS = frozenset({*F_PRICE_IGNORED, F_PRICE_DISCOUNT})
_BOUND_KEYS = frozenset({F_PRICE_PROMPT, F_PRICE_COMPLETION, F_PRICE_REQUEST})


def parse_model_id(model: str) -> tuple[str, str]:
    """`(author, slug)` of a model id, else `InputError` (the value is not echoed).

    Run before the id reaches a URL or `run.args`."""
    if not isinstance(model, str):
        raise InputError("a model id must be text")
    author, sep, slug = model.partition("/")
    if not (sep and _AUTHOR.fullmatch(author) and _SLUG.fullmatch(slug)):
        raise InputError("a model id must look like author/slug")
    return author, slug


def parse_tag(text: str) -> str:
    """An endpoint tag: `provider[/variant][/region][/tier]`, else `InputError`."""
    if not is_tag(text):
        raise InputError("an endpoint tag must look like provider[/variant][/region][/tier]")
    return text


# --- amounts and pricing -------------------------------------------------------------------


def _stripped(value: Decimal) -> tuple[tuple[int, ...], int]:
    """Digits and exponent of a finite non-negative `value` without trailing zeros (one scan,
    one slice: linear in the digits)."""
    _sign, digits, raw_exp = value.as_tuple()
    exp = raw_exp if isinstance(raw_exp, int) else 0  # only a non-finite value has a letter
    end = len(digits)
    while end > 1 and digits[end - 1] == 0:
        end -= 1
    return digits[:end], exp + len(digits) - end


def _amount(value: Any) -> Decimal | None:
    """A valid amount: finite, >= 0, at most 12 decimal places; else `None`."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        if not _AMOUNT.fullmatch(value):
            return None
        try:
            number = Decimal(value)
        except ArithmeticError:
            return None
    elif isinstance(value, int | Decimal):
        number = Decimal(value)
    else:
        return None
    if not number.is_finite():
        return None
    if number == 0:
        return Decimal(0)
    if number < 0:
        return None
    if _stripped(number)[1] < -MAX_DECIMAL_PLACES:
        return None
    return number


def _canonical(amount: Decimal | None) -> str:
    if amount is None:
        return RAW_UNUSABLE
    if amount == 0:
        return "0"
    if amount.adjusted() > 30:  # a million digits of "1e999999" help nobody
        return RAW_UNUSABLE
    digits, exp = _stripped(amount)
    return format(Decimal((0, digits, exp)), "f")


# Fixed-point text for a number near 1; beyond this exponent, scientific: `format(1e999999999,
# "f")` alone would be a gigabyte.
_FIXED_EXPONENT = 30


def _dec_default(value: object) -> str:
    if isinstance(value, Decimal):
        if value.is_finite() and abs(value.adjusted()) <= _FIXED_EXPONENT:
            return format(value, "f")
        return str(value)  # bounded by the digits as decoded
    raise TypeError("not JSON")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_dec_default
    )


@dataclass(frozen=True)
class RawPricing:
    """Every price key as its canonical decimal string (`"unusable"` for a bad value), and the
    canonical JSON of `overrides`: all kept so a change to any of them diffs."""

    prices: tuple[tuple[str, str], ...]
    overrides: str

    def as_dict(self) -> dict[str, str]:
        return {**dict(self.prices), F_PRICE_OVERRIDES: self.overrides}


@dataclass(frozen=True)
class Pricing:
    """`input_rate` is the prompt price and `output_rate` the completion price, USD per token:
    the only components `max_price` can cap at routing time (with `request`). When `bounded` is
    False the rates are what parsed (0 where nothing did) and must not be used for a bound;
    `reason` is one of the fixed `REASON_*` strings."""

    raw: RawPricing
    input_rate: Decimal
    output_rate: Decimal
    request: Decimal
    bounded: bool
    reason: str | None


def _parse_pricing(obj: Mapping[str, Any]) -> Pricing:
    amounts: dict[str, Decimal | None] = {}
    raw: list[tuple[str, str]] = []
    for key in sorted(k for k in obj if k != F_PRICE_OVERRIDES):
        amounts[key] = _amount(obj[key])
        raw.append((key, _canonical(amounts[key])))
    overrides = obj.get(F_PRICE_OVERRIDES)
    has_overrides = overrides is not None and overrides != []  # `0`, `False`, `""`, `{}` count
    overrides_text = _canonical_json([] if overrides is None else overrides)
    reasons: list[str] = []
    live = [k for k in amounts if k not in _IGNORED_KEYS]
    if any(amounts[k] is None for k in live):
        reasons.append(REASON_BAD_VALUE)
    if F_PRICE_PROMPT not in amounts or F_PRICE_COMPLETION not in amounts:
        reasons.append(REASON_MISSING)
    if has_overrides:
        reasons.append(REASON_OVERRIDES)
    nonzero = [k for k in live if amounts[k]]
    if any(k in _CACHE_KEYS for k in nonzero):
        reasons.append(REASON_NO_CEILING)
    if any(k not in _CACHE_KEYS and k not in _BOUND_KEYS for k in nonzero):
        reasons.append(REASON_UNKNOWN_KEY)
    if any((amounts[k] or 0) > MAX_PRICE_PER_TOKEN for k in live):
        reasons.append(REASON_ABOVE_CEILING)
    # Fixed priority, so one catalogue always yields one reason.
    order = (
        REASON_BAD_VALUE,
        REASON_MISSING,
        REASON_OVERRIDES,
        REASON_NO_CEILING,
        REASON_UNKNOWN_KEY,
        REASON_ABOVE_CEILING,
    )
    reason = next((r for r in order if r in reasons), None)
    return Pricing(
        raw=RawPricing(tuple(raw), overrides_text),
        input_rate=amounts.get(F_PRICE_PROMPT) or Decimal(0),
        output_rate=amounts.get(F_PRICE_COMPLETION) or Decimal(0),
        request=amounts.get(F_PRICE_REQUEST) or Decimal(0),
        bounded=reason is None,
        reason=reason,
    )


# --- the catalogue ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CatalogueEndpoint:
    tag: str
    provider_name: str | None
    quantization: str | None
    service_tier: str | None
    service_tier_present: bool  # a null tier is present; a missing key (or a non-text value) is not
    supported_parameters: frozenset[str] | None
    status: int | None  # the raw integer (V1): diffed, never used to skip an endpoint
    context_length: int | None
    max_prompt_tokens: int | None
    max_completion_tokens: int | None
    pricing: Pricing | None  # None when the endpoint has no pricing object
    uptime_last_30m: Decimal | None


@dataclass(frozen=True)
class CatalogueSnapshot:
    model: str
    tokenizer: str | None
    fetched_at: datetime
    endpoints: tuple[CatalogueEndpoint, ...]

    def ref(self) -> dict[str, str]:
        """`{"model", "fetched_at", "sha256"}`; the hash is over the canonical `normalise`."""
        digest = hashlib.sha256(_canonical_json(normalise(self)).encode("ascii")).hexdigest()
        return {F_MODEL: self.model, "fetched_at": self.fetched_at.isoformat(), "sha256": digest}


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _parameters(value: Any) -> frozenset[str] | None:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return frozenset(value)
    return None


def _uptime(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | Decimal):
        return None
    return Decimal(value) if Decimal(value).is_finite() else None


def _endpoint(obj: Any) -> CatalogueEndpoint:
    if not isinstance(obj, dict):
        raise RefusedError("the catalogue holds an unusable endpoint entry")
    try:
        tag = parse_tag(obj.get(F_TAG))  # type: ignore[arg-type]
    except InputError:
        raise RefusedError("the catalogue holds a missing or malformed endpoint tag") from None
    tier = obj.get(F_SERVICE_TIER)
    status = obj.get(F_STATUS)
    pricing = obj.get(F_PRICING)
    return CatalogueEndpoint(
        tag=tag,
        provider_name=_text(obj.get(F_PROVIDER_NAME)),
        quantization=_text(obj.get(F_QUANTIZATION)),
        service_tier=tier if isinstance(tier, str) else None,
        service_tier_present=F_SERVICE_TIER in obj and (tier is None or isinstance(tier, str)),
        supported_parameters=_parameters(obj.get(F_SUPPORTED_PARAMETERS)),
        status=status if isinstance(status, int) and not isinstance(status, bool) else None,
        context_length=_count(obj.get(F_CONTEXT_LENGTH)),
        max_prompt_tokens=_count(obj.get(F_MAX_PROMPT_TOKENS)),
        max_completion_tokens=_count(obj.get(F_MAX_COMPLETION_TOKENS)),
        pricing=_parse_pricing(pricing) if isinstance(pricing, dict) else None,
        uptime_last_30m=_uptime(obj.get(F_UPTIME)),
    )


def parse_catalogue(model: str, data: Any, *, fetched_at: datetime) -> CatalogueSnapshot:
    """The snapshot for `model` from a decoded response body, or `RefusedError`: the body names
    another model, is not shaped as expected, or holds a malformed or duplicate tag."""
    parse_model_id(model)
    body = data.get(F_DATA) if isinstance(data, dict) else None
    if not isinstance(body, dict) or not isinstance(body.get(F_ENDPOINTS), list):
        raise RefusedError("the catalogue response is not usable")
    if body.get(F_CAT_ID) != model:
        raise RefusedError("the catalogue response is for a different model")
    endpoints = tuple(_endpoint(entry) for entry in body[F_ENDPOINTS])
    if len({e.tag for e in endpoints}) != len(endpoints):
        raise RefusedError("the catalogue lists one endpoint tag twice")
    architecture = body.get(F_ARCHITECTURE)
    tokenizer = _text(architecture.get(F_TOKENIZER)) if isinstance(architecture, dict) else None
    return CatalogueSnapshot(model, tokenizer, fetched_at, endpoints)


def fetch_catalogue(transport: Transport, model: str, *, now: datetime) -> CatalogueSnapshot:
    """One GET of the model's endpoint list. `now` stamps the snapshot."""
    author, slug = parse_model_id(model)
    try:
        resp = transport.get(f"/{SEG_MODELS}/{author}/{slug}/{SEG_ENDPOINTS}")
    except TransportFailure as exc:
        raise RefusedError(f"the catalogue request failed: {exc.kind}") from None
    if resp.status != 200:
        raise RefusedError(f"the catalogue request failed: {error_summary(resp)}")
    return parse_catalogue(model, resp.body, fetched_at=now)


_FIELD: dict[str, Callable[[CatalogueEndpoint], Any]] = {
    F_PROVIDER_NAME: lambda e: e.provider_name,
    F_STATUS: lambda e: e.status,
    F_QUANTIZATION: lambda e: e.quantization,
    F_CONTEXT_LENGTH: lambda e: e.context_length,
    F_MAX_COMPLETION_TOKENS: lambda e: e.max_completion_tokens,
    F_SUPPORTED_PARAMETERS: lambda e: (
        None if e.supported_parameters is None else sorted(e.supported_parameters)
    ),
    F_SERVICE_TIER: lambda e: e.service_tier,
    SERVICE_TIER_PRESENT: lambda e: e.service_tier_present,
    F_PRICING: lambda e: None if e.pricing is None else e.pricing.raw.as_dict(),
}


def normalise(snapshot: CatalogueSnapshot) -> dict[str, dict[str, Any]]:
    """Per tag, the fields in `NORMALISE_FIELDS`. Uptime is left out: it moves on its own."""
    return {e.tag: {name: _FIELD[name](e) for name in NORMALISE_FIELDS} for e in snapshot.endpoints}


# --- identity ----------------------------------------------------------------------------------


def identity_problem(snapshot: CatalogueSnapshot, tag: str) -> str | None:
    """Why `tag` cannot be probed and measured, judged over the full catalogue; `None` if it can.

    A pin by base slug matches every endpoint of the provider, and a response names no
    endpoint, so a tag is usable only when nothing else could have served it."""
    try:
        parse_tag(tag)
    except InputError:
        return PROBLEM_MALFORMED
    matches = [e for e in snapshot.endpoints if e.tag == tag]
    if not matches:
        return PROBLEM_MALFORMED
    if len(matches) > 1:
        return PROBLEM_NOT_UNIQUE
    if any(e.tag.startswith(tag + "/") for e in snapshot.endpoints):
        return PROBLEM_SIBLINGS
    (ep,) = matches
    if ep.provider_name is None or not ep.service_tier_present:
        return PROBLEM_IDENTITY
    others = (e for e in snapshot.endpoints if e is not ep)
    if any(_could_be(e, ep.provider_name, ep.service_tier) for e in others):
        return PROBLEM_IDENTITY
    return None


def _could_be(e: CatalogueEndpoint, provider_name: str, service_tier: str | None) -> bool:
    """Whether `e`, with what the catalogue says of it, could be the endpoint with this identity:
    a missing provider name could be any, a missing tier could be any tier of its provider."""
    if e.provider_name is None:
        return True
    return e.provider_name == provider_name and (
        not e.service_tier_present or e.service_tier == service_tier
    )


def observed_endpoint(
    snapshot: CatalogueSnapshot,
    provider_name: str | None,
    service_tier: str | None,
    *,
    tier_present: bool,
) -> str | None:
    """The one tag whose provider name and service tier equal the observed pair exactly, else
    `None`. An absent value on either side never matches (a null tier, present, does), and no tag
    is returned while another endpoint could also match (a nameless or tier-less twin)."""
    if provider_name is None or not tier_present:
        return None
    could = [e for e in snapshot.endpoints if _could_be(e, provider_name, service_tier)]
    exact = [e for e in could if e.provider_name is not None and e.service_tier_present]
    return exact[0].tag if len(could) == 1 and len(exact) == 1 else None
