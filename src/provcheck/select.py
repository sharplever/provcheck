"""`select`: rank endpoints, per request shape, on the per-shape keys of saved `check` and
`probe` results.

The rank unit is (endpoint, shape). Pooled keys never take part in eligibility, ranking or
`flags_elsewhere`. Keys are always re-derived with `aggregate` from the union of the input
calls, each call id once; counts from different results are never summed. Ranked units are
ordered by `worst_upper`, then by price (a probe's catalogue completion price, USD per million
tokens; unknown last), then by endpoint key.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from decimal import Decimal

from provcheck import __version__
from provcheck.checks import CHECKS
from provcheck.core.aggregate import (
    PROVIDER_ONLY_SUFFIX,
    UNIDENTIFIED,
    CallEvidence,
    KeyResult,
    aggregate,
    check_identity,
)
from provcheck.core.model import Verdict
from provcheck.envelope import (
    NOTICE,
    SCHEMA_VERSION,
    THRESHOLDS,
    CheckEnvelope,
    Envelope,
    NeedCounts,
    NotRankableCode,
    ProbeEnvelope,
    Rank,
    Run,
    SelectEnvelope,
    SelectPayload,
    ShapeGroup,
    check_one_basis,
    check_result_bases,
    check_rules_version,
    combine_completion,
    verified_shapes,
    worst_completion,
)
from provcheck.errors import InputError
from provcheck.verdict import MOSTLY_UNMEASURABLE, mostly_unmeasurable

NEEDS = {"reasoning-off": "reasoning_off", "max-tokens": "max_tokens", "json": "structured_output"}
MEANING = (
    "ordered by the worst-case violation rate the evidence allows, then by price — not by quality"
)

_NEED_OF = {check: need for need, check in NEEDS.items()}
NO_ENDPOINT = "no endpoint identified"
NOT_DISTINGUISHABLE = "variant not distinguishable"


def _not_rankable(ekey: str) -> tuple[str, NotRankableCode] | None:
    """A key that names no endpoint a user could route to is never ranked."""
    if ekey == UNIDENTIFIED:
        return NO_ENDPOINT, "no_endpoint"
    if ekey.endswith(PROVIDER_ONLY_SUFFIX):
        return NOT_DISTINGUISHABLE, "not_distinguishable"
    return None


_Unit = tuple[str, str]  # (endpoint key, shape hash)
_Result = CheckEnvelope | ProbeEnvelope
# A catalogue price as `EndpointFacts` keeps it: a plain decimal, USD per token. Anything else
# (`unusable`, a sign, an exponent, an absurd length) is an unknown price.
_PRICE = re.compile(r"[0-9]{1,12}(?:\.[0-9]{1,30})?", re.ASCII)
_PER_MILLION = Decimal(10**6)


def per_million(text: str | None) -> Decimal | None:
    """A catalogue price text (USD per token) as USD per million tokens; None when unusable."""
    if text is None or not _PRICE.fullmatch(text):
        return None
    return Decimal(text) * _PER_MILLION


def price_per_million(text: str | None) -> float | None:
    """`per_million` as the float `Rank.price` holds (display and ordering only)."""
    amount = per_million(text)
    return None if amount is None else float(amount)


def _prices(results: Sequence[_Result]) -> dict[str, float]:
    """Completion price per million tokens by endpoint tag, from the probe inputs' catalogue
    facts; the highest when inputs disagree. A tag with any unusable or absent observation, in
    any input, has no price (unknown, sorted last): one bad reading is never outvoted."""
    prices: dict[str, float] = {}
    unknown: set[str] = set()
    for env in results:
        if isinstance(env, ProbeEnvelope):
            for facts in env.payload.endpoints:
                price = price_per_million(facts.price_completion)
                if price is None:
                    unknown.add(facts.tag)
                else:
                    prices[facts.tag] = max(price, prices.get(facts.tag, price))
    return {tag: price for tag, price in prices.items() if tag not in unknown}


MORE_THAN_ONE_MODEL = "the results cover more than one model; select compares one model"


def _one_model(results: Sequence[_Result], calls: Sequence[CallEvidence]) -> str | None:
    """The one model of the pooled calls and of every probe's catalogue snapshot (a probe
    without calls still brings its catalogue's prices and its label); a second one is refused.
    None when there is neither a call nor a probe."""
    models = {c.model for c in calls}
    for env in results:
        if isinstance(env, ProbeEnvelope):
            models.add(_probe_model(env))
    if len(models) > 1:
        raise InputError(MORE_THAN_ONE_MODEL)
    return next(iter(models), None)


def _needs(needs: Iterable[str]) -> list[str]:
    """Needed check names in `CHECKS` order. Errors never repeat the given value."""
    if isinstance(needs, str):
        raise InputError("needs must be a list of needs")
    given = list(needs)
    if not given:
        raise InputError(f"no need given; expected one or more of {', '.join(NEEDS)}")
    unknown = [n for n in given if n not in NEEDS]
    if unknown:
        raise InputError(f"unknown need; expected one or more of {', '.join(NEEDS)}")
    wanted = {NEEDS[n] for n in given}
    return [check for check in CHECKS if check in wanted]


def _probe_model(env: ProbeEnvelope) -> str:
    model = (env.catalogue_snapshot_ref or {}).get("model")
    if not isinstance(model, str) or not model:
        raise InputError("a probe result does not record its catalogue model")
    return model


def _distinct(envelopes: Sequence[Envelope]) -> list[_Result]:
    """Check and probe results, each result id once. Every input is validated first (its rule
    version, its think-tag basis, a probe's catalogue model), so which copy is kept cannot
    matter; the same id with any other content or provenance (run, catalogue reference) is
    refused, in either order."""
    given: list[_Result] = []
    for env in envelopes:
        if not isinstance(env, CheckEnvelope | ProbeEnvelope):
            raise InputError("select reads check and probe results only")
        given.append(env)
    check_rules_version(env.run.thresholds for env in given)
    check_result_bases(given)
    for env in given:
        if isinstance(env, ProbeEnvelope):
            _probe_model(env)
    seen: dict[str, _Result] = {}
    for env in given:
        check_identity(env.payload.calls)
        kept = seen.setdefault(env.result_id, env)
        if kept.model_dump(exclude={"completion"}) != env.model_dump(exclude={"completion"}):
            raise InputError("two results share one result id but differ")
        completion = combine_completion(kept.completion, env.completion)
        seen[env.result_id] = kept.model_copy(update={"completion": completion})
    return list(seen.values())


def _thresholds(results: Sequence[_Result]) -> dict[str, float | int]:
    first = results[0].run.thresholds
    if any(r.run.thresholds != first for r in results[1:]):
        raise InputError("the results were judged with different thresholds")
    if first != THRESHOLDS:
        # Keys are re-derived with this tool's rules, which would silently re-judge them.
        raise InputError("the results were judged with thresholds other than this tool's")
    return dict(first)


def _calls(results: Sequence[_Result], *, merge: bool) -> list[CallEvidence]:
    owner: dict[str, int] = {}
    calls: list[CallEvidence] = []
    for index, env in enumerate(results):
        for call in env.payload.calls:
            if owner.setdefault(call.call_id, index) != index and not merge:
                raise InputError(
                    "results overlap in call ids; pass --merge to pool them, "
                    "each call id counted once"
                )
            calls.append(call)
    return calls  # `aggregate` keeps each call id once and refuses conflicting evidence


def _sort_key(rank: Rank) -> tuple[bool, float, bool, float, str]:
    upper, price = rank.worst_upper, rank.price
    return (
        upper is None,
        0.0 if upper is None else upper,
        price is None,
        0.0 if price is None else price,
        rank.endpoint_key,
    )


def _rank(
    unit: _Unit,
    needs: Sequence[str],
    keys: dict[tuple[str, str, str], KeyResult],
    flagged: dict[str, list[KeyResult]],
    prices: dict[str, float],
) -> Rank:
    ekey, shape = unit
    per_need: dict[str, Verdict] = {}
    counts: dict[str, NeedCounts] = {}
    uppers: list[float | None] = []
    for check in needs:
        need = _NEED_OF[check]
        key = keys.get((ekey, shape, check))
        if key is None or key.n_applicable == 0:
            per_need[need] = Verdict.insufficient_evidence
            uppers.append(None)
        else:
            per_need[need] = key.verdict
            uppers.append(key.upper)
        applicable = 0 if key is None else key.n_applicable
        measurable = 0 if key is None else key.n_measurable
        counts[need] = NeedCounts(
            k=0 if key is None else key.k_not,
            n=measurable,
            n_applicable=applicable,
            measurable_share=measurable / applicable if applicable else None,
        )
    elsewhere = [
        f"{_NEED_OF[k.check]} in shape {k.shape_hash}"
        for k in flagged.get(ekey, [])
        if not (k.shape_hash == shape and k.check in needs)
    ]
    present = [u for u in uppers if u is not None]
    worst = max(present) if present and len(present) == len(uppers) else None
    # A needed check judged on fewer than half of its applicable calls is not
    # judged; the unit is listed as insufficient (an identity reason is named first).
    short = [need for need, c in counts.items() if mostly_unmeasurable(c.n, c.n_applicable)]
    unmeasured: tuple[str, NotRankableCode] | None = (
        (f"{MOSTLY_UNMEASURABLE}: {', '.join(short)}", "mostly_unmeasurable") if short else None
    )
    reason = _not_rankable(ekey) or unmeasured
    return Rank(
        endpoint_key=ekey,
        per_need=per_need,
        counts=counts,
        not_rankable=None if reason is None else reason[0],
        not_rankable_code=None if reason is None else reason[1],
        worst_upper=worst,
        price=prices.get(ekey),
        flags_elsewhere=elsewhere,
    )


def _group(
    shape: str,
    endpoints: Sequence[str],
    needs: Sequence[str],
    keys: dict[tuple[str, str, str], KeyResult],
    flagged: dict[str, list[KeyResult]],
    prices: dict[str, float],
    *,
    top: int | None,
    ignore_other_flags: bool,
) -> ShapeGroup:
    ranked: list[Rank] = []
    below: list[Rank] = []
    insufficient: list[Rank] = []
    excluded: list[Rank] = []
    for ekey in endpoints:
        rank = _rank((ekey, shape), needs, keys, flagged, prices)
        verdicts = set(rank.per_need.values())
        if Verdict.flagged in verdicts or (rank.flags_elsewhere and not ignore_other_flags):
            excluded.append(rank)
        elif rank.not_rankable is not None:
            insufficient.append(rank)  # no endpoint to route to: never ranked, nor below
        elif Verdict.insufficient_evidence in verdicts or not verdicts:
            insufficient.append(rank)  # nothing judged at all is never ranked either
        elif Verdict.violation_observed_not_flagged in verdicts:
            below.append(rank)
        elif verdicts == {Verdict.no_violation_observed}:
            ranked.append(rank)  # explicit: ranked only when every needed verdict is so
        else:
            insufficient.append(rank)  # an unforeseen verdict is never ranked
    ranked.sort(key=_sort_key)
    below.sort(key=_sort_key)
    if top is not None:
        ranked = ranked[:top]  # `--top` trims the ranking only; nothing else is hidden
    return ShapeGroup(
        shape_hash=shape,
        ranked=ranked,
        below=below,
        insufficient=sorted(insufficient, key=lambda r: r.endpoint_key),
        excluded=sorted(excluded, key=lambda r: r.endpoint_key),
    )


def select(
    envelopes: Sequence[Envelope],
    *,
    needs: Iterable[str],
    top: int | None = None,
    merge: bool = False,
    ignore_other_flags: bool = False,
) -> SelectEnvelope:
    """Rank endpoints per shape for `needs` (keys of `NEEDS`) on saved check and probe
    results. `run.args.think_tags` carries the judgement basis of the pooled calls."""
    started = datetime.now(UTC)
    checks = _needs(needs)
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or top < 1):
        raise InputError("top must be a whole number of at least 1")
    if not isinstance(envelopes, Sequence) or not envelopes:
        raise InputError("select needs a list of one or more check or probe results")
    results = _distinct(envelopes)  # every input validated before any is collapsed
    # Over the calls of every result (a result without calls takes no part), before the
    # calls are pooled: judged and not judged answers are never ranked together.
    basis = check_one_basis(c for r in results for c in r.payload.calls)
    thresholds = _thresholds(results)
    calls = _calls(results, merge=merge)
    model = _one_model(results, calls)

    per_shape = [k for k in aggregate(calls) if not k.is_pooled]
    keys = {(k.endpoint_key, str(k.shape_hash), k.check): k for k in per_shape}
    flagged: dict[str, list[KeyResult]] = {}
    for key in per_shape:
        if key.verdict is Verdict.flagged:
            flagged.setdefault(key.endpoint_key, []).append(key)
    endpoints = sorted({c.endpoint_key for c in calls})
    shapes = sorted({c.shape_hash for c in calls})
    prices = _prices(results)
    groups = [
        _group(
            s,
            endpoints,
            checks,
            keys,
            flagged,
            prices,
            top=top,
            ignore_other_flags=ignore_other_flags,
        )
        for s in shapes
    ]
    canonical = verified_shapes(results, shapes)  # conflicts refused in any input order
    return SelectEnvelope(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        result_id=str(uuid.uuid4()),
        command="select",
        notice=NOTICE,
        completion=worst_completion(env.completion for env in results),
        run=Run(
            started=started,
            finished=datetime.now(UTC),
            args={
                "command": "select",
                "need": ",".join(_NEED_OF[c] for c in checks),
                "top": "none" if top is None else str(top),
                "merge": "true" if merge else "false",
                "ignore_other_flags": "true" if ignore_other_flags else "false",
                "think_tags": basis or _empty_basis(results),
            },
            thresholds=thresholds,
            shapes=canonical,
        ),
        payload=SelectPayload(
            model=model if calls else None,
            groups=groups,
            meaning=MEANING,
            labels=sorted({r.payload.label for r in results if isinstance(r, ProbeEnvelope)}),
        ),
    )


def _empty_basis(results: Sequence[_Result]) -> str:
    """The basis when no input has a call: the inputs' own, when they all record one of on or
    off; else `on` (nothing was judged either way)."""
    recorded = {r.run.args.get("think_tags") for r in results}
    return "off" if recorded == {"off"} else "on"
