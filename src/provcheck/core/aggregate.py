"""Per-call evidence (content-free) and per-key aggregation into verdicts.

Key = (model, endpoint key, shape, check). Each (model, endpoint key, check) also gets one
pooled key across its shapes (`shape_hash is None`), computed with the same verdict rules; a
pooled key is for reading only and never drives exit codes or `select`.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict

from provcheck.checks import (
    CHECKS,
    CallOutcome,
    Info,
    answers_class,
    classify,
    informational,
    reasoning_off,
)
from provcheck.checks._outcome import outcome
from provcheck.core.model import Attr, CallClass, CallRecord, Number, Source, Verdict
from provcheck.core.provenance import provenance
from provcheck.core.shape import shape_hash, shape_of
from provcheck.core.tags import is_tag
from provcheck.errors import InputError
from provcheck.verdict import cp_upper, miss_range, verdict

ENDPOINT_NOT_CONFIRMED = "endpoint not confirmed"
NO_APPLICABLE_CALLS = "no applicable calls"
NO_MEASURABLE_CALLS = "no measurable calls"
PROVIDER_ONLY_SUFFIX = " (variant not distinguishable)"
UNIDENTIFIED = "unidentified"
MISS_RATES = {"0.10": 0.10, "0.25": 0.25, "0.50": 0.50}
FINISH_REASON_NOT_RECORDED = "not recorded"
KNOWN_ARMS = frozenset({"default", "require-parameters"})  # the probe arms
OTHER = "other"
OBSERVED_WORDS = frozenset({"none", "other"})
_PROMPT_HASH = re.compile(r"[0-9a-f]{12}", re.ASCII)
_DECIMAL_TEXT = re.compile(r"[0-9]+(?:\.[0-9]+)?", re.ASCII)


class CallEvidence(BaseModel):
    """What one call showed, per check. Holds no content, prompt, schema or stop strings."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    call_id: str
    call_id_synthesised: bool
    source: Source
    collected_at: datetime
    model: str
    provider: str | None
    endpoint: str | None
    endpoint_key: str
    endpoint_confirmed: bool | None
    shape_hash: str
    attrs: dict[str, Attr]
    outcomes: dict[str, CallOutcome]
    answers: str
    info: Info


class KeyResult(BaseModel):
    """One key's counts and verdict. `shape_hash is None` marks the pooled key."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra=provenance(catalogue=frozenset({"qualifiers"})),
    )

    model: str
    endpoint_key: str
    shape_hash: str | None
    n_shapes: int
    check: str
    n_total: int
    n_applicable: int
    n_measurable: int
    k_not: int
    k_severe: int
    classes: dict[str, int]
    qualifiers: dict[str, int]
    labels: dict[str, int]
    unmeasurable_reasons: dict[str, int]
    answers: dict[str, int]
    verdict: Verdict
    reason: str | None
    upper: float | None
    miss: dict[str, tuple[float, float]]
    first_day: date
    last_day: date
    info_summary: dict[str, Number | None]

    @property
    def is_pooled(self) -> bool:
        """The pooled key across shapes: for reading only, never drives exit codes or select."""
        return self.shape_hash is None


def endpoint_key(endpoint: str | None, provider: str | None) -> str:
    if endpoint is not None:
        return endpoint
    if provider is not None:
        return provider + PROVIDER_ONLY_SUFFIX
    return UNIDENTIFIED


def _outcomes(rec: CallRecord, *, think_tags: bool) -> dict[str, CallOutcome]:
    outcomes = {check: classify(check, rec) for check in CHECKS}
    if rec.endpoint_confirmed is False:
        # Identity is checked here, so the per-call checks stay unaware of it. Applicability
        # is a property of the request, not of identity: `excluded` stays `excluded`.
        unconfirmed = outcome(CallClass.unmeasurable, ENDPOINT_NOT_CONFIRMED)
        outcomes = {
            check: out if out.cls is CallClass.excluded else unconfirmed
            for check, out in outcomes.items()
        }
    if not think_tags:
        # The opt-out is labelled on every reasoning_off outcome, whatever decided it.
        outcomes["reasoning_off"] = reasoning_off.not_judged(outcomes["reasoning_off"])
    return outcomes


def _attrs(rec: CallRecord, *, think_tags: bool) -> dict[str, Attr]:
    attrs: dict[str, Attr] = {
        "max_tokens": rec.max_tokens,
        "temperature": rec.temperature,
        "seed": rec.seed,
        "system_prompt": rec.system_prompt,
        # Free text read from a log is never copied: an unknown arm is "other".
        "arm": None if rec.arm is None else (rec.arm if rec.arm in KNOWN_ARMS else OTHER),
    }
    if not think_tags:
        attrs["think_tags"] = "off"  # the judgement basis select, report and watch compare
    return attrs


# The probe runner's attributes that evidence keeps, each with the values it may take; any other
# key, or a value that fails its test, is dropped (a probe record never carries content here).
PROBE_ATTRS: dict[str, Callable[[Attr], bool]] = {
    "prompt_hash": lambda v: isinstance(v, str) and _PROMPT_HASH.fullmatch(v) is not None,
    "observed": lambda v: isinstance(v, str) and (v in OBSERVED_WORDS or is_tag(v)),
    "byok": lambda v: v is None or isinstance(v, bool),
    "usage_cost": lambda v: v is None or (isinstance(v, str) and bool(_DECIMAL_TEXT.fullmatch(v))),
    "cost_ratio": lambda v: v is None or (isinstance(v, float) and math.isfinite(v)),
    "no_route": lambda v: isinstance(v, bool),
}


def _probe_attrs(rec: CallRecord) -> dict[str, Attr]:
    given = rec.probe_attrs or {}
    return {k: given[k] for k, ok in PROBE_ATTRS.items() if k in given and ok(given[k])}


def _one(rec: CallRecord, *, think_tags: bool) -> CallEvidence:
    # A call whose log says the prompt asked for the tags is opted out, on
    # its own, exactly as `--no-think-tags` opts out every call.
    think_tags = think_tags and rec.literal_think_tags_requested is not True
    if not think_tags:
        rec = rec.model_copy(update={"literal_think_tags_requested": True})
    return CallEvidence(
        call_id=rec.call_id,
        call_id_synthesised=rec.call_id_synthesised,
        source=rec.source,
        collected_at=rec.collected_at,
        model=rec.model,
        provider=rec.provider,
        endpoint=rec.endpoint,
        endpoint_key=endpoint_key(rec.endpoint, rec.provider),
        endpoint_confirmed=rec.endpoint_confirmed,
        shape_hash=shape_hash(shape_of(rec)),
        attrs={**_probe_attrs(rec), **_attrs(rec, think_tags=think_tags)},
        outcomes=_outcomes(rec, think_tags=think_tags),
        answers=answers_class(rec),
        info=informational(rec),
    )


def evidence(records: Iterable[CallRecord], *, think_tags: bool = True) -> list[CallEvidence]:
    """Per-call evidence. `think_tags=False` (`check --no-think-tags`) leaves think tags in
    answers unjudged: every call is marked, and its reasoning_off outcome labelled. A call
    whose log sets `literal_think_tags_requested` is marked and labelled the same way."""
    return [_one(rec, think_tags=think_tags) for rec in records]


def _day(at: datetime) -> date:
    return (at.astimezone(UTC) if at.tzinfo is not None else at).date()


def _median(values: Iterable[float | int | None]) -> float | int | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def _info_summary(calls: Sequence[CallEvidence]) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {
        "reasoning_share_median": _median(c.info.reasoning_share for c in calls),
        "usage_ratio_median": _median(c.info.usage_ratio for c in calls),
        "latency_ms_median": _median(c.info.latency_ms for c in calls),
    }
    finish = Counter(c.info.finish_reason or FINISH_REASON_NOT_RECORDED for c in calls)
    for value, count in sorted(finish.items()):
        summary[f"finish_reason:{value}"] = count
    return summary


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items()))


def _n_shapes(shape: str | None, check: str, calls: Sequence[CallEvidence]) -> int:
    """1 for a per-shape key; for the pooled key, the shapes where the check applied at all."""
    if shape is not None:
        return 1
    return len({c.shape_hash for c in calls if c.outcomes[check].cls is not CallClass.excluded})


def _key(
    model: str, ekey: str, shape: str | None, check: str, calls: Sequence[CallEvidence]
) -> KeyResult:
    outs = [c.outcomes[check] for c in calls]
    classes = Counter(o.cls.value for o in outs)
    not_honoured = [o for o in outs if o.cls is CallClass.not_honoured]
    n_measurable = classes[CallClass.honoured.value] + len(not_honoured)
    n_applicable = len(outs) - classes[CallClass.excluded.value]
    k_not = len(not_honoured)
    k_severe = sum(o.severe for o in not_honoured)
    reason = None
    if n_applicable == 0:
        reason = NO_APPLICABLE_CALLS
    elif n_measurable == 0:
        reason = NO_MEASURABLE_CALLS
    days = [_day(c.collected_at) for c in calls]
    return KeyResult(
        model=model,
        endpoint_key=ekey,
        shape_hash=shape,
        n_shapes=_n_shapes(shape, check, calls),
        check=check,
        n_total=len(calls),
        n_applicable=n_applicable,
        n_measurable=n_measurable,
        k_not=k_not,
        k_severe=k_severe,
        classes=_sorted_counts(classes),
        qualifiers=_sorted_counts(
            Counter(o.qualifier.value for o in not_honoured if o.qualifier is not None)
        ),
        labels=_sorted_counts(Counter(o.label for o in outs if o.label is not None)),
        unmeasurable_reasons=_sorted_counts(
            Counter(o.reason for o in outs if o.cls is CallClass.unmeasurable)
        ),
        answers=_sorted_counts(Counter(c.answers for c in calls)),
        verdict=verdict(k_not, n_measurable, k_severe),
        reason=reason,
        upper=cp_upper(k_not, n_measurable),
        miss={name: miss_range(n_measurable, rate) for name, rate in MISS_RATES.items()},
        first_day=min(days),
        last_day=max(days),
        info_summary=_info_summary(calls),
    )


def check_identity(calls: Iterable[CallEvidence]) -> None:
    """Refuse a call whose saved `endpoint_key` is not the one its endpoint and provider
    give (the key is derived, so a mismatch is a stale or forged result, and a label built
    from it would publish an identity the policy never saw), or that lacks the outcome of a
    check this tool judges (the schema allows any map)."""
    for call in calls:
        if call.endpoint_key != endpoint_key(call.endpoint, call.provider):
            # Neither value is echoed: either can carry identity.
            raise InputError("a call's endpoint key does not match its endpoint and provider")
        if not set(CHECKS) <= set(call.outcomes):
            raise InputError("a call lacks the outcome of some check")


def unique_calls(calls: Iterable[CallEvidence]) -> list[CallEvidence]:
    """Each call id once: identical evidence is kept once, conflicting evidence is refused.
    Every call's endpoint key is checked against its identity first (`check_identity`)."""
    calls = list(calls)
    check_identity(calls)
    seen: dict[str, CallEvidence] = {}
    for call in calls:
        kept = seen.setdefault(call.call_id, call)
        if kept != call:
            # The id itself is not echoed: it may be account-linkable.
            raise InputError("two calls share one call id but differ")
    return list(seen.values())


def aggregate(calls: Iterable[CallEvidence], checks: Sequence[str] = CHECKS) -> list[KeyResult]:
    """Per-shape keys plus one pooled key per model x endpoint x check, in a fixed order:
    model, endpoint key, check (in `checks` order), pooled first, then shapes by hash."""
    unknown = [check for check in checks if check not in CHECKS]
    if unknown:
        raise ValueError(f"unknown check {unknown[0]!r}; expected one of {CHECKS}")
    groups: dict[tuple[str, str], list[CallEvidence]] = {}
    for call in sorted(unique_calls(calls), key=lambda c: c.call_id):
        groups.setdefault((call.model, call.endpoint_key), []).append(call)

    results: list[KeyResult] = []
    for model, ekey in sorted(groups):
        group = groups[(model, ekey)]
        by_shape: dict[str, list[CallEvidence]] = {}
        for call in group:
            by_shape.setdefault(call.shape_hash, []).append(call)
        for check in checks:
            results.append(_key(model, ekey, None, check, group))
            for shape in sorted(by_shape):
                results.append(_key(model, ekey, shape, check, by_shape[shape]))
    return results
