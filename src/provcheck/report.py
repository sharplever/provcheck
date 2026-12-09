"""`report --public`: the only output meant to leave the user's machine.

Order of work (each step sees only what the previous one kept):
1. `do-not-publish` / `do-not-probe` endpoints are removed from every input, so nothing
   computed later (runs, days, window, pseudonyms, counts, aggregates, completion) can carry
   a trace; a result left with no call does not count at all. Accepted residuals: a mixed
   result that is partial only because of its withheld calls still reports partial, and
   input-integrity refusals (result ids, thresholds, shape hashes) still see withheld
   results - a refusal (exit 2) carries no content.
2. Runs: one per input result; results sharing any call id are one run, each id once.
3. Per run, keys are re-derived with `aggregate` from that run's calls only, twice: as
   `check` counts (for the private exit code) and with every call convicted on think tags
   alone counted as unmeasurable (the public counts everything else is judged on). Counts of
   different runs are never added up: a row lists each run's own k, n, bound and miss range.
4. The evidential standard (two independent runs, n >= n_min each, endpoint confirmed, and for
   a named violation the parameter was promised, with n >= n_min in every shown run counted
   on promised violations only, the basis a named row is shown on) decides row or stub. A
   published row shows every run with n >= n_min, paired or not, and every shorter run with a
   violation (a flag needs no n_min), so no run's violation is hidden: a short violating run
   makes the row inconsistent unless every shown run agrees, and stubs a named row.
   Two private request shapes of one (model, check) that look alike in public (an unknown
   reasoning encoding is published as "other"), on one endpoint or on several, named or
   anonymised, are all stubbed, never pooled and never shown as look-alike rows,
   before providers are counted.
5. Anonymised rows are grouped by private shape; they pass the elimination guard or go to
   the cross-model aggregate.
6. Pseudonyms (letters restart per model), ordering and the public models are built from
   public fields only, so renaming providers in the inputs leaves the output unchanged
   (except named labels).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal, get_args

from provcheck import __version__
from provcheck.checks import CHECKS
from provcheck.checks.reasoning_off import THINK_BLOCK
from provcheck.core.aggregate import (
    MISS_RATES,
    PROVIDER_ONLY_SUFFIX,
    UNIDENTIFIED,
    CallEvidence,
    KeyResult,
    aggregate,
    check_identity,
    unique_calls,
)
from provcheck.core.model import CallClass, Qualifier, Verdict
from provcheck.core.shape import SHAPE_ENCODING_VERSION
from provcheck.envelope import (
    SCHEMA_VERSION,
    THRESHOLDS,
    CheckEnvelope,
    Envelope,
    LengthClassPublic,
    MaxTokensBucket,
    PublicAggregate,
    PublicRow,
    PublicRun,
    PublicShape,
    ReasoningEncoding,
    ReportEnvelope,
    ReportPayload,
    ResponseFormat,
    RowVerdict,
    RunStat,
    Stub,
    check_one_basis,
    check_result_bases,
    check_rules_version,
    combine_completion,
    verified_shapes,
    worst_completion,
)
from provcheck.errors import InputError
from provcheck.policy import NAMING, WITHHOLD, Policy, most_restrictive, normalise
from provcheck.text import ascii_only, markdown_cell
from provcheck.verdict import (
    MOSTLY_UNMEASURABLE,
    N_MIN,
    cp_upper,
    miss_range,
    mostly_unmeasurable,
    verdict,
    verdict_words,
)

Format = Literal["md", "json"]
FORMATS: tuple[str, ...] = ("md", "json")

BELOW_STANDARD = "evidence below the standard"
WOULD_IDENTIFY = "would identify an unnamed provider"
NOT_CONFIRMED = "endpoint not confirmed"
NOT_ADVERTISED = "parameter not advertised by this endpoint"
PROMISE_NOT_RECORDED = "promise not recorded"
NOT_DISTINGUISHABLE = "variant not distinguishable"
NOT_IN_PUBLIC = "request shape not distinguishable in public"
UNNAMED_ENDPOINT = "unnamed endpoint"
OPENROUTER = "OpenRouter"
GENERIC_SOURCE = "the supplied logs"  # direct or unknown route: no aggregator is claimed
NO_WINDOW = "none"
INCONSISTENT = "inconsistent across runs"
MODEL_NOT_PUBLISHABLE = "model name not publishable"
MODEL_NOT_SHOWN = "(not shown)"
LABEL_NOT_SHOWN = "(not shown)"
ENDPOINT_NOT_SHOWN = "(endpoint not shown)"  # after the provider key of the one naming entry
TAG_NOT_APPROVED = "endpoint tag not approved by the policy"
TAG_NOT_PUBLISHABLE = "endpoint tag not publishable"
TAGS_ONLY = "think-tag evidence in answers only; not published without corroboration"
NOT_IDENTIFIED = "endpoint not identified in the log"
MAX_PROVIDER_CHARS = 64
_PUBLISHABLE_PROVIDER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._&-]| (?! ))*\Z")
# A model name is published as written, so only names shaped like a catalogue id are: a
# few slash-separated segments of letters, digits and . _ : + -, at most 100 characters.
# A file path, a URL, a handle or free text is withheld.
_PUBLISHABLE_MODEL = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._:+-]*(?:/[A-Za-z0-9][A-Za-z0-9._:+-]*){0,3}\Z"
)
MAX_MODEL_CHARS = 100
_UNNAMED_REASONS = frozenset({MOSTLY_UNMEASURABLE})
# Stub reasons that say the evidence fell short, as against a reason of policy
# or naming (tag, model name, would identify): a considered key withheld for one exits 3.
_EVIDENTIAL = frozenset(
    {
        BELOW_STANDARD,
        MOSTLY_UNMEASURABLE,
        NOT_CONFIRMED,
        NOT_DISTINGUISHABLE,
        NOT_IN_PUBLIC,
        TAGS_ONLY,
    }
)
# The shape given to a key that is never shown (no derivable provider): it is judged against
# the standard for the exit code only, so its shape is never read or printed.
_UNSHOWN_SHAPE = PublicShape(
    response_format=None,
    max_tokens_bucket="unknown",
    length_class="unknown",
    reasoning_enabled=None,
    reasoning_encoding=None,
    streaming=None,
    tools=None,
)

_THROUGH_AGGREGATOR = "were sent through the stated aggregator"
_AS_RECORDED = "were sent, as recorded in the supplied logs,"
LIMITS_TEXT = (
    "These results describe measured behaviour only: what was observed when the stated "
    "parameters were sent through the stated aggregator in the stated window, for the listed "
    "model, request shape and check. They cannot tell whether a parameter was dropped by the "
    'aggregator or by the serving provider. "No violation observed" is not proof that none '
    "occurs: the miss ranges on every row give the chance that the flagging rule stays silent "
    "at a true violation rate of 10, 25 or 50 percent, assuming independent calls at a "
    "constant rate. Behaviour can change after the window. Nothing here is a statement about "
    "anyone's intent. Providers that are not named are anonymised to reduce public "
    "attribution; anonymisation does not prevent identification."
)
# When the calls did not all go through a known aggregator, no aggregator is claimed.
LIMITS_TEXT_LOGS = LIMITS_TEXT.replace(_THROUGH_AGGREGATOR, _AS_RECORDED, 1)
# Appended when every contributing call was opted out of think-tag judgement.
THINK_TAGS_NOT_JUDGED_TEXT = "Think tags in answers were not judged for these results."


_Key = tuple[str, str, str, str]  # (model, endpoint key, shape hash, check)
_Unit = tuple[str, str, str]  # (model, endpoint key, shape hash)


@dataclass(frozen=True)
class _Run:
    calls: tuple[CallEvidence, ...]
    ids: frozenset[str]
    days: frozenset[date]
    keys: dict[_Key, KeyResult]  # public counts: tag-only calls unmeasurable
    units: dict[_Unit, tuple[CallEvidence, ...]]  # the public calls
    local_keys: dict[_Key, KeyResult]  # as `check` counts: for the private exit code


@dataclass(frozen=True)
class _Candidate:
    """A key that met the standard: published as a row, or counted in an aggregate."""

    model: str
    ekey: str
    shape_hash: str  # the private shape: anonymised rows are grouped on it
    shape: PublicShape
    check: str
    verdict: RowVerdict
    stats: tuple[RunStat, ...]
    evidence: tuple[tuple[_Run, _Unit], ...]  # (run, unit) behind every shown run
    named: bool
    n_independent: int  # the largest pairwise independent set among the shown runs
    independent_exact: bool  # False: n_independent is a lower bound (search budget spent)


# --- inputs -------------------------------------------------------------------------------


def _distinct(envelopes: Sequence[Envelope]) -> list[CheckEnvelope]:
    if isinstance(envelopes, str | bytes) or not isinstance(envelopes, Sequence):
        raise InputError("report needs a list of check results")
    if not envelopes:
        raise InputError("report needs one or more check results")
    seen: dict[str, CheckEnvelope] = {}
    for env in envelopes:
        if not isinstance(env, CheckEnvelope):
            raise InputError("report reads check results only")
        check_identity(env.payload.calls)  # before any policy lookup or grouping
        kept = seen.setdefault(env.result_id, env)
        if kept.payload != env.payload or kept.run != env.run:
            raise InputError("two results share one result id but differ")
        completion = combine_completion(kept.completion, env.completion)
        seen[env.result_id] = kept.model_copy(update={"completion": completion})
    results = list(seen.values())
    check_rules_version(r.run.thresholds for r in results)
    check_result_bases(results)
    first = results[0].run.thresholds
    if any(r.run.thresholds != first for r in results[1:]):
        raise InputError("the results were judged with different thresholds")
    if first != THRESHOLDS:
        raise InputError("the results were judged with thresholds other than this tool's")
    return results


def _tag_prefix(endpoint: str | None) -> str | None:
    if endpoint is None or "/" not in endpoint:
        return None
    prefix = normalise(endpoint.split("/", 1)[0])
    return prefix or None


def _provider_names(call: CallEvidence) -> set[str]:
    """The provider of a call: its record provider and its tag prefix (normalised)."""
    names = set()
    if call.provider is not None and normalise(call.provider):
        names.add(normalise(call.provider))
    prefix = _tag_prefix(call.endpoint)
    if prefix is not None:
        names.add(prefix)
    return names


def _withheld_endpoints(results: Sequence[CheckEnvelope], policy: Policy) -> set[str]:
    return {
        call.endpoint_key
        for env in results
        for call in env.payload.calls
        if policy.status_of(call.provider, call.endpoint) in WITHHOLD
    }


def _per_shape(calls: Sequence[CallEvidence]) -> dict[_Key, KeyResult]:
    return {
        (k.model, k.endpoint_key, str(k.shape_hash), k.check): k
        for k in aggregate(calls)
        if not k.is_pooled
    }


def _public_call(call: CallEvidence) -> CallEvidence:
    """A call not honoured on the think-tag structure of its answer alone (the reason
    `THINK_BLOCK`; a share violation or the reasoning field gives another) is unmeasurable in
    every public count: applicable, never measured, never a violation."""
    outcomes = {
        check: (
            out.model_copy(
                update={"cls": CallClass.unmeasurable, "qualifier": None, "severe": False}
            )
            if out.cls is CallClass.not_honoured and out.reason == THINK_BLOCK
            else out
        )
        for check, out in call.outcomes.items()
    }
    if outcomes == call.outcomes:
        return call
    return call.model_copy(update={"outcomes": outcomes})


def _day(at: datetime) -> date:
    return (at.astimezone(UTC) if at.tzinfo is not None else at).date()


def _runs(results: Sequence[CheckEnvelope], removed: set[str]) -> list[_Run]:
    """One run per input result; results that share any call id (the same log twice, or
    overlapping logs) are one run, each call id once."""
    groups: list[tuple[set[str], list[CallEvidence]]] = []
    for env in results:
        kept = [c for c in env.payload.calls if c.endpoint_key not in removed]
        if not kept:
            continue
        merged_ids, merged_calls = {c.call_id for c in kept}, list(kept)
        rest = []
        for group_ids, group_calls in groups:
            if group_ids & merged_ids:
                merged_ids |= group_ids
                merged_calls += group_calls
            else:
                rest.append((group_ids, group_calls))
        groups = [*rest, (merged_ids, merged_calls)]
    by_ids = {frozenset(ids): kept for ids, kept in groups}
    runs = []
    for ids, kept in by_ids.items():
        local = tuple(sorted(unique_calls(kept), key=lambda c: c.call_id))
        calls = tuple(_public_call(c) for c in local)
        units: dict[_Unit, list[CallEvidence]] = {}
        for call in calls:
            units.setdefault((call.model, call.endpoint_key, call.shape_hash), []).append(call)
        runs.append(
            _Run(
                calls=calls,
                ids=ids,
                days=frozenset(_day(c.collected_at) for c in calls),
                keys=_per_shape(calls),
                units={u: tuple(cs) for u, cs in units.items()},
                local_keys=_per_shape(local),
            )
        )
    return runs


# --- shapes -------------------------------------------------------------------------------


def _enum(value: Any, allowed: Iterable[str], fallback: str) -> Any:
    if value is None:
        return None
    return value if isinstance(value, str) and value in set(allowed) else fallback


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _public_shape(canonical: str) -> PublicShape:
    try:
        data = json.loads(canonical)
    except (ValueError, RecursionError):
        raise InputError("a result holds a request shape that is not readable") from None
    if not isinstance(data, dict) or data.get("v") != SHAPE_ENCODING_VERSION:
        raise InputError("a result holds a request shape of an unknown encoding")
    return PublicShape(
        response_format=_enum(data.get("response_format"), get_args(ResponseFormat), "other"),
        max_tokens_bucket=_enum(data.get("max_tokens_bucket"), get_args(MaxTokensBucket), "other")
        or "unknown",
        length_class=_enum(data.get("length_class"), get_args(LengthClassPublic), "other")
        or "unknown",
        reasoning_enabled=_flag(data.get("reasoning_enabled")),
        reasoning_encoding=_enum(
            data.get("reasoning_encoding"), get_args(ReasoningEncoding), "other"
        ),
        streaming=_flag(data.get("streaming")),
        tools=_flag(data.get("tools")),
    )


def _shapes(results: Sequence[CheckEnvelope], used: set[str]) -> dict[str, PublicShape]:
    return {h: _public_shape(text) for h, text in verified_shapes(results, used).items()}


def _shape_text(shape: PublicShape) -> str:
    return json.dumps(shape.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


# --- the evidential standard --------------------------------------------------------------


def _independent(a: _Run, b: _Run) -> bool:
    return a is not b and not (a.ids & b.ids) and not (a.days & b.days)


def _share(key: KeyResult) -> float:
    return key.n_measurable / key.n_applicable if key.n_applicable else 0.0


def _stat(key: KeyResult) -> RunStat:
    upper = cp_upper(key.k_not, key.n_measurable)
    if upper is None:  # unreachable: n_measurable >= n_min > 0, or k_not > 0
        raise AssertionError("a shown run has measured calls")
    return RunStat(
        k=key.k_not,
        n=key.n_measurable,
        n_applicable=key.n_applicable,
        measurable_share=_share(key),
        verdict=key.verdict,
        verdict_words=verdict_words(key.verdict, key.k_not),
        upper=upper,
        miss=dict(key.miss),
        basis="measured",
    )


def _promised_counts(check: str, run: _Run, unit: _Unit) -> tuple[int, int, int]:
    """(k, n, k_severe) with violations whose parameter was not promised left out."""
    outs = [c.outcomes[check] for c in run.units[unit]]
    promised = [
        o for o in outs if o.cls is CallClass.not_honoured and o.qualifier is Qualifier.promised
    ]
    honoured = sum(o.cls is CallClass.honoured for o in outs)
    return len(promised), honoured + len(promised), sum(o.severe for o in promised)


def _promised_stat(check: str, run: _Run, unit: _Unit, key: KeyResult) -> RunStat:
    """A named row's run on its promised calls only: the basis of the naming rule."""
    k, n, k_severe = _promised_counts(check, run, unit)
    upper = cp_upper(k, n)
    if upper is None:  # unreachable: a key is stubbed before any run has n < n_min here
        raise AssertionError("a promised-basis run has measured calls")
    run_verdict = verdict(k, n, k_severe)
    return RunStat(
        k=k,
        n=n,
        n_applicable=key.n_applicable,
        measurable_share=_share(key),
        verdict=run_verdict,
        verdict_words=verdict_words(run_verdict, k),
        upper=upper,
        miss={name: miss_range(n, rate) for name, rate in MISS_RATES.items()},
        basis="promised_only",
    )


# The exact search stops past this many memo states (or past MAX_EXACT_RUNS runs in one
# component, its recursion depth); the count then is a greedy lower bound.
MEMO_BUDGET = 100_000
MAX_EXACT_RUNS = 400


def _max_independent(runs: Sequence[_Run], *, budget: int | None = None) -> tuple[int, bool]:
    """(size, exact): the size of the largest set of pairwise independent runs, and whether
    it is exact. Past the memo-state budget the size is a lower bound (greedy) instead.

    Runs never share call ids (`_runs` merges any that do), so independence reduces to
    disjoint day sets: a set packing over day sets. It is solved exactly per connected
    component of the "shares a day" relation, by a search memoised on the days already used
    that later runs can still touch, with one budget of memo states shared by all components.
    A component past the budget gets the greedy bound. A bound that reaches the number of
    runs is exact all the same."""
    if any(a.ids & b.ids for a, b in itertools.combinations(runs, 2)):
        raise AssertionError("runs that share call ids are merged before this point")
    left = MEMO_BUDGET if budget is None else budget
    total, exact = 0, True
    for component in sorted(_day_components(runs), key=lambda c: sorted(map(_day_order, c))):
        ordered = tuple(sorted(component, key=_day_order))
        best: int | None = None
        if len(ordered) <= MAX_EXACT_RUNS:
            best, states = _pack(ordered, budget=left)
            left = max(left - states, 0)
        if best is None:
            best = len(_greedy(ordered))
            exact = exact and best == len(ordered)
        total += best
    return total, exact


def _day_order(run: _Run) -> tuple[int, list[date]]:
    """An order on day sets only: inputs given in another order give the same result."""
    return (len(run.days), sorted(run.days))


def _day_components(runs: Sequence[_Run]) -> list[list[_Run]]:
    groups: list[tuple[set[date], list[_Run]]] = []
    for run in runs:
        days, members = set(run.days), [run]
        rest = []
        for group_days, group_runs in groups:
            if group_days & days:
                days |= group_days
                members += group_runs
            else:
                rest.append((group_days, group_runs))
        groups = [*rest, (days, members)]
    return [members for _, members in groups]


def _pack(runs: tuple[_Run, ...], *, budget: int) -> tuple[int | None, int]:
    """(largest packing or None past the budget, memo states created)."""
    later: list[frozenset[date]] = [frozenset()] * (len(runs) + 1)
    for i in range(len(runs) - 1, -1, -1):
        later[i] = later[i + 1] | runs[i].days
    memo: dict[tuple[int, frozenset[date]], int] = {}

    class _OverBudget(Exception):
        pass

    def best(i: int, used: frozenset[date]) -> int:
        if i == len(runs):
            return 0
        state = (i, used)
        if state in memo:
            return memo[state]
        if len(memo) >= budget:
            raise _OverBudget
        memo[state] = -1  # counted now; the value is set below
        skip = best(i + 1, used & later[i + 1])
        value = skip
        if not runs[i].days & used:
            value = max(skip, 1 + best(i + 1, (used | runs[i].days) & later[i + 1]))
        memo[state] = value
        return value

    try:
        return best(0, frozenset()), len(memo)
    except _OverBudget:
        return None, len(memo) + 1


def _greedy(runs: Sequence[_Run]) -> list[_Run]:
    """A set of pairwise independent runs: the largest of the greedy picks that start from
    each run in turn and then take every run, in day order, sharing no day with those taken.
    Starting from each run finds a pair whenever one exists."""
    ordered = sorted(runs, key=_day_order)
    best: list[_Run] = []
    for start in ordered:
        picked, used = [start], set(start.days)
        for run in ordered:
            if run is not start and not run.days & used:
                picked.append(run)
                used |= run.days
        if len(picked) > len(best):
            best = picked
    return best


def _row_words(row_verdict: RowVerdict, n_runs: int, n_independent: int, exact: bool = True) -> str:
    """The summary never claims more independent runs than there are; a lower bound is
    worded "at least"."""
    if row_verdict == "inconsistent_across_runs":
        return INCONSISTENT
    if n_independent == n_runs:
        where = "in both runs" if n_runs == 2 else f"in all {n_runs} runs"
    elif exact:
        where = f"in all {n_runs} runs shown ({n_independent} independent)"
    else:
        where = f"in all {n_runs} runs shown (at least {n_independent} independent)"
    if row_verdict == "flagged":
        return f"flagged {where}"
    if row_verdict == "violation_observed_not_flagged":
        return f"violation observed {where}, not flagged"
    return f"no violation observed {where}"


def _unpromised_reason(
    check: str, evidence: Sequence[tuple[_Run, _Unit]], verdicts: Sequence[Verdict]
) -> str | None:
    """For a named key: None when every run's verdict also holds on its promised calls alone
    (violations whose parameter was not promised dropped); else the stub reason."""
    changed = False
    qualifiers: set[Qualifier | None] = set()
    for (run, unit), run_verdict in zip(evidence, verdicts, strict=True):
        violations = [
            o
            for o in (c.outcomes[check] for c in run.units[unit])
            if o.cls is CallClass.not_honoured
        ]
        if any(o.qualifier is None for o in violations):
            changed = True  # fail closed: a violation with no promise recorded at all
        if verdict(*_promised_counts(check, run, unit)) is not run_verdict:
            changed = True
        qualifiers |= {o.qualifier for o in violations if o.qualifier is not Qualifier.promised}
    if not changed:
        return None
    if Qualifier.not_advertised in qualifiers:
        return NOT_ADVERTISED
    return PROMISE_NOT_RECORDED


def _stub(model: str, ekey: str, shape: PublicShape, check: str, named: bool, reason: str) -> Stub:
    # An unnamed key's reason is collapsed to the generic one, except the few that say
    # nothing about the endpoint's routing (`_UNNAMED_REASONS`).
    return Stub(
        model=model,
        label=ekey.removesuffix(PROVIDER_ONLY_SUFFIX) if named else UNNAMED_ENDPOINT,
        shape=shape,
        check=check,
        reason=reason if named or reason in _UNNAMED_REASONS else BELOW_STANDARD,
    )


def _applies(key: _Key, runs: Sequence[_Run]) -> bool:
    """The check applied to some call of this key, in some run."""
    return any((found := run.keys.get(key)) is not None and found.n_applicable for run in runs)


def _judge_key(
    key: _Key,
    runs: Sequence[_Run],
    shape: PublicShape,
    named: bool,
    provider_only: bool,
) -> _Candidate | Stub | None:
    """A candidate row, a stub, or None (the check applied to no call of this key)."""
    model, ekey, shape_hash, check = key
    if not _applies(key, runs):
        return None
    present = [(run, k) for run in runs if (k := run.keys.get(key)) is not None]
    unit = (model, ekey, shape_hash)

    def stub(reason: str) -> Stub:
        return _stub(model, ekey, shape, check, named, reason)

    if provider_only:
        return stub(NOT_DISTINGUISHABLE)
    if not all(c.endpoint_confirmed is True for run, _ in present for c in run.units[unit]):
        return stub(NOT_CONFIRMED)
    qualifying = [(run, k) for run, k in present if k.n_measurable >= N_MIN]
    if not any(_independent(a, b) for a, _ in qualifying for b, _ in qualifying):
        return stub(BELOW_STANDARD)
    # Every qualifying run is shown, paired or not; so is every shorter run with a violation
    # (a flag needs no n_min): it can make the row inconsistent, never be dropped from it.
    shown = [(run, k) for run, k in present if k.n_measurable >= N_MIN or k.k_not > 0]
    # Unmeasurable calls are where violators land; a row needs most of every
    # present run's applicable calls measurable, shown or not. A run in which the check applied
    # to no call takes no part.
    if any(mostly_unmeasurable(k.n_measurable, k.n_applicable) for _, k in present):
        return stub(MOSTLY_UNMEASURABLE)
    # Violations seen locally that all rest on think tags in answers: never published,
    # neither as a violation nor as a row with none.
    local = [lk for run in runs if (lk := run.local_keys.get(key)) is not None]
    if any(lk.k_not for lk in local) and not any(k.k_not for _, k in present):
        return stub(TAGS_ONLY)
    verdicts = [k.verdict for _, k in shown]
    evidence = tuple((run, unit) for run, _ in shown)
    if named and any(k.k_not for _, k in shown):
        reason = _unpromised_reason(check, evidence, verdicts)
        if reason is not None:
            return stub(reason)
    row_verdict: RowVerdict = "inconsistent_across_runs"
    if len(set(verdicts)) == 1:
        row_verdict = _ROW_VERDICT[verdicts[0]]
    promised_basis = named and any(k.k_not for _, k in shown)
    # At least N_MIN calls on the basis that is shown, in every shown run (a short run with
    # a violation included, so a named row never rests on one).
    if promised_basis and any(_promised_counts(check, run, unit)[1] < N_MIN for run, _ in shown):
        return stub(BELOW_STANDARD)
    n_independent, independent_exact = _max_independent([run for run, _ in shown])
    stats = sorted(
        (_promised_stat(check, run, unit, k) if promised_basis else _stat(k) for run, k in shown),
        key=_stat_order,
    )
    return _Candidate(
        model=model,
        ekey=ekey,
        shape_hash=shape_hash,
        shape=shape,
        check=check,
        verdict=row_verdict,
        stats=tuple(stats),
        evidence=evidence,
        named=named,
        n_independent=n_independent,
        independent_exact=independent_exact,
    )


def _stat_order(stat: RunStat) -> tuple[int, int, str, float]:
    # The verdict words separate runs with equal counts but different severity.
    return (stat.k, stat.n, stat.verdict_words, stat.upper)


_ROW_VERDICT: dict[Verdict, RowVerdict] = {
    Verdict.flagged: "flagged",
    Verdict.violation_observed_not_flagged: "violation_observed_not_flagged",
    Verdict.no_violation_observed: "no_violation_observed",
    # n >= n_min on every shown run, so `insufficient_evidence` cannot be a run's verdict;
    # mapped to the cautious row verdict all the same.
    Verdict.insufficient_evidence: "inconsistent_across_runs",
}


def publishable_id(text: str) -> bool:
    """Shaped like a catalogue id (a model name or an approved endpoint tag)."""
    return len(text) <= MAX_MODEL_CHARS and _PUBLISHABLE_MODEL.match(text) is not None


publishable_model = publishable_id


def publishable_provider(text: str) -> bool:
    """A provider display name: letters, digits, single spaces and . _ & -; no slash."""
    return len(text) <= MAX_PROVIDER_CHARS and _PUBLISHABLE_PROVIDER.match(text) is not None


def _collided(keys: Iterable[_Key], shapes: dict[str, PublicShape]) -> set[_Key]:
    """The keys whose (model, check, public shape) another private shape shares, on the same
    endpoint or any other, named or anonymised: published, they would
    look alike (or pool) though they are not one request. The one collision rule."""
    keys = list(keys)
    hashes: dict[tuple[str, str, str], set[str]] = {}
    for model, _, shape_hash, check in keys:
        hashes.setdefault((model, check, _shape_text(shapes[shape_hash])), set()).add(shape_hash)
    return {key for key in keys if len(hashes[(key[0], key[3], _shape_text(shapes[key[2]]))]) > 1}


def _falls_short(result: _Candidate | Stub | None) -> bool:
    """A stub for a reason of evidence, not of policy or naming."""
    return isinstance(result, Stub) and result.reason in _EVIDENTIAL


def _judge(
    runs: Sequence[_Run],
    shapes: dict[str, PublicShape],
    statuses: dict[str, str],
    provider_only: set[str],
    label_problems: dict[str, tuple[str, str]],
) -> tuple[list[_Candidate], list[Stub], bool]:
    """(candidates, stubs, whether some key the report looked at fell short of the
    standard for a row)."""
    candidates: list[_Candidate] = []
    stubs: list[Stub] = []
    # Keys with no derivable provider (never shown) are judged for the exit code; each one that
    # applied is withheld under one generic stub, so the public count includes it. The stub
    # names nothing of the endpoint or the shape (and the model only when publishable).
    unshown = sorted({k for run in runs for k in run.keys if k[1] not in statuses})
    insufficient = any(
        _falls_short(_judge_key(key, runs, _UNSHOWN_SHAPE, False, False)) for key in unshown
    )
    stubs += [
        Stub(
            model=key[0] if publishable_id(key[0]) else MODEL_NOT_SHOWN,
            label=UNNAMED_ENDPOINT,
            shape=_UNSHOWN_SHAPE,
            check=key[3],
            reason=NOT_IDENTIFIED,
        )
        for key in unshown
        if _applies(key, runs)
    ]
    # After do-not-publish removal (the runs hold no withheld call), over the keys where the
    # check applied (a key with no applicable call is never shown, so it collides with none),
    # all endpoints in one pass, so the two-provider guard never sees look-alike shapes.
    keys = sorted({k for run in runs for k in run.keys if k[1] in statuses})
    collided = _collided((k for k in keys if _applies(k, runs)), shapes)
    for key in keys:
        ekey, shape_hash = key[1], key[2]
        named = statuses[ekey] in NAMING
        result: _Candidate | Stub | None
        if key in collided:
            result = _stub(key[0], ekey, shapes[shape_hash], key[3], named, NOT_IN_PUBLIC)
        else:
            result = _judge_key(key, runs, shapes[shape_hash], named, ekey in provider_only)
        # Read before a label or model problem replaces the reason (an unnamed key's reason
        # is already collapsed, always to an evidential one).
        insufficient = insufficient or _falls_short(result)
        model_ok = publishable_id(key[0])
        problem = label_problems.get(ekey) if named else None
        if result is not None and (not model_ok or problem is not None):
            # A model or label that is not publishable is replaced, nothing else: the stub
            # keeps the rest. Both together: one stub that prints neither (nor the provider).
            if problem is None:
                label = ekey.removesuffix(PROVIDER_ONLY_SUFFIX) if named else UNNAMED_ENDPOINT
            else:
                label = problem[1] if model_ok else LABEL_NOT_SHOWN
            result = Stub(
                model=key[0] if model_ok else MODEL_NOT_SHOWN,
                label=label,
                shape=shapes[shape_hash],
                check=key[3],
                reason=problem[0] if model_ok and problem is not None else MODEL_NOT_PUBLISHABLE,
            )
        if isinstance(result, Stub):
            stubs.append(result)
        elif result is not None:
            candidates.append(result)
    return candidates, stubs, insufficient


# --- anonymisation ------------------------------------------------------------------------


def _n_providers(ekeys: Iterable[str], tokens: dict[str, frozenset[str]]) -> int:
    """Distinct providers among endpoints: endpoints sharing a provider name, a tag prefix or
    a policy entry are one provider."""
    groups: list[set[str]] = []
    for ekey in set(ekeys):
        merged = set(tokens[ekey])
        rest = []
        for group in groups:
            if group & merged:
                merged |= group
            else:
                rest.append(group)
        groups = [*rest, merged]
    return len(groups)


def _counts_as_flagged(c: _Candidate) -> bool:
    """For the guards, a flagged row, or an inconsistent one with a flagged run."""
    if c.verdict == "flagged":
        return True
    return c.verdict == "inconsistent_across_runs" and any(
        s.verdict is Verdict.flagged for s in c.stats
    )


def _sort_tuple(c: _Candidate) -> tuple[Any, ...]:
    return (
        c.model,
        _shape_text(c.shape),
        c.check,
        c.verdict,
        tuple(_stat_order(s) for s in c.stats),
    )


def _letters(index: int) -> str:
    out = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def _pseudonyms(rows: Sequence[_Candidate]) -> dict[tuple[str, str], str]:
    """Letters per (model, endpoint key), restarting for every model: the same
    letter on two models' rows says nothing, so a provider serving several models cannot be
    traced across them. Within a model the order follows the public evidence only."""
    by_endpoint: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
    for row in rows:
        by_endpoint.setdefault((row.model, row.ekey), []).append(_sort_tuple(row))

    def order(unit: tuple[str, str]) -> tuple[Any, ...]:
        tuples = tuple(sorted(by_endpoint[unit]))
        digest = hashlib.sha256(repr(tuples).encode("utf-8")).hexdigest()
        return (tuples[0], tuples, digest)

    letters: dict[tuple[str, str], str] = {}
    for model in sorted({model for model, _ in by_endpoint}):
        ranked = sorted((u for u in by_endpoint if u[0] == model), key=order)
        letters |= {unit: f"Provider {_letters(i)}" for i, unit in enumerate(ranked)}
    return letters


# --- report -------------------------------------------------------------------------------


def _endpoint_facts(
    runs: Sequence[_Run], policy: Policy
) -> tuple[dict[str, str], dict[str, frozenset[str]], set[str], dict[str, tuple[str, str]]]:
    """Per endpoint key with a derivable provider: its policy status (most restrictive over
    its calls), its provider tokens, whether it is a provider-only key, and, for a named key
    whose label may not be printed, (why not, the label its stubs carry instead)."""
    calls_of: dict[str, list[CallEvidence]] = {}
    for run in runs:
        for call in run.calls:
            calls_of.setdefault(call.endpoint_key, []).append(call)
    statuses: dict[str, str] = {}
    tokens: dict[str, frozenset[str]] = {}
    provider_only: set[str] = set()
    problems: dict[str, tuple[str, str]] = {}
    for ekey, calls in calls_of.items():
        names = set().union(*(_provider_names(c) for c in calls))
        if ekey == UNIDENTIFIED or not names:
            continue
        statuses[ekey] = most_restrictive({policy.status_of(c.provider, c.endpoint) for c in calls})
        entries = {
            f"entry:{key}"
            for key, entry in policy.providers.items()
            if key in names or names & set(entry.aliases)
        }
        tokens[ekey] = frozenset(names | entries)
        only = all(c.endpoint is None for c in calls)
        if only:
            provider_only.add(ekey)
        if statuses[ekey] in NAMING:
            problem = _label_problem(ekey, calls, policy, only)
            if problem is not None:
                problems[ekey] = (problem, _provider_label(calls, policy))
    return statuses, tokens, provider_only, problems


def _provider_label(calls: Sequence[CallEvidence], policy: Policy) -> str:
    """A withheld endpoint stays attributable to its named provider. A stub
    whose tag may not be printed carries the provider key of the one naming entry its endpoint
    matches (publisher-written, and printed only when it is a plain display name), else
    "(not shown)"; the tag itself is never printed. Entries are matched as `status_of` does:
    on the record provider and the tag prefix (a tag without "/" whole)."""
    lookup = {
        normalise(name)
        for c in calls
        for name in (c.provider, None if c.endpoint is None else c.endpoint.split("/", 1)[0])
        if name is not None and normalise(name)
    }
    naming = [
        key
        for key, entry in policy.providers.items()
        if entry.status in NAMING and (key in lookup or lookup & set(entry.aliases))
    ]
    if len(naming) == 1 and publishable_provider(naming[0]):
        return f"{naming[0]} {ENDPOINT_NOT_SHOWN}"
    return LABEL_NOT_SHOWN


def _label_problem(
    ekey: str, calls: Sequence[CallEvidence], policy: Policy, provider_only: bool
) -> str | None:
    """Why a named key's label may not be printed, or None. A tag must be listed in the policy
    and shaped like an id; a provider-only label must be a plain display name."""
    if provider_only:
        ok = publishable_provider(ekey.removesuffix(PROVIDER_ONLY_SUFFIX))
        return None if ok else TAG_NOT_PUBLISHABLE
    if not all(policy.approved_tag(c.provider, c.endpoint) for c in calls):
        return TAG_NOT_APPROVED
    return None if publishable_id(ekey) else TAG_NOT_PUBLISHABLE


def _published_calls(published: Sequence[_Candidate]) -> list[CallEvidence]:
    return [c for cand in published for run, unit in cand.evidence for c in run.units[unit]]


def _window_and_source(published: Sequence[_Candidate]) -> tuple[str, str]:
    calls = _published_calls(published)
    if not calls:
        return NO_WINDOW, GENERIC_SOURCE
    days = sorted(_day(c.collected_at) for c in calls)
    window = f"{days[0].isoformat()}..{days[-1].isoformat()}"
    source = OPENROUTER if all(c.source == "openrouter" for c in calls) else GENERIC_SOURCE
    return window, source


def _limits_text(source: str, basis: str | None) -> str:
    text = LIMITS_TEXT if source == OPENROUTER else LIMITS_TEXT_LOGS
    return f"{text} {THINK_TAGS_NOT_JUDGED_TEXT}" if basis == "off" else text


def report(
    envelopes: Sequence[Envelope],
    *,
    policy: Policy,
    today: date,
    fmt: Format = "md",
) -> ReportEnvelope:
    """The public report over saved check results. `fmt` ("md" or "json") is validated here
    and chosen at rendering time (`render`); the envelope is the same for both."""
    if fmt not in FORMATS:
        raise InputError("format must be md or json")
    if not isinstance(policy, Policy):
        raise InputError("policy must be a loaded Policy")
    policy.check_fresh(today)
    results = _distinct(envelopes)
    removed = _withheld_endpoints(results, policy)
    # Judgement bases are compared after removal (a withheld call takes no part) and
    # before runs are merged, which would report a mixed call as a conflict instead.
    basis = check_one_basis(
        c for env in results for c in env.payload.calls if c.endpoint_key not in removed
    )
    runs = _runs(results, removed)
    # A result whose every call was withheld leaves no trace, not even its completion.
    contributing = [
        env for env in results if any(c.endpoint_key not in removed for c in env.payload.calls)
    ]
    statuses, tokens, provider_only, label_problems = _endpoint_facts(runs, policy)
    used = {k[2] for run in runs for k in run.keys if k[1] in statuses}
    shapes = _shapes(results, used)
    candidates, judged_stubs, considered_insufficient = _judge(
        runs, shapes, statuses, provider_only, label_problems
    )

    rows = [c for c in candidates if c.named]
    anonymised = [c for c in candidates if not c.named]
    groups: dict[tuple[str, str, str], list[_Candidate]] = {}
    for cand in anonymised:
        groups.setdefault((cand.model, cand.shape_hash, cand.check), []).append(cand)
    pooled: dict[str, list[_Candidate]] = {}
    shown_anonymised: list[_Candidate] = []
    for members in groups.values():
        all_flagged = all(_counts_as_flagged(m) for m in members)
        if _n_providers((m.ekey for m in members), tokens) >= 2 and not all_flagged:
            shown_anonymised += members
        else:
            pooled.setdefault(members[0].check, []).extend(members)

    aggregates: list[PublicAggregate] = []
    stubs = list(judged_stubs)
    aggregated: list[_Candidate] = []
    for check in CHECKS:
        members = pooled.get(check, [])
        if not members:
            continue
        endpoints = {m.ekey for m in members}
        k = len({m.ekey for m in members if _counts_as_flagged(m)})
        if _n_providers(endpoints, tokens) >= 2 and k < len(endpoints):
            aggregates.append(
                PublicAggregate(
                    check=check,
                    n_endpoints=len(endpoints),  # distinct endpoints, not rows
                    k_flagged=k,  # endpoints with at least one flagged row
                    n_models=len({m.model for m in members}),
                )
            )
            aggregated += members
        else:
            stubs += [
                Stub(
                    model=m.model,
                    label=UNNAMED_ENDPOINT,
                    shape=m.shape,
                    check=m.check,
                    reason=WOULD_IDENTIFY,  # The evidence met the standard
                )
                for m in members
            ]

    letters = _pseudonyms(shown_anonymised)
    public_rows = sorted(
        (
            PublicRow(
                model=c.model,
                label=c.ekey if c.named else letters[(c.model, c.ekey)],
                shape=c.shape,
                check=c.check,
                verdict=c.verdict,
                verdict_words=_row_words(
                    c.verdict, len(c.stats), c.n_independent, c.independent_exact
                ),
                anonymised=not c.named,
                runs=list(c.stats),
            )
            for c in [*rows, *shown_anonymised]
        ),
        key=lambda r: (
            r.model,
            _shape_text(r.shape),
            CHECKS.index(r.check),
            r.label,
            r.verdict,
            tuple(_stat_order(s) for s in r.runs),
        ),
    )
    stubs.sort(
        key=lambda s: (s.model, _shape_text(s.shape), CHECKS.index(s.check), s.label, s.reason)
    )
    published = [*rows, *shown_anonymised, *aggregated]
    window, source = _window_and_source(published)
    public_shapes = sorted({r.shape for r in public_rows}, key=_shape_text)
    # Any key considered (after do-not-publish removal), published or not,
    # flagged in some run, including a key with no derivable provider or an unidentified one
    # (never shown). Any violation counts too, flagged or not, on every such key.
    considered_flagged = any(
        key.verdict is Verdict.flagged for run in runs for key in run.local_keys.values()
    )
    considered_violation = any(key.k_not > 0 for run in runs for key in run.local_keys.values())
    envelope = ReportEnvelope(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        command="report",
        completion=worst_completion(env.completion for env in contributing),
        run=PublicRun(
            args={"command": "report"}, thresholds=dict(THRESHOLDS), shapes=public_shapes
        ),
        payload=ReportPayload(
            window=window,
            source=source,
            rows=public_rows,
            withheld=stubs,
            withheld_count=len(stubs),
            aggregates=aggregates,
            limits_text=_limits_text(source, basis),
        ),
    )
    return envelope.with_considered(
        considered_flagged, considered_violation, considered_insufficient
    )


# --- rendering ----------------------------------------------------------------------------


def _onoff(value: bool | None) -> str:
    return "not recorded" if value is None else ("on" if value else "off")


def _shape_words(shape: PublicShape) -> str:
    encoding = shape.reasoning_encoding or "not recorded"
    return (
        f"format {shape.response_format or 'not recorded'}, "
        f"max_tokens {shape.max_tokens_bucket}, length {shape.length_class}, "
        f"reasoning {_onoff(shape.reasoning_enabled)} ({encoding}), "
        f"streaming {_onoff(shape.streaming)}, tools {_onoff(shape.tools)}"
    )


def _run_words(stat: RunStat) -> str:
    miss = " / ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in stat.miss.values())
    rates = "/".join(str(round(float(r) * 100)) for r in stat.miss)
    basis = " [unpromised violations excluded]" if stat.basis == "promised_only" else ""
    measurable = round(stat.measurable_share * stat.n_applicable)
    return (
        f"{stat.k}/{stat.n} ({stat.verdict_words}){basis}, "
        f"measurable {measurable} of {stat.n_applicable} applicable "
        f"({stat.measurable_share:.0%}), upper {stat.upper:.2f}, "
        f"miss at {rates}%: {miss}"
    )


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def render_markdown(env: ReportEnvelope) -> str:
    p = env.payload
    lines = ["# provcheck public report", ""]
    if p.window == NO_WINDOW:
        lines.append("No row is published.")
    else:
        route = (
            f"as observed through {p.source}"
            if p.source == OPENROUTER
            else "as recorded in the supplied logs"
        )
        lines.append(
            "Measured behaviour per model, endpoint, request shape and check, "
            f"{route} in {p.window}. "
            "Every run is shown with its own counts."
        )
    if env.completion.reason is not None:
        lines += ["", f"Note: {env.completion.reason}."]
    lines += ["", "## Published rows", ""]
    if p.rows:
        lines += _table(
            ["Model", "Endpoint", "Shape", "Check", "Verdict", "Runs"],
            [
                [
                    markdown_cell(r.model),
                    markdown_cell(r.label),
                    _shape_words(r.shape),
                    r.check,
                    r.verdict_words,
                    "; ".join(f"run {i}: {_run_words(s)}" for i, s in enumerate(r.runs, 1)),
                ]
                for r in p.rows
            ],
        )
    else:
        lines.append("none")
    if p.aggregates:
        lines += ["", "## Unnamed endpoints across models", ""]
        lines += [
            f"- {a.check}: unnamed endpoints: {a.k_flagged} flagged of {a.n_endpoints}, "
            f"across {a.n_models} {'model' if a.n_models == 1 else 'models'}"
            for a in p.aggregates
        ]
    lines += ["", f"## Withheld ({p.withheld_count})", ""]
    if p.withheld:
        lines += _table(
            ["Model", "Endpoint", "Shape", "Check", "Status"],
            [
                [
                    markdown_cell(s.model),
                    markdown_cell(s.label),
                    _shape_words(s.shape),
                    s.check,
                    f"not shown: {s.reason}",
                ]
                for s in p.withheld
            ],
        )
    else:
        lines.append("none")
    lines += ["", "## What this cannot tell you", "", p.limits_text]
    letters = sorted({r.label for r in p.rows if r.anonymised}, key=lambda b: (len(b), b))
    if letters:
        lines += [
            "",
            f"{', '.join(markdown_cell(b) for b in letters)}: providers this report does "
            "not name. Letters are assigned per model: a letter under one model says "
            "nothing about the same letter under another.",
        ]
    return ascii_only("\n".join(lines) + "\n")


def render_json(env: ReportEnvelope) -> str:
    return json.dumps(env.model_dump(mode="json"), indent=2, ensure_ascii=True) + "\n"


def render(env: ReportEnvelope, fmt: Format = "md") -> str:
    if fmt == "md":
        return render_markdown(env)
    if fmt == "json":
        return render_json(env)
    raise InputError("format must be md or json")
