"""Provisional library API: one function per command, each returning an envelope.

Every function raises a subclass of `provcheck.ToolError` on refusal (the command line exits 2).
The command-line exit code of an envelope is `provcheck.exitcodes.exit_code(envelope)`.

Example (offline, from the repository root)::

    >>> from provcheck import api
    >>> from provcheck.exitcodes import exit_code
    >>> env = api.check(["examples/logs/quickstart.csv"])
    >>> len(env.payload.calls)
    24
    >>> exit_code(env)
    1
"""

from __future__ import annotations

import contextlib
import os
import random
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal

from provcheck import __version__
from provcheck.adapters import read_logs
from provcheck.catalogue import CatalogueSnapshot, fetch_catalogue, parse_model_id, parse_tag
from provcheck.checks import CHECKS
from provcheck.core.aggregate import KeyResult, aggregate, evidence, unique_calls
from provcheck.core.model import CallRecord
from provcheck.core.shape import canonical, shape_hash, shape_of
from provcheck.envelope import (
    CUSTOM_PROBE,
    NOTICE,
    PUBLIC_PROBE,
    SCHEMA_VERSION,
    THRESHOLDS,
    CheckEnvelope,
    CheckPayload,
    Completion,
    CompletionStatus,
    EndpointFacts,
    Envelope,
    ProbeEnvelope,
    ProbePayload,
    ProbePlanSummary,
    ReportEnvelope,
    Run,
    SelectEnvelope,
    SkippedRow,
    WatchEnvelope,
    load_envelopes,
    run_basis,
)
from provcheck.errors import InputError, RefusedError
from provcheck.io import PathLike
from provcheck.money import (
    NO_PAID,
    SHIPPED_PREREQUISITES,
    Budget,
    PaidPrerequisites,
    Spend,
    decimal_text,
    paid_problem,
    parse_cap,
)
from provcheck.net.http import HttpxTransport, Transport
from provcheck.net.redact import api_key_from_env
from provcheck.net.verify import F_PRICE_COMPLETION, F_PRICE_PROMPT
from provcheck.policy import Policy
from provcheck.probe.plan import ARMS, MAX_CALLS, MIN_CALLS, NOT_COMPUTABLE, ProbePlan, make_plan
from provcheck.probe.run import run_probe
from provcheck.probe.shapes import ProbeShape, load_shape
from provcheck.report import Format
from provcheck.report import report as _report
from provcheck.select import select as _select
from provcheck.watch import run as _watch
from provcheck.watch.run import LivenessArgs, WatchRun
from provcheck.watch.run import WatchInterrupted as WatchInterrupted  # raised by watch
from provcheck.watch.state import StateDir

DEFAULT_SHAPE = "builtin:short-text"
NO_CAP = "a paid probe needs a cap (--cap USD), or --dry-run"
NO_ATTRIBUTION = "a paid probe needs --attribution on or off"
NO_BYOK = (
    "a paid probe needs --allow-byok: a call may be served on your own provider key; the "
    "provider's bill is outside the cap"
)
NOTHING_PLANNED = "no endpoint can be probed: every endpoint was skipped"
NO_LIVENESS_CAP = "liveness needs a cap (--cap USD)"
NO_LIVENESS_BYOK = (
    "liveness needs --allow-byok: a call may be served on your own provider key; the "
    "provider's bill is outside the cap"
)
NO_LIVENESS_ATTRIBUTION = "liveness needs --attribution on or off"


def measurable_share(keys: Sequence[KeyResult]) -> dict[str, float | None]:
    """Per check: measurable / applicable calls over the pooled keys (which partition the
    calls by model and endpoint); None when no call applied (not 0.0: nothing was measured
    and nothing failed to be)."""
    share: dict[str, float | None] = {}
    for check in CHECKS:
        pooled = [k for k in keys if k.is_pooled and k.check == check]
        applicable = sum(k.n_applicable for k in pooled)
        measurable = sum(k.n_measurable for k in pooled)
        share[check] = measurable / applicable if applicable else None
    return share


def check(
    paths: Sequence[PathLike], *, format: str | None = None, think_tags: bool = True
) -> CheckEnvelope:
    """Read call logs offline and judge every key. Returns a `CheckEnvelope`: `payload.keys`
    holds one result per model, endpoint, request shape and check, and also one pooled result
    (`key.is_pooled`) per model, endpoint and check that covers all of that endpoint's shapes.
    Filter with `not key.is_pooled` to count each observation once.

    >>> from provcheck import api
    >>> env = api.check(["examples/logs/quickstart.csv"])
    >>> env.command, len(env.payload.calls)
    ('check', 24)
    >>> len(env.payload.keys), len([k for k in env.payload.keys if not k.is_pooled])
    (12, 6)

    `format` is "csv", "litellm" or None
    (detect; mixed formats are refused). `think_tags=False` leaves think tags in answers
    unjudged (the reasoning field and the counts still are); `select` and `report` refuse to
    pool such results with judged ones."""
    started = datetime.now(UTC)
    if isinstance(paths, str | os.PathLike):
        raise InputError("paths must be a list of log files")
    if not paths:
        raise InputError("no log given")
    records = read_logs(paths, format, think_tags=think_tags)
    calls = sorted(unique_calls(evidence(records, think_tags=think_tags)), key=lambda c: c.call_id)
    keys = aggregate(calls)
    shapes = {shape_hash(shape_of(r)): canonical(shape_of(r)) for r in records}
    return CheckEnvelope(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        result_id=str(uuid.uuid4()),
        command="check",
        notice=NOTICE,
        completion=Completion(status=CompletionStatus.complete, reason=None),
        run=Run(
            started=started,
            finished=datetime.now(UTC),
            args={
                "command": "check",
                "format": format or "auto",
                "think_tags": run_basis(calls, empty="on" if think_tags else "off"),
            },
            thresholds=dict(THRESHOLDS),
            shapes=dict(sorted(shapes.items())),
        ),
        payload=CheckPayload(calls=calls, keys=keys, measurable_share=measurable_share(keys)),
    )


def _envelopes(results: Sequence[PathLike | Envelope]) -> list[Envelope]:
    """In-memory envelopes as they are; anything else is read as a result file."""
    if isinstance(results, str | os.PathLike):
        raise InputError("results must be a list of result files")
    return load_envelopes(results)


def select(
    results: Sequence[PathLike | CheckEnvelope | ProbeEnvelope],
    *,
    needs: Iterable[str],
    top: int | None = None,
    merge: bool = False,
    ignore_other_flags: bool = False,
) -> SelectEnvelope:
    """Rank endpoints per shape on saved check and probe results (paths or envelopes); `needs`
    are "reasoning-off", "max-tokens" and/or "json"."""
    return _select(
        _envelopes(results),
        needs=needs,
        top=top,
        merge=merge,
        ignore_other_flags=ignore_other_flags,
    )


def report(
    results: Sequence[PathLike | CheckEnvelope],
    *,
    policy: PathLike | Policy,
    today: date | None = None,
    fmt: Format = "md",
) -> ReportEnvelope:
    """The public report over saved check results (paths or envelopes). `policy` is a policy
    file or a loaded `Policy`; `today` (default: the system UTC date) dates its age check.
    The policy is checked before any result is read."""
    day = datetime.now(UTC).date() if today is None else today
    if isinstance(results, str | os.PathLike):
        raise InputError("results must be a list of result files")
    loaded = policy if isinstance(policy, Policy) else Policy.load(policy, today=day)
    return _report(_envelopes(results), policy=loaded, today=day, fmt=fmt)


# --- probe ----------------------------------------------------------------------------------


def _cap(value: object) -> Decimal:
    """A cap given as `--cap` text or a `Decimal`, by the `--cap` rule (never echoed)."""
    if isinstance(value, str):
        return parse_cap(value)
    if isinstance(value, Decimal) and value.is_finite():
        return parse_cap(format(value, "f"))
    raise InputError("a cap must be a decimal amount in USD")


def _arms(arms: Sequence[str]) -> tuple[str, ...]:
    """The arms, checked before any request (`make_plan` applies the same rule)."""
    if isinstance(arms, str):
        raise InputError("arms must be a list of arms")
    given = tuple(arms)
    if not given or len(set(given)) != len(given) or not set(given) <= set(ARMS):
        raise InputError("arms must be distinct and from: " + ", ".join(ARMS))
    return given


def _calls(calls: int) -> int:
    if isinstance(calls, bool) or not isinstance(calls, int) or not MIN_CALLS <= calls <= MAX_CALLS:
        raise InputError(f"calls must be from {MIN_CALLS} to {MAX_CALLS}")
    return calls


def _tags(endpoints: Sequence[str] | None) -> list[str] | None:
    if endpoints is None:
        return None
    if isinstance(endpoints, str):
        raise InputError("endpoints must be a list of endpoint tags")
    tags = [parse_tag(t) for t in endpoints]
    if not tags:
        raise InputError("no endpoint tag given")
    return tags


def _policy(policy: PathLike | Policy | None, today: date) -> Policy | None:
    if policy is None:
        return None
    if isinstance(policy, Policy):
        policy.check_fresh(today)
        return policy
    return Policy.load(policy, today=today)


FACT_CHARS = 256  # every free-text catalogue string kept in `EndpointFacts` is cut to this


def _cut(value: str | None) -> str | None:
    return None if value is None else value[:FACT_CHARS]


def _facts(snapshot: CatalogueSnapshot) -> list[EndpointFacts]:
    """The catalogue's facts of every endpoint it listed, by tag; each free-text string at most
    256 characters (a hostile catalogue cannot bloat the result). The tag is an identifier,
    validated (at most 259 characters), and kept whole: it joins the facts to the calls."""
    out = []
    for e in sorted(snapshot.endpoints, key=lambda e: e.tag):
        prices = dict(e.pricing.raw.prices) if e.pricing is not None else {}
        params = (
            None
            if e.supported_parameters is None
            else sorted({p[:FACT_CHARS] for p in e.supported_parameters})
        )
        out.append(
            EndpointFacts(
                tag=e.tag,
                provider_name=_cut(e.provider_name),
                quantization=_cut(e.quantization),
                service_tier=_cut(e.service_tier),
                supported_parameters=params,
                price_prompt=_cut(prices.get(F_PRICE_PROMPT)),
                price_completion=_cut(prices.get(F_PRICE_COMPLETION)),
                max_completion_tokens=e.max_completion_tokens,
            )
        )
    return out


def _summary(plan: ProbePlan, *, posts: int, no_route: Sequence[str]) -> ProbePlanSummary:
    return ProbePlanSummary(
        shape=plan.shape_name,
        arms=list(plan.arms),
        calls_per_endpoint=plan.calls_per_endpoint,
        planned=len(plan.planned),
        posts=posts,
        reservation_per_call={
            e.tag: NOT_COMPUTABLE if e.reservation is None else decimal_text(e.reservation)
            for e in plan.endpoints
        },
        skipped=[
            SkippedRow(tag=s.tag, reason=s.reason, requested=s.requested) for s in plan.skipped
        ],
        no_route=list(no_route),
        paid_refused={e.tag: e.paid_problem for e in plan.endpoints if e.paid_problem is not None},
    )


def probe(
    model: str,
    *,
    cap: Decimal | str | None = None,
    dry_run: bool = False,
    shape: str | None = None,
    calls: int = 8,
    endpoints: Sequence[str] | None = None,
    arms: Sequence[str] = ("default",),
    attribution: bool | None = None,
    allow_byok: bool = False,
    policy: PathLike | Policy | None = None,
    transport: Transport | None = None,
    prereq: PaidPrerequisites = SHIPPED_PREREQUISITES,
    now: Callable[[], datetime] | None = None,
    rng: random.Random | None = None,
    sleep: Callable[[float], None] | None = None,
    ask_attribution: Callable[[], bool] | None = None,
) -> ProbeEnvelope:
    """Probe one model's endpoints with `calls` calls per endpoint and arm (`dry_run`: plan
    only, no paid call, no cap needed). `shape` is `builtin:NAME` (default short-text) or a
    custom shape file. Without `transport` the key is read from the environment.

    Refused (`ToolError`) before any request: a bad model id, tag, shape, policy (or a policy
    stale on `now`'s date), arm or call count, a missing key, and for a paid run a missing or
    bad cap, BYOK not acknowledged, or attribution not chosen. `ask_attribution` (the CLI's
    question) is called only when a paid run has passed every one of those checks and the key
    was read, so a refused run is never asked. After the catalogue GET and
    before any POST: a refused catalogue, a paid prerequisite not met (`prereq`; the shipped
    one refuses every paid call), nothing planned, and, in 0.1, every paid call whatever
    `transport` and `prereq` are (the paid runner refuses at its entry). 401/402 on the first
    POST is refused too, and so is an interrupt before it (re-raised).
    """
    clock = now if now is not None else (lambda: datetime.now(UTC))
    started = clock()
    parse_model_id(model)
    tags = _tags(endpoints)
    loaded_shape = load_shape(DEFAULT_SHAPE if shape is None else shape)
    arm_list = _arms(arms)
    per_arm = _calls(calls)
    loaded_policy = _policy(policy, started.date())
    budget_cap = None if cap is None else _cap(cap)  # a dry run checks a given cap, then ignores it
    paid_cap = None if dry_run else budget_cap
    if not dry_run:
        if paid_cap is None:
            raise InputError(NO_CAP)
        if not allow_byok:
            raise RefusedError(NO_BYOK)
    key = api_key_from_env() if transport is None else ""  # read before any question
    if not dry_run and attribution is None and ask_attribution is not None:
        attribution = ask_attribution()
    if not dry_run and attribution is None:
        raise RefusedError(NO_ATTRIBUTION)
    generator = rng if rng is not None else random.SystemRandom()
    net = transport if transport is not None else HttpxTransport(api_key=key)
    try:
        snapshot = fetch_catalogue(net, model, now=clock())
        if paid_cap is not None:
            problem = paid_problem(prereq, snapshot, loaded_shape)
            if problem is not None:
                raise RefusedError(f"{NO_PAID}: {problem}")
        plan = make_plan(
            snapshot,
            loaded_shape,
            calls=per_arm,
            endpoints=tags,
            arms=arm_list,
            policy=loaded_policy,
            prereq=prereq,
            cap=paid_cap,
            dry_run=dry_run,
            rng=generator,
        )
        records: tuple[CallRecord, ...] = ()
        completion = Completion(status=CompletionStatus.complete, reason=None)
        posts, spend = 0, Spend.none()
        no_route: tuple[str, ...] = ()
        if paid_cap is not None:
            if not plan.planned:
                raise RefusedError(NOTHING_PLANNED)
            budget = Budget(paid_cap)
            outcome = run_probe(
                plan,
                loaded_shape,
                snapshot,
                transport=net,
                budget=budget,
                attribution=bool(attribution),
                now=clock,
                sleep=sleep if sleep is not None else time.sleep,
                rng=generator,
            )
            records, completion = outcome.records, outcome.completion
            posts, no_route, spend = outcome.posts, outcome.no_route, budget.spend()
    finally:
        if transport is None:
            net.close()
    return _probe_envelope(
        loaded_shape,
        snapshot,
        plan,
        records=records,
        completion=completion,
        posts=posts,
        no_route=no_route,
        spend=spend,
        started=started,
        finished=clock(),
        args={
            "command": "probe",
            "dry_run": "yes" if dry_run else "no",
            "calls": str(per_arm),
            "arms": ",".join(arm_list),
            "attribution": "unset" if attribution is None else ("on" if attribution else "off"),
            "allow_byok": "yes" if allow_byok else "no",
            "shape": loaded_shape.name,
            "policy": "no" if loaded_policy is None else "yes",
        },
    )


def _probe_envelope(
    shape: ProbeShape,
    snapshot: CatalogueSnapshot,
    plan: ProbePlan,
    *,
    records: Sequence[CallRecord],
    completion: Completion,
    posts: int,
    no_route: Sequence[str],
    spend: Spend,
    started: datetime,
    finished: datetime,
    args: dict[str, str],
) -> ProbeEnvelope:
    calls = sorted(unique_calls(evidence(records)), key=lambda c: c.call_id)
    keys = aggregate(calls)
    shapes = {shape_hash(shape_of(r)): canonical(shape_of(r)) for r in records}
    # A literal-tag shape makes opt-out calls; a dry run records the basis its calls would have.
    basis = run_basis(calls, empty="off" if shape.literal_think_tags_requested else "on")
    return ProbeEnvelope(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        result_id=str(uuid.uuid4()),
        command="probe",
        notice=NOTICE,
        completion=completion,
        run=Run(
            started=started,
            finished=finished,
            args={**args, "think_tags": basis},
            thresholds=dict(THRESHOLDS),
            shapes=dict(sorted(shapes.items())),
            spend=dict(spend.as_json()),
        ),
        catalogue_snapshot_ref=dict(snapshot.ref()),
        payload=ProbePayload(
            calls=calls,
            keys=keys,
            measurable_share=measurable_share(keys),
            label=PUBLIC_PROBE if shape.builtin else CUSTOM_PROBE,
            plan=_summary(plan, posts=posts, no_route=no_route),
            endpoints=_facts(snapshot),
        ),
    )


# --- watch ----------------------------------------------------------------------------------


def _models(models: Sequence[str]) -> list[str]:
    if isinstance(models, str):
        raise InputError("models must be a list of model ids")
    given = list(models)
    if not given:
        raise InputError("no model given")
    for model in given:
        parse_model_id(model)
    return sorted(set(given))


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


@contextlib.contextmanager
def watch_session(
    models: Sequence[str],
    *,
    state: PathLike,
    results: Sequence[PathLike | Envelope] | None = None,
    liveness: bool = False,
    cap: Decimal | str | None = None,
    policy: PathLike | Policy | None = None,
    reset_baseline: bool = False,
    attribution: bool | None = None,
    allow_byok: bool = False,
    window_days: int = 7,
    transport: Transport | None = None,
    prereq: PaidPrerequisites = SHIPPED_PREREQUISITES,
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
    rng: random.Random | None = None,
    on_interrupt: Callable[[WatchEnvelope], None] | None = None,
) -> Iterator[WatchRun]:
    """One `watch` comparison of `models` against the baseline in the `state` directory, with
    the directory locked for the block: report `WatchRun.envelope`, then call
    `WatchRun.commit()` to advance the baseline (nothing is committed otherwise).

    Refused (`ToolError`) before the lock: bad model ids, window or results argument, a stale
    or bad policy, a missing key, and with `liveness` a missing or bad cap, BYOK not
    acknowledged or attribution not chosen (never asked). Under the lock: a held lock, an
    incompatible state, a refused catalogue (one model's is enough), refused results, and
    liveness when no watched model's paid prerequisites are met (the shipped `prereq` meets
    none), and, in 0.1, every paid call (the paid runner refuses at its entry). An interrupt
    before the commit is `WatchInterrupted`, with the partial envelope;
    `on_interrupt`, when given, gets that envelope first, while the lock is still held (write a
    partial report there: after the lock is released a later run may have written its own).
    The owned transport is closed inside the lock. `WatchRun.commit` works only inside the
    block."""
    clock = now if now is not None else (lambda: datetime.now(UTC))
    watched = _models(models)
    days = _watch.check_window_days(window_days)
    if results is not None and isinstance(results, str | os.PathLike):
        raise InputError("results must be a list of result files")
    given = list(results or [])
    loaded_policy = _policy(policy, clock().date())
    budget_cap = None if cap is None else _cap(cap)  # checked when given, used with liveness
    key = api_key_from_env() if transport is None else ""
    live: LivenessArgs | None = None
    if liveness:
        if budget_cap is None:
            raise InputError(NO_LIVENESS_CAP)
        if not allow_byok:
            raise RefusedError(NO_LIVENESS_BYOK)
        if attribution is None:
            raise RefusedError(NO_LIVENESS_ATTRIBUTION)
        live = LivenessArgs(budget_cap, attribution, loaded_policy, prereq)
    args = {
        "command": "watch",
        "models": str(len(watched)),
        "window_days": str(days),
        "results": str(len(given)),
        "liveness": _yes(liveness),
        "attribution": "unset" if attribution is None else ("on" if attribution else "off"),
        "allow_byok": _yes(allow_byok),
        "policy": _yes(loaded_policy is not None),
        "reset_baseline": _yes(reset_baseline),
    }
    net = transport if transport is not None else HttpxTransport(api_key=key)
    with _watch.session(
        watched,
        state_dir=StateDir(state),
        args=args,
        results=given,
        reset_baseline=reset_baseline,
        window_days=days,
        liveness=live,
        transport=net,
        now=clock,
        sleep=sleep if sleep is not None else time.sleep,
        rng=rng if rng is not None else random.SystemRandom(),
        close=net.close if transport is None else None,  # inside the lock, under its handler
        on_interrupt=on_interrupt,
    ) as run:
        yield run


def watch(
    models: Sequence[str],
    *,
    state: PathLike,
    results: Sequence[PathLike | Envelope] | None = None,
    liveness: bool = False,
    cap: Decimal | str | None = None,
    policy: PathLike | Policy | None = None,
    reset_baseline: bool = False,
    attribution: bool | None = None,
    allow_byok: bool = False,
    window_days: int = 7,
    transport: Transport | None = None,
    prereq: PaidPrerequisites = SHIPPED_PREREQUISITES,
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
    rng: random.Random | None = None,
) -> WatchEnvelope:
    """`watch_session`, committed before the envelope is returned."""
    with watch_session(
        models,
        state=state,
        results=results,
        liveness=liveness,
        cap=cap,
        policy=policy,
        reset_baseline=reset_baseline,
        attribution=attribution,
        allow_byok=allow_byok,
        window_days=window_days,
        transport=transport,
        prereq=prereq,
        now=now,
        sleep=sleep,
        rng=rng,
    ) as run:
        run.commit()
        return run.envelope
