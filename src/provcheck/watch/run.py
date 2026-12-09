"""`watch`: the windowed behavioural diff, liveness, and one comparison under the state lock.

One run, inside the lock: load the baseline and check it is compatible; one catalogue GET per
model (at least a second apart) diffed against it; the saved results' calls in two windows
(the last `window_days` days against the `window_days` before); with liveness, one capped call
per watched endpoint. The caller writes the report, then calls `WatchRun.commit`, the only place
the baseline advances (the `os.replace` of the state file is the commit point).

An interrupt (Ctrl-C, or the lock's SIGTERM handler) before the commit point never commits: it
is raised as `WatchInterrupted`, carrying the partial envelope (completion stopped
"interrupted", the spend so far). After the commit point it is the report's run.
"""

from __future__ import annotations

import contextlib
import os
import random
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from provcheck import __version__
from provcheck.catalogue import CatalogueSnapshot, fetch_catalogue, normalise
from provcheck.core.aggregate import CallEvidence, KeyResult, aggregate, unique_calls
from provcheck.core.model import STATUS_OK, CallRecord, Verdict
from provcheck.envelope import (
    INSUFFICIENT,
    NEWLY_FLAGGED,
    NOTICE,
    RATE_MOVED,
    SCHEMA_VERSION,
    THRESHOLDS,
    UNCHANGED,
    VERDICT_CHANGED,
    BehaviourChange,
    CatalogueChange,
    CheckEnvelope,
    Completion,
    CompletionStatus,
    Envelope,
    LivenessResult,
    LivenessStatus,
    ProbeEnvelope,
    Run,
    WatchEnvelope,
    WatchPayload,
    WindowStat,
    check_one_basis,
    check_result_bases,
    check_rules_version,
    load_envelopes,
    stopped_watch,
    verified_shapes,
)
from provcheck.errors import InputError, RefusedError, StateError, ToolError
from provcheck.io import PathLike
from provcheck.money import NO_PAID, Budget, PaidPrerequisites, Spend, paid_problem
from provcheck.net.http import Transport
from provcheck.net.verify import F_MODEL
from provcheck.policy import Policy
from provcheck.probe.plan import PlannedEndpoint, make_plan
from provcheck.probe.run import (
    NO_ROUTE,
    STOP_ACCOUNT,
    STOP_INTERRUPTED,
    STOP_RATE,
    ProbeOutcome,
    run_probe,
)
from provcheck.probe.shapes import load_shape
from provcheck.verdict import N_MIN, mostly_unmeasurable
from provcheck.watch.diff import catalogue_diff
from provcheck.watch.state import LivenessEntry, StateDir, WatchState, check_compatible, new_state

MAX_WINDOW_DAYS = 3650
CATALOGUE_GAP_S = 1.0  # between two catalogue GETs (V8)
LIVENESS_SHAPE = "builtin:short-text"
LIVENESS_ARM = "default"
SKIP_PAID = "paid prerequisites not verified"
NOT_RUN = "not run"
NOT_CONFIRMED = "endpoint not confirmed"
NO_ANSWER = "no answer"
INPUT_NOT_COMPLETE = "an input result was not complete"
READS_ONLY = "watch reads check and probe results only"
PROBE_OTHER_MODEL = "a probe result holds calls of another model than its catalogue"
NO_CURRENT_CALL = "no call of a watched model in the current window"
OTHER_THRESHOLDS = "the results were judged with thresholds other than this tool's"
SESSION_ENDED = "the watch session has ended; nothing was committed"

_Result = CheckEnvelope | ProbeEnvelope
_RANK = {CompletionStatus.complete: 0, CompletionStatus.partial: 1, CompletionStatus.stopped: 2}
_COMPLETE = Completion(status=CompletionStatus.complete, reason=None)
_INTERRUPTED = Completion(status=CompletionStatus.stopped, reason=STOP_INTERRUPTED)


class WatchInterrupted(ToolError):
    """An interrupt before the commit point: nothing was committed. `envelope` is what the run
    had when it stopped (completion stopped "interrupted", the spend so far)."""

    def __init__(self, envelope: WatchEnvelope) -> None:
        super().__init__(STOP_INTERRUPTED)
        self.envelope = envelope


# --- the behavioural diff ---------------------------------------------------------------------


def check_window_days(days: object) -> int:
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= MAX_WINDOW_DAYS:
        raise InputError(f"the window must be a whole number of days from 1 to {MAX_WINDOW_DAYS}")
    return days


def _utc(at: datetime) -> datetime:
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at


def _per_shape(calls: Sequence[CallEvidence]) -> dict[tuple[str, str, str, str], KeyResult]:
    keys = (k for k in aggregate(calls) if not k.is_pooled)
    return {(k.model, k.endpoint_key, str(k.shape_hash), k.check): k for k in keys}


def _stat(key: KeyResult | None) -> WindowStat | None:
    """A window's local counts (as `check` and `select` count them); None without an
    applicable call."""
    if key is None or key.n_applicable == 0:
        return None
    return WindowStat(
        k=key.k_not,
        n=key.n_measurable,
        n_applicable=key.n_applicable,
        verdict=key.verdict,
        upper=key.upper,
    )


def _judged(window: WindowStat | None) -> bool:
    """Enough evidence to compare: n >= N_MIN, on at least half of the applicable calls."""
    return (
        window is not None
        and window.n >= N_MIN
        and not mostly_unmeasurable(window.n, window.n_applicable)
    )


def _compare(previous: WindowStat | None, current: WindowStat | None) -> tuple[bool, str]:
    """Newly flagged at any n (a flag is evidence whatever the share, as in `check`); else, with
    both windows judged, a verdict change or a rate beyond the other window's upper bound."""
    flagged = Verdict.flagged
    was_flagged = previous is not None and previous.verdict is flagged
    if current is not None and current.verdict is flagged and not was_flagged:
        return True, NEWLY_FLAGGED
    if previous is None or current is None or not (_judged(previous) and _judged(current)):
        return False, INSUFFICIENT
    if previous.verdict is not current.verdict:
        return True, VERDICT_CHANGED
    if previous.upper is None or current.upper is None:  # never: both have n >= N_MIN
        return False, INSUFFICIENT
    if current.k / current.n > previous.upper or previous.k / previous.n > current.upper:
        return True, RATE_MOVED
    return False, UNCHANGED


def windows(
    calls: Iterable[CallEvidence], *, models: Iterable[str], now: datetime, window_days: int
) -> tuple[list[CallEvidence], list[CallEvidence]]:
    """`(previous, current)`: the watched models' calls, each call id once, in
    (now - 2d, now - d] and (now - d, now]; a naive `collected_at` is UTC."""
    span = timedelta(days=check_window_days(window_days))
    end = _utc(now)
    watched = set(models)
    previous: list[CallEvidence] = []
    current: list[CallEvidence] = []
    for call in unique_calls(calls):
        if call.model not in watched:
            continue
        at = _utc(call.collected_at)
        if end - span < at <= end:
            current.append(call)
        elif end - 2 * span < at <= end - span:
            previous.append(call)
    return previous, current


def behaviour_diff(
    calls: Iterable[CallEvidence], *, models: Iterable[str], now: datetime, window_days: int
) -> list[BehaviourChange]:
    """Every per-shape key with an applicable call in either window, sorted, with its window
    counts and whether it changed. The calls of both windows must share one think-tag
    judgement basis (a switch between them is refused)."""
    return _diff(*windows(calls, models=models, now=now, window_days=window_days))


def _diff(previous: list[CallEvidence], current: list[CallEvidence]) -> list[BehaviourChange]:
    check_one_basis([*previous, *current])
    before, after = _per_shape(previous), _per_shape(current)
    out: list[BehaviourChange] = []
    for key in sorted(set(before) | set(after)):
        was, now_ = _stat(before.get(key)), _stat(after.get(key))
        if was is None and now_ is None:
            continue
        changed, reason = _compare(was, now_)
        model, ekey, shape, check = key
        out.append(
            BehaviourChange(
                model=model,
                endpoint_key=ekey,
                shape_hash=shape,
                check=check,
                previous=was,
                current=now_,
                changed=changed,
                reason=reason,
            )
        )
    return out


def read_results(results: Sequence[PathLike | Envelope]) -> list[_Result]:
    """Saved check and probe results (paths or envelopes), refused as `select` refuses them:
    an earlier rule version first, then an unknown or inconsistent think-tag basis, then other
    thresholds; and a probe whose calls are not all of its catalogue's model."""
    out: list[_Result] = []
    for env in load_envelopes(results):
        if not isinstance(env, CheckEnvelope | ProbeEnvelope):
            raise InputError(READS_ONLY)
        out.append(env)
    check_rules_version(env.run.thresholds for env in out)
    check_result_bases(out)
    if any(env.run.thresholds != THRESHOLDS for env in out):
        raise InputError(OTHER_THRESHOLDS)
    for env in out:
        if isinstance(env, ProbeEnvelope):
            model = (env.catalogue_snapshot_ref or {}).get(F_MODEL)
            if not isinstance(model, str) or any(c.model != model for c in env.payload.calls):
                raise InputError(PROBE_OTHER_MODEL)
    return out


# --- liveness ---------------------------------------------------------------------------------


@dataclass
class _Liveness:
    stored: Mapping[str, LivenessEntry]
    now: Callable[[], datetime]
    results: list[LivenessResult] = field(default_factory=list)
    updates: dict[str, LivenessEntry] = field(default_factory=dict)
    completions: list[Completion] = field(default_factory=list)

    def add(self, model: str, tag: str, status: LivenessStatus, reason: str | None) -> None:
        key = f"{model} {tag}"
        entry = self.stored.get(key)
        self.results.append(
            LivenessResult(
                model=model,
                tag=tag,
                status=status,
                previous=None if entry is None else entry.status,
                reason=reason,
            )
        )
        if status != "skipped":
            self.updates[key] = LivenessEntry(status=status, observed_at=self.now())


def _observed(record: CallRecord) -> tuple[LivenessStatus, str | None]:
    """Usable only on a confirmed call with a choice; 403/404 unusable; anything else (a
    timeout, an aggregator error, an unconfirmed or duplicate call) unreachable."""
    attrs = record.probe_attrs or {}
    if attrs.get("no_route") is True:
        return "unusable", NO_ROUTE
    if record.status == STATUS_OK and record.endpoint_confirmed is True:
        return "usable", None
    return "unreachable", NOT_CONFIRMED if record.status == STATUS_OK else NO_ANSWER


@dataclass(frozen=True)
class LivenessArgs:
    cap: Decimal
    attribution: bool
    policy: Policy | None
    prereq: PaidPrerequisites


def _liveness(
    snapshots: Sequence[CatalogueSnapshot],
    live: _Liveness,
    args: LivenessArgs,
    *,
    budget: Budget,
    transport: Transport,
    sleep: Callable[[float], None],
    rng: random.Random,
) -> None:
    """One capped call per watched endpoint, all models on one budget. Refused before any POST
    when no model's paid prerequisites are met; a model whose are not is skipped. A stop (the
    cap, an overcharge, 401/402 after the command's first POST, 429) ends liveness for every
    later model.
    An interrupt is re-raised as `KeyboardInterrupt` once what was observed is recorded."""
    shape = load_shape(LIVENESS_SHAPE)
    problems = {s.model: paid_problem(args.prereq, s, shape) for s in snapshots}
    if all(problem is not None for problem in problems.values()):
        raise RefusedError(f"{NO_PAID}: {next(iter(problems.values()))}")
    stop: str | None = None
    for snapshot in snapshots:
        model = snapshot.model
        if problems[model] is not None or stop is not None:
            reason = SKIP_PAID if problems[model] is not None else f"{NOT_RUN}: {stop}"
            for endpoint in snapshot.endpoints:
                live.add(model, endpoint.tag, "skipped", reason)
            continue
        plan = make_plan(
            snapshot,
            shape,
            calls=1,
            endpoints=None,
            arms=(LIVENESS_ARM,),
            policy=args.policy,
            prereq=args.prereq,
            cap=args.cap,
            dry_run=False,
            rng=rng,
        )
        for skipped in plan.skipped:
            live.add(model, skipped.tag, "skipped", skipped.reason)
        if not plan.planned:
            continue
        # 401/402 on the command's first POST (the budget counts every run's) is the runner's
        # refusal, raised as in `probe`; any later one is a stopped outcome.
        outcome = run_probe(
            plan,
            shape,
            snapshot,
            transport=transport,
            budget=budget,
            attribution=args.attribution,
            now=live.now,
            sleep=sleep,
            rng=rng,
        )
        _record(plan.endpoints, outcome, model, live)
        if outcome.completion.reason == STOP_INTERRUPTED:
            raise KeyboardInterrupt
        live.completions.append(outcome.completion)
        if outcome.completion.status is CompletionStatus.stopped:
            stop = outcome.completion.reason or NOT_RUN
            budget.stop(stop)


def _record(
    planned: Iterable[PlannedEndpoint], outcome: ProbeOutcome, model: str, live: _Liveness
) -> None:
    by_tag = {r.endpoint: r for r in outcome.records}
    reason = outcome.completion.reason
    # A 429 or 401/402 stop says nothing about the endpoint it landed on.
    blamed = (
        outcome.records[-1].endpoint
        if outcome.records and reason in (STOP_RATE, STOP_ACCOUNT)
        else None
    )
    for endpoint in planned:
        record = by_tag.get(endpoint.tag)
        if record is None:
            live.add(model, endpoint.tag, "skipped", f"{NOT_RUN}: {reason or NOT_RUN}")
        elif endpoint.tag == blamed:
            live.add(model, endpoint.tag, "skipped", reason)
        else:
            live.add(model, endpoint.tag, *_observed(record))


def _worst(completions: Iterable[Completion]) -> Completion:
    return max(completions, key=lambda c: _RANK[c.status], default=_COMPLETE)


# --- one run under the lock -------------------------------------------------------------------


@dataclass
class _Progress:
    """What the run has so far; an interrupt builds its partial envelope from it."""

    started: datetime
    models: list[str]
    args: dict[str, str]
    initialised: bool = False
    refs: dict[str, object] = field(default_factory=dict)
    catalogue_changes: list[CatalogueChange] = field(default_factory=list)
    results: list[_Result] = field(default_factory=list)
    behaviour: list[BehaviourChange] = field(default_factory=list)
    basis: str = "on"
    shapes: dict[str, str] = field(default_factory=dict)
    live: _Liveness | None = None
    budget: Budget | None = None

    def envelope(self, completion: Completion, finished: datetime) -> WatchEnvelope:
        spend = self.budget.spend() if self.budget is not None else Spend.none()
        return WatchEnvelope(
            schema_version=SCHEMA_VERSION,
            tool_version=__version__,
            result_id=str(uuid.uuid4()),
            command="watch",
            notice=NOTICE,
            completion=completion,
            run=Run(
                started=self.started,
                finished=finished,
                args={**self.args, "think_tags": self.basis},
                thresholds=dict(THRESHOLDS),
                shapes=dict(self.shapes),
                spend=dict(spend.as_json()),
            ),
            catalogue_snapshot_ref=dict(self.refs),
            payload=WatchPayload(
                models=list(self.models),
                initialised=self.initialised,
                catalogue_changes=list(self.catalogue_changes),
                behaviour=list(self.behaviour),
                liveness=sorted(
                    self.live.results if self.live is not None else [],
                    key=lambda r: (r.model, r.tag),
                ),
                labels=sorted(
                    {r.payload.label for r in self.results if isinstance(r, ProbeEnvelope)}
                ),
            ),
        )


@dataclass
class WatchRun:
    """The report of one comparison, and the baseline it would advance to. It can commit only
    while its session holds the lock (`StateError` after); a second commit does nothing."""

    envelope: WatchEnvelope
    state_dir: StateDir
    state: WatchState
    committed: bool = False
    _live: bool = field(default=False, init=False, repr=False)
    _staged: tuple[int, int, int] | None = field(default=None, init=False, repr=False)

    def commit(self) -> None:
        """Advance the baseline (atomically). An interrupt that lands after the commit point,
        inside the write, is absorbed: the baseline did advance, so the report stands."""
        if self.committed:
            return
        if not self._live:
            raise StateError(SESSION_ENDED)

        def staged(st: os.stat_result) -> None:
            self._staged = (st.st_dev, st.st_ino, st.st_mtime_ns)

        try:
            self.state_dir.commit(self.state, staged=staged)
        except (KeyboardInterrupt, SystemExit):
            if not self.landed():
                raise
        self.committed = True

    def landed(self) -> bool:
        """The commit point was passed: `commit` returned, or it was interrupted after the
        state file became the one this run wrote (the replaced file's identity, captured from
        the temporary file, so an equal earlier baseline never counts). Answers after the
        session too."""
        if self.committed:
            return True
        if self._staged is None:
            return False
        try:
            st = os.stat(self.state_dir.paths()[0])
        except OSError:
            return False
        return (st.st_dev, st.st_ino, st.st_mtime_ns) == self._staged


def _compare_run(
    p: _Progress,
    state_dir: StateDir,
    *,
    results: Sequence[PathLike | Envelope],
    reset_baseline: bool,
    window_days: int,
    liveness: LivenessArgs | None,
    transport: Transport,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    rng: random.Random,
) -> WatchRun:
    old = state_dir.load()
    check_compatible(old, p.models, reset_baseline=reset_baseline)
    baseline = None if old is None or reset_baseline else old
    p.initialised = baseline is None

    snapshots: list[CatalogueSnapshot] = []
    for i, model in enumerate(p.models):
        if i:
            sleep(CATALOGUE_GAP_S)
        snapshot = fetch_catalogue(transport, model, now=now())
        snapshots.append(snapshot)
        p.refs[model] = snapshot.ref()
        if baseline is not None:
            p.catalogue_changes += catalogue_diff(
                baseline.catalogues.get(model, {}), snapshot, model
            )

    p.results = read_results(results)
    calls = [c for env in p.results for c in env.payload.calls]
    previous, current = windows(calls, models=p.models, now=p.started, window_days=window_days)
    p.basis = check_one_basis([*previous, *current]) or "on"
    p.behaviour = _diff(previous, current)
    # Checked here, before any liveness POST: a result with a broken shape is refused at $0.
    p.shapes = verified_shapes(p.results, {b.shape_hash for b in p.behaviour})
    completions = [
        Completion(status=CompletionStatus.partial, reason=INPUT_NOT_COMPLETE)
        for env in p.results
        if env.completion.status is not CompletionStatus.complete
    ]
    if results:
        # Results were given, yet a watched model has nothing to compare now: an export that
        # stopped or points elsewhere must not read as quiet.
        current_models = {b.model for b in p.behaviour if b.current is not None}
        completions += [
            Completion(status=CompletionStatus.partial, reason=NO_CURRENT_CALL)
            for model in p.models
            if model not in current_models
        ]

    stored = baseline.liveness if baseline is not None else {}
    p.live = _Liveness(stored=stored, now=now)
    if liveness is not None:
        p.budget = Budget(liveness.cap)
        _liveness(
            snapshots, p.live, liveness, budget=p.budget, transport=transport, sleep=sleep, rng=rng
        )
        completions += p.live.completions

    finished = now()
    state = new_state(
        p.models,
        {s.model: normalise(s) for s in snapshots},
        {**stored, **p.live.updates},
        now=finished,
    )
    return WatchRun(
        envelope=p.envelope(_worst(completions), finished), state_dir=state_dir, state=state
    )


def _tell(on_interrupt: Callable[[WatchEnvelope], None] | None, env: WatchEnvelope) -> None:
    if on_interrupt is not None:
        on_interrupt(env)


@contextlib.contextmanager
def session(
    models: Sequence[str],
    *,
    state_dir: StateDir,
    args: dict[str, str],
    results: Sequence[PathLike | Envelope],
    reset_baseline: bool,
    window_days: int,
    liveness: LivenessArgs | None,
    transport: Transport,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
    rng: random.Random,
    close: Callable[[], None] | None = None,
    on_interrupt: Callable[[WatchEnvelope], None] | None = None,
) -> Iterator[WatchRun]:
    """Hold the lock while the run compares, while the caller reports and commits, and while
    `close` (the owned transport's) runs, so all of it is under the lock's SIGTERM handler.
    An interrupt before the commit point calls `on_interrupt` with the partial envelope, still
    under the lock (a later run cannot have written anything yet), then raises
    `WatchInterrupted`. The run's commit capability ends with the block. `close` runs once,
    also when the lock is refused."""
    pending = [close] if close is not None else []

    def close_once() -> None:
        if pending:
            pending.pop()()

    try:
        with state_dir.lock():
            try:
                progress = _Progress(started=now(), models=sorted(set(models)), args=args)
                try:
                    run = _compare_run(
                        progress,
                        state_dir,
                        results=results,
                        reset_baseline=reset_baseline,
                        window_days=window_days,
                        liveness=liveness,
                        transport=transport,
                        now=now,
                        sleep=sleep,
                        rng=rng,
                    )
                except (KeyboardInterrupt, SystemExit):
                    partial = progress.envelope(_INTERRUPTED, now())
                    _tell(on_interrupt, partial)
                    raise WatchInterrupted(partial) from None
                run._live = True
                try:
                    yield run
                except (KeyboardInterrupt, SystemExit):
                    if run.landed():
                        raise  # after the commit point: the caller exits by the report
                    partial = stopped_watch(run.envelope, STOP_INTERRUPTED)
                    _tell(on_interrupt, partial)
                    raise WatchInterrupted(partial) from None
                finally:
                    run._live = False
            finally:
                close_once()  # inside the lock, under its SIGTERM handler
    finally:
        close_once()  # the lock was refused
