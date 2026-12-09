"""Exit codes: 2 refused/failed > 1 finding > 3 incomplete evidence > 0.

2 is never computed from an envelope: it is any ToolError, raised before output is written.
Only per-shape keys with an applicable call count; the pooled key is for reading only. A
per-shape key with fewer than half of its applicable calls measurable gives 3 (unless a
flag gives 1).
`select` exits 0 when some shape group has a ranked endpoint and every input was complete,
else 3; never 1. `report` reads its public envelope plus one private flag (see
`_report_exit_code`). `probe` is judged as `check` over its keys, plus the plan (see
`_probe_exit_code`). `watch` reads its catalogue, behaviour and liveness lists (see
`_watch_exit_code`).
"""

from __future__ import annotations

from provcheck.core.aggregate import KeyResult
from provcheck.core.model import Verdict
from provcheck.envelope import (
    INSUFFICIENT,
    Completion,
    CompletionStatus,
    Envelope,
    ProbeEnvelope,
    ReportEnvelope,
    SelectEnvelope,
    WatchEnvelope,
)
from provcheck.probe.plan import SKIP_POLICY
from provcheck.verdict import mostly_unmeasurable

OK = 0
FINDING = 1
REFUSED = 2
INCOMPLETE = 3

_INCOMPLETE_VERDICTS = frozenset(
    {Verdict.insufficient_evidence, Verdict.violation_observed_not_flagged}
)


def _select_exit_code(envelope: SelectEnvelope) -> int:
    # A flag is evidence for the ranking, not a finding of `select`: 1 is never returned.
    # A partial or stopped input makes the evidence incomplete, ranked or not.
    if envelope.completion.status is not CompletionStatus.complete:
        return INCOMPLETE
    return OK if any(group.ranked for group in envelope.payload.groups) else INCOMPLETE


def _report_exit_code(envelope: ReportEnvelope) -> int:
    """1 when a published row or aggregate is flagged, or (private to the
    publisher) when any key the report considered was flagged in some run, published or
    withheld, or has no derivable provider; 3 when a considered key had a violation in some run,
    shown or not, or lacked the evidence a row needs (a key withheld only for
    its tag, its model name or the anonymity guard does not count), nothing is published, a
    row is inconsistent or observed-not-flagged, or an input was not complete; else 0. Read
    back from its JSON, a report has only its public part, and exits on that."""
    payload = envelope.payload
    verdicts = {row.verdict for row in payload.rows}
    if envelope.considered_flagged:
        return FINDING
    if "flagged" in verdicts or any(a.k_flagged for a in payload.aggregates):
        return FINDING
    if envelope.completion.status is not CompletionStatus.complete:
        return INCOMPLETE
    if envelope.considered_violation:
        return INCOMPLETE  # a violation was seen, whatever was published about it
    if envelope.considered_insufficient:
        return INCOMPLETE  # some key lacked the evidence, whatever was published beside it
    if not payload.rows and not payload.aggregates:
        return INCOMPLETE  # only stubs, or nothing at all
    if verdicts & {"inconsistent_across_runs", "violation_observed_not_flagged"}:
        return INCOMPLETE
    return OK


def _probe_exit_code(envelope: ProbeEnvelope) -> int:
    """A dry run: 3 when nothing was planned, an endpoint named with `--endpoints` was skipped
    or (read from a file) it was not complete, else 0; a default skip is listed and does not
    raise the code (a dry run measures nothing either way). A paid run: as `check` over its
    keys (1 on a flagged key first), then 3 when a named endpoint was skipped, a default skip
    had any reason but the user's do-not-probe policy (the model was not fully probed for the
    tool's own reasons), an endpoint had no route, or nothing was planned."""
    plan = envelope.payload.plan
    named_skip = any(row.requested for row in plan.skipped)
    if envelope.run.args.get("dry_run") == "yes":
        complete = envelope.completion.status is CompletionStatus.complete
        return OK if complete and plan.planned and not named_skip else INCOMPLETE
    code = _keys_exit_code(envelope.payload.keys, envelope.completion)
    tool_skip = any(row.reason != SKIP_POLICY for row in plan.skipped)
    if code == OK and (named_skip or tool_skip or plan.no_route or plan.planned == 0):
        return INCOMPLETE
    return code


def _watch_exit_code(envelope: WatchEnvelope) -> int:
    """1 on any catalogue change, any changed behaviour key, or a liveness transition to
    `unusable` (from a stored status other than `unusable`); else 3 when a behaviour key lacks
    the evidence to compare, an endpoint is `unusable` or `unreachable` (at initialisation, and
    for as long as it stays so), an endpoint got no liveness call for a reason other than the
    user's do-not-probe policy (Liveness that could not run never reads as
    success), or the run was not complete; else 0."""
    payload = envelope.payload
    transition = any(
        r.status == "unusable" and r.previous not in (None, "unusable") for r in payload.liveness
    )
    if payload.catalogue_changes or any(b.changed for b in payload.behaviour) or transition:
        return FINDING
    if any(b.reason == INSUFFICIENT for b in payload.behaviour):
        return INCOMPLETE
    if any(r.status in ("unusable", "unreachable") for r in payload.liveness):
        return INCOMPLETE
    if any(r.status == "skipped" and r.reason != SKIP_POLICY for r in payload.liveness):
        return INCOMPLETE
    if envelope.completion.status is not CompletionStatus.complete:
        return INCOMPLETE
    return OK


def exit_code(envelope: Envelope) -> int:
    if isinstance(envelope, WatchEnvelope):
        return _watch_exit_code(envelope)
    if isinstance(envelope, SelectEnvelope):
        return _select_exit_code(envelope)
    if isinstance(envelope, ReportEnvelope):
        return _report_exit_code(envelope)
    if isinstance(envelope, ProbeEnvelope):
        return _probe_exit_code(envelope)
    return _keys_exit_code(envelope.payload.keys, envelope.completion)


def _keys_exit_code(all_keys: list[KeyResult], completion: Completion) -> int:
    # A key whose check applied to no call is shown, but it is not missing
    # evidence for anything asked, so it takes no part in the exit code.
    keys = [key for key in all_keys if not key.is_pooled and key.n_applicable > 0]
    if any(key.verdict is Verdict.flagged for key in keys):
        return FINDING
    if completion.status is not CompletionStatus.complete:
        return INCOMPLETE
    if not any(key.n_measurable for key in keys):
        return INCOMPLETE  # nothing applicable or measurable, including an empty input
    if any(key.verdict in _INCOMPLETE_VERDICTS for key in keys):
        return INCOMPLETE
    # A key judged on fewer than half of its applicable calls lacks evidence.
    if any(mostly_unmeasurable(key.n_measurable, key.n_applicable) for key in keys):
        return INCOMPLETE
    return OK
