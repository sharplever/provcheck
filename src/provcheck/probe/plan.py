"""The probe plan: which endpoints get calls, how many, the reservation of each, what is skipped
and why, and one shuffled order. Pure: no network, no clock; randomness only from `rng`.

A dry run is stated (`dry_run=True`), never derived from the cap: a paid run (`dry_run=False`)
without a cap is a `ValueError`, and a dry run ignores any cap. In a dry run a missing paid
prerequisite is listed on the endpoint and the reservation is still planned from a proven bound,
or marked not computable; it never skips.
In a paid run the same problem skips the endpoint with its reason.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from provcheck.catalogue import (
    CatalogueEndpoint,
    CatalogueSnapshot,
    identity_problem,
    parse_tag,
)
from provcheck.errors import InputError
from provcheck.money import BoundProof, PaidPrerequisites, paid_problem, reservation
from provcheck.policy import Policy
from provcheck.probe.shapes import ProbeShape, shape_digest, shape_input_bound
from provcheck.text import ascii_only

ARMS = ("default", "require-parameters")
MIN_CALLS = 1
MAX_CALLS = 200
MAX_PRINTED = 120

SKIP_POLICY = "do-not-probe (policy)"
SKIP_NOT_IN_CATALOGUE = "not in catalogue"
SKIP_UNBOUNDED = "unbounded pricing"
SKIP_OVER_CAP = "reservation exceeds the cap"
NOT_COMPUTABLE = "reservation not computable"


def printable(text: str) -> str:
    """A catalogue string for a terminal: ASCII only, at most 120 characters."""
    out = ascii_only(text)
    return out if len(out) <= MAX_PRINTED else out[: MAX_PRINTED - 3] + "..."


@dataclass(frozen=True)
class PlannedCall:
    """`index` is the call's number within its endpoint and arm (it picks the task);
    `input_bound` and `reservation` are None only in a dry run that cannot compute them."""

    attempt: str
    tag: str
    arm: str
    input_bound: int | None
    reservation: Decimal | None
    index: int = 0


@dataclass(frozen=True)
class PlannedEndpoint:
    """An endpoint that gets calls. `paid_problem` is set in a dry run when a paid call would be
    refused; `reservation` is None when it cannot be computed (`NOT_COMPUTABLE`)."""

    tag: str
    paid_problem: str | None
    input_bound: int | None
    reservation: Decimal | None


@dataclass(frozen=True)
class SkippedEndpoint:
    tag: str
    reason: str
    requested: bool  # named with --endpoints (else it came from the catalogue)


@dataclass(frozen=True)
class ProbePlan:
    """`calls_per_endpoint` is the total per endpoint: calls per arm times the arms. `dry_run`
    and `shape_digest` (`shapes.shape_digest`) bind the plan to its mode and its exact shape:
    the runner refuses a dry-run plan and any other shape."""

    model: str
    snapshot_ref: dict[str, str]
    shape_name: str
    arms: tuple[str, ...]
    calls_per_endpoint: int
    endpoints: tuple[PlannedEndpoint, ...]
    planned: tuple[PlannedCall, ...]
    skipped: tuple[SkippedEndpoint, ...]
    dry_run: bool
    shape_digest: str


def _proof(prereq: PaidPrerequisites, snapshot: CatalogueSnapshot) -> BoundProof | None:
    proof = prereq.bounds.get(snapshot.tokenizer) if snapshot.tokenizer else None
    return proof if proof is not None and proof.tokenizer == snapshot.tokenizer else None


def _unbounded(endpoint: CatalogueEndpoint) -> str | None:
    pricing = endpoint.pricing
    if pricing is None:
        return f"{SKIP_UNBOUNDED} (no pricing object)"
    if not pricing.bounded:
        return f"{SKIP_UNBOUNDED} ({pricing.reason})"
    return None


def make_plan(
    snapshot: CatalogueSnapshot,
    shape: ProbeShape,
    *,
    calls: int,
    endpoints: Sequence[str] | None,
    arms: Sequence[str],
    policy: Policy | None,
    prereq: PaidPrerequisites,
    cap: Decimal | None,
    dry_run: bool,
    rng: random.Random,
) -> ProbePlan:
    """Plan `calls` calls per endpoint per arm. Skip order, first match wins: policy, not in
    the catalogue, endpoint identity, paid prerequisites (paid run), unbounded pricing, a
    reservation that cannot be computed (paid run), a reservation above the cap (paid run).
    A shape's `max_tokens` above the endpoint's `max_completion_tokens` does not skip: the
    reservation uses `max_completion_tokens`, the larger bound the endpoint can bill."""
    if not isinstance(calls, int) or isinstance(calls, bool) or not MIN_CALLS <= calls <= MAX_CALLS:
        raise InputError(f"calls must be from {MIN_CALLS} to {MAX_CALLS}")
    arm_list = tuple(arms)
    if not arm_list or len(set(arm_list)) != len(arm_list) or not set(arm_list) <= set(ARMS):
        raise InputError("arms must be distinct and from: " + ", ".join(ARMS))
    if not dry_run and cap is None:
        raise ValueError("a paid plan needs a cap")
    if dry_run:
        cap = None  # no paid call is made: no cap rule applies
    by_tag = {e.tag: e for e in snapshot.endpoints}
    if endpoints is None:
        requested = False
        tags = [e.tag for e in snapshot.endpoints]
    else:
        requested = True
        tags = list(dict.fromkeys(parse_tag(t) for t in endpoints))
    proof = _proof(prereq, snapshot)
    bound = shape_input_bound(shape, proof) if proof is not None else None

    ok: list[PlannedEndpoint] = []
    skipped: list[SkippedEndpoint] = []
    for tag in tags:
        endpoint = by_tag.get(tag)
        provider = endpoint.provider_name if endpoint is not None else None
        reason: str | None = None
        problem: str | None = None
        cost: Decimal | None = None
        if policy is not None and policy.probe_forbidden(provider, tag):
            reason = SKIP_POLICY
        elif endpoint is None:
            reason = SKIP_NOT_IN_CATALOGUE
        else:
            reason = identity_problem(snapshot, tag)
            if reason is None:
                problem = paid_problem(prereq, snapshot, shape)
                if problem is not None and not dry_run:
                    reason = problem
            if reason is None:
                reason = _unbounded(endpoint)
            if reason is None:
                cost = reservation(endpoint, bound) if bound is not None else None
                if cost is None and not dry_run:
                    reason = NOT_COMPUTABLE
                elif cost is not None and cap is not None and cost > cap:
                    reason = SKIP_OVER_CAP
        if reason is not None:
            skipped.append(SkippedEndpoint(tag, reason, requested))
        else:
            ok.append(PlannedEndpoint(tag, problem, bound, cost))

    planned = [
        PlannedCall(
            f"{snapshot.model}|{e.tag}|{arm}|{i}", e.tag, arm, e.input_bound, e.reservation, i
        )
        for e in ok
        for arm in arm_list
        for i in range(calls)
    ]
    rng.shuffle(planned)
    return ProbePlan(
        model=snapshot.model,
        snapshot_ref=snapshot.ref(),
        shape_name=shape.name,
        arms=arm_list,
        calls_per_endpoint=calls * len(arm_list),
        endpoints=tuple(ok),
        planned=tuple(planned),
        skipped=tuple(skipped),
        dry_run=dry_run,
        shape_digest=shape_digest(shape),
    )
