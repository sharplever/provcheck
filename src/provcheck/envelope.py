"""The result envelope: a strict writer model and a tolerant reader.

The writer emits schema 1.1.0: `schemas/envelope-1.1.0.json` (package data) is its JSON
Schema, and a test fails when the writer models drift from it. Every bundled schema is
frozen once released (1.0.0 byte for byte) and still served by `schema --schema-version`.
Writers forbid unknown fields at every level. Readers accept every minor of a supported
major, ignore unknown fields at every level and read unknown enum values as the most
cautious member: an unknown call class is `unmeasurable`, an unknown verdict
`insufficient_evidence` (a verdict has no `unmeasurable`), an unknown qualifier
`promise_not_captured`, an unknown completion status `stopped`, an unknown source `unknown`;
in the public report an unknown row verdict is `inconsistent_across_runs`, an unknown basis
`measured`, an unknown shape value `other`, an unknown `not_rankable_code` `other` and an
unknown probe label `custom probe`, an unknown catalogue change kind `changed` and an unknown
liveness status `unreachable` (`_LITERAL_FALLBACKS`). An unknown command is refused.
"""

from __future__ import annotations

import hashlib
import json
import re
import types
from collections.abc import Iterable, Sequence
from datetime import datetime
from enum import Enum, StrEnum
from importlib import resources
from typing import Annotated, Any, Final, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, TypeAdapter, ValidationError

from provcheck.checks import max_tokens, reasoning_off
from provcheck.core.aggregate import CallEvidence, KeyResult, check_identity
from provcheck.core.model import CallClass, Qualifier, Source, Verdict
from provcheck.core.provenance import MEASURED, provenance
from provcheck.errors import InputError
from provcheck.io import PathLike, read_text
from provcheck.verdict import CONFIDENCE, FLAG_AT_K_NOT, FLAG_AT_K_SEVERE, N_MIN

SCHEMA_VERSION = "1.1.0"
SCHEMA_VERSIONS: tuple[str, ...] = ("1.0.0", "1.1.0")  # bundled as schemas/envelope-<v>.json
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SUPPORTED_MAJORS = frozenset({1})
NOTICE = "private: contains account-linkable ids — do not publish"

# Bumped by any change to per-call classification: results judged by an earlier rule cannot
# be re-judged from their stored outcomes, so select, report and watch refuse them.
RULES_VERSION = 2
EARLIER_RULE = "the results were judged by an earlier rule version; run check again on the logs"
MIXED_THINK_TAGS = "the results mix think-tag judgement bases"
MIXED_BASIS = "mixed"  # run.args.think_tags of a log whose calls are on both bases
BASIS_NOT_RECORDED = "a result does not record a known think-tag judgement basis"
BASIS_DISAGREES = "a result's think-tag judgement basis disagrees with its calls"
UNKNOWN_CALL_BASIS = "a result records an unknown think-tag judgement basis"

THRESHOLDS: dict[str, float | int] = {
    "rules_version": RULES_VERSION,
    "reasoning_share_above": float(reasoning_off.NOT_HONOURED_SHARE_ABOVE),
    "min_reasoning_tokens": reasoning_off.MIN_REASONING_TOKENS,
    "severe_share_at_least": float(reasoning_off.SEVERE_SHARE_AT_LEAST),
    "flag_at_k_not": FLAG_AT_K_NOT,
    "flag_at_k_severe": FLAG_AT_K_SEVERE,
    "n_min": N_MIN,
    "confidence": CONFIDENCE,
    "max_tokens_tolerance": max_tokens.TOLERANCE,
}


def check_rules_version(thresholds: Iterable[dict[str, float | int]]) -> None:
    """Refuse results judged by an earlier rule version (checked before thresholds are
    compared, so a result from the first release line is named as such). A later version is
    left to the thresholds comparison."""
    for given in thresholds:
        version = given.get("rules_version")
        if not isinstance(version, int | float) or version < RULES_VERSION:
            raise InputError(EARLIER_RULE)


def think_tags_basis(call: CallEvidence) -> str:
    """`off` when the call's think tags were not judged (`check --no-think-tags`, or the log
    says the prompt asked for them), `on` when they were (no mark); any other recorded value
    is returned as is, and refused by `check_one_basis`."""
    value = call.attrs.get("think_tags", "on")
    return value if isinstance(value, str) else "unknown"


def check_one_basis(calls: Iterable[CallEvidence]) -> str | None:
    """The one think-tag judgement basis of the contributing calls (None for no call). A mix
    is refused (judged and not judged answers are never pooled), and so is a basis this tool
    does not know."""
    bases = {think_tags_basis(call) for call in calls}
    if not bases <= {"on", "off"}:
        raise InputError(UNKNOWN_CALL_BASIS)
    if len(bases) > 1:
        raise InputError(MIXED_THINK_TAGS)
    return next(iter(bases), None)


def check_result_bases(results: Iterable[CheckEnvelope | ProbeEnvelope]) -> None:
    """Fail closed on each check or probe result: its `run.args.think_tags` must be `on`,
    `off` or `mixed` (also for a result without calls), and its calls' bases must be that one:
    for `mixed` (a log some of whose calls asked for literal tags), both. A mix itself is
    refused by `check_one_basis` over the calls that take part."""
    for env in results:
        run_basis = env.run.args.get("think_tags")
        if run_basis not in ("on", "off", MIXED_BASIS):
            raise InputError(BASIS_NOT_RECORDED)
        bases = {think_tags_basis(call) for call in env.payload.calls}
        if not bases <= {"on", "off"}:
            raise InputError(UNKNOWN_CALL_BASIS)
        expected = {"on", "off"} if run_basis == MIXED_BASIS else {run_basis}
        if bases and bases != expected:
            raise InputError(BASIS_DISAGREES)


def run_basis(calls: Iterable[CallEvidence], *, empty: str) -> str:
    """`run.args.think_tags` of a `check` result: the one basis of its calls, or `mixed`
    (`check` still runs; `select` and `report` refuse the mix); `empty` when it has none."""
    bases = {think_tags_basis(call) for call in calls}
    if len(bases) > 1:
        return MIXED_BASIS
    return next(iter(bases), empty)


_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CompletionStatus(StrEnum):
    complete = "complete"
    partial = "partial"
    stopped = "stopped"


class Completion(_Strict):
    status: CompletionStatus
    reason: str | None


_COMPLETION_RANK = {
    CompletionStatus.complete: 0,
    CompletionStatus.partial: 1,
    CompletionStatus.stopped: 2,
}
# Fixed text: an input's own `reason` is read from a file and never copied.
_INHERITED_REASON = {
    CompletionStatus.partial: "an input result was partial",
    CompletionStatus.stopped: "an input result was stopped early",
}


def worst_completion(completions: Iterable[Completion]) -> Completion:
    """The worst status among the inputs (stopped > partial > complete), with fixed text."""
    worst = max(
        (c.status for c in completions),
        key=_COMPLETION_RANK.__getitem__,
        default=CompletionStatus.complete,
    )
    return Completion(status=worst, reason=_INHERITED_REASON.get(worst))


def combine_completion(a: Completion, b: Completion) -> Completion:
    """Two copies of one result that differ in completion only: the worse one, so the order
    of the inputs never matters."""
    if a.status is b.status:
        return a
    return worst_completion([a, b])


class Run(_Strict):
    started: datetime
    finished: datetime
    args: dict[str, str]  # allowlisted: command, format, flags; never a file path
    thresholds: dict[str, float | int]
    shapes: dict[str, str]  # shape hash -> canonical encoding
    # Filled by paid runs; an open object so a later 1.x result that does is still readable.
    spend: dict[str, object] | None = None


class CheckPayload(_Strict):
    calls: list[CallEvidence] = Field(json_schema_extra=MEASURED)
    keys: list[KeyResult] = Field(json_schema_extra=MEASURED)
    # Per check: measurable calls / applicable calls (None when no call applied).
    measurable_share: dict[str, float | None] = Field(json_schema_extra=MEASURED)


class _EnvelopeBase(_Strict):
    schema_version: str
    tool_version: str
    result_id: str  # uuid4
    notice: str | None  # set on private results; the public report has none
    completion: Completion
    run: Run
    # Filled by catalogue-reading commands; an open object, as `Run.spend`.
    catalogue_snapshot_ref: dict[str, object] | None = None


class CheckEnvelope(_EnvelopeBase):
    command: Literal["check"]
    payload: CheckPayload


class NeedCounts(_Strict):
    """One needed check's counts on a rank unit: k of n measurable, out of n_applicable."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    k: int
    n: int
    n_applicable: int
    measurable_share: float | None  # n / n_applicable; None when no call applied


NotRankableCode = Literal["no_endpoint", "not_distinguishable", "mostly_unmeasurable", "other"]


class Rank(_Strict):
    """One (endpoint, shape) unit of a `select` run: its verdict per needed check, the
    largest upper bound across them (None when any needed check has no measurable call),
    and the flagged per-shape keys of the endpoint outside this unit's needs."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", json_schema_extra=provenance(catalogue=frozenset({"price"}))
    )

    endpoint_key: str
    per_need: dict[str, Verdict]  # keyed by need name ("reasoning-off", "max-tokens", "json")
    counts: dict[str, NeedCounts]  # keyed by need name, as `per_need`
    # Why the unit is never ranked whatever its verdicts (no endpoint identified, only a
    # provider, or most applicable calls of a needed check unmeasurable), else None.
    not_rankable: str | None
    worst_upper: float | None
    # Completion price in USD per million tokens from a probe's catalogue facts (display and
    # ordering only); None for an endpoint no probe input priced.
    price: float | None = None
    flags_elsewhere: list[str]
    # The reason of `not_rankable` as a code, for programs: match on this, never on the text.
    not_rankable_code: NotRankableCode | None = None


class ShapeGroup(_Strict):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    shape_hash: str
    ranked: list[Rank]
    below: list[Rank]
    insufficient: list[Rank]
    excluded: list[Rank]


class SelectPayload(_Strict):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    model: str | None  # None when the inputs hold no call
    groups: list[ShapeGroup]
    meaning: str
    labels: list[str] = []  # the probe labels of the inputs (none for check results only)


class SelectEnvelope(_EnvelopeBase):
    command: Literal["select"]
    payload: SelectPayload


# --- probe results (1.1.0) ------------------------------------------------------------------

PUBLIC_PROBE: Final = "public probe: special-casing possible"
CUSTOM_PROBE: Final = "custom probe"
# The two probe labels (`PUBLIC_PROBE`, `CUSTOM_PROBE`); an unknown one reads as the public
# one, the cautious reading (special-casing possible).
ProbeLabel = Literal["public probe: special-casing possible", "custom probe"]


class EndpointFacts(_Strict):
    """What the catalogue said of one endpoint when the probe ran. Prices are the catalogue's
    canonical decimal strings, USD per token (`"unusable"` when the value was not; None when
    the key was absent or the endpoint had no pricing object)."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra=provenance(
            catalogue=frozenset(
                {
                    "tag",
                    "provider_name",
                    "quantization",
                    "service_tier",
                    "supported_parameters",
                    "price_prompt",
                    "price_completion",
                    "max_completion_tokens",
                }
            )
        ),
    )

    tag: str
    provider_name: str | None
    quantization: str | None
    service_tier: str | None
    supported_parameters: list[str] | None
    price_prompt: str | None
    price_completion: str | None
    max_completion_tokens: int | None


class SkippedRow(_Strict):
    """An endpoint that got no call, and why; `requested` when named with `--endpoints`."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    tag: str
    reason: str
    requested: bool


class ProbePlanSummary(_Strict):
    """The plan as run: `planned` calls, `posts` sent (0 in a dry run), the reservation of one
    call per planned endpoint (USD, or "reservation not computable"), the skipped endpoints,
    those that had no usable route on some arm, and (dry run) why a paid call would be
    refused."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra=provenance(catalogue=frozenset({"reservation_per_call"})),
    )

    shape: str  # "builtin:NAME" or "custom"; a custom shape's path or text is never kept
    arms: list[str]
    calls_per_endpoint: int
    planned: int
    posts: int
    reservation_per_call: dict[str, str]
    skipped: list[SkippedRow]
    no_route: list[str]
    # A dry run's planned endpoints that a paid run would refuse, with the reason.
    paid_refused: dict[str, str] = {}


class ProbePayload(_Strict):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra=provenance(catalogue=frozenset({"endpoints"})),
    )

    calls: list[CallEvidence]
    keys: list[KeyResult]
    measurable_share: dict[str, float | None]
    label: ProbeLabel
    plan: ProbePlanSummary
    endpoints: list[EndpointFacts]


class ProbeEnvelope(_EnvelopeBase):
    """`run.spend` is the command budget's totals (a dry run: cap "none", all totals "0") and
    `catalogue_snapshot_ref` the snapshot the plan was made from, on every probe result."""

    command: Literal["probe"]
    payload: ProbePayload


# --- the public report: separate allowlisted models, built field by field -----------------
#
# Nothing here is a dump of an internal model. No call id, timestamp, price, catalogue field
# or free text read from a log beyond the model name and a named endpoint's tag.

ResponseFormat = Literal["none", "json_mode", "json_schema", "other"]
MaxTokensBucket = Literal["le256", "le1024", "le4096", "gt4096", "unknown", "other"]
LengthClassPublic = Literal["short", "long", "unknown", "other"]
# Every listed encoding (`core.model.KNOWN_ENCODINGS`) as itself; any `other:<digest>` as
# "other" (1.1.0 widened it from the 1.0.0 subset).
ReasoningEncoding = Literal[
    "enabled:true",
    "enabled:false",
    "exclude:true",
    "exclude:false",
    "effort:none",
    "effort:minimal",
    "effort:low",
    "effort:medium",
    "effort:high",
    "effort:xhigh",
    "effort:max",
    "other",
]
Basis = Literal["measured", "promised_only"]
RowVerdict = Literal[
    "flagged",
    "violation_observed_not_flagged",
    "no_violation_observed",
    "inconsistent_across_runs",
]


class PublicShape(_Strict):
    """A request shape rebuilt from enumerated values only; None means not recorded."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    response_format: ResponseFormat | None
    max_tokens_bucket: MaxTokensBucket
    length_class: LengthClassPublic
    reasoning_enabled: bool | None
    reasoning_encoding: ReasoningEncoding | None
    streaming: bool | None
    tools: bool | None


class RunStat(_Strict):
    """One run's own counts for a row; counts of different runs are never added up."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    k: int
    n: int
    # The run's applicable calls and the share of them that were measurable (on the measured
    # counts, whatever the basis of k and n): a row rests on n of n_applicable, not on n.
    n_applicable: int
    measurable_share: float
    verdict: Verdict  # typed: decides; `verdict_words` is for display only
    verdict_words: str
    upper: float
    miss: dict[str, tuple[float, float]]  # reference rate -> (all severe, none severe)
    # "promised_only" on a named row with violations: violations whose parameter was not
    # promised are left out of k and n (the basis on which naming is allowed).
    basis: Basis


class PublicRow(_Strict):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    model: str
    label: str  # the endpoint tag when named, "Provider X" when anonymised
    anonymised: bool  # explicit: never inferred from the label's spelling
    shape: PublicShape
    check: str
    verdict: RowVerdict
    verdict_words: str
    runs: list[RunStat]


class Stub(_Strict):
    """A withheld key: "not shown: <reason>"."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    model: str
    label: str  # the endpoint tag (or provider) when named, "unnamed endpoint" otherwise
    shape: PublicShape
    check: str
    reason: str


class PublicAggregate(_Strict):
    """Unnamed endpoints of one check across models: `k_flagged` of `n_endpoints`."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    check: str
    n_endpoints: int
    k_flagged: int
    n_models: int


class ReportPayload(_Strict):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    window: str  # "YYYY-MM-DD..YYYY-MM-DD" over published evidence, or "none"
    source: str  # "OpenRouter", or "the supplied logs" when not every call went through it
    rows: list[PublicRow]
    withheld: list[Stub]
    withheld_count: int
    aggregates: list[PublicAggregate]
    limits_text: str


class PublicRun(_Strict):
    args: dict[str, str]  # exactly {"command": "report"}
    thresholds: dict[str, float | int]
    shapes: list[PublicShape]  # only the shapes the rows use


class ReportEnvelope(_Strict):
    """The only publishable output: no result id, no timestamps, no notice."""

    schema_version: str
    tool_version: str
    command: Literal["report"]
    completion: Completion
    run: PublicRun
    payload: ReportPayload
    # Private to the publisher, never serialised; they drive the exit code only, and a report
    # read back from its JSON has both False. `flagged`: some key the report considered
    # (published or withheld, after do-not-publish removal, with or without a derivable
    # provider) was flagged in some run. `violation`: some such key had a
    # violation in some run, shown or not. `insufficient`: some such key with an
    # applicable call lacked the evidence a row needs (too few calls or runs, mostly
    # unmeasurable, endpoint not confirmed, variant or request shape not distinguishable);
    # a key withheld only for its tag, its model name or the anonymity guard does not set it.
    _considered_flagged: bool = PrivateAttr(default=False)
    _considered_violation: bool = PrivateAttr(default=False)
    _considered_insufficient: bool = PrivateAttr(default=False)

    @property
    def considered_flagged(self) -> bool:
        return self._considered_flagged

    @property
    def considered_violation(self) -> bool:
        return self._considered_violation

    @property
    def considered_insufficient(self) -> bool:
        return self._considered_insufficient

    def with_considered(
        self, flagged: bool, violation: bool, insufficient: bool = False
    ) -> ReportEnvelope:
        copy = self.model_copy()
        copy._considered_flagged = flagged
        copy._considered_violation = violation
        copy._considered_insufficient = insufficient
        return copy


def verified_shapes(
    results: Iterable[CheckEnvelope | ProbeEnvelope], used: Iterable[str]
) -> dict[str, str]:
    """The canonical text of every shape hash in `used`, from the results' `run.shapes`.
    Refused, whatever the input order: two results giving one hash different texts, a used
    hash with no text, a text whose hash is not its key. No text or hash is echoed."""
    canonical: dict[str, str] = {}
    for env in results:
        for shape_hash, text in env.run.shapes.items():
            if canonical.setdefault(shape_hash, text) != text:
                raise InputError("two results give one shape hash different request shapes")
    out: dict[str, str] = {}
    for shape_hash in sorted(set(used)):
        found = canonical.get(shape_hash)
        if found is None:
            raise InputError("a result lacks the request shape of some of its calls")
        if hashlib.sha256(found.encode("utf-8")).hexdigest()[:12] != shape_hash:
            raise InputError("a result holds a request shape that does not match its hash")
        out[shape_hash] = found
    return out


# One catalogue difference; an unknown kind (from a later 1.x writer) reads as `changed`.
ChangeKind = Literal["added", "removed", "changed"]


class CatalogueChange(_Strict):
    """One difference between two catalogue snapshots of one model. `before` and `after` are
    ASCII-safe renderings of the raw values (stored uncapped; the 120-character cap is applied
    where they are printed). A `status` value is a raw integer whose meaning the aggregator does
    not document, and says so."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra=provenance(
            catalogue=frozenset({"model", "tag", "kind", "field", "before", "after"})
        ),
    )

    model: str
    tag: str
    kind: ChangeKind
    field: str | None = None
    before: str | None = None
    after: str | None = None


# --- watch results (1.1.0) ------------------------------------------------------------------


class WindowStat(_Strict):
    """One window's local counts for a per-shape key, as `check` gives them: k violations of n
    measurable calls, out of n_applicable; `upper` is None when n is 0."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    k: int
    n: int
    n_applicable: int
    verdict: Verdict
    upper: float | None


# `BehaviourChange.reason`: why a key changed, or why it did not.
NEWLY_FLAGGED: Final = "newly flagged"
VERDICT_CHANGED: Final = "verdict changed"
RATE_MOVED: Final = "violation rate moved beyond the interval"
INSUFFICIENT: Final = "insufficient evidence"
UNCHANGED: Final = "no change"


class BehaviourChange(_Strict):
    """One per-shape key with an applicable call in either window: its previous and current
    window (None when that window had no applicable call), whether it changed, and why (or
    "insufficient evidence", or "no change")."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    model: str
    endpoint_key: str
    shape_hash: str
    check: str
    previous: WindowStat | None
    current: WindowStat | None
    changed: bool
    reason: str


# What one capped call showed of an endpoint; an unknown status reads as `unreachable`.
LivenessStatus = Literal["usable", "unusable", "unreachable", "skipped"]


class LivenessResult(_Strict):
    """One watched endpoint's liveness this run, beside the status stored before it (None
    when none was): a `skipped` endpoint got no call, and its stored status is kept."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    model: str
    tag: str
    status: LivenessStatus
    previous: str | None
    reason: str | None


class WatchPayload(_Strict):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    models: list[str]
    initialised: bool  # there was no usable baseline (none, or --reset-baseline): this run's is
    catalogue_changes: list[CatalogueChange]
    behaviour: list[BehaviourChange]
    liveness: list[LivenessResult]
    labels: list[str] = []  # the probe labels of the `--results` inputs, as in `select`


class WatchEnvelope(_EnvelopeBase):
    """`run.spend` is the command budget's totals (without liveness: cap "none", all totals
    "0"); `catalogue_snapshot_ref` maps each watched model to the snapshot it was compared on."""

    command: Literal["watch"]
    payload: WatchPayload


def stopped_watch(env: WatchEnvelope, reason: str) -> WatchEnvelope:
    """`env` as a run that stopped early for `reason` (an interrupt's partial report)."""
    stopped = Completion(status=CompletionStatus.stopped, reason=reason)
    return env.model_copy(update={"completion": stopped})


Envelope = Annotated[
    CheckEnvelope | ProbeEnvelope | SelectEnvelope | ReportEnvelope | WatchEnvelope,
    Field(discriminator="command"),
]
_BY_COMMAND: dict[
    str,
    type[CheckEnvelope]
    | type[ProbeEnvelope]
    | type[SelectEnvelope]
    | type[ReportEnvelope]
    | type[WatchEnvelope],
] = {
    "check": CheckEnvelope,
    "probe": ProbeEnvelope,
    "select": SelectEnvelope,
    "report": ReportEnvelope,
    "watch": WatchEnvelope,
}

# --- tolerant reader ----------------------------------------------------------------------

_ENUM_FALLBACK: dict[type[Enum], Enum] = {
    CallClass: CallClass.unmeasurable,
    Verdict: Verdict.insufficient_evidence,
    Qualifier: Qualifier.promise_not_captured,
    CompletionStatus: CompletionStatus.stopped,
}
# Per Literal: the member an unknown value (from a later 1.x writer) is read as. Each is the
# cautious one: never a favourable verdict, never the promised basis. A Literal not listed
# here (the command) has no fallback: an unknown value is refused.
_LITERAL_FALLBACKS: dict[Any, str] = {
    Source: "unknown",
    ResponseFormat: "other",
    MaxTokensBucket: "other",
    LengthClassPublic: "other",
    ReasoningEncoding: "other",
    RowVerdict: "inconsistent_across_runs",
    Basis: "measured",
    NotRankableCode: "other",
    ProbeLabel: PUBLIC_PROBE,
    ChangeKind: "changed",
    LivenessStatus: "unreachable",
}


def _tolerant(tp: Any, value: Any) -> Any:
    """`value` with unknown fields dropped and unknown enum values replaced, per `tp`."""
    origin, args = get_origin(tp), get_args(tp)
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        if not isinstance(value, dict):
            return value
        fields = tp.model_fields
        return {k: _tolerant(fields[k].annotation, v) for k, v in value.items() if k in fields}
    # Only a string can be an unknown member; anything else is left for validation to refuse.
    if isinstance(tp, type) and issubclass(tp, Enum):
        if isinstance(value, str) and tp in _ENUM_FALLBACK and value not in {m.value for m in tp}:
            return _ENUM_FALLBACK[tp].value
        return value
    if origin is Literal:
        fallback = _LITERAL_FALLBACKS.get(tp)
        if isinstance(value, str) and value not in args and fallback is not None:
            return fallback
        return value
    if origin in (Union, types.UnionType):
        if value is None:
            return None
        inner = [a for a in args if a is not type(None)]
        return _tolerant(inner[0], value) if len(inner) == 1 else value
    if origin is list and isinstance(value, list):
        return [_tolerant(args[0], v) for v in value]
    if origin is dict and isinstance(value, dict):
        return {k: _tolerant(args[1], v) for k, v in value.items()}
    return value


def _major(data: dict[str, Any], label: str) -> int:
    version = data.get("schema_version")
    match = _VERSION.match(version) if isinstance(version, str) else None
    if match is None:
        raise InputError(f"{label}: schema_version missing or not MAJOR.MINOR.PATCH")
    return int(match.group(1))


def parse_envelope(text: str, *, label: str = "result file") -> Envelope:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise InputError(f"{label}: not JSON") from None
    if not isinstance(data, dict):
        raise InputError(f"{label}: not a provcheck result")
    major = _major(data, label)
    if major not in SUPPORTED_MAJORS:
        supported = ", ".join(str(m) for m in sorted(SUPPORTED_MAJORS))
        raise InputError(f"{label}: unsupported schema major version {major} (reads {supported})")
    command = data.get("command")
    model = _BY_COMMAND.get(command) if isinstance(command, str) else None
    if model is None:
        raise InputError(f"{label}: unsupported command in result")
    try:
        env = model.model_validate(_tolerant(model, data))
    except ValidationError as exc:
        # Neither the values nor the locations are echoed: both can come from a log.
        raise InputError(
            f"{label}: not a valid provcheck result ({exc.error_count()} problems)"
        ) from None
    if isinstance(env, CheckEnvelope | ProbeEnvelope):
        # On read: a derived endpoint key that disagrees with its identity, or a call
        # missing a judged check's outcome, is refused here (and again on every use).
        check_identity(env.payload.calls)
    return env


def read_envelope(path: PathLike, *, label: str = "result file") -> Envelope:
    return parse_envelope(read_text(path, label=label), label=label)


_IN_MEMORY = (CheckEnvelope, ProbeEnvelope, SelectEnvelope, ReportEnvelope, WatchEnvelope)


def load_envelopes(results: Sequence[PathLike | Envelope]) -> list[Envelope]:
    """Saved results as envelopes: an in-memory one as it is, anything else read as a result
    file (named "result <n>" in errors, never by its path)."""
    return [
        r if isinstance(r, _IN_MEMORY) else read_envelope(r, label=f"result {i}")
        for i, r in enumerate(results, start=1)
    ]


# --- the frozen JSON Schema ---------------------------------------------------------------


def _without_descriptions(node: Any) -> Any:
    """Docstrings are documentation, not contract: they are left out of the schema."""
    if isinstance(node, dict):
        return {
            k: _without_descriptions(v)
            for k, v in node.items()
            if not (k == "description" and isinstance(v, str))
        }
    if isinstance(node, list):
        return [_without_descriptions(v) for v in node]
    return node


def writer_schema() -> dict[str, Any]:
    """The JSON Schema of what the writer emits, generated from the writer models."""
    schema = _without_descriptions(TypeAdapter(Envelope).json_schema())
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "title": f"provcheck result envelope {SCHEMA_VERSION}",
        **schema,
    }


def render_schema(schema: dict[str, Any]) -> str:
    """The bundled file's text for `schema` (written by hand, never by a test)."""
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def bundled_schema(version: str = SCHEMA_VERSION) -> str:
    """The raw text of a bundled schema. An unknown version is refused (never echoed)."""
    if version not in SCHEMA_VERSIONS:
        known = ", ".join(SCHEMA_VERSIONS)
        raise InputError(f"unknown schema version (bundled: {known})")
    path = resources.files("provcheck").joinpath("schemas", f"envelope-{version}.json")
    return path.read_text(encoding="utf-8")
