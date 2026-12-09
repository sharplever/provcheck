"""The per-call outcome and helpers shared by the checks."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from provcheck.core.model import CallClass, CallRecord, Qualifier
from provcheck.core.provenance import provenance

AGGREGATOR_ERROR = "aggregator error"
INCONSISTENT_USAGE = "inconsistent usage"


class CallOutcome(BaseModel):
    """One check's verdict on one call. `qualifier` is set for `not_honoured` only."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra=provenance(catalogue=frozenset({"qualifier"})),
    )

    cls: CallClass
    qualifier: Qualifier | None
    severe: bool
    label: str | None
    reason: str


def is_aggregator_error(rec: CallRecord) -> bool:
    return rec.status == "error" and rec.error_source == "aggregator"


def has_negative_count(rec: CallRecord) -> bool:
    counts = (rec.completion_tokens, rec.reasoning_tokens, rec.prompt_tokens)
    return any(count is not None and count < 0 for count in counts)


def reasoning_exceeds_completion(rec: CallRecord) -> bool:
    completion, reasoning = rec.completion_tokens, rec.reasoning_tokens
    return completion is not None and reasoning is not None and reasoning > completion


def is_blank(content: str | None) -> bool:
    """Empty or whitespace-only content. None (not captured) is not blank."""
    return content is not None and content.strip() == ""


def qualifier_for(rec: CallRecord, parameter: str) -> Qualifier:
    if rec.supported_parameters is None:
        return Qualifier.promise_not_captured
    if parameter in rec.supported_parameters:
        return Qualifier.promised
    return Qualifier.not_advertised


def outcome(cls: CallClass, reason: str, *, label: str | None = None) -> CallOutcome:
    """An outcome that is not `not_honoured`: no qualifier, never severe."""
    return CallOutcome(cls=cls, qualifier=None, severe=False, label=label, reason=reason)


def violation(
    rec: CallRecord, parameter: str, reason: str, *, severe: bool = False, label: str | None = None
) -> CallOutcome:
    return CallOutcome(
        cls=CallClass.not_honoured,
        qualifier=qualifier_for(rec, parameter),
        severe=severe,
        label=label,
        reason=reason,
    )
