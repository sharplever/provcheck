"""max_tokens: did the output stay within the cap? Tolerance 0 tokens."""

from __future__ import annotations

from provcheck.checks._outcome import (
    AGGREGATOR_ERROR,
    INCONSISTENT_USAGE,
    CallOutcome,
    has_negative_count,
    is_aggregator_error,
    outcome,
    reasoning_exceeds_completion,
    violation,
)
from provcheck.core.model import CallClass, CallRecord

PARAMETER = "max_tokens"
VISIBLE_ONLY = "cap applied to visible output only"
TOLERANCE = 0  # tokens


def classify(rec: CallRecord) -> CallOutcome:
    cap = rec.max_tokens
    if cap is None:
        return outcome(CallClass.excluded, "max_tokens not sent")
    if is_aggregator_error(rec):
        return outcome(CallClass.unmeasurable, AGGREGATOR_ERROR)
    if has_negative_count(rec) or reasoning_exceeds_completion(rec):
        return outcome(CallClass.unmeasurable, INCONSISTENT_USAGE)
    completion = rec.completion_tokens
    if completion is None:
        return outcome(CallClass.unmeasurable, "usage missing")
    if completion <= cap + TOLERANCE:
        return outcome(CallClass.honoured, "output within cap")
    if rec.reasoning_tokens is None:
        return outcome(CallClass.unmeasurable, "cannot separate reasoning")
    if completion - rec.reasoning_tokens > cap + TOLERANCE:
        return violation(rec, PARAMETER, "visible output above cap")
    return outcome(CallClass.honoured, "visible output within cap", label=VISIBLE_ONLY)
