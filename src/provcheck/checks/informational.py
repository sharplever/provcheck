"""Informational per-call fields: recorded and shown, no verdict, no exit-code effect."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from provcheck.checks._outcome import (
    INCONSISTENT_USAGE,
    has_negative_count,
    reasoning_exceeds_completion,
)
from provcheck.core.model import CallRecord
from provcheck.core.provenance import provenance

NOT_RECORDED = "not recorded"
# Finish reasons kept as reported; any other text is recorded as "other" (free text from a
# provider never reaches a result file or a summary key).
KNOWN_FINISH_REASONS = frozenset(
    {
        "stop",
        "length",
        "tool_calls",
        "function_call",
        "content_filter",
        "error",
        "end_turn",
        "max_tokens",
        "stop_sequence",
        "tool_use",
    }
)
OTHER = "other"
TOKENS_MISSING = "tokens missing"


class Info(BaseModel):
    """Each field that is None has its reason in `null_reasons`, keyed by field name."""

    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=provenance())

    finish_reason: str | None
    reasoning_share: float | None
    usage_ratio: float | None
    stop_overrun: bool | None
    latency_ms: int | None
    prompt_tokens: int | None
    null_reasons: dict[str, str]


def _inconsistent(rec: CallRecord) -> bool:
    # Same rule as the checks: a negative count, or more reasoning than output.
    return has_negative_count(rec) or reasoning_exceeds_completion(rec)


def _reasoning_share(rec: CallRecord) -> float | str:
    if rec.completion_tokens is None or rec.reasoning_tokens is None:
        return TOKENS_MISSING
    if has_negative_count(rec):
        return INCONSISTENT_USAGE
    if rec.completion_tokens == 0:
        return "completion tokens zero"
    if reasoning_exceeds_completion(rec):
        return INCONSISTENT_USAGE
    return rec.reasoning_tokens / rec.completion_tokens


def _usage_ratio(rec: CallRecord) -> float | str:
    """Visible tokens over (characters / 4)."""
    if rec.content is None:
        return "content not captured"
    if rec.content.strip() == "":
        return "content empty"
    if rec.completion_tokens is None or rec.reasoning_tokens is None:
        return TOKENS_MISSING
    if _inconsistent(rec):
        return INCONSISTENT_USAGE
    visible = rec.completion_tokens - rec.reasoning_tokens
    return visible / (len(rec.content) / 4)


def _stop_overrun(rec: CallRecord) -> bool | str:
    """True when content continues past a supplied stop string (the string itself excluded)."""
    if not rec.stop:
        return "no stop sequence supplied"
    if rec.content is None:
        return "content not captured"
    for stop in rec.stop:
        if not stop:
            continue
        at = rec.content.find(stop)
        if at != -1 and at + len(stop) < len(rec.content):
            return True
    return False


def finish_reason_class(value: str | None) -> str | None:
    if value is None:
        return None
    return value if value in KNOWN_FINISH_REASONS else OTHER


def informational(rec: CallRecord) -> Info:
    null_reasons: dict[str, str] = {}
    share = _reasoning_share(rec)
    ratio = _usage_ratio(rec)
    overrun = _stop_overrun(rec)
    for name, value in (
        ("finish_reason", rec.finish_reason),
        ("latency_ms", rec.latency_ms),
        ("prompt_tokens", rec.prompt_tokens),
    ):
        if value is None:
            null_reasons[name] = NOT_RECORDED
    if isinstance(share, str):
        null_reasons["reasoning_share"] = share
    if isinstance(ratio, str):
        null_reasons["usage_ratio"] = ratio
    if isinstance(overrun, str):
        null_reasons["stop_overrun"] = overrun
    return Info(
        finish_reason=finish_reason_class(rec.finish_reason),
        reasoning_share=None if isinstance(share, str) else share,
        usage_ratio=None if isinstance(ratio, str) else ratio,
        stop_overrun=None if isinstance(overrun, str) else overrun,
        latency_ms=rec.latency_ms,
        prompt_tokens=rec.prompt_tokens,
        null_reasons=null_reasons,
    )
