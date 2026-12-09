"""Per-call checks: classify one call for one check, plus answers and informational fields."""

from __future__ import annotations

from collections.abc import Callable

from provcheck.checks import max_tokens, reasoning_off, schema_validate, structured
from provcheck.checks._outcome import CallOutcome
from provcheck.checks.answers import AnswerClass, answers_class
from provcheck.checks.informational import Info, informational
from provcheck.core.model import CallRecord

CHECKS = ("reasoning_off", "max_tokens", "structured_output")

_CLASSIFIERS: dict[str, Callable[[CallRecord], CallOutcome]] = {
    "reasoning_off": reasoning_off.classify,
    "max_tokens": max_tokens.classify,
    "structured_output": structured.classify,
}


def classify(check: str, rec: CallRecord) -> CallOutcome:
    try:
        classifier = _CLASSIFIERS[check]
    except KeyError:
        raise ValueError(f"unknown check {check!r}; expected one of {CHECKS}") from None
    return classifier(rec)


__all__ = [
    "CHECKS",
    "AnswerClass",
    "CallOutcome",
    "Info",
    "answers_class",
    "classify",
    "informational",
    "schema_validate",
]
