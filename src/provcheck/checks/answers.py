"""answers: counted by class, not a verdict check."""

from __future__ import annotations

from typing import Literal

from provcheck.core.model import CallRecord

AnswerClass = Literal[
    "answered", "empty", "not_captured", "error_aggregator", "error_endpoint", "error_unknown"
]


def answers_class(rec: CallRecord) -> AnswerClass:
    if rec.status == "error":
        if rec.error_source == "aggregator":
            return "error_aggregator"
        if rec.error_source == "endpoint":
            return "error_endpoint"
        return "error_unknown"
    if rec.content is None:
        return "not_captured"  # absence is not empty
    if rec.content.strip() == "":
        return "empty"
    return "answered"
