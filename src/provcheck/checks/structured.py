"""structured_output: JSON mode and JSON schema mode."""

from __future__ import annotations

import json
import re
from typing import NoReturn

from provcheck.checks import schema_validate
from provcheck.checks._outcome import (
    AGGREGATOR_ERROR,
    CallOutcome,
    is_aggregator_error,
    is_blank,
    outcome,
    violation,
)
from provcheck.core.model import CallClass, CallRecord

JSON_MODE_PARAMETER = "response_format"
SCHEMA_MODE_PARAMETER = "structured_outputs"
FENCED = "fenced-json"
TRUNCATED = "truncated-by-cap"

_FENCE = re.compile(r"\A```[^\n`]*\n.*\n```\Z", re.DOTALL)
_INVALID = object()
_TOO_DEEP = object()


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant {name}")


def _nesting_exceeds(content: str, limit: int) -> bool:
    """Whether the brackets outside JSON strings nest deeper than `limit`. One pass, no
    recursion; a backslash inside a string hides the next character (an escaped quote)."""
    depth = 0
    in_string = False
    escaped = False
    for char in content:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return True
        elif char in "]}" and depth:
            depth -= 1
    return False


def _parse(content: str) -> object:
    """The parsed value, `_INVALID`, or `_TOO_DEEP`. NaN and ±Infinity are rejected. Depth is
    decided before parsing, by a fixed limit; `RecursionError` stays as a second net."""
    if len(content) > schema_validate.MAX_DEPTH and _nesting_exceeds(
        content, schema_validate.MAX_DEPTH
    ):
        return _TOO_DEEP
    try:
        return json.loads(content, parse_constant=_reject_constant)
    except ValueError:
        return _INVALID
    except RecursionError:
        return _TOO_DEEP


def classify(rec: CallRecord) -> CallOutcome:
    mode = rec.response_format
    if mode == "none":
        return outcome(CallClass.excluded, "structured output not requested")
    if mode is None:
        return outcome(CallClass.unmeasurable, "setting not recorded")
    if is_aggregator_error(rec):
        return outcome(CallClass.unmeasurable, AGGREGATOR_ERROR)
    if rec.status == "error":
        return outcome(CallClass.unmeasurable, "no answer")
    if rec.content is None:
        return outcome(CallClass.unmeasurable, "content not captured")
    if is_blank(rec.content):
        return outcome(CallClass.unmeasurable, "no answer")

    validate = None
    if mode == "json_schema":
        parameter = SCHEMA_MODE_PARAMETER
        if rec.schema_sent is None:
            return outcome(CallClass.unmeasurable, "schema not recorded")
        compiled = schema_validate.compile_schema(rec.schema_sent)
        if isinstance(compiled, str):
            return outcome(CallClass.unmeasurable, compiled)
        validate = compiled
    else:
        parameter = JSON_MODE_PARAMETER

    value = _parse(rec.content)
    if value is _TOO_DEEP:
        return outcome(CallClass.unmeasurable, "content too deep")
    if value is _INVALID:
        if _FENCE.match(rec.content.strip()):
            return outcome(CallClass.unmeasurable, "JSON inside a code fence", label=FENCED)
        if rec.finish_reason == "length":
            return outcome(CallClass.unmeasurable, "invalid JSON at the cap", label=TRUNCATED)
        return violation(rec, parameter, "invalid JSON")
    if validate is None:
        if not isinstance(value, dict | list):
            return violation(rec, parameter, "JSON is not an object or array")
        return outcome(CallClass.honoured, "valid JSON")
    verdict = validate(value)
    if isinstance(verdict, str):
        return outcome(CallClass.unmeasurable, verdict)
    if not verdict:
        return violation(rec, parameter, "does not conform to the schema")
    return outcome(CallClass.honoured, "conforms to the schema")
