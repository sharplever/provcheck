"""The documented CSV log format (see docs/input-formats.md).

One header row, then one call per record. Column names are fixed (`COLUMNS`); only
`collected_at`, `model` and `status` are required, and a column that is absent is null for
every row. An empty cell is null: absent is never read as false. Text is UTF-8 (a BOM is
tolerated); cells may be quoted per RFC 4180, so content can hold commas and line breaks.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

from provcheck.adapters._common import build_record, reasoning_setting, synthesised_id
from provcheck.core.model import CallRecord
from provcheck.errors import InputError

_INT = re.compile(r"-?[0-9]{1,18}\Z")  # at most 18 digits: no count or cap is larger


class _Bad(Exception):
    """A cell that does not parse as its column's type; carries the type name only."""


def _text(cell: str) -> str:
    return cell


def _int(cell: str) -> int:
    if not _INT.match(cell):
        raise _Bad("integer")
    return int(cell)


def _float(cell: str) -> float:
    try:
        value = float(cell)
    except ValueError:
        raise _Bad("number") from None
    if not math.isfinite(value):
        raise _Bad("finite number")
    return value


def _bool(cell: str) -> bool:
    lowered = cell.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise _Bad("boolean (true or false)")


def _datetime(cell: str) -> datetime:
    try:
        value = datetime.fromisoformat(cell)
    except ValueError:
        raise _Bad("ISO 8601 timestamp") from None
    if value.tzinfo is None:
        raise _Bad("ISO 8601 timestamp with a UTC offset")
    return value


def _json_object(cell: str) -> dict[str, Any]:
    try:
        value = json.loads(cell)
    except ValueError:
        raise _Bad("JSON object") from None
    if not isinstance(value, dict):
        raise _Bad("JSON object")
    return value


def _json_strings(cell: str) -> list[str]:
    try:
        value = json.loads(cell)
    except ValueError:
        raise _Bad("JSON array of strings") from None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise _Bad("JSON array of strings")
    return value


def _one_of(*allowed: str) -> Callable[[str], str]:
    def parse(cell: str) -> str:
        if cell not in allowed:
            raise _Bad("one of " + ", ".join(allowed))
        return cell

    return parse


COLUMNS: dict[str, Callable[[str], Any]] = {
    "call_id": _text,
    "collected_at": _datetime,
    "model": _text,
    "endpoint": _text,
    "provider": _text,
    "endpoint_confirmed": _bool,
    "response_format": _one_of("none", "json_mode", "json_schema"),
    "schema_sent": _json_object,
    "max_tokens": _int,
    "expected_length": _one_of("short", "long"),
    "reasoning_enabled": _bool,
    "reasoning_encoding": _text,
    "reasoning_mandatory": _bool,
    "literal_think_tags_requested": _bool,
    "streaming": _bool,
    "tools": _bool,
    "stop": _json_strings,
    "status": _one_of("ok", "error"),
    "error_source": _one_of("aggregator", "endpoint"),
    "completion_tokens": _int,
    "reasoning_tokens": _int,
    "prompt_tokens": _int,
    "content": _text,
    "content_captured": _bool,
    "reasoning_text_present": _bool,
    "finish_reason": _text,
    "supported_parameters": _json_strings,
    "latency_ms": _int,
    "temperature": _float,
    "seed": _int,
    "system_prompt": _bool,
    "arm": _text,
    "source": _one_of("openrouter", "unknown"),
}
REQUIRED = ("collected_at", "model", "status")
MAX_CELL_CHARS = 16 * 1024 * 1024


def _header(row: list[str], label: str) -> list[str]:
    names = [name.strip() for name in row]
    for position, name in enumerate(names, start=1):
        if name not in COLUMNS:
            # The header text itself is not echoed: a log can put anything there.
            raise InputError(f"{label}: unknown CSV column {position} (see docs/input-formats.md)")
    if len(set(names)) != len(names):
        raise InputError(f"{label}: a CSV column appears twice")
    missing = [name for name in REQUIRED if name not in names]
    if missing:
        raise InputError(f"{label}: required CSV column missing: {', '.join(missing)}")
    return names


def _record(names: list[str], cells: list[str], where: str) -> CallRecord:
    values: dict[str, Any] = {}
    for name, cell in zip(names, cells, strict=True):
        if cell == "":
            values[name] = None
            continue
        try:
            values[name] = COLUMNS[name](cell)
        except _Bad as bad:
            raise InputError(f"{where}: column {name} is not a valid {bad}") from None
    for name in REQUIRED:
        if values.get(name) is None:
            raise InputError(f"{where}: required column {name} is empty")

    # `content_captured` tells an empty answer from an answer that was not logged: an empty
    # cell is null, never an empty string, unless the row says the content was captured.
    captured = values.get("content_captured")
    if captured is False and values.get("content") is not None:
        raise InputError(f"{where}: column content_captured is false but content is present")
    if captured is True and values.get("content") is None:
        values["content"] = ""

    call_id = values.get("call_id")
    stop = values.get("stop")
    supported = values.get("supported_parameters")
    fields: dict[str, Any] = {name: values.get(name) for name in COLUMNS}
    for name in ("call_id", "reasoning_enabled", "reasoning_encoding", "content_captured"):
        del fields[name]
    fields.update(
        call_id=call_id or synthesised_id(dict(zip(names, cells, strict=True))),
        call_id_synthesised=call_id is None,
        reasoning=reasoning_setting(
            values.get("reasoning_enabled"), values.get("reasoning_encoding"), where=where
        ),
        stop=None if stop is None else tuple(stop),
        supported_parameters=None if supported is None else frozenset(supported),
        source=values.get("source") or "unknown",
    )
    return build_record(fields, where=where)


def parse(text: str, *, label: str) -> list[CallRecord]:
    # The csv module's cell limit is process-wide: raised for this parse only, then restored.
    previous = csv.field_size_limit(MAX_CELL_CHARS)
    try:
        return _parse(text, label)
    finally:
        csv.field_size_limit(previous)


def _parse(text: str, label: str) -> list[CallRecord]:
    rows = csv.reader(io.StringIO(text.removeprefix("\ufeff"), newline=""), strict=True)
    try:
        header = next(rows, None)
        if header is None:
            return []
        names = _header(header, label)
        records = []
        for number, cells in enumerate(rows, start=1):
            if not cells:
                continue  # a blank line
            where = f"{label}, record {number}"
            if len(cells) != len(names):
                raise InputError(f"{where}: wrong number of cells")
            records.append(_record(names, cells, where))
    except csv.Error:
        raise InputError(f"{label}: not a well-formed CSV file") from None
    return records
