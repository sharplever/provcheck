"""Tell a CSV log from a LiteLLM JSONL log by its first non-blank line."""

from __future__ import annotations

import csv
import json
from typing import Literal

from provcheck.errors import InputError
from provcheck.io import PathLike, read_text

Format = Literal["csv", "litellm"]
FORMATS: tuple[Format, ...] = ("csv", "litellm")
# A header naming both is taken as CSV, so a missing `status` column gets its own message.
_CSV_MARKERS = frozenset({"collected_at", "model"})


def _first_line(text: str) -> str | None:
    for line in text.removeprefix("\ufeff").split("\n"):
        if line.strip():
            return line
    return None


def detect_text(text: str, *, label: str) -> Format | None:
    """The format of `text`; None for an empty file; InputError when it cannot be told."""
    line = _first_line(text)
    if line is None:
        return None
    if line.lstrip().startswith("{"):
        try:
            if isinstance(json.loads(line), dict):
                return "litellm"
        except (ValueError, RecursionError):
            pass
    try:
        header = next(csv.reader([line]), [])
    except csv.Error:
        header = []
    if {name.strip() for name in header} >= _CSV_MARKERS:
        return "csv"
    raise InputError(f"{label}: cannot tell the log format; pass --format csv or --format litellm")


def detect(path: PathLike, *, label: str = "input #1") -> Format:
    fmt = detect_text(read_text(path, label=label), label=label)
    if fmt is None:
        raise InputError(f"{label}: the file is empty; pass --format csv or --format litellm")
    return fmt
