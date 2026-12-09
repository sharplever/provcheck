"""Log adapters: read call logs into CallRecords. Formats: documented CSV, LiteLLM JSONL."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from provcheck.adapters import csv_log, litellm_log
from provcheck.adapters.detect import FORMATS, Format, detect, detect_text
from provcheck.core.model import CallRecord
from provcheck.errors import InputError
from provcheck.io import PathLike, read_text

_PARSERS: dict[str, Callable[..., list[CallRecord]]] = {
    "csv": csv_log.parse,
    "litellm": litellm_log.parse,
}


def _check_format(fmt: str | None) -> None:
    if fmt is not None and fmt not in FORMATS:
        raise InputError(f"unknown log format; expected one of {', '.join(FORMATS)}")


def _read(path: PathLike, fmt: str | None, label: str) -> tuple[str | None, list[CallRecord]]:
    """(format used, records); the format is None for an empty file."""
    text = read_text(path, label=label)
    used = fmt if fmt is not None else detect_text(text, label=label)
    if used is None or not text.removeprefix("\ufeff").strip():
        return None, []  # empty: zero records, and no part in the mixed-format rule
    return used, _PARSERS[used](text, label=label)


def dedupe(records: Iterable[CallRecord]) -> list[CallRecord]:
    """Each call id once: identical rows are kept once, conflicting rows are refused."""
    seen: dict[str, CallRecord] = {}
    for rec in records:
        kept = seen.setdefault(rec.call_id, rec)
        if kept != rec:
            # The id is not echoed: it may be account-linkable.
            raise InputError("two log rows share one call id but differ")
    return list(seen.values())


def read_logs(
    paths: Sequence[PathLike], fmt: str | None = None, *, think_tags: bool = True
) -> list[CallRecord]:
    """Every record from every file, each call id once. Without `fmt`, all non-empty files
    must be of one detected format. Files are named in errors by position, never by path.
    `think_tags=False` (`--no-think-tags`) sets `literal_think_tags_requested` on every
    record, so no think tag in an answer is judged."""
    _check_format(fmt)
    detected: set[str] = set()
    records: list[CallRecord] = []
    for index, path in enumerate(paths, start=1):
        found, recs = _read(path, fmt, f"input #{index}")
        if found is not None:
            detected.add(found)
        if fmt is None and len(detected) > 1:
            raise InputError("mixed log formats in one invocation; check each format separately")
        records.extend(recs)
    if not think_tags:
        records = [r.model_copy(update={"literal_think_tags_requested": True}) for r in records]
    return dedupe(records)


def read_log(path: PathLike, fmt: str | None = None) -> list[CallRecord]:
    return read_logs([path], fmt)


__all__ = ["FORMATS", "Format", "dedupe", "detect", "read_log", "read_logs"]
