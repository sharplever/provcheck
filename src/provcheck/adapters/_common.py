"""Helpers shared by the log adapters. No error message echoes a value read from a log."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import ValidationError

from provcheck.core.model import CallRecord, ReasoningSetting, hashed_encoding
from provcheck.errors import InputError

FORBIDDEN_ENCODING_CHARS = ("|", "=", "\n", "\r")


def synthesised_id(canonical: Any) -> str:
    """sha256 of the row's canonical JSON form (sorted keys, compact separators)."""
    text = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reasoning_setting(
    enabled: bool | None, encoding: str | None, *, where: str
) -> ReasoningSetting:
    """The setting as recorded: an encoding off the allowlist is hashed here, at ingestion,
    over the text exactly as read (no case or space folding). Text holding `|`, `=` or a
    line break is refused first, as before hashing existed."""
    if encoding is not None and any(ch in encoding for ch in FORBIDDEN_ENCODING_CHARS):
        raise InputError(f"{where}: reasoning encoding is not valid")
    try:
        recorded = None if encoding is None else hashed_encoding(encoding)
        return ReasoningSetting(enabled=enabled, encoding=recorded)
    except (InputError, ValidationError):
        # The validator's own message is fixed text, but the value is never repeated.
        raise InputError(f"{where}: reasoning encoding is not valid") from None


def build_record(fields: dict[str, Any], *, where: str) -> CallRecord:
    """A CallRecord, or an InputError naming only the offending field names."""
    try:
        return CallRecord(**fields)
    except ValidationError as exc:
        known = set(CallRecord.model_fields)
        names = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]} & known)
        raise InputError(f"{where}: invalid {', '.join(names) or 'row'}") from None
    except InputError:
        raise InputError(f"{where}: invalid row") from None
