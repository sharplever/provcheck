"""Write call records as a documented CSV log (test helper, independent of the adapter)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

from provcheck.core.model import CallRecord

HEADER = [
    "call_id",
    "collected_at",
    "model",
    "endpoint",
    "provider",
    "endpoint_confirmed",
    "response_format",
    "schema_sent",
    "max_tokens",
    "expected_length",
    "reasoning_enabled",
    "reasoning_encoding",
    "reasoning_mandatory",
    "literal_think_tags_requested",
    "streaming",
    "tools",
    "stop",
    "status",
    "error_source",
    "completion_tokens",
    "reasoning_tokens",
    "prompt_tokens",
    "content",
    "content_captured",
    "reasoning_text_present",
    "finish_reason",
    "supported_parameters",
    "latency_ms",
    "temperature",
    "seed",
    "system_prompt",
    "arm",
    "source",
]


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return json.dumps(value)
    if isinstance(value, tuple):
        return json.dumps(list(value))
    if isinstance(value, frozenset):
        return json.dumps(sorted(value))
    return str(value)


def row(rec: CallRecord) -> dict[str, str]:
    values: dict[str, object] = rec.model_dump()
    values["collected_at"] = rec.collected_at.isoformat()
    values["call_id"] = None if rec.call_id_synthesised else rec.call_id
    values["reasoning_enabled"] = rec.reasoning.enabled
    values["reasoning_encoding"] = rec.reasoning.encoding
    values["stop"] = rec.stop
    values["supported_parameters"] = rec.supported_parameters
    values["content_captured"] = None if rec.content is None else True  # "" stays empty
    return {name: _cell(values[name]) for name in HEADER}


def write_csv(path: Path, records: Iterable[CallRecord]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        for rec in records:
            writer.writerow(row(rec))
    return path
