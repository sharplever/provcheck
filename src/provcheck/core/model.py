"""The call record: one logged LLM request and what came back."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, PlainSerializer, field_validator

from provcheck.errors import InputError

# Reasoning encodings kept as written. The adapters record any other text as
# `other:<12 hex>` (`hashed_encoding`), so free text read from a log never reaches a shape, a
# result file or a report, and two different unknown encodings never share a key.
KNOWN_ENCODINGS = frozenset(
    {"enabled:true", "enabled:false", "exclude:true", "exclude:false"}
    | {f"effort:{w}" for w in ("none", "minimal", "low", "medium", "high", "xhigh", "max")}
)
OTHER = "other"
OTHER_PREFIX = OTHER + ":"
_HASHED_ENCODING = re.compile(r"other:[0-9a-f]{12}\Z")

Source = Literal["openrouter", "unknown"]
# One value of an open per-call attribute map (`CallEvidence.attrs`, `CallRecord.probe_attrs`).
Attr = int | float | bool | str | None

# A number that is written as it was read: 8 stays `8` and 0.5 stays `0.5`. Pydantic before 2.8
# wrote an integer held in a `float | int` field as `8.0`, so a result differed with the
# installed release. The serializer returns the value unchanged and declares no type for it,
# which leaves the field's JSON schema (the frozen contract) exactly as it was.
Number = Annotated[float | int, PlainSerializer(lambda value: value, return_type=Any)]
STATUS_OK: Final = "ok"
STATUS_ERROR: Final = "error"


class CallClass(StrEnum):
    honoured = "honoured"
    not_honoured = "not_honoured"
    unmeasurable = "unmeasurable"
    excluded = "excluded"


class Qualifier(StrEnum):
    promised = "promised"
    not_advertised = "not_advertised"
    promise_not_captured = "promise_not_captured"


class Verdict(StrEnum):
    flagged = "flagged"
    violation_observed_not_flagged = "violation_observed_not_flagged"
    no_violation_observed = "no_violation_observed"
    insufficient_evidence = "insufficient_evidence"


class ReasoningSetting(BaseModel):
    """The reasoning knob as sent: on/off/unset plus the provider's encoding of it."""

    model_config = ConfigDict(frozen=True)

    enabled: bool | None = None
    encoding: str | None = None

    @field_validator("encoding")
    @classmethod
    def _encoding_is_known_or_hashed(cls, value: str | None) -> str | None:
        """Only the allowlist or an adapter's digest: a stored record is never re-hashed, so
        anything else is refused (the value is never repeated)."""
        if value is None or value in KNOWN_ENCODINGS or _HASHED_ENCODING.match(value):
            return value
        raise InputError("reasoning encoding is neither a listed value nor a digest")


def hashed_encoding(raw: str) -> str:
    """An encoding as recorded: a listed one as written, any other text (one already shaped
    like a digest included) as `other:` and the first 12 hex digits of its sha256."""
    if raw in KNOWN_ENCODINGS:
        return raw
    # surrogatepass: identical to UTF-8 for any valid text; a lone surrogate never crashes.
    digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()
    return OTHER_PREFIX + digest[:12]


class CallRecord(BaseModel):
    """One logged call. Absent is not false: every log-derived field may be None.

    `probe_attrs` is set by the probe runner only (log adapters leave it None); evidence copies
    a fixed list of its keys, each type-checked, and nothing else."""

    model_config = ConfigDict(frozen=True)

    call_id: str
    call_id_synthesised: bool
    collected_at: datetime
    model: str
    endpoint: str | None
    provider: str | None
    endpoint_confirmed: bool | None
    response_format: Literal["none", "json_mode", "json_schema"] | None
    schema_sent: dict[str, object] | None
    max_tokens: int | None
    expected_length: Literal["short", "long"] | None
    reasoning: ReasoningSetting
    reasoning_mandatory: bool | None
    literal_think_tags_requested: bool | None
    streaming: bool | None
    tools: bool | None
    stop: tuple[str, ...] | None
    status: Literal["ok", "error"]
    error_source: Literal["aggregator", "endpoint"] | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    prompt_tokens: int | None
    content: str | None
    reasoning_text_present: bool | None
    finish_reason: str | None
    supported_parameters: frozenset[str] | None
    latency_ms: int | None
    temperature: float | None
    seed: int | None
    system_prompt: bool | None
    arm: str | None
    source: Source
    probe_attrs: dict[str, Attr] | None = None
