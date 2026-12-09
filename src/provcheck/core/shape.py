"""Request-side shape key: groups calls made with the same request settings.

Every field comes from the request, never from the answer, so one request that was
answered once honoured and once violating lands in a single shape.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, NamedTuple

from provcheck.core.model import CallRecord

SHAPE_ENCODING_VERSION = 1
SHORT_MAX_TOKENS = 400

Bucket = Literal["le256", "le1024", "le4096", "gt4096", "unknown"]
LengthClass = Literal["short", "long", "unknown"]


class Shape(NamedTuple):
    response_format: str | None
    max_tokens_bucket: Bucket
    length_class: LengthClass
    reasoning_enabled: bool | None
    reasoning_encoding: str | None
    streaming: bool | None
    tools: bool | None


def max_tokens_bucket(max_tokens: int | None) -> Bucket:
    if max_tokens is None:
        return "unknown"
    if max_tokens <= 256:
        return "le256"
    if max_tokens <= 1024:
        return "le1024"
    if max_tokens <= 4096:
        return "le4096"
    return "gt4096"


def length_class(rec: CallRecord) -> LengthClass:
    if rec.expected_length is not None:
        return rec.expected_length
    if rec.max_tokens is None:
        return "unknown"
    return "short" if rec.max_tokens <= SHORT_MAX_TOKENS else "long"


def shape_of(rec: CallRecord) -> Shape:
    return Shape(
        response_format=rec.response_format,
        max_tokens_bucket=max_tokens_bucket(rec.max_tokens),
        length_class=length_class(rec),
        reasoning_enabled=rec.reasoning.enabled,
        reasoning_encoding=rec.reasoning.encoding,
        streaming=rec.streaming,
        tools=rec.tools,
    )


def canonical(shape: Shape) -> str:
    body = json.dumps(shape._asdict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return f'{{"v":{SHAPE_ENCODING_VERSION},{body[1:]}'


def shape_hash(shape: Shape) -> str:
    return hashlib.sha256(canonical(shape).encode("ascii")).hexdigest()[:12]
