"""Probe shapes: the neutral built-in tasks, custom shape files, the wire fields and `render`.

A shape is data: how the request is formed (response format, token cap, reasoning encoding) and
which tasks it asks. The built-ins ship as package data (`tasks.json`). A custom shape comes from
a JSON file; its name is always `custom`, it can never claim a built-in name, and neither its
path nor its text is echoed in an error, a result or a plan.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any, Literal, cast

from provcheck.errors import InputError
from provcheck.io import PathLike, read_text_capped
from provcheck.money import BoundProof, Message, input_bound
from provcheck.net.http import dumps_json
from provcheck.net.verify import F_REASONING

BUILTIN_PREFIX = "builtin:"
CUSTOM_NAME = "custom"
MAX_TEXT_BYTES = 16 * 1024  # one system text, one task, one schema
MAX_TASKS = 1000
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_TOKENS_LIMIT = 32768
NONCE_CHARS = 8
NONCE_PLACEHOLDER = "0" * NONCE_CHARS

RESPONSE_FORMATS = ("none", "json_mode", "json_schema")
LENGTHS = ("short", "long")
REASONING_ENCODINGS = ("enabled:false", "effort:none")

ResponseFormat = Literal["none", "json_mode", "json_schema"]
ExpectedLength = Literal["short", "long"]
ReasoningEncoding = Literal["enabled:false", "effort:none"]

_FILE_KEYS = frozenset(
    {
        "name",  # accepted and ignored: a file never names itself
        "response_format",
        "schema",
        "max_tokens",
        "expected_length",
        "reasoning_encoding",
        "system",
        "literal_think_tags_requested",
        "tasks",
    }
)


@dataclass(frozen=True)
class ProbeShape:
    name: str
    builtin: bool
    response_format: ResponseFormat
    schema: dict[str, Any] | None
    max_tokens: int
    expected_length: ExpectedLength
    reasoning_encoding: ReasoningEncoding
    system: str | None
    literal_think_tags_requested: bool
    tasks: tuple[str, ...]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _text_ok(value: object) -> bool:
    return isinstance(value, str) and len(value.encode("utf-8")) <= MAX_TEXT_BYTES


def _shape(raw: Mapping[str, Any], *, name: str, builtin: bool) -> ProbeShape:
    """Validate one shape mapping (a file or a built-in entry); generic errors only."""
    fmt = raw.get("response_format", "none")
    if fmt not in RESPONSE_FORMATS:
        raise InputError("shape: response_format is not one of none, json_mode, json_schema")
    schema = raw.get("schema")
    if (fmt == "json_schema") != (schema is not None):
        raise InputError("shape: a schema is required with json_schema, and only then")
    if schema is not None and not (
        isinstance(schema, dict) and len(dumps_json(schema).encode("utf-8")) <= MAX_TEXT_BYTES
    ):
        raise InputError("shape: schema must be a JSON object of at most 16 KiB")
    max_tokens = raw.get("max_tokens", 256)
    if not _is_int(max_tokens) or not 1 <= max_tokens <= MAX_TOKENS_LIMIT:
        raise InputError(f"shape: max_tokens must be an integer from 1 to {MAX_TOKENS_LIMIT}")
    length = raw.get("expected_length", "short")
    if length not in LENGTHS:
        raise InputError("shape: expected_length must be short or long")
    encoding = raw.get("reasoning_encoding", "enabled:false")
    if encoding not in REASONING_ENCODINGS:
        raise InputError("shape: reasoning_encoding must be enabled:false or effort:none")
    system = raw.get("system")
    if system is not None and not (_text_ok(system) and system):
        raise InputError("shape: system must be non-empty text of at most 16 KiB")
    think = raw.get("literal_think_tags_requested", False)
    if not isinstance(think, bool):
        raise InputError("shape: literal_think_tags_requested must be true or false")
    tasks = raw.get("tasks")
    if (
        not isinstance(tasks, list)
        or not 1 <= len(tasks) <= MAX_TASKS
        or not all(_text_ok(t) and t for t in tasks)
    ):
        raise InputError("shape: tasks must be a non-empty list of non-empty texts")
    return ProbeShape(
        name=name,
        builtin=builtin,
        response_format=cast(ResponseFormat, fmt),
        schema=schema,
        max_tokens=max_tokens,
        expected_length=cast(ExpectedLength, length),
        reasoning_encoding=cast(ReasoningEncoding, encoding),
        system=system,
        literal_think_tags_requested=think,
        tasks=tuple(tasks),
    )


@cache
def _builtins() -> dict[str, ProbeShape]:
    text = (resources.files("provcheck.probe") / "tasks.json").read_text(encoding="utf-8")
    raw = json.loads(text)
    return {
        f"{BUILTIN_PREFIX}{key}": _shape(entry, name=f"{BUILTIN_PREFIX}{key}", builtin=True)
        for key, entry in raw.items()
    }


def builtin_names() -> tuple[str, ...]:
    return tuple(_builtins())


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _no_constant(_: str) -> Any:
    raise ValueError("NaN and Infinity are not JSON")


def load_shape(spec: str) -> ProbeShape:
    """`builtin:NAME`, or the path of a custom shape file. Errors never echo the spec, the path
    or the file's text."""
    if not isinstance(spec, str) or not spec:
        raise InputError("shape: give builtin:NAME or a file path")
    if spec.startswith(BUILTIN_PREFIX):
        found = _builtins().get(spec)
        if found is None:
            raise InputError("shape: unknown built-in shape")
        return found
    return load_custom(spec)


def load_custom(path: PathLike) -> ProbeShape:
    text = read_text_capped(path, label="shape", limit=MAX_FILE_BYTES)
    try:
        raw = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        raise InputError("shape: not valid JSON") from None
    if not isinstance(raw, dict):
        raise InputError("shape: the file must hold one JSON object")
    if set(raw) - _FILE_KEYS:
        raise InputError("shape: unknown key")
    return _shape(raw, name=CUSTOM_NAME, builtin=False)


def shape_digest(shape: ProbeShape) -> str:
    """sha256 over everything a shape sends or is judged by (every field but its name and
    origin): a plan is bound to the exact shape it was made for, not to the name `custom`."""
    inputs = {
        "response_format": shape.response_format,
        "schema": shape.schema,
        "max_tokens": shape.max_tokens,
        "expected_length": shape.expected_length,
        "reasoning_encoding": shape.reasoning_encoding,
        "system": shape.system,
        "literal_think_tags_requested": shape.literal_think_tags_requested,
        "tasks": list(shape.tasks),
    }
    return hashlib.sha256(dumps_json(inputs).encode("utf-8")).hexdigest()


def wire_fields(shape: ProbeShape) -> dict[str, Any]:
    """The request-body fields a shape adds to model, messages and routing: the response format
    (V15 for the schema wrapper), the reasoning off switch and the output token cap."""
    fields: dict[str, Any] = {"max_tokens": shape.max_tokens}
    if shape.response_format == "json_mode":
        fields["response_format"] = {"type": "json_object"}
    elif shape.response_format == "json_schema":
        fields["response_format"] = {  # VERIFY: V15
            "type": "json_schema",
            "json_schema": {"name": "probe", "strict": True, "schema": shape.schema},
        }
    fields[F_REASONING] = (
        {"enabled": False} if shape.reasoning_encoding == "enabled:false" else {"effort": "none"}
    )
    return fields


def make_nonce(rng: random.Random) -> str:
    """Eight hex characters from the injected generator."""
    return f"{rng.getrandbits(4 * NONCE_CHARS):0{NONCE_CHARS}x}"


def render(shape: ProbeShape, index: int, nonce: str) -> list[Message]:
    """The optional system message, then the user message: task `index % len(tasks)` and the
    line `Reference: <nonce>` (which makes every call's text distinct)."""
    messages: list[Message] = []
    if shape.system is not None:
        messages.append(Message(role="system", content=shape.system))
    task = shape.tasks[index % len(shape.tasks)]
    messages.append(Message(role="user", content=f"{task}\n\nReference: {nonce}"))
    return messages


def shape_input_bound(shape: ProbeShape, proof: BoundProof) -> int:
    """The maximum billable input over every task, each with an 8-character nonce."""
    return max(
        input_bound(render(shape, i, NONCE_PLACEHOLDER), schema=shape.schema, proof=proof)
        for i in range(len(shape.tasks))
    )
