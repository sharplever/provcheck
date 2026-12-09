"""LiteLLM's standard logging payload, one JSON object per line (JSONL).

The mapping follows the `StandardLoggingPayload` TypedDict of LiteLLM 1.88.1
(`litellm/types/utils.py`), read from the package source; it has not yet been checked against
a log emitted by a live LiteLLM. Only fields whose meaning is certain are mapped; everything
else is null, so the checks that need it report the call as unmeasurable.

Mapping (CallRecord field <- payload field: rule):

- call_id <- `id`: empty or absent, sha256 of the line's canonical JSON
- collected_at <- `startTime`: Unix seconds, UTC
- model <- `model`: required
- provider <- `custom_llm_provider`: null for `openrouter`, `openai`, `openai_like`,
  `hosted_vllm`, `litellm_proxy` (they name the route, not the server)
- source <- `custom_llm_provider`: `openrouter` when `openrouter`, else `unknown`
- response_format <- `model_parameters.response_format.type`: `text` none,
  `json_object` json_mode, `json_schema` json_schema
- schema_sent <- `model_parameters.response_format.json_schema.schema`
- max_tokens <- `model_parameters.max_completion_tokens`, else `.max_tokens`
- reasoning <- `model_parameters.reasoning_effort`: `none` is off, encoded `effort:none`;
  any other string is on, `effort:<string>` as written, hashed to `other:<12 hex>` unless
  listed (the same digest a CSV row with that encoding gets); `|`, `=` or a line break is
  refused, as in a CSV row; a non-string is unset
- streaming <- `stream`
- tools <- `model_parameters.tools`: a list, true when non-empty
- stop <- `model_parameters.stop`: a string or a list of strings
- temperature, seed <- `model_parameters.temperature`, `.seed`
- status <- `status`: `success` ok, `failure` error
- completion_tokens, prompt_tokens <- `response.usage.*`: 0 is null (LiteLLM's `Usage()`
  fills 0 when the provider sent none); the top-level counts are never read
- reasoning_tokens is kept when reported as 0: LiteLLM leaves the details null by default
- reasoning_tokens <- `response.usage.completion_tokens_details.reasoning_tokens`
- all three counts are kept only when `stream` is `false` or `null` (LiteLLM's main logging
  path writes `null` for a call that was not streamed); with `stream` true, absent or any other
  value they are null (see below)
- content <- `response.choices[0].message.content`: `redacted-by-litellm` is null
- reasoning_text_present <- `response.choices[0].message.reasoning_content`: non-empty true,
  empty false, redacted or absent null
- finish_reason <- `response.choices[0].finish_reason`
- latency_ms <- `endTime - startTime` (informational only)
- system_prompt <- `messages[*].role`: true when any message has role `system`; null when
  the messages are absent, empty or redacted

Streamed calls: the usage of a streamed response is rebuilt by LiteLLM's stream chunk builder.
`completion_tokens` is `completion_tokens or token_counter(...)` and `prompt_tokens` likewise
(`litellm/litellm_core_utils/streaming_chunk_builder_utils.py:658-668`), and
`reasoning_tokens` is estimated with `token_counter` over the reasoning text
(`streaming_chunk_builder_utils.py:515-526`, `count_reasoning_tokens`; used at
`litellm/main.py:7782-7789`) and written into the details when the provider sent none
(`streaming_chunk_builder_utils.py:698-708`). Nothing in `Usage` or its details marks an
estimate, so a provider-reported count cannot be told from LiteLLM's own, and an estimate is
not evidence: a streamed call's three counts are null, while its content-side evidence
(content, finish reason, reasoning text presence) is kept.

Records are split at `\n` only (a trailing `\r` is whitespace to the JSON parser): U+2028,
U+0085 and the other characters `str.splitlines()` splits on are data inside a JSON string.

Unmapped (always null): endpoint, endpoint_confirmed, error_source, expected_length,
reasoning_mandatory, literal_think_tags_requested, supported_parameters, arm, and OpenRouter's
`reasoning` object. A `model_parameters` key that is absent is null, never "not sent": the
dict holds the parameters after LiteLLM's own transformation.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

from provcheck.adapters._common import build_record, reasoning_setting, synthesised_id
from provcheck.core.model import CallRecord, ReasoningSetting
from provcheck.errors import InputError

LITELLM_VERSION = "1.88.1"
REDACTED = "redacted-by-litellm"
OPENROUTER = "openrouter"
# Routes that name LiteLLM's adapter, not who served the call (any OpenAI-compatible server,
# a proxy): the provider stays unknown. `api_base` is never read.
NOT_A_SERVING_PROVIDER = frozenset(
    {OPENROUTER, "openai", "openai_like", "hosted_vllm", "litellm_proxy"}
)

_FORMATS = {"text": "none", "json_object": "json_mode", "json_schema": "json_schema"}


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _reasoning(params: dict[str, Any], where: str) -> ReasoningSetting:
    effort = _str(params.get("reasoning_effort"))
    if effort is None:
        return ReasoningSetting()
    # Any string, as written: never dropped to unset, which would pool it with calls that
    # sent no setting. Hashed (or refused) exactly as the CSV column `effort:<word>` is.
    return reasoning_setting(effort != "none", f"effort:{effort}", where=where)


def _response_format(params: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    fmt = _dict(params.get("response_format"))
    if fmt is None:
        return None, None
    mode = _FORMATS.get(_str(fmt.get("type")) or "")
    schema = None
    if mode == "json_schema":
        schema = _dict((_dict(fmt.get("json_schema")) or {}).get("schema"))
    return mode, schema


def _stop(value: Any) -> tuple[str, ...] | None:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return tuple(value)
    return None


def _answer(response: Any, *, streamed: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    response = _dict(response)
    if response is None:
        return out
    usage = _dict(response.get("usage"))
    if usage is not None and not streamed:
        # LiteLLM's `Usage()` fills 0 when the provider sent no usage, so 0 is not a count.
        out["completion_tokens"] = _int(usage.get("completion_tokens")) or None
        out["prompt_tokens"] = _int(usage.get("prompt_tokens")) or None
        details = _dict(usage.get("completion_tokens_details")) or {}
        out["reasoning_tokens"] = _int(details.get("reasoning_tokens"))
    choices = response.get("choices")
    first = _dict(choices[0]) if isinstance(choices, list) and choices else None
    if first is None:
        return out
    out["finish_reason"] = _str(first.get("finish_reason"))
    message = _dict(first.get("message")) or {}
    content = _str(message.get("content"))
    out["content"] = None if content == REDACTED else content
    reasoning = _str(message.get("reasoning_content"))
    if reasoning is not None and reasoning != REDACTED:
        out["reasoning_text_present"] = reasoning != ""
    return out


def _timestamp(seconds: float | None) -> datetime | None:
    if seconds is None:
        return None
    try:
        return datetime.fromtimestamp(seconds, UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _system_prompt(messages: Any) -> bool | None:
    if not isinstance(messages, list) or not messages:
        return None  # absent or empty says nothing about a system prompt
    if any(isinstance(m, dict) and m.get("content") == REDACTED for m in messages):
        return None  # redaction replaces every message with one user message
    return any(isinstance(m, dict) and m.get("role") == "system" for m in messages)


def _record(obj: dict[str, Any], where: str) -> CallRecord:
    model = _str(obj.get("model"))
    if not model:
        raise InputError(f"{where}: model missing")
    start = _number(obj.get("startTime"))
    collected_at = _timestamp(start)
    if start is None or collected_at is None:
        raise InputError(f"{where}: startTime missing or not a valid Unix time")
    status = {"success": "ok", "failure": "error"}.get(_str(obj.get("status")) or "")
    if status is None:
        raise InputError(f"{where}: status is not success or failure")

    route = _str(obj.get("custom_llm_provider"))
    params = _dict(obj.get("model_parameters"))
    fields: dict[str, Any] = dict.fromkeys(CallRecord.model_fields)
    if params is not None:
        mode, schema = _response_format(params)
        tools = params.get("tools")
        cap = _int(params.get("max_completion_tokens"))
        fields.update(
            response_format=mode,
            schema_sent=schema,
            max_tokens=cap if cap is not None else _int(params.get("max_tokens")),
            reasoning=_reasoning(params, where),
            tools=bool(tools) if isinstance(tools, list) else None,
            stop=_stop(params.get("stop")),
            temperature=_number(params.get("temperature")),
            seed=_int(params.get("seed")),
        )
    end = _number(obj.get("endTime"))
    call_id = _str(obj.get("id"))
    # Counts only for a call known not to be streamed: `false`, or the `null` LiteLLM 1.88.1's
    # main logging path writes for one. An absent key or any other value leaves the
    # provenance of the counts unknown.
    known_unstreamed = "stream" in obj and (obj["stream"] is False or obj["stream"] is None)
    fields.update(_answer(obj.get("response"), streamed=not known_unstreamed))
    fields.update(
        call_id=call_id or synthesised_id(obj),
        call_id_synthesised=not call_id,
        collected_at=collected_at,
        model=model,
        provider=None if route in NOT_A_SERVING_PROVIDER else route,
        source="openrouter" if route == OPENROUTER else "unknown",
        streaming=obj.get("stream") if isinstance(obj.get("stream"), bool) else None,
        status=status,
        latency_ms=round((end - start) * 1000) if end is not None and end >= start else None,
        system_prompt=_system_prompt(obj.get("messages")),
    )
    if fields["reasoning"] is None:
        fields["reasoning"] = ReasoningSetting()
    return build_record(fields, where=where)


def parse(text: str, *, label: str) -> list[CallRecord]:
    records = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        where = f"{label}, line {number}"
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            raise InputError(f"{where}: not JSON") from None
        if not isinstance(obj, dict):
            raise InputError(f"{where}: not a JSON object")
        records.append(_record(obj, where))
    return records
