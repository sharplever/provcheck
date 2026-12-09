# Input formats

`provcheck check LOG...` reads call logs offline. Two formats are supported: a documented
CSV and LiteLLM's standard logging payload as JSONL. The format is detected from the first
non-blank line; pass `--format csv` or `--format litellm` when it cannot be told. All files in
one invocation must share a format (an empty file counts as zero calls and is never "mixed").

`--no-think-tags` sets `literal_think_tags_requested` on every call read, for logs whose
prompts ask for `<think>` tags but do not record it: no think tag in any answer is judged. The
reasoning field and the token counts are judged as before. The result records the basis
(`run.args.think_tags` is `off`, each call's `attrs.think_tags` is `off`, and each
`reasoning_off` outcome without another label carries the label `think tags not judged`), and
`select` and `report` refuse to pool such results with judged ones. A call whose own
`literal_think_tags_requested` is `true` is opted out the same way; a log with only some such
calls gives `run.args.think_tags` = `mixed` (the `check` text says so in one line), which
`select` and `report` refuse as a mix.

General rules:

- **Absent is not false.** A field that is missing is null, and a check that needs it reports
  the call as `unmeasurable` with the reason. No setting is ever inferred from an absence.
- **Call ids.** A row without a call id gets a synthesised one: the sha256 of the row's
  canonical content, marked `call_id_synthesised`. A call id seen twice with identical rows
  (overlapping logs, the same log given twice) counts once; the same id with different rows is
  refused. So two rows without a call id that are identical cell for cell are one call: two
  identical violating rows count once. Give each call its own id when rows can repeat.
- **No echo.** Error messages name an input by position (`input #2`), a row by number and a
  column by its documented name. They never repeat a file path, a cell value or a call id.

## CSV

UTF-8 (a byte-order mark is tolerated), one header row, RFC 4180 quoting (cells may contain
commas, quotes and line breaks; up to 16 MiB per cell). **An empty cell is null.** A column
that is absent from the header is null for every row; a header name that is not listed below
is refused. Only `collected_at`, `model` and `status` are required.

**Empty answers.** CSV writers emit an empty string as an empty cell, which reads as "not
captured", not as an empty answer. Add `content_captured` = `true` to rows whose answer was
logged, so that an empty answer is judged as one. A call whose content was not captured is
judged on its token counts alone and its outcome carries the label `counts only`, shown in
`check` output.

Types: *text* is taken as written; *integer* is a plain decimal of at most 18 digits
(`-?[0-9]{1,18}`); *number* is a
finite decimal; *boolean* is `true` or `false` (any case); *timestamp* is ISO 8601 with a UTC
offset (`2026-01-05T12:00:00Z`); *JSON* cells hold JSON text.

| column | type | unit / values | meaning |
|---|---|---|---|
| `call_id` | text | | the call's id; empty: synthesised |
| `collected_at` | timestamp | UTC offset required | when the call was made (required) |
| `model` | text | | the model requested (required) |
| `endpoint` | text | `provider/variant[/...]` | the serving endpoint, when the log names it |
| `provider` | text | | the serving provider, when only that is known |
| `endpoint_confirmed` | boolean | | the observed endpoint was confirmed equal to the requested one; `false` makes the call unmeasurable |
| `response_format` | text | `none`, `json_mode`, `json_schema` | the structured-output mode sent |
| `schema_sent` | JSON object | | the JSON Schema sent in `json_schema` mode |
| `max_tokens` | integer | tokens | the output cap sent |
| `expected_length` | text | `short`, `long` | expected answer length class (default: from `max_tokens`) |
| `reasoning_enabled` | boolean | | reasoning was requested on (`true`) or off (`false`); empty: unset |
| `reasoning_encoding` | text | `enabled:true\|false`, `exclude:true\|false`, `effort:none\|minimal\|low\|medium\|high\|xhigh\|max` | how the reasoning setting was encoded; no `\|`, `=` or line breaks; any other text (case and spaces as written) is recorded as `other:` and the first 12 hex digits of its sha256, never as text, so two different texts are two request shapes; the public report shows it as `other` |
| `reasoning_mandatory` | boolean | | the model cannot turn reasoning off |
| `literal_think_tags_requested` | boolean | | the prompt itself asks for `<think>` tags: think tags in this call's answer are not judged |
| `streaming` | boolean | | the call was streamed |
| `tools` | boolean | | tools were sent |
| `stop` | JSON array of strings | | the stop sequences sent |
| `status` | text | `ok`, `error` | whether an answer came back (required) |
| `error_source` | text | `aggregator`, `endpoint` | who reported the error |
| `completion_tokens` | integer | tokens | reported output tokens, reasoning included |
| `reasoning_tokens` | integer | tokens | reported reasoning tokens |
| `prompt_tokens` | integer | tokens | reported prompt tokens |
| `content` | text | | the answer text; an empty cell is "not captured" unless `content_captured` is `true` |
| `content_captured` | boolean | | `true`: the answer was logged, so an empty `content` cell is an empty answer; `false`: not logged (`content` must then be empty); empty: unknown, an empty `content` cell is not captured |
| `reasoning_text_present` | boolean | | a reasoning field came back with text |
| `finish_reason` | text | | as reported when one of `stop`, `length`, `tool_calls`, `function_call`, `content_filter`, `error`, `end_turn`, `max_tokens`, `stop_sequence`, `tool_use`; any other text is recorded as `other` |
| `supported_parameters` | JSON array of strings | | the endpoint's advertised parameters at call time |
| `latency_ms` | integer | milliseconds | wall time of the call |
| `temperature` | number | | as sent |
| `seed` | integer | | as sent |
| `system_prompt` | boolean | | a system prompt was sent |
| `arm` | text | `default`, `require-parameters` | the probe arm, if any; any other text is recorded as `other` |
| `source` | text | `openrouter`, `unknown` | the aggregator the log came from; empty: `unknown` |

A missing call id is synthesised from the row as a JSON object of header name to cell text
(sorted keys, `,` and `:` separators, UTF-8), hashed with sha256.

See `examples/logs/quickstart.csv` for a small log.

## LiteLLM

One JSON object per line (lines end at `\n`, or `\r\n`; a lone CR is not a separator): LiteLLM's `StandardLoggingPayload`. The mapping follows
**LiteLLM 1.88.1** (`StandardLoggingPayload` in `litellm/types/utils.py`), read from the
package source; it has not yet been checked against a log emitted by a running LiteLLM. Only
fields whose meaning is certain are mapped; all others are null. A line without `model`, a
numeric `startTime`, or a `status` of `success`/`failure` is refused.

| call record field | payload field | rule |
|---|---|---|
| call_id | `id` | empty or absent: sha256 of the line's canonical JSON |
| collected_at | `startTime` | Unix seconds, UTC |
| model | `model` | required |
| provider | `custom_llm_provider` | null for `openrouter`, `openai`, `openai_like`, `hosted_vllm` and `litellm_proxy`: these name the route (an aggregator, any OpenAI-compatible server, a proxy), not who served the call; `api_base` is never read |
| source | `custom_llm_provider` | `openrouter` when it is `openrouter`, else `unknown` |
| response_format | `model_parameters.response_format.type` | `text`: none, `json_object`: json_mode, `json_schema`: json_schema |
| schema_sent | `model_parameters.response_format.json_schema.schema` | |
| max_tokens | `model_parameters.max_completion_tokens`, else `.max_tokens` | |
| reasoning | `model_parameters.reasoning_effort` | `none`: off, encoded `effort:none`; any other string: on, `effort:<string>` as written, recorded as the CSV column records it (an unlisted value as its digest; `\|`, `=` or a line break refused); not a string: unset |
| streaming | `stream` | |
| tools | `model_parameters.tools` | a list: true when non-empty |
| stop | `model_parameters.stop` | a string or a list of strings |
| temperature, seed | `model_parameters.temperature`, `.seed` | |
| status | `status` | `success`: ok, `failure`: error |
| completion_tokens, prompt_tokens | `response.usage.*` | 0 is null: LiteLLM's `Usage()` fills 0 when the provider sent none; the top-level counts are never read; kept only when `stream` is `false` or `null` (LiteLLM writes `null` for a call that was not streamed); null when `stream` is true (LiteLLM may have estimated the usage with its own token counter, unmarked), absent, or any other value (the counts' provenance is unknown) |
| reasoning_tokens | `response.usage.completion_tokens_details.reasoning_tokens` | a reported 0 is kept (the details are null by default); the same `stream` rule as the counts above: a row without a `stream` key has no counts, its content-side evidence is kept |
| content | `response.choices[0].message.content` | `redacted-by-litellm` is null |
| reasoning_text_present | `response.choices[0].message.reasoning_content` | non-empty: true; empty: false; redacted or absent: null |
| finish_reason | `response.choices[0].finish_reason` | |
| latency_ms | `endTime - startTime` | informational only |
| system_prompt | `messages[*].role` | true when any message has role `system`; null when the messages are absent, empty or redacted |

Never mapped (always null): endpoint, endpoint_confirmed, error_source, expected_length,
reasoning_mandatory, literal_think_tags_requested (unless `--no-think-tags`),
supported_parameters, arm, and OpenRouter's `reasoning` object. A `model_parameters` key that
is absent is null, not "not sent": the dict holds the parameters after LiteLLM's own
transformation. Prompts, metadata, keys, user ids and headers in the payload are never read.

## Which checks each format supports

| check | CSV | LiteLLM |
|---|---|---|
| reasoning_off | yes, with `reasoning_enabled`, `completion_tokens`, `reasoning_tokens` (and `content` for "billed, no answer") | only when `reasoning_effort` was sent and usage carries `reasoning_tokens` |
| max_tokens | yes, with `max_tokens`, `completion_tokens` (and `reasoning_tokens` above the cap) | when a cap was sent and usage is present |
| structured_output | yes, with `response_format`, `content` (and `schema_sent` in schema mode) | yes (`json_object`, `json_schema`) |
| answers (counts, no verdict) | yes; error source with `error_source` | yes; the error source is unknown |
| endpoint identity | with `endpoint` or `provider`; confirmed only with `endpoint_confirmed` | provider route only (never for OpenRouter or generic OpenAI-compatible routes); never confirmed |
| promise qualifier | with `supported_parameters` | never (`promise not captured`) |
| informational (finish reason, usage ratio, latency, stop overrun) | with the columns present | finish reason, usage ratio, latency, stop overrun |

Schema-mode checking needs the optional `provcheck[schema]` extra; without it schema-mode
calls are unmeasurable.

## Saved results

`select` reads saved `check` and `probe` results, `report` reads `check` results, and `watch
--results` reads `check` and `probe` results; each is a `--json` file written by one of those
commands (private: it holds call ids). The reader accepts schema 1.0.0 and 1.1.0 files and
ignores fields a later 1.x writer adds. A result judged by an earlier rule version
(`run.thresholds.rules_version`, see [verdicts.md](verdicts.md)) is read and then refused: run
`check` again on the logs. `provcheck schema` prints the current schema; `--schema-version
1.0.0` prints the earlier one.

## Probe shape files

`provcheck probe --shape FILE` reads one JSON object (at most 4 MiB, no duplicate keys, no NaN
or Infinity). Its text is sent to the aggregator and on to the serving provider. Unknown keys
are refused; errors never repeat the path or the text.

| key | meaning | default |
|---|---|---|
| `response_format` | `none`, `json_mode` or `json_schema` | `none` |
| `schema` | a JSON object, required with `json_schema` and allowed only then; at most 16 KiB | none |
| `max_tokens` | 1 to 32768 | 256 |
| `expected_length` | `short` or `long` | `short` |
| `reasoning_encoding` | how reasoning is switched off: `enabled:false` or `effort:none` | `enabled:false` |
| `system` | an optional system message, at most 16 KiB | none |
| `literal_think_tags_requested` | `true` when the tasks ask for think tags (their tags are then not judged) | `false` |
| `tasks` | 1 to 1000 non-empty texts, each at most 16 KiB; call `i` uses task `i` modulo the count | required |
| `name` | accepted and ignored: a file's shape is always called `custom` | |

A file never claims a built-in name (`builtin:short-text`, `builtin:short-json`,
`builtin:long-text`, `builtin:capped-text`).
