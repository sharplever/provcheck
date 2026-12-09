# check

`provcheck check LOG [LOG...]` reads call logs offline and prints one verdict per key (model,
endpoint, request shape, check). It sends no request to any model, aggregator or provider.

```text
provcheck check LOG [LOG...] [--format FORMAT] [--no-think-tags] [--json PATH|-]
```

- `LOG` is a call log: a documented CSV or LiteLLM's standard logging payload as JSON lines.
  The format is detected unless you pass `--format`. See [Input formats](input-formats.md).
- `--no-think-tags` does not judge think tags in answers (for prompts that ask for them). The
  reasoning field and the token counts are still judged. `select` and `report` refuse to pool
  these results with judged ones.
- `--json PATH` writes the full result to `PATH`; `--json -` writes it to stdout instead of the
  text. That file is private: it holds call ids that can be linked to your account, and its
  `notice` field says so. `select`, `report` and `watch --results` read it.

## Checks and verdicts

Three checks are judged: `reasoning_off`, `max_tokens` and `structured_output`. Each call is
`honoured`, `not_honoured`, `unmeasurable` or `excluded`, and each key gets one of four
verdicts:

- **flagged**: at least two calls did not honour the parameter, or at least one did so
  severely. A key can be flagged with fewer than 8 calls.
- **violation observed, not flagged**: exactly one call did not honour the parameter, and
  not severely, among 8 or more measured calls.
- **insufficient evidence**: fewer than 8 calls could be measured and nothing was flagged.
- **no violation observed**: 8 or more calls were measured and none violated the parameter.
  This is not proof that the endpoint always honours the parameter.

A call that cannot be judged is `unmeasurable`, with its reason, and is never counted as
honoured. The rules and thresholds are in [Verdicts](verdicts.md).

## Exit codes

| code | meaning |
|---|---|
| 0 | nothing is flagged and the evidence is complete |
| 1 | something is flagged |
| 3 | nothing is flagged but the evidence is incomplete: a key has too few measured calls or a single violation, fewer than half of its applicable calls could be measured, nothing could be measured, or a run stopped early |
| 2 | the input or the arguments were refused, or the command failed |

When several apply, 2 wins over 1 and 1 over 3. A pooled line is for reading only and never
decides the exit code, and a key with no applicable call does not affect it. Results go to
stdout; diagnostics go to stderr.
