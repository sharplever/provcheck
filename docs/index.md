# provcheck

provcheck is a command-line tool and Python library that checks whether LLM provider
endpoints honour the request parameters you send them: whether reasoning stays off when you
switch it off, whether output stays within `max_tokens`, and whether JSON mode and JSON
schema mode return valid JSON. It reads logs of calls you have already made, judges each
call, and gives a verdict per model, endpoint, request shape and check, with the counts, an
exact upper bound on the violation rate and miss ranges.

This is version 0.1.1: nothing is stable, and the command line, the Python API
(`provcheck.api`) and the thresholds may change. See [Limits](limits.md).

## Install from source

Python 3.11 or newer. From a checkout of the repository:

```bash
pip install .            # core: pydantic and httpx
pip install ".[schema]"  # also jsonschema, needed to check JSON schema mode
```

Without the `schema` extra, calls made in JSON schema mode are reported as `unmeasurable`,
never as passing.

## Quickstart

`examples/logs/quickstart.csv` is a small synthetic log: 24 calls to one model through two
endpoints with invented names, `acme/fp8` and `bravo/int4`, all with reasoning switched off
and `max_tokens` set to 1000. On `bravo/int4`, 3 of the 12 calls reasoned anyway. From the
repository root of a checkout:

<!-- quickstart:begin -->
```console
$ provcheck check examples/logs/quickstart.csv
provcheck check: 24 calls, 6 per-shape keys, 1 flagged per-shape keys (pooled rows flagged: 1, for reading only)
acme/m1  acme/fp8  pooled  reasoning_off  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05  [pooled across 1 shape; for reading only]
acme/m1  acme/fp8  81018eb52362  reasoning_off  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05
acme/m1  acme/fp8  pooled  max_tokens  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05  [pooled across 1 shape; for reading only]
acme/m1  acme/fp8  81018eb52362  max_tokens  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05
acme/m1  acme/fp8  pooled  structured_output  insufficient evidence  k/n 0/0  measurable 0/0  upper n/a  miss@10% 1.00-1.00  miss@25% 1.00-1.00  miss@50% 1.00-1.00  days 2026-01-05..2026-01-05  [pooled across 0 shapes; for reading only]  (no applicable calls)
acme/m1  acme/fp8  81018eb52362  structured_output  insufficient evidence  k/n 0/0  measurable 0/0  upper n/a  miss@10% 1.00-1.00  miss@25% 1.00-1.00  miss@50% 1.00-1.00  days 2026-01-05..2026-01-05  (no applicable calls)
acme/m1  bravo/int4  pooled  reasoning_off  flagged  k/n 3/12  measurable 12/12  upper 0.53  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05  [pooled across 1 shape; for reading only]
acme/m1  bravo/int4  81018eb52362  reasoning_off  flagged  k/n 3/12  measurable 12/12  upper 0.53  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05
acme/m1  bravo/int4  pooled  max_tokens  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05  [pooled across 1 shape; for reading only]
acme/m1  bravo/int4  81018eb52362  max_tokens  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05
acme/m1  bravo/int4  pooled  structured_output  insufficient evidence  k/n 0/0  measurable 0/0  upper n/a  miss@10% 1.00-1.00  miss@25% 1.00-1.00  miss@50% 1.00-1.00  days 2026-01-05..2026-01-05  [pooled across 0 shapes; for reading only]  (no applicable calls)
acme/m1  bravo/int4  81018eb52362  structured_output  insufficient evidence  k/n 0/0  measurable 0/0  upper n/a  miss@10% 1.00-1.00  miss@25% 1.00-1.00  miss@50% 1.00-1.00  days 2026-01-05..2026-01-05  (no applicable calls)
measurable share (measurable / applicable calls), and the reasons for the rest:
  reasoning_off: 24/24 measurable (100%)
  max_tokens: 24/24 measurable (100%)
  structured_output: 0/0 measurable; not applicable: structured output not requested 24
answers: answered 24
informational, no verdict: reasoning share median 0.00; usage ratio median 1.03; latency median 514 ms
$ echo $?
1
```
<!-- quickstart:end -->

How to read it:

- Each line is one key: model, endpoint, request shape, check. The 12-character code (here
  `81018eb52362`) identifies the request shape: response format, `max_tokens` bucket,
  expected answer length, reasoning setting, streaming and tools. A `pooled` line combines
  all shapes of one check on one endpoint; it is for reading only and never decides the exit
  code.
- `k/n` is the number of calls that did not honour the parameter over the number of calls
  that could be measured. `upper` is a one-sided 95 % exact (Clopper–Pearson) upper bound on
  the violation rate. `miss@10%` is the range of probabilities that the flagging rule stays
  silent if the true violation rate is 10 % (likewise for 25 % and 50 %).
- `bravo/int4` is `flagged` on `reasoning_off`: 3 of its 12 calls reasoned with reasoning
  switched off.
- `structured_output` reads `insufficient evidence ... (no applicable calls)` because no call
  asked for JSON. A key with no applicable call is shown but does not affect the exit code.
- The command exits 1 because something was flagged.

Add `--json PATH` to save the full result for `select` and `report`. That file is private: it
holds call ids that can be linked to your account, and its `notice` field says so.

### Next: pick an endpoint and reproduce a report

Save the result with `--json`, then rank the endpoints on it. `--need` names the checks you rely on; the quickstart log only holds calls that test `reasoning-off` and `max-tokens` (asking for `json` as well would rank nothing, because no call asked for JSON):

```console
$ provcheck check examples/logs/quickstart.csv --json quickstart.json
$ provcheck select quickstart.json --need reasoning-off,max-tokens
provcheck select: model acme/m1; needs reasoning-off,max-tokens; 1 shape groups
ordered by the worst-case violation rate the evidence allows, then by price -- not by quality
shape 81018eb52362:
  ranked:
    1. acme/fp8  worst upper 0.22  reasoning-off: no violation observed (0/12, 12 of 12 applicable measurable)  max-tokens: no violation observed (0/12, 12 of 12 applicable measurable)
  below (one violation observed, not flagged):
    none
  insufficient (never ranked):
    none
  excluded:
    bravo/int4  worst upper 0.53  reasoning-off: flagged (3/12, 12 of 12 applicable measurable)  max-tokens: no violation observed (0/12, 12 of 12 applicable measurable)  (flagged on a needed check: reasoning-off)
```

`acme/fp8` is ranked; `bravo/int4` is excluded because it is flagged on a needed check.

The repository also holds two logs of a second synthetic model and a sample policy, from which `examples/report.md` was built. The report needs two independent runs, so check each log into its own result file, then build the public report:

```console
$ provcheck check examples/logs/report-run-1.csv --json run-1.json
$ provcheck check examples/logs/report-run-2.csv --json run-2.json
$ provcheck report run-1.json run-2.json --public --policy examples/policy.toml
```

Unlike `check` and `select`, `report` depends on today's date: it refuses the policy once its `reviewed_on` date, or the `read_on` date of a named provider, is more than 90 days old, so the example policy stops loading some months after it was written. Update the dates in a copy of the policy to run it later. The output is not shown here.

## The files in `examples/`

The saved files in this table can be read and checked offline; inputs and expected outputs are both in the repository. Commands that fetch the catalogue (`probe --dry-run`, `watch`) need network access and `OPENROUTER_API_KEY`.

| file | what it is | command |
|---|---|---|
| `logs/quickstart.csv` | input: 24 synthetic calls | `provcheck check examples/logs/quickstart.csv` |
| `logs/report-run-1.csv`, `logs/report-run-2.csv` | input: two independent runs for `report` | `provcheck check examples/logs/report-run-1.csv --json run-1.json` |
| `check.json` | a saved `check` result | read by `provcheck select examples/check.json --need reasoning-off` |
| `select.json` | a saved `select` result | `provcheck select examples/check.json --need reasoning-off --json select.json` |
| `policy.toml` | a sample publication policy | read by `provcheck report run-1.json run-2.json --public --policy examples/policy.toml` |
| `report.md`, `report.json` | the public report built from the two runs | written by that `report` command (`--out`, `--json`) |
| `probe-dry-run.json`, `probe.json` | sample `probe` results, built from scripted replies | `provcheck probe MODEL --dry-run --json plan.json` writes the first kind (needs network access and `OPENROUTER_API_KEY`) |
| `watch.json` | a generated fixture: a sample `watch` result whose liveness part comes from a scripted run, so an ordinary `watch` does not reproduce it | `provcheck watch MODEL --state DIR --json out.json` (needs network access and `OPENROUTER_API_KEY`) |
| `watch-cron.sh` | a cron wrapper that routes `watch` by exit code | see [watch](watch.md) |

## Where to go next

- [check](check.md): judge logs, options, exit codes.
- [Input formats](input-formats.md): the CSV and LiteLLM log formats.
- [Verdicts](verdicts.md): the rules and the provisional thresholds.
- [select](select.md): rank endpoints from saved results.
- [report](report.md): the public report and its policy; [Publishing results](publication.md).
- [probe](probe.md) and [watch](watch.md): the two commands that use the catalogue.
- [schema](schema.md): the result file schema.
- [Limits](limits.md): what the results cannot tell you.
- [Design](design.md) and [Releasing](releasing.md).
