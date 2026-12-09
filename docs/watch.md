# watch

`provcheck watch MODEL [MODEL...] --state DIR` is one non-interactive comparison against a
baseline kept in a state directory, meant to be run from cron. It reports what changed since
the last run in three things:

1. **The catalogue.** One catalogue request per model (at least a second apart) is compared with
   the stored one: endpoints added or removed, and any change to a provider name, status,
   quantization, context length, token cap, supported parameters, service tier (including
   whether the catalogue gives one at all) or price.
   Uptime figures are ignored. A `status` number is shown raw, labelled "meaning not documented
   by the aggregator", and is never used to decide anything.
2. **Behaviour.** The calls in the `check` and `probe` results you pass with `--results`,
   compared between two time windows (below).
3. **Liveness, optionally.** With `--liveness`, one capped call per watched endpoint.

It needs `OPENROUTER_API_KEY` for the catalogue request. The first run for a state directory
only records the baseline ("initialised"): there is nothing to compare the catalogue with yet.

```text
provcheck watch MODEL [MODEL...] --state DIR [--results RESULT...] [--window-days N]
                [--liveness --cap USD --attribution on|off --allow-byok] [--policy FILE]
                [--reset-baseline] [--json PATH|-]
```

## State

The state directory holds two files: `watch-state.json`, the baseline (the normalised
catalogue of every model and the last liveness status of every endpoint), and `watch.lock`,
the file a run locks while it is in progress. The baseline advances **only after the report has
been written**, in one atomic replace of the file. A run that fails or is interrupted before
that leaves the baseline as it was, so the same change is reported again next time instead of
being lost.

- **One run at a time.** A second run on the same directory is refused (exit 2) while another
  run holds the lock; a running holder is never displaced. The lock is held by the operating
  system for the running process (`flock` on POSIX, `msvcrt.locking` on Windows), so a run
  that is killed, however hard, releases it with its process: nothing needs removing by hand.
  `watch.lock` stays in the directory between runs; the file alone never refuses a run.
- **Another model set, or an older state version,** is refused until you pass
  `--reset-baseline`, which starts a new baseline. A state written by a newer provcheck is
  refused even then.
- **Signals.** A SIGTERM handler that unwinds the run (so the baseline is never half-written
  and the lock is released) is installed for the whole command, closing the connection
  included. Windows' `TerminateProcess` runs no handler at all; the lock is still released
  with the process.
- **`--json` next to the state.** A `--json` path that names the state file or the lock file,
  under any spelling (a link, `..`, or another letter case, which is the same file on a
  case-insensitive volume), is refused before anything is read or written.

## Windows of behaviour (`--results`)

`--results` takes saved `check` and `probe` results (not `select` or `report` results).
Their calls for the watched models are split by collection time into two windows of
`--window-days` days (default 7): the last N days, and the N days before them. Each call
counts once, and the keys (model, endpoint, request shape, check) are judged in each window
with the rules in [verdicts.md](verdicts.md). A key is **changed** when:

- it is newly flagged, whatever the number of calls (a flag needs no minimum); or
- both windows are judged (at least 8 measured calls, on at least half of the applicable
  ones) and the verdict differs, or one window's violation rate lies beyond the other's upper
  bound.

A key with applicable calls in either window that cannot be compared, because a window has
fewer than 8 measured calls, too few measurable ones, or no call at all, is reported as
"insufficient evidence", and that makes the exit code 3. **So a run with `--results` is not
quiet until every key has enough calls in both windows**: with a sparse log, widen
`--window-days` or pass more results. A watched model with no applicable call at all in the
current window (the log export stopped, rotated, or holds only other models or old calls) makes
the run incomplete too, "no call of a watched model in the current window", exit 3: missing
evidence never reads as quiet. Results judged by an earlier rule version, with other
thresholds, or mixing judged and opted-out think tags are refused, like `select` refuses them.
The labels of probe inputs (`public probe: special-casing possible`, `custom probe`) are
carried into the report, and a note says when think tags were not judged.

`watch` reports changes, not the current state: a key that was flagged in the previous window
and is still flagged in the current one is not reported again. Use `check` or `select` for
the current state.

## Liveness (`--liveness`)

One call per endpoint (the built-in `short-text` shape, the `default` arm) on one budget for
all models, under the money rules in [probe.md](probe.md#money): `--cap`, `--allow-byok` and an
explicit `--attribution on|off` are required, since a cron job cannot be asked.

**With the shipped defaults `--liveness` is refused (exit 2) before any paid call is made**; the lock is taken and the catalogue is read first,
for the reason given in [probe.md](probe.md#why-paid-calls-are-off-in-01). Everything below
describes what it does once paid calls are open, and is tested offline.

Each endpoint ends in one status:

| status | meaning |
|---|---|
| `usable` | the call was answered and confirmed as served by that endpoint |
| `unusable` | no route (the aggregator refused the pin, or answered 403 or 404) |
| `unreachable` | a timeout, an aggregator error, an unconfirmed or duplicate call |
| `skipped` | not run, with the reason: your policy, a stop, or a paid prerequisite |

A `skipped` endpoint keeps its stored status. A stop (the cap, a 429, an account error) skips
the rest and makes the run `stopped`.

## Output and exit codes

A run that exits 0 prints nothing. Any other run prints the report to stdout (or the JSON
envelope with `--json -`; `--json PATH` also writes the file, before anything is printed).
Diagnostics go to stderr.

| code | meaning |
|---|---|
| 0 | nothing to report |
| 1 | notify: any catalogue change, a changed behaviour key, or an endpoint that **became** `unusable` (its stored status was something else) |
| 2 | the run could not be completed or was interrupted; nothing was committed |
| 3 | warn: nothing changed, but the evidence is incomplete or an endpoint is not fine |

2 beats 1, and 1 beats 3. Exit 3 is given for:

- a behaviour key with "insufficient evidence";
- **an endpoint that is `unusable` or `unreachable`, for as long as it stays so.** The
  catalogue still lists it but it cannot be used, and that is not a quiet state: every run exits
  3 until it is usable again or leaves the catalogue;
- an endpoint that got no liveness call for any reason of the tool's (a stop, an unmet
  prerequisite, a skipped endpoint); only an endpoint skipped by your own `do-not-probe`
  policy leaves the code at 0;
- a run, or a result passed in, that was not complete.

Notes on the rules:

- **Flapping.** Only the move to `unusable` from another status exits 1. An endpoint that goes
  `unusable`, then `unreachable`, then `unusable` again notifies (1) on the second move too;
  while it merely stays `unusable` the runs exit 3.
- **Initialisation is not always quiet.** On the first run there is no catalogue to compare, but
  behaviour and liveness still count: a newly flagged key exits 1, and an endpoint found
  `unusable` or `unreachable`, a key with insufficient evidence or a liveness call that could
  not run exits 3. A first-time `unusable` is not a move, so it is 3, not 1.

### Interrupts

Ctrl-C, SIGTERM or a timeout before the baseline has been committed gives exit 2, prints
`provcheck: interrupted` on stderr, and leaves the baseline alone. The report that is written
in that case is marked `stopped (interrupted)`; it is written while the run still holds the
lock, so it can never replace the report of a run that started after it. One case is easy to
misread: when the
interrupt arrives after the full report has reached stdout but before the baseline was
committed, stdout holds a complete report while the exit code is 2. The stderr line is what
marks it. The next run will report the same changes again. An interrupt after the commit is
not an error: the run exits by its report.

## Cron

`examples/watch-cron.sh` runs one comparison and routes the result
by exit code: nothing for 0, a "notify" for 1, an operational "alert" for 2 and any code it
does not know, a "warn" for 3. With `PROVCHECK_WATCH_HOOK` set to a command, it is run as
`HOOK LEVEL` with the report on its standard input; otherwise the level and the report go to
stderr, which cron mails to the crontab's owner. A hook that fails (exits non-zero) does not lose
the message: the level and the report fall back to stderr, with "(hook failed)" added.

```text
15 6 * * * OPENROUTER_API_KEY=... /path/to/watch-cron.sh /path/to/state acme/model-a
```

`examples/watch.json` is a result with every kind of change in it
(scripted replies; the liveness call needed verified prerequisites, which no installed
command has). Its text report:

<!-- watch-sample:begin -->
```text
provcheck watch: 1 models; baseline compared; 3 catalogue changes; 4 behaviour keys (1 changed, 3 insufficient evidence); 2 liveness results
completion: partial (spend unresolved)
spend: cap 1 USD; confirmed 0.00001; reserved 0.004301; unresolved 0.004301; byok subtotal 0 (aggregator spend as reserved)
inputs include a public probe: special-casing possible result
catalogue changes:
  labx/alpha-70b  acme/fp8  changed  quantization: fp8 -> int4
  labx/alpha-70b  bravo/bf16  removed
  labx/alpha-70b  cirrus/x  added
behaviour (previous window -> current window):
  labx/alpha-70b  acme/fp8  a31d115fbc81  max_tokens  insufficient evidence  no applicable call -> no violation observed 0/8 (8 of 8 applicable measurable, upper 0.31)
  labx/alpha-70b  acme/fp8  a31d115fbc81  reasoning_off  insufficient evidence  no applicable call -> no violation observed 0/8 (8 of 8 applicable measurable, upper 0.31)
  labx/alpha-70b  bravo/bf16  a31d115fbc81  max_tokens  insufficient evidence  no applicable call -> no violation observed 0/8 (8 of 8 applicable measurable, upper 0.31)
  labx/alpha-70b  bravo/bf16  a31d115fbc81  reasoning_off  newly flagged  no applicable call -> flagged 8/8 (8 of 8 applicable measurable, upper 1.00)
liveness:
  labx/alpha-70b  acme/fp8  usable
  labx/alpha-70b  cirrus/x  unusable  no usable route under the requested constraints
```
<!-- watch-sample:end -->

In the sample, `acme/fp8` now reports `int4`: a tag that no longer matches its quantization is the kind of change watch reports.
