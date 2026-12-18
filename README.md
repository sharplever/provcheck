# provcheck

Check whether LLM provider endpoints honour the request parameters you send them (reasoning off, max_tokens, JSON output), offline, from your call logs.

For developers who send one model through an aggregator such as OpenRouter, or log their calls with a LiteLLM proxy, and want to know which endpoints really did what the request asked. A command-line tool and Python library; `check` needs no API key and sends no request.

provcheck is an independent project. It is not affiliated with, endorsed by or sponsored by OpenRouter.

```console
$ pip install provcheck
$ git clone https://github.com/sharplever/provcheck && cd provcheck   # the example log is in the repository
$ provcheck check examples/logs/quickstart.csv
provcheck check: 24 calls, 6 per-shape keys, 1 flagged per-shape keys (pooled rows flagged: 1, for reading only)
acme/m1  acme/fp8  81018eb52362  reasoning_off  no violation observed  k/n 0/12  measurable 12/12  upper 0.22  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05
...
acme/m1  bravo/int4  81018eb52362  reasoning_off  flagged  k/n 3/12  measurable 12/12  upper 0.53  miss@10% 0.28-0.66  miss@25% 0.03-0.16  miss@50% 0.00-0.00  days 2026-01-05..2026-01-05
...
$ echo $?
1
```

Exit code 1 means something is flagged (here `bravo/int4` reasoned on 3 of 12 calls with reasoning switched off); 0 means nothing is flagged, 3 that the evidence is incomplete, 2 that the input was refused.

## What it does

provcheck checks whether LLM provider endpoints honour the request parameters you send them:
whether reasoning stays off when you switch it off, whether output stays within `max_tokens`, and whether JSON mode and JSON
schema mode return valid JSON. It reads logs of calls you have already made, judges each
call, and gives a verdict per model, endpoint, request shape and check, together with the
counts, an exact upper bound on the violation rate and miss ranges: the chance that the
flagging rule stays silent at an assumed violation rate, if calls are independent and the
rate is constant.

## Status and scope

This is version 0.1.1. Nothing is stable: the command line, the
Python API (`provcheck.api`) and the thresholds may all change.

`check`, `select`, `report` and `schema` work offline: they read logs and saved results you
already have and send no request to any model, aggregator or provider. Two commands talk to
OpenRouter's catalogue of endpoints and need `OPENROUTER_API_KEY`: `probe` (small test
requests to the endpoints that serve one model) and `watch` (a comparison against a stored
baseline, for cron). **Paid calls are off in this version: no command and no documented API function makes one**: `probe` can make a dry run (a
plan from one catalogue request, no paid call) but refuses a paid run, and `watch --liveness`
is refused, until the facts they depend on have been verified against the live service. A probe does not know whether a model's reasoning is mandatory. It records that as
unknown; the classifier excludes a call only when reasoning is recorded as mandatory; and
probe results alone cannot establish that a model requires reasoning. See
[docs/probe.md](https://github.com/sharplever/provcheck/blob/main/docs/probe.md) for why, and what the cap on spend means once they open, and
[docs/watch.md](https://github.com/sharplever/provcheck/blob/main/docs/watch.md). Two log formats are read: a documented CSV and LiteLLM's
standard logging payload. The LiteLLM mapping was written from LiteLLM's source code and has
not yet been checked against a log written by a running LiteLLM. See
[docs/input-formats.md](https://github.com/sharplever/provcheck/blob/main/docs/input-formats.md).

## Install

Python 3.11 or newer. From PyPI:

```bash
pip install provcheck            # core: pydantic and httpx
pip install "provcheck[schema]"  # also jsonschema, needed to check JSON schema mode
```

From a checkout of this repository:

```bash
pip install .
pip install ".[schema]"
```

Without the `schema` extra, calls made in JSON schema mode are reported as `unmeasurable`,
never as passing. For development, `uv sync` installs everything (see
[CONTRIBUTING.md](https://github.com/sharplever/provcheck/blob/main/CONTRIBUTING.md)).

## Quickstart

The tested quickstart is in [docs/index.md](https://github.com/sharplever/provcheck/blob/main/docs/index.md#quickstart). It runs
`provcheck check examples/logs/quickstart.csv` on a small synthetic log and explains each line
of the output.

Add `--json PATH` to save the full result for `select` and `report`. That file is private: it
holds call ids that can be linked to your account, and its `notice` field says so.

## Commands

| command | what it does |
|---|---|
| `provcheck check LOG...` | judge logged calls offline and print one verdict per key |
| `provcheck select RESULT... --need reasoning-off,max-tokens` | rank endpoints per request shape for the checks you need, from saved `check` and `probe` results |
| `provcheck report RESULT... --public --policy FILE` | build the public report (Markdown or JSON) under your publication policy |
| `provcheck probe MODEL --dry-run` | plan test requests to one model's endpoints from the catalogue; paid runs are refused in this version ([docs/probe.md](https://github.com/sharplever/provcheck/blob/main/docs/probe.md)) |
| `provcheck watch MODEL... --state DIR` | compare catalogues and saved results against a baseline, for cron ([docs/watch.md](https://github.com/sharplever/provcheck/blob/main/docs/watch.md)) |
| `provcheck schema` | print the JSON Schema of the result files |

Exit codes: **0** nothing flagged and the evidence is complete; **1** something is flagged;
**3** nothing flagged but the evidence is incomplete (a key has too few measured calls or a
single violation, fewer than half of its applicable calls could be measured, nothing could be
measured, or a run stopped early); **2** the input or the arguments were refused, or the
command failed. When several apply, 2 wins over 1 and 1 over 3. `select` never exits 1; it
ranks an endpoint only when every needed check reads "no violation observed" on at least
half of its applicable calls, never a key that names no endpoint (`unidentified`, or a
provider whose variant cannot be told), and shows each need's measured and applicable
counts. `report` exits 1 when any key it considered was flagged in some run, whether its row
was published or withheld, and 3 when any such key had a violation or fell short of the
evidential standard; the exit code is for the publisher and is not part of the public
output. `probe` and `watch` use the same four codes; what each means for them is in their
pages. Results go to stdout; diagnostics go to stderr.

## The four verdicts

Every key gets one of four verdicts. The rules and the provisional thresholds are in
[docs/verdicts.md](https://github.com/sharplever/provcheck/blob/main/docs/verdicts.md).

- **flagged**: at least two calls did not honour the parameter, or at least one did so
  severely (for reasoning: at least 32 reasoning tokens that made up half or more of the
  output, or reasoning billed with no answer). A key can be flagged with fewer than 8 calls.
- **violation observed, not flagged**: exactly one call did not honour the parameter, among
  8 or more measured calls. One call is not enough to flag, but it is not nothing either.
- **insufficient evidence**: fewer than 8 calls could be measured and nothing was flagged.
  No conclusion either way.
- **no violation observed**: 8 or more calls were measured and none of them violated the
  parameter. This is not proof that the endpoint always honours it; the `upper` bound and
  the miss ranges say how much could have gone unseen.

A call that cannot be judged (usage missing, an aggregator error, an endpoint the log marks
as not confirmed, a setting that was not recorded) is `unmeasurable`, with its reason, and is
never counted as honoured. A missing field is never read as `false`.

## Public reports

`provcheck report --public --policy FILE` is the only output meant to leave your machine. A
row is published only when the same model, endpoint, shape and check was measured in two
independent runs (no shared call and no shared day), each with at least 8 measured calls and
at least half of its applicable calls measurable, and every call's log row marks the
endpoint as confirmed. Every run shows its measurable share next to its counts. Counts of
different runs are never added up: a row lists each run on its own. A key that falls short
is listed as withheld, with a reason for a named endpoint and only "evidence below the
standard" (or "most calls unmeasurable") for an anonymised one; an anonymised key withheld
because showing it could single out its provider reads "would identify an unnamed provider". A named endpoint's row with violations is published only when every run's verdict also holds on the calls where the endpoint advertised the parameter (its `supported_parameters` in the log), with at least 8 such calls in every shown run; otherwise the key is withheld as "parameter not advertised by this endpoint", "promise not recorded" (the log holds no record of the promise) or "evidence below the standard".
Request shapes that would look alike in public (two unknown reasoning encodings, both shown as
`other`) are withheld rather than pooled, on one endpoint or across endpoints, named or not.
Endpoints under `do-not-publish` or `do-not-probe` leave no trace in the report at all. A key
whose provider cannot be told from the log is never shown; it is counted among the withheld
under one generic entry, "endpoint not identified in the log", that names nothing about it.

The policy (see [examples/policy.toml](https://github.com/sharplever/provcheck/blob/main/examples/policy.toml)) says, per provider, whether the
report may name it (`named`, or `permission` with a reference to written permission), must
anonymise it (`anonymised`, the default for any provider without an entry, shown as
"Provider A", "Provider B", ..., with letters assigned per model, so a letter under one model
says nothing about the same letter under another), or must leave it out entirely (`do-not-publish`,
`do-not-probe`). A policy is refused when its `reviewed_on` date is more than 90 days old, or
when a `named` or `permission` entry's `read_on` date (when its terms were last read) is more
than 90 days old; a date in the future is refused too. `report` checks these dates against
today's date (UTC) on the machine that runs it, so the example policy stops loading 90 days
after its `reviewed_on` date, until its dates are updated.

**Named endpoint tags need your approval.** A named row prints the endpoint tag from the log,
which is free text and can carry an identifier or a path. A tag is printed only when the
policy entry lists it exactly in `tags` (for example `tags = ["acme/fp8"]`; whole string,
case sensitive) and it is shaped like a catalogue id; otherwise the row becomes a stub with
the reason "endpoint tag not approved by the policy" or "endpoint tag not publishable". So
that a withheld endpoint stays attributable to its named provider, the stub's endpoint reads
"<provider> (endpoint not shown)", with the provider key of the one `named` or `permission`
entry the endpoint matches (printed only when it is a plain display name); when no single
entry matches, it reads "(not shown)". The tag itself is never printed. An entry with no `tags` approves no tag, so a policy written
before this rule (in a pre-release build) publishes no named row until `tags` is filled. A provider-only stub shows the
provider name only when it is plain text (letters, digits, single spaces and `. _ & -`).
The stubs count in the withheld total. A stub withheld only for its tag or name does not
change the exit code; a stub withheld for its evidence (below the standard, most calls
unmeasurable, endpoint not confirmed, variant or request shape not distinguishable) gives
3, and a flag or a violation behind any stub gives 1 or 3 as for a published row.

**Model names are published as written** in the log. Only names shaped like a catalogue id
(up to four slash-separated segments of letters, digits and `. _ : + -`, at most 100
characters) are published; a file path, a URL, a handle or other free text is withheld as
"model name not publishable". A private deployment alias that passes that shape is still
published, so check the model names before you publish.

**One provider, several names.** Anonymised rows are shown only when at least two distinct
providers serve the same model, shape and check; providers are told apart by their names
(the provider field and the endpoint tag prefix). When one company serves under several
product or brand names, list every name as `aliases` of one policy entry (an `anonymised`
entry is enough), or the report counts them as two providers and the anonymity guard does
not hold for them.

Provider terms apply to you: whether you may publish measurements of a provider depends on
its terms and your agreement with it, which you have to read yourself. Anonymisation reduces
public attribution and does not prevent identification. See [docs/publication.md](https://github.com/sharplever/provcheck/blob/main/docs/publication.md) for the policy to follow before you name a provider.

## What this cannot tell you

Every public report carries this text. The same limits apply to `check` and `select`
results, which are not published:

> These results describe measured behaviour only: what was observed when the stated parameters were sent through the stated aggregator in the stated window, for the listed model, request shape and check. They cannot tell whether a parameter was dropped by the aggregator or by the serving provider. "No violation observed" is not proof that none occurs: the miss ranges on every row give the chance that the flagging rule stays silent at a true violation rate of 10, 25 or 50 percent, assuming independent calls at a constant rate. Behaviour can change after the window. Nothing here is a statement about anyone's intent. Providers that are not named are anonymised to reduce public attribution; anonymisation does not prevent identification.

When not every published call went through a known aggregator, the report says "as
recorded in the supplied logs" instead, in its first line and in this text ("were sent, as
recorded in the supplied logs, in the stated window").

Beyond that, the tool judges only what your log records: it cannot see a parameter the log
does not carry, and its results are only as accurate as the token counts that were reported.

## How it is made

provcheck has two AI co-authors, Claude (Anthropic) and Codex (OpenAI). Claude writes most of the code. Codex
reviews it, and its corrections often go in word for word. A human maintainer decides what to build and takes
responsibility for the project. Commits made with Claude after the 0.1.1 release end with a
`Co-Authored-By: Claude` line. The 0.1.1 release and the commits before it were made the same way but do not
carry it. provcheck is not affiliated with, endorsed by or sponsored by Anthropic or OpenAI.

## License

MIT. See [LICENSE](https://github.com/sharplever/provcheck/blob/main/LICENSE).
