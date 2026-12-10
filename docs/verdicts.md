# Verdicts

provcheck judges every logged call separately for each check, then gives each key (model,
endpoint, request shape, check) a verdict from the counts. All thresholds below are
**provisional**: they are recorded in every result file (`run.thresholds`), and `select` and
`report` refuse results judged with thresholds other than their own.

`run.thresholds.rules_version` (now **2**) is bumped by any change to how a single call is
classified. Stored outcomes cannot be re-judged, so `select` and `report` refuse a result
judged by an earlier rule version (one without `rules_version` included) before they compare
thresholds: run `check` again on the logs. Version 2 (pre-release builds had version 1) changed the think-tag rule below.

Probe calls (`provcheck probe`, [probe.md](probe.md)) are judged by the same rules as logged
calls, and `watch` ([watch.md](watch.md)) compares the verdicts of two time windows. A probe
call counts toward an endpoint only when the aggregator's generation record confirms the
endpoint that served it; a call served on a provider key of the account's own, or whose record
is missing or disagrees, is `unmeasurable` for every check. Probe results are labelled
(`public probe: special-casing possible`, or `custom probe`), and the label is kept when
`select` reads them. `report` does not read them.

## Per call

Each check puts each call in one of four classes:

| class | meaning |
|---|---|
| `honoured` | the call could be measured and the parameter was honoured |
| `not_honoured` | the call could be measured and the parameter was not honoured; some violations are also `severe` |
| `unmeasurable` | the check applies, but the call cannot be judged; the reason is recorded |
| `excluded` | the check does not apply to this call (for example, reasoning was not switched off) |

A missing field never counts as `false`. A call whose usage is contradictory (a negative
count, more reasoning tokens than output tokens) is `unmeasurable`, never evidence either
way. An error reported by the aggregator is never evidence, and a call whose log row marks
the endpoint as not confirmed is `unmeasurable` for every check that applies to it.

### reasoning_off

Applies when reasoning was switched off (`reasoning_enabled = false`) and the model does not
make reasoning mandatory. An unrecorded setting is `unmeasurable`, not assumed off.

- **Not honoured** when reasoning tokens are at least 32 **and** make up more than 10 % of
  the output tokens; or when a reasoning field came back with text; or when the answer has
  reasoning-like think-tag structure that the prompt did not ask for (see below).
- **Severe** when reasoning tokens are at least 32 and make up 50 % or more of the output
  tokens, or when at least 32 reasoning tokens were billed and no answer came back
  ("billed, no answer").
- **Unmeasurable** when the output tokens were billed, the answer is empty and reasoning was
  reported as 0 (the tokens went somewhere the log does not show); when a needed count is
  missing; or when there is no answer for any other reason.
- **Counts only**: when the answer was not captured, the call is judged on its token counts
  alone and its outcome carries the label `counts only`, so a reader can tell it apart.

The share is reasoning tokens over output tokens, where output tokens include reasoning.
The comparisons are exact (integers), so 10 % and 50 % are sharp boundaries.

**Think tags.** A `think` or `thinking` tag (an opening or a closing tag, in any case, with
whitespace or attributes) counts only as reasoning-like structure. Code is set aside first,
in place, so nothing after it moves: a fenced block (an unclosed fence runs to the end), an
indented block (lines indented by 4 spaces or a tab, after a blank line or at the start), an
inline `` `...` `` span within one line, and an HTML `<pre>` or `<code>` block in any case
(one left open covers the rest of the answer). Tags inside code are ignored. Then:

- **Evidence** (not honoured): (A) the answer's first non-whitespace token is an opening tag,
  and the tag is alone on its line or a closing tag follows alone on a later line (a block,
  or an unclosed block cut at the cap); (B) a closing tag alone on its line with no other
  think tag before it anywhere in the answer, code included (templates that put the opening
  tag in the prompt). For (B) a line indented by 4 columns or more (a tab counts as 4) is
  code, whatever the line before it. An opening tag shown as code before it makes the answer ambiguous, not
  evidence. "Alone" allows only spaces and tabs on the line, so code before a tag also stops
  it from being first. A self-closed tag (`<think/>`) is never structure: it is ambiguous.
- **Ambiguous** (`unmeasurable`, "think tag in answer, ambiguous"): any other tag outside
  code, such as `<think>plan</think>Paris.` on one line, `<think> is the opening tag.`, a
  block after a preamble or a mention in a sentence; a tag alone on its line inside an
  unclosed fence, and any think tag inside an unclosed `<pre>` or `<code>` block. An ambiguous answer is never a violation on the tag alone, nor counted as
  honoured; the counts and the reasoning field still decide (a counts violation is still
  one).
- `<reasoning>` and `<|begin_of_thought|>` are never evidence.

**Known limits of the think-tag rule.** The layout of an answer does not show whether a
closing tag on its own line leaked from hidden reasoning (some providers drop the opening
tag) or was written out for the reader, so a prose answer that
puts a tag alone on a line is judged as the rule says, and is evidence:

- `The closing tag is:` then `</think>` alone on the next line (B), or a closing tag alone
  at the end of such an answer (`The tags you need:` then `</think>`);
- an answer that opens with `<think>` alone on its line followed by prose
  (`<think>` then `is the tag that opens reasoning in these models.`) (A);
- an answer that opens with `<think>` and has `</think>` alone on a later line
  (`<think> opens a block. End with` then `</think>`) (A).

Two such answers in a run flag the key locally (`check`, `select`); a public report never
counts them as violations (see below). A call convicted by its tags carries the reason "think
block in content" only when nothing else convicts it; with the token share also over the
threshold its reason is "reasoning share above threshold". When the prompts ask the model to write think tags,
record it per call in the `literal_think_tags_requested` column, or run
`check --no-think-tags`; tags in those answers are then not judged.

Think tags are not judged when the call records that the prompt asked for them
(`literal_think_tags_requested`), or for every call of a `check --no-think-tags` run. Both
are the same opt-out: the call's `attrs.think_tags` is `off` and its outcome carries the
label "think tags not judged" (unless it carries another). A result's `run.args.think_tags`
is `on`, `off`, or `mixed` when only some calls of the log asked for the tags; `check` runs
on such a log, but `select` and `report` refuse to mix judged and opted-out calls (split the
log by the column, or check it with `--no-think-tags`), and refuse a result whose recorded
basis is missing or disagrees with its calls. A report whose every result was not
judged says so in its limits.

### max_tokens

Applies when `max_tokens` was sent. Tolerance: 0 tokens.

- **Honoured** when the output tokens are at most the cap. When they are above the cap but
  the visible output (output minus reasoning tokens) is within it, the call is honoured with
  the label "cap applied to visible output only".
- **Not honoured** when the visible output is above the cap.
- **Unmeasurable** when the output count is missing, or it is above the cap and the reasoning
  count needed to separate the two is missing.

### structured_output

Applies when `response_format` is `json_mode` or `json_schema`. An unrecorded format is
`unmeasurable`.

- JSON mode: **not honoured** when the answer is not valid JSON, or is JSON but not an
  object or an array. NaN and Infinity are not valid JSON.
- JSON schema mode: **not honoured** when the answer is not valid JSON or does not conform to
  the schema that was sent. It needs the optional `provcheck[schema]` extra; without it, and
  for a schema that was not recorded or cannot be compiled, the call is `unmeasurable`. Only
  Draft 2020-12 is read: a `$schema` of another dialect anywhere in the schema, embedded
  resources included, makes the call `unmeasurable` ("unsupported dialect").
- **Unmeasurable**, with its own label and never counted as a violation: JSON inside a code
  fence (`fenced-json`), and invalid JSON in an answer that stopped at the cap
  (`truncated-by-cap`). Also unmeasurable: no answer, content not captured, content nested
  more than 500 levels deep (counted by brackets outside strings, the same on every Python version).

### No verdict

`answers` (what came back: answered, empty, error, not captured) and the informational
figures (reasoning share, usage ratio, latency) are reported for reading only. They never
give a verdict and never affect the exit code.

## Per key

For one key, `n` is the number of measured calls (`honoured` plus `not_honoured`), `k` the
number of `not_honoured` calls, of which `k_severe` are severe. The verdict is the first rule
that holds, in this order:

| verdict | rule |
|---|---|
| `flagged` | k ≥ 2, or k_severe ≥ 1 (whatever n is) |
| `insufficient_evidence` | n < 8 (n_min) |
| `violation_observed_not_flagged` | k = 1 |
| `no_violation_observed` | k = 0 |

Each key also carries a one-sided 95 % exact (Clopper–Pearson) upper bound on the violation
rate, from k and n. A key whose check applied to no call is shown as "no applicable calls"
and does not affect the exit code. A key with fewer than half of its applicable calls
measurable (exactly half is enough) is judged on too little: unmeasurable calls are where
violators land, an ambiguous think tag among them. `check` then exits 3 unless a flag gives
1, and `select` lists the endpoint as insufficient ("most calls unmeasurable"), never ranked.
Pooled keys (all shapes of one check on one endpoint) are for reading only and never decide
anything.

## Miss ranges

How likely is the rule to stay silent (not `flagged`) when calls violate at a true rate `r`?
Assuming independent calls at a constant rate, over n measured calls the miss probability
lies between two extremes: every violation is severe (any single one flags, so a miss means
none occurred: `(1 - r)^n`), and no violation is severe (a miss means at most one occurred:
`(1 - r)^n + n r (1 - r)^(n - 1)`). Each cell gives that range.

| n | r = 10 % | r = 25 % | r = 50 % |
|---|---|---|---|
| 8 | 0.43-0.81 | 0.10-0.37 | 0.00-0.04 |
| 16 | 0.19-0.51 | 0.01-0.06 | 0.00-0.00 |
| 32 | 0.03-0.16 | 0.00-0.00 | 0.00-0.00 |

A value shown as 0.00 is below 0.005, not zero. With 8 calls, an endpoint that ignores the
parameter one call in ten goes unflagged most of the time: "no violation observed" at small
n is weak evidence.

## In the public report

A public row shows each qualifying run (at least 8 measured calls) with its own k, n, upper
bound, miss ranges and measurable share (measured calls of the applicable ones); counts of
different runs are never added up. A shorter run with a violation is shown too, since a flag
needs no n_min: it makes the row `inconsistent_across_runs` unless every shown run agrees.
The row's verdict is the runs' common verdict, or `inconsistent_across_runs` when the runs
disagree. A row needs at least two independent runs (no shared call id and no shared day),
an endpoint confirmed in every call's log row, and at least half of the applicable calls
measurable in every run of the key that has any applicable call, shown or not (else it is
withheld as "most calls unmeasurable"); a run in which the check applied to no call takes no
part. A run with a single applicable call that is unmeasurable (one 429, say) therefore
withholds the key. A named
endpoint's row with violations is published only when every run's verdict also holds on the
calls where the endpoint advertised the parameter, with at least 8 such calls in every shown
run, and it is then shown on that basis. A key that does not meet this standard is listed as
withheld (with its reason for a named endpoint, "evidence below the standard" or "most calls
unmeasurable" for an anonymised one). Withheld (do-not-publish) providers leave no trace. A
key whose endpoint has no derivable provider is never shown; it is listed as withheld under one
generic entry, "endpoint not identified in the log", that names neither the endpoint nor the
request shape, and it is counted with the others. Anonymised results that could single out one provider go to a
cross-model aggregate or are withheld as "would identify an unnamed provider". Two request
shapes that differ only in what the report cannot show (two unknown reasoning encodings, both
published as `other`) are never pooled and never shown as look-alike rows: every key of
such shapes, on one endpoint or on several, named and anonymised together, is withheld as
"request shape not distinguishable in public" ("evidence below the standard" for an
anonymised one) before providers are counted. The report exits 3 when any key it considered
(withheld or never shown) fell short of this standard; a key withheld only for its tag, its
model name or because it would identify an unnamed provider does not change the exit code.
The pass runs over every key where the check applied, so a single stray call under another
unknown reasoning encoding, on any endpoint of the model, withholds every `other` row of that
model and check: it fails closed.

Think-tag evidence alone never counts against an endpoint in public. A `reasoning_off` call
whose only evidence is the think-tag structure of its answer (no reasoning share above the
threshold, no reasoning field) is unmeasurable in every public count: it is applicable, but
not measured and not a violation, so it also lowers the run's measurable share (and can
withhold the key as "most calls unmeasurable"). A key whose violations, in every run, all
rest on such calls is withheld as "think-tag evidence in answers only; not published without
corroboration", so it is shown neither with a violation nor as a row without one. A key with
other violations is published on the public counts, with the think-tag calls left out of k
and n. Anonymised, the withheld key reads "evidence below the standard" and takes no part in
the anonymised groups or the cross-model aggregate. `check` and `select` judge every call as
before, and the report's exit code still sees the local verdicts (a flag gives 1).
