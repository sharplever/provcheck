# report

`provcheck report RESULT [RESULT...] --public --policy FILE` builds the public report from
saved `check` results. It is the only output meant to leave your machine. It works offline.

```text
provcheck report RESULT [RESULT...] --public --policy FILE [--format md|json]
                 [--out PATH|-] [--json PATH|-]
```

`--public` is required. The default format is Markdown. `--out` writes the rendered report to
a path, or to stdout with `-` (the default). `--json PATH` also writes the report envelope to
`PATH`; the rendered report still goes to stdout unless `--out` names a file. `--json -`
writes the envelope to stdout instead of the rendered report. `--out -` and `--json -` cannot
be combined, and an output path may not be an input or another output.

## What is published

A row is published only when the same model, endpoint, shape and check was measured in two
independent runs (no shared call and no shared day), each with at least 8 measured calls and
at least half of its applicable calls measurable, and every call's log row marks the endpoint
as confirmed. Every run shows its measurable share next to its counts. Counts of different
runs are never added up: a row lists each run on its own.

A key that falls short is listed as withheld, with a reason for a named endpoint and only
"evidence below the standard" (or "most calls unmeasurable") for an anonymised one. Request
shapes that would look alike in public are withheld rather than pooled. Endpoints under
`do-not-publish` or `do-not-probe` leave no trace in the report. A key whose provider cannot be
told from the log is never shown; it is counted under one generic withheld entry. A named endpoint's row with violations is published only when every run's verdict also holds on the calls where the endpoint advertised the parameter (its `supported_parameters` in the log), with at least 8 such calls in every shown run; otherwise the key is withheld as "parameter not advertised by this endpoint", "promise not recorded" (the log holds no record of the promise) or "evidence below the standard".

## The policy

The policy file (`examples/policy.toml` in the repository) says, per provider,
whether the report may name it (`named`, or `permission` with a reference to written
permission), must anonymise it (`anonymised`, the default, shown as "Provider A", "Provider B",
..., with letters assigned per model), or must leave it out (`do-not-publish`,
`do-not-probe`).

- A policy is refused when its `reviewed_on` date is more than 90 days old, or when a `named`
  or `permission` entry's `read_on` date is more than 90 days old; a date in the future is
  refused too. The dates are checked against today's date (UTC) on the machine that runs
  `report`.
- **Named endpoint tags need your approval.** A tag is printed only when the policy entry lists
  it exactly in `tags` and it is shaped like a catalogue id. Otherwise the row becomes a stub
  that names the provider, not the tag.
- **Model names are published as written** in the log, when shaped like a catalogue id; other
  text is withheld as "model name not publishable". Check the model names before you publish.
- **One provider, several names:** list every name as `aliases` of one policy entry, or the
  report counts them as two providers and the anonymity guard does not hold.

Provider terms apply to you. Read [Publishing results](publication.md) before you name a
provider.

## Exit codes

- **1** when a published row or aggregate is flagged, or when any key the report considered
  was flagged in some run, published or withheld, including a key that has no derivable
  provider and is flagged.
- **3** when no 1 applies and an input with surviving calls was not complete (an input whose every
  call is excluded by policy leaves no trace, its completion included); or a considered key had a violation
  in some run, shown or not; or a considered key lacked the evidence a row needs; or nothing
  is published (only withheld entries, or nothing at all, including when every endpoint is
  excluded by policy); or a published row is inconsistent across runs or is "violation
  observed, not flagged". A key withheld only for its tag, its model name or the anonymity
  guard does not count.
- **0** otherwise.
- **2** when the input, the policy or the arguments are refused.

The exit code is for the publisher and is not part of the public output. Read back from its
JSON file, a report has only its public part, and exits on that.
