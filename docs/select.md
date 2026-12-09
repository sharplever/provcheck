# select

`provcheck select RESULT [RESULT...] --need NEEDS` ranks endpoints per request shape for the
checks you need, from saved `check` and `probe` results (the `--json` files). It works offline.

```text
provcheck select RESULT [RESULT...] --need N[,N] [--top K] [--merge]
                 [--ignore-other-flags] [--json PATH|-]
```

- `--need` is required: `reasoning-off`, `max-tokens` and `json`, comma-separated or repeated.
- `--top K` limits the ranked endpoints shown per shape group.
- `--merge` pools results that share call ids, each call id counted once.
- `--ignore-other-flags` does not exclude an endpoint for flags outside the needed checks of
  a shape.
- `--json PATH|-` writes the result envelope to `PATH`, or to stdout instead of the text.

An endpoint is ranked only when every needed check reads "no violation observed" on at least
half of its applicable calls. A key that names no endpoint (`unidentified`, or a provider whose
variant cannot be told) is never ranked. Each need's measured and applicable counts are shown.
Probe results keep their `public probe` label.

`select` refuses results judged by an earlier rule version (written by pre-release builds), and results judged with other
thresholds or with and without think-tag judging (see [Verdicts](verdicts.md)).

`select` never exits 1. It exits 0 when some shape group has a ranked endpoint and every input
was complete. It exits 3 when an input was partial or stopped early, or when no shape group
has a ranked endpoint (even if all evidence is complete: no endpoint qualified). It exits 2
when the input or the arguments are refused.
