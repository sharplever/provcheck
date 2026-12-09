# Design

- **Offline first.** Judging, selecting and reporting read files you already have. Only
  `probe` and `watch` talk to the aggregator's catalogue, and neither makes a paid call in this
  version.
- **Counts, not scores.** A verdict comes from counts of calls that did and did not honour a
  parameter, with an exact upper bound on the violation rate and the chance that the flagging
  rule stays silent at assumed rates. There is no ranking score hidden behind a verdict.
- **Unmeasurable is never honoured.** A call that cannot be judged is set aside with its
  reason. A missing field is never read as `false`.
- **Four verdicts, provisional thresholds.** The thresholds are recorded in every result
  file, and tools that combine results refuse files judged with different ones.
- **Two runs to publish.** A public row needs two independent runs that meet the evidential
  standard. Anything less is listed as withheld.
- **Anonymous by default.** A provider without a policy entry is shown as Provider A, B, ...
  only when the anonymity checks pass (at least two distinct providers serve the same model,
  shape and check); otherwise it is a withheld entry. Naming a provider is the publisher's
  decision, recorded in a dated policy.
- **Small dependency set.** The runtime needs `pydantic` and `httpx`; `jsonschema` is an
  optional extra for JSON schema mode.
- **Result files are frozen contracts.** The envelope schemas 1.0.0 and 1.1.0 do not change;
  see [schema](schema.md).
