# Publishing results

provcheck measures how endpoints behave. Publishing a measurement that names a provider is a
separate act with its own care. This is the policy to follow before a result that names a
provider goes out. The tool enforces part of it (the report policy, see the README); the rest
is yours to do.

## Before you name a provider

1. **Read the provider's terms.** Read the provider's terms of service and acceptable-use text
   as they stand today, including any clause on benchmarks, measurements or publishing
   results. Record the date you read them (the policy's `read_on` field).
2. **Follow the published practice of comparable measurements.** Look at how others who
   measure provider endpoints publish: what they state about method, period and limits, and
   how they name or anonymise. Do at least what they do.
3. **Send a courtesy notice.** Tell the provider what you intend to publish about it and give
   it seven days to reply. Keep the notice and any reply. A reply that shows a measurement
   error is a reason to re-check before you publish, not to ignore.
4. **Decide whether the measurement may be published at all.** If the terms forbid
   publishing measurements of the provider, anonymising the name does not make publication
   allowed: the measurement is still published. Set the provider to `do-not-publish` (or
   `do-not-probe`) in the report policy, so that it leaves no trace in the report.
5. **Anonymise only where anonymous publication is allowed.** When the terms do not forbid
   publication but you have not completed steps 1 to 3, do not name the provider: report it
   as Provider A, Provider B and so on, which is the tool's default for a provider without a
   policy entry. Provider A/B applies only where anonymous publication is allowed.
   Anonymisation reduces attribution and does not prevent identification, so keep the result
   free of details that single a provider out.

## What every result states

- The **exact model id as called** (the string you sent, and the route if it matters), not a
  family name.
- The **month of measurement**, or the full window. Models change within one version, so a
  result without its period cannot be read later.
- The request shape and the check, as the report prints them.
- That the numbers describe observed behaviour in that window, nothing about intent, and that
  the endpoint may behave differently now.

A past measurement is published with its true dates, as a retrospective if it is old. Never
backdate.

## Terms in public text

- *Provider*: the company that runs the model.
- *Aggregator*: a service that routes requests to providers.
- *Endpoint*: one provider's offering of one model.
- Anonymised: Provider A, Provider B. Letters are assigned per model, so one letter says
  nothing about the same letter under another model.

## Corrections

Publish where readers can see a correction. When a provider or a reader shows an error, check
it, and if it holds, correct the result in place, say what changed and on what date, and keep
the earlier text available. If a provider asks for removal and the measurement stands, you
decide; record the request and your answer. A corrected result keeps its original measurement
dates.

## Example (invented)

Measured in March 2026: model `acme/m1`, endpoints of providers `acme` and `bravo`, shape
`short-text`, check `reasoning_off`. `bravo` was flagged on 3 of 12 calls. Before naming
`bravo`: its terms were read on 2026-03-20 and allow published measurements; a courtesy
notice went out on 2026-03-21; no reply came by 2026-03-28; the result names `bravo` with the
model id `acme/m1` and the month. Had the terms forbidden publishing measurements, the row would be under
`do-not-publish` and absent from the report; had they been silent and the steps not done,
it would read "Provider B".
