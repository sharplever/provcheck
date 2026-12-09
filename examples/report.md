# provcheck public report

Measured behaviour per model, endpoint, request shape and check, as recorded in the supplied logs in 2026-01-05..2026-01-12. Every run is shown with its own counts.

## Published rows

| Model | Endpoint | Shape | Check | Verdict | Runs |
| --- | --- | --- | --- | --- | --- |
| acme/m1 | Provider A | format none, max_tokens le1024, length long, reasoning off (enabled:false), streaming off, tools off | reasoning_off | flagged in both runs | run 1: 3/12 (flagged), measurable 12 of 12 applicable (100%), upper 0.53, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00; run 2: 3/12 (flagged), measurable 12 of 12 applicable (100%), upper 0.53, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00 |
| acme/m1 | Provider B | format none, max_tokens le1024, length long, reasoning off (enabled:false), streaming off, tools off | reasoning_off | no violation observed in both runs | run 1: 0/12 (no violation observed), measurable 12 of 12 applicable (100%), upper 0.22, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00; run 2: 0/12 (no violation observed), measurable 12 of 12 applicable (100%), upper 0.22, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00 |
| acme/m1 | Provider A | format none, max_tokens le1024, length long, reasoning off (enabled:false), streaming off, tools off | max_tokens | no violation observed in both runs | run 1: 0/12 (no violation observed), measurable 12 of 12 applicable (100%), upper 0.22, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00; run 2: 0/12 (no violation observed), measurable 12 of 12 applicable (100%), upper 0.22, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00 |
| acme/m1 | Provider B | format none, max_tokens le1024, length long, reasoning off (enabled:false), streaming off, tools off | max_tokens | no violation observed in both runs | run 1: 0/12 (no violation observed), measurable 12 of 12 applicable (100%), upper 0.22, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00; run 2: 0/12 (no violation observed), measurable 12 of 12 applicable (100%), upper 0.22, miss at 10/25/50%: 0.28-0.66 / 0.03-0.16 / 0.00-0.00 |

## Withheld (2)

| Model | Endpoint | Shape | Check | Status |
| --- | --- | --- | --- | --- |
| acme/m1 | unnamed endpoint | format none, max_tokens le1024, length long, reasoning off (enabled:false), streaming off, tools off | reasoning_off | not shown: evidence below the standard |
| acme/m1 | unnamed endpoint | format none, max_tokens le1024, length long, reasoning off (enabled:false), streaming off, tools off | max_tokens | not shown: evidence below the standard |

## What this cannot tell you

These results describe measured behaviour only: what was observed when the stated parameters were sent, as recorded in the supplied logs, in the stated window, for the listed model, request shape and check. They cannot tell whether a parameter was dropped by the aggregator or by the serving provider. "No violation observed" is not proof that none occurs: the miss ranges on every row give the chance that the flagging rule stays silent at a true violation rate of 10, 25 or 50 percent, assuming independent calls at a constant rate. Behaviour can change after the window. Nothing here is a statement about anyone's intent. Providers that are not named are anonymised to reduce public attribution; anonymisation does not prevent identification.

Provider A, Provider B: providers this report does not name. Letters are assigned per model: a letter under one model says nothing about the same letter under another.
