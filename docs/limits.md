# Limits

## Status

This is version 0.1.0. Nothing is stable: the command line, the Python API
(`provcheck.api`) and the thresholds may change.

`check`, `select`, `report` and `schema` work offline: they read logs and saved results you
already have and send no request to any model, aggregator or provider. Two commands talk to
OpenRouter's catalogue of endpoints and need `OPENROUTER_API_KEY`: `probe` and `watch`.

provcheck is an independent project. It is not affiliated with, endorsed by or sponsored by OpenRouter.

**Paid calls are off in this version: no command and no documented API function makes one.** `probe`
can make a dry run (a plan from one catalogue request, no paid call) but refuses a paid run,
and `watch --liveness` is refused, until the facts they depend on have been verified against
the live service. See [probe](probe.md) and [watch](watch.md).

A probe does not know whether a model's reasoning is mandatory. It records that as unknown;
the classifier excludes a call only when it is recorded as mandatory; and probe results alone
cannot establish that a model requires reasoning.

Two log formats are read: a documented CSV and LiteLLM's standard logging payload. The
LiteLLM mapping was written from LiteLLM's source code and has not yet been checked against a
log written by a running LiteLLM. See [Input formats](input-formats.md).

## What the results cannot tell you

Every public report carries this text. The same limits apply to `check` and `select`
results, which are not published:

> These results describe measured behaviour only: what was observed when the stated parameters were sent through the stated aggregator in the stated window, for the listed model, request shape and check. They cannot tell whether a parameter was dropped by the aggregator or by the serving provider. "No violation observed" is not proof that none occurs: the miss ranges on every row give the chance that the flagging rule stays silent at a true violation rate of 10, 25 or 50 percent, assuming independent calls at a constant rate. Behaviour can change after the window. Nothing here is a statement about anyone's intent. Providers that are not named are anonymised to reduce public attribution; anonymisation does not prevent identification.

When not every published call went through a known aggregator, the report says "as recorded
in the supplied logs" instead, in its first line and in this text.

Beyond that, the tool judges only what your log records: it cannot see a parameter the log
does not carry, and its results are only as accurate as the token counts that were reported.
The `upper` bound is a one-sided 95 % exact (Clopper-Pearson) bound, and the miss ranges
assume independent calls at a constant violation rate.
