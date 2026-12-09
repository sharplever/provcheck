# probe

`provcheck probe MODEL` looks up the endpoints that serve one model on OpenRouter and sends
a few small, neutral requests to each of them, with reasoning switched off, to see whether
the endpoint honours that setting, the response format and, with `builtin:capped-text`, the
token cap. The replies become ordinary call
records, so the same verdict rules as `check` apply (see [verdicts.md](verdicts.md)).

**Paid calls are off in this version.** Read the next section before you plan around `probe`.
Paid probes are off in 0.1, and no command and no documented API function makes a paid call. The runner
that sends paid calls refuses every call with the reason "this release makes no paid call", whatever
transport, budget or flags it is given.

## Why paid calls are off in 0.1

A probe call costs real money, and the tool promises a cap on aggregator spend as reserved. A cap is only
as good as the proof that one call cannot cost more than was reserved for it, and that the
call went where it was meant to go. In this version neither is proven:

- **No proven billable bound.** The amount to reserve for a call needs an upper bound on the
  input tokens the aggregator will bill for the request, which depends on the model's
  tokenizer and on how the aggregator frames the messages. No such bound has been verified
  for any tokenizer yet.
- **No proven route identity.** To say which endpoint served a call, the tool compares the
  generation record with the catalogue, and it relies on how a routing slug, the price ceiling
  sent with the call and the record's provider and tier names are written. None of that has
  been verified against the live service yet.

The facts that must be checked are listed one by one as `# VERIFY:` rows in
`src/provcheck/net/verify.py`; the paid path stays closed until the rows it needs (V2, V3, V11,
V12, V14, V15 and V16) are verified, and a later release opens it. Every part of it is already
implemented and tested offline, against scripted replies. The shipped build simply carries no
verified prerequisites, so `provcheck probe` without `--dry-run`, and `provcheck watch
--liveness`, are refused before any paid call is made (the catalogue is read first).

What you can do now is `--dry-run`: it makes one catalogue request (it needs
`OPENROUTER_API_KEY`), sends no paid call, needs no cap, and prints the plan. With the
shipped build the reservation of each endpoint reads "not computable", for the first reason
above:

<!-- dry-run:begin -->
```text
provcheck probe: model labx/alpha-70b; shape builtin:short-text; arms default; 8 calls per endpoint; 16 planned; 0 sent
dry run: no paid call made
public probe: special-casing possible
completion: complete
spend: cap none; confirmed 0; reserved 0; unresolved 0; byok subtotal 0 (aggregator spend as reserved)
planned endpoints:
  acme/fp8  provider acme  quantization fp8  tier none  completion $4.00/M  reservation per call not computable  [paid call refused: billable bound not proven for this tokenizer]
  bravo/bf16  provider bravo  quantization bf16  tier none  completion $4.00/M  reservation per call not computable  [paid call refused: billable bound not proven for this tokenizer]
```
<!-- dry-run:end -->

The names in this and the other examples are invented. The text is cut at 120 characters per
catalogue value and printed as ASCII.

## The plan

```text
provcheck probe MODEL [--dry-run | --cap USD --allow-byok] [--shape FILE|builtin:NAME]
                [--calls N] [--endpoints TAG[,TAG]] [--arms A[,A]]
                [--attribution on|off] [--policy FILE] [--json PATH|-]
```

- `MODEL` is `author/slug`. The plan has one endpoint per tag in the model's catalogue,
  unless `--endpoints` names some.
- `--calls N` calls per endpoint and arm (1 to 200, default 8), in one shuffled order.
- Calls are not streamed. Each is pinned to one endpoint with fallbacks off, carries the
  shape's `max_tokens`, switches reasoning off, and asks for the shape's response format.
- A short random reference is added to each prompt, so no two calls have the same text.
- A call is counted as measured on a given endpoint only when the generation record the
  aggregator keeps for it confirms the provider, the tier, the model and that it was not
  served on a key of your own. Otherwise it is recorded as `unmeasurable`, never as honoured.

### Arms

An arm is one way of sending the same request.

- `default`: the request as above.
- `require-parameters`: the same request, also telling the aggregator to refuse any route that
  does not support every parameter sent. An endpoint that then has no route is listed as
  "no usable route under the requested constraints". The tool draws no conclusion about why;
  it reports only that no route was found.

### Endpoints that are skipped

An endpoint is skipped, with its reason printed, when it is under `do-not-probe` in your
policy; is not in the catalogue; cannot be told apart from its siblings (a tag that routes to
several endpoints, or two endpoints that could be the same provider and tier); has pricing
the tool cannot bound (see below); or, in a paid run, when one call's reservation alone
exceeds the cap. Naming a skipped endpoint with `--endpoints` makes the exit code 3. In a
paid run, an endpoint skipped for any reason but your own `do-not-probe` policy also makes
it 3 (unless a flag makes it 1): the model was not fully probed. Name the endpoints you want
with `--endpoints` to scope the question. A dry run lists its skips without raising the code.

## Request shapes

`--shape builtin:short-text` (the default), `builtin:short-json` (JSON mode),
`builtin:long-text` and `builtin:capped-text` ship with the tool: ten neutral tasks each, such
as a two-sentence summary or a unit conversion.

**Only `builtin:capped-text` measures the token cap.** It asks the long-text tasks (about 400
words each) under `max_tokens` 64, so every answer must reach the cap, and "honoured" means
the endpoint stopped there. The other built-ins ask for far less than their cap (256, or 2048
for about 400 words): their `max_tokens` row only says the output stayed under the cap, which
these tasks never approach, so an endpoint that ignores the setting looks the same there. They
test reasoning-off and the response format.

The probe does not know whether a model's reasoning is mandatory (a model that cannot switch
it off), and it records that setting as `unknown` for every call, because it has no way to ask
the model. The classifier excludes a call only when it is recorded as mandatory, so a probe
result alone cannot establish that a model requires reasoning. A flag that every endpoint of a
model shares is therefore not proof of a model property: it can come from the model or from
every endpoint alike, and the probe cannot tell which. Only a log or an operator that records
the setting as mandatory changes the classification. That a given model has mandatory
reasoning is not a documented fact in this tool.

These probes are public: anyone can read them, and an endpoint could
treat them differently. Every probe result carries the label
`public probe: special-casing possible` for that reason, and it is carried into `select`.

`--shape FILE` loads a JSON file of your own: `response_format` (`none`, `json_mode` or
`json_schema`, with `schema`), `max_tokens`, `expected_length`, `reasoning_encoding`
(`enabled:false` or `effort:none`), an optional `system` text, and a list of `tasks`. **The
text of a custom shape is sent to the aggregator and on to the serving provider**, as the text
of any request would be; do not put anything in it that you would not send. The result is
labelled `custom probe`, its shape is named `custom`, and neither the path nor the text is
repeated in the result.

## Money

A paid run needs `--cap USD`, `--allow-byok` and a choice of `--attribution`. The cap is a
plain decimal above 0, with at most 6 decimal places, and at most 10000.

**The cap is a cap on aggregator spend as reserved.** Before each call the tool reserves the
most that call could cost and refuses the call if what is already charged plus everything
still reserved plus this reservation would pass the cap. Money is `Decimal` in every
computation, and every bound is rounded up; the `max_price` ceilings sent with a call go out as
JSON numbers written from those decimal digits. The reservation, not that wire value, is what
gates spend.

The reservation is computed from the price ceilings that are sent with the call (`max_price`),
not from the catalogue's price alone:

```text
reservation = input_bound x prompt_ceiling / 1,000,000
            + max_completion_tokens x completion_ceiling / 1,000,000
            + request_ceiling
```

`prompt_ceiling` and `completion_ceiling` are the catalogue prices per token times 1,000,000,
rounded up to 6 decimal places; `request_ceiling` is the per-request price. `input_bound` is
the UTF-8 byte count of every role and content plus the schema as it is written on the wire,
plus a verified framing allowance for the tokenizer. Worked example, with an invented
allowance of 64 tokens per request and 16 per message:

<!-- reservation:begin -->
```text
messages                  2 (roles and contents: 1000 bytes)
framing allowance         64 per request, 16 per message
input_bound               1096 tokens
prompt price              0.000001 USD per token
completion price          0.000004 USD per token
request price             0 USD per call
max_completion_tokens     8192
prompt ceiling            1 USD per million tokens
completion ceiling        4 USD per million tokens
reservation               0.033864 USD
```
<!-- reservation:end -->

`max_completion_tokens` is the endpoint's catalogue field, not the shape's `max_tokens`.

That is `1096 x 1 / 1,000,000 = 0.001096`, plus `8192 x 4 / 1,000,000 = 0.032768`, plus 0.

An endpoint whose bill the tool cannot prove bounded is never probed, however cheap it looks:
a price for cache reads or writes or for internal reasoning (nothing caps those at routing
time), any price override, a price key the tool does not know, a price that does not parse, a
price above the ceiling the tool accepts, or a catalogue entry with no `max_completion_tokens`.

After each call the tool looks up the generation record (up to three tries, a second or two
apart). Only a verified `total_cost` in that record settles the reservation; the cost figure in
the chat reply never does. If the record is late, missing, malformed or disagrees with the
call, the reservation stays open ("unresolved"), the run ends `partial`, and that money is
still counted against the cap. A valid charge above its reservation is booked and stops the
run, as does a charge above the cap; a figure that is not a valid amount (more than 12 decimal
places, or infinite) is never booked: it stops the run and its reservation stays unresolved. A
429 stops the run, on the chat request or on the generation lookup. A 401 or 402 on the first
request of the command is a refusal (exit 2, nothing else was sent); after that, on a request
or a lookup, it stops the run and the result shows what was spent and reserved.

An interrupt (Ctrl-C or SIGTERM) before the first request was sent is a refusal (exit 2). Once
a request is out, the run stops, the call in flight stays unresolved, and the result is
written as `stopped (interrupted)`, its exit code by the usual precedence.

### `--allow-byok`

An aggregator account can have provider keys of its own attached (bring your own key, BYOK),
and a call can be served on one. The tool cannot switch that off for a request. A call served on your key is billed by
that provider to you, outside the aggregator and outside this cap; the aggregator's own fee
for it is an aggregator charge, and it counts against the cap like any other (the spend block
shows it as `byok_subtotal`, for reading only). `--allow-byok` says you understand this, and
every paid run needs it. Such a call is never counted as evidence for the endpoint.

## Attribution headers

With `--attribution on` the tool sends two headers with each request, so the aggregator can
tell this tool's traffic from others:

<!-- attribution:begin -->
```text
HTTP-Referer: https://github.com/sharplever/provcheck
X-OpenRouter-Title: provcheck
```
<!-- attribution:end -->

With `--attribution off` it sends neither. A paid run must say which: on an interactive
terminal it asks once, anywhere else it is refused. Without them, the only identity the
requests carry is the HTTP library's default `User-Agent`. The key goes only to
`https://openrouter.ai/api/v1`, is never printed or saved, and proxy variables, `.netrc` and
TLS variables (`SSL_CERT_FILE`, `SSL_CERT_DIR`) are not read. Cookies are neither kept nor
sent, and a reply that repeats the key is discarded as a failed request.

## Policy and names

`--policy FILE` is the same TOML file `report` reads. A provider under `do-not-probe` is
skipped. The match is on the catalogue's provider name, written as the catalogue writes it
(for example `Acme Cloud`, compared case-insensitively and whole), and on the tag's prefix
(`acme` in `acme/fp8`). A catalogue display name is therefore not the same as your policy key:
if the catalogue says `Acme Cloud` and your entry is `acme`, list `Acme Cloud` among its
`aliases`, or the provider is not recognised. See `examples/policy.toml`.

## Reading the result

The text output has the plan, the completion (`complete`, `partial` or `stopped`, with the
reason), the spend and one line per key, as `check` prints them. `--json PATH` saves the result
envelope (schema 1.1.0), which is private like a `check` result: it holds call ids that can be
linked to your account. `select` reads probe results next to `check` results and keeps the
probe label. `examples/probe.json` is a paid run from scripted replies
and `examples/probe-dry-run.json` a dry run; the paid one needed
verified prerequisites to be produced, which no installed command has.

`report` reads `check` results only, so a probe result cannot be published in this version. The
rule that a `reasoning_off` call whose only evidence is the think tags in its answer never
counts against an endpoint in a public row lives there; see
[In the public report](verdicts.md#in-the-public-report).

Exit codes: 2 when the command refused or failed, then 1 when a key is flagged, then 3 when
nothing is flagged but the evidence is incomplete (too few measured calls, an endpoint named
with `--endpoints` that was skipped, in a paid run an endpoint skipped for any reason but your
`do-not-probe` policy, an endpoint with no route, nothing planned, or a stopped or partial
run), else 0. A dry run exits 0 when something was planned and no named endpoint
was skipped, else 3.
