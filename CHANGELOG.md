# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- towncrier release notes start -->

## [0.1.1] - UNRELEASED

### Fixed

- An answer nested more than 500 levels deep is now always judged "content too deep" (unmeasurable) in JSON mode and JSON schema mode. Before, the verdict depended on the Python version and could come out as "not honoured".
- Result files and `check --json` output now write whole numbers (thresholds, counts) without a decimal point with every supported pydantic release, including the declared minimum, 2.7.


## [0.1.0] - 2026-12-09

No earlier version was published. The "Changed" and "Fixed" sections below describe differences from unreleased development builds.

### Added

- Offline core: `provcheck check` reads CSV and LiteLLM call logs and gives a verdict per model, endpoint, request shape and check (`reasoning_off`, `max_tokens`, `structured_output`) with an exact upper bound and miss ranges; `select` ranks endpoints per request shape from saved results; `report --public` builds a publishable report under a publication policy; `schema` prints the result schema.
- `provcheck probe MODEL` plans small test requests to the endpoints that serve one model on OpenRouter (`--dry-run`: one catalogue request, no paid call), and `provcheck watch MODEL... --state DIR` compares the catalogue, saved `check` and `probe` results (two time windows) and optionally one call per endpoint against a stored baseline, with exit codes made for cron and an example wrapper. Paid calls are refused in this version: a probe or a liveness call needs a proven upper bound on what one call can bill and a verified route identity, and neither is verified yet. Every paid path is built and tested offline under one hard cap on aggregator spend as reserved, with each charge settled only from the aggregator's generation record; `--allow-byok` and an explicit `--attribution on|off` are required. Results are written with schema 1.1.0, which adds the `probe` and `watch` result kinds; `select` ranks endpoints from probe results too and keeps their `public probe` label. See `docs/probe.md` and `docs/watch.md`.

### Changed

- Unknown reasoning encodings are recorded as `other:<12 hex digits of sha256>` at ingestion instead of one shared `other`, so different encodings are never pooled into one key; listed encodings (`enabled:true|false`, `exclude:true|false`, `effort:none|minimal|low|medium|high|xhigh|max`) are kept as written. In `report --public`, request shapes that look alike in public are withheld as "request shape not distinguishable in public" ("evidence below the standard" when anonymised) instead of pooled. Results are written with schema 1.1.0, which widens the public reasoning encoding to every listed value; `schema --schema-version 1.0.0` still prints the earlier schema, and 1.0.0 result files, kept for files written by pre-release builds, are still accepted by the reader.
- `reasoning_off`: a think tag in an answer counts as evidence only as reasoning-like structure (an answer that opens with a think block, or a closing tag alone on its line); any other tag outside code is unmeasurable ("think tag in answer, ambiguous"), never a violation. `check --no-think-tags` leaves think tags unjudged and labels the outcomes; `select` and `report` refuse to mix judged and unjudged results. Results now record `rules_version` 2, and `select` and `report` refuse results judged by an earlier rule version (written by pre-release builds): run `check` again on the logs.

### Fixed

- Public reports are stricter about what they publish. A named row prints an endpoint tag only when the policy lists that exact tag; a withheld endpoint of a named provider stays attributed to that provider without showing the tag. A `reasoning_off` call whose only evidence is the think-tag structure of its answer never counts against an endpoint in a public row, and a key whose violations all rest on such calls is withheld rather than published. A row needs most of the applicable calls of every run to be measurable, and request shapes that look alike in public are withheld rather than pooled. `report` exits 3 when a key it considered was withheld for lack of evidence and 1 when any considered key was flagged in some run, whether or not its row was published. A logged `literal_think_tags_requested` marks a call as not judged on think tags, and `select` and `report` refuse to mix judged and unjudged results. LiteLLM logs with `"stream": null` and streamed usage without provider-reported counts are read correctly.
