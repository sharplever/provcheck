"""Command line: `provcheck [--version] COMMAND ...`.

- `check LOG... [--format csv|litellm] [--no-think-tags] [--json PATH|-]`
- `probe MODEL [--cap USD] [--dry-run] [--shape FILE|builtin:NAME] [--calls N]
  [--endpoints TAG[,TAG]] [--arms A[,A]] [--attribution on|off] [--allow-byok] [--policy FILE]
  [--json PATH|-]`
- `select RESULTS... --need N[,N] [--top K] [--merge] [--ignore-other-flags] [--json PATH|-]`
- `report RESULTS... --public --policy FILE [--format md|json] [--out PATH|-] [--json PATH|-]`
- `watch MODEL... --state DIR [--results RESULT...] [--window-days N] [--liveness --cap USD
  --attribution on|off --allow-byok] [--policy FILE] [--reset-baseline] [--json PATH|-]`
- `schema [--schema-version V]`

stdout carries only the selected output; diagnostics go to stderr. No message repeats a value
read from a log, a file path or an argument: any of them can carry identity.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import random
import re
import signal
import statistics
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, NoReturn

from provcheck import __version__, api
from provcheck.adapters import FORMATS
from provcheck.checks import CHECKS
from provcheck.checks.reasoning_off import COUNTS_ONLY, THINK_TAGS_NOT_JUDGED
from provcheck.core.aggregate import CallEvidence, KeyResult
from provcheck.core.model import CallClass
from provcheck.envelope import (
    INSUFFICIENT,
    MIXED_BASIS,
    SCHEMA_VERSION,
    CheckEnvelope,
    Envelope,
    ProbeEnvelope,
    Rank,
    SelectEnvelope,
    ShapeGroup,
    WatchEnvelope,
    WindowStat,
    bundled_schema,
    think_tags_basis,
)
from provcheck.errors import InputError, RefusedError, ToolError
from provcheck.exitcodes import OK, REFUSED, exit_code
from provcheck.io import write_atomic
from provcheck.money import SHIPPED_PREREQUISITES, PaidPrerequisites
from provcheck.net.attribution import ATTRIBUTION_HEADERS
from provcheck.probe.plan import ARMS, NOT_COMPUTABLE, printable
from provcheck.probe.run import NO_ROUTE
from provcheck.probe.shapes import BUILTIN_PREFIX
from provcheck.report import FORMATS as FORMATS_REPORT
from provcheck.report import render as render_report
from provcheck.select import per_million
from provcheck.text import ascii_only as _ascii
from provcheck.text import cell as _cell
from provcheck.verdict import verdict_words
from provcheck.watch.diff import printable as printable_value
from provcheck.watch.run import WatchInterrupted, WatchRun
from provcheck.watch.state import StateDir


class _UsageError(Exception):
    """A usage error; `detail` and `prog` come from the parser's own definitions, never from
    what the user typed."""

    def __init__(self, detail: str = "", prog: str = "provcheck") -> None:
        super().__init__(detail)
        self.detail = detail
        self.prog = prog

    def text(self) -> str:
        lead = f"invalid arguments: {self.detail}" if self.detail else "invalid arguments"
        return f"{lead}; see {self.prog} --help"


# What argparse names as missing: our own option strings and metavars, never user input.
_REQUIRED = "the following arguments are required: "
_NAME = re.compile(r"--[a-z][a-z0-9-]*|[A-Z][A-Z0-9_]*")


class _StdoutError(Exception):
    """Writing or flushing stdout failed (a full device, a closed pipe)."""


def _emit(text: str) -> None:
    """Write the selected output and flush it here, inside the guarded path: a failure is
    exit 2, never left for the interpreter's own flush at shutdown (exit 120)."""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError:
        raise _StdoutError from None


def _discard_stdout() -> None:
    """Point stdout at the null device, so the buffered rest cannot fail again at exit."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass  # no real file descriptor (an in-process capture): nothing left to fail


def _stdin_isatty() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (OSError, ValueError, AttributeError):
        return False


def _ask_stderr(prompt: str) -> str:
    """One answer from the terminal; the question goes to stderr, never to stdout."""
    sys.stderr.write(prompt)
    sys.stderr.flush()
    return sys.stdin.readline()


@dataclass
class ProbeSeams:
    """What `probe` takes from its surroundings; tests replace `_SEAMS`."""

    prereq: PaidPrerequisites = SHIPPED_PREREQUISITES
    now: Callable[[], datetime] | None = None
    today: Callable[[], date] | None = None
    rng: random.Random | None = None
    sleep: Callable[[float], None] | None = None
    isatty: Callable[[], bool] = _stdin_isatty
    ask: Callable[[str], str] = _ask_stderr


_SEAMS = ProbeSeams()
CENT = Decimal("0.01")
ATTRIBUTION_QUESTION = (
    "Send the attribution headers ("
    + ", ".join(ATTRIBUTION_HEADERS)
    + ") with each paid call? [y/N] "
)
ATTRIBUTION_REQUIRED = "pass --attribution on or off (asked only on an interactive terminal)"


DESCRIPTION = (
    "Check whether LLM provider endpoints honour the request parameters you send them "
    "(reasoning off, max_tokens, JSON output), offline, from your call logs."
)
_EXIT_CODES = (
    "Exit codes: 0 nothing flagged and the evidence is complete; 1 something is flagged;\n"
    "3 nothing flagged but the evidence is incomplete; 2 the input or the arguments were\n"
    "refused, or the command failed."
)


def _epilog(example: str, *more: str) -> str:
    """The help footer every command a model would run first carries: one offline example,
    the exit codes, and where the machine-readable output is."""
    lines = [
        "Example (offline, makes no request; `examples/` is in the repository,\n"
        "not in the installed package):",
        f"  {example}",
        "",
        _EXIT_CODES,
        "Machine-readable output: --json PATH|- on check, probe, select, report and watch;\n"
        "the schema of that output is printed by `provcheck schema`.",
        *more,
    ]
    return "\n".join(lines)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse's own message can quote a bad value, so it is never passed on. Only what it
        # names from our own definitions is kept: a missing option or positional, or a command
        # that is not one of ours.
        detail = ""
        if message.startswith(_REQUIRED):
            names = [n.strip() for n in message[len(_REQUIRED) :].split(",")]
            if all(_NAME.fullmatch(n) for n in names):
                detail = "; ".join(
                    f"missing {n}" if n.startswith("--") else f"no {n} given" for n in names
                )
        elif self.prog == "provcheck" and "invalid choice" in message:
            detail = "unknown command"
        if self.prog == "provcheck" and detail == "no COMMAND given":
            detail = "no command given"
        raise _UsageError(detail, self.prog)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="provcheck",
        description=DESCRIPTION,
        epilog=_epilog(
            "provcheck check examples/logs/quickstart.csv",
            "Help for one command: provcheck COMMAND --help.",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"provcheck {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    check = commands.add_parser(
        "check",
        help="judge logged calls offline",
        description="Read call logs offline and give a verdict per model, endpoint, shape "
        "and check.",
        epilog=_epilog("provcheck check examples/logs/quickstart.csv --json check.json"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    check.add_argument("logs", nargs="+", metavar="LOG", help="a call log (CSV or LiteLLM JSONL)")
    check.add_argument(
        "--format", choices=FORMATS, default=None, help="log format (default: detect)"
    )
    check.add_argument(
        "--no-think-tags",
        dest="think_tags",
        action="store_false",
        help="do not judge think tags in answers (for prompts that ask for them); the "
        "reasoning field and the token counts are still judged, and select and report refuse "
        "to pool these results with judged ones",
    )
    check.add_argument(
        "--json",
        metavar="PATH|-",
        default=None,
        help="write the result envelope to PATH, or to stdout instead of the text with -",
    )
    check.set_defaults(run=_run_check)

    probe = commands.add_parser(
        "probe",
        help="plan or run capped probe calls against one model's endpoints",
        description="Probe one model's endpoints with neutral calls under a cap on "
        "aggregator spend as reserved; --dry-run prints the plan and makes no paid call. Paid "
        "calls stay refused in this version until their prerequisites are verified.",
        allow_abbrev=False,
    )
    probe.add_argument("model", metavar="MODEL", help="model id, author/slug")
    probe.add_argument(
        "--cap",
        metavar="USD",
        default=None,
        help="cap on aggregator spend as reserved, USD (paid run)",
    )
    probe.add_argument(
        "--dry-run", action="store_true", help="print the plan only: no paid call, no cap"
    )
    probe.add_argument(
        "--shape",
        metavar="FILE|builtin:NAME",
        default=None,
        help="request shape (default: builtin:short-text); a custom file is sent upstream",
    )
    probe.add_argument(
        "--calls", type=int, default=8, metavar="N", help="calls per endpoint and arm"
    )
    probe.add_argument(
        "--endpoints",
        metavar="TAG[,TAG]",
        default=None,
        help="probe these endpoint tags only (default: every catalogue endpoint)",
    )
    probe.add_argument(
        "--arms",
        metavar="A[,A]",
        default="default",
        help=f"arms: {', '.join(ARMS)} (default: default)",
    )
    probe.add_argument(
        "--attribution",
        choices=("on", "off"),
        default=None,
        help="send the attribution headers (asked on an interactive terminal if not given; "
        "never asked with --dry-run)",
    )
    probe.add_argument(
        "--allow-byok",
        action="store_true",
        help="I understand calls may be served on my own provider key; "
        "the provider's bill is outside the cap",
    )
    probe.add_argument(
        "--policy", metavar="FILE", default=None, help="skip do-not-probe providers (TOML)"
    )
    probe.add_argument(
        "--json",
        metavar="PATH|-",
        default=None,
        help="write the result envelope to PATH, or to stdout instead of the text with -",
    )
    probe.set_defaults(run=_run_probe)

    select = commands.add_parser(
        "select",
        help="rank endpoints per request shape on saved check and probe results",
        description="Rank endpoints per request shape for the needed checks, from saved "
        "check and probe results (--json output of `provcheck check` or `provcheck probe`).",
        epilog=_epilog(
            "provcheck select check.json --need reasoning-off,max-tokens",
            "select never exits 1: by default a flagged endpoint is listed under excluded.",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    select.add_argument(
        "results", nargs="+", metavar="RESULT", help="a saved check or probe result"
    )
    select.add_argument(
        "--need",
        action="append",
        required=True,
        metavar="N[,N]",
        help="needed checks: reasoning-off, max-tokens, json (comma-separated or repeated)",
    )
    select.add_argument(
        "--top", type=int, default=None, metavar="K", help="ranked endpoints per shape group"
    )
    select.add_argument(
        "--merge",
        action="store_true",
        help="pool results that share call ids, each call id counted once",
    )
    select.add_argument(
        "--ignore-other-flags",
        action="store_true",
        help="do not exclude an endpoint for flags outside the needed checks of a shape",
    )
    select.add_argument(
        "--json",
        metavar="PATH|-",
        default=None,
        help="write the result envelope to PATH, or to stdout instead of the text with -",
    )
    select.set_defaults(run=_run_select)

    rep = commands.add_parser(
        "report",
        help="turn saved check results into a publishable report",
        description="Build the public report from saved check results under a publication "
        "policy. This is the only output meant to be published.",
        epilog=_epilog(
            "provcheck report run-1.json run-2.json --public --policy examples/policy.toml "
            "--out report.md",
            "run-1.json and run-2.json are the --json files of two independent check runs:\n"
            "a row needs two independent runs (see docs/index.md).\n"
            "examples/policy.toml is the sample policy in the repository; a policy is refused\n"
            "once its reviewed_on date is more than 90 days old.",
            "The --json file of check or probe is private; only this report is meant to be "
            "published.",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    rep.add_argument("results", nargs="+", metavar="RESULT", help="a saved check result")
    rep.add_argument("--public", action="store_true", help="required: the report is the public one")
    rep.add_argument("--policy", required=True, metavar="FILE", help="publication policy (TOML)")
    rep.add_argument(
        "--format", choices=FORMATS_REPORT, default="md", help="rendered format (default: md)"
    )
    rep.add_argument(
        "--out",
        metavar="PATH|-",
        default=None,
        help="write the rendered report to PATH, or to stdout with - (the default)",
    )
    rep.add_argument(
        "--json",
        metavar="PATH|-",
        default=None,
        help="write the report envelope to PATH, or to stdout instead of the rendered report",
    )
    rep.set_defaults(run=_run_report)

    watch = commands.add_parser(
        "watch",
        help="compare catalogues, saved results and liveness against a baseline (for cron)",
        description="One non-interactive comparison against the baseline in the state "
        "directory: catalogue changes, a windowed behavioural diff over saved check and probe "
        "results, and optionally one capped call per endpoint. The baseline advances only "
        "after the report is written. Exit 1: a change; 2: could not run (nothing changed); "
        "3: incomplete evidence or an unusable endpoint. Paid liveness calls stay refused in "
        "this version until their prerequisites are verified.",
        allow_abbrev=False,
    )
    watch.add_argument("models", nargs="+", metavar="MODEL", help="model id, author/slug")
    watch.add_argument("--state", required=True, metavar="DIR", help="the baseline directory")
    watch.add_argument(
        "--results", nargs="+", default=None, metavar="RESULT", help="saved check or probe results"
    )
    watch.add_argument(
        "--window-days",
        type=int,
        default=7,
        metavar="N",
        help="behaviour windows: the last N days against the N days before (default: 7)",
    )
    watch.add_argument(
        "--liveness", action="store_true", help="one capped call per watched endpoint"
    )
    watch.add_argument(
        "--cap",
        metavar="USD",
        default=None,
        help="cap on aggregator spend as reserved, USD (with --liveness)",
    )
    watch.add_argument(
        "--attribution",
        choices=("on", "off"),
        default=None,
        help="send the attribution headers with liveness calls (required with --liveness)",
    )
    watch.add_argument(
        "--allow-byok",
        action="store_true",
        help="I understand calls may be served on my own provider key; "
        "the provider's bill is outside the cap",
    )
    watch.add_argument(
        "--policy", metavar="FILE", default=None, help="skip do-not-probe providers (TOML)"
    )
    watch.add_argument(
        "--reset-baseline",
        action="store_true",
        help="start a new baseline for another model set or an older state version",
    )
    watch.add_argument(
        "--json",
        metavar="PATH|-",
        default=None,
        help="write the result envelope to PATH, or to stdout instead of the text with -",
    )
    watch.set_defaults(run=_run_watch)

    schema = commands.add_parser(
        "schema",
        help="print the JSON Schema of the result envelope",
        description="Print the bundled JSON Schema of the result envelope (check, probe, "
        "select, report and watch output).",
        epilog=_epilog(
            "provcheck schema > envelope.json",
            "schema exits 0, or 2 on a bad argument.",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    schema.add_argument(
        "--schema-version",
        default=SCHEMA_VERSION,
        metavar="V",
        help=f"schema version (default: {SCHEMA_VERSION})",
    )
    schema.set_defaults(run=_run_schema)
    return parser


# --- text output --------------------------------------------------------------------------


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _row(key: KeyResult) -> str:
    miss = [
        f"miss@{int(float(rate) * 100)}% {lo:.2f}-{hi:.2f}" for rate, (lo, hi) in key.miss.items()
    ]
    cells = [
        _catalogue_text(key.model),
        _catalogue_text(key.endpoint_key),
        "pooled" if key.is_pooled else str(key.shape_hash),
        key.check,
        verdict_words(key.verdict, key.k_not),
        f"k/n {key.k_not}/{key.n_measurable}",
        f"measurable {key.n_measurable}/{key.n_applicable}",
        f"upper {_ratio(key.upper)}",
        *miss,
        f"days {key.first_day.isoformat()}..{key.last_day.isoformat()}",
    ]
    if key.is_pooled:
        noun = "shape" if key.n_shapes == 1 else "shapes"
        cells.append(f"[pooled across {key.n_shapes} {noun}; for reading only]")
    if key.reason is not None:
        cells.append(f"({key.reason})")
    return "  ".join(cells)


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{name} {n}" for name, n in sorted(counter.items())) or "none"


def _share_line(check: str, calls: Sequence[CallEvidence]) -> str:
    outs = [c.outcomes[check] for c in calls]
    excluded = Counter(o.reason for o in outs if o.cls is CallClass.excluded)
    unmeasurable = Counter(o.reason for o in outs if o.cls is CallClass.unmeasurable)
    applicable = len(outs) - sum(excluded.values())
    measurable = applicable - sum(unmeasurable.values())
    line = f"  {check}: {measurable}/{applicable} measurable"
    if applicable:
        line += f" ({measurable / applicable:.0%})"
    counts_only = sum(o.label == COUNTS_ONLY for o in outs)
    if counts_only:
        line += f"; counts only (content not captured) {counts_only}"
    if check == "reasoning_off":
        # The basis, not the label: an opted-out call can carry another label.
        not_judged = sum(think_tags_basis(c) == "off" for c in calls)
        if not_judged:
            line += f"; {THINK_TAGS_NOT_JUDGED} {not_judged}"
    if unmeasurable:
        line += f"; not measurable: {_counts(unmeasurable)}"
    if excluded:
        line += f"; not applicable: {_counts(excluded)}"
    return line


def _median(values: Iterable[float | int | None]) -> float | None:
    present = [v for v in values if v is not None]
    return float(statistics.median(present)) if present else None


MIXED_BASIS_LINE = (
    "think tags: judged for some calls and not for others (literal_think_tags_requested on "
    "some rows); select and report refuse this result until the log is split"
)


def render_check(env: CheckEnvelope) -> str:
    calls, keys = env.payload.calls, env.payload.keys
    per_shape = [k for k in keys if not k.is_pooled]
    flagged = sum(k.verdict.value == "flagged" for k in per_shape)
    pooled_flagged = sum(k.verdict.value == "flagged" for k in keys if k.is_pooled)
    summary = (
        f"provcheck check: {len(calls)} calls, {len(per_shape)} per-shape keys, "
        f"{flagged} flagged per-shape keys"
    )
    if pooled_flagged:
        summary += f" (pooled rows flagged: {pooled_flagged}, for reading only)"
    lines = [summary]
    if env.run.args.get("think_tags") == MIXED_BASIS:
        lines.append(MIXED_BASIS_LINE)
    if calls and not any(k.n_applicable for k in per_shape):
        lines.append("no applicable calls")
    elif not any(k.n_measurable for k in per_shape):
        lines.append("no measurable calls")
    lines += [_row(k) for k in keys]
    lines.append("measurable share (measurable / applicable calls), and the reasons for the rest:")
    lines += [_share_line(check, calls) for check in CHECKS]
    lines.append(f"answers: {_counts(Counter(c.answers for c in calls))}")
    latency = _median(c.info.latency_ms for c in calls)
    lines.append(
        "informational, no verdict: "
        f"reasoning share median {_ratio(_median(c.info.reasoning_share for c in calls))}; "
        f"usage ratio median {_ratio(_median(c.info.usage_ratio for c in calls))}; "
        f"latency median {'n/a' if latency is None else f'{latency:.0f} ms'}"
    )
    return _ascii("\n".join(lines) + "\n")


def _rank_row(rank: Rank, place: str) -> str:
    upper = "n/a" if rank.worst_upper is None else f"{rank.worst_upper:.2f}"
    cells = [f"    {place}{_catalogue_text(rank.endpoint_key)}", f"worst upper {upper}"]
    if rank.price is not None:
        cells.append(f"price ${rank.price:.2f}/M")
    for need, v in rank.per_need.items():
        counts = rank.counts.get(need)
        if counts is None:
            cells.append(f"{need}: {verdict_words(v, 0)}")
            continue
        cells.append(
            f"{need}: {verdict_words(v, counts.k)} ({counts.k}/{counts.n}, "
            f"{counts.n} of {counts.n_applicable} applicable measurable)"
        )
    if rank.flags_elsewhere:
        flags = "; ".join(_cell(flag) for flag in rank.flags_elsewhere)  # hashes come from a file
        cells.append(f"[flagged elsewhere: {flags}]")
    return "  ".join(cells)


def _reason(rank: Rank, ignore_other_flags: bool) -> str:
    flagged = [c for c, v in rank.per_need.items() if v.value == "flagged"]
    if flagged:
        return f"(flagged on a needed check: {', '.join(flagged)})"
    if rank.flags_elsewhere and not ignore_other_flags:
        return "(flagged elsewhere)"
    if rank.not_rankable is not None:
        return f"(not rankable: {_cell(rank.not_rankable)})"
    short = [c for c, v in rank.per_need.items() if v.value == "insufficient_evidence"]
    if short:
        return f"(insufficient evidence for: {', '.join(short)})"
    return "(one violation observed, not flagged)"


def _section(
    title: str, ranks: Sequence[Rank], *, numbered: bool, reason: bool, ignore: bool
) -> list[str]:
    lines = [f"  {title}:"]
    if not ranks:
        return [*lines, "    none"]
    for i, rank in enumerate(ranks, start=1):
        row = _rank_row(rank, f"{i}. " if numbered else "")
        lines.append(f"{row}  {_reason(rank, ignore)}" if reason else row)
    return lines


def _group_lines(group: ShapeGroup, ignore: bool) -> list[str]:
    return [
        f"shape {_cell(group.shape_hash)}:",
        *_section("ranked", group.ranked, numbered=True, reason=False, ignore=ignore),
        *_section(
            "below (one violation observed, not flagged)",
            group.below,
            numbered=False,
            reason=False,
            ignore=ignore,
        ),
        *_section(
            "insufficient (never ranked)",
            group.insufficient,
            numbered=False,
            reason=True,
            ignore=ignore,
        ),
        *_section("excluded", group.excluded, numbered=False, reason=True, ignore=ignore),
    ]


THINK_TAGS_OFF_LINE = (
    "think tags were not judged in these results (literal tags requested or "
    "--no-think-tags); the reasoning field and the token counts were"
)


def render_select(env: SelectEnvelope) -> str:
    args, payload = env.run.args, env.payload
    model = "none" if payload.model is None else _cell(payload.model)
    lines = [
        f"provcheck select: model {model}; needs {args.get('need', '')}; "
        f"{len(payload.groups)} shape groups"
    ]
    if args.get("merge") == "true":
        lines.append("merged: overlapping results pooled, each call id counted once")
    if args.get("ignore_other_flags") == "true":
        lines.append("flags outside the needed checks do not exclude (--ignore-other-flags)")
    lines.append(payload.meaning.replace("\u2014", "--"))
    if args.get("think_tags") == "off":
        lines.append(THINK_TAGS_OFF_LINE)
    lines += [f"inputs include a {_cell(label)} result" for label in payload.labels]
    ignore = args.get("ignore_other_flags") == "true"
    for group in payload.groups:
        lines += _group_lines(group, ignore)
    if not any(group.ranked for group in payload.groups):
        lines.append("no endpoint is eligible in any shape group")
    return _ascii("\n".join(lines) + "\n")


def _catalogue_text(value: str | None) -> str:
    """A catalogue string for the terminal: control characters escaped, ASCII, 120 at most."""
    return "none" if value is None else printable(_cell(value))


def _spend_line(spend: dict[str, object] | None) -> str:
    if spend is None:
        return "spend: not recorded"
    cap = spend.get("cap")
    parts = [
        f"cap {'none' if cap == 'none' else f'{cap} USD'}",
        *(f"{name} {spend.get(name)}" for name in ("confirmed", "reserved", "unresolved")),
        f"byok subtotal {spend.get('byok_subtotal')}",
    ]
    return _cell(f"spend: {'; '.join(parts)} ({spend.get('scope')})")


def render_probe(env: ProbeEnvelope) -> str:
    payload, plan = env.payload, env.payload.plan
    ref = env.catalogue_snapshot_ref or {}
    model = ref.get("model")
    lines = [
        f"provcheck probe: model {_cell(model) if isinstance(model, str) else 'none'}; "
        f"shape {_cell(plan.shape)}; arms {_cell(','.join(plan.arms))}; "
        f"{plan.calls_per_endpoint} calls per endpoint; {plan.planned} planned; "
        f"{plan.posts} sent"
    ]
    if env.run.args.get("dry_run") == "yes":
        lines.append("dry run: no paid call made")
    lines.append(_cell(payload.label))
    reason = env.completion.reason
    lines.append(
        f"completion: {env.completion.status.value}" + (f" ({_cell(reason)})" if reason else "")
    )
    lines.append(_spend_line(env.run.spend))
    facts = {f.tag: f for f in payload.endpoints}
    lines.append("planned endpoints:" if plan.reservation_per_call else "planned endpoints: none")
    for tag, amount in plan.reservation_per_call.items():
        fact = facts.get(tag)
        price = None if fact is None else per_million(fact.price_completion)
        cells = [
            f"  {_catalogue_text(tag)}",
            f"provider {_catalogue_text(fact.provider_name if fact else None)}",
            f"quantization {_catalogue_text(fact.quantization if fact else None)}",
            f"tier {_catalogue_text(fact.service_tier if fact else None)}",
            "completion " + ("unknown" if price is None else f"${price.quantize(CENT)}/M"),
            "reservation per call "
            + ("not computable" if amount == NOT_COMPUTABLE else _cell(amount)),
        ]
        refused = plan.paid_refused.get(tag)
        if refused is not None:
            cells.append(f"[paid call refused: {_cell(refused)}]")
        lines.append("  ".join(cells))
    if plan.skipped:
        lines.append("skipped:")
    for row in plan.skipped:
        named = "  [named with --endpoints]" if row.requested else ""
        lines.append(f"  {_catalogue_text(row.tag)}  {_catalogue_text(row.reason)}{named}")
    if plan.no_route:
        lines.append(f"{NO_ROUTE}: {', '.join(_catalogue_text(t) for t in plan.no_route)}")
    if payload.calls:
        lines += [_row(k) for k in payload.keys]
        lines.append(
            "measurable share (measurable / applicable calls), and the reasons for the rest:"
        )
        lines += [_share_line(check, payload.calls) for check in CHECKS]
    return _ascii("\n".join(lines) + "\n")


def _value(value: str | None) -> str:
    """A stored catalogue value: control characters escaped, ASCII, 120 at most."""
    return printable_value(None if value is None else _cell(value))


def _window(window: WindowStat | None) -> str:
    if window is None:
        return "no applicable call"
    return (
        f"{verdict_words(window.verdict, window.k)} {window.k}/{window.n} "
        f"({window.n} of {window.n_applicable} applicable measurable, upper "
        f"{_ratio(window.upper)})"
    )


def render_watch(env: WatchEnvelope) -> str:
    payload = env.payload
    changed = sum(b.changed for b in payload.behaviour)
    short = sum(b.reason == INSUFFICIENT for b in payload.behaviour)
    lines = [
        f"provcheck watch: {len(payload.models)} models; baseline "
        f"{'initialised' if payload.initialised else 'compared'}; "
        f"{len(payload.catalogue_changes)} catalogue changes; {len(payload.behaviour)} "
        f"behaviour keys ({changed} changed, {short} insufficient evidence); "
        f"{len(payload.liveness)} liveness results"
    ]
    reason = env.completion.reason
    lines.append(
        f"completion: {env.completion.status.value}" + (f" ({_cell(reason)})" if reason else "")
    )
    if env.run.args.get("liveness") == "yes":
        lines.append(_spend_line(env.run.spend))
    if env.run.args.get("think_tags") == "off":
        lines.append(THINK_TAGS_OFF_LINE)
    lines += [f"inputs include a {_cell(label)} result" for label in payload.labels]
    if payload.catalogue_changes:
        lines.append("catalogue changes:")
    for change in payload.catalogue_changes:
        cells = [f"  {_catalogue_text(change.model)}", _catalogue_text(change.tag), change.kind]
        if change.field is not None:
            values = f"{_value(change.before)} -> {_value(change.after)}"
            cells.append(f"{_catalogue_text(change.field)}: {values}")
        lines.append("  ".join(cells))
    if payload.behaviour:
        lines.append("behaviour (previous window -> current window):")
    for b in payload.behaviour:
        lines.append(
            "  ".join(
                [
                    f"  {_catalogue_text(b.model)}",
                    _catalogue_text(b.endpoint_key),
                    _cell(b.shape_hash),
                    _cell(b.check),
                    _cell(b.reason),
                    f"{_window(b.previous)} -> {_window(b.current)}",
                ]
            )
        )
    if payload.liveness:
        lines.append("liveness:")
    for r in payload.liveness:
        was = "" if r.previous is None else f" (was {_cell(r.previous)})"
        cells = [f"  {_catalogue_text(r.model)}", _catalogue_text(r.tag), f"{r.status}{was}"]
        if r.reason is not None:
            cells.append(_catalogue_text(r.reason))
        lines.append("  ".join(cells))
    return _ascii("\n".join(lines) + "\n")


# --- commands -----------------------------------------------------------------------------


def _anchor(path: str) -> tuple[tuple[int, int] | None, tuple[str, ...]]:
    """`path` as (identity of its nearest existing ancestor, the case-folded names below it)."""
    rest: list[str] = []
    here = os.path.abspath(path)
    while True:
        try:
            st = os.stat(here)
        except OSError:
            parent, name = os.path.split(here)
            if parent == here:
                return None, tuple(rest)
            rest.insert(0, os.path.normcase(name).casefold())
            here = parent
            continue
        return (st.st_dev, st.st_ino), tuple(rest)


def _same_file(a: str, b: str) -> bool:
    """One file under two spellings: equal resolved paths (symlinks, `..`); when both exist,
    the same file on disk (hard links); or, for a file still to be created, the same existing
    ancestor and names equal when case-folded (they are one file on a case-insensitive volume;
    refused on every volume, since the destination's case rules are not known)."""
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        if os.path.samefile(a, b):
            return True
    except OSError:
        pass
    anchor_a, anchor_b = _anchor(a), _anchor(b)
    return anchor_a[0] is not None and anchor_a == anchor_b


def _check_outputs(inputs: Sequence[str], outputs: Sequence[str | None]) -> None:
    """Refuse, before reading or writing anything, an output that is an input or another
    output: a write would destroy the evidence or one output would replace the other."""
    paths = [o for o in outputs if o is not None and o != "-"]
    for i, out in enumerate(paths):
        if any(_same_file(out, other) for other in [*inputs, *paths[:i]]):
            raise InputError("an output path names the same file as an input or another output")


def _json(env: Envelope) -> str:
    return json.dumps(env.model_dump(mode="json"), indent=2, ensure_ascii=True) + "\n"


def _run_check(args: argparse.Namespace) -> int:
    _check_outputs(args.logs, [args.json])
    env = api.check(args.logs, format=args.format, think_tags=args.think_tags)
    if args.json is not None:
        run_args = {**env.run.args, "json": "stdout" if args.json == "-" else "file"}
        env = env.model_copy(update={"run": env.run.model_copy(update={"args": run_args})})
    code = exit_code(env)
    if args.json == "-":
        _emit(_json(env))
        return code
    if args.json is not None:
        write_atomic(args.json, _json(env))  # before any stdout: a failed write prints nothing
    _emit(render_check(env))
    return code


def _ask_attribution() -> bool:
    """The attribution question, which the API asks only once a paid run has passed every
    check before the first request: one question on a terminal (anything but yes is off), else
    a refusal. A dry run sends no paid call and is never asked."""
    if not _SEAMS.isatty():
        raise RefusedError(ATTRIBUTION_REQUIRED)
    return _SEAMS.ask(ATTRIBUTION_QUESTION).strip().lower() in ("y", "yes")


def _run_probe(args: argparse.Namespace) -> int:
    shape_file = None if args.shape is None or args.shape.startswith(BUILTIN_PREFIX) else args.shape
    _check_outputs([p for p in (shape_file, args.policy) if p is not None], [args.json])
    endpoints = None if args.endpoints is None else args.endpoints.split(",")
    env = api.probe(
        args.model,
        cap=args.cap,
        dry_run=args.dry_run,
        shape=args.shape,
        calls=args.calls,
        endpoints=endpoints,
        arms=args.arms.split(","),
        attribution=None if args.attribution is None else args.attribution == "on",
        allow_byok=args.allow_byok,
        policy=args.policy,
        prereq=_SEAMS.prereq,
        now=_SEAMS.now,
        rng=_SEAMS.rng,
        sleep=_SEAMS.sleep,
        ask_attribution=_ask_attribution,
    )
    if args.json is not None:
        run_args = {**env.run.args, "json": "stdout" if args.json == "-" else "file"}
        env = env.model_copy(update={"run": env.run.model_copy(update={"args": run_args})})
    code = exit_code(env)
    if args.json == "-":
        _emit(_json(env))
        return code
    if args.json is not None:
        write_atomic(args.json, _json(env))  # before any stdout: a failed write prints nothing
    _emit(render_probe(env))
    return code


def _run_select(args: argparse.Namespace) -> int:
    needs = [n.strip() for value in args.need for n in value.split(",")]
    if args.top is not None and args.top < 1:
        raise InputError("--top must be at least 1")
    _check_outputs(args.results, [args.json])
    env = api.select(
        args.results,
        needs=needs,
        top=args.top,
        merge=args.merge,
        ignore_other_flags=args.ignore_other_flags,
    )
    if args.json is not None:
        run_args = {**env.run.args, "json": "stdout" if args.json == "-" else "file"}
        env = env.model_copy(update={"run": env.run.model_copy(update={"args": run_args})})
    code = exit_code(env)
    if args.json == "-":
        _emit(_json(env))
        return code
    if args.json is not None:
        write_atomic(args.json, _json(env))  # before any stdout: a failed write prints nothing
    _emit(render_select(env))
    return code


def _run_report(args: argparse.Namespace) -> int:
    if not args.public:
        raise InputError("report writes the public report only; pass --public")
    if args.out == "-" and args.json == "-":
        raise InputError("--out and --json cannot both write to stdout")
    _check_outputs([*args.results, args.policy], [args.json, args.out])
    today = _SEAMS.today() if _SEAMS.today is not None else datetime.now(UTC).date()
    env = api.report(args.results, policy=args.policy, today=today, fmt=args.format)
    rendered = render_report(env, args.format)
    code = exit_code(env)
    # Files first: a failed write exits 2 before anything reaches stdout.
    if args.json is not None and args.json != "-":
        write_atomic(args.json, render_report(env, "json"))
    if args.out is not None and args.out != "-":
        write_atomic(args.out, rendered)
    if args.json == "-":
        _emit(render_report(env, "json"))
    elif args.out is None or args.out == "-":
        _emit(rendered)
    return code


def _with_json_arg(env: WatchEnvelope, target: str | None) -> WatchEnvelope:
    if target is None:
        return env
    run_args = {**env.run.args, "json": "stdout" if target == "-" else "file"}
    return env.model_copy(update={"run": env.run.model_copy(update={"args": run_args})})


def _write_interrupted(env: WatchEnvelope, target: str | None, *, emitted: bool) -> None:
    """The partial report of an interrupted run, where it can still go: the `--json` file, and
    stdout unless the full report already reached it. Called by the session while it still
    holds the lock, so it never replaces a later run's report. A failure here changes
    nothing."""
    env = _with_json_arg(env, target)
    if target is not None and target != "-":
        with contextlib.suppress(ToolError):
            write_atomic(target, _json(env))
    if not emitted:
        try:
            _emit(_json(env) if target == "-" else render_watch(env))
        except _StdoutError:
            _discard_stdout()


def _run_watch(args: argparse.Namespace) -> int:
    state_file, lock_file = StateDir(args.state).paths()
    inputs = [*(args.results or []), *([args.policy] if args.policy else [])]
    _check_outputs([*inputs, str(state_file), str(lock_file)], [args.json])
    run: WatchRun | None = None
    code = REFUSED
    stdout_used = [False]  # set before writing: a cut-off document never gets a second one

    def on_interrupt(partial: WatchEnvelope) -> None:
        _write_interrupted(partial, args.json, emitted=stdout_used[0])

    # The guard spans the whole session, its teardown (transport close, lock release)
    # included: an interrupt after the commit point exits by the report, any other exits 2.
    try:
        with api.watch_session(
            args.models,
            state=args.state,
            results=args.results,
            liveness=args.liveness,
            cap=args.cap,
            policy=args.policy,
            reset_baseline=args.reset_baseline,
            attribution=None if args.attribution is None else args.attribution == "on",
            allow_byok=args.allow_byok,
            window_days=args.window_days,
            prereq=_SEAMS.prereq,
            now=_SEAMS.now,
            sleep=_SEAMS.sleep,
            rng=_SEAMS.rng,
            on_interrupt=on_interrupt,
        ) as session_run:
            run = session_run
            env = _with_json_arg(run.envelope, args.json)
            code = exit_code(env)
            # The file first: a failed write exits 2 before anything reaches stdout.
            if args.json is not None and args.json != "-":
                write_atomic(args.json, _json(env))
            if args.json == "-":
                stdout_used[0] = True
                _emit(_json(env))
            elif code != OK:  # only a run that exits 0 is quiet
                stdout_used[0] = True
                _emit(render_watch(env))
            run.commit()  # the baseline advances only after the report is out
    except WatchInterrupted:
        _err("interrupted")  # the partial report was written under the lock
        return REFUSED
    except (KeyboardInterrupt, SystemExit):
        if run is not None and run.landed():
            return code  # after the commit point: the report stands
        # In teardown, the lock possibly released: nothing more is written.
        _err("interrupted")
        return REFUSED
    return code


def _run_schema(args: argparse.Namespace) -> int:
    _emit(bundled_schema(args.schema_version))
    return 0


def _err(message: str) -> None:
    sys.stderr.write(_ascii(f"provcheck: {message}\n"))


@contextlib.contextmanager
def _sigterm_raises() -> Iterator[None]:
    """For the command, in the main thread: SIGTERM raises `SystemExit`, so a probe keeps its
    interrupted envelope and open reservation, and a watch exits by the commit point (its lock,
    the transport close included, runs inside this)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _term(_signum: int, _frame: object) -> None:
        raise SystemExit(128 + signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, _term)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)


def main(argv: Sequence[str] | None = None) -> int:
    # httpx logs request URLs at INFO; keep them off the terminal (a URL can carry identity).
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        _err(exc.text())
        return REFUSED
    except SystemExit as exc:  # --help and --version
        try:
            _emit("")  # flush what argparse wrote, inside the guarded path
        except _StdoutError:
            _discard_stdout()
            _err("error: cannot write to standard output")
            return REFUSED
        return exc.code if isinstance(exc.code, int) else 0
    run: Any = args.run
    try:
        with _sigterm_raises():
            return int(run(args))
    except (KeyboardInterrupt, SystemExit):
        # An interrupt (Ctrl-C, or SIGTERM as `SystemExit`) that escapes a command (before any
        # POST; the probe loop handles its own) is a refusal. Nothing is written and no
        # traceback is shown.
        _err("interrupted")
        return REFUSED
    except ToolError as exc:
        _err(f"error: {exc}")
        return REFUSED
    except _StdoutError:
        _discard_stdout()
        _err("error: cannot write to standard output")
        return REFUSED
    except Exception as exc:
        # No traceback and no message: either can carry a value read from a log.
        _err(f"internal error ({type(exc).__name__})")
        return REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
