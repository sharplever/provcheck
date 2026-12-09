"""Check the release heading of CHANGELOG.md; the one strict parser of it (`release_section`).

Usage: changelog_date.py CHANGELOG.md --version X.Y.Z --today YYYY-MM-DD [--require-date]
release_notes.py imports `release_section`, so both tools agree. The changelog is refused when
ambiguous (see `release_section`). The heading suffix must be UNRELEASED (unless --require-date)
or equal --today (the gate passes the UTC day of its run). Exit 0 ok, 1 refused with a one-line
reason on stderr, 2 usage or unreadable file.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

_VERSION_HEADING = re.compile(r"^## \[([^\]]*)\]")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MARKER = "<!-- towncrier release notes start -->"


class Refused(ValueError):
    """The changelog is ambiguous or does not carry the release heading; the text says why."""


def _scan(text: str) -> list[tuple[str, bool]]:
    """Every line with whether it is outside fenced code, refusing anything ambiguous."""
    if text.count("<!--") != text.splitlines().count(MARKER) or text.splitlines().count(MARKER) > 1:
        raise Refused(f"the only allowed `<!--` is one line `{MARKER}`")
    out: list[tuple[str, bool]] = []
    fence: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        marker = _FENCE.match(line)
        if marker and marker.group(1)[0] == "`" and "`" in marker.group(2):
            raise Refused(f"line {number}: a backtick run followed by a backtick is ambiguous")
        if fence is not None:
            if (
                marker
                and marker.group(1)[0] == fence[0]
                and len(marker.group(1)) >= len(fence)
                and not marker.group(2).strip()
            ):
                fence = None
            out.append((line, False))
        elif marker:
            fence = marker.group(1)
            out.append((line, False))
        else:
            out.append((line, True))
    if fence is not None:
        raise Refused("a fenced code block is still open at the end of the file")
    return out


def release_section(text: str, version: str) -> tuple[str, str]:
    """(suffix, section body) of the release heading `## [version] - SUFFIX`, or raise Refused.

    Strict rules, no interpretation: the only `<!--` is the towncrier marker line; fences are
    line-level (an unclosed one, or a backtick run followed by a backtick, is refused); outside
    fences a line starting `## ` is a level-2 heading and `## [x]` a version heading; the first
    version heading must be `version`, only one may carry it, and its line must be exactly
    `## [version] - UNRELEASED` or `## [version] - YYYY-MM-DD` (a calendar date). The body is
    the lines up to the next level-2 heading outside fences, trailing blank lines stripped.
    """
    lines = _scan(text)
    versions = [
        (i, m.group(1))
        for i, (line, shown) in enumerate(lines)
        if shown and (m := _VERSION_HEADING.match(line))
    ]
    own = [i for i, found in versions if found == version]
    if not own:
        raise Refused(f"no `## [{version}] - DATE` heading found")
    if len(own) > 1:
        raise Refused(f"more than one heading for version {version}")
    if versions[0][1] != version:
        raise Refused(f"the first version heading is {versions[0][1]}, not {version}")
    index = own[0]
    head = lines[index][0]
    prefix = f"## [{version}] - "
    if not head.startswith(prefix):
        raise Refused(f"the heading for {version} is not `{prefix}SUFFIX`: {head!r}")
    suffix = head[len(prefix) :]
    if suffix != "UNRELEASED":
        if not _ISO.match(suffix):
            raise Refused(f"the heading's date is not UNRELEASED or YYYY-MM-DD: {suffix!r}")
        try:
            datetime.date.fromisoformat(suffix)
        except ValueError:
            raise Refused(f"the heading's date is not a calendar date: {suffix!r}") from None
    body: list[str] = []
    for line, shown in lines[index + 1 :]:
        if shown and line.startswith("## "):
            break
        body.append(line)
    while body and not body[-1].strip():
        body.pop()
    return suffix, "\n".join(body).strip("\n")


def check(text: str, today: str, version: str, require_date: bool = False) -> str | None:
    """None when the release heading of `version` is `UNRELEASED` (unless require_date) or
    dated `today`; else why."""
    try:
        suffix, _ = release_section(text, version)
    except Refused as exc:
        return str(exc)
    if suffix == "UNRELEASED":
        return "the heading is UNRELEASED but a date is required" if require_date else None
    if suffix != today:
        return f"the heading is dated {suffix}, not UNRELEASED or today ({today})"
    return None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("changelog")
    parser.add_argument("--today", required=True, help="the UTC day of the run, YYYY-MM-DD")
    parser.add_argument("--version", required=True, help="the project version")
    parser.add_argument("--require-date", action="store_true", help="refuse UNRELEASED")
    args = parser.parse_args(argv)
    if not _ISO.match(args.today):
        print("changelog_date: --today must be YYYY-MM-DD", file=sys.stderr)
        return 2
    try:
        text = Path(args.changelog).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"changelog_date: cannot read {args.changelog}: {exc.strerror}", file=sys.stderr)
        return 2
    reason = check(text, args.today, args.version, args.require_date)
    if reason is not None:
        print(f"changelog_date: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
