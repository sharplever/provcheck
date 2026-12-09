"""Scan files for text that must never appear in a public repository.

Usage: ``python tools/public_scrub.py [PATH ...]`` (defaults to tracked files).
Patterns are assembled so that this file does not match itself.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_ALLOWED_EMAIL_DOMAINS = ("users.noreply.github.com", "sharplever.com")

_PATTERNS: dict[str, re.Pattern[str]] = {
    "absolute-path": re.compile(r"(?<![\w.])/(?:home|Users|srv|root)/[\w.-]+|[A-Za-z]:\\Users\\"),
    "email": re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)"),
    "api-key": re.compile(r"sk-or-[A-Za-z0-9_-]{16,}"),
    "account-id": re.compile(r"user_[A-Za-z0-9]{20,}"),
}


@dataclass(frozen=True)
class Finding:
    """Where and what, never the matched text: a real secret must not reach a log."""

    path: Path
    line: int
    kind: str

    def __str__(self) -> str:
        return f"{_shown(self.path)}:{self.line}: {self.kind}"


def _shown(path: Path) -> str:
    """The path relative to the working directory, or its name alone (never absolute)."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def _is_binary(data: bytes) -> bool:
    return b"\0" in data[:8192]


def scan(paths: Iterable[Path]) -> list[Finding]:
    """Findings for every path; a file that cannot be read, or text that is not UTF-8, is a
    finding too (a scan error must not pass). Binary files (a NUL byte early) are skipped."""
    findings: list[Finding] = []
    for path in paths:
        try:
            data = Path(path).read_bytes()
        except OSError:
            findings.append(Finding(Path(path), 0, "unreadable"))
            continue
        if _is_binary(data):
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(Finding(Path(path), 0, "not-utf-8"))
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            for kind, pattern in _PATTERNS.items():
                for match in pattern.finditer(line):
                    if kind == "email" and match.group(1).lower() in _ALLOWED_EMAIL_DOMAINS:
                        continue
                    findings.append(Finding(Path(path), number, kind))
    return findings


def _tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],  # noqa: S607 - git from PATH, fixed argv
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    return [Path(n) for n in out if n and Path(n).is_file()]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    paths = [Path(a) for a in args] or _tracked_files()
    findings = scan(paths)
    for finding in findings:
        print(finding, file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
