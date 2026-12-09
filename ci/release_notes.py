"""Print one version's section of CHANGELOG.md (the text under its `## [version]` heading).

Usage: release_notes.py VERSION [--changelog PATH]
Exit 0 with the section on stdout; exit 2 when the file or the version is missing, the changelog
is refused by the strict parser (changelog_date.release_section), or the section is empty (a
release is never published with empty notes).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the sibling module
from changelog_date import Refused, release_section

_LINK_DEFINITION = re.compile(r"^\[[^\]]+\]:\s")


def section(text: str, version: str) -> str:
    """The body under `## [version]`, as the strict parser of changelog_date cuts it (it raises
    Refused when the file is ambiguous or the heading is absent or malformed)."""
    body = release_section(text, version)[1].split("\n")
    # Link reference definitions at the foot of the file belong to the file, not to the section.
    while body and (not body[-1].strip() or _LINK_DEFINITION.match(body[-1])):
        body.pop()
    return "\n".join(body).strip("\n")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version")
    parser.add_argument("--changelog", default="CHANGELOG.md")
    args = parser.parse_args(argv)
    try:
        text = Path(args.changelog).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"release_notes: cannot read {args.changelog}: {exc.strerror}", file=sys.stderr)
        return 2
    try:
        found = section(text, args.version)
    except Refused as exc:
        print(f"release_notes: {exc}", file=sys.stderr)
        return 2
    if not found.strip():
        print(f"release_notes: the section for version {args.version} is empty", file=sys.stderr)
        return 2
    sys.stdout.write(found + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
