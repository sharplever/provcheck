"""Print the resolved versions and fail unless the floors in the constraints file are installed."""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path


def main(path: str) -> int:
    wanted = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, pinned = line.split("==")
            wanted[name.strip()] = pinned.strip()
    bad = 0
    for name in [*wanted, "pytest", "hypothesis", "packaging", "pytest-cov", "hatchling"]:
        found = version(name)
        print(f"{name}=={found}")
        if name in wanted and found != wanted[name]:
            print(f"  expected {wanted[name]}", file=sys.stderr)
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
