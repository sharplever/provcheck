"""Fail unless uv.lock changed only as reviewed.

Usage: python tools/lock_delta.py [--repo DIR] --base REV --reviewed SHA256

Compares HEAD with the trusted BASE revision:

  * dependency tables unchanged (build-system, the project's name, requires-python, dependencies
    and optional dependencies, dependency groups, [tool.uv]): uv.lock must be identical to the
    base lock, except for the project's own version line. A lock that moved while the tables did
    not (an unrelated edit plus drift) fails, whatever digest is given;
  * dependency tables changed: the SHA-256 of `git diff BASE HEAD -- uv.lock` must equal the
    reviewed digest.

Exit 0 when the lock is as reviewed; 1 when not; 2 for a usage problem.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

HEX64 = re.compile(r"[0-9a-f]{64}")


class Refused(Exception):
    pass


def _git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(  # noqa: S603 - fixed argv
        ["git", "-C", str(repo), *args],  # noqa: S607 - git from PATH
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        raise Refused(f"git {args[0]} failed")
    return done.stdout


def _tables(pyproject: bytes) -> dict[str, Any]:
    data = tomllib.loads(pyproject.decode("utf-8"))
    project = data.get("project", {})
    return {
        "build-system": data.get("build-system"),
        "name": project.get("name"),
        "requires-python": project.get("requires-python"),
        "dependencies": project.get("dependencies"),
        "optional-dependencies": project.get("optional-dependencies"),
        "dependency-groups": data.get("dependency-groups"),
        "tool.uv": data.get("tool", {}).get("uv"),
    }


def _without_own_version(lock: str, name: str) -> str:
    """The lock text with the version line of the project's own `[[package]]` blanked."""
    out: list[str] = []
    in_own = False
    for line in lock.splitlines(keepends=True):
        if line.startswith("[[package]]"):
            in_own = False
        elif line.strip() == f'name = "{name}"':
            in_own = True
        elif in_own and line.startswith("version = "):
            line = "version = <own>\n"
            in_own = False
        out.append(line)
    return "".join(out)


def check(repo: Path, base: str, reviewed: str) -> str:
    if not HEX64.fullmatch(reviewed):
        raise Refused("the reviewed digest is missing or not 64 lowercase hex digits")
    if not re.fullmatch(r"[0-9a-fA-F]{7,64}|[A-Za-z0-9._/-]+", base) or base.startswith("-"):
        raise Refused("unusable base revision")
    base_commit = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
    base_rev = base_commit.decode().strip()
    base_tables = _tables(_git(repo, "show", f"{base_rev}:pyproject.toml"))
    head_tables = _tables(_git(repo, "show", "HEAD:pyproject.toml"))
    base_lock = _git(repo, "show", f"{base_rev}:uv.lock").decode("utf-8")
    head_lock = _git(repo, "show", "HEAD:uv.lock").decode("utf-8")
    if base_tables == head_tables:
        name = str(head_tables["name"])
        if _without_own_version(base_lock, name) != _without_own_version(head_lock, name):
            raise Refused("uv.lock changed but the dependency tables did not")
        return "LOCK-DELTA OK (dependency tables unchanged, lock unchanged)"
    diff = _git(repo, "diff", base_rev, "HEAD", "--", "uv.lock")
    if not hmac.compare_digest(hashlib.sha256(diff).hexdigest(), reviewed):
        raise Refused("the lock change does not match the reviewed digest")
    return "LOCK-DELTA OK (dependency tables changed, lock change equals the reviewed delta)"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path())
    parser.add_argument("--base", required=True)
    parser.add_argument("--reviewed", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        print(check(args.repo, args.base, args.reviewed))
    except (Refused, tomllib.TOMLDecodeError, UnicodeDecodeError) as err:
        print(f"LOCK-DELTA FAIL: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
