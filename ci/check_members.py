"""Compare the members of a built wheel and sdist with the reviewed lists.

Usage: python ci/check_members.py --wheel WHEEL --sdist SDIST [--lists DIR]
       python ci/check_members.py --digests [--lists DIR]

The lists (ci/expected_members/wheel.txt and sdist.txt) are written by hand from the reviewed
source paths and a short allowlist of generated metadata members; they are never produced by
running the build. `{version}` in a list stands for the release version.

Every member name is normalised (the version prefix is stripped) and the set is compared with
the list: an extra or a missing member fails. Absolute names, `..`, links and duplicates fail.
The generated metadata members are also scanned for build, home and checkout paths and for
personal identifiers; a finding names the member, never the value.

Exit 0 when every check passes; 1 when any fails; 2 for a usage problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
DEFAULT_LISTS = HERE / "expected_members"
NAME = "provcheck"
WORKSTATION = re.compile(
    r"/(?:home|Users|root|srv|tmp|mnt|var/folders|var/tmp)/|[A-Za-z]:\\(?:Users|Documents)",
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
BRAND_EMAIL_DOMAIN = "@users.noreply.github.com"
SDIST_METADATA = ("PKG-INFO",)


def read_list(path: Path, version: str) -> set[str]:
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line.replace("{version}", version))
    if len(names) != len(set(names)):
        raise ValueError(f"{path.name}: duplicate entries")
    return set(names)


def _unsafe(name: str) -> str | None:
    if name.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", name):
        return "absolute member name"
    if "\\" in name:
        return "backslash in member name"
    if ".." in PurePosixPath(name).parts:
        return "parent-directory component in member name"
    return None


def _version_of(wheel: Path | None, sdist: Path | None) -> str:
    found = set()
    if wheel is not None:
        parts = wheel.name.removesuffix(".whl").split("-")
        if parts[0] != NAME or len(parts) < 5:
            raise ValueError(f"unexpected wheel file name {wheel.name}")
        found.add(parts[1])
    if sdist is not None:
        stem = sdist.name.removesuffix(".tar.gz")
        if not stem.startswith(NAME + "-") or stem == sdist.name:
            raise ValueError(f"unexpected sdist file name {sdist.name}")
        found.add(stem[len(NAME) + 1 :])
    if len(found) != 1:
        raise ValueError("wheel and sdist carry different versions")
    return found.pop()


def wheel_members(path: Path) -> tuple[dict[str, bytes], list[str]]:
    """(member name -> bytes for dist-info members, empty for the rest; problems)."""
    problems: list[str] = []
    seen: set[str] = set()
    meta: dict[str, bytes] = {}
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            name = item.filename
            if name.endswith("/"):
                continue
            why = _unsafe(name)
            if why:
                problems.append(f"wheel: {why}: {name}")
                continue
            if name in seen:
                problems.append(f"wheel: duplicate member {name}")
            seen.add(name)
            mode = item.external_attr >> 16
            if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                problems.append(f"wheel: member is not a regular file: {name}")
            meta[name] = z.read(item) if ".dist-info/" in name else b""
    return meta, problems


def sdist_members(path: Path, version: str) -> tuple[dict[str, bytes], list[str]]:
    problems: list[str] = []
    seen: dict[str, bytes] = {}
    prefix = f"{NAME}-{version}/"
    with tarfile.open(path) as t:
        for info in t.getmembers():
            name = info.name
            if info.isdir():
                continue
            why = _unsafe(name)
            if why:
                problems.append(f"sdist: {why}: {name}")
                continue
            if not info.isreg():
                problems.append(f"sdist: member is not a regular file: {name}")
                continue
            if not name.startswith(prefix):
                problems.append(f"sdist: member outside {prefix}: {name}")
                continue
            short = name[len(prefix) :]
            if short in seen:
                problems.append(f"sdist: duplicate member {short}")
            data = t.extractfile(info)
            seen[short] = data.read() if data and short in SDIST_METADATA else b""
    return seen, problems


def _sensitive_values(archive_dirs: list[Path]) -> list[str]:
    values = {str(HERE.parent), os.getcwd(), *map(str, archive_dirs)}
    home = os.environ.get("HOME")
    if home:
        values.add(home)
    return [v for v in values if len(v) > 4]


def scan_metadata(kind: str, name: str, data: bytes, values: list[str]) -> list[str]:
    text = data.decode("utf-8", errors="replace")
    label = name.rsplit("/", 1)[-1]
    found = []
    if WORKSTATION.search(text) or any(v in text for v in values):
        found.append(f"{kind}: workstation path in {label}")
    for email in EMAIL.findall(text):
        if not email.endswith(BRAND_EMAIL_DOMAIN):
            found.append(f"{kind}: personal identifier (email) in {label}")
            break
    user = os.environ.get("USER", "")
    if len(user) >= 5 and re.search(rf"\b{re.escape(user)}\b", text):
        found.append(f"{kind}: personal identifier (user name) in {label}")
    return found


def compare(kind: str, found: set[str], expected: set[str]) -> list[str]:
    out = [f"{kind}: unexpected member {n}" for n in sorted(found - expected)]
    out += [f"{kind}: missing member {n}" for n in sorted(expected - found)]
    return out


def check(wheel: Path | None, sdist: Path | None, lists: Path) -> list[str]:
    version = _version_of(wheel, sdist)
    values = _sensitive_values([p.resolve().parent for p in (wheel, sdist) if p])
    problems: list[str] = []
    if wheel is not None:
        stored, bad = wheel_members(wheel)
        problems += bad
        dist_info = f"{NAME}-{version}.dist-info/"
        problems += compare("wheel", set(stored), read_list(lists / "wheel.txt", version))
        for name, data in stored.items():
            if name.startswith(dist_info) and data:
                problems += scan_metadata("wheel", name, data, values)
    if sdist is not None:
        stored, bad = sdist_members(sdist, version)
        problems += bad
        problems += compare("sdist", set(stored), read_list(lists / "sdist.txt", version))
        for name in SDIST_METADATA:
            if name in stored:
                problems += scan_metadata("sdist", name, stored[name], values)
    return problems


def digests(lists: Path) -> dict[str, dict[str, str]]:
    return {
        "member_lists": {
            f"{kind}_sha256": hashlib.sha256((lists / f"{kind}.txt").read_bytes()).hexdigest()
            for kind in ("wheel", "sdist")
        }
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--sdist", type=Path)
    parser.add_argument("--lists", type=Path, default=DEFAULT_LISTS)
    parser.add_argument("--digests", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    if args.digests:
        print(json.dumps(digests(args.lists), indent=2, sort_keys=True))
        return 0
    if args.wheel is None or args.sdist is None:
        print("usage: check_members.py --wheel WHEEL --sdist SDIST", file=sys.stderr)
        return 2
    try:
        problems = check(args.wheel, args.sdist, args.lists)
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as err:
        print(f"MEMBERS REFUSED: {err}")
        return 2
    for line in problems:
        print(line)
    print("MEMBERS OK" if not problems else f"MEMBERS FAILED ({len(problems)} findings)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
