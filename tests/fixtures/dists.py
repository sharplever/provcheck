"""Build one wheel and one sdist of the working tree (once per run) and make scratch variants.

The build runs on a copy of the tracked files, offline, with the hatchling of the test
environment. Variants are rewritten copies; the originals are never touched.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],  # noqa: S607 - git from PATH, fixed argv
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    return [n for n in out if n and (ROOT / n).is_file()]


def build_variant(edit_tree: Callable[[Path], None] | None = None) -> tuple[Path, Path]:
    """(wheel, sdist) built from a scratch copy of the tree after `edit_tree(copy)` ran on it."""
    work = Path(tempfile.mkdtemp(prefix="dists-"))
    atexit.register(shutil.rmtree, work, ignore_errors=True)
    src = work / "checkout"
    for name in _tracked():
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    if edit_tree is not None:
        edit_tree(src)
    out = work / "dist"
    subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, "-m", "hatchling", "build", "-t", "sdist", "-t", "wheel", "-d", str(out)],
        cwd=src,
        check=True,
        capture_output=True,
    )
    [sdist] = out.glob("*.tar.gz")
    [wheel] = out.glob("*.whl")
    return wheel, sdist


@cache
def built() -> tuple[Path, Path]:
    """(wheel, sdist) of the current tree."""
    return build_variant()


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def rewrite_wheel(wheel: Path, out_dir: Path, edit: Callable[[dict[str, bytes]], None]) -> Path:
    """A copy of `wheel` with its members edited in place by `edit` (name -> bytes), RECORD
    regenerated so the rewritten file is internally consistent."""
    with zipfile.ZipFile(wheel) as z:
        members = {n: z.read(n) for n in z.namelist()}
    edit(members)
    record = next(n for n in members if n.endswith(".dist-info/RECORD"))
    lines = [_record_line(n, d) for n, d in members.items() if n != record]
    members[record] = ("\n".join([*lines, f"{record},,"]) + "\n").encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / wheel.name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return target


def wheel_replace(wheel: Path, out_dir: Path, member_suffix: str, old: str, new: str) -> Path:
    """A copy of `wheel` where `old` is replaced by `new` in the one member ending in the suffix."""

    def edit(members: dict[str, bytes]) -> None:
        [name] = [n for n in members if n.endswith(member_suffix)]
        text = members[name].decode()
        assert old in text, (member_suffix, old)
        members[name] = text.replace(old, new, 1).encode()

    return rewrite_wheel(wheel, out_dir, edit)


def sdist_without(sdist: Path, out_dir: Path, member_suffix: str) -> Path:
    """A copy of `sdist` with every member ending in the suffix removed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / sdist.name
    removed = 0
    with tarfile.open(sdist) as src, tarfile.open(target, "w:gz") as dst:
        for info in src.getmembers():
            if info.name.endswith(member_suffix):
                removed += 1
                continue
            data = src.extractfile(info) if info.isfile() else None
            dst.addfile(info, io.BytesIO(data.read()) if data else None)
    assert removed, member_suffix
    return target
