"""ci/check_members.py: every member of the built wheel and sdist is on an independent list.

The lists (ci/expected_members/*.txt) are written from the reviewed source paths, not from a
build. Each plant below is applied to a scratch copy of the tree and built for real, so the
check is shown to catch what the backend would really ship.
"""

from __future__ import annotations

import hashlib
import io
import json
import stat
import subprocess
import sys
import tarfile
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.fixtures.dists import ROOT, build_variant, built

pytestmark = pytest.mark.slow
CHECK = ROOT / "ci" / "check_members.py"
LISTS = ROOT / "ci" / "expected_members"
KINDS = ["wheel", "sdist"]
# A directory the backend packs whole, per kind: a new file there would ship unreviewed.
PACKED_DIR = {"wheel": "src/provcheck", "sdist": "docs"}
# A listed member that exists in the tree, per kind.
LISTED_FILE = {"wheel": "src/provcheck/py.typed", "sdist": "docs/limits.md"}
HOME_PATH = "/" + "home" + "/builder/checkout"  # assembled: no literal workstation path here


def run_check(wheel: Path, sdist: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, str(CHECK), "--wheel", str(wheel), "--sdist", str(sdist), *extra],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_the_built_pair_matches_the_lists() -> None:
    wheel, sdist = built()
    done = run_check(wheel, sdist)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "MEMBERS OK" in done.stdout


@pytest.mark.parametrize("kind", KINDS)
def test_unmarked_new_file_under_packaged_dir_fails(kind: str) -> None:
    def plant(tree: Path) -> None:
        (tree / PACKED_DIR[kind] / "notes_extra.txt").write_text("harmless\n", encoding="utf-8")

    wheel, sdist = build_variant(plant)
    done = run_check(wheel, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"{kind}: unexpected member" in done.stdout
    assert "notes_extra.txt" in done.stdout


@pytest.mark.parametrize("kind", KINDS)
def test_missing_member_fails(kind: str) -> None:
    def plant(tree: Path) -> None:
        (tree / LISTED_FILE[kind]).unlink()

    wheel, sdist = build_variant(plant)
    done = run_check(wheel, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"{kind}: missing member" in done.stdout
    assert Path(LISTED_FILE[kind]).name in done.stdout


@pytest.mark.parametrize("kind", KINDS)
def test_absolute_workstation_path_in_metadata_member_fails(kind: str) -> None:
    def plant(tree: Path) -> None:
        text = (tree / "pyproject.toml").read_text(encoding="utf-8")
        old = 'description = "Check whether'
        assert old in text
        new = f'description = "Built in {HOME_PATH}; check whether'
        (tree / "pyproject.toml").write_text(text.replace(old, new, 1), encoding="utf-8")

    wheel, sdist = build_variant(plant)
    done = run_check(wheel, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    metadata = "METADATA" if kind == "wheel" else "PKG-INFO"
    assert f"{kind}: workstation path in {metadata}" in done.stdout
    assert HOME_PATH not in done.stdout  # the finding names the member, never the value


def test_the_checkout_path_in_a_metadata_member_fails() -> None:
    def plant(tree: Path) -> None:
        text = (tree / "pyproject.toml").read_text(encoding="utf-8")
        old = 'description = "Check whether'
        # A TOML basic string: a Windows path's backslashes (C:\\Users) must be escaped.
        escaped = str(tree).replace("\\", "\\\\")
        new = f'description = "Built in {escaped}; check whether'
        (tree / "pyproject.toml").write_text(text.replace(old, new, 1), encoding="utf-8")

    wheel, sdist = build_variant(plant)
    done = run_check(wheel, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "wheel: workstation path in METADATA" in done.stdout


def _tar_with(sdist: Path, out: Path, edit: Callable[[tarfile.TarFile], None]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    target = out / sdist.name
    with tarfile.open(sdist) as src, tarfile.open(target, "w:gz") as dst:
        for info in src.getmembers():
            data = src.extractfile(info) if info.isfile() else None
            dst.addfile(info, io.BytesIO(data.read()) if data else None)
        edit(dst)
    return target


def _zip_with(wheel: Path, out: Path, name: str, data: bytes, mode: int = 0) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    target = out / wheel.name
    with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(target, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a duplicate name is the plant
            info = zipfile.ZipInfo(name)
            info.external_attr = mode << 16
            dst.writestr(info, data)
    return target


def _dist_prefix(sdist: Path) -> str:
    return sdist.name.removesuffix(".tar.gz")


@pytest.mark.parametrize("bad", ["../escape.txt", "/abs/escape.txt", "dup", "symlink", "hardlink"])
def test_unsafe_sdist_members_are_rejected(bad: str, tmp_path: Path) -> None:
    wheel, sdist = built()
    prefix = _dist_prefix(sdist)

    def edit(tar: tarfile.TarFile) -> None:
        if bad == "dup":
            info = tarfile.TarInfo(f"{prefix}/README.md")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        elif bad in ("symlink", "hardlink"):
            info = tarfile.TarInfo(f"{prefix}/src/link")
            info.type = tarfile.SYMTYPE if bad == "symlink" else tarfile.LNKTYPE
            info.linkname = "../../outside"
            tar.addfile(info)
        else:
            info = tarfile.TarInfo(bad)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))

    planted = _tar_with(sdist, tmp_path, edit)
    done = run_check(wheel, planted)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "sdist:" in done.stdout


@pytest.mark.parametrize(
    "bad", ["../escape.txt", "/abs/escape.txt", "provcheck/__init__.py", "provcheck/link"]
)
def test_unsafe_wheel_members_are_rejected(bad: str, tmp_path: Path) -> None:
    wheel, sdist = built()
    mode = stat.S_IFLNK | 0o777 if bad.endswith("link") else 0
    planted = _zip_with(wheel, tmp_path, bad, b"../../outside", mode)
    done = run_check(planted, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "wheel:" in done.stdout


def _tree_with_changed_list(tmp_path: Path) -> Path:
    lists = tmp_path / "lists"
    lists.mkdir()
    for kind in KINDS:
        (lists / f"{kind}.txt").write_text(
            (LISTS / f"{kind}.txt").read_text(encoding="utf-8") + "extra/member.txt\n",
            encoding="utf-8",
        )
    return lists


def test_a_changed_list_fails_the_check(tmp_path: Path) -> None:
    wheel, sdist = built()
    done = run_check(wheel, sdist, "--lists", str(_tree_with_changed_list(tmp_path)))
    assert done.returncode == 1, done.stdout + done.stderr
    assert "missing member" in done.stdout


def test_list_digest_in_pin_record() -> None:
    done = subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, str(CHECK), "--digests"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    digests = json.loads(done.stdout)["member_lists"]
    for kind in KINDS:
        want = hashlib.sha256((LISTS / f"{kind}.txt").read_bytes()).hexdigest()
        assert digests[f"{kind}_sha256"] == want


def test_list_change_needs_reviewed_commit() -> None:
    """The lists are tracked and in the export list, so a change alters the exported root."""
    tracked = subprocess.run(
        ["git", "ls-files", "ci/expected_members"],  # noqa: S607 - git from PATH, fixed argv
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked == ["ci/expected_members/sdist.txt", "ci/expected_members/wheel.txt"]
    listed = (ROOT / "ci" / "export_paths.txt").read_text(encoding="utf-8").split("\n")
    assert set(tracked) <= set(listed)
    assert "ci/check_members.py" in listed
