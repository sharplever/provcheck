"""ci/wheelhouse.py repacks installed distributions into wheels; it is plain Python, so these
tests run on every platform (unlike the smoke script, which is bash)."""

from __future__ import annotations

import csv
import importlib.util
import io
import os
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WHEELHOUSE = ROOT / "ci" / "wheelhouse.py"
# The minimum-versions and fresh-resolution jobs test an environment that is not the locked one.
NOT_LOCKED = bool(os.environ.get("PROVCHECK_UNLOCKED_ENV")) or not (ROOT / "uv.lock").is_file()


def wheelhouse_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("provcheck_ci_wheelhouse", WHEELHOUSE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_wheelhouse_holds_the_runtime_and_build_closure_and_nothing_else(tmp_path: Path) -> None:
    versions = wheelhouse_module().build(tmp_path / "wh")
    names = {p.name.split("-")[0] for p in (tmp_path / "wh").glob("*.whl")}
    assert {"httpx", "pydantic", "pydantic_core", "hatchling", "anyio", "h11"} <= names
    assert not names & {"pytest", "mypy", "ruff", "provcheck"}
    for key, version in versions.items():  # every wheel is the installed version, by name
        assert metadata.version(key) == version
        assert list((tmp_path / "wh").glob(f"{key.replace('-', '_')}-{version}-*.whl"))


def test_wheelhouse_wheels_are_complete_wheels(tmp_path: Path) -> None:
    wheelhouse_module().build(tmp_path / "wh")
    [httpx_wheel] = (tmp_path / "wh").glob("httpx-*.whl")
    with zipfile.ZipFile(httpx_wheel) as z:
        names = z.namelist()
        assert "httpx/__init__.py" in names
        assert any(n.endswith(".dist-info/RECORD") for n in names)
        assert not any("__pycache__" in n or n.endswith((".pyc", "INSTALLER")) for n in names)
        assert z.testzip() is None


@pytest.mark.skipif(
    NOT_LOCKED,
    reason="the environment is not the locked one (the minimum-versions and fresh-resolution "
    "jobs, or no uv.lock)",
)
def test_wheelhouse_versions_equal_the_lock(tmp_path: Path) -> None:
    module = wheelhouse_module()
    versions = module.build(tmp_path / "wh", lock=ROOT / "uv.lock")
    locked = module.locked_versions(ROOT / "uv.lock")
    assert versions
    for key, version in versions.items():
        assert locked[key] == version, key
    assert [p.name for p in (tmp_path / "wh").glob(f"httpx-{locked['httpx']}-*.whl")]


def test_wheelhouse_refuses_an_environment_that_differs_from_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        '[[package]]\nname = "httpx"\nversion = "0.0.1"\n\n'
        '[[package]]\nname = "h11"\nversion = "0.0.1"\n',
        encoding="utf-8",
    )
    done = subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, str(WHEELHOUSE), str(tmp_path / "wh"), "--lock", str(lock)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "not the locked one" in done.stdout and "httpx" in done.stdout


def test_wheelhouse_refuses_a_requirement_that_is_not_installed(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\ndependencies = ["no-such-distribution-xyz"]\n'
        "[build-system]\nrequires = []\n",
        encoding="utf-8",
    )
    module = wheelhouse_module()
    with pytest.raises(module.WheelhouseError, match="not installed"):
        module.build(tmp_path / "wh", pyproject=pyproject)


def _fake_dist(
    root: Path, *, tags: tuple[str, ...] = ("py3-none-any",), extra: dict[str, str] | None = None
) -> metadata.Distribution:
    """A distribution installed under `root`, as a RECORD-bearing dist-info next to its files."""
    info = root / "fake_pkg-1.0.dist-info"
    info.mkdir(parents=True)
    files = {"fake_pkg/__init__.py": "X = 1\n", "fake_pkg/a,b.txt": "comma\n", **(extra or {})}
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        # bytes, not text: the RECORD length below must not depend on the platform's newline
        (root / rel).write_bytes(text.encode("utf-8"))
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fake-pkg\nVersion: 1.0\n", encoding="utf-8"
    )
    wheel = "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\n"
    (info / "WHEEL").write_text(wheel + "".join(f"Tag: {t}\n" for t in tags), encoding="utf-8")
    rows = [f"{rel},," for rel in files] + ["fake_pkg-1.0.dist-info/METADATA,,"]
    rows[1] = '"fake_pkg/a,b.txt",,'
    rows.append("fake_pkg-1.0.dist-info/WHEEL,,")
    (info / "RECORD").write_text("\n".join(rows) + "\nfake_pkg-1.0.dist-info/RECORD,,\n", "utf-8")
    return metadata.PathDistribution(info)


def test_a_member_name_with_a_comma_is_quoted_in_record(tmp_path: Path) -> None:
    module = wheelhouse_module()
    dist = _fake_dist(tmp_path / "site")
    out = tmp_path / "out"
    out.mkdir()
    wheel = module.repack(dist, out)
    with zipfile.ZipFile(wheel) as z:
        rows = list(csv.reader(io.StringIO(z.read("fake_pkg-1.0.dist-info/RECORD").decode())))
        assert z.read("fake_pkg/a,b.txt") == b"comma\n"
    by_name = {r[0]: r for r in rows}
    assert len(by_name["fake_pkg/a,b.txt"]) == 3 and by_name["fake_pkg/a,b.txt"][2] == "6"
    assert all(len(r) == 3 for r in rows)
    assert set(by_name) == {n for n in by_name if n} and "fake_pkg-1.0.dist-info/RECORD" in by_name


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (("py3-none-any",), "py3-none-any"),
        (("py2-none-any", "py3-none-any"), "py2.py3-none-any"),
        (
            ("cp312-cp312-manylinux_2_17_x86_64", "cp312-cp312-manylinux2014_x86_64"),
            "cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64",
        ),
        # Older build tools write one compressed Tag line (pydantic-core 2.18 at our floor).
        (
            ("cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64",),
            "cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64",
        ),
    ],
)
def test_the_wheel_filename_keeps_every_tag_of_the_wheel_file(
    tmp_path: Path, tags: tuple[str, ...], expected: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    wheel = wheelhouse_module().repack(_fake_dist(tmp_path / "site", tags=tags), out)
    assert wheel.name == f"fake_pkg-1.0-{expected}.whl"


def test_an_editable_install_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    module = wheelhouse_module()
    dist = _fake_dist(tmp_path / "site")
    (tmp_path / "site" / "fake_pkg-1.0.dist-info" / "direct_url.json").write_text(
        '{"url": "file:///src/fake", "dir_info": {"editable": true}}', encoding="utf-8"
    )
    with pytest.raises(module.WheelhouseError, match=r"fake-pkg.*editable.*registry"):
        module.refuse_unregistered(dist)
    out = tmp_path / "out"
    with pytest.raises(module.WheelhouseError, match="editable"):
        module.repack(dist, out)
    assert not out.exists() or not list(out.iterdir())


def test_a_direct_url_install_is_refused(tmp_path: Path) -> None:
    module = wheelhouse_module()
    dist = _fake_dist(tmp_path / "site")
    (tmp_path / "site" / "fake_pkg-1.0.dist-info" / "direct_url.json").write_text(
        '{"url": "https://example.invalid/fake.whl", "archive_info": {}}', encoding="utf-8"
    )
    with pytest.raises(module.WheelhouseError, match=r"direct.*not the registry"):
        module.refuse_unregistered(dist)


def test_a_registry_install_passes_the_provenance_check(tmp_path: Path) -> None:
    wheelhouse_module().refuse_unregistered(_fake_dist(tmp_path / "site"))


def test_the_build_refuses_an_editable_requirement_before_writing_a_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = wheelhouse_module()
    dist = _fake_dist(tmp_path / "site")
    (tmp_path / "site" / "fake_pkg-1.0.dist-info" / "direct_url.json").write_text(
        '{"url": "file:///src/fake", "dir_info": {"editable": true}}', encoding="utf-8"
    )
    monkeypatch.setattr(module.metadata, "distribution", lambda name: dist)
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\ndependencies = ["fake-pkg"]\n[build-system]\nrequires = []\n',
        encoding="utf-8",
    )
    with pytest.raises(module.WheelhouseError, match="editable"):
        module.build(tmp_path / "wh", pyproject=pyproject)
    assert not (tmp_path / "wh").exists()


def test_a_tag_set_the_filename_cannot_state_exactly_is_refused(tmp_path: Path) -> None:
    # Two columns that vary together: compressing them column by column would also claim
    # cp313-cp312-win_amd64 and cp312-cp313-win_amd64, which the WHEEL file does not list.
    out = tmp_path / "out"
    out.mkdir()
    module = wheelhouse_module()
    dist = _fake_dist(tmp_path / "site", tags=("cp312-cp312-win_amd64", "cp313-cp313-win_amd64"))
    with pytest.raises(module.WheelhouseError, match="cannot be stated"):
        module.repack(dist, out)
    assert list(out.iterdir()) == []


def test_a_compressed_tag_line_that_varies_two_columns_is_still_refused(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    module = wheelhouse_module()
    dist = _fake_dist(
        tmp_path / "site", tags=("cp312-cp312-win_amd64", "cp313.cp312-cp313-win_amd64")
    )
    with pytest.raises(module.WheelhouseError, match="cannot be stated"):
        module.repack(dist, out)
    assert list(out.iterdir()) == []
