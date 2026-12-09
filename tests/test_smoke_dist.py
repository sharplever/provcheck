"""ci/smoke_dist.sh: the exact built wheel and sdist each install into a clean venv and run."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.fixtures.dists import ROOT, built, rewrite_wheel, sdist_without

pytestmark = pytest.mark.slow
SCRIPT = ROOT / "ci" / "smoke_dist.sh"


def smoke(wheel: Path, sdist: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv
        [str(SCRIPT), str(wheel), str(sdist)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )


def test_smoke_passes_on_the_built_pair() -> None:
    wheel, sdist = built()
    done = smoke(wheel, sdist)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SMOKE PASSED" in done.stdout
    assert str(ROOT) not in done.stdout  # the scratch venvs are outside the checkout


def test_smoke_fails_when_the_wheel_has_no_console_entry_point(tmp_path: Path) -> None:
    wheel, sdist = built()

    def edit(members: dict[str, bytes]) -> None:
        [name] = [n for n in members if n.endswith(".dist-info/entry_points.txt")]
        members[name] = b""

    done = smoke(rewrite_wheel(wheel, tmp_path, edit), sdist)
    assert done.returncode != 0, done.stdout
    assert "wheel: no console script" in done.stdout


def test_smoke_fails_on_a_broken_sdist_with_a_good_wheel(tmp_path: Path) -> None:
    wheel, sdist = built()
    done = smoke(wheel, sdist_without(sdist, tmp_path, "src/provcheck/exitcodes.py"))
    assert done.returncode != 0, done.stdout
    assert "ok  : wheel" in done.stdout  # the wheel half passed; the sdist half failed
    assert "FAIL: sdist:" in done.stdout


def test_smoke_refuses_missing_arguments() -> None:
    done = subprocess.run(  # noqa: S603 - fixed argv
        [str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 2


def test_smoke_refuses_the_same_wheel_twice() -> None:
    wheel, _sdist = built()
    done = smoke(wheel, wheel)
    assert done.returncode != 0, done.stdout
    assert "not an sdist" in done.stdout + done.stderr or "same file" in done.stdout + done.stderr


def test_smoke_refuses_an_sdist_of_another_version(tmp_path: Path) -> None:
    wheel, sdist = built()
    other = tmp_path / "other"
    other.mkdir()
    import io
    import tarfile

    target = other / sdist.name
    with tarfile.open(sdist) as src, tarfile.open(target, "w:gz") as dst:
        for info in src.getmembers():
            data = src.extractfile(info) if info.isfile() else None
            raw = data.read() if data else b""
            if info.name.endswith("/PKG-INFO"):
                raw = raw.replace(b"\nVersion: ", b"\nVersion: 9.", 1)
                info.size = len(raw)
            dst.addfile(info, io.BytesIO(raw) if data else None)
    done = smoke(wheel, target)
    assert done.returncode != 0, done.stdout
    assert "does not match the wheel" in done.stdout + done.stderr


def test_smoke_fails_when_the_fixture_has_no_negative_control(tmp_path: Path) -> None:
    wheel, sdist = built()
    lines = (ROOT / "ci" / "acceptance_fixtures" / "quickstart.csv").read_text().splitlines()
    # Still 24 calls and the flagged endpoint, but the honoured control is renamed away.
    only_flagged = [ln.replace("acme/fp8", "cirrus/x") for ln in lines]
    fixture = tmp_path / "q.csv"
    fixture.write_text("\n".join(only_flagged) + "\n")
    done = subprocess.run(  # noqa: S603 - fixed argv
        [str(SCRIPT), str(wheel), str(sdist), str(fixture)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert done.returncode != 0, done.stdout
    assert "quickstart" in done.stdout
