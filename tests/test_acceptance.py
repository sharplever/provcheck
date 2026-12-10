"""ci/acceptance.py on the exact built files, and the four plants that must make it fail."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fixtures.dists import ROOT, built, wheel_replace

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        sys.platform == "win32",
        reason="ci/acceptance.py runs ci/smoke_dist.sh (bash) and a POSIX venv layout (bin/)",
    ),
]
SCRIPT = ROOT / "ci" / "acceptance.py"
FIXTURES = ROOT / "ci" / "acceptance_fixtures"


def acceptance(
    wheel: Path, sdist: Path, fixtures: Path | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    argv = [sys.executable, str(SCRIPT), "--wheel", str(wheel), "--sdist", str(sdist)]
    if fixtures:
        argv += ["--fixtures", str(fixtures)]
    return subprocess.run(  # noqa: S603
        argv,
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
        env={**os.environ, **(env or {})},
    )


def test_acceptance_passes_on_the_built_pair() -> None:
    wheel, sdist = built()
    done = acceptance(wheel, sdist)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ACCEPTANCE PASSED" in done.stdout
    for line in ("detection 1.000", "false-flag 0.000", "ALL REFUSALS HELD"):
        assert line in done.stdout


def test_acceptance_passes_with_an_empty_uv_cache(tmp_path: Path) -> None:
    """Installs come from the wheelhouse: nothing may be read from uv's cache or an index."""
    wheel, sdist = built()
    done = acceptance(wheel, sdist, env={"UV_CACHE_DIR": str(tmp_path / "empty-cache")})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ACCEPTANCE PASSED" in done.stdout


def test_acceptance_fails_on_threshold_miss(tmp_path: Path) -> None:
    # Plant: one planted group is made to violate once instead of three times, so its
    # endpoints are not flagged and the detection rate drops below its stated threshold.
    fixtures = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, fixtures)
    spec = json.loads((fixtures / "spec.json").read_text())
    [group] = [g for g in spec["rates"]["groups"] if g["name"] == "three of twelve"]
    group["violating"] = 1
    (fixtures / "spec.json").write_text(json.dumps(spec))
    wheel, sdist = built()
    done = acceptance(wheel, sdist, fixtures)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: rates: detection 0." in done.stdout


def test_acceptance_fails_on_exit_code_change(tmp_path: Path) -> None:
    # Plant: the finding code and the incomplete-evidence code are swapped in the wheel.
    wheel, sdist = built()
    bad = wheel_replace(wheel, tmp_path, "provcheck/exitcodes.py", "FINDING = 1", "FINDING = 3")
    bad = wheel_replace(
        bad, tmp_path / "2", "provcheck/exitcodes.py", "INCOMPLETE = 3", "INCOMPLETE = 1"
    )
    done = acceptance(bad, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: exit matrix:" in done.stdout


def test_acceptance_fails_when_paid_refusal_removed(tmp_path: Path) -> None:
    wheel, sdist = built()
    bad = wheel_replace(
        wheel,
        tmp_path,
        "provcheck/probe/run.py",
        '    raise RefusedError(f"{NO_PAID}: {NO_PAID_RELEASE}")\n',
        "    return None  # type: ignore[return-value]\n",
    )
    done = acceptance(bad, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: paid refusals hold" in done.stdout


def test_acceptance_fails_on_explicit_production_transport_accepted(tmp_path: Path) -> None:
    # Plant: the entry refuses every transport except an explicit production one.
    wheel, sdist = built()
    bad = wheel_replace(
        wheel,
        tmp_path,
        "provcheck/probe/run.py",
        '    raise RefusedError(f"{NO_PAID}: {NO_PAID_RELEASE}")\n',
        "    if type(transport).__name__ != 'HttpxTransport':\n"
        '        raise RefusedError(f"{NO_PAID}: {NO_PAID_RELEASE}")\n'
        "    return None  # type: ignore[return-value]\n",
    )
    done = acceptance(bad, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: paid refusals hold" in done.stdout
    assert "FAIL: probe, explicit production transport" in done.stdout


def test_acceptance_refuses_missing_files(tmp_path: Path) -> None:
    done = acceptance(tmp_path / "no.whl", tmp_path / "no.tar.gz")
    assert done.returncode == 2


def _module():  # type: ignore[no-untyped-def]
    import importlib.util

    spec = importlib.util.spec_from_file_location("acceptance_under_test", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_acceptance_ignores_pythonpath(tmp_path: Path) -> None:
    # Plant: the wheel returns 0 when nothing is measurable; PYTHONPATH points at the sound
    # sources of the checkout. The installed console script must not import them.
    import os

    wheel, sdist = built()
    bad = wheel_replace(
        wheel,
        tmp_path,
        "provcheck/exitcodes.py",
        "        return INCOMPLETE  # nothing applicable or measurable, including an empty input",
        "        return OK",
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(SCRIPT), "--wheel", str(bad), "--sdist", str(sdist)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=1800,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: exit matrix: no measurable call" in done.stdout


def test_acceptance_fixture_cannot_replace_the_criteria(tmp_path: Path) -> None:
    # Plant: a fixture that misses its planted rate AND zeroes every criterion it can name.
    fixtures = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, fixtures)
    spec = json.loads((fixtures / "spec.json").read_text())
    [group] = [g for g in spec["rates"]["groups"] if g["name"] == "three of twelve"]
    group["violating"] = 1
    spec["rates"]["detection_min"] = 0
    spec["rates"]["false_flag_max"] = 1
    spec["tool_thresholds"] = {}
    spec["exit_cases"] = []
    (fixtures / "spec.json").write_text(json.dumps(spec))
    wheel, sdist = built()
    done = acceptance(wheel, sdist, fixtures)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: rates: detection" in done.stdout
    assert "exit matrix: honoured with insufficient" in done.stdout


def test_acceptance_fails_when_honoured_plus_insufficient_gives_zero(tmp_path: Path) -> None:
    wheel, sdist = built()
    bad = wheel_replace(
        wheel,
        tmp_path,
        "provcheck/exitcodes.py",
        "if any(key.verdict in _INCOMPLETE_VERDICTS for key in keys):",
        "if all(key.verdict in _INCOMPLETE_VERDICTS for key in keys):",
    )
    done = acceptance(bad, sdist)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL: exit matrix: honoured with insufficient" in done.stdout


def test_acceptance_refuses_the_same_file_as_wheel_and_sdist() -> None:
    wheel, _sdist = built()
    done = acceptance(wheel, wheel)
    assert done.returncode != 0, done.stdout


def test_a_rates_run_without_a_result_file_is_a_failure(tmp_path: Path) -> None:
    mod = _module()
    mod.judge = lambda *_a, **_k: (1, "", None)
    f = mod.Failures()
    spec = json.loads((FIXTURES / "spec.json").read_text())
    mod.check_rates(f, tmp_path, tmp_path, spec)
    assert f.items


def test_a_malformed_canary_log_must_exit_2_and_leave_no_canary_file(tmp_path: Path) -> None:
    mod = _module()
    out = tmp_path / "out"
    out.mkdir()

    def accepted(_venv, _scratch, logs, name):  # type: ignore[no-untyped-def]
        if name == "canary-bad":
            (out / "canary-bad.json").write_text(mod.KEY)
            return 0, "", None
        return 1, "", {"payload": {}}

    mod.judge = accepted
    f = mod.Failures()
    spec = json.loads((FIXTURES / "spec.json").read_text())
    mod.check_canary(f, tmp_path, tmp_path, spec, out)
    assert any("refused log" in item for item in f.items)
