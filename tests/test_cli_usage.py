from __future__ import annotations

import subprocess
import sys

import pytest

from provcheck import __version__, cli


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize(
    ("argv", "named", "pointer"),
    [
        ((), "no command given", "provcheck --help"),
        (("check",), "no LOG given", "provcheck check --help"),
        (("nosuchcommand", "x"), "unknown command", "provcheck --help"),
        (("select", "r.json"), "missing --need", "provcheck select --help"),
        (("report", "r.json", "--public"), "missing --policy", "provcheck report --help"),
    ],
)
def test_usage_error_names_what_is_wrong(
    capsys: pytest.CaptureFixture[str], argv: tuple[str, ...], named: str, pointer: str
) -> None:
    code, out, err = _run(capsys, *argv)
    assert code == 2
    assert out == ""
    assert named in err
    assert f"see {pointer}" in err
    assert err.count("\n") == 1


def test_usage_error_never_echoes_user_data(capsys: pytest.CaptureFixture[str]) -> None:
    _, _, err = _run(capsys, "nosuchcommand", "/secret/path/CANARY.csv")
    assert "nosuchcommand" not in err and "CANARY" not in err and "/secret" not in err
    _, _, err = _run(capsys, "select", "/secret/CANARY.json", "--bogus", "CANARYVALUE")
    assert "CANARY" not in err and "/secret" not in err and "bogus" not in err


def test_python_dash_m_prints_the_version() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "provcheck", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"provcheck {__version__}"
