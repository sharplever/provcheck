from __future__ import annotations

import socket
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import provcheck

ROOT = Path(__file__).resolve().parent.parent


def test_version() -> None:
    assert provcheck.__version__ == "0.1.0"


def test_tool_error_exported() -> None:
    from provcheck import CapError, InputError, RefusedError, StateError, ToolError

    for sub in (InputError, RefusedError, CapError, StateError):
        assert issubclass(sub, ToolError)
    assert issubclass(ToolError, Exception)


HOST = "provcheck.invalid"  # never resolved: every route below is blocked first


def test_no_network() -> None:
    blocked = pytest.raises(RuntimeError, match="network disabled in tests")
    with socket.socket() as s, blocked:
        s.connect((HOST, 9))
    with socket.socket() as s, pytest.raises(RuntimeError, match="network disabled in tests"):
        s.connect_ex((HOST, 9))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        with pytest.raises(RuntimeError, match="network disabled in tests"):
            s.sendto(b"x", (HOST, 9))
        with pytest.raises(RuntimeError, match="network disabled in tests"):
            s.connect((HOST, 9))
    for lookup in (socket.getaddrinfo, socket.gethostbyname, socket.gethostbyname_ex):
        with pytest.raises(RuntimeError, match="network disabled in tests"):
            lookup(HOST, 80) if lookup is socket.getaddrinfo else lookup(HOST)  # type: ignore[operator]
    with pytest.raises(RuntimeError, match="network disabled in tests"):
        socket.create_connection((HOST, 9))


def test_subprocesses_have_no_network_either() -> None:
    import subprocess
    import sys

    child = (
        "import socket\n"
        "for f in (lambda: socket.create_connection(('provcheck.invalid', 9)),\n"
        "          lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)"
        ".sendto(b'x', ('provcheck.invalid', 9)),\n"
        "          lambda: socket.gethostbyname('provcheck.invalid')):\n"
        "    try:\n"
        "        f()\n"
        "    except RuntimeError as e:\n"
        "        assert 'network disabled' in str(e)\n"
        "    else:\n"
        "        raise SystemExit(1)\n"
        "import os\n"
        "assert os.environ['UV_OFFLINE'] == '1' and os.environ['PIP_NO_INDEX'] == '1'\n"
        "assert os.environ['HTTPS_PROXY'].startswith('http://proxy.invalid')\n"
    )
    done = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True)  # noqa: S603 - fixed code
    assert done.returncode == 0, done.stderr


def test_pyproject() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["requires-python"] == ">=3.11"
    classifiers = {c for c in project["classifiers"] if c.startswith("Programming Language")}
    expected = {f"Programming Language :: Python :: 3.{m}" for m in range(11, 16)}
    assert expected <= classifiers
    deps = {Requirement(d).name: Requirement(d) for d in project["dependencies"]}
    assert set(deps) == {"pydantic", "httpx"}
    assert str(deps["pydantic"].specifier) == str(Requirement("pydantic>=2.7,<3").specifier)
    assert str(deps["httpx"].specifier) == str(Requirement("httpx>=0.27,<1").specifier)
    extra = [Requirement(d) for d in project["optional-dependencies"]["schema"]]
    assert [r.name for r in extra] == ["jsonschema"]
    assert extra[0].specifier == Requirement("jsonschema>=4.18,<5").specifier
    assert project["scripts"] == {"provcheck": "provcheck.cli:main"}
