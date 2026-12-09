"""Shared fixtures: every test, and every process a test starts, runs without the network.

In this process, socket connects (TCP and UDP), sends to an address and name lookups raise;
Unix-domain sockets stay usable. Every subprocess gets an environment that does the same for
a Python child (`tests/netblock/sitecustomize.py` first on PYTHONPATH), keeps uv and pip
offline and points proxies at a host that does not exist.
"""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest

NETBLOCK = Path(__file__).resolve().parent / "netblock"
_NO_PROXY = "http://proxy.invalid:9"
_OFFLINE_ENV = {
    "UV_OFFLINE": "1",
    "PIP_NO_INDEX": "1",
    "HTTP_PROXY": _NO_PROXY,
    "HTTPS_PROXY": _NO_PROXY,
    "ALL_PROXY": _NO_PROXY,
    "http_proxy": _NO_PROXY,
    "https_proxy": _NO_PROXY,
    "all_proxy": _NO_PROXY,
    "NO_PROXY": "",
    "no_proxy": "",
}


def _blocked(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise RuntimeError("network disabled in tests")


def _guard(method: Any) -> Any:
    def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
        if self.family == getattr(socket, "AF_UNIX", None):
            return method(self, *args, **kwargs)
        raise RuntimeError("network disabled in tests")

    return guarded


def isolated_env(env: dict[str, str] | None) -> dict[str, str]:
    """`env` (default: this process's) for a child that must not reach the network."""
    out = dict(os.environ if env is None else env)
    out.update(_OFFLINE_ENV)
    previous = out.get("PYTHONPATH")
    out["PYTHONPATH"] = os.pathsep.join(p for p in (str(NETBLOCK), previous) if p)
    return out


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("connect", "connect_ex", "sendto", "sendmsg"):
        if hasattr(socket.socket, name):
            monkeypatch.setattr(socket.socket, name, _guard(getattr(socket.socket, name)))
    for name in (
        "create_connection",
        "getaddrinfo",
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
    ):
        monkeypatch.setattr(socket, name, _blocked)

    original = subprocess.Popen.__init__

    def popen(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
        if len(args) > 10:  # env passed positionally: not supported here, refuse loudly
            raise RuntimeError("pass env to subprocesses by keyword in tests")
        kwargs["env"] = isolated_env(kwargs.get("env"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", popen)
    yield


@pytest.fixture(autouse=True)
def synthetic_paid_below_boundary(request: pytest.FixtureRequest) -> Iterator[None]:
    """A module marked `below_paid_boundary` runs the synthetic paid logic under the public
    entries, with the paid runner's entry (refusing in 0.1) replaced by the logic below it."""
    if request.node.get_closest_marker("below_paid_boundary") is None:
        yield
        return
    from tests.fixtures.probenet import below_paid_boundary

    with below_paid_boundary():
        yield
