"""Loaded by every Python child process a test starts (the test fixture puts this directory
first on PYTHONPATH): the child has no network either. Unix-domain sockets stay usable."""

from __future__ import annotations

import socket
from typing import Any, NoReturn


def _blocked(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise RuntimeError("network disabled in tests")


def _guard(method: Any) -> Any:
    def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
        if self.family == getattr(socket, "AF_UNIX", None):
            return method(self, *args, **kwargs)
        raise RuntimeError("network disabled in tests")

    return guarded


for _name in ("connect", "connect_ex", "sendto", "sendmsg"):
    if hasattr(socket.socket, _name):
        setattr(socket.socket, _name, _guard(getattr(socket.socket, _name)))
for _name in (
    "create_connection",
    "getaddrinfo",
    "gethostbyname",
    "gethostbyname_ex",
    "gethostbyaddr",
):
    setattr(socket, _name, _blocked)
