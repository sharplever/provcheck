"""A scripted `Transport`: replies come from a script, every request is recorded."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from provcheck.net.http import HttpResponse


@dataclass(frozen=True)
class Sent:
    method: str
    path: str
    params: Mapping[str, str] | None
    body: Mapping[str, Any] | None
    headers: Mapping[str, str]


class FakeTransport:
    """`script` maps (METHOD, path) to the replies for that request, consumed in order; an
    exception in the list (a `TransportFailure`, or a `KeyboardInterrupt` standing in for Ctrl-C)
    is raised. A request with no scripted reply fails the test."""

    def __init__(self, script: Mapping[tuple[str, str], Sequence[HttpResponse | BaseException]]):
        self._script = {key: list(replies) for key, replies in script.items()}
        self.sent: list[Sent] = []
        self.closed = False

    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        return self._reply(Sent("GET", path, params, None, {}))

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        return self._reply(Sent("POST", path, None, body, dict(headers)))

    def close(self) -> None:
        self.closed = True

    def _reply(self, sent: Sent) -> HttpResponse:
        self.sent.append(sent)
        replies = self._script.get((sent.method, sent.path))
        if not replies:
            raise AssertionError(f"unscripted request: {sent.method} {sent.path}")
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply
