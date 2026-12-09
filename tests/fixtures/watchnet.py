"""Several scripted aggregators (one `Net` per model) behind one transport, for `watch` tests.
Synthetic data only; no network."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from provcheck.net.http import HttpResponse
from tests.fixtures.http import Sent
from tests.fixtures.probenet import Net


def _as_model(resp: HttpResponse, model: str, *, wrapped: bool) -> HttpResponse:
    """`resp` naming `model` (the `Net` replies name the default model)."""
    body = resp.body
    if not isinstance(body, dict):
        return resp
    if wrapped:
        data = body.get("data")
        if not isinstance(data, dict) or "model" not in data:
            return resp
        return HttpResponse(resp.status, {**body, "data": {**data, "model": model}})
    if "model" not in body:
        return resp
    return HttpResponse(resp.status, {**body, "model": model})


class Router:
    """Routes a catalogue GET by its path, a chat POST by its model and a generation lookup
    by the id the POST was given; every request is also recorded here, in order. Chat and
    generation replies name the routed model."""

    def __init__(self, *nets: Net) -> None:
        self.nets = list(nets)
        self.sent: list[Sent] = []
        self.closed = False

    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        self.sent.append(Sent("GET", path, params, None, {}))
        for net in self.nets:
            if path == net._catalogue_path:
                return net.get(path, params=params)
        rid = (params or {}).get("id")
        for net in self.nets:
            if rid in net._tags:
                return _as_model(net.get(path, params=params), net._model, wrapped=True)
        raise AssertionError("unscripted request")

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        self.sent.append(Sent("POST", path, None, body, dict(headers)))
        for net in self.nets:
            if body["model"] == net._model:
                return _as_model(net.post(path, body, headers=headers), net._model, wrapped=False)
        raise AssertionError("unscripted request")

    def close(self) -> None:
        self.closed = True

    def posts(self) -> int:
        return sum(s.method == "POST" for s in self.sent)

    def pinned(self) -> list[tuple[str, str]]:
        return [(s.body["model"], s.body["provider"]["order"][0]) for s in self.sent if s.body]


def lock_free(state_dir: Any) -> bool:
    """Whether a `watch` lock on `state_dir` can be taken now (the lock file may exist: only a
    live holder refuses)."""
    from provcheck.errors import StateError
    from provcheck.watch.state import LOCKED, StateDir

    try:
        with StateDir(state_dir).lock():
            return True
    except StateError as exc:
        if str(exc) != LOCKED:
            raise
        return False
