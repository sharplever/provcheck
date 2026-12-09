"""A scripted aggregator for `probe` tests: one catalogue GET, numbered chat replies, generation
records that name the provider each call pinned. Synthetic data only; no network."""

from __future__ import annotations

import random
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest import mock

from provcheck import api
from provcheck.envelope import ProbeEnvelope
from provcheck.errors import RefusedError
from provcheck.money import NO_PAID_RELEASE, BoundProof, PaidPrerequisites
from provcheck.net.http import HttpResponse, TransportFailure
from provcheck.probe.run import _execute_probe
from provcheck.watch import run as watch_run
from tests.fixtures.http import Sent

MODEL = "labx/alpha-70b"
CATALOGUE_PATH = "/models/labx/alpha-70b/endpoints"
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
PROOF = BoundProof("Other", 64, 16, "synthetic")
VERIFIED = PaidPrerequisites(
    bounds={"Other": PROOF},
    routing_slug_verified=True,
    max_price_verified=True,
    identity_vocab_verified=True,
    schema_wrapper_verified=True,
)
GOOD = {"prompt": "0.000001", "completion": "0.000004"}
COST = Decimal("0.00001")
MISSING = HttpResponse(404, {"error": {"code": 404, "message": "not found"}})

ChatReply = Callable[[int, Mapping[str, Any]], HttpResponse | BaseException | None]
GenReply = Callable[[int, str], HttpResponse | None]


def ep(tag: str, provider: str | None, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tag": tag,
        "provider_name": provider,
        "service_tier": None,
        "quantization": "fp8",
        "max_completion_tokens": 1000,
        "pricing": GOOD,
        "supported_parameters": ["max_tokens", "reasoning", "response_format"],
    }
    out.update(kw)
    return out


def catalogue(*endpoints: dict[str, Any], model: str = MODEL) -> dict[str, Any]:
    return {
        "data": {"id": model, "architecture": {"tokenizer": "Other"}, "endpoints": list(endpoints)}
    }


def chat(
    rid: str,
    *,
    content: str = "Paris.",
    completion_tokens: int = 12,
    reasoning_tokens: int = 0,
    status: int = 200,
) -> HttpResponse:
    usage = {
        "prompt_tokens": 40,
        "completion_tokens": completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "cost": Decimal("0.00002"),
    }
    msg = {"role": "assistant", "content": content}
    body = {
        "id": rid,
        "model": MODEL,
        "usage": usage,
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
    }
    return HttpResponse(status, body)


def severe(rid: str) -> HttpResponse:
    """An answer whose reasoning share is above the severe threshold (reasoning was off)."""
    return chat(rid, completion_tokens=100, reasoning_tokens=60)


def gen(rid: str, provider: str | None, *, total_cost: Any = COST) -> HttpResponse:
    record = {
        "id": rid,
        "model": MODEL,
        "provider_name": provider,
        "service_tier": None,
        "is_byok": False,
        "total_cost": total_cost,
    }
    return HttpResponse(200, {"data": record})


class Net:
    """The aggregator: the catalogue GET answers `body` (or `catalogue_reply`), chat POSTs are
    numbered `gen-<prefix><n>` (`chat_reply(n, body)` may replace one), and each generation
    lookup names the provider the call pinned (`gen_reply(n, rid)` may replace one)."""

    def __init__(
        self,
        body: Mapping[str, Any],
        *,
        chat_reply: ChatReply | None = None,
        gen_reply: GenReply | None = None,
        catalogue_reply: HttpResponse | BaseException | None = None,
        prefix: str = "",
    ) -> None:
        self._prefix = prefix
        self._catalogue_path = f"/models/{body['data']['id']}/endpoints"
        self._model = body["data"]["id"]
        endpoints = body["data"]["endpoints"]
        self._providers = {e["tag"]: e.get("provider_name") for e in endpoints}
        self._body = body
        self._chat_reply = chat_reply
        self._gen_reply = gen_reply
        self._catalogue_reply = catalogue_reply
        self._tags: dict[str, str] = {}
        self.sent: list[Sent] = []
        self.closed = False

    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        self.sent.append(Sent("GET", path, params, None, {}))
        if path == self._catalogue_path:
            if isinstance(self._catalogue_reply, BaseException):
                raise self._catalogue_reply
            return self._catalogue_reply or HttpResponse(200, self._body)
        if path != "/generation":
            raise AssertionError("unscripted request")
        rid = (params or {})["id"]
        n = sum(s.path == "/generation" for s in self.sent)
        reply = self._gen_reply(n, rid) if self._gen_reply else None
        return reply if reply is not None else gen(rid, self._providers[self._tags[rid]])

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        self.sent.append(Sent("POST", path, None, body, dict(headers)))
        n = self.posts()
        rid = f"gen-{self._prefix}{n}"
        self._tags[rid] = body["provider"]["order"][0]
        reply = self._chat_reply(n, body) if self._chat_reply else None
        if isinstance(reply, BaseException):
            raise reply
        return reply if reply is not None else chat(rid)

    def close(self) -> None:
        self.closed = True

    def posts(self) -> int:
        return sum(s.method == "POST" for s in self.sent)

    def pinned(self) -> list[str]:
        return [s.body["provider"]["order"][0] for s in self.sent if s.body is not None]


TIMEOUT = TransportFailure("timeout")


class Clock:
    def __init__(self) -> None:
        self.reads = 0

    def __call__(self) -> datetime:
        self.reads += 1
        return NOW + timedelta(milliseconds=250 * self.reads)


def seeded() -> random.Random:
    return random.Random(3)  # noqa: S311 - a seeded test generator, not security


def probe(net: Net, *, model: str = MODEL, **kw: Any) -> ProbeEnvelope:
    """`api.probe` over `net`, verified prerequisites, a paid run under a 1 USD cap by default."""
    args: dict[str, Any] = dict(
        cap=Decimal(1),
        attribution=False,
        allow_byok=True,
        transport=net,
        prereq=VERIFIED,
        now=Clock(),
        rng=seeded(),
        sleep=lambda _s: None,
    )
    args.update(kw)
    return api.probe(model, **args)


def _refused(name: str, call: Callable[[], object], net: Net) -> None:
    try:
        call()
    except RefusedError as exc:
        if NO_PAID_RELEASE not in str(exc):
            raise AssertionError(f"{name} refuses for another reason: {exc}") from exc
    except Exception as exc:
        raise AssertionError(f"{name} no longer refuses a paid call: {type(exc).__name__}") from exc
    else:
        raise AssertionError(f"{name} no longer refuses a paid call")
    if net.posts():
        raise AssertionError(f"{name} sent a POST")


def _entries_refuse() -> None:
    """The unpatched public `probe` and watch liveness, given a valid synthetic paid setup
    (sufficient prerequisites, a cap, a scripted aggregator), refuse with the release reason
    before any POST."""
    paid: dict[str, Any] = dict(
        cap=Decimal(1),
        attribution=False,
        allow_byok=True,
        prereq=VERIFIED,
        now=Clock(),
        rng=seeded(),
        sleep=lambda _s: None,
    )
    body = catalogue(ep("acme/fp8", "acme"))
    net = Net(body)
    _refused("probe", lambda: api.probe(MODEL, transport=net, **paid), net)
    net = Net(body)
    with tempfile.TemporaryDirectory() as state:
        _refused(
            "watch",
            lambda: api.watch([MODEL], state=state, liveness=True, transport=net, **paid),
            net,
        )


@contextmanager
def below_paid_boundary() -> Iterator[None]:
    """Run the synthetic paid logic under the public entries: the paid runner's entry (which
    refuses every call in 0.1) is replaced, in the two modules that call it, by the logic below
    it. For tests and the examples builder only; the shipped code has no such switch."""
    if api.run_probe is _execute_probe and watch_run.run_probe is _execute_probe:
        yield  # already open (the outermost entry did the check)
        return
    _entries_refuse()  # a lost refusal must not be hidden by the replacement
    with (
        mock.patch.object(api, "run_probe", _execute_probe),
        mock.patch.object(watch_run, "run_probe", _execute_probe),
    ):
        yield
