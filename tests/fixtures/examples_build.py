"""The probe and watch examples, built from scripted aggregator replies; no network.

`examples/probe.json`, `examples/probe-dry-run.json` and `examples/watch.json` are the output of
`build()`, with the injected clock, the seeded generator and a fixed result id. A test compares
the files with a fresh build. To rewrite them after a change to the schema or the writer:

    uv run python -m tests.fixtures.examples_build

The paid probe and the watch liveness call run under an injected, verified set of paid
prerequisites, below the paid runner's entry (which refuses every call in 0.1): no installed
command can produce them.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from provcheck import api
from provcheck.envelope import Envelope
from provcheck.net.http import HttpResponse
from tests.fixtures.probenet import (
    MISSING,
    NOW,
    VERIFIED,
    Clock,
    Net,
    below_paid_boundary,
    catalogue,
    chat,
    ep,
    probe,
    seeded,
    severe,
)

NAMES = ("probe", "probe-dry-run", "watch")


def _result_id(index: int) -> str:
    return f"00000000-0000-4000-8000-{index:012d}"


def _reply(n: int, body: Mapping[str, Any]) -> HttpResponse | None:
    """bravo/bf16 reasons with reasoning switched off; acme/fp8 answers plainly."""
    if body["provider"]["order"][0] == "bravo/bf16":
        return severe(f"gen-{n}")
    return chat(f"gen-{n}")


def build() -> dict[str, Envelope]:
    with below_paid_boundary():
        return _build()


def _build() -> dict[str, Envelope]:
    body = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", quantization="bf16"))
    paid = probe(Net(body, chat_reply=_reply))
    dry = probe(Net(body), dry_run=True, cap=None)
    model = paid.payload.calls[0].model
    with tempfile.TemporaryDirectory() as state:
        api.watch([model], state=state, transport=Net(body), now=Clock())
        changed = catalogue(ep("acme/fp8", "acme", quantization="int4"), ep("cirrus/x", "cirrus"))
        watched = api.watch(
            [model],
            state=state,
            results=[paid],
            liveness=True,
            cap=Decimal(1),
            attribution=False,
            allow_byok=True,
            transport=Net(changed, chat_reply=lambda n, _b: MISSING if n == 1 else None),
            prereq=VERIFIED,
            now=lambda: NOW + timedelta(hours=1),
            sleep=lambda _s: None,
            rng=seeded(),
        )
    made = {"probe": paid, "probe-dry-run": dry, "watch": watched}
    return {
        name: env.model_copy(update={"result_id": _result_id(i)})
        for i, (name, env) in enumerate(made.items(), start=1)
    }


def main() -> None:
    target = Path(__file__).resolve().parents[2] / "examples"
    for name, env in build().items():
        text = json.dumps(env.model_dump(mode="json"), indent=2, ensure_ascii=True) + "\n"
        (target / f"{name}.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
