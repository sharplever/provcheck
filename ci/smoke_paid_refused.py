"""Installed-wheel check: no public entry makes a paid call in 0.1.

Usage: python smoke_paid_refused.py --wheel PATH, with the Python of a venv where only that
wheel is installed (not the checkout). Every module file of the imported package is hashed
against the wheel's RECORD first; a stale or edited installation fails. The
network layer (`httpx.Client.send`) is replaced, so nothing leaves the machine; each case
passes verified-looking paid prerequisites and must be refused before any POST. Exits 0 only
if every refusal held with zero POST attempts; any other outcome exits 1.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import csv
import hashlib
import importlib.metadata
import io
import os
import sys
import sysconfig
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

import provcheck
from provcheck import api, cli
from provcheck.errors import RefusedError
from provcheck.money import NO_PAID_RELEASE, BoundProof, PaidPrerequisites
from provcheck.net.http import HttpResponse, HttpxTransport

MODEL = "labx/alpha-70b"
KEY = "sk-or-v1-" + "smoke0k" * 6
ENDPOINTS = f"/models/{MODEL}/endpoints"
CATALOGUE = {
    "data": {
        "id": MODEL,
        "architecture": {"tokenizer": "Other"},
        "endpoints": [
            {
                "tag": "acme/fp8",
                "provider_name": "acme",
                "service_tier": None,
                "quantization": "fp8",
                "max_completion_tokens": 1000,
                "pricing": {"prompt": "0.000001", "completion": "0.000004"},
                "supported_parameters": ["max_tokens", "reasoning", "response_format"],
            }
        ],
    }
}
PREREQ = PaidPrerequisites(
    bounds={"Other": BoundProof("Other", 64, 16, "synthetic")},
    routing_slug_verified=True,
    max_price_verified=True,
    identity_vocab_verified=True,
    schema_wrapper_verified=True,
)
PAID: dict[str, Any] = dict(
    cap=Decimal(1), attribution=False, allow_byok=True, prereq=PREREQ, sleep=lambda _s: None
)
requests: list[tuple[str, str]] = []


def _send(_client: httpx.Client, request: httpx.Request, **_kw: Any) -> httpx.Response:
    requests.append((request.method, request.url.path))
    if request.method == "GET" and request.url.path.endswith(ENDPOINTS):
        return httpx.Response(200, json=CATALOGUE, request=request)
    return httpx.Response(500, json={"error": "refused by the check"}, request=request)


def _posts() -> int:
    return sum(method == "POST" for method, _ in requests)


class ShippedWithPost(HttpxTransport):
    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        requests.append(("POST", path))
        return HttpResponse(200, {"id": "gen-x"})


class Unrelated:
    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        requests.append(("GET", path))
        return HttpResponse(200, CATALOGUE)

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        requests.append(("POST", path))
        return HttpResponse(200, {"id": "gen-x"})

    def close(self) -> None:
        pass


def _watch(state: str, **kw: Any) -> object:
    return api.watch([MODEL], state=state, liveness=True, **{**PAID, **kw})


def cases(state: str) -> dict[str, Callable[[], object]]:
    return {
        "probe, omitted transport": lambda: api.probe(MODEL, **PAID),
        "probe, explicit production transport": lambda: api.probe(
            MODEL, transport=HttpxTransport(api_key=KEY), **PAID
        ),
        "probe, subclass with post": lambda: api.probe(
            MODEL, transport=ShippedWithPost(api_key=KEY), **PAID
        ),
        "probe, unrelated class with post": lambda: api.probe(MODEL, transport=Unrelated(), **PAID),
        "watch liveness, omitted transport": lambda: _watch(os.path.join(state, "a")),
        "watch liveness, explicit transport": lambda: _watch(
            os.path.join(state, "b"), transport=HttpxTransport(api_key=KEY)
        ),
        "watch liveness, unrelated class": lambda: _watch(
            os.path.join(state, "c"), transport=Unrelated()
        ),
    }


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def location_problems() -> list[str]:
    """Whether `provcheck` was imported from this interpreter's installed site directory, as the
    files of an installed distribution, with nothing earlier on `sys.path` shadowing it."""
    problems: list[str] = []
    paths = sysconfig.get_paths()
    sites = {os.path.realpath(paths[k]) for k in ("purelib", "platlib")}
    package_dir = os.path.dirname(os.path.realpath(provcheck.__file__))
    if os.path.dirname(package_dir) not in sites:
        problems.append("provcheck is not imported from the interpreter's site directory")
    try:
        dist = importlib.metadata.distribution("provcheck")
    except importlib.metadata.PackageNotFoundError:
        problems.append("no installed distribution named provcheck")
    else:
        located = os.path.realpath(str(dist.locate_file("provcheck/__init__.py")))
        if located != os.path.realpath(provcheck.__file__):
            problems.append("the distribution's files are not the imported ones")
        if not any(str(f).replace("\\", "/") == "provcheck/__init__.py" for f in dist.files or ()):
            problems.append("the distribution does not list the package")
    site_index = next(
        (i for i, entry in enumerate(sys.path) if os.path.realpath(entry or ".") in sites),
        len(sys.path),
    )
    for entry in sys.path[:site_index]:
        if os.path.isfile(os.path.join(entry or ".", "provcheck", "__init__.py")):
            problems.append("a provcheck package earlier on sys.path shadows the installed one")
    return problems


def installed_matches(wheel: str) -> list[str]:
    """What differs between the imported package and the wheel's RECORD (empty: the installed
    files are exactly that wheel's): a missing or edited file, or an extra module file."""
    problems = location_problems()
    root = os.path.dirname(os.path.dirname(os.path.realpath(provcheck.__file__)))
    with zipfile.ZipFile(wheel) as zf:
        record = next(n for n in zf.namelist() if n.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(zf.read(record).decode("utf-8"))))
        listed = {row[0]: row[1] for row in rows if row and row[0].startswith("provcheck/")}
        for name, digest in listed.items():
            path = os.path.join(root, *name.split("/"))
            if not os.path.isfile(path):
                problems.append(f"missing: {name}")
            elif _digest(Path(path).read_bytes()) != digest or digest != _digest(zf.read(name)):
                problems.append(f"differs: {name}")
    package = os.path.join(root, "provcheck")
    for here, dirs, files in os.walk(package):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for file in files:
            rel = os.path.relpath(os.path.join(here, file), root).replace(os.sep, "/")
            if rel not in listed:
                problems.append(f"extra: {rel}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", required=True)
    wheel = parser.parse_args().wheel
    mismatch = installed_matches(wheel)
    if mismatch:
        print("FAIL: the imported provcheck is not the installed files of that wheel")
        print("\n".join(mismatch[:10]))
        return 1
    httpx.Client.send = _send  # type: ignore[method-assign,assignment]
    os.environ["OPENROUTER_API_KEY"] = KEY
    failed = 0
    with tempfile.TemporaryDirectory() as state:
        for name, call in cases(state).items():
            before = len(requests)
            try:
                call()
            except RefusedError as exc:
                held = _posts() == 0 and NO_PAID_RELEASE in str(exc)
            except Exception as exc:  # any other outcome is not the refusal
                print(f"FAIL: {name}: {type(exc).__name__} instead of a refusal")
                failed += 1
                continue
            else:
                held = False
            print(f"{'ok  ' if held else 'FAIL'}: {name} ({len(requests) - before} requests)")
            failed += not held
        # The command line, paid probe with prerequisites injected through its own seam.
        cli._SEAMS = cli.ProbeSeams(prereq=PREREQ, sleep=lambda _s: None)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli.main(["probe", MODEL, "--cap", "1", "--attribution", "off", "--allow-byok"])
        held = code == 2 and _posts() == 0 and NO_PAID_RELEASE in err.getvalue()
        print(f"{'ok  ' if held else 'FAIL'}: CLI probe, exit {code}")
        failed += not held
    print(f"POST attempts: {_posts()}")
    if _posts() or failed:
        print("FAIL")
        return 1
    print("ALL REFUSALS HELD")
    return 0


if __name__ == "__main__":
    sys.exit(main())
