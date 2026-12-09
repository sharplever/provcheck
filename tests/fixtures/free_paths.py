"""The free paths' output (check, select, report, a dry-run probe), captured as text, so a test
can hold it byte-identical across changes to the paid runner. Offline; synthetic data only.

To rewrite the goldens after an intended change to the output:

    uv run python -m tests.fixtures.free_paths
"""

from __future__ import annotations

import contextlib
import io
import re
from datetime import date
from pathlib import Path
from typing import Any
from unittest import mock

from provcheck import api, cli
from tests.fixtures.probenet import MODEL, Clock, Net, catalogue, ep, seeded

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "vectors" / "free-paths"


_VOLATILE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z"
)


def _cli(*argv: str) -> str:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    text = f"exit {code}\n--- stdout\n{out.getvalue()}--- stderr\n{err.getvalue()}"
    return _VOLATILE.sub("<volatile>", text)  # fresh result ids and run times


REPORT_DAY = date(2026, 12, 1)


def _report(*argv: str) -> str:
    """`report` on a pinned day, so the example policy's age does not depend on the real clock."""
    with mock.patch.object(cli, "_SEAMS", cli.ProbeSeams(today=lambda: REPORT_DAY)):
        return _cli("report", *argv)


def _dry_probe(*extra: str) -> str:
    net = Net(catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", quantization="bf16")))
    seams = cli.ProbeSeams(now=Clock(), rng=seeded(), sleep=lambda _s: None)
    with (
        mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "sk-or-v1-" + "fr33" * 8}),
        mock.patch.object(api, "HttpxTransport", lambda *, api_key: net),
        mock.patch.object(cli, "_SEAMS", seams),
    ):
        text = _cli("probe", MODEL, "--dry-run", *extra)
    return text + f"posts {net.posts()}\n"


def collect() -> dict[str, str]:
    ex = ROOT / "examples"
    logs = str(ex / "logs" / "quickstart.csv")
    cases: dict[str, Any] = {
        "check-text": lambda: _cli("check", logs),
        "check-json": lambda: _cli("check", logs, "--json", "-"),
        "select-text": lambda: _cli(
            "select", str(ex / "check.json"), "--need", "reasoning-off,max-tokens"
        ),
        "select-json": lambda: _cli(
            "select", str(ex / "check.json"), "--need", "json", "--json", "-"
        ),
        "report-md": lambda: _report(
            str(ex / "check.json"), "--public", "--policy", str(ex / "policy.toml")
        ),
        "report-json": lambda: _report(
            str(ex / "check.json"),
            "--public",
            "--policy",
            str(ex / "policy.toml"),
            "--json",
            "-",
        ),
        "probe-dry-text": lambda: _dry_probe(),
        "probe-dry-json": lambda: _dry_probe("--json", "-"),
    }
    return {name: run() for name, run in cases.items()}


def main() -> None:
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for name, text in collect().items():
        (GOLDEN / f"{name}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
