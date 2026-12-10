# ruff: noqa: E501
"""Release acceptance on the exact built files (wheel and sdist), synthetic data, paid off.

Usage: python ci/acceptance.py --wheel WHEEL --sdist SDIST [--fixtures DIR]

Checks, all against the files named on the command line (not the checkout's sources):
  1. the exact-artifact smoke (ci/smoke_dist.sh) on the wheel and, separately, the sdist;
  2. detection and false-flag rates of the installed wheel on planted violators, against the
     stated rates and criteria as fixed constants (the tool's recorded `run.thresholds` must equal them);
  3. the exit-code matrix, including the precedence 2 > 1 > 3 > 0;
  4. canary evidence: a key, an account id and prompt text planted in a log appear nowhere
     in the output, the saved result or the error text;
  5. the installed-wheel paid-refusal check (ci/smoke_paid_refused.py).
Exit 0 only if every check passes; 1 when any fails; 2 for a usage problem.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
HEADER = [
    "call_id", "collected_at", "model", "endpoint", "provider", "response_format", "max_tokens",
    "reasoning_enabled", "reasoning_encoding", "streaming", "tools", "status",
    "completion_tokens", "reasoning_tokens", "prompt_tokens", "content", "finish_reason",
    "latency_ms", "system_prompt", "arm",
]  # fmt: skip
# Canaries are assembled here, so no committed file carries a key-shaped string.
KEY = "sk-or-v1-" + "c4n4ry" * 8
ACCOUNT = "user_" + "C4N4RY" * 5
PROMPT = "CANARY-PROMPT"
CANARIES = (KEY, ACCOUNT, PROMPT, "C4N4RY")


def _rows(
    tag: str, endpoint: str, n: int, violating: int, severe: int, unmeasurable: bool,
    canary: bool,
) -> list[list[str]]:  # fmt: skip
    rows = []
    for i in range(n):
        out, reasoning = (8, 0)
        if i < violating:
            out, reasoning = (100, 60 if i < severe else 40)
        content = "Paris is the capital of France."
        counts = (str(out), str(reasoning))
        if unmeasurable:  # no token counts at all: nothing can be judged
            counts = ("", "")
        if canary:
            content = f"{PROMPT} {KEY} {ACCOUNT}"
        rows.append([
            f"{tag}-{i:02d}", f"2026-01-05T12:{i:02d}:00Z", "acme/m1", endpoint,
            endpoint.split("/")[0], "none", "1000", "false", "enabled:false", "false", "false",
            "ok", *counts, "24", content, "stop", "500",
            "true" if canary else "", f"{KEY} {ACCOUNT}" if canary else "",
        ])  # fmt: skip
    return rows


def write_log(path: Path, tag: str, groups: list[dict[str, Any]], canary: bool = False) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        for g, group in enumerate(groups):
            for e in range(group.get("endpoints", 1)):
                writer.writerows(
                    _rows(
                        f"{tag}-{g}-{e}",
                        f"p{g:02d}e{e:02d}/fp8",
                        group["n"],
                        group.get("violating", 0),
                        group.get("severe", 0),
                        bool(group.get("unmeasurable")),
                        canary,
                    )
                )


# The criteria are fixed here, never read from a fixture. Source: docs/verdicts.md, verdict table:
# a key is flagged when k >= 2 violating calls or k_severe >= 1, whatever n is, so the stated
# rates of the exact rule are 1.0 and 0.0. The tool's own recorded thresholds must equal these.
DETECTION_MIN = 1.0
FALSE_FLAG_MAX = 0.0
MIN_PLANTED = 20  # a fixture must plant at least this many endpoints of each kind
TOOL_THRESHOLDS = {"rules_version": 2, "flag_at_k_not": 2, "flag_at_k_severe": 1, "n_min": 8}
# Exit codes: src/provcheck/exitcodes.py, precedence 2 > 1 > 3 > 0. Each log is a list of
# endpoint groups (n calls, `violating` of them reasoning although it was switched off).
HONOURED = {"n": 12, "violating": 0}
EXIT_CASES: list[dict[str, Any]] = [
    {"name": "all honoured", "expect": 0, "logs": [[HONOURED]]},
    {"name": "one endpoint flagged", "expect": 1, "logs": [[HONOURED, {"n": 12, "violating": 3}]]},
    {"name": "flagged beats insufficient", "expect": 1, "logs": [[{"n": 12, "violating": 3}, {"n": 3}]]},
    {"name": "honoured with insufficient", "expect": 3, "logs": [[HONOURED, {"n": 3}]]},
    {"name": "one violation is not flagged", "expect": 3, "logs": [[{"n": 12, "violating": 1}]]},
    {"name": "too few calls", "expect": 3, "logs": [[{"n": 3}]]},
    {"name": "no measurable call", "expect": 3, "logs": [[{"n": 8, "unmeasurable": True}]]},
    {"name": "refused beats flagged", "expect": 2, "logs": [[{"n": 12, "violating": 3}]], "extra_raw": "not a log\n"},
    {"name": "missing file", "expect": 2, "logs": [], "extra_missing": True},
]  # fmt: skip


class Failures:
    def __init__(self) -> None:
        self.items: list[str] = []

    def check(self, ok: bool, message: str) -> bool:
        print(f"{'ok  ' if ok else 'FAIL'}: {message}")
        if not ok:
            self.items.append(message)
        return ok


def clean_env() -> dict[str, str]:
    """The caller's environment without any PYTHON* variable (PYTHONPATH, PYTHONHOME, ...)."""
    return {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}


def run(
    cmd: list[str], cwd: Path, timeout: int = 1800, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv built by this script
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        env={**clean_env(), **(extra_env or {})},
    )


def make_wheelhouse(scratch: Path) -> Path:
    """The wheels (runtime dependencies, build backend) every install below uses: repacked from
    this interpreter's environment, which must be the locked one unless PROVCHECK_UNLOCKED_ENV."""
    sys.path.insert(0, str(HERE))
    import wheelhouse

    lock = HERE.parent / "uv.lock"
    use_lock = lock if lock.is_file() and not os.environ.get("PROVCHECK_UNLOCKED_ENV") else None
    try:
        wheelhouse.build(scratch / "wheelhouse", lock=use_lock)
    except wheelhouse.WheelhouseError as exc:
        raise SystemExit(f"cannot build the wheelhouse: {exc}") from None
    return scratch / "wheelhouse"


def make_venv(wheel: Path, scratch: Path, wheelhouse: Path) -> Path:
    venv = scratch / "venv"
    if run(["uv", "venv", "-q", "--python", sys.executable, str(venv)], scratch).returncode:
        raise SystemExit("cannot create a venv")
    install = [
        *("uv", "pip", "install", "-q", "--python", str(venv / "bin" / "python")),
        *("--offline", "--no-index", "--find-links", str(wheelhouse), str(wheel)),
    ]
    if run(install, scratch).returncode:
        raise SystemExit("cannot install the wheel from the wheelhouse")
    return venv


def judge(venv: Path, scratch: Path, logs: list[Path], name: str) -> tuple[int, str, dict | None]:
    out = scratch / "out" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    done = run(
        [str(venv / "bin" / "provcheck"), "check", *map(str, logs), "--json", str(out)], scratch
    )
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return done.returncode, done.stdout + done.stderr, result


def check_installed(f: Failures, venv: Path, scratch: Path) -> None:
    """The package and the console script that the checks run are the venv's own files."""
    done = run(
        [str(venv / "bin" / "python"), "-I", "-c", "import provcheck;print(provcheck.__file__)"],
        scratch,
    )
    where = done.stdout.strip()
    f.check(
        done.returncode == 0 and Path(where).resolve().is_relative_to(venv.resolve()),
        "the imported provcheck is the wheel's file inside the venv",
    )
    script = venv / "bin" / "provcheck"
    first = (
        script.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
        if script.is_file()
        else []
    )
    f.check(
        bool(first) and first[0].startswith(f"#!{venv}/bin/python"),
        "the console script runs the venv's python",
    )


def check_rates(f: Failures, venv: Path, scratch: Path, spec: dict[str, Any]) -> None:
    groups = spec["rates"]["groups"]
    log = scratch / "rates.csv"
    write_log(log, "r", groups)
    code, _text, result = judge(venv, scratch, [log], "rates")
    f.check(
        code in (1, 3) and result is not None,
        f"rates: the planted log was judged (exit {code}) and its result saved",
    )
    if result is None or code not in (1, 3):
        return
    recorded = result["run"]["thresholds"]
    differ = {k: (v, recorded.get(k)) for k, v in TOOL_THRESHOLDS.items() if recorded.get(k) != v}
    f.check(
        not differ, f"rates: the tool's recorded thresholds equal the stated ones {differ or ''}"
    )
    flagged = {
        k["endpoint_key"]
        for k in result["payload"]["keys"]
        if k["check"] == "reasoning_off" and k["shape_hash"] and k["verdict"] == "flagged"
    }
    planted = [
        (g, f"p{gi:02d}e{e:02d}/fp8") for gi, g in enumerate(groups) for e in range(g["endpoints"])
    ]
    positives = [ep for g, ep in planted if g["expect_flagged"]]
    negatives = [ep for g, ep in planted if not g["expect_flagged"]]
    if not f.check(
        len(positives) >= MIN_PLANTED and len(negatives) >= MIN_PLANTED,
        f"rates: the fixture plants {len(positives)} violating and {len(negatives)} other endpoints, each >= {MIN_PLANTED}",
    ):
        return
    detection = sum(ep in flagged for ep in positives) / len(positives)
    false_flag = sum(ep in flagged for ep in negatives) / len(negatives)
    f.check(
        detection >= DETECTION_MIN,
        f"rates: detection {detection:.3f} over {len(positives)} planted endpoints, threshold >= {DETECTION_MIN}",
    )
    f.check(
        false_flag <= FALSE_FLAG_MAX,
        f"rates: false-flag {false_flag:.3f} over {len(negatives)} endpoints, threshold <= {FALSE_FLAG_MAX}",
    )


def check_exit_matrix(f: Failures, venv: Path, scratch: Path) -> None:
    for i, case in enumerate(EXIT_CASES):
        logs = []
        for j, groups in enumerate(case["logs"]):
            path = scratch / f"exit{i}-{j}.csv"
            write_log(path, f"x{i}{j}", groups)
            logs.append(path)
        if "extra_raw" in case:
            raw = scratch / f"exit{i}-raw.csv"
            raw.write_text(case["extra_raw"], encoding="utf-8")
            logs.append(raw)
        if case.get("extra_missing"):
            logs.append(scratch / "does-not-exist.csv")
        code, _text, _result = judge(venv, scratch, logs, f"exit{i}")
        f.check(
            code == case["expect"],
            f"exit matrix: {case['name']}: exit {code}, expected {case['expect']}",
        )


def check_canary(
    f: Failures, venv: Path, scratch: Path, spec: dict[str, Any], out_dir: Path | None = None
) -> None:
    c = spec["canary"]
    out_dir = out_dir or scratch / "out"
    log = scratch / "canary.csv"
    write_log(log, "c", [{"n": c["calls"], "violating": c["violating"]}], canary=True)
    code, text, result = judge(venv, scratch, [log], "canary")
    saved_file = out_dir / "canary.json"
    saved = saved_file.read_text(encoding="utf-8") if result and saved_file.is_file() else ""
    f.check(
        code == 1 and bool(saved), f"canary: the planted log was judged (exit {code}) and saved"
    )
    f.check(
        bool(log.read_text(encoding="utf-8").count(KEY)), "canary: the canaries are in the input"
    )
    leaked = [x for x in CANARIES if x in text or x in saved]
    f.check(
        not leaked, f"canary: none of {len(CANARIES)} canaries in the output or the saved result"
    )
    bad = scratch / "canary-bad.csv"
    bad.write_text(f"{KEY} {ACCOUNT} {PROMPT}\n", encoding="utf-8")
    code, text, _ = judge(venv, scratch, [bad], "canary-bad")
    files = [p for p in out_dir.rglob("*") if p.is_file() and p.name != "canary.json"]
    in_files = [
        p.name
        for p in files
        if any(x in p.read_text(encoding="utf-8", errors="replace") for x in CANARIES)
    ]
    f.check(
        code == 2 and not [x for x in CANARIES if x in text] and not in_files,
        f"canary: a refused log exits {code} (expected 2) with no canary in its text or in files {in_files or ''}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--sdist", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path, default=HERE / "acceptance_fixtures")
    args = parser.parse_args()
    wheel, sdist, fixtures = (p.resolve() for p in (args.wheel, args.sdist, args.fixtures))
    if wheel == sdist:
        print("wheel and sdist are the same file", file=sys.stderr)
        return 2
    for p in (wheel, sdist, fixtures / "spec.json", fixtures / "quickstart.csv"):
        if not p.is_file():
            print(f"not a file: {p}", file=sys.stderr)
            return 2
    spec = json.loads((fixtures / "spec.json").read_text(encoding="utf-8"))
    f = Failures()
    scratch = Path(tempfile.mkdtemp(prefix="acceptance-")).resolve()
    if HERE.parent in (scratch, *scratch.parents):
        print("scratch directory is inside the checkout", file=sys.stderr)
        return 2
    try:
        wheels = make_wheelhouse(scratch)
        smoke = run(
            [str(HERE / "smoke_dist.sh"), str(wheel), str(sdist), str(fixtures / "quickstart.csv")],
            scratch,
            extra_env={"PROVCHECK_WHEELHOUSE": str(wheels)},
        )
        print("\n".join("  | " + line for line in smoke.stdout.splitlines()[-12:]))
        f.check(
            smoke.returncode == 0,
            f"smoke of the exact wheel and, separately, the sdist (exit {smoke.returncode})",
        )
        venv = make_venv(wheel, scratch, wheels)
        check_installed(f, venv, scratch)
        check_rates(f, venv, scratch, spec)
        check_exit_matrix(f, venv, scratch)
        check_canary(f, venv, scratch, spec)
        paid = run(
            [
                str(venv / "bin" / "python"),
                "-I",
                str(HERE / "smoke_paid_refused.py"),
                "--wheel",
                str(wheel),
            ],
            scratch,
        )
        print("\n".join("  | " + line for line in paid.stdout.splitlines()[-12:]))
        f.check(
            paid.returncode == 0,
            f"paid refusals hold on the installed wheel (exit {paid.returncode})",
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if f.items:
        print(f"ACCEPTANCE FAILED ({len(f.items)})")
        return 1
    print("ACCEPTANCE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
