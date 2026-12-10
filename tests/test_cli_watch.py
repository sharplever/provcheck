"""`provcheck watch` on the command line: quiet runs, the exit matrix, output paths, write and
commit failures, interrupts around the commit point, and the cron wrapper. Offline."""

from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck import api, cli
from provcheck import io as pio
from provcheck.envelope import WatchEnvelope
from provcheck.errors import ToolError
from provcheck.money import SHIPPED_PREREQUISITES
from provcheck.watch.state import LOCK_FILE, STATE_FILE, StateDir
from tests.fixtures.csvlog import write_csv
from tests.fixtures.probenet import (
    MISSING,
    MODEL,
    NOW,
    VERIFIED,
    Clock,
    Net,
    catalogue,
    ep,
    seeded,
)
from tests.fixtures.synth import make_calls
from tests.fixtures.watchnet import lock_free

pytestmark = pytest.mark.below_paid_boundary

ROOT = Path(__file__).resolve().parent.parent
CRON = ROOT / "examples" / "watch-cron.sh"
KEY = "sk-or-v1-" + "c4n4ry" * 8
ONE = catalogue(ep("acme/fp8", "acme"))
PRICIER = catalogue(ep("acme/fp8", "acme", pricing={"prompt": "0.000002", "completion": "4e-6"}))
LIVE = ("--liveness", "--cap", "1", "--attribution", "off", "--allow-byok")
POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and shell")


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Point the CLI at `net` (a fresh one per run); returns the installer."""
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)

    def install(net: Net, *, prereq: Any = VERIFIED) -> Net:
        monkeypatch.setattr(api, "HttpxTransport", lambda *, api_key: net)
        monkeypatch.setattr(
            cli,
            "_SEAMS",
            cli.ProbeSeams(prereq=prereq, now=Clock(), rng=seeded(), sleep=lambda _s: None),
        )
        return net

    return install


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def stored(state: Path) -> str:
    return (state / STATE_FILE).read_text(encoding="utf-8")


def result_file(tmp_path: Path, n: int) -> Path:
    records = [
        c.model_copy(update={"collected_at": NOW - timedelta(days=1)})
        for c in make_calls(n, rate=0.0, severe_share=0.0, seed=1, model=MODEL)
    ]
    env = api.check([write_csv(tmp_path / "log.csv", records)])
    path = tmp_path / "result.json"
    path.write_text(env.model_dump_json(), encoding="utf-8")
    return path


def test_quiet_unless_json_dash(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    assert run(capsys, "watch", MODEL, "--state", state) == (0, "", "")
    assert (state / STATE_FILE).exists() and lock_free(state)
    wire(Net(ONE))
    assert run(capsys, "watch", MODEL, "--state", state) == (0, "", "")
    wire(Net(ONE))
    code, out, err = run(capsys, "watch", MODEL, "--state", state, "--json", "-")
    assert (code, err) == (0, "")
    env = WatchEnvelope.model_validate(json.loads(out))
    assert env.run.args["json"] == "stdout" and not env.payload.initialised
    wire(Net(ONE))
    path = tmp_path / "w.json"
    assert run(capsys, "watch", MODEL, "--state", state, "--json", path) == (0, "", "")
    assert WatchEnvelope.model_validate_json(path.read_text(encoding="utf-8")).command == "watch"


def test_an_undersized_window_exits_3_and_is_not_quiet(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    results = result_file(tmp_path, 4)
    wire(Net(ONE))
    code, out, err = run(capsys, "watch", MODEL, "--state", tmp_path / "s", "--results", results)
    assert code == 3 and err == ""
    assert "insufficient evidence" in out and "acme/fp8" in out
    assert out.isascii() and "clean" not in out.lower() and "compliant" not in out.lower()


def test_a_repeated_result_file_is_counted_once(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    results = result_file(tmp_path, 4)
    wire(Net(ONE))
    argv = ("watch", MODEL, "--state", tmp_path / "s", "--results", results, results)
    code, out, _ = run(capsys, *argv, "--json", "-")
    env = WatchEnvelope.model_validate(json.loads(out))
    assert code == 3
    assert {c.current.n for c in env.payload.behaviour if c.current is not None} == {4}


def test_a_price_change_exits_1_and_is_printed(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    wire(Net(PRICIER))
    code, out, err = run(capsys, "watch", MODEL, "--state", state)
    assert code == 1 and err == ""
    assert "acme/fp8" in out and "pricing.prompt" in out and "0.000001 -> 0.000002" in out


def test_catalogue_strings_are_cut_and_ascii(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    long = "qé" + "x" * 300
    wire(Net(catalogue(ep("acme/fp8", "acme", quantization=long))))
    code, out, _ = run(capsys, "watch", MODEL, "--state", state)
    assert code == 1 and out.isascii()
    line = next(line for line in out.splitlines() if "quantization" in line)
    assert "x" * 200 not in line and "..." in line


def test_liveness_output_and_exit_codes(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    assert run(capsys, "watch", MODEL, "--state", state, *LIVE)[0] == 0
    wire(Net(ONE, chat_reply=lambda _n, _b: MISSING))
    code, out, _ = run(capsys, "watch", MODEL, "--state", state, *LIVE)
    assert code == 1
    assert "unusable (was usable)" in out and "no usable route" in out
    assert "spend:" in out


def test_liveness_without_a_cap_exits_2_with_zero_requests(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    net = wire(Net(ONE))
    code, out, err = run(capsys, "watch", MODEL, "--state", tmp_path, "--liveness")
    assert (code, out) == (2, "") and "cap" in err
    assert net.sent == []
    code, _, err = run(capsys, "watch", MODEL, "--state", tmp_path, "--liveness", "--cap", "1")
    assert code == 2 and "allow-byok" in err and net.sent == []


def test_shipped_prerequisites_refuse_liveness_exits_2(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", tmp_path)
    before = stored(tmp_path)
    net = wire(Net(ONE), prereq=SHIPPED_PREREQUISITES)
    code, out, err = run(capsys, "watch", MODEL, "--state", tmp_path, *LIVE)
    assert (code, out) == (2, "") and "paid calls are not available" in err
    assert net.posts() == 0 and stored(tmp_path) == before
    assert [s.method for s in net.sent] == ["GET"]  # the catalogue is read first, nothing else


def test_output_paths_naming_an_input_the_state_or_the_lock_are_refused(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    results = result_file(tmp_path, 4)
    alias = tmp_path / "alias.json"
    alias.symlink_to(state / STATE_FILE)
    via_dots = state / ".." / "s" / LOCK_FILE
    policy = tmp_path / "p.toml"
    policy.write_text("version = 1\nreviewed_on = 2026-11-20\n", encoding="utf-8")
    for out_path, extra in (
        (state / STATE_FILE, ()),
        (alias, ()),
        (via_dots, ()),
        (results, ("--results", results)),
        (policy, ("--policy", policy)),
    ):
        net = wire(Net(ONE))
        code, out, err = run(capsys, "watch", MODEL, "--state", state, *extra, "--json", out_path)
        assert (code, out) == (2, "") and "same file" in err
        assert net.sent == []
    assert stored(state) == before and lock_free(state)


def test_a_newer_state_and_a_locked_dir_exit_2(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", tmp_path)
    data = json.loads(stored(tmp_path))
    data["tool_version"] = "99.0"
    (tmp_path / STATE_FILE).write_text(json.dumps(data), encoding="utf-8")
    wire(Net(ONE))
    code, out, err = run(capsys, "watch", MODEL, "--state", tmp_path, "--reset-baseline")
    assert (code, out) == (2, "") and "newer" in err
    (tmp_path / STATE_FILE).unlink()
    with StateDir(tmp_path).lock():
        wire(Net(ONE))
        code, out, err = run(capsys, "watch", MODEL, "--state", tmp_path)
    assert (code, out) == (2, "") and "locked" in err
    assert not (tmp_path / STATE_FILE).exists()


def test_a_failed_json_write_exits_2_and_keeps_the_state(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    wire(Net(PRICIER))
    missing = tmp_path / "no-such-dir" / "w.json"
    code, out, err = run(capsys, "watch", MODEL, "--state", state, "--json", missing)
    assert (code, out) == (2, "") and "cannot write" in err
    assert stored(state) == before and lock_free(state)


class _Broken(io.StringIO):
    def flush(self) -> None:
        raise OSError("device full")


def test_a_failed_stdout_flush_exits_2_and_keeps_the_state(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    wire(Net(PRICIER))
    monkeypatch.setattr(sys, "stdout", _Broken())
    code = cli.main(["watch", MODEL, "--state", str(state)])
    assert code == 2
    assert "cannot write to standard output" in capsys.readouterr().err
    assert stored(state) == before and lock_free(state)


def test_a_failed_commit_exits_2_and_the_rerun_reports_the_same_change(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)

    def refuse(self: StateDir, new: Any, **_kw: Any) -> None:
        raise ToolError("cannot write the output file (OSError)")

    with monkeypatch.context() as patch:
        patch.setattr(StateDir, "commit", refuse)
        wire(Net(PRICIER))
        code, out, err = run(capsys, "watch", MODEL, "--state", state)
    assert code == 2 and "pricing.prompt" in out and "cannot write" in err
    assert stored(state) == before and lock_free(state)
    wire(Net(PRICIER))
    code, out, _ = run(capsys, "watch", MODEL, "--state", state)
    assert code == 1 and "pricing.prompt" in out
    wire(Net(PRICIER))
    assert run(capsys, "watch", MODEL, "--state", state)[0] == 0


def _replace_then(signal_after: bool, how: str) -> Any:
    real = os.replace

    def fire() -> None:
        if how == "sigint":
            raise KeyboardInterrupt
        os.kill(os.getpid(), signal.SIGTERM)

    def replace(src: Any, dst: Any) -> None:
        if not str(dst).endswith(STATE_FILE):
            return real(src, dst)
        if not signal_after:
            fire()
        real(src, dst)
        if signal_after:
            fire()
        return None

    return replace


@POSIX
@pytest.mark.parametrize("how", ["sigint", "sigterm"])
def test_a_signal_just_before_the_commit_point_exits_2_with_the_old_baseline(
    wire: Any,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    wire(Net(PRICIER))
    out_path = tmp_path / "w.json"
    with monkeypatch.context() as patch:
        patch.setattr(pio.os, "replace", _replace_then(False, how))
        code, out, err = run(capsys, "watch", MODEL, "--state", state, "--json", out_path)
    assert code == 2 and "interrupted" in err
    assert stored(state) == before and lock_free(state)
    assert sorted(p.name for p in state.iterdir()) == [STATE_FILE, LOCK_FILE]  # no temporary file
    saved = WatchEnvelope.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert saved.completion.reason == "interrupted"
    # the report was printed before the commit point; the partial one goes to the file only
    assert out.count("provcheck watch:") == 1 and "pricing.prompt" in out


@POSIX
@pytest.mark.parametrize("how", ["sigint", "sigterm"])
def test_a_signal_just_after_the_commit_point_exits_by_precedence(
    wire: Any,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    wire(Net(PRICIER))
    with monkeypatch.context() as patch:
        patch.setattr(pio.os, "replace", _replace_then(True, how))
        code, out, _ = run(capsys, "watch", MODEL, "--state", state)
    assert code == 1 and "pricing.prompt" in out
    assert stored(state) != before and lock_free(state)
    wire(Net(PRICIER))
    assert run(capsys, "watch", MODEL, "--state", state)[0] == 0  # the baseline advanced


def test_an_interrupt_after_the_commit_returned_exits_by_precedence(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from provcheck.watch.run import WatchRun

    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    real = WatchRun.commit

    def commit_then_interrupt(self: WatchRun) -> None:
        real(self)
        raise KeyboardInterrupt

    out_path = tmp_path / "w.json"
    wire(Net(PRICIER))
    with monkeypatch.context() as patch:
        patch.setattr(WatchRun, "commit", commit_then_interrupt)
        code, out, err = run(capsys, "watch", MODEL, "--state", state, "--json", out_path)
    assert (code, err) == (1, "") and "pricing.prompt" in out
    saved = WatchEnvelope.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert saved.completion.reason is None  # the full report was not replaced
    wire(Net(PRICIER))
    assert run(capsys, "watch", MODEL, "--state", state)[0] == 0


def _committed_then_interrupted(
    wire: Any,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    patch: Any,
) -> tuple[int, str, str, Path]:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    out_path = tmp_path / "w.json"
    net = wire(Net(PRICIER))
    patch(net)
    code, out, err = run(capsys, "watch", MODEL, "--state", state, "--json", out_path)
    assert stored(state) != before
    return code, out, err, out_path


def test_an_interrupt_at_lock_release_after_the_commit_exits_by_precedence(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    real = StateDir.lock

    @contextlib.contextmanager
    def lock_then_interrupt(self: StateDir) -> Any:
        with real(self):
            yield
        raise KeyboardInterrupt  # after the lock was released

    def patch(_net: Net) -> None:
        monkeypatch.setattr(StateDir, "lock", lock_then_interrupt)

    code, out, err, out_path = _committed_then_interrupted(wire, capsys, tmp_path, patch)
    monkeypatch.setattr(StateDir, "lock", real)
    assert lock_free(tmp_path / "s")
    assert (code, err) == (1, "") and "pricing.prompt" in out
    saved = WatchEnvelope.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert saved.completion.reason is None  # the full report stands
    wire(Net(PRICIER))
    assert run(capsys, "watch", MODEL, "--state", tmp_path / "s")[0] == 0  # not repeated


def test_an_interrupt_in_the_transport_close_after_the_commit_exits_by_precedence(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def patch(net: Net) -> None:
        def close() -> None:
            raise KeyboardInterrupt

        net.close = close  # type: ignore[method-assign]

    code, out, err, _ = _committed_then_interrupted(wire, capsys, tmp_path, patch)
    assert lock_free(tmp_path / "s")
    assert (code, err) == (1, "") and "pricing.prompt" in out
    wire(Net(PRICIER))
    assert run(capsys, "watch", MODEL, "--state", tmp_path / "s")[0] == 0


@POSIX
def test_a_sigterm_right_after_the_lock_is_taken_exits_2(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from provcheck.watch import state as st

    real = st._acquire

    def acquire_then_term(fh: Any) -> bool:
        got = real(fh)
        os.kill(os.getpid(), signal.SIGTERM)  # the handler raises before the block is entered
        return got

    net = wire(Net(ONE))
    with monkeypatch.context() as patch:
        patch.setattr(st, "_acquire", acquire_then_term)
        code, out, err = run(capsys, "watch", MODEL, "--state", tmp_path)
    assert (code, out) == (2, "") and "interrupted" in err
    assert net.sent == [] and lock_free(tmp_path)
    assert not (tmp_path / STATE_FILE).exists()


class _HalfWrite(io.StringIO):
    """A stdout that takes part of the first write, then gets Ctrl-C."""

    def write(self, text: str) -> int:
        super().write(text[: len(text) // 2])
        raise KeyboardInterrupt


def test_an_interrupt_mid_stdout_appends_no_second_document(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)
    wire(Net(ONE))
    half = _HalfWrite()
    monkeypatch.setattr(sys, "stdout", half)
    code = cli.main(["watch", MODEL, "--state", str(state), "--json", "-"])
    monkeypatch.undo()
    assert code == 2
    assert half.getvalue().count('"schema_version"') <= 1
    assert stored(state) == before


@POSIX
@pytest.mark.parametrize("how", ["sigint", "sigterm"])
def test_a_signal_during_a_liveness_post_exits_2_with_the_partial_spend(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, how: str
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    before = stored(state)

    def reply(_n: int, _body: Any) -> Any:
        if how == "sigint":
            return KeyboardInterrupt()
        os.kill(os.getpid(), signal.SIGTERM)
        return None

    wire(Net(ONE, chat_reply=reply))
    code, out, err = run(capsys, "watch", MODEL, "--state", state, *LIVE, "--json", "-")
    assert code == 2 and "interrupted" in err
    env = WatchEnvelope.model_validate(json.loads(out))
    assert env.completion.reason == "interrupted"
    assert env.run.spend is not None and Decimal(str(env.run.spend["unresolved"])) > 0
    assert stored(state) == before and lock_free(state)


def test_watch_help_lists_the_flags(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "watch", "--help")
    assert code == 0
    for flag in ("--state", "--results", "--window-days", "--liveness", "--reset-baseline"):
        assert flag in out


# --- the cron wrapper (1 notify, 2 operational alert, 3 warn) ------------------------


@POSIX
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")
@pytest.mark.parametrize(
    ("code", "level"), [(0, None), (1, "notify"), (2, "alert"), (3, "warn"), (7, "alert")]
)
def test_the_cron_wrapper_maps_the_exit_codes(tmp_path: Path, code: int, level: str | None) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "provcheck"
    fake.write_text(f'#!/bin/sh\necho report "$@"\nexit {code}\n', encoding="ascii")
    fake.chmod(0o755)
    hook = tmp_path / "hook.sh"
    log = tmp_path / "hook.log"
    hook.write_text(f'#!/bin/sh\n{{ echo "$1"; cat; }} >> "{log}"\n', encoding="ascii")
    hook.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "PROVCHECK_WATCH_HOOK": str(hook),
    }
    done = subprocess.run(  # noqa: S603 - fixed script
        ["bash", str(CRON), str(tmp_path / "state"), MODEL],  # noqa: S607 - bash from PATH
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == code
    if level is None:
        assert not log.exists() and done.stdout == "" and done.stderr == ""
    else:
        lines = log.read_text(encoding="ascii").splitlines()
        assert lines[0] == level
        assert lines[1] == f"report watch {MODEL} --state {tmp_path / 'state'}"


@POSIX
def test_the_cron_wrapper_without_a_hook_writes_to_stderr(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "provcheck"
    fake.write_text("#!/bin/sh\necho changed\nexit 1\n", encoding="ascii")
    fake.chmod(0o755)
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    done = subprocess.run(  # noqa: S603 - fixed script
        ["bash", str(CRON), str(tmp_path / "state"), MODEL],  # noqa: S607 - bash from PATH
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.startswith("provcheck watch: notify\n") and "changed" in done.stderr


@POSIX
def test_a_failing_hook_falls_back_to_stderr(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "provcheck"
    fake.write_text("#!/bin/sh\necho changed\nexit 1\n", encoding="ascii")
    fake.chmod(0o755)
    hook = tmp_path / "hook.sh"
    hook.write_text("#!/bin/sh\nexit 4\n", encoding="ascii")
    hook.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "PROVCHECK_WATCH_HOOK": str(hook),
    }
    done = subprocess.run(  # noqa: S603 - fixed script
        ["bash", str(CRON), str(tmp_path / "state"), MODEL],  # noqa: S607 - bash from PATH
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 1
    assert done.stderr.startswith("provcheck watch: notify (hook failed)\n")
    assert "changed" in done.stderr


@POSIX
def test_the_cron_wrapper_needs_a_state_dir_and_a_model(tmp_path: Path) -> None:
    assert CRON.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash\n")
    for argv in ([], [str(tmp_path)]):
        done = subprocess.run(  # noqa: S603 - fixed script
            ["bash", str(CRON), *argv],  # noqa: S607 - bash from PATH
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 2 and "usage" in done.stderr


SHELLCHECK = os.environ.get("PROVCHECK_SHELLCHECK") or "shellcheck"


@pytest.mark.skipif(
    shutil.which(SHELLCHECK) is None,
    reason="shellcheck is neither named by PROVCHECK_SHELLCHECK nor on PATH",
)
def test_the_cron_wrapper_passes_shellcheck() -> None:
    done = subprocess.run(  # noqa: S603 - fixed script
        [SHELLCHECK, str(CRON)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout


# --- the interrupted report under the lock; case aliases -------------------------------------


def test_the_interrupted_report_is_written_while_the_lock_is_held(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "s"
    wire(Net(ONE))
    run(capsys, "watch", MODEL, "--state", state)
    out_path = tmp_path / "w.json"
    held: list[bool] = []
    real_write = cli.write_atomic

    def write(path: Any, text: str) -> None:
        if "interrupted" in text:
            held.append(not lock_free(state))
        real_write(path, text)

    def interrupt(self: Any) -> None:
        raise KeyboardInterrupt

    from provcheck.watch.run import WatchRun

    monkeypatch.setattr(cli, "write_atomic", write)
    monkeypatch.setattr(WatchRun, "commit", interrupt)
    wire(Net(PRICIER))
    code, _out, err = run(capsys, "watch", MODEL, "--state", state, "--json", out_path)
    assert code == 2 and "interrupted" in err
    assert held == [True]
    saved = WatchEnvelope.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert saved.completion.reason == "interrupted"


@pytest.mark.parametrize("name", ["WATCH-STATE.JSON", "Watch.Lock"])
@pytest.mark.parametrize("fresh", [True, False])
def test_a_case_alias_of_the_state_or_the_lock_is_refused(
    wire: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path, name: str, fresh: bool
) -> None:
    """On a case-insensitive volume these name the same file; refused on every volume (the
    check cannot know the destination's case rules, so it takes the strict reading)."""
    state = tmp_path / "s"
    if not fresh:
        state.mkdir()
    net = wire(Net(ONE))
    code, out, err = run(capsys, "watch", MODEL, "--state", state, "--json", state / name)
    assert (code, out) == (2, "") and "same file" in err
    assert net.sent == [] and not (state / name).exists()
