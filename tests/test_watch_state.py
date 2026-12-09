"""The `watch` state file, the compatibility rules and the lock, offline."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import provcheck
from provcheck import catalogue as cat
from provcheck.errors import StateError, ToolError
from provcheck.watch import state as st
from provcheck.watch.state import (
    STATE_VERSION,
    LivenessEntry,
    StateDir,
    WatchState,
    check_compatible,
    new_state,
    parse_version,
)

NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
MODELS = ["labx/alpha-70b", "labx/beta-8b"]
POSIX_SIGNALS = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and masks")


def make(**over: object) -> WatchState:
    base = new_state(MODELS, {"labx/alpha-70b": {"cirrus/fp8": {"status": 0}}}, {}, now=NOW)
    return base.model_copy(update=over)


def test_no_state_is_none(tmp_path: Path) -> None:
    assert StateDir(tmp_path).load() is None
    check_compatible(None, MODELS, reset_baseline=False)


def test_commit_load_round_trip(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    state = new_state(
        reversed(MODELS),  # type: ignore[arg-type]
        {"labx/alpha-70b": {}},
        {"labx/alpha-70b cirrus/fp8": LivenessEntry(status="ok", observed_at=NOW)},
        now=NOW,
    )
    sd.commit(state)
    assert sd.load() == state
    assert state.models == tuple(MODELS) and state.state_version == STATE_VERSION
    state_path, lock_path = sd.paths()
    assert state_path.parent == tmp_path and lock_path.parent == tmp_path
    assert state_path.name != lock_path.name


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "[]",
        "null",
        '{"state_version": 1}',
        json.dumps({**make().model_dump(mode="json"), "state_version": "1"}),
        json.dumps({**make().model_dump(mode="json"), "models": ["b", "a"]}),
        json.dumps({**make().model_dump(mode="json"), "updated_at": "2026-11-25T12:00:00"}),
        json.dumps({**make().model_dump(mode="json"), "extra": 1}),
        json.dumps({**make().model_dump(mode="json"), "liveness": {"nospace": {}}}),
        "[" * 100000,
    ],
)
def test_corrupt_state_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / st.STATE_FILE).write_text(text)
    with pytest.raises(StateError):
        StateDir(tmp_path).load()


def test_unreadable_state_is_refused(tmp_path: Path) -> None:
    (tmp_path / st.STATE_FILE).write_bytes(b"\xff\xfe")
    with pytest.raises(StateError) as err:
        StateDir(tmp_path).load()
    assert str(tmp_path) not in str(err.value)


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("0.1.0.dev0", ((0, 1), 0, 0)),
        ("0.1.0", ((0, 1), 4, 0)),
        ("1.2.3rc1", ((1, 2, 3), 3, 1)),
        ("1.2.3b2", ((1, 2, 3), 2, 2)),
        ("1.2.3.a1", ((1, 2, 3), 1, 1)),
        ("1.2.3.post4", ((1, 2, 3), 5, 4)),
        ("2", ((2,), 4, 0)),
        ("10.0", ((10,), 4, 0)),
        ("1.0.dev", ((1,), 0, 0)),
    ],
)
def test_parse_version(text: str, parsed: tuple[object, ...]) -> None:
    assert parse_version(text) == parsed


def test_version_stage_order() -> None:
    order = ["1.0.dev3", "1.0a1", "1.0b1", "1.0rc1", "1.0rc2", "1.0", "1.0.post1", "1.0.1.dev0"]
    keys = [parse_version(v) for v in order]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x",
        "1..2",
        "1.2.x",
        "v1.0",
        "1.0+local",
        "1.0 ",
        "1.0.post1.dev2",
        "1.0rc1rc2",
        "1" * 5000,
        "1." + "2" * 5000,
        "1.0.dev" + "1" * 5000,
    ],
)
def test_unparseable_version_is_refused(text: str) -> None:
    with pytest.raises(StateError):
        parse_version(text)


@pytest.mark.parametrize("reset", [False, True])
def test_newer_tool_version_is_refused_even_with_reset(reset: bool) -> None:
    with pytest.raises(StateError, match="newer provcheck"):
        check_compatible(make(tool_version="99.0.0"), MODELS, reset_baseline=reset)
    with pytest.raises(StateError):
        check_compatible(make(tool_version="garbage"), MODELS, reset_baseline=reset)


@pytest.mark.parametrize("reset", [False, True])
def test_newer_state_version_is_refused_even_with_reset(reset: bool) -> None:
    with pytest.raises(StateError, match="newer state version"):
        check_compatible(make(state_version=STATE_VERSION + 1), MODELS, reset_baseline=reset)


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize(
    ("state_tool", "this_tool"),
    [
        ("0.1.1.post1", "0.1.1"),
        ("0.1.1", "0.1.1.dev0"),
        ("0.2.0.dev0", "0.1.0"),
        ("0.1.1rc2", "0.1.1rc1"),
    ],
)
def test_newer_release_stage_is_refused_even_with_reset(
    monkeypatch: pytest.MonkeyPatch, state_tool: str, this_tool: str, reset: bool
) -> None:
    state = make(tool_version=state_tool)
    monkeypatch.setattr(provcheck, "__version__", this_tool)
    with pytest.raises(StateError, match="newer provcheck"):
        check_compatible(state, MODELS, reset_baseline=reset)


def test_earlier_stage_state_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    state = make(tool_version="0.1.1rc1")
    monkeypatch.setattr(provcheck, "__version__", "0.1.1")
    check_compatible(state, MODELS, reset_baseline=False)


def test_older_tool_with_another_model_set_is_still_refused() -> None:
    with pytest.raises(StateError, match="reset-baseline"):
        check_compatible(make(tool_version="0.0.1"), MODELS[:1], reset_baseline=False)


def test_naive_times_are_refused() -> None:
    data = make().model_dump(mode="json")
    with pytest.raises(ValueError, match="naive"):
        WatchState.model_validate({**data, "updated_at": "2026-11-25T12:00:00"})
    entry = {"status": "ok", "observed_at": "2026-11-25T12:00:00"}
    with pytest.raises(ValueError, match="naive"):
        WatchState.model_validate({**data, "liveness": {"m t": entry}})


def test_failed_commit_keeps_the_prior_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sd = StateDir(tmp_path)
    first = make()
    sd.commit(first)
    before = sd.paths()[0].read_bytes()

    def boom(*_a: object, **_k: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(ToolError):
        sd.commit(make(updated_at=datetime(2027, 1, 1, tzinfo=UTC)))
    monkeypatch.undo()
    assert sd.paths()[0].read_bytes() == before and sd.load() == first
    assert [p.name for p in tmp_path.iterdir()] == [st.STATE_FILE]


def test_older_tool_or_same_state_is_accepted() -> None:
    check_compatible(make(tool_version="0.0.1"), MODELS, reset_baseline=False)
    check_compatible(make(tool_version=provcheck.__version__), MODELS, reset_baseline=False)
    check_compatible(make(), list(reversed(MODELS)), reset_baseline=False)
    check_compatible(make(), [*MODELS, MODELS[0]], reset_baseline=False)  # duplicates


def test_other_model_set_needs_reset() -> None:
    for models in (MODELS[:1], [*MODELS, "labx/gamma"]):
        with pytest.raises(StateError, match="reset-baseline"):
            check_compatible(make(), models, reset_baseline=False)
        check_compatible(make(), models, reset_baseline=True)


def test_older_state_version_needs_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    state = make()
    monkeypatch.setattr(st, "STATE_VERSION", STATE_VERSION + 1)
    with pytest.raises(StateError, match="older state version"):
        check_compatible(state, MODELS, reset_baseline=False)
    check_compatible(state, MODELS, reset_baseline=True)


def test_normalise_vector_is_pinned_to_the_state_version() -> None:
    """Change the field list or the shape of a normalised endpoint only with a new state version."""
    assert STATE_VERSION == 1
    assert cat.NORMALISE_FIELDS == (
        "provider_name",
        "status",
        "quantization",
        "context_length",
        "max_completion_tokens",
        "supported_parameters",
        "service_tier",
        "service_tier_present",
        "pricing",
    )
    body = {
        "data": {
            "id": "labx/alpha-70b",
            "endpoints": [
                {
                    "tag": "cirrus/fp8",
                    "provider_name": "Cirrus",
                    "status": 0,
                    "quantization": "fp8",
                    "context_length": 32768,
                    "max_completion_tokens": 4096,
                    "supported_parameters": ["seed", "stop", "max_tokens"],
                    "service_tier": None,
                    "uptime_last_30m": 99.5,
                    "pricing": {"prompt": "0.0000020", "completion": "0.000004"},
                }
            ],
        }
    }
    from decimal import Decimal

    snap = cat.parse_catalogue(
        "labx/alpha-70b", json.loads(json.dumps(body), parse_float=Decimal), fetched_at=NOW
    )
    assert cat.normalise(snap) == {
        "cirrus/fp8": {
            "provider_name": "Cirrus",
            "status": 0,
            "quantization": "fp8",
            "context_length": 32768,
            "max_completion_tokens": 4096,
            "supported_parameters": ["max_tokens", "seed", "stop"],
            "service_tier": None,
            "service_tier_present": True,
            "pricing": {"prompt": "0.000002", "completion": "0.000004", "overrides": "[]"},
        }
    }


# --- the lock ----------------------------------------------------------------------------------


def _free(sd: StateDir) -> bool:
    try:
        with sd.lock():
            return True
    except StateError as exc:
        assert str(exc) == "state directory is locked"
        return False


def test_lock_is_held_and_released(tmp_path: Path) -> None:
    sd = StateDir(tmp_path / "new" / "dir")  # created on demand
    with sd.lock():
        assert sd.paths()[1].exists()
        assert not _free(sd)
    assert _free(sd)
    assert sd.paths()[1].exists()  # the file stays; only a live holder refuses


def test_second_lock_is_refused_and_never_displaces_the_holder(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    with sd.lock():
        with pytest.raises(StateError, match="state directory is locked"), sd.lock():
            pytest.fail("a second holder got in")
        assert not _free(sd)  # the refused attempt left the holder's lock alone
    assert _free(sd)


def test_a_lock_file_left_behind_never_refuses(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    sd.paths()[1].write_text("pid=1\nstarted=2000-01-01T00:00:00+00:00\n")
    with sd.lock():
        pass


_HOLDER = """
import os, sys
from provcheck.watch.state import StateDir
held = StateDir(sys.argv[1]).lock()  # kept referenced: held until the process ends
held.__enter__()
print("held", flush=True)
sys.stdin.readline()
os._exit(0)
"""


def test_a_killed_holder_s_lock_is_released_by_the_kernel(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    with subprocess.Popen(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-c", _HOLDER, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdout is not None and child.stdin is not None
        try:
            assert child.stdout.readline().strip() == "held"
            assert not _free(sd)  # a live holder in another process
            child.stdin.write("\n")
            child.stdin.flush()
            assert child.wait(timeout=30) == 0  # exits without running any cleanup
        finally:
            if child.poll() is None:
                child.kill()
    assert sd.paths()[1].exists() and _free(sd)


def test_crash_inside_lock_releases_it(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    with pytest.raises(RuntimeError), sd.lock():
        raise RuntimeError("boom")
    assert _free(sd)


@POSIX_SIGNALS
def test_sigterm_inside_lock_releases_it_and_restores_the_handler(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exit_info, sd.lock():
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("the SIGTERM handler did not raise")
    assert exit_info.value.code == 128 + signal.SIGTERM
    assert _free(sd)
    assert signal.getsignal(signal.SIGTERM) == before


@POSIX_SIGNALS
def test_sigterm_during_the_release_still_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sd = StateDir(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    real = st._release

    def term_then_release(fh: Any) -> None:
        os.kill(os.getpid(), signal.SIGTERM)  # the lock's handler raises here
        real(fh)

    monkeypatch.setattr(st, "_release", term_then_release)
    with pytest.raises(SystemExit), sd.lock():
        pass
    monkeypatch.undo()
    assert _free(sd)
    assert signal.getsignal(signal.SIGTERM) == before


def test_lock_outside_the_main_thread_touches_no_signal(tmp_path: Path) -> None:
    sd = StateDir(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    seen: list[object] = []

    def run() -> None:
        with sd.lock():
            seen.append(signal.getsignal(signal.SIGTERM))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert seen == [before] and _free(sd)


def test_unusable_directory_is_a_state_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(StateError, match="cannot be used"), StateDir(blocker / "sub").lock():
        pytest.fail("entered")


class _FakeMsvcrt:
    LK_NBLCK = 2
    LK_UNLCK = 0

    def __init__(self, busy: bool = False) -> None:
        self.busy = busy
        self.calls: list[tuple[int, int]] = []

    def locking(self, fd: int, mode: int, nbytes: int) -> None:
        self.calls.append((mode, nbytes))
        if mode == self.LK_NBLCK and self.busy:
            raise OSError(36, "Resource deadlock avoided")


def test_the_windows_path_locks_one_byte_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The msvcrt path, driven with a stand-in module (the suite runs on Linux)."""
    fake = _FakeMsvcrt()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    with open(tmp_path / "l", "a+b") as fh:
        assert st._acquire(fh) is True
        st._release(fh)
        fake.busy = True
        assert st._acquire(fh) is False
    assert fake.calls == [(2, 1), (0, 1), (2, 1)]


def test_liveness_key_needs_model_and_tag() -> None:
    data = make().model_dump(mode="json")
    entry = {"status": "ok", "observed_at": "2026-11-25T12:00:00+00:00"}
    with pytest.raises(ValueError, match="liveness key"):
        WatchState.model_validate({**data, "liveness": {"nospace": entry}})
    WatchState.model_validate({**data, "liveness": {"labx/a cirrus/fp8": entry}})
