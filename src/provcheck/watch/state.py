"""The `watch` baseline: one JSON state file and one lock file per state directory.

The commit point is the `os.replace` inside `write_atomic`. The lock is a kernel lock on the
lock file (`flock` on POSIX, `msvcrt.locking` on Windows), taken without waiting: a live holder
is never displaced, and a holder that dies, however it dies, releases it. The file itself stays;
its existence never refuses. Error messages name no path."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, BinaryIO

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

import provcheck
from provcheck.errors import InputError, StateError
from provcheck.io import PathLike, read_text, write_atomic

# Bump together with any change to `catalogue.NORMALISE_FIELDS` (a test pins both).
STATE_VERSION = 1
STATE_FILE = "watch-state.json"
LOCK_FILE = "watch.lock"
LOCKED = "state directory is locked"


def _acquire(fh: BinaryIO) -> bool:
    """Take the kernel lock on the open lock file without waiting; False when another holder
    has it (on Windows any locking error reads as held: fail closed)."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fh.fileno(), 0, os.SEEK_SET)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _release(fh: BinaryIO) -> None:
    """Drop the lock before the file is closed (closing alone also drops it on POSIX)."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fh.fileno(), 0, os.SEEK_SET)
        with contextlib.suppress(OSError):
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    with contextlib.suppress(OSError):
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# Release digits, then at most one stage marker. Components are at most 9 digits, so no
# conversion can raise on a hostile string.
_VERSION = re.compile(r"(\d{1,9}(?:\.\d{1,9})*)(?:[.-]?(dev|a|b|rc|post)(\d{0,9}))?", re.ASCII)
# dev < a < b < rc < final < post, numbered within each stage.
_STAGE = {"dev": 0, "a": 1, "b": 2, "rc": 3, "": 4, "post": 5}


def parse_version(text: str) -> tuple[tuple[int, ...], int, int]:
    """`(release, stage, number)` of `text`, ordered like a release: the release tuple without
    trailing zeros, then dev < a < b < rc < final < post, then the number within the stage.
    Anything that cannot be ordered is a `StateError`."""
    match = _VERSION.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise StateError("the state records an unreadable tool version")
    parts = [int(p) for p in match.group(1).split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts), _STAGE[match.group(2) or ""], int(match.group(3) or 0)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("naive time")
    return value


class LivenessEntry(_Frozen):
    status: str
    observed_at: datetime

    _tz = field_validator("observed_at")(_aware)


class WatchState(_Frozen):
    state_version: Annotated[StrictInt, Field(ge=1)]
    tool_version: str
    models: tuple[str, ...]
    catalogues: dict[str, dict[str, dict[str, Any]]]
    liveness: dict[str, LivenessEntry]
    updated_at: datetime

    _tz = field_validator("updated_at")(_aware)

    @model_validator(mode="after")
    def _sorted(self) -> WatchState:
        # A model validator, not a field one: the field name is owned by `net.verify`.
        if list(self.models) != sorted(set(self.models)):
            raise ValueError("model ids not sorted and unique")
        return self

    @field_validator("liveness")
    @classmethod
    def _keys(cls, value: dict[str, LivenessEntry]) -> dict[str, LivenessEntry]:
        if any(" " not in key for key in value):
            raise ValueError("liveness key is '<model> <tag>'")
        return value


def new_state(
    models: Sequence[str],
    catalogues: dict[str, dict[str, dict[str, Any]]],
    liveness: dict[str, LivenessEntry],
    *,
    now: datetime | None = None,
) -> WatchState:
    """A state for this tool and `STATE_VERSION`; `models` is stored sorted and de-duplicated."""
    return WatchState(
        state_version=STATE_VERSION,
        tool_version=provcheck.__version__,
        models=tuple(sorted(set(models))),
        catalogues=catalogues,
        liveness=liveness,
        updated_at=now or datetime.now(UTC),
    )


def check_compatible(
    state: WatchState | None, models: Sequence[str], *, reset_baseline: bool
) -> None:
    """Refuse a baseline this run must not use. `None` (no state) is a fresh start.

    A state from a newer tool or a later state version is refused even with a reset: this tool
    cannot know what it would be discarding. An earlier state version, or another model set
    (order does not matter), is refused unless `reset_baseline`; a reset starts afresh. A state
    from an earlier tool release or stage (dev < a < b < rc < final < post) with the same state
    version is compatible."""
    if state is None:
        return
    if parse_version(state.tool_version) > parse_version(provcheck.__version__):
        raise StateError("the state was written by a newer provcheck")
    if state.state_version > STATE_VERSION:
        raise StateError("the state has a newer state version than this provcheck reads")
    if reset_baseline:
        return
    if state.state_version < STATE_VERSION:
        raise StateError("the state has an older state version; use --reset-baseline")
    if state.models != tuple(sorted(set(models))):
        raise StateError("the state belongs to another model set; use --reset-baseline")


class StateDir:
    def __init__(self, path: PathLike) -> None:
        self._dir = Path(path)

    def paths(self) -> tuple[Path, Path]:
        """`(state file, lock file)`, for the CLI's output-collision checks."""
        return self._dir / STATE_FILE, self._dir / LOCK_FILE

    def load(self) -> WatchState | None:
        state_path, _ = self.paths()
        if not state_path.exists():
            return None
        try:
            data = json.loads(read_text(state_path, label="state"))
        except InputError:
            raise StateError("the state file cannot be read") from None
        except (ValueError, RecursionError):
            raise StateError("the state file is corrupt") from None
        if not isinstance(data, dict):
            raise StateError("the state file is not an object")
        try:
            return WatchState.model_validate(data)
        except ValidationError:
            raise StateError("the state file is corrupt") from None

    def commit(
        self, state: WatchState, *, staged: Callable[[os.stat_result], None] | None = None
    ) -> None:
        """Replace the state file whole (atomically); the baseline advances only here.
        `staged` gets the written temporary file's `fstat` before the replace: after it, the
        state file has that identity."""
        write_atomic(self.paths()[0], state.model_dump_json() + "\n", staged=staged)

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the kernel lock for the block; another live holder is `StateError` ("state
        directory is locked"), never displaced. The lock file is created when missing and
        never removed: a lock left by a killed process is released by the kernel, so only a
        live holder refuses.

        In the main thread a SIGTERM handler raising `SystemExit` is installed for the block,
        so `finally` clauses run. Teardown releases, then closes the file in a nested
        `finally`; should an interrupt skip the close, the file object is closed when it is
        collected and the kernel drops the lock with it."""
        _, lock_path = self.paths()
        main = threading.current_thread() is threading.main_thread()
        previous: Any = None
        if main:

            def _term(_signum: int, _frame: object) -> None:
                raise SystemExit(128 + signal.SIGTERM)

            previous = signal.signal(signal.SIGTERM, _term)
        fh: BinaryIO | None = None
        try:
            try:
                self._dir.mkdir(parents=True, exist_ok=True)
                fh = open(lock_path, "a+b")  # noqa: SIM115 - held for the whole block
                acquired = _acquire(fh)
            except OSError:
                raise StateError("state directory cannot be used") from None
            if not acquired:
                raise StateError(LOCKED)
            try:
                yield
            finally:
                try:
                    _release(fh)
                finally:
                    fh.close()
        finally:
            if fh is not None:
                fh.close()  # a refused or failed attempt; idempotent after the release
            if main:
                signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)
