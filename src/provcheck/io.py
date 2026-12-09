"""File reading and atomic writing. Errors name no path: a path can carry identity."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from provcheck.errors import InputError, ToolError

PathLike = str | os.PathLike[str]


def _why(exc: OSError) -> str:
    # `strerror` is the OS's description without the filename; `str(exc)` would echo the path.
    return f"{type(exc).__name__}: {exc.strerror}" if exc.strerror else type(exc).__name__


def read_text(path: PathLike, *, label: str) -> str:
    """The whole file as UTF-8 text, newlines untranslated. `label` names it in errors."""
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            return fh.read()
    except OSError as exc:
        raise InputError(f"{label}: cannot read ({_why(exc)})") from None
    except UnicodeDecodeError:
        raise InputError(f"{label}: not UTF-8 text") from None


def read_text_capped(path: PathLike, *, label: str, limit: int) -> str:
    """At most `limit` bytes of UTF-8 text; a longer file is refused after reading `limit + 1`
    bytes, before anything is decoded. `label` names it in errors."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(limit + 1)
    except OSError as exc:
        raise InputError(f"{label}: cannot read ({_why(exc)})") from None
    if len(raw) > limit:
        raise InputError(f"{label}: file is too large")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InputError(f"{label}: not UTF-8 text") from None


def write_atomic(
    path: PathLike, text: str, *, staged: Callable[[os.stat_result], None] | None = None
) -> None:
    """Write `text` as UTF-8 (newlines as given): `path` is replaced whole or left untouched.
    `staged`, when given, gets the temporary file's `fstat` once it is written and synced, just
    before the replace (its identity is the file's after it)."""
    target = Path(path)
    try:
        fd, tmp = tempfile.mkstemp(prefix=".provcheck-", suffix=".tmp", dir=target.parent)
    except OSError as exc:
        raise ToolError(f"cannot write the output file ({_why(exc)})") from None
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
            if staged is not None:
                staged(os.fstat(fh.fileno()))
        os.replace(tmp, target)
    except BaseException as exc:
        # An interrupt too (Ctrl-C, a SIGTERM handler's SystemExit): no temporary file is left.
        # After the replace the temporary name is gone and the unlink fails quietly.
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        if isinstance(exc, OSError):
            raise ToolError(f"cannot write the output file ({_why(exc)})") from None
        raise
