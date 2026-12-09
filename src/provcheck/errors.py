"""Exception hierarchy shared by the library and the CLI."""

from __future__ import annotations


class ToolError(Exception):
    """Base class for every error provcheck raises on purpose."""


class InputError(ToolError):
    """The input (a log, a flag, a policy file) is malformed or unusable."""


class RefusedError(ToolError):
    """The tool refuses to proceed (for example, to avoid leaking identity)."""


class CapError(ToolError):
    """A configured spending or size cap would be exceeded."""


class StateError(ToolError):
    """Persisted state is missing, stale or inconsistent."""
