"""Key handling and what may be shown of a response: a status and an integer code, nothing else."""

from __future__ import annotations

import os
from collections.abc import Mapping

from provcheck.errors import RefusedError
from provcheck.net.http import HttpResponse
from provcheck.net.verify import F_ERROR, F_ERROR_CODE

KEY_VARIABLE = "OPENROUTER_API_KEY"


def api_key_from_env(environ: Mapping[str, str] = os.environ) -> str:
    """The API key from the environment; the message never repeats a value."""
    key = environ.get(KEY_VARIABLE, "").strip()
    if not key:
        raise RefusedError(f"{KEY_VARIABLE} is not set")
    return key


def error_summary(resp: HttpResponse) -> str:
    """`HTTP <status>`, plus ` (code <n>)` only when `body.error.code` is an integer.

    A body is never printed or stored: it can echo prompts and account identifiers."""
    text = f"HTTP {resp.status}"
    body = resp.body
    error = body.get(F_ERROR) if isinstance(body, dict) else None
    code = error.get(F_ERROR_CODE) if isinstance(error, dict) else None
    if isinstance(code, int) and not isinstance(code, bool):
        text += f" (code {code})"
    return text
