"""The endpoint tag grammar, shared by the catalogue reader and evidence (no network imports)."""

from __future__ import annotations

import re

SEGMENT = r"[a-z0-9][a-z0-9._-]{0,63}"
TAG = re.compile(rf"{SEGMENT}(?:/{SEGMENT}){{0,3}}", re.ASCII)


def is_tag(text: object) -> bool:
    """Whether `text` is an endpoint tag: `provider[/variant][/region][/tier]`."""
    return isinstance(text, str) and TAG.fullmatch(text) is not None
