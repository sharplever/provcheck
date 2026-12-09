"""The difference between two catalogue snapshots of one model, over `catalogue.normalise`.

The inputs are parsed snapshots or normalised dicts only: a refused (malformed) catalogue raises
`RefusedError` before it gets here and can never arrive as an empty one."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from provcheck.catalogue import CatalogueSnapshot, normalise
from provcheck.envelope import CatalogueChange
from provcheck.net.verify import F_PRICING, F_STATUS
from provcheck.text import ascii_only

PRINT_CAP = 120
STATUS_LABEL = "meaning not documented by the aggregator"

Normalised = Mapping[str, Mapping[str, Any]]


def printable(value: str | None) -> str:
    """A stored value as shown on a terminal: ASCII-escaped, cut to `PRINT_CAP` characters."""
    if value is None:
        return "-"
    text = ascii_only(value)
    return text if len(text) <= PRINT_CAP else text[: PRINT_CAP - 3] + "..."


def _render(field: str, value: Any) -> str | None:
    if value is None:
        return None
    if field == F_STATUS and isinstance(value, int) and not isinstance(value, bool):
        return f"{value} ({STATUS_LABEL})"
    if isinstance(value, str):
        return ascii_only(value)
    return ascii_only(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str))


def _as_normalised(value: CatalogueSnapshot | Normalised) -> Normalised:
    if isinstance(value, CatalogueSnapshot):
        return normalise(value)
    if isinstance(value, Mapping) and all(isinstance(v, Mapping) for v in value.values()):
        return value
    raise TypeError("a catalogue diff needs a parsed snapshot or a normalised catalogue")


def _fields(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """`(field, before, after)` for each differing field; pricing is split per price key."""
    out: list[tuple[str, Any, Any]] = []
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        if name == F_PRICING and isinstance(old, Mapping) and isinstance(new, Mapping):
            for key in sorted(set(old) | set(new)):
                if old.get(key) != new.get(key):
                    out.append((f"{name}.{key}", old.get(key), new.get(key)))
        elif old != new:
            out.append((name, old, new))
    return out


def catalogue_diff(
    old: CatalogueSnapshot | Normalised, new: CatalogueSnapshot | Normalised, model: str
) -> list[CatalogueChange]:
    """Every difference from `old` to `new`, sorted by tag, then field. Uptime never appears."""
    before, after = _as_normalised(old), _as_normalised(new)
    changes: list[CatalogueChange] = []
    for tag in sorted(set(before) | set(after)):
        if tag not in before:
            changes.append(CatalogueChange(model=model, tag=tag, kind="added"))
        elif tag not in after:
            changes.append(CatalogueChange(model=model, tag=tag, kind="removed"))
        else:
            for field, was, now in _fields(before[tag], after[tag]):
                changes.append(
                    CatalogueChange(
                        model=model,
                        tag=tag,
                        kind="changed",
                        field=field,
                        before=_render(field, was),
                        after=_render(field, now),
                    )
                )
    return changes
