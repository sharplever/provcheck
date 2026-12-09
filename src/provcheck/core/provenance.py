"""Provenance of result fields: `measured` (seen in calls) or `catalogue` (advertised)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

Provenance = Literal["measured", "catalogue"]
MEASURED: dict[str, Any] = {"provenance": "measured"}
CATALOGUE: dict[str, Any] = {"provenance": "catalogue"}


def provenance(*, catalogue: frozenset[str] = frozenset()) -> Callable[[dict[str, Any]], None]:
    """A model-level `json_schema_extra` that tags every property: `catalogue` for the named
    fields (qualifiers and anything else taken from `supported_parameters`), else `measured`."""

    def tag(schema: dict[str, Any]) -> None:
        for name, prop in schema.get("properties", {}).items():
            prop["provenance"] = "catalogue" if name in catalogue else "measured"

    return tag
