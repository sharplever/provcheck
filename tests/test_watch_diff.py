"""The catalogue diff over `normalise`, offline."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck.catalogue import CatalogueSnapshot, normalise, parse_catalogue
from provcheck.envelope import CatalogueChange, _tolerant
from provcheck.errors import RefusedError
from provcheck.watch.diff import PRINT_CAP, STATUS_LABEL, catalogue_diff, printable

FIXTURES = Path(__file__).parent / "fixtures" / "catalogue"
MODEL = "labx/alpha-70b"
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)


def raw() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / "basic.json").read_text(), parse_float=Decimal)
    return data


def snap(data: dict[str, Any]) -> CatalogueSnapshot:
    return parse_catalogue(MODEL, data, fetched_at=NOW)


def diff(new: dict[str, Any], old: dict[str, Any] | None = None) -> list[CatalogueChange]:
    return catalogue_diff(snap(old or raw()), snap(new), MODEL)


def test_identical_is_empty() -> None:
    assert diff(raw()) == []


def test_reordered_parameters_and_equal_prices_are_no_change() -> None:
    new = raw()
    ep = new["data"]["endpoints"][0]
    ep["supported_parameters"] = list(reversed(ep["supported_parameters"]))
    ep["pricing"]["prompt"] = "0.0000020"
    old = raw()
    old["data"]["endpoints"][0]["pricing"]["prompt"] = "0.000002"
    assert diff(new, old) == []


def test_uptime_is_ignored() -> None:
    new = raw()
    new["data"]["endpoints"][0]["uptime_last_30m"] = Decimal("12.5")
    assert diff(new) == []


def test_non_maximum_price_change_is_a_change() -> None:
    new = raw()
    new["data"]["endpoints"][0]["pricing"]["completion"] = "0.000009"
    (change,) = diff(new)
    assert (change.kind, change.tag, change.field) == (
        "changed",
        "cirrus/fp8",
        "pricing.completion",
    )
    assert change.after == "0.000009" and change.before != change.after


def test_status_change_shows_raw_integers_with_the_label() -> None:
    new = raw()
    new["data"]["endpoints"][0]["status"] = -5
    (change,) = diff(new)
    assert change.field == "status"
    assert change.before == f"0 ({STATUS_LABEL})"
    assert change.after == f"-5 ({STATUS_LABEL})"
    assert STATUS_LABEL == "meaning not documented by the aggregator"


def test_provider_name_change_diffs() -> None:
    new = raw()
    new["data"]["endpoints"][0]["provider_name"] = "Other"
    (change,) = diff(new)
    assert (change.field, change.after) == ("provider_name", "Other")


def test_added_and_removed_endpoints_are_sorted() -> None:
    new = raw()
    removed = new["data"]["endpoints"].pop(0)
    extra = copy.deepcopy(removed)
    extra["tag"] = "acme/bf16"
    new["data"]["endpoints"].append(extra)
    changes = diff(new)
    assert [(c.kind, c.tag) for c in changes] == [("added", "acme/bf16"), ("removed", "cirrus/fp8")]
    assert all(c.field is None and c.before is None and c.after is None for c in changes)


def test_supported_parameter_change_and_pricing_object_loss() -> None:
    new = raw()
    new["data"]["endpoints"][0]["supported_parameters"] = ["seed"]
    del new["data"]["endpoints"][0]["pricing"]
    fields = {c.field for c in diff(new)}
    assert fields == {"supported_parameters", "pricing"}


def test_values_are_ascii_safe_and_the_cap_applies_when_printed() -> None:
    new = raw()
    new["data"]["endpoints"][0]["quantization"] = "fp8é" + "x" * 300
    (change,) = diff(new)
    assert change.after is not None and change.after.isascii() and "\\xe9" in change.after
    assert len(change.after) > PRINT_CAP  # stored whole
    shown = printable(change.after)
    assert len(shown) == PRINT_CAP and shown.endswith("...") and shown.isascii()
    assert printable(None) == "-" and printable("fp8") == "fp8"


def test_accepts_normalised_dicts() -> None:
    old = normalise(snap(raw()))
    new = copy.deepcopy(old)
    new["cirrus/fp8"]["quantization"] = "int4"
    (change,) = catalogue_diff(old, new, MODEL)
    assert change.field == "quantization"
    assert catalogue_diff({}, {}, MODEL) == []  # an empty catalogue is a parsed one


@pytest.mark.parametrize("bad", [None, [], "x", {"t": 1}, RefusedError("no")])
def test_anything_else_is_rejected(bad: Any) -> None:
    with pytest.raises(TypeError):
        catalogue_diff(bad, normalise(snap(raw())), MODEL)
    with pytest.raises(TypeError):
        catalogue_diff(normalise(snap(raw())), bad, MODEL)


def test_malformed_catalogue_never_reaches_the_diff_as_empty() -> None:
    bad = raw()
    bad["data"]["endpoints"][0]["tag"] = ""
    with pytest.raises(RefusedError):
        snap(bad)


def test_change_reads_an_unknown_kind_as_changed() -> None:
    data = {"model": MODEL, "tag": "a/b", "kind": "moved", "extra": 1}
    read = CatalogueChange.model_validate(_tolerant(CatalogueChange, data))
    assert read.kind == "changed"


def test_cache_price_and_overrides_changes_diff() -> None:
    new = raw()
    new["data"]["endpoints"][0]["pricing"]["input_cache_read"] = "0.0000005"
    (change,) = diff(new)
    assert change.field == "pricing.input_cache_read" and change.before is None
    new = raw()
    new["data"]["endpoints"][0]["pricing"]["overrides"] = [{"x": 1}]
    (change,) = diff(new)
    assert change.field == "pricing.overrides" and change.before == "[]"
