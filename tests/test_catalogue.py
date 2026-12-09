"""The catalogue reader, the pricing rules and the endpoint identity rules, all offline."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck import catalogue as cat
from provcheck.catalogue import (
    MAX_PRICE_PER_TOKEN,
    NORMALISE_FIELDS,
    fetch_catalogue,
    identity_problem,
    normalise,
    observed_endpoint,
    parse_catalogue,
    parse_model_id,
    parse_tag,
)
from provcheck.errors import InputError, RefusedError
from provcheck.net.http import HttpResponse, TransportFailure
from tests.fixtures.http import FakeTransport

FIXTURES = Path(__file__).parent / "fixtures" / "catalogue"
MODEL = "labx/alpha-70b"
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
PATH = ("GET", "/models/labx/alpha-70b/endpoints")


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(), parse_float=Decimal)
    return data


def with_pricing(**changes: Any) -> cat.CatalogueSnapshot:
    data = load("basic.json")
    pricing = data["data"]["endpoints"][0]["pricing"]
    for key, value in changes.items():
        if value is None:
            pricing.pop(key, None)
        else:
            pricing[key] = value
    return parse_catalogue(MODEL, data, fetched_at=NOW)


def first_pricing(**changes: Any) -> cat.Pricing:
    pricing = with_pricing(**changes).endpoints[0].pricing
    assert pricing is not None
    return pricing


def test_round_trip_reads_every_field() -> None:
    snap = parse_catalogue(MODEL, load("basic.json"), fetched_at=NOW)
    assert snap.model == MODEL
    assert snap.tokenizer == "Other"
    assert snap.fetched_at == NOW
    a, b = snap.endpoints
    assert (a.tag, a.provider_name, a.quantization) == ("cirrus/fp8", "Cirrus", "fp8")
    assert a.service_tier is None and a.service_tier_present
    assert a.supported_parameters == frozenset({"temperature", "seed", "stop", "max_tokens"})
    assert (a.status, a.context_length, a.max_prompt_tokens, a.max_completion_tokens) == (
        0,
        32768,
        32000,
        4096,
    )
    assert a.uptime_last_30m == Decimal("99.5")
    assert (b.tag, b.service_tier, b.status, b.max_completion_tokens) == (
        "delta/flex",
        "flex",
        -1,
        None,
    )
    assert b.max_prompt_tokens is None and b.uptime_last_30m is None


def test_price_is_exact_and_bounded() -> None:
    p = first_pricing()
    assert p.input_rate == Decimal("0.000002")
    assert p.output_rate == Decimal("0.000006")
    assert p.request == Decimal("0")
    assert p.bounded and p.reason is None
    assert p.raw.as_dict()["prompt"] == "0.000002"
    assert p.raw.as_dict()["discount"] == "0"
    assert p.raw.as_dict()["overrides"] == "[]"


def test_ignored_keys_do_not_unbound() -> None:
    p = first_pricing(**{"image": "0.5", "audio": "0.5", "web_search": "3", "image_token": "1"})
    assert p.bounded
    assert p.raw.as_dict()["web_search"] == "3"  # kept for diffing


def test_overrides_unbound() -> None:
    p = first_pricing(overrides=[{"conditions": [], "prompt": "0.00001"}])
    assert not p.bounded and p.reason == cat.REASON_OVERRIDES
    assert p.raw.as_dict()["overrides"] != "[]"


@pytest.mark.parametrize(
    "key", ["input_cache_read", "input_cache_write", "input_cache_write_1h", "internal_reasoning"]
)
def test_nonzero_ceilingless_price_unbounds(key: str) -> None:
    p = first_pricing(**{key: "0.000001"})
    assert not p.bounded and p.reason == cat.REASON_NO_CEILING
    assert first_pricing(**{key: "0"}).bounded  # a zero price cannot rise... and is bounded


def test_price_above_ceiling_unbounds() -> None:
    assert Decimal("0.01") == MAX_PRICE_PER_TOKEN
    assert first_pricing(prompt="0.01").bounded
    p = first_pricing(prompt="0.0100001")
    assert not p.bounded and p.reason == cat.REASON_ABOVE_CEILING
    assert not first_pricing(completion="1").bounded
    assert not first_pricing(request="0.5").bounded


def test_unknown_nonzero_key_unbounds() -> None:
    p = first_pricing(brand_new_fee="0.000001")
    assert not p.bounded and p.reason == cat.REASON_UNKNOWN_KEY
    assert first_pricing(brand_new_fee="0").bounded


@pytest.mark.parametrize(
    "bad",
    ["NaN", "-1", "1e400", "Infinity", "", " 1", "0.0000000000001", "abc", "1_0", "\u0661", "-0.1"],
)
def test_bad_amount_unbounds(bad: str) -> None:
    p = first_pricing(prompt=bad)
    assert not p.bounded
    assert p.reason in {cat.REASON_BAD_VALUE, cat.REASON_ABOVE_CEILING}
    assert len(bad) < 3 or bad not in (p.reason or "")


def test_twelve_places_is_the_limit() -> None:
    assert first_pricing(prompt="0.000000000001").bounded
    assert first_pricing(prompt="0.0000000000010").bounded  # trailing zero is not a place
    assert first_pricing(prompt="0.000000000001").raw.as_dict()["prompt"] == "0.000000000001"
    assert first_pricing(prompt="1e-6").raw.as_dict()["prompt"] == "0.000001"
    bad = first_pricing(prompt="0.0000000000001")
    assert not bad.bounded and bad.reason == cat.REASON_BAD_VALUE


def test_non_string_amounts() -> None:
    assert first_pricing(prompt=Decimal("0.000002")).bounded
    assert first_pricing(prompt=0).bounded
    assert not first_pricing(prompt=True).bounded
    assert not first_pricing(prompt=["1"]).bounded
    assert not first_pricing(prompt=None, completion="0.1").bounded


def test_missing_prompt_or_completion_unbounds() -> None:
    p = first_pricing(prompt=None)
    assert not p.bounded and p.reason == cat.REASON_MISSING
    assert not first_pricing(completion=None).bounded


HUGE = ["1e999999999999999999999999", "0e99999999999999999999999", "1E+99999999999999999999"]


@pytest.mark.parametrize("huge", HUGE)
def test_huge_exponent_is_unusable_not_a_crash(huge: str) -> None:
    for key in ("prompt", "completion", "request", "input_cache_read", "internal_reasoning"):
        p = first_pricing(**{key: huge})
        assert not p.bounded and p.reason == cat.REASON_BAD_VALUE
        assert p.raw.as_dict()[key] == cat.RAW_UNUSABLE
    for key in ("image", "audio_output", "discount"):  # ignored keys: no effect on the bound
        p = first_pricing(**{key: huge})
        assert p.bounded and p.raw.as_dict()[key] == cat.RAW_UNUSABLE
    assert not first_pricing(brand_new_fee=huge).bounded


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0, "0"),
        (False, "false"),
        ("", '""'),
        ({}, "{}"),
        ("none", '"none"'),
        (Decimal("0.0"), '"0.0"'),
    ],
)
def test_any_non_empty_overrides_value_unbounds(value: Any, text: str) -> None:
    p = first_pricing(overrides=value)
    assert not p.bounded and p.reason == cat.REASON_OVERRIDES
    assert p.raw.as_dict()["overrides"] == text


@pytest.mark.parametrize("value", [[], None])
def test_empty_overrides_stay_bounded(value: Any) -> None:
    p = first_pricing(overrides=value)
    assert p.bounded and p.raw.as_dict()["overrides"] == "[]"


def test_pricing_absent_or_not_an_object_is_none() -> None:
    data = load("basic.json")
    data["data"]["endpoints"][0].pop("pricing")
    data["data"]["endpoints"][1]["pricing"] = "free"
    a, b = parse_catalogue(MODEL, data, fetched_at=NOW).endpoints
    assert a.pricing is None and b.pricing is None
    assert normalise(parse_catalogue(MODEL, data, fetched_at=NOW))["cirrus/fp8"]["pricing"] is None


def test_garbage_in_an_ignored_key_does_not_unbound() -> None:
    p = first_pricing(image="NaN")
    assert p.bounded and p.raw.as_dict()["image"] == cat.RAW_UNUSABLE


def test_changed_non_maximum_price_diffs() -> None:
    before = normalise(with_pricing())
    cache = normalise(with_pricing(input_cache_read="0.000001"))
    assert before != cache
    assert before["delta/flex"] == cache["delta/flex"]
    assert normalise(with_pricing(image="0.2")) != before  # an ignored price still diffs
    over = normalise(with_pricing(overrides=[{"prompt": "1"}]))
    assert over != before


def test_normalise_fields_and_ref() -> None:
    snap = parse_catalogue(MODEL, load("basic.json"), fetched_at=NOW)
    norm = normalise(snap)
    assert set(norm) == {"cirrus/fp8", "delta/flex"}
    assert tuple(norm["cirrus/fp8"]) == NORMALISE_FIELDS
    assert "provider_name" in NORMALISE_FIELDS
    assert norm["cirrus/fp8"]["provider_name"] == "Cirrus"
    assert "uptime_last_30m" not in norm["cirrus/fp8"]
    assert norm["cirrus/fp8"]["supported_parameters"] == [
        "max_tokens",
        "seed",
        "stop",
        "temperature",
    ]
    assert norm["delta/flex"]["status"] == -1
    ref = snap.ref()
    assert set(ref) == {"model", "fetched_at", "sha256"}
    assert ref["model"] == MODEL and ref["fetched_at"] == NOW.isoformat()
    assert len(ref["sha256"]) == 64
    # uptime does not move the hash; a status change does
    data = load("basic.json")
    data["data"]["endpoints"][0]["uptime_last_30m"] = Decimal("1.5")
    assert parse_catalogue(MODEL, data, fetched_at=NOW).ref()["sha256"] == ref["sha256"]
    data["data"]["endpoints"][0]["status"] = -5
    assert parse_catalogue(MODEL, data, fetched_at=NOW).ref()["sha256"] != ref["sha256"]


def test_provider_name_change_diffs() -> None:
    data = load("basic.json")
    before = parse_catalogue(MODEL, data, fetched_at=NOW)
    data["data"]["endpoints"][0]["provider_name"] = "Cirrus Two"
    after = parse_catalogue(MODEL, data, fetched_at=NOW)
    assert normalise(before) != normalise(after)
    assert before.ref()["sha256"] != after.ref()["sha256"]


def test_status_is_diffed_raw_and_never_filters() -> None:
    data = load("basic.json")
    data["data"]["endpoints"][0]["status"] = -10
    snap = parse_catalogue(MODEL, data, fetched_at=NOW)
    assert len(snap.endpoints) == 2 and snap.endpoints[0].status == -10
    data["data"]["endpoints"][0]["status"] = True
    assert parse_catalogue(MODEL, data, fetched_at=NOW).endpoints[0].status is None


def test_siblings_unprobeable() -> None:
    snap = parse_catalogue(MODEL, load("siblings.json"), fetched_at=NOW)
    assert identity_problem(snap, "acme") == cat.PROBLEM_SIBLINGS
    assert identity_problem(snap, "acme/fp8") == cat.PROBLEM_IDENTITY  # same provider and tier
    assert identity_problem(snap, "bravo/fp8") == "routes to sibling endpoints"
    assert identity_problem(snap, "bravo/fp8/flex") is None
    assert identity_problem(snap, "nope") == "tag missing or malformed"
    assert identity_problem(snap, "../x") == "tag missing or malformed"
    assert identity_problem(snap, "") == "tag missing or malformed"


def test_unknown_identity_rows_are_possible_twins() -> None:
    snap = parse_catalogue(MODEL, load("unknowns.json"), fetched_at=NOW)
    # cirrus has no provider_name, delta has no tier key: each cannot be confirmed itself,
    assert identity_problem(snap, "cirrus") == "identity not confirmable"
    assert identity_problem(snap, "delta") == "identity not confirmable"
    # and the nameless one could be the very endpoint a named row stands for
    assert identity_problem(snap, "bravo/fp8/flex") == "identity not confirmable"
    only = load("unknowns.json")
    only["data"]["endpoints"] = [e for e in only["data"]["endpoints"] if e["tag"] != "cirrus"]
    snap2 = parse_catalogue(MODEL, only, fetched_at=NOW)
    assert identity_problem(snap2, "bravo/fp8/flex") is None  # Delta is another provider
    # a same-provider endpoint with an unknown tier is a possible twin
    only["data"]["endpoints"].append({"tag": "bravo/fp8", "provider_name": "Bravo", "pricing": {}})
    snap3 = parse_catalogue(MODEL, only, fetched_at=NOW)
    assert identity_problem(snap3, "bravo/fp8/flex") == "identity not confirmable"
    assert identity_problem(snap3, "bravo/fp8") == "routes to sibling endpoints"


def test_absent_vs_null_tier() -> None:
    snap = parse_catalogue(MODEL, load("unknowns.json"), fetched_at=NOW)
    by = {e.tag: e for e in snap.endpoints}
    assert by["cirrus"].service_tier_present and by["cirrus"].service_tier is None
    assert not by["delta"].service_tier_present
    data = load("siblings.json")
    data["data"]["endpoints"][0]["service_tier"] = 5
    assert not parse_catalogue(MODEL, data, fetched_at=NOW).endpoints[0].service_tier_present


def test_identity_ok_on_clean_catalogue() -> None:
    snap = parse_catalogue(MODEL, load("basic.json"), fetched_at=NOW)
    assert identity_problem(snap, "cirrus/fp8") is None
    assert identity_problem(snap, "delta/flex") is None


def test_observed_endpoint_exact_match_only() -> None:
    snap = parse_catalogue(MODEL, load("siblings.json"), fetched_at=NOW)
    assert observed_endpoint(snap, "Bravo", "flex", tier_present=True) == "bravo/fp8/flex"
    assert observed_endpoint(snap, "Bravo", None, tier_present=True) == "bravo/fp8"
    assert observed_endpoint(snap, "bravo", "flex", tier_present=True) is None  # case differs
    assert observed_endpoint(snap, "Bravo", None, tier_present=False) is None  # absent tier
    assert observed_endpoint(snap, None, None, tier_present=True) is None
    assert observed_endpoint(snap, "Acme", None, tier_present=True) is None  # two matches
    assert observed_endpoint(snap, "Nobody", None, tier_present=True) is None


def test_observed_endpoint_never_names_a_tag_beside_a_possible_twin() -> None:
    data = load("siblings.json")
    clean = parse_catalogue(MODEL, data, fetched_at=NOW)
    assert observed_endpoint(clean, "Bravo", "flex", tier_present=True) == "bravo/fp8/flex"
    absent = copy.deepcopy(data)
    absent["data"]["endpoints"].append({"tag": "bravo/x", "provider_name": "Bravo"})
    snap = parse_catalogue(MODEL, absent, fetched_at=NOW)
    assert observed_endpoint(snap, "Bravo", "flex", tier_present=True) is None  # absent-tier twin
    nameless = copy.deepcopy(data)
    nameless["data"]["endpoints"].append({"tag": "zed", "service_tier": None})
    snap = parse_catalogue(MODEL, nameless, fetched_at=NOW)
    assert observed_endpoint(snap, "Bravo", "flex", tier_present=True) is None  # nameless twin
    only_nameless = parse_catalogue(MODEL, load("unknowns.json"), fetched_at=NOW)
    assert observed_endpoint(only_nameless, "Delta", None, tier_present=True) is None


def test_duplicate_tags_refused_in_either_order() -> None:
    data = load("basic.json")
    eps = data["data"]["endpoints"]
    for order in ([*eps, copy.deepcopy(eps[0])], [copy.deepcopy(eps[1]), *eps]):
        bad = copy.deepcopy(data)
        bad["data"]["endpoints"] = order
        with pytest.raises(RefusedError) as err:
            parse_catalogue(MODEL, bad, fetched_at=NOW)
        assert "cirrus" not in str(err.value) and "delta" not in str(err.value)


def test_wrong_model_id_refused_without_echo() -> None:
    data = load("basic.json")
    data["data"]["id"] = "secretlab/other-model"
    with pytest.raises(RefusedError) as err:
        parse_catalogue(MODEL, data, fetched_at=NOW)
    assert "secretlab" not in str(err.value) and "alpha" not in str(err.value)
    data["data"].pop("id")
    with pytest.raises(RefusedError):
        parse_catalogue(MODEL, data, fetched_at=NOW)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("data"),
        lambda d: d["data"].pop("endpoints"),
        lambda d: d["data"].update(endpoints="x"),
        lambda d: d["data"]["endpoints"].append("x"),
        lambda d: d["data"]["endpoints"][0].update(tag="Bad Tag!"),
        lambda d: d["data"]["endpoints"][0].pop("tag"),
        lambda d: d["data"]["endpoints"][0].update(tag=3),
    ],
)
def test_unusable_catalogue_refused(mutate: Any) -> None:
    data = load("basic.json")
    mutate(data)
    with pytest.raises(RefusedError) as err:
        parse_catalogue(MODEL, data, fetched_at=NOW)
    assert "Bad Tag" not in str(err.value)
    with pytest.raises(RefusedError):
        parse_catalogue(MODEL, [], fetched_at=NOW)


def test_optional_fields_degrade_to_none() -> None:
    data = load("basic.json")
    ep = data["data"]["endpoints"][0]
    ep.update(
        provider_name="",
        quantization=7,
        supported_parameters=["a", 1],
        context_length=Decimal("3.5"),
        max_completion_tokens=-4,
        uptime_last_30m="high",
    )
    data["data"]["architecture"] = []
    snap = parse_catalogue(MODEL, data, fetched_at=NOW)
    e = snap.endpoints[0]
    assert e.provider_name is None and e.quantization is None
    assert e.supported_parameters is None and e.context_length is None
    assert e.max_completion_tokens is None and e.uptime_last_30m is None
    assert snap.tokenizer is None
    assert normalise(snap)["cirrus/fp8"]["supported_parameters"] is None


def test_fetch_catalogue_requests_the_endpoints_path() -> None:
    t = FakeTransport({PATH: [HttpResponse(200, load("basic.json"))]})
    snap = fetch_catalogue(t, MODEL, now=NOW)
    assert snap.model == MODEL and snap.fetched_at == NOW
    assert [(s.method, s.path, s.params) for s in t.sent] == [("GET", PATH[1], None)]


def test_fetch_catalogue_failures_are_refusals_without_detail() -> None:
    cases: list[Any] = [
        HttpResponse(404, {"error": {"code": 404, "message": "no such labx model"}}),
        HttpResponse(200, None),
        HttpResponse(200, ["x"]),
        TransportFailure("timeout"),
    ]
    for reply in cases:
        t = FakeTransport({PATH: [reply]})
        with pytest.raises(RefusedError) as err:
            fetch_catalogue(t, MODEL, now=NOW)
        assert "labx" not in str(err.value)
    t = FakeTransport({PATH: [HttpResponse(404, {"error": {"code": 404}})]})
    with pytest.raises(RefusedError, match=r"HTTP 404 \(code 404\)"):
        fetch_catalogue(t, MODEL, now=NOW)


def test_fetch_validates_the_model_before_any_request() -> None:
    t = FakeTransport({})
    with pytest.raises(InputError):
        fetch_catalogue(t, "../etc/passwd", now=NOW)
    assert t.sent == []


@pytest.mark.parametrize(
    "bad",
    [
        "../x/y",
        "a/../b",
        "a/b?x=1",
        "a/b c",
        "https://evil.example/a/b",
        "a/b/c",
        "nomodel",
        "",
        "/a/b",
        "A/b",
        "a/b#f",
        "a/b%2e",
        "a/" + "x" * 129,
        "a" * 65 + "/b",
        "a/b\n",
        "é/b",
        "a/.b",
    ],
)
def test_bad_model_ids_refused_without_echo(bad: str) -> None:
    with pytest.raises(InputError) as err:
        parse_model_id(bad)
    assert len(bad) < 4 or bad not in str(err.value)


def test_good_model_ids() -> None:
    assert parse_model_id("labx/alpha-70b") == ("labx", "alpha-70b")
    assert parse_model_id("lab.x_1/Model-7B:free+x.1") == ("lab.x_1", "Model-7B:free+x.1")
    with pytest.raises(InputError):
        parse_model_id(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "tag", ["acme", "acme/fp8", "bravo/fp8/us/flex", "a.b-c_d/x", "acme/" + "x" * 64]
)
def test_good_tags(tag: str) -> None:
    assert parse_tag(tag) == tag


@pytest.mark.parametrize(
    "bad", ["", "/", "acme/", "/acme", "a//b", "A/b", "a/b/c/d/e", "a b", "a/../b", "a?b", "a\n"]
)
def test_bad_tags_refused_without_echo(bad: str) -> None:
    with pytest.raises(InputError) as err:
        parse_tag(bad)
    assert len(bad) < 4 or bad not in str(err.value)


# --- bounded cost, the tier's presence, long tags -----------------------------------------


def _one(**endpoint: Any) -> cat.CatalogueSnapshot:
    entry = {"tag": "acme/fp8", "provider_name": "acme", "service_tier": None, **endpoint}
    body = {"data": {"id": MODEL, "endpoints": [entry]}}
    return parse_catalogue(MODEL, body, fetched_at=NOW)


@pytest.mark.parametrize("exponent", ["1E+2000000", "1E-2000000", "7.5E+999999999"])
def test_huge_exponents_in_overrides_stay_short(exponent: str) -> None:
    snap = _one(pricing={"prompt": "0", "completion": "0", "overrides": [{"p": Decimal(exponent)}]})
    assert snap.endpoints[0].pricing is not None
    text = snap.endpoints[0].pricing.raw.overrides
    assert len(text) < 100 and not snap.endpoints[0].pricing.bounded
    assert snap.ref()["sha256"]  # hashing the normalised form is bounded too


def test_ordinary_override_numbers_keep_their_text() -> None:
    snap = _one(pricing={"prompt": "0", "completion": "0", "overrides": [{"p": Decimal("0.50")}]})
    assert snap.endpoints[0].pricing is not None
    assert snap.endpoints[0].pricing.raw.overrides == '[{"p":"0.50"}]'


def test_trailing_zeros_are_stripped_in_linear_time() -> None:
    import time

    zeros = "0" * 200_000
    start = time.perf_counter()
    snap = _one(pricing={"prompt": "0.000001" + zeros, "completion": Decimal("0.000004" + zeros)})
    assert time.perf_counter() - start < 1.0
    pricing = snap.endpoints[0].pricing
    assert pricing is not None and pricing.bounded
    assert dict(pricing.raw.prices) == {"prompt": "0.000001", "completion": "0.000004"}


def test_a_tier_null_and_a_tier_absent_normalise_apart() -> None:
    from provcheck.watch.diff import catalogue_diff

    present = _one(pricing={"prompt": "0", "completion": "0"})
    body = {
        "data": {
            "id": MODEL,
            "endpoints": [
                {
                    "tag": "acme/fp8",
                    "provider_name": "acme",
                    "pricing": {"prompt": "0", "completion": "0"},
                }
            ],
        }
    }
    absent = parse_catalogue(MODEL, body, fetched_at=NOW)
    assert normalise(present) != normalise(absent)
    for old, new in ((present, absent), (absent, present)):
        changes = catalogue_diff(old, new, MODEL)
        assert [c.field for c in changes] == ["service_tier_present"]


def test_a_long_valid_tag_is_kept_whole_in_the_probe_facts() -> None:
    from provcheck import api

    tag = "/".join(["a" * 64, "b" * 64, "c" * 64, "d" * 64])
    assert len(tag) == 259
    snap = _one(tag=tag)
    (facts,) = api._facts(snap)
    assert facts.tag == tag
