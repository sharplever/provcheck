"""Probe shapes and the plan, offline: reservations, skips with reasons, order, nonce, files."""

from __future__ import annotations

import json
import random
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from provcheck.catalogue import CatalogueSnapshot, parse_catalogue
from provcheck.errors import InputError
from provcheck.money import (
    NO_BOUND,
    SHIPPED_PREREQUISITES,
    BoundProof,
    PaidPrerequisites,
    ShapeLike,
    input_bound,
    reservation,
)
from provcheck.policy import Policy
from provcheck.probe import plan as plan_mod
from provcheck.probe.plan import (
    NOT_COMPUTABLE,
    SKIP_NOT_IN_CATALOGUE,
    SKIP_OVER_CAP,
    SKIP_POLICY,
    make_plan,
    printable,
)
from provcheck.probe.shapes import (
    ProbeShape,
    builtin_names,
    load_shape,
    make_nonce,
    render,
    shape_input_bound,
    wire_fields,
)


def rng(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311 - a seeded test generator, not security


MODEL = "labx/alpha-70b"
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
TODAY = date(2026, 11, 25)
PROOF = BoundProof("Other", 64, 16, "synthetic")
VERIFIED = PaidPrerequisites(
    bounds={"Other": PROOF},
    routing_slug_verified=True,
    max_price_verified=True,
    identity_vocab_verified=True,
    schema_wrapper_verified=True,
)
GOOD = {"prompt": "0.000001", "completion": "0.000004"}


def ep(tag: str, provider: str, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tag": tag,
        "provider_name": provider,
        "service_tier": None,
        "max_completion_tokens": 1000,
        "pricing": GOOD,
    }
    out.update(kw)
    return out


def snap(*endpoints: dict[str, Any], tokenizer: str | None = "Other") -> CatalogueSnapshot:
    data = {
        "data": {
            "id": MODEL,
            "architecture": {"tokenizer": tokenizer},
            "endpoints": list(endpoints),
        }
    }
    return parse_catalogue(MODEL, data, fetched_at=NOW)


def custom(**kw: Any) -> ProbeShape:
    fields: dict[str, Any] = {
        "name": "custom",
        "builtin": False,
        "response_format": "none",
        "schema": None,
        "max_tokens": 64,
        "expected_length": "short",
        "reasoning_encoding": "enabled:false",
        "system": None,
        "literal_think_tags_requested": False,
        "tasks": ("hello",),
    }
    fields.update(kw)
    return ProbeShape(**fields)


SHAPE = load_shape("builtin:short-text")


def plan(snapshot: CatalogueSnapshot, **kw: Any) -> plan_mod.ProbePlan:
    args: dict[str, Any] = {
        "calls": 2,
        "endpoints": None,
        "arms": ("default",),
        "policy": None,
        "prereq": VERIFIED,
        "cap": Decimal(1),
        "rng": rng(1),
    }
    args.update(kw)
    args.setdefault("dry_run", args["cap"] is None)
    return make_plan(snapshot, SHAPE, **args)


def policy(text: str) -> Policy:
    import tomllib

    return Policy.from_dict(tomllib.loads(text), today=TODAY)


# --- built-ins ---------------------------------------------------------------------------------


def test_builtins() -> None:
    assert builtin_names() == (
        "builtin:short-text",
        "builtin:short-json",
        "builtin:long-text",
        "builtin:capped-text",
    )
    caps = {
        "builtin:short-text": 256,
        "builtin:short-json": 256,
        "builtin:long-text": 2048,
        "builtin:capped-text": 64,
    }
    for name in builtin_names():
        shape = load_shape(name)
        assert shape.builtin and shape.name == name
        assert shape.max_tokens == caps[name]
        assert len(shape.tasks) >= 8 and len(set(shape.tasks)) == len(shape.tasks)
        assert not shape.literal_think_tags_requested
        for task in shape.tasks:
            assert task.isascii() and "think" not in task.lower()
    js = load_shape("builtin:short-json")
    assert js.response_format == "json_mode"
    assert all("JSON" in t for t in js.tasks)
    # The long tasks under a 64-token cap: every answer must reach the cap, so the cap binds.
    capped, long = load_shape("builtin:capped-text"), load_shape("builtin:long-text")
    assert capped.tasks == long.tasks and capped.expected_length == "long"
    assert capped.response_format == "none" and capped.system is None


def test_unknown_builtin_refused() -> None:
    with pytest.raises(InputError):
        load_shape("builtin:nope")


def test_shape_satisfies_shapelike() -> None:
    shape: ShapeLike = SHAPE
    assert shape.response_format == "none"


# --- custom shapes -----------------------------------------------------------------------------


def write(tmp_path: Path, obj: Any) -> str:
    path = tmp_path / "shape.json"
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return str(path)


def test_custom_shape_cannot_claim_builtin(tmp_path: Path) -> None:
    path = write(tmp_path, {"name": "builtin:short-text", "tasks": ["x"]})
    shape = load_shape(path)
    assert shape.name == "custom" and shape.builtin is False
    with pytest.raises(InputError):
        load_shape(write(tmp_path, {"builtin": True, "tasks": ["x"]}))


@pytest.mark.parametrize(
    "obj",
    [
        {"tasks": []},
        {},
        {"tasks": [""]},
        {"tasks": [1]},
        {"tasks": ["x"], "schema": {"type": "object"}},
        {"tasks": ["x"], "response_format": "json_schema"},
        {"tasks": ["x"], "response_format": "json_schema", "schema": []},
        {"tasks": ["x"], "response_format": "xml"},
        {"tasks": ["x"], "max_tokens": 0},
        {"tasks": ["x"], "max_tokens": True},
        {"tasks": ["x"], "expected_length": "medium"},
        {"tasks": ["x"], "reasoning_encoding": "on"},
        {"tasks": ["x"], "system": ""},
        {"tasks": ["x"], "system": "s" * 16385},
        {"tasks": ["x" * 16385]},
        {"tasks": ["x"], "literal_think_tags_requested": "yes"},
        {"tasks": ["x"], "extra": 1},
        [],
    ],
)
def test_bad_custom_shape_refused(tmp_path: Path, obj: Any) -> None:
    with pytest.raises(InputError):
        load_shape(write(tmp_path, obj))


@pytest.mark.parametrize("text", ["{", '{"tasks": ["x"], "tasks": ["y"]}', '{"tasks": NaN}'])
def test_bad_json_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(InputError):
        load_shape(write(tmp_path, text))


def test_oversized_file_refused(tmp_path: Path) -> None:
    with pytest.raises(InputError):
        load_shape(write(tmp_path, " " * (4 * 1024 * 1024 + 1)))


def test_missing_file_and_empty_spec_refused(tmp_path: Path) -> None:
    for spec in (str(tmp_path / "absent.json"), str(tmp_path), ""):
        with pytest.raises(InputError) as info:
            load_shape(spec)
        assert tmp_path.name not in repr(info.value) and "absent" not in repr(info.value)


def test_good_custom_shape(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    shape = load_shape(
        write(
            tmp_path,
            {
                "response_format": "json_schema",
                "schema": schema,
                "max_tokens": 100,
                "expected_length": "long",
                "reasoning_encoding": "effort:none",
                "system": "be brief",
                "literal_think_tags_requested": True,
                "tasks": ["a", "b"],
            },
        )
    )
    assert shape.schema == schema and shape.literal_think_tags_requested
    assert shape.tasks == ("a", "b") and shape.system == "be brief"


def test_custom_text_and_path_never_echoed(tmp_path: Path) -> None:
    marker = "zebra-marker-task"
    path = write(tmp_path / ".." / tmp_path.name, {"tasks": [marker], "bogus": marker})
    with pytest.raises(InputError) as info:
        load_shape(path)
    assert marker not in str(info.value) and tmp_path.name not in str(info.value)
    good = load_shape(write(tmp_path, {"tasks": [marker]}))
    out = plan(
        snap(ep("acme", "Acme")), prereq=SHIPPED_PREREQUISITES, cap=None
    )  # plan of a built-in
    assert marker not in repr(out)
    p2 = make_plan(
        snap(ep("acme", "Acme")),
        good,
        calls=1,
        endpoints=None,
        arms=("default",),
        policy=None,
        prereq=VERIFIED,
        cap=Decimal(1),
        dry_run=False,
        rng=rng(0),
    )
    assert marker not in repr(p2) and tmp_path.name not in repr(p2) and p2.shape_name == "custom"


# --- wire and render ---------------------------------------------------------------------------


def test_wire_fields() -> None:
    assert wire_fields(SHAPE) == {"max_tokens": 256, "reasoning": {"enabled": False}}
    js = wire_fields(load_shape("builtin:short-json"))
    assert js["response_format"] == {"type": "json_object"}
    schema = {"type": "object"}
    shape = custom(response_format="json_schema", schema=schema, reasoning_encoding="effort:none")
    fields = wire_fields(shape)
    assert fields["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "probe", "strict": True, "schema": schema},
    }
    assert fields["reasoning"] == {"effort": "none"}


def test_render() -> None:
    shape = custom(system="sys", tasks=("one", "two"))
    msgs = render(shape, 3, "abcd1234")
    assert msgs == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "two\n\nReference: abcd1234"},
    ]
    assert len(render(custom(), 0, "abcd1234")) == 1


def test_nonce_from_rng_reproducible() -> None:
    a = [make_nonce(rng(7)) for _ in range(2)]
    assert a[0] == a[1] and len(a[0]) == 8 and int(a[0], 16) >= 0
    assert a[0] == a[0].lower()
    r = rng(7)
    assert make_nonce(r) != make_nonce(r)


def test_bound_covers_longest_task() -> None:
    shape = custom(tasks=("a" * 10, "b" * 4000))
    bound = shape_input_bound(shape, PROOF)
    for i in range(2):
        real = input_bound(render(shape, i, make_nonce(rng(i))), schema=None, proof=PROOF)
        assert real <= bound
    assert bound > 4000
    assert bound == input_bound(render(shape, 1, "f" * 8), schema=None, proof=PROOF)


def test_bound_counts_the_schema() -> None:
    schema = {"type": "object", "properties": {"k": {"type": "string"}}}
    plain = custom(tasks=("t",))
    with_schema = custom(tasks=("t",), response_format="json_schema", schema=schema)
    assert shape_input_bound(with_schema, PROOF) > shape_input_bound(plain, PROOF)


# --- policy ------------------------------------------------------------------------------------

POLICY = """
version = 1
reviewed_on = 2026-11-20
[providers.acme]
status = "do-not-probe"
[providers.bravo]
status = "anonymised"
aliases = ["cirrus"]
"""


def test_probe_forbidden_matching() -> None:
    pol = policy(POLICY)
    assert pol.probe_forbidden("Acme", None)
    assert pol.probe_forbidden(None, "acme/fp8")
    assert pol.probe_forbidden("Other", "acme")
    assert not pol.probe_forbidden("Bravo", "bravo/x")
    assert not pol.probe_forbidden(None, None)


def test_probe_forbidden_through_alias_and_beside_do_not_publish() -> None:
    pol = policy(
        POLICY
        + '[providers.delta]\nstatus = "do-not-publish"\naliases = ["acme"]\n'
        + '[providers.echo]\nstatus = "do-not-probe"\naliases = ["foxtrot"]\n'
    )
    assert pol.status_of("Acme", None) == "do-not-publish"  # most_restrictive picks the tie
    assert pol.probe_forbidden("Acme", None)  # but do-not-probe still holds
    assert pol.probe_forbidden("Foxtrot", None)


def test_do_not_probe_zero_calls() -> None:
    s = snap(ep("acme", "Acme"), ep("bravo", "Bravo"))
    out = plan(s, policy=policy(POLICY))
    assert [e.tag for e in out.endpoints] == ["bravo"]
    assert {c.tag for c in out.planned} == {"bravo"}
    assert out.skipped[0].tag == "acme" and out.skipped[0].reason == SKIP_POLICY


def test_policy_skip_comes_first_and_covers_unlisted_tags() -> None:
    pol = policy(POLICY)
    s = snap(ep("acme", "Acme", pricing={"prompt": "x"}))
    out = plan(s, policy=pol, endpoints=["acme", "acme/other"])
    assert [(k.tag, k.reason, k.requested) for k in out.skipped] == [
        ("acme", SKIP_POLICY, True),
        ("acme/other", SKIP_POLICY, True),
    ]


# --- skips -------------------------------------------------------------------------------------


def test_skips_with_reasons() -> None:
    s = snap(
        ep("acme", "Acme"),
        ep("bravo", "Bravo", pricing={"prompt": "0.000001", "completion": "0.000004", "zzz": "1"}),
        ep("cirrus", "Cirrus", pricing=None),
        ep("delta", "Delta", max_completion_tokens=None),
        ep("echo", "Echo", pricing={"prompt": "0.001", "completion": "0.01"}),
        ep("foxtrot", "Foxtrot", max_completion_tokens=10**7),
        ep("golf", "Golf"),
        ep("golf/eu", "Golf"),
    )
    out = plan(s, cap=Decimal("0.5"))
    reasons = {k.tag: k.reason for k in out.skipped}
    assert reasons["bravo"].startswith("unbounded pricing (")
    assert reasons["cirrus"] == "unbounded pricing (no pricing object)"
    assert reasons["delta"] == NOT_COMPUTABLE
    assert reasons["foxtrot"] == SKIP_OVER_CAP
    assert reasons["golf"] == "routes to sibling endpoints"
    assert all(not k.requested for k in out.skipped)
    assert "acme" in {e.tag for e in out.endpoints}


def test_not_in_catalogue_and_requested() -> None:
    s = snap(ep("acme", "Acme"), ep("bravo", "Bravo"))
    out = plan(s, endpoints=["bravo", "nope", "bravo"])
    assert [e.tag for e in out.endpoints] == ["bravo"]
    assert [(k.tag, k.reason, k.requested) for k in out.skipped] == [
        ("nope", SKIP_NOT_IN_CATALOGUE, True)
    ]


def test_endpoints_pass_parse_tag() -> None:
    with pytest.raises(InputError):
        plan(snap(ep("acme", "Acme")), endpoints=["Bad Tag"])


def test_identity_problem_skips() -> None:
    s = snap(ep("acme", "Acme"), ep("bravo", "Acme"))  # same provider name: not confirmable
    out = plan(s)
    assert {k.reason for k in out.skipped} == {"identity not confirmable"}


def test_paid_run_skips_a_paid_problem() -> None:
    out = plan(snap(ep("acme", "Acme")), prereq=SHIPPED_PREREQUISITES)
    assert out.planned == () and out.skipped[0].reason == NO_BOUND


def test_over_cap_uses_the_exact_reservation() -> None:
    s = snap(ep("acme", "Acme"))
    bound = shape_input_bound(SHAPE, PROOF)
    cost = reservation(s.endpoints[0], bound)
    assert cost is not None
    ok = plan(s, cap=cost)
    assert [e.reservation for e in ok.endpoints] == [cost]
    assert all(c.reservation == cost and c.input_bound == bound for c in ok.planned)
    over = plan(s, cap=cost - Decimal("0.000000000001"))
    assert over.planned == () and over.skipped[0].reason == SKIP_OVER_CAP


# --- dry run -----------------------------------------------------------------------------------


def test_dry_run_lists_the_problem_and_plans_the_reservation() -> None:
    unverified = PaidPrerequisites(
        bounds={"Other": PROOF},
        routing_slug_verified=False,
        max_price_verified=False,
        identity_vocab_verified=False,
        schema_wrapper_verified=False,
    )
    s = snap(ep("acme", "Acme"))
    out = plan(s, prereq=unverified, cap=None)
    (e,) = out.endpoints
    assert e.paid_problem == "routing not verified"
    assert e.reservation == reservation(s.endpoints[0], shape_input_bound(SHAPE, PROOF))
    assert len(out.planned) == 2 and out.skipped == ()


def test_dry_run_without_a_proof_is_not_computable() -> None:
    out = plan(snap(ep("acme", "Acme")), prereq=SHIPPED_PREREQUISITES, cap=None)
    (e,) = out.endpoints
    assert e.paid_problem == NO_BOUND and e.reservation is None and e.input_bound is None
    assert all(c.reservation is None and c.input_bound is None for c in out.planned)


def test_dry_run_null_max_completion_is_not_computable_and_never_over_cap() -> None:
    s = snap(ep("acme", "Acme", max_completion_tokens=None), ep("bravo", "Bravo"))
    out = plan(s, cap=None)
    by_tag = {e.tag: e for e in out.endpoints}
    assert by_tag["acme"].reservation is None
    assert by_tag["bravo"].reservation is not None and out.skipped == ()


def test_dry_run_still_skips_unbounded_pricing() -> None:
    out = plan(snap(ep("acme", "Acme", pricing={"prompt": "x"})), cap=None)
    assert out.endpoints == () and out.skipped[0].reason.startswith("unbounded pricing")


# --- order -------------------------------------------------------------------------------------


def test_calls_and_arms_count() -> None:
    s = snap(ep("acme", "Acme"), ep("bravo", "Bravo"))
    out = plan(s, calls=8, arms=("default", "require-parameters"))
    assert out.calls_per_endpoint == 16 and out.arms == ("default", "require-parameters")
    for tag in ("acme", "bravo"):
        mine = [c for c in out.planned if c.tag == tag]
        assert len(mine) == 16
        assert sorted((c.arm, c.index) for c in mine) == sorted(
            (a, i) for a in out.arms for i in range(8)
        )
    assert len({c.attempt for c in out.planned}) == 32


def test_seeded_order_interleaves_and_differs() -> None:
    s = snap(ep("acme", "Acme"), ep("bravo", "Bravo"))
    kw: dict[str, Any] = {"calls": 10, "arms": ("default", "require-parameters")}
    a = plan(s, rng=rng(1), **kw)
    again = plan(s, rng=rng(1), **kw)
    b = plan(s, rng=rng(2), **kw)
    assert a.planned == again.planned
    assert [c.attempt for c in a.planned] != [c.attempt for c in b.planned]
    assert sorted(c.attempt for c in a.planned) == sorted(c.attempt for c in b.planned)
    tags = [c.tag for c in a.planned]
    assert tags != sorted(tags) and tags[:20] != ["acme"] * 20  # not grouped by endpoint
    arms = [c.arm for c in a.planned]
    assert arms != sorted(arms)


@pytest.mark.parametrize("calls", [0, 201, True, "2"])
def test_calls_range(calls: Any) -> None:
    with pytest.raises(InputError):
        plan(snap(ep("acme", "Acme")), calls=calls)


@pytest.mark.parametrize("arms", [(), ("default", "default"), ("other",)])
def test_arms_validated(arms: tuple[str, ...]) -> None:
    with pytest.raises(InputError):
        plan(snap(ep("acme", "Acme")), arms=arms)


def test_plan_carries_snapshot_ref_and_shape_name() -> None:
    s = snap(ep("acme", "Acme"))
    out = plan(s)
    assert out.snapshot_ref == s.ref() and out.model == MODEL
    assert out.shape_name == "builtin:short-text"


# --- printing ----------------------------------------------------------------------------------


def test_printable_is_ascii_and_capped() -> None:
    assert printable("été") == "\\xe9t\\xe9"
    assert len(printable("x" * 500)) == 120 and printable("x" * 500).endswith("...")
    assert printable("short") == "short"


ALIAS_POLICY = """
version = 1
reviewed_on = 2026-11-20
[providers.acme]
status = "do-not-probe"
[providers.bravo]
status = "do-not-probe"
aliases = ["Cirrus Cloud"]
[providers.delta]
status = "do-not-publish"
aliases = ["acme"]
"""


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("tag", "provider", "pol"),
    [
        ("zed", "Acme", POLICY),  # the tag prefix names nobody; the catalogue provider does
        ("zed", "Cirrus Cloud", ALIAS_POLICY),  # provider aliases a do-not-probe entry
        ("zed", "Acme", ALIAS_POLICY),  # also do-not-publish through an alias
    ],
)
def test_policy_by_catalogue_provider_name(
    tag: str, provider: str, pol: str, dry_run: bool
) -> None:
    s = snap(ep(tag, provider), ep("ok", "Okprov"))
    out = plan(s, policy=policy(pol), dry_run=dry_run, cap=None if dry_run else Decimal(1))
    assert {c.tag for c in out.planned} == {"ok"}
    assert [e.tag for e in out.endpoints] == ["ok"]
    assert [(k.tag, k.reason) for k in out.skipped] == [(tag, SKIP_POLICY)]


def test_dry_run_must_be_stated() -> None:
    s = snap(ep("acme", "Acme"))
    with pytest.raises(ValueError, match="cap"):
        plan(s, dry_run=False, cap=None)
    with pytest.raises(TypeError):
        make_plan(
            s,
            SHAPE,
            calls=1,
            endpoints=None,
            arms=("default",),
            policy=None,
            prereq=VERIFIED,
            cap=Decimal(1),
            rng=rng(0),
        )  # type: ignore[call-arg]


def test_dry_run_ignores_the_cap() -> None:
    s = snap(ep("foxtrot", "Foxtrot", max_completion_tokens=10**7))
    out = plan(s, dry_run=True, cap=Decimal("0.01"))
    assert out.skipped == () and out.endpoints[0].reservation is not None
    assert plan(s, dry_run=False, cap=Decimal("0.01")).skipped[0].reason == SKIP_OVER_CAP


def test_max_tokens_above_the_endpoint_limit_is_still_planned() -> None:
    s = snap(ep("acme", "Acme", max_completion_tokens=100))  # the shape asks for 256
    out = plan(s)
    assert [e.tag for e in out.endpoints] == ["acme"] and out.skipped == ()
    bound = shape_input_bound(SHAPE, PROOF)
    cost = reservation(s.endpoints[0], bound)
    assert cost is not None and out.endpoints[0].reservation == cost
    # the reservation covers max_completion_tokens (100 x 4e-6) plus the input
    assert cost >= Decimal("0.0004")


def test_a_custom_shape_file_is_limited_in_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from provcheck.probe import shapes

    monkeypatch.setattr(shapes, "MAX_FILE_BYTES", 100)
    path = tmp_path / "shape.json"
    text = json.dumps({"tasks": ["\u00e9" * 60]}, ensure_ascii=False)  # 75 chars, 135 bytes
    assert len(text) <= 100 < len(text.encode("utf-8"))
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InputError, match="file is too large"):
        load_shape(str(path))
    path.write_text(json.dumps({"tasks": ["a" * 40]}), encoding="utf-8")
    assert load_shape(str(path)).tasks == ("a" * 40,)


def test_a_custom_shape_file_is_never_read_past_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from provcheck import io as pio
    from provcheck.probe import shapes

    monkeypatch.setattr(shapes, "MAX_FILE_BYTES", 100)
    path = tmp_path / "big.json"
    path.write_bytes(b" " * 1_000_000)
    sizes: list[int] = []
    real_open = open

    class Spy:
        def __init__(self, fh: Any) -> None:
            self.fh = fh

        def __enter__(self) -> Spy:
            return self

        def __exit__(self, *exc: object) -> None:
            self.fh.close()

        def read(self, size: int = -1) -> bytes:
            sizes.append(size)
            return self.fh.read(size)  # type: ignore[no-any-return]

    monkeypatch.setattr(pio, "open", lambda *a, **k: Spy(real_open(*a, **k)), raising=False)
    with pytest.raises(InputError, match="file is too large"):
        load_shape(str(path))
    assert sizes == [101]


def test_a_custom_shape_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "shape.json"
    path.write_bytes(b'{"tasks": ["\xff"]}')
    with pytest.raises(InputError, match="shape: not UTF-8 text"):
        load_shape(str(path))
