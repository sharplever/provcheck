"""The bundled envelope schemas and the examples validated against the current one.

The current writer's bundled schema (1.1.0) is compared with one regenerated from the writer
models; a mismatch fails and is never written back. To change the contract, bump the schema
version. An earlier bundled schema (1.0.0) is frozen byte for byte and still served.

The examples are validated here, never regenerated. They were made with:

    provcheck check examples/logs/quickstart.csv --json examples/check.json
    provcheck select examples/check.json --need reasoning-off --json examples/select.json
    provcheck check examples/logs/report-run-1.csv --json run-1.json
    provcheck check examples/logs/report-run-2.csv --json run-2.json
    provcheck report run-1.json run-2.json --public --policy examples/policy.toml \\
        --json examples/report.json --out examples/report.md

`examples/probe.json`, `examples/probe-dry-run.json` and `examples/watch.json` come from
`tests/fixtures/examples_build.py` (scripted replies, injected clock, seeded generator); a test
below compares them with a fresh build.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, get_args

import jsonschema
import pytest
from pydantic import BaseModel

from provcheck import api
from provcheck.cli import main
from provcheck.envelope import (
    SCHEMA_VERSION,
    SCHEMA_VERSIONS,
    CheckEnvelope,
    ProbeEnvelope,
    ReportEnvelope,
    SelectEnvelope,
    WatchEnvelope,
    bundled_schema,
    read_envelope,
    render_schema,
    writer_schema,
)
from provcheck.report import render_markdown

pytestmark = pytest.mark.below_paid_boundary

ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "examples"
VECTORS_1_0_0 = ROOT / "tests" / "vectors" / "envelope-1.0.0"
FORBIDDEN = re.compile(r"clean|compliant", re.IGNORECASE)
KINDS = {"check": CheckEnvelope, "select": SelectEnvelope, "report": ReportEnvelope}


def _normalised(node: Any) -> Any:
    """Drop the known spelling differences between supported pydantic versions, each the
    same constraint written two ways: older ones write a Literal as `{"const": x, "enum":
    [x]}` (newer: `{"const": x}`), newer ones write an open object's
    `"additionalProperties": true`, which is the default when absent."""
    if isinstance(node, dict):
        out = {k: _normalised(v) for k, v in node.items()}
        if "const" in out and out.get("enum") == [out["const"]]:
            del out["enum"]
        if out.get("additionalProperties") is True:
            del out["additionalProperties"]
        return out
    if isinstance(node, list):
        return [_normalised(v) for v in node]
    return node


def _bundled() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(bundled_schema(SCHEMA_VERSION))
    return data


def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(_bundled())


def _example(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
    return data


def test_bundled_schema_matches_writer() -> None:
    assert _normalised(_bundled()) == _normalised(writer_schema()), (
        f"the writer models no longer match the bundled schema {SCHEMA_VERSION}; "
        "a change to the contract needs a new schema version"
    )


def test_bundled_schema_is_a_valid_draft_2020_12_schema() -> None:
    schema = _bundled()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(schema)


# sha256 of src/provcheck/schemas/envelope-1.1.0.json at its freeze. A change to the contract is
# a new schema version, never an edit of this one.
SCHEMA_1_1_0_SHA256 = "c6875d712909bcdbed1c99082abe4e3e60be248848ddbdd2195ffa1b4ddfc9fc"


def test_schema_1_1_0_frozen() -> None:
    text = bundled_schema("1.1.0")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SCHEMA_1_1_0_SHA256
    assert json.loads(text)["title"] == "provcheck result envelope 1.1.0"
    # The file is exactly what the writer models render (newer and older pydantic spell some
    # constraints differently, so the comparison that must hold everywhere is the normalised
    # one in `test_bundled_schema_matches_writer`).
    assert _normalised(json.loads(text)) == _normalised(writer_schema())


def test_schema_versions_are_the_frozen_one() -> None:
    assert SCHEMA_VERSIONS == ("1.0.0", "1.1.0") and SCHEMA_VERSION == "1.1.0"


# sha256 of src/provcheck/schemas/envelope-1.0.0.json as first released: never edited.
SCHEMA_1_0_0_SHA256 = "8c14f17b94ee7e551490d58689308fe8b9383614e6cdab8273cab3b26c11b984"


def test_schema_1_0_0_unchanged() -> None:
    text = bundled_schema("1.0.0")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SCHEMA_1_0_0_SHA256
    assert json.loads(text)["title"] == "provcheck result envelope 1.0.0"


def test_bundled_current_schema_is_in_the_rendered_form() -> None:
    # The writer match itself is `test_bundled_schema_matches_writer` (normalised: pydantic
    # versions spell one constraint differently); this pins the file's canonical rendering.
    text = bundled_schema(SCHEMA_VERSION)
    assert text == render_schema(json.loads(text))


def test_1_0_0_vectors_validate_against_1_0_0_and_are_read() -> None:
    validator = jsonschema.Draft202012Validator(json.loads(bundled_schema("1.0.0")))
    for command, kind in KINDS.items():
        path = VECTORS_1_0_0 / f"{command}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema_version"] == "1.0.0"
        validator.validate(data)
        assert isinstance(read_envelope(path), kind)


def test_reasoning_encoding_is_the_allowlist_and_other() -> None:
    from provcheck.core.model import KNOWN_ENCODINGS
    from provcheck.envelope import ReasoningEncoding

    assert set(get_args(ReasoningEncoding)) == KNOWN_ENCODINGS | {"other"}


def test_every_object_in_the_schema_forbids_additional_properties() -> None:
    defs = _bundled()["$defs"]
    loose = [n for n, d in defs.items() if "properties" in d and d["additionalProperties"]]
    assert loose == []


def test_schema_text_has_no_forbidden_words() -> None:
    assert not FORBIDDEN.search(bundled_schema(SCHEMA_VERSION))


def test_unknown_schema_version_is_refused() -> None:
    from provcheck.errors import InputError

    for version in ("9.9.9", "../envelope-1.0.0", "1.0", ""):
        with pytest.raises(InputError):
            bundled_schema(version)


@pytest.mark.parametrize("command", sorted(KINDS))
def test_examples_validate(command: str) -> None:
    data = _example(f"{command}.json")
    assert data["command"] == command
    _validator().validate(data)
    env = read_envelope(EXAMPLES / f"{command}.json")
    assert isinstance(env, KINDS[command])
    assert env.model_dump(mode="json") == data  # the writer's own output, nothing extra


ALL_EXAMPLES = {
    "check": CheckEnvelope,
    "select": SelectEnvelope,
    "report": ReportEnvelope,
    "probe": ProbeEnvelope,
    "probe-dry-run": ProbeEnvelope,
    "watch": WatchEnvelope,
}


@pytest.mark.parametrize("name", sorted(ALL_EXAMPLES))
def test_all_six_examples_validate_against_1_1_0(name: str) -> None:
    data = _example(f"{name}.json")
    assert data["schema_version"] == "1.1.0"
    _validator().validate(data)
    env = read_envelope(EXAMPLES / f"{name}.json")
    assert isinstance(env, ALL_EXAMPLES[name])
    assert env.model_dump(mode="json") == data


def test_probe_and_watch_examples_are_reproduced_by_the_generator() -> None:
    from tests.fixtures.examples_build import NAMES, build

    made = build()
    assert tuple(made) == NAMES
    for name, env in made.items():
        # `tool_version` moves with every release; the files are rewritten at release time.
        fresh = {**env.model_dump(mode="json"), "tool_version": None}
        shipped = {**_example(f"{name}.json"), "tool_version": None}
        assert fresh == shipped, name


def test_probe_and_watch_examples_are_not_trivial() -> None:
    paid = read_envelope(EXAMPLES / "probe.json")
    dry = read_envelope(EXAMPLES / "probe-dry-run.json")
    watch = read_envelope(EXAMPLES / "watch.json")
    assert isinstance(paid, ProbeEnvelope)
    assert isinstance(dry, ProbeEnvelope)
    assert isinstance(watch, WatchEnvelope)
    assert paid.payload.plan.posts > 0 and paid.run.spend is not None
    assert any(k.verdict.value == "flagged" for k in paid.payload.keys)
    assert paid.payload.label == "public probe: special-casing possible"
    assert dry.payload.plan.posts == 0 and dry.payload.calls == []
    assert dry.run.args["dry_run"] == "yes"
    kinds = {c.kind for c in watch.payload.catalogue_changes}
    assert kinds >= {"added", "removed", "changed"}
    assert {r.status for r in watch.payload.liveness} >= {"usable", "unusable"}
    assert any(b.changed for b in watch.payload.behaviour)


def test_examples_are_not_trivial() -> None:
    check = read_envelope(EXAMPLES / "check.json")
    select = read_envelope(EXAMPLES / "select.json")
    report = read_envelope(EXAMPLES / "report.json")
    assert isinstance(check, CheckEnvelope)
    assert isinstance(select, SelectEnvelope)
    assert isinstance(report, ReportEnvelope)
    assert any(k.verdict.value == "flagged" for k in check.payload.keys)
    assert None in check.payload.measurable_share.values()  # structured output never applied
    assert any(g.ranked for g in select.payload.groups)
    assert any(g.excluded for g in select.payload.groups)
    assert report.payload.rows and report.payload.withheld
    assert {r.verdict for r in report.payload.rows} >= {"flagged", "no_violation_observed"}


def test_example_report_md_is_the_rendered_report_json() -> None:
    env = read_envelope(EXAMPLES / "report.json")
    assert isinstance(env, ReportEnvelope)
    assert (EXAMPLES / "report.md").read_text(encoding="utf-8") == render_markdown(env)


def test_examples_pass_the_public_scrub_and_the_word_rule() -> None:
    # The scrub is repository tooling (tools/), which an unpacked sdist does not hold.
    scan = pytest.importorskip("public_scrub").scan
    names = [f"{n}.json" for n in ALL_EXAMPLES] + ["report.md"]
    files = [EXAMPLES / n for n in names]
    assert scan(files) == []
    for path in files:
        assert not FORBIDDEN.search(path.read_text(encoding="utf-8")), path.name


def test_examples_name_invented_providers_only() -> None:
    allowed = {"acme", "bravo", "cirrus", "delta"}
    check = read_envelope(EXAMPLES / "check.json")
    assert isinstance(check, CheckEnvelope)
    assert {c.provider for c in check.payload.calls} <= allowed
    assert {c.endpoint_key.split("/")[0] for c in check.payload.calls} <= allowed


def test_fresh_check_output_validates() -> None:
    env = api.check([EXAMPLES / "logs" / "quickstart.csv"])
    _validator().validate(json.loads(env.model_dump_json()))


def _with_unknown_fields(tp: Any, value: Any) -> Any:
    """`value` with an unknown field added to every object that is a model."""
    if isinstance(tp, type) and issubclass(tp, BaseModel) and isinstance(value, dict):
        fields = tp.model_fields
        out = {k: _with_unknown_fields(fields[k].annotation, v) for k, v in value.items()}
        out["zz_future_field"] = {"nested": [1, 2]}
        return out
    if isinstance(value, list):
        inner = [a for a in get_args(tp) if a is not type(None)]
        return [_with_unknown_fields(inner[0] if inner else Any, v) for v in value]
    if isinstance(value, dict):
        args = get_args(tp)
        if len(args) == 2 and args[0] is str:  # dict[str, X]: keys are data, not fields
            return {k: _with_unknown_fields(args[1], v) for k, v in value.items()}
        models = [a for a in args if isinstance(a, type) and issubclass(a, BaseModel)]
        if len(models) == 1:  # Optional[Model]
            return _with_unknown_fields(models[0], value)
    return value


@pytest.mark.parametrize("command", sorted(KINDS))
def test_reader_ignores_unknown_fields_in_every_model_of_every_kind(
    command: str, tmp_path: Path
) -> None:
    data = _example(f"{command}.json")
    noisy = _with_unknown_fields(KINDS[command], data)
    assert json.dumps(noisy).count("zz_future_field") > 3
    path = tmp_path / "noisy.json"
    path.write_text(json.dumps(noisy), encoding="utf-8")
    assert read_envelope(path) == read_envelope(EXAMPLES / f"{command}.json")


def test_schema_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema"]) == 0
    out = capsys.readouterr().out
    assert out == bundled_schema(SCHEMA_VERSION)
    assert json.loads(out)["title"] == "provcheck result envelope 1.1.0"
    assert not FORBIDDEN.search(out)
    assert main(["schema", "--schema-version", "1.1.0"]) == 0
    assert capsys.readouterr().out == out
    assert main(["schema", "--schema-version", "1.0.0"]) == 0
    assert capsys.readouterr().out == bundled_schema("1.0.0") != out


@pytest.mark.parametrize("version", ["9.9.9", "../CANARY", "CANARY"])
def test_schema_cli_refuses_an_unknown_version(
    version: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["schema", "--schema-version", version]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "CANARY" not in captured.err and "9.9.9" not in captured.err


def test_the_install_smoke_commands_run_offline(capsys: pytest.CaptureFixture[str]) -> None:
    from provcheck.probe.shapes import load_shape

    for command in ("probe", "watch"):
        assert main([command, "--help"]) == 0
        assert capsys.readouterr().out.startswith(f"usage: provcheck {command}")
    shape = load_shape("builtin:short-text")
    assert shape.builtin and shape.tasks


def test_a_later_select_result_with_a_price_is_read(tmp_path: Path) -> None:
    data = _example("select.json")
    data["schema_version"] = "1.2.0"
    rank = next(r for g in data["payload"]["groups"] for r in g["ranked"])
    rank["price"] = 0.35
    _validator().validate(data)  # the bundled schema already allows a price
    path = tmp_path / "priced.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    env = read_envelope(path)
    assert isinstance(env, SelectEnvelope)
    assert next(r for g in env.payload.groups for r in g.ranked).price == 0.35


def test_example_report_is_reproduced_with_an_injected_date() -> None:
    """No dependence on the system date: the example policy is loaded with `today` set to
    the day after its review, so this holds on any later run."""
    from datetime import date, timedelta

    text = (EXAMPLES / "policy.toml").read_text(encoding="utf-8")
    reviewed = next(line for line in text.splitlines() if line.startswith("reviewed_on"))
    today = date.fromisoformat(reviewed.split("=", 1)[1].strip()) + timedelta(days=1)
    runs = [api.check([EXAMPLES / "logs" / f"report-run-{i}.csv"]) for i in (1, 2)]
    env = api.report(runs, policy=EXAMPLES / "policy.toml", today=today, fmt="json")
    assert env.model_dump(mode="json") == _example("report.json")


def _with_new_enum_values(tp: Any, value: Any, seen: list[str]) -> Any:
    """`value` with every enum and Literal field (but the command) set to a value no current
    writer knows, as a later 1.x writer might."""
    import types
    from enum import Enum
    from typing import Literal, Union, get_origin

    origin, args = get_origin(tp), get_args(tp)
    if isinstance(tp, type) and issubclass(tp, BaseModel) and isinstance(value, dict):
        fields = tp.model_fields
        out = {}
        for k, v in value.items():
            if k == "command":
                out[k] = v
            else:
                out[k] = _with_new_enum_values(fields[k].annotation, v, seen)
        return out
    if origin in (Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        return (
            value
            if value is None or len(inner) != 1
            else _with_new_enum_values(inner[0], value, seen)
        )
    if (isinstance(tp, type) and issubclass(tp, Enum)) or origin is Literal:
        seen.append(str(tp))
        return "zz_new_value"
    if origin is list and isinstance(value, list):
        return [_with_new_enum_values(args[0], v, seen) for v in value]
    if origin is dict and isinstance(value, dict):
        return {k: _with_new_enum_values(args[1], v, seen) for k, v in value.items()}
    return value


@pytest.mark.parametrize("command", sorted(KINDS))
def test_a_later_minor_with_new_enum_values_reads_as_the_cautious_member(
    command: str, tmp_path: Path
) -> None:
    from provcheck.exitcodes import exit_code

    seen: list[str] = []
    data = _with_new_enum_values(KINDS[command], _example(f"{command}.json"), seen)
    data["schema_version"] = "1.2.0"
    assert seen
    path = tmp_path / "later.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    env = read_envelope(path)
    dumped = json.dumps(env.model_dump(mode="json"))
    assert "zz_new_value" not in dumped
    if isinstance(env, ReportEnvelope):
        assert {r.verdict for r in env.payload.rows} == {"inconsistent_across_runs"}
        assert {s.basis for r in env.payload.rows for s in r.runs} == {"measured"}
        assert {s.verdict.value for r in env.payload.rows for s in r.runs} == {
            "insufficient_evidence"
        }
        shapes = [r.shape for r in env.payload.rows]
        assert {s.response_format for s in shapes} == {"other"}
        assert {s.max_tokens_bucket for s in shapes} == {"other"}
        assert exit_code(env) != 0
    if isinstance(env, CheckEnvelope):
        assert {c.source for c in env.payload.calls} == {"unknown"}
        assert {k.verdict.value for k in env.payload.keys} == {"insufficient_evidence"}
        assert exit_code(env) != 0
    if isinstance(env, SelectEnvelope):
        assert exit_code(env) != 0 or not any(g.ranked for g in env.payload.groups)


# --- the new 1.1.0 kinds: probe results and select over them ---------------------------


def _new_kinds() -> dict[str, Any]:
    import tempfile
    from datetime import timedelta
    from decimal import Decimal

    from tests.fixtures.probenet import (
        MISSING,
        NOW,
        VERIFIED,
        Clock,
        Net,
        catalogue,
        ep,
        probe,
        seeded,
    )

    body = catalogue(ep("acme/fp8", "acme"), ep("bravo/bf16", "bravo", quantization="bf16"))
    paid = probe(Net(body))
    dry = probe(Net(body), dry_run=True, cap=None)
    with tempfile.TemporaryDirectory() as state:
        api.watch([paid.payload.calls[0].model], state=state, transport=Net(body), now=Clock())
        changed = catalogue(ep("acme/fp8", "acme", quantization="int4"), ep("cirrus/x", "cirrus"))
        watched = api.watch(
            [paid.payload.calls[0].model],
            state=state,
            results=[paid],
            liveness=True,
            cap=Decimal(1),
            attribution=False,
            allow_byok=True,
            transport=Net(changed, chat_reply=lambda n, _b: MISSING if n == 1 else None),
            prereq=VERIFIED,
            now=lambda: NOW + timedelta(hours=1),
            sleep=lambda _s: None,
            rng=seeded(),
        )
    return {
        "probe": paid,
        "probe-dry-run": dry,
        "select-over-probe": api.select([paid], needs=["reasoning-off"]),
        "watch": watched,
    }


NEW_KINDS = ("probe", "probe-dry-run", "select-over-probe", "watch")


@pytest.mark.parametrize("name", NEW_KINDS)
def test_new_kinds_validate_against_the_bundled_schema(name: str) -> None:
    env = _new_kinds()[name]
    _validator().validate(json.loads(env.model_dump_json()))


@pytest.mark.parametrize("name", NEW_KINDS)
def test_new_kinds_strict_writer_refuses_an_unknown_field(name: str) -> None:
    from pydantic import ValidationError

    env = _new_kinds()[name]
    data = env.model_dump(mode="json")
    noisy = _with_unknown_fields(type(env), data)
    assert json.dumps(noisy).count("zz_future_field") > 3
    with pytest.raises(ValidationError):
        type(env).model_validate(noisy)
    for place in ("payload", "run", "completion"):
        one = json.loads(json.dumps(data))
        one[place]["zz_future_field"] = 1
        with pytest.raises(ValidationError):
            type(env).model_validate(one)


@pytest.mark.parametrize("name", NEW_KINDS)
def test_new_kinds_reader_drops_unknown_fields(name: str, tmp_path: Path) -> None:
    env = _new_kinds()[name]
    noisy = _with_unknown_fields(type(env), env.model_dump(mode="json"))
    path = tmp_path / "noisy.json"
    path.write_text(json.dumps(noisy), encoding="utf-8")
    assert read_envelope(path) == env


@pytest.mark.parametrize("name", NEW_KINDS)
def test_new_kinds_read_unknown_enum_values_as_the_cautious_member(
    name: str, tmp_path: Path
) -> None:
    from provcheck.envelope import ProbeEnvelope
    from provcheck.errors import InputError
    from provcheck.exitcodes import exit_code

    env = _new_kinds()[name]
    seen: list[str] = []
    data = _with_new_enum_values(type(env), env.model_dump(mode="json"), seen)
    data["schema_version"] = "1.2.0"
    assert seen
    path = tmp_path / "later.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    back = read_envelope(path)
    assert "zz_new_value" not in json.dumps(back.model_dump(mode="json"))
    assert back.completion.status.value == "stopped"
    assert exit_code(back) != 0
    if isinstance(back, ProbeEnvelope):
        assert {c.source for c in back.payload.calls} <= {"unknown"}
        assert {k.verdict.value for k in back.payload.keys} <= {"insufficient_evidence"}
        legacy = {**back.run.thresholds, "rules_version": 1}
        old = back.model_copy(update={"run": back.run.model_copy(update={"thresholds": legacy})})
        with pytest.raises(InputError, match="earlier rule version"):
            api.select([old], needs=["reasoning-off"])
