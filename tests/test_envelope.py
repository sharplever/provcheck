from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from provcheck import api
from provcheck.core.aggregate import KeyResult
from provcheck.envelope import (
    NOTICE,
    SCHEMA_VERSION,
    CheckEnvelope,
    CompletionStatus,
    ProbeEnvelope,
    PublicRun,
    Run,
    read_envelope,
)
from provcheck.errors import InputError, ToolError
from provcheck.io import write_atomic
from tests.fixtures.csvlog import write_csv
from tests.fixtures.synth import make_calls

pytestmark = pytest.mark.below_paid_boundary


@pytest.fixture
def env(tmp_path: Path) -> CheckEnvelope:
    recs = make_calls(10, rate=0.3, severe_share=0.0, seed=3)
    return api.check([write_csv(tmp_path / "log.csv", recs)])


def _dump(env: CheckEnvelope) -> dict[str, Any]:
    return json.loads(env.model_dump_json())


def _write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_common_fields(env: CheckEnvelope) -> None:
    assert env.schema_version == SCHEMA_VERSION
    assert env.command == "check"
    assert env.notice == NOTICE == "private: contains account-linkable ids — do not publish"
    assert uuid.UUID(env.result_id).version == 4
    assert env.completion.status is CompletionStatus.complete
    assert env.run.started <= env.run.finished
    assert env.run.args == {"command": "check", "format": "auto", "think_tags": "on"}
    assert env.run.spend is None
    assert env.catalogue_snapshot_ref is None
    assert env.run.thresholds["n_min"] == 8
    assert env.run.thresholds["min_reasoning_tokens"] == 32
    assert env.run.thresholds["reasoning_share_above"] == 0.10
    assert env.run.thresholds["severe_share_at_least"] == 0.50
    assert env.run.thresholds["max_tokens_tolerance"] == 0


def test_shapes_map_hash_to_canonical(env: CheckEnvelope) -> None:
    hashes = {c.shape_hash for c in env.payload.calls}
    assert set(env.run.shapes) == hashes
    for canonical in env.run.shapes.values():
        assert canonical.startswith('{"v":1,')


def test_payload_contents(env: CheckEnvelope) -> None:
    assert len(env.payload.calls) == 10
    assert {k.check for k in env.payload.keys} == set(env.payload.measurable_share)
    assert env.payload.measurable_share["reasoning_off"] == 1.0
    # No call asked for structured output: no share at all, not a share of zero.
    assert env.payload.measurable_share["structured_output"] is None


def test_writer_is_strict(env: CheckEnvelope) -> None:
    data = _dump(env)
    data["surprise"] = 1
    with pytest.raises(ValidationError):
        CheckEnvelope.model_validate(data)


def _props(schema: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    out = []
    for name, sub in schema.get("$defs", {}).items():
        for prop, body in sub.get("properties", {}).items():
            out.append((name, prop, body))
    return out


def test_every_payload_field_carries_provenance() -> None:
    schema = CheckEnvelope.model_json_schema()
    payload_models = {"CheckPayload", "CallEvidence", "KeyResult", "CallOutcome", "Info"}
    seen = set()
    for model, prop, body in _props(schema):
        if model not in payload_models:
            continue
        seen.add(model)
        expected = "catalogue" if prop in {"qualifier", "qualifiers"} else "measured"
        assert body.get("provenance") == expected, (model, prop)
    assert seen == payload_models


def test_round_trip_through_reader(env: CheckEnvelope, tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    write_atomic(path, env.model_dump_json())
    assert read_envelope(path) == env


def test_reader_ignores_unknown_fields(env: CheckEnvelope, tmp_path: Path) -> None:
    data = _dump(env)
    data["future_field"] = {"x": 1}
    data["payload"]["keys"][0]["future"] = 2
    data["payload"]["calls"][0]["outcomes"]["reasoning_off"]["future"] = 3
    assert read_envelope(_write(tmp_path, data)) == env


def test_reader_maps_unknown_enum_values_to_unmeasurable(
    env: CheckEnvelope, tmp_path: Path
) -> None:
    data = _dump(env)
    data["payload"]["calls"][0]["outcomes"]["reasoning_off"]["cls"] = "half_honoured"
    data["payload"]["keys"][0]["verdict"] = "spotless"
    data["payload"]["calls"][0]["source"] = "zeta-router"
    data["completion"]["status"] = "paused"
    got = read_envelope(_write(tmp_path, data))
    assert got.payload.calls[0].outcomes["reasoning_off"].cls.value == "unmeasurable"
    # A verdict has no "unmeasurable": an unknown one never reads as a pass.
    assert got.payload.keys[0].verdict.value == "insufficient_evidence"
    assert got.payload.calls[0].source == "unknown"
    assert got.completion.status is CompletionStatus.stopped


def test_reader_maps_unknown_qualifier_to_not_captured(env: CheckEnvelope, tmp_path: Path) -> None:
    data = _dump(env)
    for call in data["payload"]["calls"]:
        out = call["outcomes"]["reasoning_off"]
        if out["cls"] == "not_honoured":
            out["qualifier"] = "pinky_promised"
            break
    else:
        pytest.fail("fixture has no violation")
    got = read_envelope(_write(tmp_path, data))
    quals = [c.outcomes["reasoning_off"].qualifier for c in got.payload.calls]
    assert any(q is not None and q.value == "promise_not_captured" for q in quals)


@pytest.mark.parametrize("version", ["2.0.0", "0.9.0", "1", "one", None])
def test_reader_refuses_unsupported_major(
    env: CheckEnvelope, tmp_path: Path, version: str | None
) -> None:
    data = _dump(env)
    data["schema_version"] = version
    with pytest.raises(InputError, match="schema"):
        read_envelope(_write(tmp_path, data))


def test_reader_accepts_a_newer_minor(env: CheckEnvelope, tmp_path: Path) -> None:
    data = _dump(env)
    data["schema_version"] = "1.7.0"
    assert read_envelope(_write(tmp_path, data)).payload == env.payload


def test_reader_refuses_unknown_command(env: CheckEnvelope, tmp_path: Path) -> None:
    data = _dump(env)
    data["command"] = "zz_future_command"
    with pytest.raises(InputError, match="command"):
        read_envelope(_write(tmp_path, data))


def test_reader_errors_never_echo_values(env: CheckEnvelope, tmp_path: Path) -> None:
    data = _dump(env)
    data["payload"]["keys"][0]["n_total"] = "CANARY-VALUE"
    data["payload"]["keys"][0]["CANARY-FIELD"] = 1
    with pytest.raises(InputError) as info:
        read_envelope(_write(tmp_path, data))
    assert "CANARY" not in str(info.value)
    bad = tmp_path / "bad.json"
    bad.write_text("{CANARY-NOT-JSON", encoding="utf-8")
    with pytest.raises(InputError) as info:
        read_envelope(bad)
    assert "CANARY" not in str(info.value)


def test_write_atomic_failure_leaves_no_file(tmp_path: Path) -> None:
    blocker = tmp_path / "CANARY-FILE"
    blocker.write_text("x", encoding="utf-8")
    target = blocker / "out.json"
    with pytest.raises(ToolError) as info:
        write_atomic(target, "{}")
    assert "CANARY" not in str(info.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["CANARY-FILE"]


def test_write_atomic_replaces_whole_file(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    write_atomic(target, "first, longer text\n")
    write_atomic(target, "second\n")
    assert target.read_bytes() == b"second\n"
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_write_atomic_failure_after_temp_file_removes_it(tmp_path: Path) -> None:
    target = tmp_path / "a-directory"
    target.mkdir()
    with pytest.raises(ToolError, match="cannot write"):
        write_atomic(target, "{}")
    assert [p.name for p in tmp_path.iterdir()] == ["a-directory"]


def test_exit_code_for_an_incomplete_run(env: CheckEnvelope) -> None:
    from provcheck.envelope import Completion
    from provcheck.exitcodes import exit_code

    flagged = exit_code(env)
    assert flagged == 1
    partial = Completion(status=CompletionStatus.partial, reason="cap reached")
    assert exit_code(env.model_copy(update={"completion": partial})) == 1
    calm = env.payload.model_copy(update={"keys": [k for k in env.payload.keys if k.k_not == 0]})
    assert exit_code(env.model_copy(update={"completion": partial, "payload": calm})) == 3


@pytest.mark.parametrize("paths", ["log.csv", Path("log.csv"), []])
def test_api_check_refuses_a_bare_path_or_nothing(paths: Any) -> None:
    with pytest.raises(InputError):
        api.check(paths)


def _reachable_models() -> set[type[Any]]:
    """Every pydantic model reachable from the three envelope kinds."""
    from typing import get_args

    from pydantic import BaseModel

    from provcheck.envelope import ReportEnvelope, SelectEnvelope

    seen: set[type[Any]] = set()

    def walk(tp: Any) -> None:
        if isinstance(tp, type) and issubclass(tp, BaseModel):
            if tp in seen:
                return
            seen.add(tp)
            for field in tp.model_fields.values():
                walk(field.annotation)
            return
        for arg in get_args(tp):
            walk(arg)

    for model in (CheckEnvelope, ProbeEnvelope, SelectEnvelope, ReportEnvelope):
        walk(model)
    return seen


def test_every_writer_model_forbids_extra_fields() -> None:
    models = _reachable_models()
    assert {
        "CallEvidence",
        "KeyResult",
        "CallOutcome",
        "Info",
        "RunStat",
        "Rank",
        "EndpointFacts",
        "SkippedRow",
        "ProbePlanSummary",
        "ProbePayload",
    } <= {m.__name__ for m in models}
    loose = sorted(m.__name__ for m in models if m.model_config.get("extra") != "forbid")
    assert loose == []


def test_nested_writer_models_refuse_unknown_fields(env: CheckEnvelope) -> None:
    for place in (
        lambda d: d["payload"]["keys"][0],
        lambda d: d["payload"]["calls"][0],
        lambda d: d["payload"]["calls"][0]["info"],
        lambda d: d["payload"]["calls"][0]["outcomes"]["reasoning_off"],
    ):
        data = _dump(env)
        place(data)["surprise"] = 1
        with pytest.raises(ValidationError):
            CheckEnvelope.model_validate(data)


def test_reader_ignores_unknown_fields_at_every_level(env: CheckEnvelope, tmp_path: Path) -> None:
    data = _dump(env)
    data["completion"]["future"] = 1
    data["run"]["future"] = 1
    data["payload"]["future"] = 1
    data["payload"]["calls"][0]["future"] = 1
    data["payload"]["calls"][0]["info"]["future"] = 1
    assert read_envelope(_write(tmp_path, data)) == env


def test_writer_emits_null_spend_and_catalogue_ref(env: CheckEnvelope) -> None:
    data = _dump(env)
    assert data["run"]["spend"] is None
    assert data["catalogue_snapshot_ref"] is None


def test_reader_reads_a_later_minor_that_fills_spend_and_catalogue_ref(
    env: CheckEnvelope, tmp_path: Path
) -> None:
    data = _dump(env)
    data["schema_version"] = "1.3.0"
    data["run"]["spend"] = {"currency": "USD", "total": "0.42", "calls": 10}
    data["catalogue_snapshot_ref"] = {"sha256": "ab" * 32, "taken_at": "2026-11-24"}
    got = read_envelope(_write(tmp_path, data))
    assert got.payload == env.payload
    assert got.run.spend == {"currency": "USD", "total": "0.42", "calls": 10}
    assert got.catalogue_snapshot_ref == {"sha256": "ab" * 32, "taken_at": "2026-11-24"}


def test_every_probe_payload_field_carries_provenance() -> None:
    schema = ProbeEnvelope.model_json_schema()
    catalogue = {("ProbePayload", "endpoints"), ("ProbePlanSummary", "reservation_per_call")}
    payload_models = {"ProbePayload", "EndpointFacts", "ProbePlanSummary", "SkippedRow"}
    seen = set()
    for model, prop, body in _props(schema):
        if model not in payload_models:
            continue
        seen.add(model)
        from_catalogue = model == "EndpointFacts" or (model, prop) in catalogue
        assert body.get("provenance") == ("catalogue" if from_catalogue else "measured"), (
            model,
            prop,
        )
    assert seen == payload_models


def test_reader_maps_an_unknown_not_rankable_code_to_other(tmp_path: Path) -> None:
    from provcheck import api as _api
    from provcheck.envelope import SelectEnvelope
    from tests.fixtures.probenet import MISSING, Net, catalogue, ep, probe

    net = Net(
        catalogue(ep("acme/fp8", "acme")), gen_reply=lambda n, _r: MISSING if n <= 15 else None
    )
    out = _api.select([probe(net)], needs=["reasoning-off"])
    data = out.model_dump(mode="json")
    [rank] = data["payload"]["groups"][0]["insufficient"]
    assert rank["not_rankable_code"] == "mostly_unmeasurable"
    rank["not_rankable_code"] = "zz_new_code"
    back = read_envelope(_write(tmp_path, data))
    assert isinstance(back, SelectEnvelope)
    assert back.payload.groups[0].insufficient[0].not_rankable_code == "other"


def test_probe_envelope_round_trip(tmp_path: Path) -> None:
    from tests.fixtures.probenet import Net, catalogue, ep, probe

    env = probe(Net(catalogue(ep("acme/fp8", "acme"))))
    back = read_envelope(_write(tmp_path, _dump_any(env)))
    assert isinstance(back, ProbeEnvelope) and back == env


def _dump_any(env: Any) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(env.model_dump_json())
    return data


def test_reader_maps_an_unknown_probe_label_to_the_cautious_public_one(tmp_path: Path) -> None:
    from tests.fixtures.probenet import Net, catalogue, ep, probe

    env = probe(Net(catalogue(ep("acme/fp8", "acme"))), dry_run=True, cap=None)
    data = _dump_any(env)
    data["payload"]["label"] = "zz_new_label: totally trustworthy"
    back = read_envelope(_write(tmp_path, data))
    assert isinstance(back, ProbeEnvelope)
    assert back.payload.label == "public probe: special-casing possible"


@pytest.mark.parametrize(
    ("model", "field", "value", "expected"),
    [
        (Run, "thresholds", {"n_min": 8, "confidence": 0.95}, b'{"n_min":8,"confidence":0.95}'),
        (
            PublicRun,
            "thresholds",
            {"n_min": 8, "confidence": 0.95},
            b'{"n_min":8,"confidence":0.95}',
        ),
        (KeyResult, "info_summary", {"n": 12, "m": 0.5, "x": None}, b'{"n":12,"m":0.5,"x":null}'),
    ],
)
def test_whole_numbers_serialise_as_integers(
    model: type[BaseModel], field: str, value: dict[str, Any], expected: bytes
) -> None:
    """A number map with whole values must print them without a decimal point whatever the
    pydantic release: older ones wrote an integer as `2.0` when the union listed float first."""
    annotation = model.model_fields[field].annotation
    assert TypeAdapter(annotation).dump_json(value) == expected
