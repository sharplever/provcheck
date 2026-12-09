from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from provcheck import cli
from provcheck.adapters import read_log, read_logs
from provcheck.adapters.csv_log import COLUMNS, REQUIRED
from provcheck.adapters.detect import detect
from provcheck.adapters.litellm_log import LITELLM_VERSION
from provcheck.core.model import CallRecord, ReasoningSetting
from provcheck.errors import InputError
from tests.fixtures.csvlog import HEADER, write_csv
from tests.fixtures.synth import make_calls
from tests.test_model import make_record

LOGS = Path(__file__).parent / "fixtures" / "logs"
LITELLM_FIXTURE = LOGS / f"litellm-{LITELLM_VERSION}-basic.jsonl"
DOC = Path(__file__).parents[1] / "docs" / "input-formats.md"


# --- detection ----------------------------------------------------------------------------


def test_detect_csv_and_litellm() -> None:
    assert detect(LOGS / "basic.csv") == "csv"
    assert detect(LITELLM_FIXTURE) == "litellm"


def test_detect_ambiguous_asks_for_format() -> None:
    with pytest.raises(InputError, match="--format"):
        detect(LOGS / "ambiguous.txt")


def test_mixed_formats_in_one_invocation_refused() -> None:
    with pytest.raises(InputError, match="mixed"):
        read_logs([LOGS / "basic.csv", LITELLM_FIXTURE])


def test_explicit_format_skips_detection_and_mismatch_is_refused() -> None:
    assert len(read_log(LOGS / "basic.csv", "csv")) == 3
    with pytest.raises(InputError):
        read_log(LOGS / "basic.csv", "litellm")


def test_unknown_format_refused() -> None:
    with pytest.raises(InputError, match="format"):
        read_log(LOGS / "basic.csv", "parquet")


def test_empty_file_is_zero_records_in_any_mode() -> None:
    assert read_log(LOGS / "empty.csv") == []
    assert read_log(LOGS / "empty.csv", "litellm") == []
    # An empty file never makes an invocation "mixed".
    assert len(read_logs([LOGS / "empty.csv", LITELLM_FIXTURE])) == 4


# --- CSV ----------------------------------------------------------------------------------


def test_csv_round_trip_every_column(tmp_path: Path) -> None:
    recs = [
        make_record(
            call_id="r1",
            collected_at=datetime(2026, 1, 5, 12, 0, 30, tzinfo=UTC),
            endpoint="acme/fp8",
            provider="acme",
            endpoint_confirmed=True,
            response_format="json_schema",
            schema_sent={"type": "object", "required": ["a"]},
            max_tokens=256,
            expected_length="short",
            reasoning=ReasoningSetting(enabled=False, encoding="effort:none"),
            reasoning_mandatory=False,
            literal_think_tags_requested=False,
            streaming=True,
            tools=False,
            stop=("END", "STOP, now"),
            status="ok",
            completion_tokens=120,
            reasoning_tokens=7,
            prompt_tokens=33,
            content='{"a": 1}\nwith, "quotes"',
            reasoning_text_present=False,
            finish_reason="stop",
            supported_parameters=frozenset({"reasoning", "max_tokens"}),
            latency_ms=812,
            temperature=0.25,
            seed=11,
            system_prompt=True,
            arm="default",
            source="openrouter",
        ),
        make_record(call_id="r2", status="error", error_source="aggregator", content=" "),
    ]
    assert read_log(write_csv(tmp_path / "log.csv", recs)) == recs


def test_csv_round_trip_synthetic_log(tmp_path: Path) -> None:
    recs = make_calls(20, rate=0.3, severe_share=0.5, seed=4)
    assert read_log(write_csv(tmp_path / "log.csv", recs)) == recs


def test_csv_empty_cell_is_null_and_missing_columns_are_null() -> None:
    recs = read_log(LOGS / "basic.csv")
    b2 = next(r for r in recs if r.call_id == "b2")
    assert b2.latency_ms is None
    assert b2.endpoint_confirmed is None  # column absent
    assert b2.supported_parameters is None
    assert b2.collected_at == datetime(2026, 1, 5, 12, 1, tzinfo=UTC)
    third = next(r for r in recs if r.call_id_synthesised)
    assert third.endpoint is None
    assert third.provider == "bravo"
    assert third.response_format is None
    assert third.reasoning == ReasoningSetting(enabled=None, encoding=None)
    assert third.content is None
    assert third.source == "unknown"


def test_csv_missing_call_id_synthesised_from_row_content() -> None:
    third = next(r for r in read_log(LOGS / "basic.csv") if r.call_id_synthesised)
    lines = (LOGS / "basic.csv").read_text(encoding="utf-8").splitlines()
    header, cells = lines[0].split(","), lines[3].split(",")
    canonical = json.dumps(
        dict(zip(header, cells, strict=True)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    assert third.call_id == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_csv_header_matches_documented_columns() -> None:
    assert list(COLUMNS) == HEADER
    assert set(REQUIRED) == {"collected_at", "model", "status"}


@pytest.mark.parametrize(
    ("header", "cells", "match"),
    [
        ("collected_at,model", "2026-01-05T12:00:00Z,acme/m1", "status"),
        ("collected_at,model,status", "2026-01-05T12:00:00,acme/m1,ok", "UTC offset"),
        ("collected_at,model,status", "2026-01-05T12:00:00Z,acme/m1,fine", "status"),
        ("collected_at,model,status,streaming", "2026-01-05T12:00:00Z,a,ok,yes", "streaming"),
        ("collected_at,model,status,temperature", "2026-01-05T12:00:00Z,a,ok,nan", "temperature"),
        ("collected_at,model,status,stop", '2026-01-05T12:00:00Z,a,ok,"[1]"', "stop"),
        ("collected_at,model,status,schema_sent", "2026-01-05T12:00:00Z,a,ok,[]", "schema_sent"),
        ("collected_at,model,status", "2026-01-05T12:00:00Z,a,ok,extra", "cells"),
        ("collected_at,model,status,model", "2026-01-05T12:00:00Z,a,ok,b", "twice"),
        ("collected_at,model,status,reasoning_encoding", "2026-01-05T12:00:00Z,a,ok,a=b", "record"),
    ],
)
def test_csv_bad_input_refused(tmp_path: Path, header: str, cells: str, match: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(f"{header}\n{cells}\n", encoding="utf-8")
    with pytest.raises(InputError, match=match):
        read_log(path)


def test_csv_unknown_column_refused_without_echoing_its_name() -> None:
    with pytest.raises(InputError) as info:
        read_log(LOGS / "unknown-column.csv")
    assert "max_tokenz" not in str(info.value)
    assert "column 4" in str(info.value)


def test_csv_malformed_row_names_record_and_column() -> None:
    with pytest.raises(InputError, match=r"record 2.*max_tokens") as info:
        read_log(LOGS / "malformed.csv")
    assert "a-thousand" not in str(info.value)


def test_csv_bom_tolerated(tmp_path: Path) -> None:
    path = tmp_path / "bom.csv"
    path.write_text("\ufeffcollected_at,model,status\n2026-01-05T12:00:00Z,a,ok\n", "utf-8")
    assert len(read_log(path)) == 1


# --- LiteLLM ------------------------------------------------------------------------------


def test_litellm_fixture_maps_known_fields() -> None:
    first, second, third, _ = read_log(LITELLM_FIXTURE)
    assert first.call_id == "l1"
    assert first.call_id_synthesised is False
    assert first.collected_at == datetime(2026, 1, 5, 12, 0, tzinfo=UTC)
    assert first.model == "acme/m1"
    assert first.source == "openrouter"
    assert first.provider is None  # the aggregator route is not the serving provider
    assert first.endpoint is None
    assert first.endpoint_confirmed is None
    assert first.response_format == "json_mode"
    assert first.max_tokens == 1000
    assert first.reasoning == ReasoningSetting(enabled=False, encoding="effort:none")
    assert first.streaming is False
    assert first.stop == ("END",)
    assert first.temperature == 0.2
    assert first.seed == 7
    assert first.status == "ok"
    assert first.error_source is None
    assert (first.completion_tokens, first.reasoning_tokens, first.prompt_tokens) == (100, 40, 20)
    assert first.content == "Paris."
    assert first.finish_reason == "stop"
    assert first.latency_ms == 750
    assert first.system_prompt is True
    assert first.supported_parameters is None

    assert second.status == "error"
    assert second.provider == "cirrus"
    assert second.source == "unknown"
    assert second.streaming is True
    # model_parameters present but without a key: not inferred as "not sent".
    assert second.response_format is None
    assert second.max_tokens is None
    assert second.tools is None
    assert second.reasoning == ReasoningSetting(enabled=None, encoding=None)
    # LiteLLM writes 0 when usage is missing: never read as a count.
    assert (second.completion_tokens, second.prompt_tokens) == (None, None)
    assert second.content is None
    assert second.system_prompt is False

    assert third.call_id_synthesised is True
    assert len(third.call_id) == 64
    assert third.content is None  # redaction placeholder is not an answer
    assert third.reasoning_text_present is None
    assert third.completion_tokens is None
    assert third.latency_ms is None
    assert third.system_prompt is None


def test_litellm_synthesised_id_is_sha256_of_canonical_object() -> None:
    third = read_log(LITELLM_FIXTURE)[2]
    obj = json.loads(LITELLM_FIXTURE.read_text(encoding="utf-8").splitlines()[2])
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert third.call_id == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    ("over", "field", "expected"),
    [
        (
            {"reasoning_effort": "high"},
            "reasoning",
            ReasoningSetting(enabled=True, encoding="effort:high"),
        ),
        (
            {"reasoning_effort": "Weird Value"},
            "reasoning",
            ReasoningSetting(
                enabled=True,
                encoding="other:" + hashlib.sha256(b"effort:Weird Value").hexdigest()[:12],
            ),
        ),
        ({"reasoning_effort": 3}, "reasoning", ReasoningSetting(enabled=None, encoding=None)),
        ({"response_format": {"type": "text"}}, "response_format", "none"),
        (
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"schema": {"type": "object"}},
                }
            },
            "schema_sent",
            {"type": "object"},
        ),
        ({"response_format": {"type": "json_schema"}}, "schema_sent", None),
        ({"max_completion_tokens": 64, "max_tokens": 1000}, "max_tokens", 64),
        ({"max_tokens": True}, "max_tokens", None),
        ({"tools": [{"type": "function"}]}, "tools", True),
        ({"tools": []}, "tools", False),
        ({"stop": "END"}, "stop", ("END",)),
    ],
)
def test_litellm_model_parameters(
    tmp_path: Path, over: dict[str, object], field: str, expected: object
) -> None:
    line = {
        "id": "x",
        "model": "acme/m1",
        "startTime": 1767614400.0,
        "status": "success",
        "model_parameters": over,
    }
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    (rec,) = read_log(path)
    assert getattr(rec, field) == expected


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ('{"id": "x", "startTime": 1.0, "status": "success"}', "model"),
        ('{"id": "x", "model": "m", "status": "success"}', "startTime"),
        ('{"id": "x", "model": "m", "startTime": 1.0, "status": "maybe"}', "status"),
        ('{"id": "x", "model": "m", "startTime": 1e300, "status": "success"}', "startTime"),
        ("[1, 2]", "JSON object"),
    ],
)
def test_litellm_bad_lines_refused(tmp_path: Path, line: str, match: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(InputError, match=match):
        read_log(path, "litellm")


def test_litellm_malformed_line_names_line_number() -> None:
    with pytest.raises(InputError, match="line 2"):
        read_log(LOGS / "malformed.jsonl")


def test_litellm_version_pinned_in_doc_and_fixture_name() -> None:
    assert LITELLM_VERSION in LITELLM_FIXTURE.name
    assert f"LiteLLM {LITELLM_VERSION}" in DOC.read_text(encoding="utf-8")


def test_doc_lists_every_csv_column() -> None:
    text = DOC.read_text(encoding="utf-8")
    for column in COLUMNS:
        assert f"`{column}`" in text


# --- duplicates ---------------------------------------------------------------------------


def test_identical_rows_kept_once_within_and_across_files(tmp_path: Path) -> None:
    recs = make_calls(3, rate=0.0, severe_share=0.0, seed=1)
    one = write_csv(tmp_path / "a.csv", recs + recs[:1])
    two = write_csv(tmp_path / "b.csv", recs[1:])
    assert read_log(one) == recs
    assert sorted(read_logs([one, two]), key=lambda r: r.call_id) == recs


def test_conflicting_rows_with_one_call_id_refused(tmp_path: Path) -> None:
    (rec,) = make_calls(1, rate=0.0, severe_share=0.0, seed=1)
    other = rec.model_copy(update={"reasoning_tokens": 60})
    with pytest.raises(InputError, match="call id") as info:
        read_logs([write_csv(tmp_path / "a.csv", [rec]), write_csv(tmp_path / "b.csv", [other])])
    assert rec.call_id not in str(info.value)


def test_unreadable_path_refused_without_echoing_it(tmp_path: Path) -> None:
    missing = tmp_path / "CANARY-PATH" / "log.csv"
    with pytest.raises(InputError) as info:
        read_logs([LOGS / "basic.csv", missing])
    assert "CANARY" not in str(info.value)
    assert "input #2" in str(info.value)


def test_records_are_call_records() -> None:
    assert all(isinstance(r, CallRecord) for r in read_log(LOGS / "basic.csv"))


def test_build_record_errors_name_fields_not_values() -> None:
    from provcheck.adapters._common import build_record

    fields = make_record().model_dump()
    with pytest.raises(InputError, match="collected_at") as info:
        build_record({**fields, "collected_at": "CANARY-TIME"}, where="input #1, record 1")
    assert "CANARY" not in str(info.value)
    bad_reasoning = {"enabled": False, "encoding": "CANARY|x"}
    with pytest.raises(InputError, match="record 1") as info:
        build_record({**fields, "reasoning": bad_reasoning}, where="input #1, record 1")
    assert "CANARY" not in str(info.value)


def test_detect_brace_line_that_is_not_json_is_ambiguous(tmp_path: Path) -> None:
    path = tmp_path / "x.log"
    path.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(InputError, match="--format"):
        detect(path)


def test_detect_empty_file_asks_for_format() -> None:
    with pytest.raises(InputError, match="--format"):
        detect(LOGS / "empty.csv")


def test_non_utf8_file_refused(tmp_path: Path) -> None:
    path = tmp_path / "latin1.csv"
    path.write_bytes("collected_at,model,status\n2026-01-05T12:00:00Z,m\xe9,ok\n".encode("latin-1"))
    with pytest.raises(InputError, match="UTF-8"):
        read_log(path)


# --- review fixes -------------------------------------------------------------------------


def _one_line(tmp_path: Path, **over: Any) -> CallRecord:
    line: dict[str, Any] = {"id": "x", "model": "acme/m1", "startTime": 1767614400.0}
    line.update(status="success", **over)
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    (rec,) = read_log(path, "litellm")
    return rec


def test_litellm_zero_usage_counts_are_missing(tmp_path: Path) -> None:
    # LiteLLM's Usage() fills 0 when the provider sent no usage: 0 is not a count.
    response = {
        "choices": [{"message": {"content": "Paris."}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    rec = _one_line(tmp_path, response=response, model_parameters={"max_tokens": 10})
    assert (rec.completion_tokens, rec.prompt_tokens, rec.reasoning_tokens) == (None, None, None)


def test_litellm_reported_reasoning_zero_is_kept(tmp_path: Path) -> None:
    usage = {"completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 0}}
    rec = _one_line(tmp_path, stream=None, response={"choices": [], "usage": usage})
    assert (rec.completion_tokens, rec.reasoning_tokens) == (9, 0)


def test_litellm_redacted_messages_say_nothing_about_a_system_prompt(tmp_path: Path) -> None:
    redacted = [{"role": "user", "content": "redacted-by-litellm"}]
    assert _one_line(tmp_path, messages=redacted).system_prompt is None


def test_detect_long_json_line_is_litellm(tmp_path: Path) -> None:
    path = tmp_path / "long.jsonl"
    line = {"id": "x", "model": "m", "startTime": 1.0, "status": "success", "pad": "x" * 200_000}
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    assert detect(path) == "litellm"
    assert len(read_log(path)) == 1


def test_csv_long_content_cell_accepted_and_limit_restored(tmp_path: Path) -> None:
    import csv

    before = csv.field_size_limit()
    path = tmp_path / "long.csv"
    path.write_text(
        f"collected_at,model,status,content\n2026-01-05T12:00:00Z,m,ok,{'x' * 200_000}\n", "utf-8"
    )
    (rec,) = read_log(path)
    assert rec.content is not None and len(rec.content) == 200_000
    assert csv.field_size_limit() == before


@pytest.mark.parametrize("route", ["openai", "openai_like", "hosted_vllm", "litellm_proxy"])
def test_litellm_generic_routes_name_no_serving_provider(tmp_path: Path, route: str) -> None:
    rec = _one_line(tmp_path, custom_llm_provider=route, api_base="https://delta.invalid/v1")
    assert rec.provider is None
    assert rec.source == "unknown"


def test_litellm_named_route_kept_as_provider(tmp_path: Path) -> None:
    assert _one_line(tmp_path, custom_llm_provider="delta").provider == "delta"


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        ([], None),
        ([{"role": "user", "content": "hi"}], False),
        ([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}], True),
    ],
)
def test_litellm_system_prompt_needs_present_messages(
    tmp_path: Path, messages: list[dict[str, str]], expected: bool | None
) -> None:
    assert _one_line(tmp_path, messages=messages).system_prompt is expected


# --- unknown reasoning encodings: hashed at ingestion, never kept as text -----------------


def _digest(raw: str) -> str:
    return "other:" + hashlib.sha256(raw.encode()).hexdigest()[:12]


def _raw(encoding: str, enabled: bool | None = False) -> ReasoningSetting:
    """A reasoning setting carrying the log's own text (as a row holds it, never validated)."""
    return ReasoningSetting.model_construct(enabled=enabled, encoding=encoding)


def _encoded_log(tmp_path: Path, groups: dict[str, int]) -> Path:
    """One CSV log: `n` reasoning-off calls on acme/fp8 per raw encoding text."""
    recs: list[CallRecord] = []
    for seed, (raw, n) in enumerate(sorted(groups.items()), start=1):
        recs += make_calls(n, rate=0.0, severe_share=0.0, seed=seed, reasoning=_raw(raw))
    return write_csv(tmp_path / "enc.csv", recs)


def _reasoning_keys(path: Path) -> list[Any]:
    from provcheck import api

    env = api.check([path])
    return [k for k in env.payload.keys if k.check == "reasoning_off" and not k.is_pooled]


def test_two_unknown_encodings_two_keys(tmp_path: Path) -> None:
    # 6 + 6 calls under two free-text encodings: two short keys, never one pooled 0/12.
    # Per-shape keys only: the pooled key (across shapes) is for reading and drives nothing.
    keys = _reasoning_keys(_encoded_log(tmp_path, {"budget zero": 6, "thinking: off": 6}))
    assert len(keys) == 2
    assert [(k.n_applicable, k.n_measurable, k.k_not) for k in keys] == [(6, 6, 0), (6, 6, 0)]
    assert {k.verdict.value for k in keys} == {"insufficient_evidence"}
    (rec_a,) = read_log(_encoded_log(tmp_path, {"budget zero": 1}))
    assert rec_a.reasoning == ReasoningSetting(enabled=False, encoding=_digest("budget zero"))


def test_raw_digest_literal_hashed_again(tmp_path: Path) -> None:
    from provcheck.adapters._common import reasoning_setting

    raw = "budget zero"
    looks_hashed = _digest(raw)
    again = reasoning_setting(False, looks_hashed, where="x").encoding
    assert reasoning_setting(False, raw, where="x").encoding == looks_hashed
    assert again == _digest(looks_hashed) != looks_hashed
    keys = _reasoning_keys(_encoded_log(tmp_path, {raw: 6, looks_hashed: 6}))
    assert len(keys) == 2 and len({k.shape_hash for k in keys}) == 2


def test_known_encodings_kept_as_written() -> None:
    from provcheck.adapters._common import reasoning_setting
    from provcheck.core.model import KNOWN_ENCODINGS

    for known in KNOWN_ENCODINGS:
        assert reasoning_setting(False, known, where="x").encoding == known
    assert reasoning_setting(None, None, where="x").encoding is None


def test_unlisted_effort_word_hashed(tmp_path: Path) -> None:
    (csv_rec,) = read_log(_encoded_log(tmp_path, {"effort:turbo": 1}))
    turbo = _one_line(tmp_path, model_parameters={"reasoning_effort": "turbo"})
    high = _one_line(tmp_path, model_parameters={"reasoning_effort": "high"})
    assert csv_rec.reasoning.encoding == _digest("effort:turbo")
    # LiteLLM's word is hashed as the encoding it builds, so both formats give one key.
    assert turbo.reasoning == ReasoningSetting(enabled=True, encoding=_digest("effort:turbo"))
    assert high.reasoning == ReasoningSetting(enabled=True, encoding="effort:high")
    for case in ("effort:High", "effort: high", "Effort:high"):
        (rec,) = read_log(_encoded_log(tmp_path, {case: 1}))
        assert rec.reasoning.encoding == _digest(case)  # no case or space folding


@pytest.mark.parametrize("effort", ["High", "auto-2", "a" * 21, "", "effort high"])
def test_every_unlisted_litellm_effort_hashed_as_csv(tmp_path: Path, effort: str) -> None:
    # Never dropped to unset: that would pool the call with calls that sent no setting.
    rec = _one_line(tmp_path, model_parameters={"reasoning_effort": effort})
    (csv_rec,) = read_log(_encoded_log(tmp_path, {f"effort:{effort}": 1}))
    assert rec.reasoning == ReasoningSetting(enabled=True, encoding=_digest(f"effort:{effort}"))
    assert rec.reasoning.encoding == csv_rec.reasoning.encoding


@pytest.mark.parametrize("bad", ["|", "=", "\n", "\r"])
def test_separator_in_an_encoding_refused_by_both_adapters(tmp_path: Path, bad: str) -> None:
    raw = f"CANARY{bad}x"
    with pytest.raises(InputError, match="reasoning encoding") as info:
        _one_line(tmp_path, model_parameters={"reasoning_effort": raw})
    assert "CANARY" not in str(info.value)
    path = tmp_path / "sep.csv"
    path.write_text(
        "collected_at,model,status,reasoning_encoding\n"
        + "2026-01-05T12:00:00Z,a,ok,"
        + '"'
        + f"effort:{raw}"
        + '"\n',
        encoding="utf-8",
        newline="",
    )
    with pytest.raises(InputError, match="reasoning encoding") as info:
        read_log(path)
    assert "CANARY" not in str(info.value)


def test_hashed_encoding_survives_a_lone_surrogate() -> None:
    from provcheck.core.model import hashed_encoding

    assert hashed_encoding("\udc80").startswith("other:")


def test_litellm_splits_only_at_newline(tmp_path: Path) -> None:
    # U+2028 and U+0085 inside a JSON string are data, not row ends; CRLF still ends a row.
    first = {"id": "a", "model": "acme/m1", "startTime": 1767614400.0, "status": "success"}
    first["messages"] = [{"role": "user", "content": "x\u2028y\u0085z\x0bw\x1cv"}]
    second = {"id": "b", "model": "acme/m1", "startTime": 1767614460.0, "status": "success"}
    text = json.dumps(first, ensure_ascii=False) + "\r\n" + json.dumps(second) + "\r\n"
    assert "\u2028" in text and "\x85" in text
    path = tmp_path / "ls.jsonl"
    path.write_bytes(text.encode("utf-8"))
    assert [r.call_id for r in read_log(path, "litellm")] == ["a", "b"]


def test_detect_with_u2028_in_first_row(tmp_path: Path) -> None:
    row = {"id": "a", "model": "m", "startTime": 1.0, "status": "success", "pad": "p\u2028q"}
    path = tmp_path / "u.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert detect(path) == "litellm"
    assert len(read_log(path)) == 1


def test_litellm_streamed_usage(tmp_path: Path) -> None:
    # LiteLLM 1.88.1 fills a streamed response's usage from the provider when it sent one,
    # else from its own token counter, with no marker: estimates cannot be told apart.
    # A streamed call's counts are therefore null; its content-side evidence is kept.
    response = {
        "choices": [
            {"finish_reason": "stop", "message": {"content": "Paris.", "reasoning_content": "hm"}}
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 100,
            "completion_tokens_details": {"reasoning_tokens": 40},
        },
    }
    streamed = _one_line(tmp_path, stream=True, response=response)
    assert (streamed.completion_tokens, streamed.prompt_tokens, streamed.reasoning_tokens) == (
        None,
        None,
        None,
    )
    assert streamed.content == "Paris." and streamed.reasoning_text_present is True
    assert streamed.finish_reason == "stop" and streamed.streaming is True
    # Not streamed (`false`, or the `null` LiteLLM writes for a non-streamed call): counts kept.
    for over in ({"stream": False}, {"stream": None}):
        rec = _one_line(tmp_path, response=response, **over)
        assert (rec.completion_tokens, rec.prompt_tokens, rec.reasoning_tokens) == (100, 20, 40)
    # No `stream` key, or any other value: the count provenance is unknown, so no counts; the
    # content-side evidence stays.
    for over in ({}, {"stream": "yes"}, {"stream": 0}, {"stream": 1}, {"stream": True}):
        rec = _one_line(tmp_path, response=response, **over)
        assert (rec.completion_tokens, rec.prompt_tokens, rec.reasoning_tokens) == (
            None,
            None,
            None,
        )
        assert rec.content == "Paris." and rec.finish_reason == "stop"


def test_litellm_fixture_null_stream_is_not_streamed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # On its main logging path LiteLLM 1.88.1 writes `"stream": null` for a call
    # that was not streamed (never `false`); the reported counts are kept on that real value.
    rows = [json.loads(line) for line in LITELLM_FIXTURE.read_text(encoding="utf-8").splitlines()]
    nulls = [i for i, row in enumerate(rows) if "stream" in row and row["stream"] is None]
    assert len(nulls) == 1
    rec = read_log(LITELLM_FIXTURE)[nulls[0]]
    assert rec.streaming is None
    assert (rec.completion_tokens, rec.prompt_tokens, rec.reasoning_tokens) == (100, 20, 0)
    assert rec.content == "Paris."
    code = cli.main(["check", str(LITELLM_FIXTURE)])
    out, _ = capsys.readouterr()
    assert code == 3  # no endpoint row in the fixture is measurable on every check
    assert "4 calls" in out
