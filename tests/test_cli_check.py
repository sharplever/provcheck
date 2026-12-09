from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from provcheck import __version__, api, cli
from provcheck.core.model import CallRecord, ReasoningSetting
from tests.fixtures.csvlog import write_csv
from tests.fixtures.synth import make_calls

LOGS = Path(__file__).parent / "fixtures" / "logs"
QUICKSTART = Path(__file__).parents[1] / "examples" / "logs" / "quickstart.csv"
FORBIDDEN = re.compile(r"clean|compliant", re.IGNORECASE)

# Canaries are assembled at run time, so no committed file carries a key-shaped string.
KEY = "sk-or-v1-" + "c4n4ry" * 8
USER = "user_" + "C4N4RY" * 5
PROMPT = "CANARY-PROMPT"
CANARIES = (KEY, USER, PROMPT, "C4N4RY", "CANARY")


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def ok_calls(n: int, *, seed: int = 0, endpoint: str = "acme/fp8", **over: Any) -> list[CallRecord]:
    """Calls where all three checks apply and are honoured."""
    base: dict[str, Any] = dict(response_format="json_mode", content='{"city": "Paris"}')
    base.update(over)
    return make_calls(n, rate=0.0, severe_share=0.0, seed=seed, endpoint=endpoint, **base)


def with_violations(calls: list[CallRecord], k: int, *, severe: bool = False) -> list[CallRecord]:
    tokens = 60 if severe else 40
    return [
        c.model_copy(update={"reasoning_tokens": tokens}) if i < k else c
        for i, c in enumerate(calls)
    ]


def log(tmp_path: Path, calls: list[CallRecord], name: str = "log.csv") -> Path:
    return write_csv(tmp_path / name, calls)


# --- exit matrix --------------------------------------------------------------------------


def _matrix(name: str) -> list[CallRecord]:
    if name == "all honoured":
        return ok_calls(8)
    if name == "one flagged":
        return ok_calls(8) + with_violations(ok_calls(8, seed=1, endpoint="bravo/int4"), 2)
    if name == "flagged + insufficient":
        return with_violations(ok_calls(8), 2) + ok_calls(3, seed=1, endpoint="cirrus/x")
    if name == "observed not flagged":
        return with_violations(ok_calls(8), 1)
    if name == "all insufficient":
        return ok_calls(3)
    if name == "all unmeasurable":
        return ok_calls(8, completion_tokens=None, reasoning_tokens=None, content=None)
    if name == "all excluded":
        return ok_calls(
            8, reasoning=ReasoningSetting(enabled=True), max_tokens=None, response_format="none"
        )
    if name == "pooled-only flag":
        return with_violations(ok_calls(8, max_tokens=200), 1) + with_violations(
            ok_calls(8, seed=1, max_tokens=2000), 1
        )
    if name == "one check not applicable":
        return ok_calls(8, response_format="none")
    raise AssertionError(name)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("all honoured", 0),
        ("one flagged", 1),
        ("flagged + insufficient", 1),
        ("observed not flagged", 3),
        ("all insufficient", 3),
        ("all unmeasurable", 3),
        ("all excluded", 3),
        ("pooled-only flag", 3),
        # A key with no applicable call is shown but takes no part in the exit code.
        ("one check not applicable", 0),
    ],
)
def test_exit_matrix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, expected: int
) -> None:
    code, out, err = run(capsys, "check", log(tmp_path, _matrix(name)))
    assert code == expected, out + err
    assert not FORBIDDEN.search(out + err)


def test_pooled_only_flag_really_is_pooled_only(tmp_path: Path) -> None:
    env = api.check([log(tmp_path, _matrix("pooled-only flag"))])
    flagged = [k for k in env.payload.keys if k.verdict.value == "flagged"]
    assert flagged and all(k.is_pooled for k in flagged)


def test_summary_line_labels_flagged_pooled_rows_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "check", log(tmp_path, _matrix("pooled-only flag")))
    first = out.splitlines()[0]
    assert "0 flagged per-shape keys" in first
    assert "pooled rows flagged: 1, for reading only" in first
    assert code == 3
    _, plain, _ = run(capsys, "check", log(tmp_path, _matrix("all honoured"), "b.csv"))
    assert "pooled rows flagged" not in plain.splitlines()[0]


def test_empty_file_exits_3_no_measurable_calls(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "check", LOGS / "empty.csv")
    assert code == 3
    assert "no measurable calls" in out


@pytest.mark.parametrize(
    ("name", "says"),
    [("all unmeasurable", "no measurable calls"), ("all excluded", "no applicable calls")],
)
def test_nothing_measurable_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, says: str
) -> None:
    _, out, _ = run(capsys, "check", log(tmp_path, _matrix(name)))
    assert out.splitlines()[1] == says


def test_non_applicable_key_still_shown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "check", log(tmp_path, _matrix("one check not applicable")))
    assert code == 0
    rows = [line for line in out.splitlines() if " structured_output " in line]
    assert len(rows) == 2
    assert all("(no applicable calls)" in line for line in rows)


def test_reasoning_on_log_exits_3_no_applicable_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Review Focus 1: reasoning on, no JSON mode, no cap.
    calls = ok_calls(
        10, reasoning=ReasoningSetting(enabled=True), max_tokens=None, response_format="none"
    )
    code, out, _ = run(capsys, "check", log(tmp_path, calls))
    assert code == 3
    assert "no applicable calls" in out


def test_unreadable_path_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "check", tmp_path / "missing.csv")
    assert (code, out) == (2, "")
    assert "input #1" in err


def test_ambiguous_and_mixed_formats_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "check", LOGS / "ambiguous.txt")
    assert (code, out) == (2, "")
    assert "--format" in err
    litellm = next(LOGS.glob("litellm-*-basic.jsonl"))
    code, out, err = run(capsys, "check", LOGS / "basic.csv", litellm)
    assert (code, out) == (2, "")
    assert "mixed" in err


def test_explicit_format(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, _ = run(capsys, "check", "--format", "csv", LOGS / "basic.csv")
    assert code in (1, 3)
    code, _, _ = run(capsys, "check", "--format", "litellm", LOGS / "basic.csv")
    assert code == 2


def test_one_readable_one_unreadable_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "out.json"
    code, out, _ = run(
        capsys, "check", log(tmp_path, ok_calls(8)), tmp_path / "missing.csv", "--json", out_json
    )
    assert (code, out) == (2, "")
    assert not out_json.exists()


def test_unwritable_json_exits_2_and_leaves_no_partial_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    code, out, err = run(capsys, "check", log(tmp_path, ok_calls(8)), "--json", blocker / "o.json")
    assert (code, out) == (2, "")
    assert "write" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.csv", "not-a-dir"]


# --- output -------------------------------------------------------------------------------


def test_json_dash_puts_only_json_on_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "check", log(tmp_path, _matrix("one flagged")), "--json", "-")
    assert code == 1
    data = json.loads(out)
    assert data["command"] == "check"
    assert data["run"]["args"] == {
        "command": "check",
        "format": "auto",
        "think_tags": "on",
        "json": "stdout",
    }
    assert not FORBIDDEN.search(out)


def test_json_path_writes_file_and_text_to_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "result.json"
    code, out, _ = run(capsys, "check", log(tmp_path, ok_calls(8)), "--json", target)
    assert code == 0
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["run"]["args"]["json"] == "file"
    assert str(target) not in target.read_text(encoding="utf-8")
    assert "reasoning_off" in out
    assert not out.lstrip().startswith("{")


def test_text_rows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calls = _matrix("pooled-only flag")
    _, out, _ = run(capsys, "check", log(tmp_path, calls))
    env = api.check([log(tmp_path, calls, "again.csv")])
    lines = out.splitlines()
    for key in env.payload.keys:
        shape = "pooled" if key.is_pooled else key.shape_hash
        assert shape is not None
        matching = [
            line
            for line in lines
            if f" {key.check} " in line and f" {shape} " in line and key.endpoint_key in line
        ]
        assert len(matching) == 1, (key.check, shape)
        line = matching[0]
        assert f"{key.k_not}/{key.n_measurable}" in line
        assert f"{key.first_day.isoformat()}..{key.last_day.isoformat()}" in line
        assert "miss@10%" in line and "miss@25%" in line and "miss@50%" in line
        if key.is_pooled:
            assert f"pooled across {key.n_shapes} shapes" in line
            assert "for reading only" in line
    assert "violation observed, not flagged" in out
    assert "measurable share" in out
    assert "answers:" in out
    assert "informational" in out
    assert "reasoning share median" in out
    assert "usage ratio median" in out
    assert "latency median" in out


def test_text_shows_reasons_for_the_rest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = ok_calls(8, response_format="none") + ok_calls(
        2, seed=1, reasoning_tokens=None, response_format="none"
    )
    _, out, _ = run(capsys, "check", log(tmp_path, calls))
    assert "reasoning_off: 8/10 measurable" in out
    assert "usage missing 2" in out
    assert "structured output not requested 10" in out


def test_text_output_is_ascii(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, "check", log(tmp_path, ok_calls(8, model="acme/mü")))
    out.encode("ascii")
    assert "acme/m\\xfc" in out


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "--version")
    assert (code, out.strip()) == (0, f"provcheck {__version__}")
    code, out, _ = run(capsys, "--help")
    assert code == 0
    assert "check" in out
    assert not FORBIDDEN.search(out)
    code, out, _ = run(capsys, "check", "--help")
    assert code == 0
    assert "--format" in out and "--json" in out
    assert not FORBIDDEN.search(out)


def test_version_is_global_only(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "check", "--version", LOGS / "basic.csv")
    assert (code, out) == (2, "")


def test_no_command_and_abbreviations_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(capsys)[0] == 2
    assert run(capsys, "check", "--form", "csv", LOGS / "basic.csv")[0] == 2


def test_quickstart_example(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "check", QUICKSTART)
    assert code == 1
    assert "flagged" in out
    assert not FORBIDDEN.search(out + err)


# --- canaries -----------------------------------------------------------------------------


def _litellm_line(i: int, **over: Any) -> dict[str, Any]:
    line: dict[str, Any] = {
        "id": f"lc{i}",
        "call_type": "completion",
        "stream": False,
        "status": "success",
        "custom_llm_provider": "openrouter",
        "startTime": 1767614400.0 + i,
        "endTime": 1767614400.5 + i,
        "model": "acme/m1",
        "api_base": f"https://example.invalid/{KEY}",
        "end_user": USER,
        "user_agent": PROMPT,
        "metadata": {"user_api_key_hash": KEY, "user_api_key_user_id": USER, "note": PROMPT},
        "request_tags": [PROMPT, USER],
        "messages": [{"role": "user", "content": f"{PROMPT} {KEY} {USER}"}],
        "response": {
            "choices": [
                {"finish_reason": "stop", "message": {"content": f"{PROMPT} answer {USER}"}}
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 100,
                "completion_tokens_details": {"reasoning_tokens": 60 if i < 2 else 0},
            },
        },
        "error_str": KEY,
        "hidden_params": {"additional_headers": {"x-key": KEY}, "api_base": USER},
        "model_parameters": {"max_tokens": 1000, "reasoning_effort": "none", "user": USER},
    }
    line.update(over)
    return line


def _assert_no_canary(*texts: str) -> None:
    for text in texts:
        for canary in CANARIES:
            assert canary not in text


def _files_text(root: Path) -> str:
    return "\n".join(
        p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*.json") if p.is_file()
    )


def test_canaries_absent_from_a_successful_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / f"CANARY-DIR-{USER}"
    folder.mkdir()
    jsonl = folder / f"{KEY}.jsonl"
    jsonl.write_text("".join(json.dumps(_litellm_line(i)) + "\n" for i in range(10)), "utf-8")
    csv_calls = ok_calls(8, content=f'{{"city": "{PROMPT}"}}')
    csv_log = write_csv(folder / f"{PROMPT}.csv", csv_calls)
    out_json = folder / "result.json"
    texts = []
    for target in (jsonl, csv_log):
        code, out, err = run(capsys, "check", target, "--json", out_json)
        assert code in (0, 1, 3), err
        texts += [out, err, out_json.read_text(encoding="utf-8")]
        code, out, err = run(capsys, "check", target, "--json", "-")
        texts += [out, err]
    _assert_no_canary(*texts)
    assert not FORBIDDEN.search("".join(texts))


def test_canaries_absent_from_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / f"CANARY-DIR-{USER}"
    folder.mkdir()
    bad_csv = folder / "bad.csv"
    bad_csv.write_text(
        f"collected_at,model,status,max_tokens,reasoning_encoding,content\n"
        f"2026-01-05T12:00:00Z,acme/m1,ok,{KEY},x,{PROMPT}\n",
        encoding="utf-8",
    )
    bad_encoding = folder / "enc.csv"
    bad_encoding.write_text(
        f"collected_at,model,status,reasoning_encoding\n2026-01-05T12:00:00Z,a,ok,{USER}|x\n",
        encoding="utf-8",
    )
    bad_header = folder / "hdr.csv"
    bad_header.write_text(
        f"collected_at,model,status,{USER}\n2026-01-05T12:00:00Z,a,ok,1\n", "utf-8"
    )
    bad_jsonl = folder / "bad.jsonl"
    bad_jsonl.write_text(
        json.dumps(_litellm_line(0))
        + "\n"
        + json.dumps(_litellm_line(1, startTime=KEY))
        + "\n"
        + f"{{{PROMPT} {KEY}\n",
        encoding="utf-8",
    )
    not_json_line = folder / "nj.jsonl"
    not_json_line.write_text(json.dumps(_litellm_line(0)) + f"\n{{{KEY}\n", encoding="utf-8")
    blocker = folder / f"{KEY}-file"
    blocker.write_text("x", encoding="utf-8")
    good = write_csv(folder / "good.csv", ok_calls(8))
    texts = []
    for argv in (
        ["check", bad_csv],
        ["check", bad_encoding],
        ["check", bad_header],
        ["check", bad_jsonl],
        ["check", not_json_line],
        ["check", folder / f"{PROMPT}-missing.csv"],
        ["check", good, "--json", blocker / f"{USER}.json"],
        ["check", "--format", KEY, good],
        ["check", good, f"--{USER}"],
    ):
        code, out, err = run(capsys, *argv)
        assert code == 2, argv
        assert out == ""
        texts.append(err)
    _assert_no_canary(*texts, _files_text(folder))


def test_canaries_absent_from_schema_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("jsonschema")
    schema = {
        "type": "object",
        "properties": {"city": {"enum": [f"{PROMPT}-ALLOWED"]}},
        "required": ["city"],
    }
    conforming_not = ok_calls(
        8, response_format="json_schema", schema_sent=schema, content=f'{{"city": "{KEY}"}}'
    )
    invalid_schema = ok_calls(
        8,
        seed=1,
        endpoint="bravo/int4",
        response_format="json_schema",
        schema_sent={"type": f"{USER}-type"},
        content=f'{{"city": "{PROMPT}"}}',
    )
    target = tmp_path / "r.json"
    code, out, err = run(
        capsys, "check", log(tmp_path, conforming_not + invalid_schema), "--json", target
    )
    assert code == 1
    _assert_no_canary(out, err, target.read_text(encoding="utf-8"))


def test_internal_error_has_no_traceback_or_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError(KEY)

    monkeypatch.setattr(api, "check", boom)
    code, out, err = run(capsys, "check", LOGS / "basic.csv")
    assert (code, out) == (2, "")
    assert "internal error" in err
    assert "Traceback" not in err
    _assert_no_canary(err)


def test_control_characters_in_log_text_cannot_forge_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    forged = "acme/m1\nacme/m1  acme/fp8  pooled  reasoning_off  no violation observed\x1b[2K"
    _, out, _ = run(capsys, "check", log(tmp_path, ok_calls(8, model=forged)))
    rows = [line for line in out.splitlines() if " k/n " in line]
    assert len(rows) == 6  # 3 checks x (pooled + one shape)
    assert all(line.startswith("acme/m1\\x0a") for line in rows)
    assert "\x1b" not in out
    assert "\\x0a" in out and "\\x1b" in out


# --- think-tag opt-out --------------------------------------------------------------


def test_opt_out_keeps_counts_and_reasoning_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from provcheck.checks.reasoning_off import BILLED_NO_ANSWER, THINK_TAGS_NOT_JUDGED

    base = make_calls(5, rate=0.0, severe_share=0.0, seed=7)
    recs = [
        base[0].model_copy(update={"content": "<think>\nplan\n</think>\nParis."}),
        base[1].model_copy(update={"reasoning_text_present": True}),
        base[2].model_copy(update={"reasoning_tokens": 40}),
        base[3].model_copy(update={"content": "", "completion_tokens": 60, "reasoning_tokens": 60}),
        base[4],
    ]
    path = log(tmp_path, recs)
    on, off = api.check([path]), api.check([path], think_tags=False)
    assert (on.run.args["think_tags"], off.run.args["think_tags"]) == ("on", "off")
    ro_on = {c.call_id: c.outcomes["reasoning_off"] for c in on.payload.calls}
    ro_off = {c.call_id: c.outcomes["reasoning_off"] for c in off.payload.calls}
    ids = [r.call_id for r in recs]
    assert ro_on[ids[0]].cls.value == "not_honoured"
    assert ro_off[ids[0]].cls.value == "honoured"  # the tags alone are not judged
    for i in (1, 2, 3):  # the reasoning field and the counts are judged as before
        assert ro_off[ids[i]].model_copy(update={"label": None}) == (
            ro_on[ids[i]].model_copy(update={"label": None})
        )
        assert ro_off[ids[i]].cls.value == "not_honoured"
    assert ro_off[ids[3]].label == BILLED_NO_ANSWER and ro_off[ids[3]].severe
    assert [ro_off[ids[i]].label for i in (0, 1, 2, 4)] == [THINK_TAGS_NOT_JUDGED] * 4
    assert all(ro_on[i].label != THINK_TAGS_NOT_JUDGED for i in ids)
    assert {c.attrs.get("think_tags") for c in off.payload.calls} == {"off"}
    assert all("think_tags" not in c.attrs for c in on.payload.calls)
    # The other checks are untouched by the opt-out.
    for check in ("max_tokens", "structured_output"):
        assert [c.outcomes[check] for c in on.payload.calls] == [
            c.outcomes[check] for c in off.payload.calls
        ]
    code, out, _ = run(capsys, "check", "--no-think-tags", path)
    assert code == 1
    assert "think tags not judged 5" in out
    _, out, _ = run(capsys, "check", path)
    assert "think tags not judged" not in out


def test_opt_out_label_survives_an_unconfirmed_endpoint(tmp_path: Path) -> None:
    from provcheck.checks.reasoning_off import THINK_TAGS_NOT_JUDGED

    recs = make_calls(2, rate=0.0, severe_share=0.0, seed=8, endpoint_confirmed=False)
    off = api.check([log(tmp_path, recs)], think_tags=False)
    outs = [c.outcomes["reasoning_off"] for c in off.payload.calls]
    assert {(o.cls.value, o.label) for o in outs} == {("unmeasurable", THINK_TAGS_NOT_JUDGED)}


def test_read_logs_opt_out_marks_every_record(tmp_path: Path) -> None:
    from provcheck.adapters import read_logs

    path = log(tmp_path, make_calls(3, rate=0.0, severe_share=0.0, seed=9))
    assert {r.literal_think_tags_requested for r in read_logs([path])} == {None}
    assert {r.literal_think_tags_requested for r in read_logs([path], think_tags=False)} == {True}


def test_no_think_tags_reaches_litellm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from provcheck.checks.reasoning_off import THINK_TAGS_NOT_JUDGED

    lines = []
    for i in range(2, 6):
        line = _litellm_line(i)
        line["response"]["choices"][0]["message"]["content"] = "<think>\nplan\n</think>\nParis."
        lines.append(json.dumps(line) + "\n")
    jsonl = tmp_path / "calls.jsonl"
    jsonl.write_text("".join(lines), encoding="utf-8")
    for argv, cls, label, basis in (
        ([], "not_honoured", None, "on"),
        (["--no-think-tags"], "honoured", THINK_TAGS_NOT_JUDGED, "off"),
    ):
        code, out, err = run(capsys, "check", jsonl, *argv, "--json", "-")
        assert code == (1 if basis == "on" else 3)  # 4 honoured calls: below n_min
        assert err == ""
        env = json.loads(out)
        assert env["run"]["args"]["think_tags"] == basis
        outs = [c["outcomes"]["reasoning_off"] for c in env["payload"]["calls"]]
        assert {(o["cls"], o["label"]) for o in outs} == {(cls, label)}
    assert api.check([jsonl], think_tags=False).run.args["think_tags"] == "off"


# --- the measurable share gates the check exit ---------------

INLINE_THINK = "<think>brief plan</think>The answer is 4."  # ambiguous: unmeasurable


def share_calls(n_plain: int, n_inline: int, *, k: int = 0, seed: int = 300) -> list[CallRecord]:
    """One key, reasoning off, no response format: plain answers (the first `k` violate on
    the counts) and inline think blocks, reasoning reported 0."""
    plain = with_violations(make_calls(n_plain, rate=0.0, severe_share=0.0, seed=seed), k)
    inline = make_calls(n_inline, rate=0.0, severe_share=0.0, seed=seed + 1, content=INLINE_THINK)
    return plain + inline


@pytest.mark.parametrize(
    ("n_plain", "n_inline", "k", "expected"),
    [
        (8, 90, 0, 3),  # an input that once read "no violation" on 8 plain
        (8, 9, 0, 3),  # 8 of 17 measurable: below half
        (8, 8, 0, 0),  # exactly half is enough (report's boundary)
        (8, 0, 0, 0),
        (8, 90, 2, 1),  # a flag still gives 1
    ],
)
def test_mostly_unmeasurable_key_exits_3(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    n_plain: int,
    n_inline: int,
    k: int,
    expected: int,
) -> None:
    code, out, err = run(capsys, "check", log(tmp_path, share_calls(n_plain, n_inline, k=k)))
    assert code == expected, out + err
    assert f"reasoning_off: {n_plain}/{n_plain + n_inline} measurable" in out
