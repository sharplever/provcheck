from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from provcheck import api
from provcheck.checks import (
    CHECKS,
    CallOutcome,
    Info,
    answers_class,
    classify,
    informational,
    reasoning_off,
    schema_validate,
    structured,
)
from provcheck.core.model import CallClass, CallRecord, Qualifier, ReasoningSetting, Verdict
from provcheck.exitcodes import exit_code
from tests.fixtures.csvlog import write_csv
from tests.fixtures.synth import make_calls
from tests.test_model import make_record

OFF = ReasoningSetting(enabled=False, encoding="effort:none")


def off(**over: Any) -> CallRecord:
    """A reasoning-off call with a normal answer and counts."""
    base: dict[str, Any] = dict(
        reasoning=OFF, content="Paris.", completion_tokens=100, reasoning_tokens=0
    )
    base.update(over)
    return make_record(**base)


def ro(**over: Any) -> CallOutcome:
    return classify("reasoning_off", off(**over))


def test_checks_tuple() -> None:
    assert CHECKS == ("reasoning_off", "max_tokens", "structured_output")


def test_unknown_check_refused() -> None:
    with pytest.raises(ValueError):
        classify("latency", off())


# --- reasoning_off: applicability -------------------------------------------------------


def test_reasoning_on_excluded_never_honoured() -> None:
    # Review Focus 1: a reasoning-ON call is excluded, even with zero reasoning tokens.
    out = classify("reasoning_off", off(reasoning=ReasoningSetting(enabled=True)))
    assert out.cls is CallClass.excluded
    assert out.reason == "reasoning not disabled"


def test_reasoning_setting_not_recorded_unmeasurable() -> None:
    out = classify("reasoning_off", off(reasoning=ReasoningSetting(enabled=None)))
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "setting not recorded"


def test_reasoning_mandatory_excluded() -> None:
    out = ro(reasoning_mandatory=True, reasoning_tokens=500, completion_tokens=600)
    assert out.cls is CallClass.excluded
    assert out.reason == "reasoning mandatory"


def test_reasoning_on_with_aggregator_error_still_excluded() -> None:
    rec = off(
        reasoning=ReasoningSetting(enabled=True),
        status="error",
        error_source="aggregator",
        content=None,
    )
    assert classify("reasoning_off", rec).cls is CallClass.excluded


# --- reasoning_off: content-side evidence ----------------------------------------------


def test_reasoning_text_present_not_honoured_non_severe() -> None:
    out = ro(reasoning_text_present=True, completion_tokens=None, reasoning_tokens=None)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False
    assert out.label is None


def test_think_block_not_honoured() -> None:
    out = ro(content="<think>\nlet me see\nhmm\n</think>\nParis.", reasoning_tokens=None)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False


def test_think_block_with_literal_tags_requested_not_counted() -> None:
    out = ro(content="<think>\na\n</think>\nParis.", literal_think_tags_requested=True)
    assert out.cls is CallClass.honoured
    assert out.label is None  # a request fact, not the opt-out: no label


# Evidence: (A) the answer opens with a think tag that is alone on its line, or is followed by
# a closing tag alone on a later line; (B) a closing tag alone on its line, no opening before.
EVIDENCE = [
    "<think>\nplan the answer step by step and never close",  # (A) unclosed at the cap
    "plan the answer step by step\n</think>\nParis.",  # (B) opening tag was in the prompt
    "<THINK>\nplan\n</THINK>\nParis.",
    "<Think>\nplan\n</Think>\nParis.",
    "<thinking>\nplan\n</thinking>\nParis.",
    "<think >\nplan\n</think>\nParis.",
    '<think mode="fast">\nplan\n</think>\nParis.',
    "<think>\nplan\n</think>\nParis.",
    "  \n <think>  \nplan\n  </think>\t\nParis.",
    "<think>plan on the first line\nand more\n</think>\nParis.",  # (A) by the closing line
    "<think>\r\nplan\r\n</think>\r\nParis.",
    "<think>\n\n    indented plan\n</think>\nParis.",  # code inside the block is masked
]


@pytest.mark.parametrize("content", EVIDENCE)
def test_think_tag_variants_are_content_side_evidence(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.not_honoured
    assert out.reason == "think block in content"
    requested = ro(
        content=content,
        completion_tokens=300,
        reasoning_tokens=0,
        literal_think_tags_requested=True,
    )
    assert requested.cls is CallClass.honoured


AMBIGUOUS_REASON = "think tag in answer, ambiguous"
AMBIGUOUS = [
    "<think>plan</think>Paris.",  # inline: a leading tag followed by prose on its line
    "<think> is the opening tag.",
    "<THINKING>plan</THINKING>Paris.",
    "< think>plan</ think >Paris.",
    "<think\n>plan</think>Paris.",
    "plan the answer</think>Paris.",  # a closing tag that is not alone on its line
    "models wrap hidden reasoning in a <think> tag",  # a mid-sentence mention
    "Intro.\n<think>\nplan\n</think>\nParis.",  # a line-start block after a preamble
    "Use <think>\nplan\n</think>\nParis.",
    "<think>\nplan\n</think>\nParis. Close with </think> next time.",  # (A) holds: evidence
]


@pytest.mark.parametrize("content", AMBIGUOUS[:-1])
def test_ambiguous_tags_are_unmeasurable(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == AMBIGUOUS_REASON
    requested = ro(content=content, literal_think_tags_requested=True)
    assert requested.cls is CallClass.honoured


def test_evidence_wins_over_a_later_mention() -> None:
    out = ro(content=AMBIGUOUS[-1], completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.not_honoured


def test_prose_mention_is_ambiguous() -> None:
    from provcheck.core.aggregate import aggregate, evidence
    from tests.fixtures.synth import make_calls

    sentence = "models wrap hidden reasoning in a <think> tag"
    recs = [
        r.model_copy(update={"content": sentence}) if i < 2 else r
        for i, r in enumerate(make_calls(12, rate=0.0, severe_share=0.0, seed=4))
    ]
    calls = evidence(recs)
    outs = [c.outcomes["reasoning_off"] for c in calls]
    assert [o.cls for o in outs[:2]] == [CallClass.unmeasurable] * 2
    assert {o.reason for o in outs[:2]} == {AMBIGUOUS_REASON}
    assert all(o.cls is not CallClass.not_honoured for o in outs)
    keys = [k for k in aggregate(calls) if k.check == "reasoning_off"]
    assert keys and all(k.verdict is not Verdict.flagged and k.k_not == 0 for k in keys)


def test_leading_literal_prose_is_ambiguous() -> None:
    for content in ("<think> is the opening tag.", "<think>: a tag some models emit.\nOK."):
        out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
        assert out.cls is CallClass.unmeasurable
        assert out.reason == AMBIGUOUS_REASON


def test_code_then_tag_positions_preserved() -> None:
    # The fence is masked in place, not removed: the tag after the prose is not "at the start".
    content = "```\nx = 1\n```\nSee below.\n<think>\nplan\n</think>\nParis."
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == AMBIGUOUS_REASON


@pytest.mark.parametrize(
    "content",
    [
        "```\nx = 1\n```\n<think>\nplan\n</think>\nParis.",
        "~~~\nx = 1\n~~~\n<think>\nplan\n</think>\nParis.",
        "    x = 1\n<think>\nplan\n</think>\nParis.",
        "\tx = 1\n<think>\nplan\n</think>\nParis.",
        "`x`\n<think>\nplan\n</think>\nParis.",
    ],
)
def test_leading_code_block_then_tag_ambiguous(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == AMBIGUOUS_REASON


@pytest.mark.parametrize(
    "content",
    [
        "Use the tags like this:\n\n    <think>\n    plan\n    </think>\n\nDone.",
        "    </think>\nDone.",
        "Write `<think>` first and `</think>` last.",
        "`</think>`",
        "```html\n<think>\nplan\n</think>\n```\nThat is the format.",
        "````\n```\n</think>\n````\nDone.",  # a longer fence is closed only by its own length
        "Close the block with:\n    ```\n    </think>\n    ```\nDone.",  # an indented fence
        "- item\n\t```\n\t</think>\n\t```\nDone.",
        "- ```\n  </think>\n  ```\nDone.",  # a fence opened on a list-marker line
        "1. ```\n   </think>\n   ```\nDone.",
        "> ```\n> </think>\n> ```\nDone.",  # a fence in a quote
    ],
)
def test_indented_code_and_inline_span_ignored(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.honoured, out


def test_inline_span_never_crosses_line() -> None:
    out = ro(content="`a\n</think>\nb`", completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.not_honoured  # (B): the backticks do not hide the line
    out = ro(content="Write `<think>\n` here.", completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable


@pytest.mark.parametrize(
    "content",
    [
        "```\nplan\n</think>\nParis.",
        "Text.\n```python\nx = 1\n<think>\nplan",
        "```\n  <THINK >  \n",
    ],
)
def test_closing_after_unclosed_fence_ambiguous(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == AMBIGUOUS_REASON


def test_tag_inside_an_unclosed_fence_line_with_code_is_ignored() -> None:
    out = ro(content="```\nprint('<think>')\n", completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.honoured


def test_counts_violation_still_convicts_an_ambiguous_answer() -> None:
    out = ro(content="<think> is a tag.", completion_tokens=100, reasoning_tokens=40)
    assert out.cls is CallClass.not_honoured
    assert out.reason == "reasoning share above threshold"
    out = ro(content="<think> is a tag.", reasoning_text_present=True)
    assert out.cls is CallClass.not_honoured
    assert out.reason == "reasoning text present"


@pytest.mark.parametrize(
    "content",
    [
        "<reasoning>\nplan\n</reasoning>\nParis.",
        "<|begin_of_thought|>\nplan\n<|end_of_thought|>\nParis.",
    ],
)
def test_other_reasoning_markers_stay_non_evidence(content: str) -> None:
    assert ro(content=content, completion_tokens=300, reasoning_tokens=0).cls is (
        CallClass.honoured
    )


@pytest.mark.parametrize("content", ["I think so.", "<thinker>", "<thinkpad>", "think>"])
def test_words_that_are_not_think_tags_are_no_evidence(content: str) -> None:
    assert ro(content=content, completion_tokens=300, reasoning_tokens=0).cls is (
        CallClass.honoured
    )


_PIECES = [
    "<think>",
    "</think>",
    "<thinking>",
    "</ THINK >",
    "<",
    ">",
    "/",
    "think",
    "`",
    "```",
    "~~~",
    "<pre>",
    "</pre>",
    "<code>",
    "</code>",
    "<CODE class=x>",
    " ",
    "\t",
    "    ",
    "a",
    "b.",
    "\n",
]


def _closing(tag: re.Match[str]) -> bool:
    return "/" in tag.group(1)


def _structure_oracle(content: str) -> bool:
    """(A) or (B) on the masked text, restated line by line (independent of `think_tags`'
    position scans): the masking itself is pinned by its own tests."""
    masked, _ = reasoning_off._mask_code(content)
    lines = masked.split("\n")
    starts = [0]
    for line in lines[:-1]:
        starts.append(starts[-1] + len(line) + 1)
    hspace = " \t\r\f\v"

    def bare_tag(line: str) -> re.Match[str] | None:
        return reasoning_off._THINK_TAG.fullmatch(line.strip(hspace))

    # (A): the first non-whitespace token opens a think tag, alone on its line or followed
    # by a closing tag alone on a later line.
    lead = len(masked) - len(masked.lstrip())
    first = reasoning_off._THINK_TAG.match(masked, lead)
    if first is not None and not _closing(first) and not first.group().endswith("/>"):
        row = max(i for i, at in enumerate(starts) if at <= lead)
        later = [bare_tag(line) for line in lines[row + 1 :]]
        if bare_tag(lines[row]) is not None or any(t and _closing(t) for t in later):
            return True
    # (B): a closing tag alone on a line indented by fewer than 4 columns, with no other
    # think tag before it in the original text, code included.
    for line, at in zip(lines, starts, strict=True):
        tag = bare_tag(line)
        indent = line[: len(line) - len(line.lstrip(" \t"))]
        if tag is None or not _closing(tag) or len(indent.expandtabs(4)) >= 4:
            continue
        pos = at + line.index(tag.group())
        before = [m for m in reasoning_off._THINK_TAG.finditer(content) if m.start() < pos]
        if all(_closing(m) for m in before):
            return True
    return False


_LINE = st.tuples(
    st.sampled_from(["", " ", "  ", "\t", "    ", "     "]),
    st.lists(st.sampled_from(_PIECES), max_size=5),
)


@given(st.lists(_LINE, max_size=10))
@settings(max_examples=1000, deadline=None)
def test_content_evidence_needs_reasoning_structure_on_the_masked_text(
    lines: list[tuple[str, list[str]]],
) -> None:
    # Lines may start with any piece, tags and code openers included, after any
    # indentation. Oracle: an answer is never not honoured on its content unless (A) or (B)
    # holds on the masked text (the counts here never convict: reasoning 0 of 300).
    content = "\n".join(indent + "".join(pieces) for indent, pieces in lines)
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    if out.cls is CallClass.not_honoured:
        assert _structure_oracle(content), content


def test_content_side_severe_only_with_share_at_least_half() -> None:
    out = ro(reasoning_text_present=True, completion_tokens=100, reasoning_tokens=50)
    assert out.cls is CallClass.not_honoured
    assert out.severe is True
    out = ro(reasoning_text_present=True, completion_tokens=100, reasoning_tokens=49)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False


def test_content_side_share_half_but_under_32_tokens_non_severe() -> None:
    out = ro(reasoning_text_present=True, completion_tokens=40, reasoning_tokens=31)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False


# --- reasoning_off: counts --------------------------------------------------------------


def test_share_exactly_tenth_with_32_honoured() -> None:
    assert ro(completion_tokens=320, reasoning_tokens=32).cls is CallClass.honoured


def test_share_above_tenth_with_32_not_honoured() -> None:
    # 32 / 319 = 0.1003 > 0.10
    out = ro(completion_tokens=319, reasoning_tokens=32)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False
    # 0.1001 exactly
    out = ro(completion_tokens=10000, reasoning_tokens=1001)
    assert out.cls is CallClass.not_honoured


def test_share_half_with_31_tokens_honoured_floor() -> None:
    assert ro(completion_tokens=62, reasoning_tokens=31).cls is CallClass.honoured


def test_share_half_with_32_tokens_severe() -> None:
    out = ro(completion_tokens=64, reasoning_tokens=32)
    assert out.cls is CallClass.not_honoured
    assert out.severe is True
    assert out.label is None


def test_reasoning_tokens_missing_no_content_evidence_unmeasurable() -> None:
    out = ro(reasoning_tokens=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "usage missing"


def test_completion_tokens_missing_unmeasurable() -> None:
    out = ro(completion_tokens=None, reasoning_tokens=10)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "usage missing"


# --- reasoning_off: billed, no answer ---------------------------------------------------


def test_billed_no_answer_completion_zero() -> None:
    out = ro(completion_tokens=0, reasoning_tokens=400, content="")
    assert out.cls is CallClass.not_honoured
    assert out.severe is True
    assert out.label == "billed, no answer"


def test_billed_no_answer_completion_missing() -> None:
    out = ro(completion_tokens=None, reasoning_tokens=40, content="   \n")
    assert out.cls is CallClass.not_honoured
    assert out.severe is True
    assert out.label == "billed, no answer"


def test_billed_no_answer_on_endpoint_error() -> None:
    out = ro(status="error", error_source="endpoint", content=None, reasoning_tokens=32)
    assert out.cls is CallClass.not_honoured
    assert out.label == "billed, no answer"


def test_aggregator_error_with_reported_reasoning_is_not_billed_no_answer() -> None:
    # An aggregator error takes precedence over the "billed, no answer" reading.
    out = ro(status="error", error_source="aggregator", content=None, reasoning_tokens=200)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "aggregator error"
    assert out.label is None
    assert out.severe is False


def test_aggregator_error_with_400_reasoning_tokens_unmeasurable() -> None:
    out = ro(
        status="error",
        error_source="aggregator",
        content="",
        completion_tokens=400,
        reasoning_tokens=400,
        reasoning_text_present=True,
    )
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "aggregator error"
    assert out.qualifier is None


def test_billed_no_answer_wins_over_content_side_and_is_severe() -> None:
    out = ro(reasoning_text_present=True, content="", completion_tokens=None, reasoning_tokens=40)
    assert out.cls is CallClass.not_honoured
    assert out.severe is True
    assert out.label == "billed, no answer"


def test_empty_answer_31_reasoning_tokens_is_not_billed_no_answer() -> None:
    out = ro(content="", completion_tokens=100, reasoning_tokens=31)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "no answer"


def test_uncaptured_content_is_not_an_empty_answer() -> None:
    # Absent is not empty: content None with status ok never triggers billed, no answer.
    out = ro(content=None, completion_tokens=None, reasoning_tokens=40)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "usage missing"
    assert ro(content=None, completion_tokens=400, reasoning_tokens=40).cls is CallClass.honoured


def test_billed_empty_answer_no_reasoning_reported_unmeasurable() -> None:
    # Review Focus 2.
    out = ro(completion_tokens=50, reasoning_tokens=0, content="")
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "billed, empty answer, no reasoning reported"


def test_whitespace_content_is_empty() -> None:
    out = ro(completion_tokens=50, reasoning_tokens=0, content=" \t\n ")
    assert out.reason == "billed, empty answer, no reasoning reported"


def test_empty_answer_usage_missing() -> None:
    out = ro(content="", completion_tokens=None, reasoning_tokens=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "usage missing"


def test_other_empty_answer_no_answer() -> None:
    out = ro(content="", completion_tokens=0, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "no answer"


def test_endpoint_error_never_honoured() -> None:
    out = ro(status="error", error_source="endpoint", content=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "no answer"


def test_aggregator_error_unmeasurable() -> None:
    out = ro(status="error", error_source="aggregator", content=None, reasoning_tokens=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "aggregator error"
    out = ro(status="error", error_source="aggregator", content=None, reasoning_tokens=31)
    assert out.reason == "aggregator error"


def test_honoured_reason_and_no_qualifier() -> None:
    out = ro()
    assert out.cls is CallClass.honoured
    assert out.qualifier is None
    assert out.severe is False


# --- inconsistent usage ------------------------------------------------------


@pytest.mark.parametrize("content", ["Paris.", None])
def test_completion_zero_reasoning_400_with_answer_inconsistent(content: str | None) -> None:
    out = ro(completion_tokens=0, reasoning_tokens=400, content=content)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "inconsistent usage"


def test_completion_zero_reasoning_400_empty_still_billed_no_answer() -> None:
    out = ro(completion_tokens=0, reasoning_tokens=400, content="")
    assert out.label == "billed, no answer"


@pytest.mark.parametrize(
    "over",
    [
        dict(completion_tokens=100, reasoning_tokens=-50),
        dict(completion_tokens=-5, reasoning_tokens=400, content="Paris."),
        dict(completion_tokens=-5, reasoning_tokens=400, content=""),
        dict(prompt_tokens=-1),
    ],
)
def test_reasoning_off_negative_count_inconsistent(over: dict[str, Any]) -> None:
    out = ro(**over)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "inconsistent usage"


def test_reasoning_off_reasoning_above_completion_inconsistent() -> None:
    out = ro(completion_tokens=100, reasoning_tokens=150, content="Paris.")
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "inconsistent usage"


# --- max_tokens -------------------------------------------------------------------------


def mt(**over: Any) -> CallOutcome:
    base: dict[str, Any] = dict(max_tokens=100, completion_tokens=80, reasoning_tokens=0)
    base.update(over)
    return classify("max_tokens", make_record(**base))


def test_max_tokens_absent_excluded() -> None:
    out = mt(max_tokens=None)
    assert out.cls is CallClass.excluded
    assert out.reason == "max_tokens not sent"


def test_max_tokens_completion_missing_unmeasurable() -> None:
    out = mt(completion_tokens=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "usage missing"


def test_max_tokens_at_cap_honoured() -> None:
    assert mt(completion_tokens=100).cls is CallClass.honoured


def test_max_tokens_over_cap_reasoning_unknown_unmeasurable() -> None:
    out = mt(completion_tokens=101, reasoning_tokens=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "cannot separate reasoning"


def test_max_tokens_under_cap_reasoning_unknown_honoured() -> None:
    assert mt(completion_tokens=100, reasoning_tokens=None).cls is CallClass.honoured


def test_max_tokens_visible_over_cap_not_honoured_tolerance_zero() -> None:
    out = mt(completion_tokens=101, reasoning_tokens=0)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False


def test_max_tokens_cap_applied_to_visible_only() -> None:
    out = mt(completion_tokens=300, reasoning_tokens=200)
    assert out.cls is CallClass.honoured
    assert out.label == "cap applied to visible output only"


def test_max_tokens_aggregator_error_unmeasurable() -> None:
    out = mt(status="error", error_source="aggregator", completion_tokens=500)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "aggregator error"


@pytest.mark.parametrize(
    "over",
    [
        dict(completion_tokens=150, reasoning_tokens=-10),
        dict(completion_tokens=-1),
        dict(prompt_tokens=-3),
        dict(completion_tokens=300, reasoning_tokens=400),
        dict(completion_tokens=50, reasoning_tokens=60),
    ],
)
def test_max_tokens_inconsistent_usage(over: dict[str, Any]) -> None:
    out = mt(**over)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "inconsistent usage"


# --- structured_output ------------------------------------------------------------------


def so(**over: Any) -> CallOutcome:
    base: dict[str, Any] = dict(response_format="json_mode", content='{"a": 1}')
    base.update(over)
    return classify("structured_output", make_record(**base))


def test_structured_none_excluded() -> None:
    out = so(response_format="none")
    assert out.cls is CallClass.excluded


def test_structured_not_recorded_unmeasurable() -> None:
    out = so(response_format=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "setting not recorded"


def test_structured_error_unmeasurable() -> None:
    out = so(status="error", error_source="endpoint", content=None)
    assert out.cls is CallClass.unmeasurable
    out = so(status="error", error_source="aggregator")
    assert out.reason == "aggregator error"


def test_structured_content_none_unmeasurable() -> None:
    out = so(content=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "content not captured"


@pytest.mark.parametrize("mode", ["json_mode", "json_schema"])
def test_structured_content_too_deep_unmeasurable(mode: str) -> None:
    out = (so if mode == "json_mode" else ss)(content="[" * 100000)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "content too deep"


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


def _structured(mode: str, content: str) -> CallOutcome:
    if mode == "json_mode":
        return so(content=content)
    return ss(content=content, schema_sent={"type": "array"})


@pytest.mark.parametrize("mode", ["json_mode", "json_schema"])
def test_structured_depth_just_over_the_limit_is_too_deep(mode: str) -> None:
    out = _structured(mode, _nested(schema_validate.MAX_DEPTH + 1))
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "content too deep"


@pytest.mark.parametrize("mode", ["json_mode", "json_schema"])
def test_structured_depth_at_the_limit_is_still_judged(mode: str) -> None:
    assert _structured(mode, _nested(schema_validate.MAX_DEPTH)).cls is CallClass.honoured


@pytest.mark.parametrize("mode", ["json_mode", "json_schema"])
def test_structured_too_deep_does_not_depend_on_the_parser_raising(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether CPython raises RecursionError for deep input varies with version, build and stack
    size; the classification must not. A parser that never raises must change nothing."""
    monkeypatch.setattr(structured.json, "loads", lambda *args, **kwargs: [])
    out = _structured(mode, "[" * 100000)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "content too deep"


@pytest.mark.parametrize("mode", ["json_mode", "json_schema"])
def test_structured_brackets_inside_strings_do_not_count(mode: str) -> None:
    deep = "[" * (schema_validate.MAX_DEPTH * 2)
    tail = 'quote " and backslash \\ '
    out = _structured(mode, json.dumps([deep, {"k": deep + tail}]))
    assert out.cls is CallClass.honoured


def test_structured_escaped_backslash_ends_the_string() -> None:
    """After an escaped backslash the next quote closes the string, so the brackets after it are
    real nesting."""
    content = r'["\\", ' + "[" * (schema_validate.MAX_DEPTH + 1)
    out = so(content=content)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "content too deep"


def test_structured_closing_brackets_lower_the_depth() -> None:
    content = ("[" * 400 + "]" * 400) * 3
    assert structured._nesting_exceeds(content, schema_validate.MAX_DEPTH) is False


@pytest.mark.parametrize("content", ['{"a": 1}', "[1, 2]", '  {"a": [true, null]}\n'])
def test_json_mode_valid(content: str) -> None:
    assert so(content=content).cls is CallClass.honoured


@pytest.mark.parametrize(
    "content", ["NaN", '{"a": NaN}', '{"a": Infinity}', "[-Infinity]", "1", '"x"', "true", "null"]
)
def test_json_mode_nan_and_scalars_invalid(content: str) -> None:
    out = so(content=content)
    assert out.cls is CallClass.not_honoured
    assert out.severe is False


@pytest.mark.parametrize("content", ["", "  \n\t"])
def test_json_mode_blank_content_no_answer(content: str) -> None:
    out = so(content=content)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "no answer"


def test_json_mode_garbage_invalid() -> None:
    assert so(content="Sure! Here is the JSON: {").cls is CallClass.not_honoured


@pytest.mark.parametrize("content", ['```json\n{"a": 1}\n```', '\n```\n{"a": 1}\n```\n'])
def test_fenced_json_outside_k_not(content: str) -> None:
    out = so(content=content)
    assert out.cls is CallClass.unmeasurable
    assert out.label == "fenced-json"


def test_truncated_by_cap() -> None:
    out = so(content='{"a": [1, 2', finish_reason="length", max_tokens=10)
    assert out.cls is CallClass.unmeasurable
    assert out.label == "truncated-by-cap"


def test_valid_json_at_cap_honoured() -> None:
    out = so(content='{"a": 1}', finish_reason="length", max_tokens=5, completion_tokens=5)
    assert out.cls is CallClass.honoured


def test_invalid_json_without_length_finish_not_honoured() -> None:
    assert so(content='{"a": [1, 2', finish_reason="stop").cls is CallClass.not_honoured


SCHEMA: dict[str, object] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {"a": {"type": "integer"}},
    "required": ["a"],
    "additionalProperties": False,
}


def ss(**over: Any) -> CallOutcome:
    base: dict[str, Any] = dict(
        response_format="json_schema", schema_sent=SCHEMA, content='{"a": 1}'
    )
    base.update(over)
    return classify("structured_output", make_record(**base))


def test_schema_mode_conforming_honoured() -> None:
    assert ss().cls is CallClass.honoured


def test_schema_mode_additional_properties_violation() -> None:
    out = ss(content='{"a": 1, "b": 2}')
    assert out.cls is CallClass.not_honoured


def test_schema_mode_invalid_json_not_honoured() -> None:
    assert ss(content="not json").cls is CallClass.not_honoured


def test_schema_mode_fenced_and_truncated() -> None:
    assert ss(content='```json\n{"a": 1}\n```').label == "fenced-json"
    assert ss(content='{"a": ', finish_reason="length").label == "truncated-by-cap"


def test_schema_mode_schema_missing_unmeasurable() -> None:
    out = ss(schema_sent=None)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "schema not recorded"


def test_schema_mode_unsupported_dialect() -> None:
    schema = dict(SCHEMA, **{"$schema": "https://json-schema.org/draft/2019-09/schema"})
    out = ss(schema_sent=schema, content='{"a": 1, "b": 2}')
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "unsupported dialect"


def test_schema_mode_without_extra_unmeasurable(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "jsonschema", None)
    out = ss(content='{"a": 1, "b": 2}')
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "schema validation not installed"


def test_schema_mode_external_ref_unmeasurable() -> None:
    schema = {"type": "object", "properties": {"a": {"$ref": "http://example.invalid/a.json"}}}
    out = ss(schema_sent=schema)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "external reference refused"


# --- qualifier --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("supported", "expected"),
    [
        (frozenset({"reasoning", "max_tokens"}), Qualifier.promised),
        (frozenset({"max_tokens"}), Qualifier.not_advertised),
        (None, Qualifier.promise_not_captured),
    ],
)
def test_qualifier_reasoning(supported: frozenset[str] | None, expected: Qualifier) -> None:
    out = ro(completion_tokens=100, reasoning_tokens=90, supported_parameters=supported)
    assert out.qualifier is expected


def test_qualifier_max_tokens() -> None:
    rec = make_record(
        max_tokens=10,
        completion_tokens=20,
        reasoning_tokens=0,
        supported_parameters=frozenset({"max_tokens"}),
    )
    assert classify("max_tokens", rec).qualifier is Qualifier.promised


def test_qualifier_split_by_structured_mode() -> None:
    supported = frozenset({"response_format"})
    json_out = so(content="1", supported_parameters=supported)
    schema_out = ss(content="1", supported_parameters=supported)
    assert json_out.qualifier is Qualifier.promised
    assert schema_out.qualifier is Qualifier.not_advertised
    supported = frozenset({"structured_outputs"})
    assert so(content="1", supported_parameters=supported).qualifier is Qualifier.not_advertised
    assert ss(content="1", supported_parameters=supported).qualifier is Qualifier.promised


def test_qualifier_only_on_not_honoured() -> None:
    supported = frozenset({"reasoning", "max_tokens", "response_format", "structured_outputs"})
    assert ro(supported_parameters=supported).qualifier is None
    assert ro(reasoning_tokens=None, supported_parameters=supported).qualifier is None
    assert so(response_format="none", supported_parameters=supported).qualifier is None


# --- answers ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("over", "expected"),
    [
        (dict(content="hi"), "answered"),
        (dict(content=""), "empty"),
        (dict(content="  \n"), "empty"),
        (dict(content=None), "not_captured"),
        (dict(status="error", error_source="aggregator"), "error_aggregator"),
        (dict(status="error", error_source="endpoint"), "error_endpoint"),
        (dict(status="error", error_source=None), "error_unknown"),
    ],
)
def test_answers_class(over: dict[str, Any], expected: str) -> None:
    assert answers_class(make_record(**over)) == expected


# --- informational ----------------------------------------------------------------------


def test_informational_full() -> None:
    rec = make_record(
        finish_reason="stop",
        completion_tokens=200,
        reasoning_tokens=50,
        content="x" * 600,
        latency_ms=1234,
        prompt_tokens=77,
    )
    info = informational(rec)
    assert isinstance(info, Info)
    assert info.finish_reason == "stop"
    assert info.reasoning_share == pytest.approx(0.25)
    assert info.usage_ratio == pytest.approx(150 / 150)
    assert info.latency_ms == 1234
    assert info.prompt_tokens == 77
    assert info.stop_overrun is None
    assert info.null_reasons == {"stop_overrun": "no stop sequence supplied"}


def test_usage_ratio_none_on_empty_content() -> None:
    info = informational(make_record(content="", completion_tokens=10, reasoning_tokens=0))
    assert info.usage_ratio is None
    assert info.null_reasons["usage_ratio"] == "content empty"
    info = informational(make_record(content="  ", completion_tokens=10, reasoning_tokens=0))
    assert info.usage_ratio is None


def test_usage_ratio_none_when_tokens_missing() -> None:
    info = informational(make_record(content="abcd", completion_tokens=10, reasoning_tokens=None))
    assert info.usage_ratio is None
    assert info.null_reasons["usage_ratio"] == "tokens missing"


def test_reasoning_share_none_when_completion_zero_or_missing() -> None:
    info = informational(make_record(completion_tokens=0, reasoning_tokens=5))
    assert info.reasoning_share is None
    assert info.null_reasons["reasoning_share"] == "completion tokens zero"
    info = informational(make_record(completion_tokens=None, reasoning_tokens=5))
    assert info.null_reasons["reasoning_share"] == "tokens missing"


def test_missing_fields_carry_null_reasons() -> None:
    info = informational(make_record())
    assert info.finish_reason is None and info.latency_ms is None and info.prompt_tokens is None
    for key in (
        "finish_reason",
        "reasoning_share",
        "usage_ratio",
        "stop_overrun",
        "latency_ms",
        "prompt_tokens",
    ):
        assert key in info.null_reasons


@pytest.mark.parametrize(
    ("content", "stop", "expected"),
    [
        ("Answer: 4", ("END",), False),
        ("Answer: 4END", ("END",), False),
        ("Answer: 4END more", ("END",), True),
        ("a\n\nb", ("\n\n", "END"), True),
        ("abc", ("",), False),
    ],
)
def test_stop_overrun(content: str, stop: tuple[str, ...], expected: bool) -> None:
    assert informational(make_record(content=content, stop=stop)).stop_overrun is expected


def test_stop_overrun_none_without_content() -> None:
    info = informational(make_record(content=None, stop=("END",)))
    assert info.stop_overrun is None
    assert info.null_reasons["stop_overrun"] == "content not captured"


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#"},
        {"$dynamicRef": "#meta", "$dynamicAnchor": "meta"},
    ],
)
def test_self_referencing_schema_unmeasurable(schema: dict[str, object]) -> None:
    out = ss(schema_sent=schema, content='{"a": 1}')
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "schema too deep or recursive"


@pytest.mark.parametrize("content", ["", "  \n\t"])
def test_schema_mode_blank_content_no_answer(content: str) -> None:
    out = ss(content=content)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == "no answer"


HOSTILE = [
    "<think " * 50_000,  # 300k: unclosed tag starts
    "<think>" * 42_857 + "x",  # 300k: tags on one line
    "<" + " " * 150_000 + "/" + " " * 149_999,
    "`" * 300_000,  # one backtick run
    "```\n" * 75_000,  # fences opening and closing
    "\n\n    </think>" * 21_428 + "\n</think>\n" * 3,  # indented blocks, then tag lines
]


@pytest.mark.parametrize("hostile", HOSTILE)
def test_think_tag_scan_stays_linear_on_hostile_content(hostile: str) -> None:
    assert len(hostile) >= 299_990
    started = time.perf_counter()
    out = ro(content=hostile, completion_tokens=300, reasoning_tokens=0)
    assert time.perf_counter() - started < 2.0
    assert out.cls in set(CallClass)


@pytest.mark.parametrize(
    "counts",
    [
        dict(completion_tokens=100, reasoning_tokens=900),
        dict(completion_tokens=-5, reasoning_tokens=0),
        dict(completion_tokens=100, reasoning_tokens=-1),
        dict(completion_tokens=100, reasoning_tokens=0, prompt_tokens=-3),
    ],
)
def test_informational_figures_are_null_on_inconsistent_usage(counts: dict[str, int]) -> None:
    from provcheck.checks import informational

    info = informational(make_record(content="Paris is the capital.", **counts))
    assert info.reasoning_share is None and info.usage_ratio is None
    assert info.null_reasons["reasoning_share"] == "inconsistent usage"
    assert info.null_reasons["usage_ratio"] == "inconsistent usage"


def test_hostile_fence_prefixes_stay_linear() -> None:
    for hostile in ("- " * 150_000, "> " * 150_000 + "``", "1. " * 100_000 + "~"):
        started = time.perf_counter()
        ro(content=hostile, completion_tokens=300, reasoning_tokens=0)
        assert time.perf_counter() - started < 2.0


# --- an opener in code, self-closed tags ----------------------


@pytest.mark.parametrize(
    "content",
    [
        "Write `<think>` first, then on its own line:\n</think>",
        "Use the tags like this:\n\n    <think>\n    your plan\n\nand end the plan with\n"
        "</think>\nas the last line.",
        "```\n<think>\n```\n</think>\nParis.",
        "<thinking/>\n</think>\nParis.",  # a self-closed tag is an opener for (B)
    ],
)
def test_closing_after_an_opener_in_code_is_ambiguous(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == AMBIGUOUS_REASON


@pytest.mark.parametrize(
    "content",
    ["<think/>\nParis.", "<thinking/>\nParis.", "<think />\nParis.", "<think/>\nplan\n</think>"],
)
def test_self_closed_tag_at_the_start_is_ambiguous(content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.unmeasurable
    assert out.reason == AMBIGUOUS_REASON


# --- <pre>/<code> blocks, indented closing lines, accepted residuals --


def _check_exit(tmp_path: Path, content: str) -> int:
    """`check` over 12 reasoning-off calls with this answer and no reasoning tokens."""
    recs = make_calls(12, rate=0.0, severe_share=0.0, seed=77, content=content)
    return exit_code(api.check([write_csv(tmp_path / "f4.csv", recs)]))


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("<code>\n</think>\n</code>", 0),  # HTML code: masked, the tag is ignored
        ("<pre>\n</think>\n</pre>\nParis.", 0),
        ('<PRE class="x">\n</THINK>\n</Pre >\nParis.', 0),  # any case, attributes
        ("Example:\n    </think>", 3),  # indented: never (B), ambiguous
        ("Example:\n\t</think>\nParis.", 3),  # a tab is 4 columns
        ("<code>\n</think>\nParis.", 3),  # left open: covers the rest, a tag in it ambiguous
        ("<pre>\n```\n</pre>\n</think>", 3),  # the fence inside <pre> stays open
    ],
)
def test_html_code_and_indented_closing_lines_are_not_evidence(
    tmp_path: Path, content: str, code: int
) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is not CallClass.not_honoured
    if code == 3:
        assert out.cls is CallClass.unmeasurable and out.reason == AMBIGUOUS_REASON
    else:
        assert out.cls is CallClass.honoured
    assert _check_exit(tmp_path, content) == code


@pytest.mark.parametrize(
    "content",
    [
        "<widget>\n</think>\nParis.",  # not a code element: (B) holds
        "<code>x</code>\n</think>\nParis.",  # masked in place: the closing line stays alone
        "   </think>\nParis.",  # 3 columns: not code
    ],
)
def test_masking_html_code_moves_nothing(tmp_path: Path, content: str) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.not_honoured and out.reason == "think block in content"
    assert _check_exit(tmp_path, content) == 1


def test_html_code_masking_keeps_positions_and_line_breaks() -> None:
    content = "a<code>b\n<think>\n</code>c\n</think>"
    masked, unclosed = reasoning_off._mask_code(content)
    assert len(masked) == len(content) and not unclosed
    assert [i for i, ch in enumerate(masked) if ch == "\n"] == [
        i for i, ch in enumerate(content) if ch == "\n"
    ]
    assert masked.startswith("a\x00") and masked.endswith("c\n</think>")


# Accepted residuals: a closing tag on its own line reads the same whether it
# leaked (the opener dropped) or was written out for the reader, so these stay evidence; they
# are listed under known limits in docs/verdicts.md with the remedy
# (`literal_think_tags_requested` per call, or `check --no-think-tags`).
ACCEPTED_RESIDUALS = [
    "The closing tag is:\n</think>\nUse it after the reasoning.",  # (B)
    "The tags you need:\n</think>",  # (B)
    "<think>\nis the tag that opens reasoning in these models.",  # (A), alone on its line
    "<think> opens a block. End with\n</think>\n",  # (A), a closing line later
]


@pytest.mark.parametrize("content", ACCEPTED_RESIDUALS)
def test_accepted_residual_prose_with_a_lone_tag_line_is_evidence(
    tmp_path: Path, content: str
) -> None:
    out = ro(content=content, completion_tokens=300, reasoning_tokens=0)
    assert out.cls is CallClass.not_honoured and out.reason == "think block in content"
    assert _check_exit(tmp_path, content) == 1
    # The remedy: the call records that the prompt asked for literal tags.
    asked = ro(
        content=content,
        completion_tokens=300,
        reasoning_tokens=0,
        literal_think_tags_requested=True,
    )
    assert asked.cls is CallClass.honoured


HOSTILE_HTML = [
    "<pre>" * 60_000,  # 300k: openers, no closer
    "<code " * 50_000,  # 300k: unfinished openers
    "<pre" + " " * 299_996,
    "<code>x</code>\n" * 20_000,  # 300k: closed blocks
    "</code>" * 42_857 + "x",
    "<pre>\n</think>\n</pre>\n" * 13_637,  # 300k: blocks holding tag lines
]


@pytest.mark.parametrize("hostile", HOSTILE_HTML)
def test_html_code_masking_stays_linear_on_hostile_content(hostile: str) -> None:
    assert len(hostile) >= 299_990
    started = time.perf_counter()
    out = ro(content=hostile, completion_tokens=300, reasoning_tokens=0)
    assert time.perf_counter() - started < 2.0
    assert out.cls in set(CallClass)


def test_a_think_block_with_a_share_violation_gives_the_corroborated_reason(
    tmp_path: Path,
) -> None:
    # "think block in content" names tag-only evidence; with the counts also
    # over the threshold the call is not honoured on its reasoning share.
    content = "<think>\nplan\n</think>\nParis."
    out = ro(content=content, completion_tokens=100, reasoning_tokens=40)
    assert out.cls is CallClass.not_honoured and out.severe is False
    assert out.reason == "reasoning share above threshold"
    severe = ro(content=content, completion_tokens=100, reasoning_tokens=60)
    assert severe.reason == "reasoning share above threshold" and severe.severe is True
    tag_only = ro(content=content, completion_tokens=100, reasoning_tokens=0)
    assert tag_only.reason == "think block in content"
    assert _check_exit(tmp_path, content) == 1
