from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from provcheck.core.model import (
    KNOWN_ENCODINGS,
    CallClass,
    CallRecord,
    Qualifier,
    ReasoningSetting,
    Verdict,
)
from provcheck.errors import InputError


def make_record(**over: Any) -> CallRecord:
    base: dict[str, Any] = dict(
        call_id="c1",
        call_id_synthesised=False,
        collected_at=datetime(2026, 1, 1, tzinfo=UTC),
        model="acme/m1",
        endpoint=None,
        provider=None,
        endpoint_confirmed=None,
        response_format=None,
        schema_sent=None,
        max_tokens=None,
        expected_length=None,
        reasoning=ReasoningSetting(enabled=None, encoding=None),
        reasoning_mandatory=None,
        literal_think_tags_requested=None,
        streaming=None,
        tools=None,
        stop=None,
        status="ok",
        error_source=None,
        completion_tokens=None,
        reasoning_tokens=None,
        prompt_tokens=None,
        content=None,
        reasoning_text_present=None,
        finish_reason=None,
        supported_parameters=None,
        latency_ms=None,
        temperature=None,
        seed=None,
        system_prompt=None,
        arm=None,
        source="unknown",
    )
    base.update(over)
    return CallRecord(**base)


@pytest.mark.parametrize("bad", ["a|b", "a=b", "a\nb", "a\rb"])
def test_separator_characters_in_encoding_refused(bad: str) -> None:
    with pytest.raises(InputError):
        ReasoningSetting(enabled=False, encoding=bad)


def test_encoding_none_and_plain_ok() -> None:
    assert ReasoningSetting(enabled=None, encoding=None).encoding is None
    assert ReasoningSetting(enabled=True, encoding="effort:high").encoding == "effort:high"
    for known in sorted(KNOWN_ENCODINGS):
        assert ReasoningSetting(enabled=False, encoding=known).encoding == known
    digest = "other:0123456789ab"
    assert ReasoningSetting(enabled=False, encoding=digest).encoding == digest


def test_known_encodings_are_the_allowlist() -> None:
    efforts = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    expected = {"enabled:true", "enabled:false", "exclude:true", "exclude:false"}
    expected |= {f"effort:{word}" for word in efforts}
    assert expected == KNOWN_ENCODINGS


@pytest.mark.parametrize(
    "text",
    [
        "effort_high",
        "CANARY-ENC",
        "effort:High",
        "effort:turbo",
        "m\u00e9thode",
        "other",
        "other:",
        "other:0123456789",
        "other:0123456789abc",
        "other:0123456789AB",
        "other:0123456789ab\n",
    ],
)
def test_an_encoding_neither_known_nor_hashed_is_refused(text: str) -> None:
    # The adapters hash every unknown encoding; a record never re-hashes, it refuses.
    with pytest.raises(InputError) as info:
        ReasoningSetting(enabled=False, encoding=text)
    assert "CANARY" not in str(info.value)


def test_record_is_frozen() -> None:
    rec = make_record()
    with pytest.raises(ValidationError):
        rec.model = "other"  # type: ignore[misc]


def test_record_requires_every_field() -> None:
    with pytest.raises(ValidationError):
        CallRecord(call_id="x")  # type: ignore[call-arg]


def test_endpoint_confirmed_and_source_values() -> None:
    rec = make_record(endpoint_confirmed=True, source="openrouter")
    assert rec.endpoint_confirmed is True
    with pytest.raises(ValidationError):
        make_record(source="guessed")


def test_enums() -> None:
    assert {c.value for c in CallClass} == {
        "honoured",
        "not_honoured",
        "unmeasurable",
        "excluded",
    }
    assert {q.value for q in Qualifier} == {
        "promised",
        "not_advertised",
        "promise_not_captured",
    }
    assert {v.value for v in Verdict} == {
        "flagged",
        "violation_observed_not_flagged",
        "no_violation_observed",
        "insufficient_evidence",
    }


def test_source_alias_shared_by_record_and_evidence() -> None:
    from typing import get_args

    from provcheck.core.aggregate import CallEvidence
    from provcheck.core.model import Source

    assert get_args(Source) == ("openrouter", "unknown")
    assert CallRecord.model_fields["source"].annotation == Source
    assert CallEvidence.model_fields["source"].annotation == Source
