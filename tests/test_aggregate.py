from __future__ import annotations

import random
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import pytest

from provcheck.checks import CHECKS
from provcheck.core.aggregate import CallEvidence, KeyResult, aggregate, evidence
from provcheck.core.model import CallClass, CallRecord, ReasoningSetting, Verdict
from provcheck.core.shape import shape_hash, shape_of
from tests.fixtures.synth import make_calls
from tests.test_model import make_record

OFF = ReasoningSetting(enabled=False, encoding="enabled:false")


def off_call(i: int, **over: Any) -> CallRecord:
    base: dict[str, Any] = dict(
        call_id=f"c{i}",
        endpoint="acme/fp8",
        provider="acme",
        reasoning=OFF,
        response_format="none",
        max_tokens=1000,
        content="Paris.",
        completion_tokens=100,
        reasoning_tokens=0,
    )
    base.update(over)
    return make_record(**base)


def keys_for(
    results: list[KeyResult], check: str, *, pooled: bool | None = None
) -> list[KeyResult]:
    out = [k for k in results if k.check == check]
    if pooled is True:
        out = [k for k in out if k.is_pooled]
    elif pooled is False:
        out = [k for k in out if not k.is_pooled]
    return out


# --- evidence ---------------------------------------------------------------------------


def test_evidence_copies_identity_and_attrs() -> None:
    rec = off_call(
        1,
        call_id_synthesised=True,
        source="openrouter",
        endpoint_confirmed=True,
        temperature=0.7,
        seed=3,
        system_prompt=True,
        arm="default",
    )
    (ev,) = evidence([rec])
    assert isinstance(ev, CallEvidence)
    assert ev.call_id == "c1"
    assert ev.call_id_synthesised is True
    assert ev.source == "openrouter"
    assert ev.endpoint_confirmed is True
    assert ev.endpoint_key == "acme/fp8"
    assert ev.shape_hash == shape_hash(shape_of(rec))
    assert ev.attrs == {
        "max_tokens": 1000,
        "temperature": 0.7,
        "seed": 3,
        "system_prompt": True,
        "arm": "default",
    }
    assert set(ev.outcomes) == set(CHECKS)
    assert ev.outcomes["reasoning_off"].cls is CallClass.honoured
    assert ev.answers == "answered"


def test_evidence_is_content_free() -> None:
    rec = off_call(
        1,
        content="CANARY-PROMPT answer",
        response_format="json_schema",
        schema_sent={"title": "CANARY-SCHEMA", "type": "object"},
        stop=("CANARY-STOP",),
    )
    dumped = evidence([rec])[0].model_dump_json()
    for canary in ("CANARY-PROMPT", "CANARY-SCHEMA", "CANARY-STOP"):
        assert canary not in dumped


PROBE_ATTRS: dict[str, Any] = {
    "prompt_hash": "0123456789ab",
    "observed": "acme/fp8",
    "byok": False,
    "usage_cost": "0.0012",
    "cost_ratio": 1.0,
    "no_route": False,
}


def test_probe_attrs_are_merged_into_evidence() -> None:
    (ev,) = evidence([off_call(1, arm="default", probe_attrs=PROBE_ATTRS)])
    assert ev.attrs == {
        **PROBE_ATTRS,
        "max_tokens": 1000,
        "temperature": None,
        "seed": None,
        "system_prompt": None,
        "arm": "default",
    }


@pytest.mark.parametrize("observed", ["none", "other", "bravo/fp8/flex"])
def test_probe_attrs_observed_vocabulary(observed: str) -> None:
    attrs = {**PROBE_ATTRS, "observed": observed, "byok": None, "usage_cost": None}
    (ev,) = evidence([off_call(1, probe_attrs={**attrs, "cost_ratio": None})])
    assert ev.attrs["observed"] == observed
    assert ev.attrs["byok"] is None
    assert ev.attrs["usage_cost"] is None
    assert ev.attrs["cost_ratio"] is None


def test_log_records_carry_no_probe_attrs() -> None:
    (ev,) = evidence([off_call(1)])
    assert not set(PROBE_ATTRS) & set(ev.attrs)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("prompt_hash", "CANARY-PROMPT"),
        ("prompt_hash", "0123456789AB"),
        ("prompt_hash", "0123456789ab\n"),
        ("prompt_hash", None),
        ("observed", "CANARY PROMPT TEXT"),
        ("observed", None),
        ("observed", 3),
        ("byok", "yes"),
        ("byok", 1),
        ("usage_cost", "CANARY"),
        ("usage_cost", "1e5"),
        ("usage_cost", 0.5),
        ("cost_ratio", "1.0"),
        ("cost_ratio", True),
        ("cost_ratio", float("inf")),
        ("cost_ratio", float("nan")),
        ("no_route", None),
        ("no_route", "true"),
    ],
)
def test_probe_attrs_with_a_bad_value_are_dropped(key: str, value: Any) -> None:
    (ev,) = evidence([off_call(1, probe_attrs={**PROBE_ATTRS, key: value})])
    assert key not in ev.attrs
    assert "CANARY" not in ev.model_dump_json()


def test_only_listed_probe_attrs_are_copied_and_never_override() -> None:
    attrs = {"content": "CANARY", "arm": "CANARY", "think_tags": "on", "max_tokens": 1}
    (ev,) = evidence([off_call(1, arm="default", probe_attrs=attrs)], think_tags=False)
    assert ev.attrs["arm"] == "default"
    assert ev.attrs["think_tags"] == "off"
    assert ev.attrs["max_tokens"] == 1000
    assert "content" not in ev.attrs
    assert "CANARY" not in ev.model_dump_json()


def test_probe_call_requesting_literal_tags_is_opt_out() -> None:
    rec = off_call(1, literal_think_tags_requested=True, probe_attrs=PROBE_ATTRS)
    (ev,) = evidence([rec])
    assert ev.attrs["think_tags"] == "off"
    assert ev.attrs["observed"] == "acme/fp8"
    assert ev.outcomes["reasoning_off"].label is not None


@pytest.mark.parametrize(
    ("endpoint", "provider", "key"),
    [
        ("acme/fp8", "acme", "acme/fp8"),
        ("acme/fp8", None, "acme/fp8"),
        (None, "bravo", "bravo (variant not distinguishable)"),
        (None, None, "unidentified"),
    ],
)
def test_endpoint_key(endpoint: str | None, provider: str | None, key: str) -> None:
    (ev,) = evidence([off_call(1, endpoint=endpoint, provider=provider)])
    assert ev.endpoint_key == key
    assert ev.endpoint == endpoint
    assert ev.provider == provider


def test_provider_only_and_unidentified_keys_aggregate_separately() -> None:
    recs = [
        off_call(1, endpoint=None, provider="bravo"),
        off_call(2, endpoint=None, provider=None),
        off_call(3),
    ]
    results = aggregate(evidence(recs))
    endpoints = {k.endpoint_key for k in results}
    assert endpoints == {
        "acme/fp8",
        "bravo (variant not distinguishable)",
        "unidentified",
    }


def test_endpoint_not_confirmed_makes_every_applicable_check_unmeasurable() -> None:
    severe = off_call(
        1,
        endpoint_confirmed=False,
        response_format="json_mode",
        content='{"a": 1}',
        completion_tokens=100,
        reasoning_tokens=90,
    )
    (ev,) = evidence([severe])
    for out in ev.outcomes.values():
        assert out.cls is CallClass.unmeasurable
        assert out.reason == "endpoint not confirmed"
        assert out.severe is False
        assert out.qualifier is None
        assert out.label is None
    (key,) = keys_for(aggregate(evidence([severe])), "reasoning_off", pooled=False)
    assert key.k_severe == 0
    assert key.unmeasurable_reasons == {"endpoint not confirmed": 1}


def test_endpoint_not_confirmed_keeps_excluded() -> None:
    # Applicability is a property of the request, not of identity.
    reasoning_on = off_call(1, endpoint_confirmed=False, reasoning=ReasoningSetting(enabled=True))
    (ev,) = evidence([reasoning_on])
    assert ev.outcomes["reasoning_off"].cls is CallClass.excluded
    assert ev.outcomes["reasoning_off"].reason == "reasoning not disabled"
    assert ev.outcomes["structured_output"].cls is CallClass.excluded
    assert ev.outcomes["max_tokens"].reason == "endpoint not confirmed"
    recs = [
        off_call(i, endpoint_confirmed=False, reasoning=ReasoningSetting(enabled=True))
        for i in range(10)
    ]
    for key in keys_for(aggregate(evidence(recs)), "reasoning_off"):
        assert key.n_applicable == 0
        assert key.reason == "no applicable calls"


def test_endpoint_confirmed_none_is_not_unconfirmed() -> None:
    (ev,) = evidence([off_call(1, endpoint_confirmed=None)])
    assert ev.outcomes["reasoning_off"].cls is CallClass.honoured


# --- aggregate: keys --------------------------------------------------------------------


def test_pooled_row_present_and_labelled() -> None:
    recs = [off_call(i, max_tokens=100) for i in range(3)] + [
        off_call(10 + i, max_tokens=2000) for i in range(4)
    ]
    results = aggregate(evidence(recs))
    shaped = keys_for(results, "reasoning_off", pooled=False)
    (pooled,) = keys_for(results, "reasoning_off", pooled=True)
    assert len(shaped) == 2
    assert pooled.shape_hash is None
    assert pooled.n_shapes == 2
    assert all(k.n_shapes == 1 for k in shaped)
    assert pooled.n_total == 7
    assert sorted(k.n_total for k in shaped) == [3, 4]


def test_pooled_row_with_one_shape() -> None:
    results = aggregate(evidence([off_call(1)]), checks=("reasoning_off",))
    (pooled,) = keys_for(results, "reasoning_off", pooled=True)
    assert pooled.n_shapes == 1


def test_pooled_rows_sorted_before_their_shapes() -> None:
    recs = [off_call(1, max_tokens=100), off_call(2, max_tokens=2000), off_call(3, endpoint="b/x")]
    results = aggregate(evidence(recs))
    for i, key in enumerate(results):
        if key.shape_hash is not None:
            group = [
                k
                for k in results[:i]
                if (k.model, k.endpoint_key, k.check) == (key.model, key.endpoint_key, key.check)
            ]
            assert group[0].shape_hash is None


def test_output_independent_of_input_order() -> None:
    recs = (
        make_calls(8, rate=0.3, severe_share=0.5, seed=1)
        + make_calls(8, rate=0.3, severe_share=0.5, seed=2, endpoint="bravo/bf16")
        + make_calls(5, rate=0.3, severe_share=0.5, seed=3, max_tokens=100)
    )
    shuffled = recs[:]
    random.Random(9).shuffle(shuffled)  # noqa: S311 - a seeded shuffle for a test, not security
    assert aggregate(evidence(recs)) == aggregate(evidence(shuffled))


def test_measurable_share_on_pooled_row() -> None:
    # Review Focus 2's fixture: missing reasoning_tokens, or billed empty answer with
    # reasoning reported 0 -> unmeasurable; spans two shapes.
    recs = [
        off_call(1, max_tokens=100, reasoning_tokens=None),
        off_call(2, max_tokens=100, reasoning_tokens=None),
        off_call(3, max_tokens=2000, content="", completion_tokens=50, reasoning_tokens=0),
        off_call(4, max_tokens=2000, content="", completion_tokens=50, reasoning_tokens=0),
    ] + [off_call(10 + i, max_tokens=100 if i % 2 else 2000) for i in range(6)]
    results = aggregate(evidence(recs), checks=("reasoning_off",))
    (pooled,) = keys_for(results, "reasoning_off", pooled=True)
    assert pooled.n_shapes == 2
    assert pooled.n_applicable == 10
    assert pooled.n_measurable == 6
    assert pooled.n_measurable / pooled.n_applicable == pytest.approx(0.6)
    assert pooled.unmeasurable_reasons == {
        "usage missing": 2,
        "billed, empty answer, no reasoning reported": 2,
    }
    assert pooled.classes == {"honoured": 6, "unmeasurable": 4}
    assert pooled.verdict is Verdict.insufficient_evidence


def test_all_excluded_key_no_applicable_calls() -> None:
    # Review Focus 1: a reasoning-ON log.
    recs = [off_call(i, reasoning=ReasoningSetting(enabled=True)) for i in range(10)]
    results = aggregate(evidence(recs), checks=("reasoning_off",))
    for key in keys_for(results, "reasoning_off"):
        assert key.n_total == 10
        assert key.n_applicable == 0
        assert key.n_measurable == 0
        assert key.classes == {"excluded": 10}
        assert key.verdict is Verdict.insufficient_evidence
        assert key.reason == "no applicable calls"
        assert key.upper is None


def test_applicable_but_unmeasurable_reason() -> None:
    recs = [off_call(i, reasoning_tokens=None) for i in range(3)]
    (key,) = keys_for(aggregate(evidence(recs)), "reasoning_off", pooled=False)
    assert key.n_applicable == 3
    assert key.reason == "no measurable calls"


def test_counts_verdict_interval_and_miss() -> None:
    recs = [off_call(i) for i in range(8)]
    recs[0] = off_call(0, completion_tokens=100, reasoning_tokens=40, supported_parameters=None)
    (key,) = keys_for(aggregate(evidence(recs)), "reasoning_off", pooled=False)
    assert (key.n_measurable, key.k_not, key.k_severe) == (8, 1, 0)
    assert key.verdict is Verdict.violation_observed_not_flagged
    assert key.qualifiers == {"promise_not_captured": 1}
    assert key.reason is None
    assert key.upper is not None and 0.4 < key.upper < 0.5
    assert set(key.miss) == {"0.10", "0.25", "0.50"}
    lo, hi = key.miss["0.25"]
    assert lo == pytest.approx(0.75**8)
    assert hi == pytest.approx(0.36708, abs=1e-5)


def test_labels_and_answers_counted() -> None:
    recs = [
        off_call(1, content="", completion_tokens=100, reasoning_tokens=80),
        off_call(2, status="error", error_source="aggregator", content=None),
        off_call(3, content=None),
        off_call(4),
    ]
    (key,) = keys_for(aggregate(evidence(recs)), "reasoning_off", pooled=False)
    assert key.labels == {"billed, no answer": 1, "counts only": 1}  # call 3: not captured
    assert key.answers == {
        "empty": 1,
        "error_aggregator": 1,
        "not_captured": 1,
        "answered": 1,
    }
    assert key.verdict is Verdict.flagged


def test_day_range_in_utc() -> None:
    plus5 = timezone(timedelta(hours=5))
    recs = [
        off_call(1, collected_at=datetime(2026, 3, 2, 2, 0, tzinfo=plus5)),  # 03-01 21:00 UTC
        off_call(2, collected_at=datetime(2026, 3, 4, 10, 0, tzinfo=UTC)),
    ]
    (key,) = keys_for(aggregate(evidence(recs)), "reasoning_off", pooled=False)
    assert key.first_day == date(2026, 3, 1)
    assert key.last_day == date(2026, 3, 4)


def test_info_summary() -> None:
    recs = [
        off_call(1, latency_ms=100, finish_reason="stop"),
        off_call(2, latency_ms=300, finish_reason="stop"),
        off_call(
            3, latency_ms=None, finish_reason="length", completion_tokens=100, reasoning_tokens=None
        ),
        off_call(4, latency_ms=200, finish_reason=None),
    ]
    (key,) = keys_for(aggregate(evidence(recs)), "reasoning_off", pooled=False)
    s = key.info_summary
    assert s["latency_ms_median"] == 200
    assert s["reasoning_share_median"] == 0.0
    assert s["usage_ratio_median"] is not None
    assert s["finish_reason:stop"] == 2
    assert s["finish_reason:length"] == 1
    assert s["finish_reason:not recorded"] == 1


def test_info_summary_none_without_values() -> None:
    recs = [off_call(1, latency_ms=None, content=None, reasoning_tokens=None)]
    (key,) = keys_for(aggregate(evidence(recs)), "reasoning_off", pooled=False)
    assert key.info_summary["latency_ms_median"] is None
    assert key.info_summary["reasoning_share_median"] is None
    assert key.info_summary["usage_ratio_median"] is None


def test_empty_input() -> None:
    assert evidence([]) == []
    assert aggregate([]) == []


def test_unknown_check_refused() -> None:
    with pytest.raises(ValueError):
        aggregate(evidence([off_call(1)]), checks=("latency",))


# --- planted-rate calibration -----------------------------------------------------------


def _flag_rate(rate: float, severe_share: float, keys: int = 2000, n: int = 8) -> float:
    flagged = 0
    for seed in range(keys):
        recs = make_calls(n, rate=rate, severe_share=severe_share, seed=seed)
        (key,) = keys_for(
            aggregate(evidence(recs), checks=("reasoning_off",)), "reasoning_off", pooled=False
        )
        assert key.n_measurable == n
        flagged += key.verdict is Verdict.flagged
    return flagged / keys


def test_calibration_rate_025_none_severe() -> None:
    assert _flag_rate(0.25, 0.0) == pytest.approx(1 - 0.36708, abs=0.03)


def test_calibration_rate_025_all_severe() -> None:
    assert _flag_rate(0.25, 1.0) == pytest.approx(1 - 0.10011, abs=0.03)


def test_calibration_rate_zero_never_flags() -> None:
    assert _flag_rate(0.0, 1.0) == 0.0


def test_is_pooled_marks_only_the_pooled_key_and_stays_out_of_the_dump() -> None:
    recs = [off_call(1, max_tokens=100), off_call(2, max_tokens=2000)]
    results = aggregate(evidence(recs), checks=("reasoning_off",))
    assert [k.is_pooled for k in results] == [True, False, False]
    assert all(k.is_pooled is (k.shape_hash is None) for k in results)
    assert "is_pooled" not in results[0].model_dump()
    assert "is_pooled" not in KeyResult.model_json_schema()["properties"]


def test_identical_duplicate_evidence_counted_once() -> None:
    ev = evidence([off_call(i) for i in range(3)])
    assert aggregate(calls=ev + ev[:1]) == aggregate(ev)


def test_conflicting_duplicate_call_id_refused_without_echoing_it() -> None:
    from provcheck.errors import InputError

    first = off_call(1, call_id="CANARY-ID")
    second = off_call(1, call_id="CANARY-ID", reasoning_tokens=60)
    with pytest.raises(InputError) as info:
        aggregate(evidence([first, second]))
    assert "CANARY" not in str(info.value)


def test_pooled_n_shapes_counts_only_shapes_where_the_check_applies() -> None:
    on = ReasoningSetting(enabled=True, encoding="enabled:true")
    recs = [off_call(1), off_call(2, reasoning=on)]
    results = aggregate(evidence(recs), checks=("reasoning_off",))
    (pooled,) = keys_for(results, "reasoning_off", pooled=True)
    assert pooled.n_shapes == 1
    assert [k.n_shapes for k in keys_for(results, "reasoning_off", pooled=False)] == [1, 1]


def test_pooled_n_shapes_zero_when_no_shape_applies() -> None:
    on = ReasoningSetting(enabled=True, encoding="enabled:true")
    results = aggregate(evidence([off_call(1, reasoning=on)]), checks=("reasoning_off",))
    (pooled,) = keys_for(results, "reasoning_off", pooled=True)
    assert pooled.n_shapes == 0
    assert pooled.reason == "no applicable calls"


def test_core_evidence_needs_no_network_modules() -> None:
    """The tag grammar lives in `core`; evidence imports no catalogue,
    network module or httpx."""
    import subprocess
    import sys

    code = (
        "import sys, provcheck.core.aggregate as a; "
        "bad = [m for m in sys.modules if m == 'httpx' or m.startswith(('provcheck.net', "
        "'provcheck.catalogue'))]; print(bad)"
    )
    out = subprocess.run(  # noqa: S603 - the test's own interpreter and a fixed program
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_tag_grammar_is_shared_with_the_catalogue() -> None:
    from provcheck import catalogue
    from provcheck.core import tags

    for text in ("acme", "acme/fp8", "acme/fp8/us/flex", "Acme", "a/b/c/d/e", "acme/", ""):
        ok = tags.is_tag(text)
        try:
            catalogue.parse_tag(text)
        except Exception:
            assert not ok
        else:
            assert ok
