from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from provcheck import api, cli
from provcheck.core.model import CallRecord, ReasoningSetting, Verdict
from provcheck.envelope import (
    CheckEnvelope,
    Completion,
    CompletionStatus,
    ReportEnvelope,
    parse_envelope,
)
from provcheck.errors import InputError
from provcheck.exitcodes import exit_code
from provcheck.policy import Policy
from provcheck.report import LIMITS_TEXT, render, report
from tests.fixtures.csvlog import write_csv
from tests.fixtures.synth import make_calls

TODAY = date(2026, 1, 20)
FORBIDDEN = re.compile(r"clean|compliant", re.IGNORECASE)
PROMISED = frozenset({"reasoning", "max_tokens"})


# --- helpers ------------------------------------------------------------------------------


def calls(
    *,
    seed: int,
    endpoint: str | None = "acme/fp8",
    n: int = 8,
    day: int = 0,
    k: int = 0,
    severe: bool = False,
    model: str = "acme/m1",
    **over: Any,
) -> list[CallRecord]:
    """`n` confirmed OpenRouter reasoning-off calls on day `day`; the first `k` violate."""
    base: dict[str, Any] = dict(
        endpoint_confirmed=True,
        source="openrouter",
        supported_parameters=PROMISED,
        model=model,
    )
    base.update(over)
    recs = make_calls(n, rate=0.0, severe_share=0.0, seed=seed, endpoint=endpoint or "x/y", **base)
    if endpoint is None:
        recs = [r.model_copy(update={"endpoint": None}) for r in recs]
    tokens = 60 if severe else 40
    return [
        r.model_copy(
            update={
                "collected_at": r.collected_at + timedelta(days=day),
                **({"reasoning_tokens": tokens} if i < k else {}),
            }
        )
        for i, r in enumerate(recs)
    ]


_counter = iter(range(10**6))


def checked(tmp_path: Path, recs: Sequence[CallRecord]) -> CheckEnvelope:
    return api.check([write_csv(tmp_path / f"log-{next(_counter)}.csv", recs)])


def policy(tmp_path: Path, body: str = "") -> Policy:
    path = tmp_path / f"policy-{next(_counter)}.toml"
    path.write_text(f"version = 1\nreviewed_on = {TODAY.isoformat()}\n{body}", encoding="utf-8")
    return Policy.load(path, today=TODAY)


def named_entry(name: str, status: str = "named", tags: Sequence[str] | None = None) -> str:
    ref = 'permission_ref = "L-1"\n' if status == "permission" else ""
    approved = [f"{name}/fp8", f"{name}/int4"] if tags is None else list(tags)
    return (
        f'[providers.{name}]\nstatus = "{status}"\ntags = {json.dumps(approved)}\nterms_url = "https://example.invalid/t"\n'
        f'read_on = {TODAY.isoformat()}\nclause = "c"\nreviewer = "r"\n{ref}'
    )


def dnp(name: str, status: str = "do-not-publish") -> str:
    return f'[providers.{name}]\nstatus = "{status}"\n'


def run_recs(
    endpoints: dict[str, tuple[int, int]], **over: Any
) -> tuple[list[CallRecord], list[CallRecord]]:
    """Records of two independent runs (days 0 and 3); `endpoints` maps a tag to
    (k in run 1, k in run 2). Seeds depend on the tag, so call ids never collide."""
    run1: list[CallRecord] = []
    run2: list[CallRecord] = []
    for tag, (k1, k2) in sorted(endpoints.items()):
        seed = 1000 * (sum(map(ord, tag)) % 997)
        run1 += calls(seed=seed + 1, endpoint=tag, k=k1, **over)
        run2 += calls(seed=seed + 2, endpoint=tag, k=k2, day=3, **over)
    return run1, run2


def two_runs(
    tmp_path: Path, endpoints: dict[str, tuple[int, int]], **over: Any
) -> list[CheckEnvelope]:
    run1, run2 = run_recs(endpoints, **over)
    return [checked(tmp_path, run1), checked(tmp_path, run2)]


def plus(
    tmp_path: Path,
    base: tuple[list[CallRecord], list[CallRecord]],
    extra1: list[CallRecord],
    extra2: list[CallRecord],
) -> list[CheckEnvelope]:
    return [checked(tmp_path, base[0] + extra1), checked(tmp_path, base[1] + extra2)]


def rep(envs: Sequence[CheckEnvelope], pol: Policy) -> ReportEnvelope:
    return report(envs, policy=pol, today=TODAY)


def both(env: ReportEnvelope) -> str:
    return render(env, "md") + render(env, "json")


def rows_for(env: ReportEnvelope, check: str = "reasoning_off") -> list[Any]:
    return [r for r in env.payload.rows if r.check == check]


# --- the evidential standard --------------------------------------------------------------


def test_two_independent_runs_publish_anonymised_rows(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path))
    rows = rows_for(env)
    assert [r.label for r in rows] == ["Provider A", "Provider B"]
    for row in rows:
        assert row.verdict == "no_violation_observed"
        assert [(s.k, s.n) for s in row.runs] == [(0, 8), (0, 8)]
        assert set(row.runs[0].miss) == {"0.10", "0.25", "0.50"}
    assert env.payload.window == "2026-01-05..2026-01-08"
    assert env.payload.source == "OpenRouter"
    assert "as observed through OpenRouter in 2026-01-05..2026-01-08" in render(env, "md")
    assert env.payload.limits_text == LIMITS_TEXT
    assert exit_code(env) == 0


def test_same_log_twice_is_one_run_and_withheld(tmp_path: Path) -> None:
    recs = calls(seed=1, endpoint="acme/fp8") + calls(seed=2, endpoint="bravo/int4")
    path = write_csv(tmp_path / "one.csv", recs)
    envs = [api.check([path]), api.check([path])]
    env = rep(envs, policy(tmp_path))
    assert env.payload.rows == []
    assert env.payload.withheld_count == len(env.payload.withheld) > 0
    assert {s.reason for s in env.payload.withheld} == {"evidence below the standard"}
    assert exit_code(env) == 3


def test_a_log_checked_twice_beside_another_run_is_listed_once(tmp_path: Path) -> None:
    a = calls(seed=1, endpoint="acme/fp8") + calls(seed=2, endpoint="bravo/int4")
    b = calls(seed=3, endpoint="acme/fp8", day=3) + calls(seed=4, endpoint="bravo/int4", day=3)
    path = write_csv(tmp_path / "a.csv", a)
    env = rep([api.check([path]), api.check([path]), checked(tmp_path, b)], policy(tmp_path))
    for row in env.payload.rows:
        assert len(row.runs) == 2


def test_disjoint_ids_sharing_a_day_are_withheld(tmp_path: Path) -> None:
    run1 = calls(seed=1, endpoint="acme/fp8") + calls(seed=2, endpoint="bravo/int4")
    run2 = calls(seed=3, endpoint="acme/fp8") + calls(seed=4, endpoint="bravo/int4")
    env = rep([checked(tmp_path, run1), checked(tmp_path, run2)], policy(tmp_path))
    assert env.payload.rows == [] and env.payload.withheld


def test_a_run_below_n_min_does_not_count(tmp_path: Path) -> None:
    run1 = calls(seed=1, endpoint="acme/fp8") + calls(seed=2, endpoint="bravo/int4")
    run2 = calls(seed=3, endpoint="acme/fp8", n=7, day=3) + calls(
        seed=4, endpoint="bravo/int4", day=3
    )
    env = rep([checked(tmp_path, run1), checked(tmp_path, run2)], policy(tmp_path))
    assert rows_for(env) == []  # acme fails; bravo alone is one provider


def test_three_runs_show_every_qualifying_run(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    third = calls(seed=7, endpoint="acme/fp8", day=6) + calls(seed=8, endpoint="bravo/int4", day=6)
    env = rep([*envs, checked(tmp_path, third)], policy(tmp_path))
    assert all(len(r.runs) == 3 for r in env.payload.rows)
    assert env.payload.window == "2026-01-05..2026-01-11"


def test_disagreeing_runs_are_inconsistent(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 2), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path))
    [row] = [r for r in rows_for(env) if r.verdict == "inconsistent_across_runs"]
    assert row.verdict_words == "inconsistent across runs"
    assert sorted(s.verdict_words for s in row.runs) == ["flagged", "no violation observed"]
    assert exit_code(env) == 1  # A flagged run among the considered keys


def test_one_violation_per_run_is_never_pooled(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (1, 1), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path))
    [row] = [r for r in rows_for(env) if r.verdict == "violation_observed_not_flagged"]
    assert [(s.k, s.n) for s in row.runs] == [(1, 8), (1, 8)]
    assert all(s.verdict_words == "violation observed, not flagged" for s in row.runs)
    assert "violation observed in both runs" in row.verdict_words
    text = both(env)
    assert "2/16" not in text and "flagged in both" not in text
    assert exit_code(env) == 3


def test_unconfirmed_endpoint_is_a_stub(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}, endpoint_confirmed=None)
    env = rep(envs, policy(tmp_path, named_entry("acme")))
    assert env.payload.rows == []
    reasons = {(s.label, s.reason) for s in env.payload.withheld}
    assert ("acme/fp8", "endpoint not confirmed") in reasons
    assert ("unnamed endpoint", "evidence below the standard") in reasons


# --- naming -------------------------------------------------------------------------------


def test_named_rows_carry_the_tag_and_flag(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (2, 3), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path, named_entry("acme") + named_entry("bravo", "permission")))
    labels = {r.label: r for r in rows_for(env)}
    assert labels["acme/fp8"].verdict == "flagged"
    assert labels["acme/fp8"].verdict_words == "flagged in both runs"
    assert labels["bravo/int4"].verdict == "no_violation_observed"
    assert exit_code(env) == 1


@pytest.mark.parametrize(
    ("supported", "reason"),
    [
        (frozenset({"max_tokens"}), "parameter not advertised by this endpoint"),
        (None, "promise not recorded"),
    ],
)
def test_named_violation_must_hold_on_promised_calls(
    tmp_path: Path, supported: frozenset[str] | None, reason: str
) -> None:
    run1, _ = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    # Run 2 of acme: one violation on a call whose catalogue does not promise reasoning.
    bad = calls(seed=300, endpoint="acme/fp8", day=3)
    bad[0] = bad[0].model_copy(update={"reasoning_tokens": 40, "supported_parameters": supported})
    run2 = calls(seed=301, endpoint="bravo/int4", day=3) + bad
    envs = [checked(tmp_path, run1), checked(tmp_path, run2)]
    env = rep(envs, policy(tmp_path, named_entry("acme")))
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    stubs = [s for s in env.payload.withheld if s.label == "acme/fp8"]
    assert [s.reason for s in stubs if s.check == "reasoning_off"] == [reason]


def test_anonymised_rows_have_no_qualifier_even_when_unpromised(tmp_path: Path) -> None:
    envs = two_runs(
        tmp_path,
        {"acme/fp8": (2, 2), "bravo/int4": (0, 0)},
        supported_parameters=frozenset(),
    )
    env = rep(envs, policy(tmp_path))
    assert {r.verdict for r in rows_for(env)} == {"flagged", "no_violation_observed"}
    assert "advertised" not in both(env) and "qualifier" not in render(env, "json")


def test_provider_only_key_is_withheld(tmp_path: Path) -> None:
    base = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    po1 = calls(seed=400, endpoint=None, provider="cirrus")
    po2 = calls(seed=401, endpoint=None, provider="cirrus", day=3)
    with_po = plus(tmp_path, base, po1, po2)
    env = rep(with_po, policy(tmp_path, named_entry("cirrus")))
    stubs = [s for s in env.payload.withheld if s.label == "cirrus"]
    assert {s.reason for s in stubs} == {"variant not distinguishable"}
    assert all(r.label != "cirrus" for r in env.payload.rows)


def test_keys_without_a_derivable_provider_get_only_generic_stubs(tmp_path: Path) -> None:
    recs = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    base = rep([checked(tmp_path, r) for r in recs], policy(tmp_path))
    extra1 = calls(seed=500, endpoint=None, provider=None) + calls(
        seed=501, endpoint="noslash", provider=None
    )
    extra2 = calls(seed=502, endpoint=None, provider=None, day=3) + calls(
        seed=503, endpoint="noslash", provider=None, day=3
    )
    env = rep(plus(tmp_path, recs, extra1, extra2), policy(tmp_path))
    extra = [s for s in env.payload.withheld if s not in base.payload.withheld]
    assert extra and {s.reason for s in extra} == {"endpoint not identified in the log"}
    assert env.payload.withheld_count == base.payload.withheld_count + len(extra)
    assert env.payload.rows == base.payload.rows and "noslash" not in both(env)


# --- anonymisation ------------------------------------------------------------------------


def test_all_flagged_anonymised_group_goes_to_the_aggregate(tmp_path: Path) -> None:
    base = run_recs({"acme/fp8": (2, 2), "bravo/int4": (3, 2)})
    other = run_recs({"cirrus/x": (0, 0)}, model="cirrus/m2")
    env = rep(plus(tmp_path, base, *other), policy(tmp_path))
    assert rows_for(env) == []
    [agg] = [a for a in env.payload.aggregates if a.check == "reasoning_off"]
    assert (agg.n_endpoints, agg.k_flagged, agg.n_models) == (3, 2, 2)
    assert "unnamed endpoints: 2 flagged of 3, across 2 models" in render(env, "md")
    assert exit_code(env) == 1


def test_aggregate_with_every_endpoint_flagged_is_withheld(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (3, 2)})
    env = rep(envs, policy(tmp_path))
    assert [a for a in env.payload.aggregates if a.check == "reasoning_off"] == []
    stubs = [s for s in env.payload.withheld if s.check == "reasoning_off"]
    assert len(stubs) == 2
    assert {(s.label, s.reason) for s in stubs} == {
        ("unnamed endpoint", "would identify an unnamed provider")
    }
    assert "flagged" not in render(env, "md").split("## Withheld")[1].split("## What")[0]


def test_two_variants_of_one_provider_are_not_enough(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "acme/int4": (0, 0)})
    env = rep(envs, policy(tmp_path))
    assert env.payload.rows == [] and env.payload.aggregates == []
    assert env.payload.withheld_count == 4  # 2 endpoints x 2 applicable checks
    assert exit_code(env) == 3


def test_providers_sharing_a_tag_prefix_are_one_provider(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "acme/int4": (0, 0)})
    renamed = [_rename(e, {"acme/int4": ("acme/int4", "Acme Inc")}) for e in envs]
    env = rep(renamed, policy(tmp_path))
    assert env.payload.rows == []


def test_do_not_publish_leaves_no_trace(tmp_path: Path) -> None:
    keep = {"acme/fp8": (0, 2), "bravo/int4": (1, 1), "cirrus/x": (0, 0)}
    without = two_runs(tmp_path, keep)
    with_d = two_runs(tmp_path, {**keep, "delta/y": (2, 2), "delta/z": (0, 0)})
    for status in ("do-not-publish", "do-not-probe"):
        pol = policy(tmp_path, dnp("delta", status))
        assert both(rep(with_d, pol)) == both(rep(without, pol))
    # Nothing flagged is kept; delta/y is flagged but withheld by policy: no trace in the
    # exit code either.
    quiet = {"bravo/int4": (0, 0), "cirrus/x": (0, 0)}
    pol = policy(tmp_path, dnp("delta"))
    plain = rep(two_runs(tmp_path, quiet), pol)
    with_flag = rep(two_runs(tmp_path, {**quiet, "delta/y": (2, 2)}), pol)
    assert exit_code(with_flag) == exit_code(plain) == 0


def test_do_not_publish_matches_the_tag_prefix(tmp_path: Path) -> None:
    keep = {"bravo/int4": (0, 0), "cirrus/x": (0, 0)}
    without = two_runs(tmp_path, keep)
    with_acme = [
        _rename(e, {"acme/fp8": ("acme/fp8", "Acme Inc")})
        for e in two_runs(tmp_path, {**keep, "acme/fp8": (2, 2)})
    ]
    pol = policy(tmp_path, dnp("acme"))
    assert both(rep(with_acme, pol)) == both(rep(without, pol))


def test_renaming_providers_leaves_the_output_identical(tmp_path: Path) -> None:
    spec = {"acme/fp8": (0, 2), "bravo/int4": (1, 1), "cirrus/x": (0, 0)}
    envs = two_runs(tmp_path, spec)
    mapping = {
        "acme/fp8": ("zulu/q", "zulu"),
        "bravo/int4": ("alpha/a", "alpha"),
        "cirrus/x": ("mike/m", "mike"),
    }
    renamed = [_rename(e, mapping) for e in envs]
    pol = policy(tmp_path)
    assert both(rep(renamed, pol)) == both(rep(envs, pol))
    assert both(rep(list(reversed(envs)), pol)) == both(rep(envs, pol))


def test_endpoints_tied_on_their_first_row_get_stable_letters(tmp_path: Path) -> None:
    # Both endpoints: an identical reasoning-off row in the first shape; in a second shape
    # acme has 8 calls and bravo 10, so the letters follow the evidence, not the names.
    def runs(a: str, b: str) -> list[CheckEnvelope]:
        out = []
        for r, day in ((0, 0), (1, 3)):
            recs = (
                calls(seed=10 + r, endpoint=a, day=day)
                + calls(seed=20 + r, endpoint=b, day=day)
                + calls(seed=30 + r, endpoint=a, day=day, max_tokens=2000)
                + calls(seed=40 + r, endpoint=b, day=day, max_tokens=2000, n=10)
            )
            out.append(checked(tmp_path, recs))
        return out

    pol = policy(tmp_path)
    one = rep(runs("acme/fp8", "bravo/int4"), pol)
    two = rep(runs("bravo/int4", "acme/fp8"), pol)
    assert both(one) == both(two)
    letters = {(r.label, r.runs[0].n) for r in one.payload.rows if r.check == "max_tokens"}
    assert len({label for label, _ in letters}) == 2


# --- the allowlisted artifact -------------------------------------------------------------


def test_reasoning_encoding_canary_is_absent(tmp_path: Path) -> None:
    enc = ReasoningSetting.model_construct(enabled=False, encoding="CANARY-ENC")
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}, reasoning=enc)
    env = rep(envs, policy(tmp_path))
    assert env.payload.rows
    assert all(r.shape.reasoning_encoding == "other" for r in env.payload.rows)
    assert "CANARY" not in both(env)
    assert {s.reasoning_encoding for s in env.run.shapes} == {"other"}


def test_known_reasoning_encodings_are_kept(tmp_path: Path) -> None:
    enc = ReasoningSetting(enabled=False, encoding="effort:none")
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}, reasoning=enc)
    env = rep(envs, policy(tmp_path))
    assert {r.shape.reasoning_encoding for r in env.payload.rows} == {"effort:none"}


def test_mixed_sources_give_the_generic_wording(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    envs[1] = checked(
        tmp_path,
        calls(seed=600, endpoint="acme/fp8", day=3, source="unknown")
        + calls(seed=601, endpoint="bravo/int4", day=3),
    )
    env = rep(envs, policy(tmp_path))
    assert env.payload.source == "the supplied logs"
    md = render(env, "md")
    assert "as recorded in the supplied logs in" in md and "observed through" not in md
    assert env.payload.limits_text != LIMITS_TEXT
    assert "stated aggregator" not in env.payload.limits_text
    assert "as recorded in the supplied logs" in env.payload.limits_text


def test_canaries_never_reach_the_public_report(tmp_path: Path) -> None:
    folder = tmp_path / "CANARY-DIR"
    folder.mkdir()
    over = dict(arm="CANARY-ARM", finish_reason="CANARY-FIN", content="CANARY-PROMPT")
    runs = []
    for r, day in ((0, 0), (1, 3)):
        recs = calls(
            seed=10 + r, endpoint="CANARYCO/fp8", provider="CANARYCO", day=day, **over
        ) + calls(seed=20 + r, endpoint="bravo/CANARYTAG", provider="bravo", day=day, **over)
        recs += calls(seed=30 + r, endpoint=None, provider="CANARYONLY", day=day)
        recs = [c.model_copy(update={"call_id": f"CANARY-ID-{r}-{i}"}) for i, c in enumerate(recs)]
        env = api.check([write_csv(folder / f"CANARY-{r}.csv", recs)])
        env = env.model_copy(
            update={"completion": Completion(status=CompletionStatus.partial, reason="CANARY-R")}
        )
        runs.append(env)
    env = rep(runs, policy(tmp_path))
    assert env.payload.rows  # two providers, both anonymised
    text = both(env)
    assert "CANARY" not in text
    assert "fp8" not in text and "bravo" not in text
    dumped = json.loads(render(env, "json"))
    assert "result_id" not in dumped and "notice" not in dumped
    assert "started" not in dumped["run"] and "finished" not in dumped["run"]
    assert dumped["run"]["args"] == {"command": "report"}
    assert dumped["completion"]["status"] == "partial"
    assert exit_code(env) == 3  # partial input: nothing more than incomplete


def test_forbidden_words_are_absent(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 2), "bravo/int4": (1, 1), "cirrus/x": (0, 0)})
    env = rep(envs, policy(tmp_path))
    assert not FORBIDDEN.search(both(env))
    assert not FORBIDDEN.search(LIMITS_TEXT)


def test_untrusted_text_cannot_forge_markdown(tmp_path: Path) -> None:
    evil = "acme/f|p`[x](https://e.invalid)<b>*_#\x1b"
    # The model name is plain: a model name that is not publishable is withheld.
    envs = two_runs(tmp_path, {evil: (0, 0), "bravo/int4": (0, 0)}, model="m1")
    # Even listed in the policy, a tag that is not shaped like an id is never printed.
    env = rep(envs, policy(tmp_path, named_entry("acme", tags=[evil]) + named_entry("bravo")))
    md = render(env, "md")
    assert not any(r.label == evil for r in env.payload.rows)
    # The stub carries the one naming entry's provider key, never the tag.
    assert {s.reason for s in env.payload.withheld if s.label == ACME_NOT_SHOWN} == {
        "endpoint tag not publishable"
    }
    assert exit_code(env) == 0
    for raw in ("f|p", "`[x]", "](https", "<b>", "\x1b"):
        assert raw not in md
    published = md.split("## Published rows")[1].split("\n## ")[0]
    table = [line for line in published.splitlines() if line.startswith("| m")]
    assert table
    cells = {line.count("|") - line.count("\\|") for line in table}
    assert len(cells) == 1  # every row has the same number of cell separators


def test_shapes_hold_only_those_used_by_rows(tmp_path: Path) -> None:
    base = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    # A second shape seen only for one provider: never a row, so not in run.shapes.
    extra = plus(
        tmp_path,
        base,
        calls(seed=700, max_tokens=5000),
        calls(seed=701, max_tokens=5000, day=3),
    )
    env = rep(extra, policy(tmp_path))
    used = {r.shape for r in env.payload.rows}
    assert set(env.run.shapes) == used and len(env.run.shapes) == 1


def test_report_round_trips_through_the_reader(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 2), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path))
    back = parse_envelope(render(env, "json"))
    assert isinstance(back, ReportEnvelope)
    assert back.model_dump() == env.model_dump()
    # The private exit signal is not serialised: read back, it is unset.
    assert env.considered_flagged and not back.considered_flagged
    assert back == env.with_considered(False, False)


def test_identical_evidence_is_byte_identical(tmp_path: Path) -> None:
    spec = {"acme/fp8": (0, 2), "bravo/int4": (1, 1)}
    one = rep(two_runs(tmp_path, spec), policy(tmp_path))
    two = rep(two_runs(tmp_path, spec), policy(tmp_path))
    assert both(one) == both(two)


# --- refusals -----------------------------------------------------------------------------


def test_only_check_results_with_this_tools_thresholds(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    other = envs[1].model_copy(
        update={"run": envs[1].run.model_copy(update={"thresholds": {"n_min": 4}})}
    )
    with pytest.raises(InputError):
        rep([envs[0], other], policy(tmp_path))
    sel = api.select([envs[0]], needs=["reasoning-off"])
    with pytest.raises(InputError):
        report([envs[0], sel], policy=policy(tmp_path), today=TODAY)  # type: ignore[list-item]
    with pytest.raises(InputError):
        rep([], policy(tmp_path))
    with pytest.raises(InputError):
        report(envs, policy=policy(tmp_path), today=TODAY, fmt="html")  # type: ignore[arg-type]


# --- command line -------------------------------------------------------------------------


def _save(tmp_path: Path, envs: Sequence[CheckEnvelope]) -> list[str]:
    paths = []
    for env in envs:
        path = tmp_path / f"result-{next(_counter)}.json"
        path.write_text(env.model_dump_json(), encoding="utf-8")
        paths.append(str(path))
    return paths


def _policy_file(tmp_path: Path, body: str = "") -> str:
    path = tmp_path / "pol.toml"
    today = datetime.now(UTC).date().isoformat()
    path.write_text(f"version = 1\nreviewed_on = {today}\n{body}", encoding="utf-8")
    return str(path)


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_cli_report_markdown_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _save(tmp_path, two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}))
    pol = _policy_file(tmp_path)
    code, out, err = _cli(capsys, "report", *paths, "--public", "--policy", pol)
    assert code == 0 and err == "" and out.startswith("# ")
    assert str(tmp_path) not in out
    code, out, _ = _cli(capsys, "report", *paths, "--public", "--policy", pol, "--json", "-")
    assert code == 0 and isinstance(parse_envelope(out), ReportEnvelope)
    code, out, _ = _cli(capsys, "report", *paths, "--public", "--policy", pol, "--format", "json")
    assert code == 0 and json.loads(out)["command"] == "report"
    target, envelope = tmp_path / "r.md", tmp_path / "r.json"
    code, out, _ = _cli(
        capsys,
        "report",
        *paths,
        "--public",
        "--policy",
        pol,
        "--out",
        str(target),
        "--json",
        str(envelope),
    )
    assert code == 0 and out == ""
    assert target.read_text(encoding="utf-8").startswith("# ")
    assert json.loads(envelope.read_text(encoding="utf-8"))["run"]["args"] == {"command": "report"}


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pol = _policy_file(tmp_path)
    flagged = _save(tmp_path, two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (0, 0)}))
    assert _cli(capsys, "report", *flagged, "--public", "--policy", pol)[0] == 1
    stubs = _save(tmp_path, two_runs(tmp_path, {"acme/fp8": (0, 0)}))
    assert _cli(capsys, "report", *stubs, "--public", "--policy", pol)[0] == 3
    assert _cli(capsys, "report", *stubs, "--policy", pol)[0] == 2  # --public is required
    both_stdout = ("--out", "-", "--json", "-")
    assert _cli(capsys, "report", *stubs, "--public", "--policy", pol, *both_stdout)[0] == 2


def test_cli_unapproved_flagged_tag_is_withheld_but_still_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    today = datetime.now(UTC).date().isoformat()
    body = (
        f'[providers.acme]\nstatus = "named"\nread_on = {today}\n'
        '[providers.bravo]\nstatus = "named"\ntags = ["bravo/int4"]\n'
        f"read_on = {today}\n"
    )
    pol = _policy_file(tmp_path, body)
    paths = _save(tmp_path, two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (0, 0)}))
    code, out, err = _cli(capsys, "report", *paths, "--public", "--policy", pol)
    assert code == 1 and err == ""
    assert "acme/fp8" not in out and "bravo/int4" in out and "not shown" in out


# --- helpers that rewrite saved evidence --------------------------------------------------


def _rename(env: CheckEnvelope, mapping: dict[str, tuple[str, str]]) -> CheckEnvelope:
    """The same evidence with endpoint tags and providers renamed (tag -> (tag, provider))."""
    new_calls = []
    for call in env.payload.calls:
        if call.endpoint in mapping:
            tag, provider = mapping[call.endpoint]
            call = call.model_copy(
                update={"endpoint": tag, "provider": provider, "endpoint_key": tag}
            )
        new_calls.append(call)
    return env.model_copy(update={"payload": env.payload.model_copy(update={"calls": new_calls})})


def test_shapes_are_rebuilt_from_enumerated_values_only() -> None:
    from provcheck.report import _public_shape

    text = json.dumps(
        {
            "v": 1,
            "length_class": "CANARY",
            "max_tokens_bucket": None,
            "reasoning_enabled": "CANARY",
            "reasoning_encoding": "exclude:true",
            "response_format": "CANARY",
            "streaming": True,
            "tools": 1,
        }
    )
    shape = _public_shape(text)
    assert shape.response_format == "other" and shape.length_class == "other"
    assert shape.max_tokens_bucket == "unknown"
    assert shape.reasoning_enabled is None and shape.tools is None and shape.streaming is True
    assert shape.reasoning_encoding == "exclude:true"
    assert "CANARY" not in shape.model_dump_json()
    for bad in ("not json", "[]", '{"v": 2}'):
        with pytest.raises(InputError):
            _public_shape(bad)


def test_tampered_or_missing_shapes_are_refused(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    [(shape_hash, text)] = envs[0].run.shapes.items()
    forged = text.replace('"none"', '"json_mode"')
    for shapes in ({shape_hash: forged}, {}):
        bad = [
            e.model_copy(update={"run": e.run.model_copy(update={"shapes": shapes})}) for e in envs
        ]
        with pytest.raises(InputError):
            rep(bad, policy(tmp_path))


def test_partly_overlapping_logs_are_one_run(tmp_path: Path) -> None:
    a = calls(seed=1, endpoint="acme/fp8") + calls(seed=2, endpoint="bravo/int4")
    a_more = [*a, *calls(seed=3, endpoint="acme/fp8", n=2)]
    c = calls(seed=4, endpoint="acme/fp8", day=3) + calls(seed=5, endpoint="bravo/int4", day=3)
    env = rep(
        [checked(tmp_path, a), checked(tmp_path, a_more), checked(tmp_path, c)], policy(tmp_path)
    )
    assert env.payload.rows
    for row in env.payload.rows:
        assert len(row.runs) == 2 and "in both runs" in row.verdict_words
    acme = [r for r in rows_for(env, "max_tokens") if any(s.n == 10 for s in r.runs)]
    assert len(acme) == 1  # the overlapping logs pooled once: 8 + 2 calls, each id once


def test_a_qualifying_run_without_a_partner_still_shows(tmp_path: Path) -> None:
    # Runs on day 0, day 3, and days 0+3: the third pairs with neither, but it is shown and
    # its disagreement makes the row inconsistent.
    one = calls(seed=1, endpoint="acme/fp8") + calls(seed=2, endpoint="bravo/int4")
    two = calls(seed=3, endpoint="acme/fp8", day=3) + calls(seed=4, endpoint="bravo/int4", day=3)
    three = (
        calls(seed=5, endpoint="acme/fp8", k=2, n=4)
        + calls(seed=6, endpoint="acme/fp8", day=3, n=4)
        + calls(seed=7, endpoint="bravo/int4", n=4)
        + calls(seed=8, endpoint="bravo/int4", day=3, n=4)
    )
    envs = [checked(tmp_path, r) for r in (one, two, three)]
    env = rep(envs, policy(tmp_path))
    verdicts = {len(r.runs): r.verdict for r in rows_for(env)}
    assert set(verdicts) == {3}
    assert sorted(r.verdict for r in rows_for(env)) == [
        "inconsistent_across_runs",
        "no_violation_observed",
    ]


def test_runs_tied_on_counts_order_by_their_verdict(tmp_path: Path) -> None:
    # acme: run 1 has one severe violation (flagged), run 2 one non-severe; both 1/8.
    def runs(severe_first: bool) -> list[CheckEnvelope]:
        r1 = calls(seed=1, endpoint="acme/fp8", k=1, severe=severe_first)
        r2 = calls(seed=2, endpoint="acme/fp8", k=1, severe=not severe_first, day=3)
        r1 += calls(seed=3, endpoint="bravo/int4")
        r2 += calls(seed=4, endpoint="bravo/int4", day=3)
        return [checked(tmp_path, r1), checked(tmp_path, r2)]

    pol = policy(tmp_path)
    assert both(rep(runs(True), pol)) == both(rep(runs(False), pol))
    assert both(rep(list(reversed(runs(True))), pol)) == both(rep(runs(True), pol))


def test_endpoints_differing_only_in_severity_get_letters_by_evidence(tmp_path: Path) -> None:
    def runs(severe_tag: str, other_tag: str) -> list[CheckEnvelope]:
        out = []
        for r, day in ((0, 0), (1, 3)):
            recs = calls(seed=10 + r, endpoint=severe_tag, k=1, severe=True, day=day)
            recs += calls(seed=20 + r, endpoint=other_tag, k=1, day=day)
            recs += calls(seed=30 + r, endpoint="cirrus/x", day=day)
            out.append(checked(tmp_path, recs))
        return out

    pol = policy(tmp_path)
    assert both(rep(runs("acme/fp8", "bravo/int4"), pol)) == both(
        rep(runs("bravo/int4", "acme/fp8"), pol)
    )


def test_cli_failed_write_exits_2_and_prints_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _save(tmp_path, two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}))
    pol = _policy_file(tmp_path)
    missing = tmp_path / "CANARY-NO-DIR" / "r.md"
    code, out, err = _cli(
        capsys, "report", *paths, "--public", "--policy", pol, "--out", str(missing)
    )
    assert code == 2 and out == "" and "CANARY" not in err
    assert not missing.parent.exists()


def test_cli_malformed_result_names_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "CANARY-result.json"
    bad.write_text('{"schema_version": "1.0.0", "command": "check", "x": "CANARY-VALUE"}')
    code, out, err = _cli(
        capsys, "report", str(bad), "--public", "--policy", _policy_file(tmp_path)
    )
    assert code == 2 and out == "" and "CANARY" not in err


@pytest.mark.parametrize("status", ["partial", "stopped", "complete"])
def test_a_result_holding_only_do_not_publish_calls_leaves_no_trace(
    tmp_path: Path, status: str
) -> None:
    without = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    only = checked(tmp_path, calls(seed=900, endpoint="delta/y", day=6, k=2))
    only = only.model_copy(
        update={"completion": Completion(status=CompletionStatus(status), reason="x")}
    )
    pol = policy(tmp_path, dnp("delta"))
    a, b = rep(without, pol), rep([*without, only], pol)
    assert both(a) == both(b)
    assert exit_code(a) == exit_code(b) == 0


def test_do_not_publish_matches_a_tag_without_a_slash(tmp_path: Path) -> None:
    keep = {"bravo/int4": (0, 0), "cirrus/x": (0, 0)}
    without = two_runs(tmp_path, keep)
    with_acme = [
        _rename(e, {"acme": ("acme", "Acme Inc")})
        for e in two_runs(tmp_path, {**keep, "acme": (2, 2)})
    ]
    pol = policy(tmp_path, dnp("acme"))
    assert both(rep(with_acme, pol)) == both(rep(without, pol))


def test_aggregate_counts_distinct_endpoints(tmp_path: Path) -> None:
    # acme flagged in shape 1 and not in shape 2, bravo flagged in shape 1: by endpoint both
    # unnamed endpoints have a flagged row (k = N = 2), so the aggregate is withheld.
    base = run_recs({"acme/fp8": (2, 2), "bravo/int4": (2, 2)})
    s2 = run_recs({"acme/fp8": (0, 0)}, max_tokens=2000)
    extra = [[c.model_copy(update={"call_id": c.call_id + "z"}) for c in r] for r in s2]
    env = rep(plus(tmp_path, base, *extra), policy(tmp_path))
    assert [a for a in env.payload.aggregates if a.check == "reasoning_off"] == []


def test_aggregate_endpoint_counts(tmp_path: Path) -> None:
    # Two shapes for acme (one flagged), bravo not flagged, cirrus alone in another model.
    base = run_recs({"acme/fp8": (2, 2), "bravo/int4": (0, 0)})
    s2 = run_recs({"acme/fp8": (0, 0)}, max_tokens=2000)
    extra = [[c.model_copy(update={"call_id": c.call_id + "z"}) for c in r] for r in s2]
    env = rep(plus(tmp_path, base, *extra), policy(tmp_path))
    # Group shape 1 (acme flagged, bravo not, 2 providers) is shown; shape 2 (acme alone)
    # goes to the aggregate, which then has one provider and is withheld.
    assert [a for a in env.payload.aggregates if a.check == "reasoning_off"] == []
    other = run_recs({"cirrus/x": (0, 0)}, model="cirrus/m2")
    env = rep(plus(tmp_path, base, extra[0] + other[0], extra[1] + other[1]), policy(tmp_path))
    [agg] = [a for a in env.payload.aggregates if a.check == "reasoning_off"]
    assert (agg.n_endpoints, agg.k_flagged, agg.n_models) == (2, 0, 2)


def test_limits_text_is_the_reviewed_paragraph() -> None:
    assert LIMITS_TEXT == (
        "These results describe measured behaviour only: what was observed when the stated "
        "parameters were sent through the stated aggregator in the stated window, for the "
        "listed model, request shape and check. They cannot tell whether a parameter was "
        'dropped by the aggregator or by the serving provider. "No violation observed" is '
        "not proof that none occurs: the miss ranges on every row give the chance that the "
        "flagging rule stays silent at a true violation rate of 10, 25 or 50 percent, "
        "assuming independent calls at a constant rate. Behaviour can change after the "
        "window. Nothing here is a statement about anyone's intent. Providers that are not "
        "named are anonymised to reduce public attribution; anonymisation does not prevent "
        "identification."
    )


def test_run_summary_counts_only_independent_runs(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (0, 0)})
    third = calls(seed=77, endpoint="acme/fp8", k=2) + calls(seed=78, endpoint="bravo/int4")
    env = rep([*envs, checked(tmp_path, third)], policy(tmp_path, named_entry("acme")))
    [row] = [r for r in rows_for(env) if r.label == "acme/fp8"]
    assert len(row.runs) == 3
    assert row.verdict_words == "flagged in all 3 runs shown (2 independent)"
    assert "in all 3 runs," not in both(env) and 'flagged in all 3 runs"' not in both(env)


def test_named_violation_without_a_qualifier_fails_closed(tmp_path: Path) -> None:
    from provcheck.checks import CallOutcome

    envs = two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (0, 0)})
    fixed = []
    for env in envs:
        new = []
        for c in env.payload.calls:
            out = c.outcomes["reasoning_off"]
            if c.endpoint_key == "acme/fp8" and out.cls.value == "not_honoured":
                bare = CallOutcome(
                    cls=out.cls, qualifier=None, severe=out.severe, label=None, reason=out.reason
                )
                c = c.model_copy(update={"outcomes": {**c.outcomes, "reasoning_off": bare}})
            new.append(c)
        fixed.append(
            env.model_copy(update={"payload": env.payload.model_copy(update={"calls": new})})
        )
    env = rep(fixed, policy(tmp_path, named_entry("acme")))
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    stubs = [
        s for s in env.payload.withheld if s.label == "acme/fp8" and s.check == "reasoning_off"
    ]
    assert [s.reason for s in stubs] == ["promise not recorded"]


def test_named_flagged_row_counts_promised_violations_only(tmp_path: Path) -> None:
    # Run 1: 3 promised + 1 unpromised violation of 9; run 2: 2 promised of 8.
    r1 = calls(seed=1, endpoint="acme/fp8", k=4, n=9)
    r1[3] = r1[3].model_copy(update={"supported_parameters": frozenset({"max_tokens"})})
    r1 += calls(seed=2, endpoint="bravo/int4")
    r2 = calls(seed=3, endpoint="acme/fp8", k=2, day=3) + calls(
        seed=4, endpoint="bravo/int4", day=3
    )
    env = rep([checked(tmp_path, r1), checked(tmp_path, r2)], policy(tmp_path, named_entry("acme")))
    [row] = [r for r in rows_for(env) if r.label == "acme/fp8"]
    assert row.verdict == "flagged"
    assert [(s.k, s.n) for s in row.runs] == [(2, 8), (3, 8)]
    assert {s.basis for s in row.runs} == {"promised_only"}
    assert "unpromised violations excluded" in render(env, "md")
    [bravo] = [r for r in rows_for(env) if r.label == "Provider A"] or [None]
    assert bravo is None or {s.basis for s in bravo.runs} == {"measured"}


def test_named_row_below_n_min_on_the_promised_basis_is_a_stub(tmp_path: Path) -> None:
    # Run 1 has 3 promised + 1 unpromised violation of 8, so 3/7 promised-only.
    r1 = calls(seed=1, endpoint="acme/fp8", k=4)
    r1[3] = r1[3].model_copy(update={"supported_parameters": frozenset({"max_tokens"})})
    r1 += calls(seed=2, endpoint="bravo/int4")
    r2 = calls(seed=3, endpoint="acme/fp8", k=2, day=3) + calls(
        seed=4, endpoint="bravo/int4", day=3
    )
    env = rep([checked(tmp_path, r1), checked(tmp_path, r2)], policy(tmp_path, named_entry("acme")))
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    stubs = [
        s for s in env.payload.withheld if s.label == "acme/fp8" and s.check == "reasoning_off"
    ]
    assert [s.reason for s in stubs] == ["evidence below the standard"]


def _day_run(i: int, *days: int) -> Any:
    from provcheck.report import _Run

    return _Run(
        calls=(),
        ids=frozenset({f"r{i}"}),
        days=frozenset(date(2026, 1, 1) + timedelta(days=d) for d in days),
        keys={},
        units={},
        local_keys={},
    )


def _scattered(n_runs: int, n_days: int) -> list[Any]:
    """Runs of three days each, spread so that most runs share a day with several others."""
    return [
        _day_run(i, (7 * i) % n_days, (11 * i + 3) % n_days, (13 * i + 5) % n_days)
        for i in range(n_runs)
    ]


def test_max_independent_is_exact_within_the_budget() -> None:
    from provcheck.report import _max_independent

    run = _day_run
    assert _max_independent([run(i, i % 3) for i in range(30)]) == (3, True)
    assert _max_independent([run(i, i) for i in range(40)]) == (40, True)
    # {0,1}, {1,2}, {2,3}, {3}: best is {0,1} + {2,3} = 2.
    assert _max_independent([run(0, 0, 1), run(1, 1, 2), run(2, 2, 3), run(3, 3)]) == (2, True)
    assert _max_independent([run(0, 0, 1, 2), run(1, 0), run(2, 1), run(3, 2)]) == (3, True)
    assert _max_independent([run(0, 0)]) == (1, True)
    assert _max_independent([]) == (0, True)


def test_pack_counts_memo_states_and_stops_at_the_budget() -> None:
    from provcheck.report import MEMO_BUDGET, _pack

    small = tuple(_day_run(i, i % 3) for i in range(30))
    best, states = _pack(small, budget=MEMO_BUDGET)
    assert best == 3 and 0 < states <= 1_000
    # Scattered days: the exact search would need more states than the budget allows.
    scattered = tuple(_scattered(60, 61))
    best, states = _pack(scattered, budget=MEMO_BUDGET)
    assert best is None
    assert states == MEMO_BUDGET + 1  # stopped at the first state past the budget


def test_past_the_budget_a_greedy_lower_bound_is_returned() -> None:
    from provcheck.report import _independent, _max_independent

    scattered = _scattered(60, 61)
    n, exact = _max_independent(scattered)
    assert exact is False
    assert 2 <= n < 60
    # The bound is a real packing: a greedy pick of pairwise independent runs.
    from provcheck.report import _greedy

    picked = _greedy(scattered)
    assert len(picked) == n
    assert all(_independent(a, b) for a in picked for b in picked if a is not b)


def test_greedy_lower_bound_finds_a_pair_when_one_exists() -> None:
    from provcheck.report import _max_independent

    run = _day_run
    # The run sorted first ({1,2}) blocks both others; a pair exists without it.
    assert _max_independent([run(0, 1, 2), run(1, 1, 3), run(2, 2, 4)], budget=0) == (2, False)
    # Greedy reaching every run is exact even past the budget.
    assert _max_independent([run(0, 0), run(1, 1)], budget=0) == (2, True)


def test_greedy_lower_bound_ignores_input_order() -> None:
    from provcheck.report import _max_independent

    scattered = _scattered(60, 61)
    assert _max_independent(scattered) == _max_independent(list(reversed(scattered)))


def test_run_summary_says_at_least_past_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import provcheck.report

    monkeypatch.setattr(provcheck.report, "MEMO_BUDGET", 0)
    envs = two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (0, 0)})
    third = calls(seed=77, endpoint="acme/fp8", k=2) + calls(seed=78, endpoint="bravo/int4")
    env = rep([*envs, checked(tmp_path, third)], policy(tmp_path, named_entry("acme")))
    [row] = [r for r in rows_for(env) if r.label == "acme/fp8"]
    assert row.verdict_words == "flagged in all 3 runs shown (at least 2 independent)"


def test_inconsistent_with_a_flagged_run_counts_as_flagged_for_the_guards(
    tmp_path: Path,
) -> None:
    # Acme inconsistent (one run flagged), bravo flagged: every endpoint in the
    # group counts as flagged, so the group goes to the aggregate, where k = N: withheld.
    envs = two_runs(tmp_path, {"acme/fp8": (0, 2), "bravo/int4": (2, 2)})
    env = rep(envs, policy(tmp_path))
    assert rows_for(env) == []
    assert [a for a in env.payload.aggregates if a.check == "reasoning_off"] == []
    # With a third, unflagged endpoint in another model: shown, and acme counts as flagged.
    base = run_recs({"acme/fp8": (0, 2), "bravo/int4": (2, 2)})
    other = run_recs({"cirrus/x": (0, 0)}, model="cirrus/m2")
    env = rep(plus(tmp_path, base, *other), policy(tmp_path))
    [agg] = [a for a in env.payload.aggregates if a.check == "reasoning_off"]
    assert (agg.n_endpoints, agg.k_flagged) == (3, 2)


def test_legend_is_built_from_pseudonyms_and_escaped(tmp_path: Path) -> None:
    # A named tag (no slash, so looked up whole) spelled like a pseudonym.
    evil = "Provider Q *x* <b>|"
    envs = two_runs(
        tmp_path,
        {evil: (0, 0), "bravo/int4": (0, 0), "cirrus/x": (0, 0)},
        model="acme/m1",
    )
    envs = [_rename(e, {evil: (evil, "acme")}) for e in envs]
    pol = policy(tmp_path, named_entry("acme") + named_entry(f'"{evil}"', tags=[evil]))
    env = rep(envs, pol)
    # A label that could pass for a pseudonym is not an id: withheld even when approved.
    assert not [r for r in env.payload.rows if r.label == evil]
    assert any(s.label == "(not shown)" for s in env.payload.withheld)
    assert {r.label for r in env.payload.rows if r.anonymised} == {"Provider A", "Provider B"}
    md = render(env, "md")
    legend = md.rstrip().splitlines()[-1]
    assert legend.startswith("Provider A, Provider B:") and "Provider Q" not in legend
    assert "](https" not in md and "<b>" not in md and "*x*" not in md


def test_run_stats_carry_a_typed_verdict(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (2, 2), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path, named_entry("acme")))
    [row] = [r for r in rows_for(env) if r.label == "acme/fp8"]
    assert [s.verdict for s in row.runs] == [Verdict.flagged, Verdict.flagged]


def test_counts_as_flagged_reads_the_typed_verdict_not_the_words() -> None:
    from provcheck.envelope import PublicShape, RunStat
    from provcheck.report import _Candidate, _counts_as_flagged

    shape = PublicShape(
        response_format="none",
        max_tokens_bucket="le1024",
        length_class="short",
        reasoning_enabled=False,
        reasoning_encoding="enabled:false",
        streaming=False,
        tools=False,
    )

    def stat(v: Verdict, words: str) -> RunStat:
        return RunStat(
            k=2,
            n=8,
            n_applicable=8,
            measurable_share=1.0,
            verdict=v,
            verdict_words=words,
            upper=0.6,
            miss={},
            basis="measured",
        )

    def cand(*stats: RunStat) -> _Candidate:
        return _Candidate(
            model="acme/m1",
            ekey="acme/fp8",
            shape_hash="0123456789ab",
            shape=shape,
            check="reasoning_off",
            verdict="inconsistent_across_runs",
            stats=stats,
            evidence=(),
            named=False,
            n_independent=2,
            independent_exact=True,
        )

    no = Verdict.no_violation_observed
    # Display words that read "flagged" do not make a run flagged; the typed verdict does.
    assert not _counts_as_flagged(cand(stat(no, "flagged"), stat(no, "no violation observed")))
    assert _counts_as_flagged(cand(stat(Verdict.flagged, "anything"), stat(no, "x")))


def test_a_component_past_max_exact_runs_gets_the_greedy_bound_without_recursing() -> None:
    from provcheck.report import MAX_EXACT_RUNS, _max_independent

    same_day = [_day_run(i, 0) for i in range(MAX_EXACT_RUNS + 1)]
    assert _max_independent(same_day) == (1, False)
    assert _max_independent(same_day[:MAX_EXACT_RUNS]) == (1, True)


def test_an_envelope_whose_endpoint_key_disagrees_with_its_identity_is_refused(
    tmp_path: Path,
) -> None:
    """Envelopes handed to the library directly are checked too (`model_copy` skips
    validators), for rows and for stubs alike."""
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    forged = [
        e.model_copy(
            update={
                "payload": e.payload.model_copy(
                    update={
                        "calls": [
                            c.model_copy(update={"endpoint_key": "CANARY/leak"})
                            if c.endpoint == "acme/fp8"
                            else c
                            for c in e.payload.calls
                        ]
                    }
                )
            }
        )
        for e in envs
    ]
    for inputs in (forged, [forged[0]]):
        with pytest.raises(InputError, match="endpoint key") as info:
            rep(inputs, policy(tmp_path, named_entry("acme")))
        assert "CANARY" not in str(info.value)
        with pytest.raises(InputError, match="endpoint key"):
            api.select(inputs, needs=["reasoning-off"])


# --- think-tag judgement bases and the rule version -------------------------------------

MIXED = "the results mix think-tag judgement bases"
NOT_JUDGED_SENTENCE = "Think tags in answers were not judged for these results."


def opted_out(tmp_path: Path, recs: Sequence[CallRecord]) -> CheckEnvelope:
    path = write_csv(tmp_path / f"log-{next(_counter)}.csv", recs)
    return api.check([path], think_tags=False)


def test_mixed_opt_out_refused_by_select_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run1, run2 = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    envs = [checked(tmp_path, run1), opted_out(tmp_path, run2)]
    with pytest.raises(InputError, match=MIXED):
        rep(envs, policy(tmp_path))
    with pytest.raises(InputError, match=MIXED):
        api.select(envs, needs=["reasoning-off"])
    paths = _save(tmp_path, envs)
    code, out, err = _cli(capsys, "report", *paths, "--public", "--policy", _policy_file(tmp_path))
    assert code == 2 and out == "" and MIXED in err


def test_mixed_basis_removed_by_policy_publishes(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    withheld = opted_out(tmp_path, calls(seed=77, endpoint="cirrus/x"))
    out = rep([*envs, withheld], policy(tmp_path, dnp("cirrus")))
    assert out.payload.limits_text == LIMITS_TEXT
    assert NOT_JUDGED_SENTENCE not in both(out)
    assert (
        out.model_dump(mode="json")["payload"]
        == (rep(envs, policy(tmp_path, dnp("cirrus"))).model_dump(mode="json")["payload"])
    )


def test_all_opted_out_report_limits_sentence(tmp_path: Path) -> None:
    run1, run2 = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    out = rep([opted_out(tmp_path, run1), opted_out(tmp_path, run2)], policy(tmp_path))
    assert out.payload.limits_text == LIMITS_TEXT + " " + NOT_JUDGED_SENTENCE
    assert NOT_JUDGED_SENTENCE in render(out, "md")
    judged = rep([checked(tmp_path, run1), checked(tmp_path, run2)], policy(tmp_path))
    assert NOT_JUDGED_SENTENCE not in both(judged)


def test_rules_version_1_result_refused_by_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from provcheck.envelope import EARLIER_RULE, read_envelope

    vectors = Path(__file__).parent / "vectors" / "envelope-1.0.0"
    plan1 = read_envelope(vectors / "check.json")
    assert isinstance(plan1, CheckEnvelope)
    fresh = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    for inputs in ([plan1], [*fresh, plan1], [plan1, *fresh]):
        with pytest.raises(InputError) as info:
            rep(inputs, policy(tmp_path))
        assert str(info.value) == EARLIER_RULE
    pol = _policy_file(tmp_path)
    code, out, err = _cli(
        capsys, "report", str(vectors / "check.json"), "--public", "--policy", pol
    )
    assert code == 2 and out == "" and EARLIER_RULE in err


def test_report_refuses_run_and_call_bases_that_disagree(tmp_path: Path) -> None:
    from provcheck.envelope import BASIS_DISAGREES, BASIS_NOT_RECORDED

    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    first = envs[0]
    claims_off = first.model_copy(
        update={
            "run": first.run.model_copy(update={"args": {**first.run.args, "think_tags": "off"}})
        }
    )
    with pytest.raises(InputError) as info:
        rep([claims_off, envs[1]], policy(tmp_path))
    assert str(info.value) == BASIS_DISAGREES
    no_basis = first.model_copy(
        update={"run": first.run.model_copy(update={"args": {"command": "check"}})}
    )
    with pytest.raises(InputError) as info:
        rep([no_basis, envs[1]], policy(tmp_path))
    assert str(info.value) == BASIS_NOT_RECORDED


# --- a considered key below the standard exits 3 -------------

INLINE_THINK = "<think>brief plan</think>The answer is 4."  # ambiguous: unmeasurable


def good_fp8(n: int = 12) -> tuple[list[CallRecord], list[CallRecord]]:
    return calls(seed=8000, n=n), calls(seed=8001, n=n, day=3)


def f2_report(
    tmp_path: Path, extra1: list[CallRecord], extra2: list[CallRecord], body: str = ""
) -> ReportEnvelope:
    pol = policy(tmp_path, (body or named_entry("acme")))
    env = rep(plus(tmp_path, good_fp8(), extra1, extra2), pol)
    assert [r.label for r in rows_for(env)] == ["acme/fp8"]  # the good row is published
    return env


def test_short_withheld_key_exits_3(tmp_path: Path) -> None:
    # Case (a): acme/int4 with 3 calls per run beside the good row.
    env = f2_report(
        tmp_path,
        calls(seed=8010, endpoint="acme/int4", n=3),
        calls(seed=8011, endpoint="acme/int4", n=3, day=3),
    )
    assert {s.reason for s in env.payload.withheld} == {"evidence below the standard"}
    assert env.considered_insufficient and not env.considered_violation
    assert exit_code(env) == 3


def test_cli_report_with_a_row_beside_a_short_stub_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The same input through the CLI (a): a published row, a stub below the standard.
    extra = (
        calls(seed=8015, endpoint="acme/int4", n=3),
        calls(seed=8016, endpoint="acme/int4", n=3, day=3),
    )
    paths = _save(tmp_path, plus(tmp_path, good_fp8(), *extra))
    today = datetime.now(UTC).date().isoformat()
    body = named_entry("acme").replace(f"read_on = {TODAY.isoformat()}", f"read_on = {today}")
    pol = _policy_file(tmp_path, body)
    code, text, _ = _cli(capsys, "report", *paths, "--public", "--policy", pol, "--json", "-")
    assert code == 3
    payload = json.loads(text)["payload"]
    assert [r["label"] for r in payload["rows"] if r["check"] == "reasoning_off"] == ["acme/fp8"]
    assert {s["reason"] for s in payload["withheld"]} == {"evidence below the standard"}


def test_mostly_unmeasurable_withheld_key_exits_3(tmp_path: Path) -> None:
    # Case (b): 12 plain and 60 inline-think answers per run.
    def mixed(seed: int, day: int) -> list[CallRecord]:
        plain = calls(seed=seed, endpoint="acme/int4", n=12, day=day)
        inline = calls(seed=seed + 50, endpoint="acme/int4", n=60, day=day, content=INLINE_THINK)
        return plain + inline

    env = f2_report(tmp_path, mixed(8020, 0), mixed(8021, 3))
    assert "most calls unmeasurable" in {s.reason for s in env.payload.withheld}
    assert exit_code(env) == 3


@pytest.mark.parametrize("endpoint", [None, "noslash"])
def test_unidentified_short_key_exits_3(tmp_path: Path, endpoint: str | None) -> None:
    # Case (c): two calls with no endpoint and no provider: one generic stub per applicable
    # key, counted, naming nothing about the endpoint; considered.
    extra = calls(seed=8030, endpoint=endpoint, provider=None, n=2)
    env = f2_report(tmp_path, extra, [])
    stubs = env.payload.withheld
    assert stubs and env.payload.withheld_count == len(stubs)
    assert {s.reason for s in stubs} == {"endpoint not identified in the log"}
    assert {s.label for s in stubs} == {"unnamed endpoint"}
    assert all(s.shape.response_format is None for s in stubs)
    assert "noslash" not in both(env)
    assert exit_code(env) == 3
    # The same two calls under a provider that is withheld leave no trace at all.
    hidden = calls(seed=8031, endpoint="cirrus/x", n=2)
    gone = f2_report(tmp_path, hidden, [], named_entry("acme") + dnp("cirrus"))
    assert exit_code(gone) == 0


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"endpoint": "acme/int4", "endpoint_confirmed": None}, "endpoint not confirmed"),
        ({"endpoint": None, "provider": "acme"}, "variant not distinguishable"),
    ],
)
def test_unconfirmed_or_provider_only_withheld_key_exits_3(
    tmp_path: Path, over: dict[str, Any], reason: str
) -> None:
    env = f2_report(tmp_path, calls(seed=8070, **over), calls(seed=8071, day=3, **over))
    assert {s.reason for s in env.payload.withheld} == {reason}
    assert exit_code(env) == 3


def test_policy_only_stubs_keep_exit_0(tmp_path: Path) -> None:
    # Good evidence withheld only for naming reasons: the tag is not approved, or showing an
    # anonymised endpoint would identify its provider.
    good_int4 = (
        calls(seed=8040, endpoint="acme/int4"),
        calls(seed=8041, endpoint="acme/int4", day=3),
    )
    env = f2_report(tmp_path, *good_int4, named_entry("acme", tags=["acme/fp8"]))
    assert {s.reason for s in env.payload.withheld} == {"endpoint tag not approved by the policy"}
    assert not env.considered_insufficient
    assert exit_code(env) == 0
    alone = (calls(seed=8042, endpoint="cirrus/x"), calls(seed=8043, endpoint="cirrus/x", day=3))
    env = f2_report(tmp_path, *alone)
    assert {s.reason for s in env.payload.withheld} == {"would identify an unnamed provider"}
    assert exit_code(env) == 0


def test_a_short_third_run_beside_two_good_ones_is_not_insufficient(tmp_path: Path) -> None:
    run1, run2 = good_fp8()
    third = calls(seed=8050, n=3, day=6)
    pol = policy(tmp_path, named_entry("acme"))
    env = rep([checked(tmp_path, run1), checked(tmp_path, run2), checked(tmp_path, third)], pol)
    assert [r.label for r in rows_for(env)] == ["acme/fp8"] and env.payload.withheld == []
    assert not env.considered_insufficient
    assert exit_code(env) == 0


def test_considered_insufficient_is_private_and_not_serialised(tmp_path: Path) -> None:
    env = f2_report(
        tmp_path,
        calls(seed=8060, endpoint="acme/int4", n=3),
        calls(seed=8061, endpoint="acme/int4", n=3, day=3),
    )
    assert env.considered_insufficient and exit_code(env) == 3
    back = parse_envelope(render(env, "json"))
    assert isinstance(back, ReportEnvelope) and not back.considered_insufficient
    assert exit_code(back) == 0  # read back from JSON, only the public part decides


# --- a logged literal think-tag request is an opt-out -------------

MIXED_CHECK_LINE = (
    "think tags: judged for some calls and not for others (literal_think_tags_requested on "
    "some rows); select and report refuse this result until the log is split"
)
WAVE1_SENTENCE = "Some answers behind these rows asked for literal think tags"  # withdrawn
THINK_BLOCK_ANSWER = "<think>\nplan\n</think>\nParis."


def requested_runs(tag: str = "acme/fp8") -> tuple[list[CallRecord], list[CallRecord]]:
    """Two runs of 12 real think blocks with reasoning reported 0, the prompt asking for the
    tags (the log's per-call column)."""
    over: dict[str, Any] = dict(content=THINK_BLOCK_ANSWER, literal_think_tags_requested=True)
    seed = 7000 + sum(map(ord, tag))
    return (
        calls(seed=seed, endpoint=tag, n=12, **over),
        calls(seed=seed + 1, endpoint=tag, n=12, day=3, **over),
    )


def test_logged_literal_request_is_the_opt_out_basis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run1, _ = requested_runs()
    plain = calls(seed=7100, endpoint="acme/fp8")
    env = checked(tmp_path, run1 + plain)
    by_mark: dict[Any, list[Any]] = {}
    for c in env.payload.calls:
        by_mark.setdefault(c.attrs.get("think_tags"), []).append(c)
    assert {mark: len(cs) for mark, cs in by_mark.items()} == {"off": 12, None: 8}
    # The same label as `--no-think-tags` gives.
    assert {c.outcomes["reasoning_off"].label for c in by_mark["off"]} == {"think tags not judged"}
    assert {c.outcomes["reasoning_off"].label for c in by_mark[None]} == {None}
    # `check` still runs on a mixed log; its result records the mix.
    assert env.run.args["think_tags"] == "mixed"
    assert exit_code(env) == 0
    code, out, _ = _cli(capsys, "check", str(write_csv(tmp_path / "mixed.csv", run1 + plain)))
    assert code == 0 and "think tags not judged 12" in out
    # A log whose every call asks for the tags is on the opt-out basis, as `--no-think-tags`.
    only = checked(tmp_path, run1)
    assert only.run.args["think_tags"] == "off"
    assert {c.attrs.get("think_tags") for c in only.payload.calls} == {"off"}
    assert exit_code(only) == 0
    code, out, _ = _cli(capsys, "check", str(write_csv(tmp_path / "mixed2.csv", run1 + plain)))
    assert code == 0 and MIXED_CHECK_LINE in out
    code, out, _ = _cli(capsys, "check", str(write_csv(tmp_path / "plain.csv", plain)))
    assert code == 0 and MIXED_CHECK_LINE not in out


def test_logged_requests_beside_judged_calls_are_refused_as_a_mix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run1, run2 = requested_runs()
    base = run_recs({"bravo/int4": (0, 0), "cirrus/x": (0, 0)})
    envs = plus(tmp_path, base, run1, run2)  # each result mixes the two bases
    with pytest.raises(InputError, match=MIXED):
        rep(envs, policy(tmp_path, named_entry("acme")))
    with pytest.raises(InputError, match=MIXED):
        api.select(envs[:1], needs=["reasoning-off"])
    # Results each on one basis, pooled: the same refusal.
    split = [checked(tmp_path, base[0]), checked(tmp_path, run1)]
    with pytest.raises(InputError, match=MIXED):
        rep(split, policy(tmp_path))
    code, out, err = _cli(
        capsys, "report", *_save(tmp_path, envs), "--public", "--policy", _policy_file(tmp_path)
    )
    assert code == 2 and out == "" and MIXED in err
    code, out, err = _cli(capsys, "select", *_save(tmp_path, envs[:1]), "--need", "reasoning-off")
    assert code == 2 and out == "" and MIXED in err
    # Removed by the policy, the opted-out calls take no part: the rest publishes.
    cut = rep(envs, policy(tmp_path, dnp("acme")))
    assert {r.label for r in cut.payload.rows} == {"Provider A", "Provider B"}
    assert exit_code(cut) == 0


def test_all_logged_requests_give_the_not_judged_sentence(tmp_path: Path) -> None:
    run1, run2 = requested_runs()
    other1, other2 = requested_runs("bravo/int4")
    envs = [checked(tmp_path, run1 + other1), checked(tmp_path, run2 + other2)]
    out = rep(envs, policy(tmp_path, named_entry("acme")))
    assert [r.verdict for r in rows_for(out) if r.label == "acme/fp8"] == ["no_violation_observed"]
    assert out.payload.limits_text == LIMITS_TEXT + " " + NOT_JUDGED_SENTENCE
    assert WAVE1_SENTENCE not in both(out)
    assert exit_code(out) == 0
    # Pooled with `--no-think-tags` results: one basis, no refusal.
    mixed_ways = [envs[0], opted_out(tmp_path, run2 + other2)]
    assert exit_code(rep(mixed_ways, policy(tmp_path, named_entry("acme")))) == 0


# --- unknown reasoning encodings and public shape collisions -------

NOT_IN_PUBLIC = "request shape not distinguishable in public"


def _raw(text: str) -> ReasoningSetting:
    """A reasoning setting carrying the log's own text (as a row holds it, never validated)."""
    return ReasoningSetting.model_construct(enabled=False, encoding=text)


def enc_runs(
    spec: Sequence[tuple[str, str, dict[str, Any]]],
) -> tuple[list[CallRecord], list[CallRecord]]:
    """Two independent runs (days 0 and 3): 8 calls per (tag, raw encoding, overrides) in
    each; seeds follow the position in `spec`, so call ids never collide."""
    run1: list[CallRecord] = []
    run2: list[CallRecord] = []
    for i, (tag, text, over) in enumerate(spec):
        run1 += calls(seed=5000 + 10 * i, endpoint=tag, reasoning=_raw(text), **over)
        run2 += calls(seed=5001 + 10 * i, endpoint=tag, day=3, reasoning=_raw(text), **over)
    return run1, run2


def enc_report(
    tmp_path: Path, spec: Sequence[tuple[str, str, dict[str, Any]]], pol: Policy
) -> ReportEnvelope:
    run1, run2 = enc_runs(spec)
    return rep([checked(tmp_path, run1), checked(tmp_path, run2)], pol)


def test_public_shape_collision_stubbed(tmp_path: Path) -> None:
    names = named_entry("acme") + named_entry("bravo") + named_entry("cirrus", tags=["cirrus/x"])
    spec = [
        ("acme/fp8", "budget zero", {}),
        ("acme/fp8", "thinking: off", {}),
        ("bravo/int4", "budget zero", {}),
        ("cirrus/x", "effort:low", {}),
        ("cirrus/x", "effort:high", {}),
    ]
    env = enc_report(tmp_path, spec, policy(tmp_path, names))
    # Two private shapes of acme/fp8 look alike in public: both stubbed, per check.
    assert not [r for r in env.payload.rows if r.label == "acme/fp8"]
    acme = [s for s in env.payload.withheld if s.label == "acme/fp8"]
    assert sorted(s.check for s in acme) == sorted(["max_tokens", "reasoning_off"] * 2)
    assert {(s.reason, s.shape.reasoning_encoding) for s in acme} == {(NOT_IN_PUBLIC, "other")}
    # Bravo's one shape looks like acme's other one: stubbed too.
    assert not [r for r in env.payload.rows if r.label == "bravo/int4"]
    bravo = [s for s in env.payload.withheld if s.label == "bravo/int4"]
    assert {(s.check, s.reason) for s in bravo} == {
        ("max_tokens", NOT_IN_PUBLIC),
        ("reasoning_off", NOT_IN_PUBLIC),
    }
    assert exit_code(env) == 3
    # A lone unknown encoding publishes as "other"; listed encodings as themselves.
    lone = enc_report(tmp_path, spec[2:3], policy(tmp_path, names))
    assert {(r.check, r.shape.reasoning_encoding) for r in lone.payload.rows} == {
        ("max_tokens", "other"),
        ("reasoning_off", "other"),
    }
    assert exit_code(lone) == 0
    cirrus = {r.shape.reasoning_encoding for r in env.payload.rows if r.label == "cirrus/x"}
    assert cirrus == {"effort:low", "effort:high"}
    assert NOT_IN_PUBLIC in render(env, "md")
    # Unnamed, the stub reason collapses to the generic one; never pooled into an aggregate.
    unnamed = enc_report(tmp_path, spec[:2], policy(tmp_path))
    assert unnamed.payload.rows == [] and unnamed.payload.aggregates == []
    assert len(unnamed.payload.withheld) == 4
    assert {(s.label, s.reason) for s in unnamed.payload.withheld} == {
        ("unnamed endpoint", "evidence below the standard")
    }


def test_collision_ignores_keys_where_check_never_applied(tmp_path: Path) -> None:
    # reasoning_off never applies to the mandatory-reasoning shape: no collision there.
    spec = [
        ("acme/fp8", "budget zero", {"reasoning_mandatory": True}),
        ("acme/fp8", "thinking: off", {}),
    ]
    env = enc_report(tmp_path, spec, policy(tmp_path, named_entry("acme")))
    assert [(r.check, r.shape.reasoning_encoding) for r in env.payload.rows] == [
        ("reasoning_off", "other")
    ]
    assert sorted((s.check, s.reason) for s in env.payload.withheld) == [
        ("max_tokens", NOT_IN_PUBLIC),
        ("max_tokens", NOT_IN_PUBLIC),
    ]


def test_anonymous_cross_endpoint_collision_stubbed(tmp_path: Path) -> None:
    same = enc_report(
        tmp_path,
        [("acme/fp8", "budget zero", {}), ("bravo/int4", "budget zero", {})],
        policy(tmp_path),
    )
    assert {r.label for r in same.payload.rows} == {"Provider A", "Provider B"}
    # acme under one unknown encoding, bravo under another, each alone: neither group may
    # count the other's provider, so both are stubbed: no Provider rows, no aggregate.
    env = enc_report(
        tmp_path,
        [("acme/fp8", "budget zero", {}), ("bravo/int4", "thinking: off", {})],
        policy(tmp_path),
    )
    assert env.payload.rows == [] and env.payload.aggregates == []
    assert len(env.payload.withheld) == 4
    assert {(s.label, s.reason, s.shape.reasoning_encoding) for s in env.payload.withheld} == {
        ("unnamed endpoint", "evidence below the standard", "other")
    }
    assert "Provider A" not in render(env, "md")


def test_collision_after_policy_removal(tmp_path: Path) -> None:
    keep = [("acme/fp8", "budget zero", {}), ("cirrus/x", "budget zero", {})]
    twin = [*keep, ("bravo/int4", "thinking: off", {})]
    pol = policy(tmp_path, dnp("bravo"))
    without = enc_report(tmp_path, keep, pol)
    assert {r.label for r in without.payload.rows} == {"Provider A", "Provider B"}
    # The colliding twin belongs to a do-not-publish provider: removed first, no stub.
    assert both(enc_report(tmp_path, twin, pol)) == both(without)
    # Not withheld by policy, the twin collides and every member is stubbed.
    assert enc_report(tmp_path, twin, policy(tmp_path)).payload.rows == []


def test_unknown_encoding_text_never_in_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run1, run2 = enc_runs(
        [
            ("acme/fp8", "CANARY-ONE", {}),
            ("bravo/int4", "CANARY-TWO", {}),
            ("cirrus/x", "CANARY-ONE", {}),
        ]
    )
    logs = [write_csv(tmp_path / f"run-{i}.csv", recs) for i, recs in ((1, run1), (2, run2))]
    saved = [str(tmp_path / f"run-{i}.json") for i in (1, 2)]
    texts = []
    for log, out in zip(logs, saved, strict=True):
        code, text, err = _cli(capsys, "check", str(log), "--json", out)
        assert code == 0
        texts += [text, err, Path(out).read_text(encoding="utf-8")]
    for argv in (["--json", "-"], []):
        code, text, err = _cli(capsys, "select", *saved, "--need", "reasoning-off", *argv)
        assert code == 0
        texts += [text, err]
    # The CLI reads the real clock: the policy and the named entry are fresh for it.
    today = datetime.now(UTC).date().isoformat()
    named = named_entry("acme").replace(f"read_on = {TODAY.isoformat()}", f"read_on = {today}")
    public: dict[str, list[str]] = {}
    # bravo's encoding looks like the other two in public: every key is withheld
    # and the report exits 3. Without bravo, acme's row publishes the bare "other".
    for case, body, expected in (("all", named, 3), ("no-bravo", named + dnp("bravo"), 0)):
        pol = _policy_file(tmp_path, body)
        for argv in (["--json", "-"], []):
            code, text, err = _cli(capsys, "report", *saved, "--public", "--policy", pol, *argv)
            assert code == expected
            public.setdefault(case, []).append(text)
            texts += [text, err]
    withheld = json.loads(public["all"][0])["payload"]["withheld"]
    assert json.loads(public["all"][0])["payload"]["rows"] == []
    assert {
        (s["reason"], s["shape"]["reasoning_encoding"])
        for s in withheld
        if s["label"] == "acme/fp8"
    } == {("request shape not distinguishable in public", "other")}
    rows = json.loads(public["no-bravo"][0])["payload"]["rows"]
    assert [r["shape"]["reasoning_encoding"] for r in rows if r["label"] == "acme/fp8"]
    assert {r["shape"]["reasoning_encoding"] for r in rows} == {"other"}
    assert public["no-bravo"][1].startswith("# ") and "acme/fp8" in public["no-bravo"][1]
    joined = "\n".join(texts)
    assert "CANARY" not in joined
    assert '"other:' in Path(saved[0]).read_text(encoding="utf-8")  # private: the digest only
    assert "other:" not in "".join(texts[-8:])  # public: the bare "other"


# --- one collision pass across endpoints ----------------------


def test_named_rows_of_different_private_shapes_never_look_alike(tmp_path: Path) -> None:
    # First input: two named endpoints, each under its own unknown encoding.
    names = named_entry("acme") + named_entry("bravo")
    spec = [("acme/fp8", "encoding X", {}), ("bravo/int4", "encoding Y", {})]
    env = enc_report(tmp_path, spec, policy(tmp_path, names))
    assert env.payload.rows == [] and env.run.shapes == []
    assert {(s.label, s.reason) for s in env.payload.withheld} == {
        ("acme/fp8", NOT_IN_PUBLIC),
        ("bravo/int4", NOT_IN_PUBLIC),
    }
    assert exit_code(env) == 3  # withheld for evidence


def test_named_and_anonymised_rows_collide_together(tmp_path: Path) -> None:
    # Second input: named acme under X, unknown cirrus and delta under Y.
    spec = [
        ("acme/fp8", "encoding X", {}),
        ("cirrus/a", "encoding Y", {}),
        ("delta/a", "encoding Y", {}),
    ]
    env = enc_report(tmp_path, spec, policy(tmp_path, named_entry("acme")))
    assert env.payload.rows == [] and env.payload.aggregates == []
    assert {(s.label, s.reason) for s in env.payload.withheld} == {
        ("acme/fp8", NOT_IN_PUBLIC),
        ("unnamed endpoint", "evidence below the standard"),
    }
    assert len(env.payload.withheld) == 6  # three endpoints, two checks
    assert "Provider A" not in both(env)
    assert exit_code(env) == 3


def test_a_flag_under_one_unknown_encoding_is_not_compared_with_another(tmp_path: Path) -> None:
    # Third input: reasoning off both, acme flagged under X, bravo not under Y.
    block = "<think>\nplan\n</think>\nParis."
    run1: list[CallRecord] = []
    run2: list[CallRecord] = []
    for i, (tag, text) in enumerate([("acme/fp8", "encoding X"), ("bravo/int4", "encoding Y")]):
        for run, day in ((run1, 0), (run2, 3)):
            recs = calls(
                seed=6000 + 10 * i + day, endpoint=tag, n=12, day=day, reasoning=_raw(text)
            )
            if tag == "acme/fp8":
                recs = [
                    r.model_copy(update={"content": block}) if j < 5 else r
                    for j, r in enumerate(recs)
                ]
            run += recs
    envs = [checked(tmp_path, run1), checked(tmp_path, run2)]
    env = rep(envs, policy(tmp_path, named_entry("acme") + named_entry("bravo")))
    assert env.payload.rows == []
    assert {(s.label, s.check, s.reason) for s in env.payload.withheld} >= {
        ("acme/fp8", "reasoning_off", NOT_IN_PUBLIC),
        ("bravo/int4", "reasoning_off", NOT_IN_PUBLIC),
    }
    assert "flagged" not in render(env, "md").split("## Withheld")[0].split("## Published rows")[1]
    assert exit_code(env) == 1  # the flag stays private to the publisher


def test_removing_one_side_publishes_as_if_it_never_was(tmp_path: Path) -> None:
    keep = [("acme/fp8", "encoding X", {})]
    twin = [*keep, ("bravo/int4", "encoding Y", {})]
    names = named_entry("acme")
    alone = enc_report(tmp_path, keep, policy(tmp_path, names))
    assert [r.label for r in alone.payload.rows] == ["acme/fp8", "acme/fp8"]
    removed = enc_report(tmp_path, twin, policy(tmp_path, names + dnp("bravo")))
    assert both(removed) == both(alone)
    assert exit_code(removed) == exit_code(alone) == 0
    # Not removed, the twin collides: nothing is published.
    assert (
        enc_report(tmp_path, twin, policy(tmp_path, names + named_entry("bravo"))).payload.rows
        == []
    )


# --- label approval -----------------------------------------------------------


ACME_NOT_SHOWN = "acme (endpoint not shown)"  # the provider, never the tag


def _all_text(env: ReportEnvelope) -> str:
    return both(env) + json.dumps(env.model_dump(mode="json"))


def test_unapproved_tag_withheld(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path, named_entry("acme", tags=[]) + named_entry("bravo")))
    assert [r.label for r in rows_for(env)] == ["bravo/int4"]
    stubs = [s for s in env.payload.withheld if s.label == ACME_NOT_SHOWN]
    assert {(s.model, s.reason) for s in stubs} == {
        ("acme/m1", "endpoint tag not approved by the policy")
    }
    assert {s.check for s in stubs} == {"max_tokens", "reasoning_off"}
    assert "acme/fp8" not in _all_text(env)
    assert env.payload.withheld_count == len(stubs)
    assert exit_code(env) == 0  # withheld for its tag only


def test_entry_without_tags_key_approves_nothing(tmp_path: Path) -> None:
    body = named_entry("acme").replace('tags = ["acme/fp8", "acme/int4"]\n', "")
    assert "tags" not in body
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path, body))
    assert not [r for r in env.payload.rows if r.label == "acme/fp8"]
    assert "acme/fp8" not in _all_text(env)


def test_identifier_shaped_secret_withheld(tmp_path: Path) -> None:
    canary = "acme/customer-secret"
    envs = two_runs(tmp_path, {canary: (0, 0), "bravo/int4": (0, 0)})
    env = rep(envs, policy(tmp_path, named_entry("acme") + named_entry("bravo")))
    assert not [r for r in env.payload.rows if "secret" in r.label]
    assert canary not in _all_text(env) and "customer-secret" not in _all_text(env)
    assert any(s.label == ACME_NOT_SHOWN for s in env.payload.withheld)
    assert exit_code(env) == 0


@pytest.mark.parametrize("tag", ["acme/../../etc/passwd", "acme//x", "acme/C:\\Users\\x"])
def test_path_like_tag_withheld(tmp_path: Path, tag: str) -> None:
    envs = two_runs(tmp_path, {tag: (0, 0), "bravo/int4": (0, 0)})
    # Unlisted, and again listed in the policy: neither prints it.
    for tags in ([], [tag]):
        pol = policy(tmp_path, named_entry("acme", tags=tags) + named_entry("bravo"))
        env = rep(envs, pol)
        assert not [r for r in env.payload.rows if r.label != "bravo/int4"]
        assert "passwd" not in _all_text(env) and "Users" not in _all_text(env)
        assert any(s.label == ACME_NOT_SHOWN for s in env.payload.withheld)
        assert exit_code(env) == 0


def test_invalid_model_and_tag_together(tmp_path: Path) -> None:
    envs = two_runs(
        tmp_path,
        {"acme/customer-secret": (0, 0), "bravo/int4": (0, 0)},
        model="a b/hidden",
    )
    env = rep(envs, policy(tmp_path, named_entry("acme") + named_entry("bravo")))
    both_bad = [s for s in env.payload.withheld if s.label == "(not shown)"]
    assert {(s.model, s.reason) for s in both_bad} == {
        ("(not shown)", "model name not publishable")
    }
    assert len([s for s in both_bad if s.check == "reasoning_off"]) == 1
    text = _all_text(env)
    assert "customer-secret" not in text and "hidden" not in text


def test_not_shown_label_keeps_the_rest_of_the_stub(tmp_path: Path) -> None:
    envs = two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}, endpoint_confirmed=None)
    env = rep(envs, policy(tmp_path, named_entry("acme", tags=[]) + named_entry("bravo")))
    stub = next(s for s in env.payload.withheld if s.label == ACME_NOT_SHOWN)
    assert stub.model == "acme/m1" and stub.check in {"max_tokens", "reasoning_off"}
    assert exit_code(env) == 3  # unconfirmed endpoints: below the standard


def test_provider_display_name_with_spaces(tmp_path: Path) -> None:
    base = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    po1 = calls(seed=410, endpoint=None, provider="Acme Cloud")
    po2 = calls(seed=411, endpoint=None, provider="Acme Cloud", day=3)
    pol = policy(tmp_path, named_entry("acme") + named_entry('"Acme Cloud"', tags=[]))
    env = rep(plus(tmp_path, base, po1, po2), pol)
    stubs = [s for s in env.payload.withheld if s.label == "Acme Cloud"]
    assert {s.reason for s in stubs} == {"variant not distinguishable"}


def test_provider_label_with_a_path_is_not_shown(tmp_path: Path) -> None:
    base = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    evil = "Acme/../secret"
    po1 = calls(seed=420, endpoint=None, provider=evil)
    po2 = calls(seed=421, endpoint=None, provider=evil, day=3)
    pol = policy(tmp_path, named_entry("acme") + named_entry(f'"{evil}"', tags=[]))
    env = rep(plus(tmp_path, base, po1, po2), pol)
    assert "secret" not in _all_text(env)
    assert any(s.reason == "endpoint tag not publishable" for s in env.payload.withheld)


def test_collision_stub_does_not_print_an_unapproved_tag(tmp_path: Path) -> None:
    spec = [("acme/fp8", "budget zero", {}), ("acme/fp8", "thinking: off", {})]
    env = enc_report(tmp_path, spec, policy(tmp_path, named_entry("acme", tags=[])))
    assert env.payload.withheld and all(s.label == ACME_NOT_SHOWN for s in env.payload.withheld)
    assert "acme/fp8" not in _all_text(env)
    assert exit_code(env) == 3  # collided: not distinguishable in public


# --- a named provider's withheld endpoint keeps its provider --------


def test_named_providers_unapproved_endpoint_keeps_its_provider_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Input: acme named with one approved tag; another acme endpoint, flagged,
    # carries a tag the policy does not list (here a canary).
    canary = "acme/canary-int4"
    block = "<think>\nplan\n</think>\nParis."

    def flagged(seed: int, day: int) -> list[CallRecord]:
        plain = calls(seed=seed, endpoint=canary, n=12, day=day)
        leaks = calls(seed=seed + 50, endpoint=canary, n=5, day=day, content=block)
        return plain + leaks

    base = (calls(seed=8100, n=12), calls(seed=8101, n=12, day=3))
    envs = plus(tmp_path, base, flagged(8110, 0), flagged(8111, 3))
    env = rep(envs, policy(tmp_path, named_entry("acme", tags=["acme/fp8"])))
    assert [r.label for r in rows_for(env)] == ["acme/fp8"]
    assert {(s.label, s.reason) for s in env.payload.withheld} == {
        ("acme (endpoint not shown)", "endpoint tag not approved by the policy")
    }
    assert canary not in _all_text(env) and "canary" not in _all_text(env)
    assert exit_code(env) == 1
    # Through the CLI (real clock: a fresh policy), Markdown and JSON alike.
    today = datetime.now(UTC).date().isoformat()
    body = named_entry("acme", tags=["acme/fp8"]).replace(
        f"read_on = {TODAY.isoformat()}", f"read_on = {today}"
    )
    pol = _policy_file(tmp_path, body)
    for argv in (["--json", "-"], []):
        code, text, err = _cli(
            capsys, "report", *_save(tmp_path, envs), "--public", "--policy", pol, *argv
        )
        assert code == 1
        shown = "acme (endpoint not shown)" if argv else "acme \\(endpoint not shown\\)"
        assert shown in text and "canary" not in text + err


def test_provider_label_needs_exactly_one_naming_entry(tmp_path: Path) -> None:
    # The tag prefix names acme, the record provider names bravo: two entries match, so no
    # provider can be put on the stub.
    recs = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    shared = {"endpoint": "acme/other", "provider": "bravo"}
    extra = (calls(seed=8120, **shared), calls(seed=8121, day=3, **shared))
    names = named_entry("acme") + named_entry("bravo")
    env = rep(plus(tmp_path, recs, *extra), policy(tmp_path, names))
    assert {(s.label, s.reason) for s in env.payload.withheld} == {
        ("(not shown)", "endpoint tag not approved by the policy")
    }
    assert "acme/other" not in _all_text(env)
    assert exit_code(env) == 0


@pytest.mark.parametrize(
    ("entry", "label"),
    [
        ("acme cloud", "acme cloud (endpoint not shown)"),
        ("acme/x", "(not shown)"),  # not a plain display name: never printed
        ("acme  cloud", "(not shown)"),  # two spaces in a row
    ],
)
def test_provider_label_is_validated_before_it_is_printed(
    tmp_path: Path, entry: str, label: str
) -> None:
    # One entry matches the endpoint (through its alias); its own key is the label, when
    # it is a plain display name.
    recs = run_recs({"bravo/int4": (0, 0)})
    over = {"endpoint": "acme/secret-tag"}
    extra = (calls(seed=8130, **over), calls(seed=8131, day=3, **over))
    body = named_entry("bravo") + named_entry(f'"{entry}"', tags=[]) + 'aliases = ["acme"]\n'
    env = rep(plus(tmp_path, recs, *extra), policy(tmp_path, body))
    assert [r.label for r in rows_for(env)] == ["bravo/int4"]
    assert {(s.label, s.reason) for s in env.payload.withheld} == {
        (label, "endpoint tag not approved by the policy")
    }
    assert "secret-tag" not in _all_text(env)
    assert exit_code(env) == 0


# --- considered keys that are withheld still decide the exit code -------------------------


def _extra_exit(tmp_path: Path, extra1: list[CallRecord], extra2: list[CallRecord]) -> int:
    recs = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    env = rep(
        plus(tmp_path, recs, extra1, extra2),
        policy(tmp_path, named_entry("acme") + named_entry("bravo")),
    )
    assert env.payload.rows  # the clean named rows are published
    return exit_code(env)


def test_named_stub_short_violation_exits_3(tmp_path: Path) -> None:
    # A named key's single non-severe violation in a short run is only a stub, but
    # the report may not exit 0 over it (the anonymised equivalent already exits 3).
    short = calls(seed=900, endpoint="acme/int4", n=3, day=3, k=1)
    full = calls(seed=901, endpoint="acme/int4")
    code = _extra_exit(tmp_path, full, short)
    assert code == 3
    assert _extra_exit(tmp_path, [], []) == 0  # without the violation the same report is 0


@pytest.mark.parametrize("endpoint", [None, "noslash"])
def test_unidentified_flagged_key_exits_1(tmp_path: Path, endpoint: str | None) -> None:
    # A flagged key with no derivable provider is never shown, but it was considered.
    extra1 = calls(seed=910, endpoint=endpoint, provider=None, k=6)
    extra2 = calls(seed=911, endpoint=endpoint, provider=None, k=6, day=3)
    assert _extra_exit(tmp_path, extra1, extra2) == 1
    # Nothing about it is shown.
    recs = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    env = rep(plus(tmp_path, recs, extra1, extra2), policy(tmp_path))
    assert "noslash" not in both(env)
    # ...except that a row was withheld: one generic stub, counted.
    unidentified = [
        s for s in env.payload.withheld if s.reason == "endpoint not identified in the log"
    ]
    assert unidentified and env.payload.withheld_count == len(env.payload.withheld)


def test_considered_violation_is_private_and_not_serialised(tmp_path: Path) -> None:
    env = rep(two_runs(tmp_path, {"acme/fp8": (1, 1), "bravo/int4": (0, 0)}), policy(tmp_path))
    assert env.considered_violation
    back = parse_envelope(render(env, "json"))
    assert isinstance(back, ReportEnvelope) and not back.considered_violation


@pytest.mark.parametrize("endpoint", [None, "noslash"])
def test_short_violation_on_unidentified_key_exits_3(tmp_path: Path, endpoint: str | None) -> None:
    # A single violation in a short run on a key with no derivable provider: never shown,
    # but considered, so the report may not exit 0 over it.
    extra1 = calls(seed=920, endpoint=endpoint, provider=None)
    extra2 = calls(seed=921, endpoint=endpoint, provider=None, n=3, day=3, k=1)
    assert _extra_exit(tmp_path, extra1, extra2) == 3
    assert _extra_exit(tmp_path, [], []) == 0
    recs = run_recs({"acme/fp8": (0, 0), "bravo/int4": (0, 0)})
    env = rep(plus(tmp_path, recs, extra1, extra2), policy(tmp_path))
    assert "noslash" not in both(env)


def test_a_mixed_run_basis_must_match_its_calls(tmp_path: Path) -> None:
    from provcheck.envelope import BASIS_DISAGREES

    run1, _ = requested_runs()
    mixed = checked(tmp_path, run1 + calls(seed=7200))
    judged = checked(tmp_path, calls(seed=7201, day=3))
    for env, basis in ((mixed, "on"), (judged, "mixed")):
        forged = env.model_copy(
            update={
                "run": env.run.model_copy(update={"args": {**env.run.args, "think_tags": basis}})
            }
        )
        with pytest.raises(InputError) as info:
            rep([forged, checked(tmp_path, calls(seed=7202, day=6))], policy(tmp_path))
        assert str(info.value) == BASIS_DISAGREES
    assert exit_code(mixed) == 0 and exit_code(judged) == 0


# --- think-tag-only evidence never publishes a flagged row ----------------

TAG_ONLY = "think-tag evidence in answers only; not published without corroboration"
PROSE_CLOSER = "The closing tag is:\n</think>\nUse it after the reasoning."


def tagged(
    seed: int,
    *,
    day: int = 0,
    tags: int = 0,
    k: int = 0,
    tag: str = "acme/fp8",
    n: int = 12,
    model: str = "acme/m1",
) -> list[CallRecord]:
    """12 promised, confirmed calls: the first `k` violate on the token share; the next
    `tags` are prose answers with a closing tag alone on a line (evidence by rule (B))."""
    recs = calls(seed=seed, endpoint=tag, n=n, day=day, k=k, model=model)
    return [
        r.model_copy(update={"content": PROSE_CLOSER}) if k <= i < k + tags else r
        for i, r in enumerate(recs)
    ]


def tag_report(
    tmp_path: Path, run1: list[CallRecord], run2: list[CallRecord], body: str
) -> ReportEnvelope:
    envs = [checked(tmp_path, run1), checked(tmp_path, run2)]
    assert exit_code(envs[0]) == 1 or exit_code(envs[1]) == 1  # locally: flagged as before
    return rep(envs, policy(tmp_path, body))


def test_named_flag_on_think_tags_only_is_withheld(tmp_path: Path) -> None:
    # The prose input twice per run beside 10 plain answers, promised, approved.
    env = tag_report(
        tmp_path, tagged(9000, tags=2), tagged(9001, day=3, tags=2), named_entry("acme")
    )
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    stubs = [s for s in env.payload.withheld if s.check == "reasoning_off"]
    assert [(s.label, s.reason) for s in stubs] == [("acme/fp8", TAG_ONLY)]
    assert env.payload.withheld_count == len(env.payload.withheld)
    assert "flagged in" not in render(env, "md")
    assert exit_code(env) == 1  # private: the flag still reaches the publisher


def test_named_flag_corroborated_by_the_token_share_publishes(tmp_path: Path) -> None:
    env = tag_report(tmp_path, tagged(9010, k=2), tagged(9011, day=3, k=2), named_entry("acme"))
    assert [r.verdict for r in rows_for(env) if r.label == "acme/fp8"] == ["flagged"]
    assert exit_code(env) == 1
    # Tags beside two share violations: still corroborated without them.
    env = tag_report(
        tmp_path, tagged(9012, k=2, tags=2), tagged(9013, day=3, k=2, tags=2), named_entry("acme")
    )
    # Published on the public counts, the tag answers left out of k and n.
    [row] = [r for r in rows_for(env) if r.label == "acme/fp8"]
    assert row.verdict == "flagged"
    assert [(s.k, s.n, s.n_applicable) for s in row.runs] == [(2, 10, 12), (2, 10, 12)]
    assert exit_code(env) == 1


def test_one_share_violation_beside_a_tag_answer_counts_the_share_only(tmp_path: Path) -> None:
    # Locally flagged (k = 2); publicly k counts the share violation alone.
    env = tag_report(
        tmp_path, tagged(9020, k=1, tags=1), tagged(9021, day=3, k=1, tags=1), named_entry("acme")
    )
    [row] = [r for r in rows_for(env) if r.label == "acme/fp8"]
    assert row.verdict == "violation_observed_not_flagged"
    assert [(s.k, s.n) for s in row.runs] == [(1, 11), (1, 11)]
    assert exit_code(env) == 1  # private: the local flag


def test_inconsistent_row_with_a_tag_only_flagged_run_is_withheld(tmp_path: Path) -> None:
    env = tag_report(tmp_path, tagged(9030, tags=2), tagged(9031, day=3), named_entry("acme"))
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    assert TAG_ONLY in {s.reason for s in env.payload.withheld}
    assert exit_code(env) == 1
    # With the flagged run corroborated, the inconsistent row publishes.
    env = tag_report(tmp_path, tagged(9032, k=2), tagged(9033, day=3), named_entry("acme"))
    assert [r.verdict for r in rows_for(env) if r.label == "acme/fp8"] == [
        "inconsistent_across_runs"
    ]
    assert exit_code(env) == 1


def test_anonymised_flag_on_think_tags_only_is_never_published(tmp_path: Path) -> None:
    run1 = tagged(9040, tags=2) + tagged(9041, tag="bravo/int4") + tagged(9042, tag="cirrus/x")
    run2 = (
        tagged(9043, day=3, tags=2)
        + tagged(9044, day=3, tag="bravo/int4")
        + tagged(9045, day=3, tag="cirrus/x")
    )
    env = tag_report(tmp_path, run1, run2, "")
    ro_rows = rows_for(env)
    # bravo's and cirrus's rows only (acme keeps its letter from its max_tokens row).
    assert len(ro_rows) == 2 and all(r.anonymised for r in ro_rows)
    assert {r.verdict for r in ro_rows} == {"no_violation_observed"}
    assert ("unnamed endpoint", "evidence below the standard") in {
        (s.label, s.reason) for s in env.payload.withheld if s.check == "reasoning_off"
    }
    assert exit_code(env) == 1
    # Every endpoint flagged on tags only: no aggregate counts a flag either.
    run1 = tagged(9050, tags=2) + tagged(9051, tags=2, tag="bravo/int4")
    run2 = tagged(9052, day=3, tags=2) + tagged(9053, day=3, tags=2, tag="bravo/int4")
    env = tag_report(tmp_path, run1, run2, "")
    assert rows_for(env) == []
    assert all(a.k_flagged == 0 for a in env.payload.aggregates if a.check == "reasoning_off")
    assert exit_code(env) == 1


def test_the_withdrawn_requested_mark_is_an_unknown_basis(tmp_path: Path) -> None:
    from provcheck.envelope import UNKNOWN_CALL_BASIS, check_one_basis

    env = checked(tmp_path, calls(seed=7300))
    call = env.payload.calls[0]
    marked = call.model_copy(update={"attrs": {**call.attrs, "think_tags": "requested"}})
    with pytest.raises(InputError) as info:
        check_one_basis([marked])
    assert str(info.value) == UNKNOWN_CALL_BASIS
    forged = env.model_copy(update={"payload": env.payload.model_copy(update={"calls": [marked]})})
    with pytest.raises(InputError) as info:
        rep([forged, checked(tmp_path, calls(seed=7301, day=3))], policy(tmp_path))
    assert str(info.value) == UNKNOWN_CALL_BASIS
    assert exit_code(env) == 0


# --- every published violation verdict, not only flags ---------------------


def test_one_tag_answer_per_run_is_withheld(tmp_path: Path) -> None:
    # "violation observed, not flagged" in both runs, resting on one prose answer each.
    env = tag_report_any(tmp_path, tagged(9100, tags=1), tagged(9101, day=3, tags=1))
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    assert ("acme/fp8", TAG_ONLY) in {(s.label, s.reason) for s in env.payload.withheld}
    assert "flagged" not in TAG_ONLY and "violation" not in TAG_ONLY
    assert exit_code(env) == 3  # a violation was seen, privately


def test_a_tag_answer_in_one_run_only_is_withheld(tmp_path: Path) -> None:
    # Would be "inconsistent across runs" on the one prose answer.
    env = tag_report_any(tmp_path, tagged(9110, tags=1), tagged(9111, day=3))
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    assert TAG_ONLY in {s.reason for s in env.payload.withheld}
    assert exit_code(env) == 3


def test_share_violations_beside_tag_answers(tmp_path: Path) -> None:
    # One share violation per run alone: published "violation observed, not flagged".
    alone = tag_report_any(tmp_path, tagged(9120, k=1), tagged(9121, day=3, k=1))
    assert [r.verdict for r in rows_for(alone) if r.label == "acme/fp8"] == [
        "violation_observed_not_flagged"
    ]
    assert exit_code(alone) == 3
    # Two share violations plus a tag answer: flagged on the share alone, 2/11.
    corroborated = tag_report_any(
        tmp_path, tagged(9124, k=2, tags=1), tagged(9125, day=3, k=2, tags=1)
    )
    [row] = [r for r in rows_for(corroborated) if r.label == "acme/fp8"]
    assert row.verdict == "flagged" and [(s.k, s.n) for s in row.runs] == [(2, 11), (2, 11)]
    assert exit_code(corroborated) == 1


def test_tag_answers_count_against_the_public_share(tmp_path: Path) -> None:
    # 20 calls per run: one share violation, 11 tag answers: 9 of 20 measurable in public.
    env = tag_report_any(
        tmp_path, tagged(9126, k=1, tags=11, n=20), tagged(9127, day=3, k=1, tags=11, n=20)
    )
    assert [r for r in rows_for(env) if r.label == "acme/fp8"] == []
    assert ("acme/fp8", "most calls unmeasurable") in {
        (s.label, s.reason) for s in env.payload.withheld if s.check == "reasoning_off"
    }
    assert exit_code(env) == 1


def test_the_aggregate_never_counts_tag_answers(tmp_path: Path) -> None:
    # One unnamed endpoint per model, so every row goes to the cross-model aggregate.
    run1 = (
        tagged(9140, k=2, model="m/one")
        + tagged(9141, tag="bravo/int4", model="m/two")
        + tagged(9142, tags=2, tag="cirrus/x", model="m/three")
    )
    run2 = (
        tagged(9143, day=3, k=2, model="m/one")
        + tagged(9144, day=3, tag="bravo/int4", model="m/two")
        + tagged(9145, day=3, tags=2, tag="cirrus/x", model="m/three")
    )
    env = rep([checked(tmp_path, run1), checked(tmp_path, run2)], policy(tmp_path))
    [agg] = [a for a in env.payload.aggregates if a.check == "reasoning_off"]
    assert (agg.n_endpoints, agg.k_flagged, agg.n_models) == (2, 1, 2)  # cirrus withheld
    assert exit_code(env) == 1


def test_anonymised_tag_only_violation_is_never_published(tmp_path: Path) -> None:
    run1 = tagged(9130, tags=1) + tagged(9131, tag="bravo/int4") + tagged(9132, tag="cirrus/x")
    run2 = (
        tagged(9133, day=3, tags=1)
        + tagged(9134, day=3, tag="bravo/int4")
        + tagged(9135, day=3, tag="cirrus/x")
    )
    env = rep([checked(tmp_path, run1), checked(tmp_path, run2)], policy(tmp_path))
    ro_rows = rows_for(env)
    assert len(ro_rows) == 2 and {r.verdict for r in ro_rows} == {"no_violation_observed"}
    assert ("unnamed endpoint", "evidence below the standard") in {
        (s.label, s.reason) for s in env.payload.withheld if s.check == "reasoning_off"
    }
    assert exit_code(env) == 3


def tag_report_any(
    tmp_path: Path, run1: list[CallRecord], run2: list[CallRecord]
) -> ReportEnvelope:
    return rep(
        [checked(tmp_path, run1), checked(tmp_path, run2)], policy(tmp_path, named_entry("acme"))
    )


_BANNED_RENDERED = re.compile(
    r"\bbackends?\b|\bhosts?\b|\bhosted\b|\blawyers?\b|\blegal\s+advice\b", re.IGNORECASE
)


def test_rendered_report_text_has_no_banned_terms(tmp_path: Path) -> None:
    """Headings, legend, rows and limits as rendered, not only the constants."""
    base = run_recs({"acme/fp8": (2, 2), "bravo/int4": (3, 2)})
    other = run_recs({"cirrus/x": (0, 0)}, model="cirrus/m2")
    aggregate = render(rep(plus(tmp_path, base, *other), policy(tmp_path)), "md")
    assert "Unnamed endpoints across models" in aggregate
    legend = render(
        rep(two_runs(tmp_path, {"acme/fp8": (0, 0), "bravo/int4": (0, 0)}), policy(tmp_path)),
        "md",
    )
    assert "Provider A, Provider B:" in legend
    for text in (aggregate, legend):
        assert not _BANNED_RENDERED.findall(text)
    assert _BANNED_RENDERED.search("legal\nadvice") and _BANNED_RENDERED.search("Backend A")
