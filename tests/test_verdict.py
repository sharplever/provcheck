from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from provcheck.core.model import Verdict
from provcheck.errors import InputError
from provcheck.verdict import cp_upper, miss_range, verdict, verdict_words


def test_cp_upper_reference_values() -> None:
    assert cp_upper(0, 8) == pytest.approx(0.31234, abs=1e-5)
    assert cp_upper(1, 8) == pytest.approx(0.47068, abs=1e-5)


def test_cp_upper_edges() -> None:
    assert cp_upper(0, 0) is None
    assert cp_upper(8, 8) == 1.0


def test_cp_upper_large_n_is_stable() -> None:
    value = cp_upper(0, 100_000)
    assert value is not None
    assert value == pytest.approx(1 - 0.05 ** (1 / 100_000), rel=1e-6)
    value = cp_upper(3, 100_000)
    assert value is not None and 0 < value < 0.001


def test_cp_upper_rejects_bad_input() -> None:
    with pytest.raises(InputError):
        cp_upper(5, 3)
    with pytest.raises(InputError):
        cp_upper(-1, 3)


@pytest.mark.parametrize(
    ("k_not", "n_meas", "k_severe", "expected"),
    [
        (2, 100, 0, Verdict.flagged),
        (1, 100, 1, Verdict.flagged),
        (2, 3, 0, Verdict.flagged),  # flagged precedes n_min
        (1, 3, 1, Verdict.flagged),
        (0, 7, 0, Verdict.insufficient_evidence),
        (1, 7, 0, Verdict.insufficient_evidence),
        (0, 0, 0, Verdict.insufficient_evidence),
        (1, 8, 0, Verdict.violation_observed_not_flagged),
        (0, 8, 0, Verdict.no_violation_observed),
        (0, 100, 0, Verdict.no_violation_observed),
    ],
)
def test_verdict_precedence(k_not: int, n_meas: int, k_severe: int, expected: Verdict) -> None:
    assert verdict(k_not, n_meas, k_severe) == expected


def test_verdict_n_min_parameter() -> None:
    assert verdict(0, 3, 0, n_min=3) == Verdict.no_violation_observed


@pytest.mark.parametrize("args", [(1, 5, 2), (6, 5, 0), (-1, 5, 0), (0, 5, -1)])
def test_verdict_validates(args: tuple[int, int, int]) -> None:
    with pytest.raises(InputError):
        verdict(*args)


def test_miss_range_reference() -> None:
    lo, hi = miss_range(8, 0.25)
    assert (lo, hi) == pytest.approx((0.10011, 0.36708), abs=1e-4)


def test_miss_range_edges() -> None:
    assert miss_range(0, 0.5) == (1.0, 1.0)
    assert miss_range(5, 0.0) == (1.0, 1.0)
    lo, hi = miss_range(5, 1.0)
    assert lo == 0.0 and hi == 0.0


@given(n=st.integers(1, 40), rate=st.floats(0.0, 1.0))
def test_miss_range_matches_enumeration(n: int, rate: float) -> None:
    def miss(severe_all: bool) -> float:
        total = 0.0
        for k in range(n + 1):
            pmf = math.comb(n, k) * rate**k * (1 - rate) ** (n - k)
            k_severe = k if severe_all else 0
            if verdict(k, n, k_severe, n_min=0) != Verdict.flagged:
                total += pmf
        return total

    lo, hi = miss_range(n, rate)
    assert lo == pytest.approx(miss(True), abs=1e-9)
    assert hi == pytest.approx(miss(False), abs=1e-9)
    assert lo <= hi + 1e-12


def test_verdict_words() -> None:
    assert verdict_words(Verdict.insufficient_evidence, 1) == "insufficient evidence (1 observed)"
    assert verdict_words(Verdict.insufficient_evidence, 0) == "insufficient evidence"
    assert verdict_words(Verdict.flagged, 3) == "flagged"


def test_verdict_words_never_clean_or_compliant() -> None:
    for v in Verdict:
        for k in (0, 1, 2):
            text = verdict_words(v, k).lower()
            assert "clean" not in text and "compliant" not in text
