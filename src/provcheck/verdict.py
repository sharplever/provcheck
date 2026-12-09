"""Verdicts, exact intervals and the miss probability of the flagging rule."""

from __future__ import annotations

import math

from provcheck.core.model import Verdict
from provcheck.errors import InputError

N_MIN = 8
CONFIDENCE = 0.95
FLAG_AT_K_NOT = 2
FLAG_AT_K_SEVERE = 1
# Unmeasurable calls are where violators land (an ambiguous think tag is
# one), so a key judged on a minority of its applicable calls is not judged at all.
MIN_MEASURABLE_SHARE = 0.5
MOSTLY_UNMEASURABLE = "most calls unmeasurable"


def mostly_unmeasurable(n_measurable: int, n_applicable: int) -> bool:
    """Fewer than half of the applicable calls measurable (exactly half is enough). A key
    where the check applied to no call is not "mostly unmeasurable": it takes no part. One
    rule for `check`, `select`, `report` and watch windows."""
    return n_applicable > 0 and n_measurable < MIN_MEASURABLE_SHARE * n_applicable


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space (no scipy)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        log_pmf = (
            log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        )
        total += math.exp(log_pmf)
    return min(total, 1.0)


def cp_upper(k: int, n: int, conf: float = CONFIDENCE) -> float | None:
    """One-sided exact (Clopper-Pearson) upper bound on a rate; None when n = 0."""
    if n < 0 or k < 0 or k > n:
        raise InputError("cp_upper needs 0 <= k <= n")
    if n == 0:
        return None
    if k == n:
        return 1.0
    alpha = 1.0 - conf
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def verdict(k_not: int, n_meas: int, k_severe: int, n_min: int = N_MIN) -> Verdict:
    """Classify one key's evidence; precedence is flagged, insufficient, observed, none."""
    if not 0 <= k_severe <= k_not <= n_meas:
        raise InputError("verdict needs 0 <= k_severe <= k_not <= n_meas")
    if k_not >= FLAG_AT_K_NOT or k_severe >= FLAG_AT_K_SEVERE:
        return Verdict.flagged
    if n_meas < n_min:
        return Verdict.insufficient_evidence
    if k_not == 1:
        return Verdict.violation_observed_not_flagged
    return Verdict.no_violation_observed


def miss_range(n: int, rate: float) -> tuple[float, float]:
    """Probability the rule does not flag at a true violation rate, over n calls.

    Returns (all violations severe, no violation severe): the two extremes of the
    miss probability, since a miss is any outcome other than `flagged`.
    """
    q = 1.0 - rate
    none_violating = q**n
    if n == 0:
        return (1.0, 1.0)
    at_most_one = none_violating + n * rate * q ** (n - 1)
    return (none_violating, at_most_one)


def verdict_words(verdict_: Verdict, k_not: int) -> str:
    """Plain-text wording for a verdict; never claims a key is fine."""
    if verdict_ is Verdict.insufficient_evidence:
        return "insufficient evidence (1 observed)" if k_not == 1 else "insufficient evidence"
    if verdict_ is Verdict.violation_observed_not_flagged:
        return "violation observed, not flagged"
    if verdict_ is Verdict.no_violation_observed:
        return "no violation observed"
    return "flagged"
