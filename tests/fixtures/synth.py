"""Synthetic call logs with a planted reasoning-off violation rate (invented providers only)."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from typing import Any

from provcheck.core.model import CallRecord, ReasoningSetting

_BASE_TIME = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)

# Per-call token counts: honoured 0/100 reasoning, non-severe 40/100, severe 60/100.
_HONOURED = (100, 0)
_NON_SEVERE = (100, 40)
_SEVERE = (100, 60)


def make_calls(
    n: int,
    *,
    rate: float,
    severe_share: float,
    seed: int,
    endpoint: str = "acme/fp8",
    **request: Any,
) -> list[CallRecord]:
    """`n` reasoning-off calls; each violates independently with probability `rate`, and a
    violating call is severe with probability `severe_share`. `request` overrides any field."""
    rng = random.Random(seed)  # noqa: S311 - synthetic test data, not security
    calls = []
    for i in range(n):
        counts = _HONOURED
        if rng.random() < rate:
            counts = _SEVERE if rng.random() < severe_share else _NON_SEVERE
        base: dict[str, Any] = dict(
            call_id=f"s{seed}-{i}",
            call_id_synthesised=False,
            collected_at=_BASE_TIME + timedelta(minutes=i),
            model="acme/m1",
            endpoint=endpoint,
            provider=endpoint.split("/", 1)[0],
            endpoint_confirmed=None,
            response_format="none",
            schema_sent=None,
            max_tokens=1000,
            expected_length=None,
            reasoning=ReasoningSetting(enabled=False, encoding="enabled:false"),
            reasoning_mandatory=None,
            literal_think_tags_requested=None,
            streaming=False,
            tools=False,
            stop=None,
            status="ok",
            error_source=None,
            completion_tokens=counts[0],
            reasoning_tokens=counts[1],
            prompt_tokens=20,
            content="Paris.",
            reasoning_text_present=None,
            finish_reason="stop",
            supported_parameters=None,
            latency_ms=500,
            temperature=None,
            seed=None,
            system_prompt=None,
            arm=None,
            source="unknown",
        )
        base.update(request)
        calls.append(CallRecord(**base))
    return calls
