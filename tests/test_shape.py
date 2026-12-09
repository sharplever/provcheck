from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from provcheck.core.model import ReasoningSetting
from provcheck.core.shape import (
    SHAPE_ENCODING_VERSION,
    Shape,
    canonical,
    max_tokens_bucket,
    shape_hash,
    shape_of,
)
from tests.test_model import make_record

VECTORS = json.loads((Path(__file__).parent / "vectors" / "shapes-v1.json").read_text("utf-8"))


@pytest.mark.parametrize(
    ("n", "bucket"),
    [
        (1, "le256"),
        (256, "le256"),
        (257, "le1024"),
        (1024, "le1024"),
        (1025, "le4096"),
        (4096, "le4096"),
        (4097, "gt4096"),
        (None, "unknown"),
    ],
)
def test_bucket_boundaries(n: int | None, bucket: str) -> None:
    assert max_tokens_bucket(n) == bucket


@pytest.mark.parametrize(
    ("max_tokens", "expected", "cls"),
    [
        (400, None, "short"),
        (401, None, "long"),
        (None, None, "unknown"),
        (50, "long", "long"),
        (9000, "short", "short"),
        (None, "short", "short"),
    ],
)
def test_length_class_from_request(max_tokens: int | None, expected: Any, cls: str) -> None:
    rec = make_record(max_tokens=max_tokens, expected_length=expected)
    assert shape_of(rec).length_class == cls


def test_same_request_different_answers_same_hash() -> None:
    req: dict[str, Any] = dict(
        max_tokens=2048,
        response_format="none",
        reasoning=ReasoningSetting(enabled=False, encoding="effort:none"),
        streaming=False,
        tools=False,
    )
    violating = make_record(completion_tokens=2000, reasoning_tokens=1800, **req)
    honoured = make_record(completion_tokens=300, reasoning_tokens=0, **req)
    assert shape_hash(shape_of(violating)) == shape_hash(shape_of(honoured))


def test_recorded_attributes_do_not_change_hash() -> None:
    a = make_record(max_tokens=500, temperature=0.0, prompt_tokens=10, stop=("x",))
    b = make_record(max_tokens=900, temperature=1.3, prompt_tokens=9999, stop=None, seed=7)
    assert shape_hash(shape_of(a)) == shape_hash(shape_of(b))


def test_request_fields_change_hash() -> None:
    base = shape_hash(shape_of(make_record()))
    for over in (
        dict(response_format="json_mode"),
        dict(max_tokens=100),
        dict(reasoning=ReasoningSetting(enabled=True, encoding=None)),
        dict(reasoning=ReasoningSetting(enabled=None, encoding="effort:low")),
        dict(reasoning=ReasoningSetting(enabled=None, encoding="other:0123456789ab")),
        dict(streaming=True),
        dict(tools=False),
        dict(expected_length="long"),
    ):
        assert shape_hash(shape_of(make_record(**over))) != base


@pytest.mark.parametrize("vec", VECTORS, ids=lambda v: v["name"])
def test_vectors(vec: dict[str, Any]) -> None:
    shape = Shape(**vec["shape"])
    assert canonical(shape) == vec["canonical"]
    assert shape_hash(shape) == vec["hash"]


def test_version_and_prefix() -> None:
    assert SHAPE_ENCODING_VERSION == 1
    assert canonical(shape_of(make_record())).startswith('{"v":1,')


shapes = st.builds(
    Shape,
    response_format=st.sampled_from([None, "none", "json_mode", "json_schema"]),
    max_tokens_bucket=st.sampled_from(["le256", "le1024", "le4096", "gt4096", "unknown"]),
    length_class=st.sampled_from(["short", "long", "unknown"]),
    reasoning_enabled=st.sampled_from([None, True, False]),
    reasoning_encoding=st.none() | st.text().filter(lambda s: not any(c in s for c in "|=\n\r")),
    streaming=st.sampled_from([None, True, False]),
    tools=st.sampled_from([None, True, False]),
)


@given(shapes)
def test_canonical_parses_back(shape: Shape) -> None:
    parsed = json.loads(canonical(shape))
    assert parsed.pop("v") == 1
    assert Shape(**parsed) == shape


@given(shapes, shapes)
def test_canonical_injective(a: Shape, b: Shape) -> None:
    assert (canonical(a) == canonical(b)) == (a == b)
