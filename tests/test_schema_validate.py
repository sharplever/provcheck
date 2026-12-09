from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
from typing import Any, NoReturn

import pytest

from provcheck.checks import classify, schema_validate
from provcheck.checks.schema_validate import compile_schema
from provcheck.core.model import CallClass
from tests.test_model import make_record

D2020 = "https://json-schema.org/draft/2020-12/schema"


@pytest.fixture(autouse=True)
def no_url_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*_args: Any, **_kwargs: Any) -> NoReturn:
        raise AssertionError("a reference was fetched")

    monkeypatch.setattr(urllib.request, "urlopen", _blocked)


def check(schema: dict[str, Any], instance: object, **kw: Any) -> bool | str:
    compiled = compile_schema(schema, **kw)
    if isinstance(compiled, str):
        return compiled
    return compiled(instance)


def test_conforming_and_additional_properties() -> None:
    schema = {"type": "object", "properties": {"a": {}}, "additionalProperties": False}
    assert check(schema, {"a": 1}) is True
    assert check(schema, {"a": 1, "b": 2}) is False


def test_trailing_hash_dialect_accepted() -> None:
    assert check({"$schema": D2020 + "#", "type": "array"}, []) is True


@pytest.mark.parametrize(
    "dialect",
    [
        "https://json-schema.org/draft/2019-09/schema",
        "http://json-schema.org/draft-07/schema#",
        42,
    ],
)
def test_other_dialect_unsupported(dialect: object) -> None:
    assert check({"$schema": dialect, "type": "object"}, {}) == "unsupported dialect"


def test_internal_defs_ref_resolves() -> None:
    schema = {
        "$defs": {"pos": {"type": "integer", "minimum": 1}},
        "type": "object",
        "properties": {"n": {"$ref": "#/$defs/pos"}},
    }
    assert check(schema, {"n": 3}) is True
    assert check(schema, {"n": 0}) is False


def test_embedded_id_ref_resolves() -> None:
    schema = {
        "$id": "https://provcheck.invalid/root.json",
        "$defs": {"item": {"$id": "item.json", "type": "string"}},
        "items": {"$ref": "item.json"},
    }
    assert check(schema, ["x"]) is True
    assert check(schema, [1]) is False


def test_bundled_schema_ref_resolves() -> None:
    bundled = {"https://provcheck.invalid/bundled/name.json": {"type": "string", "maxLength": 3}}
    schema = {"properties": {"n": {"$ref": "https://provcheck.invalid/bundled/name.json"}}}
    assert check(schema, {"n": "abc"}, bundled=bundled) is True
    assert check(schema, {"n": "abcd"}, bundled=bundled) is False


def test_bundled_default_used_by_classify(monkeypatch: pytest.MonkeyPatch) -> None:
    uri = "https://provcheck.invalid/bundled/name.json"
    monkeypatch.setattr(schema_validate, "BUNDLED_SCHEMAS", {uri: {"type": "string"}})
    rec = make_record(
        response_format="json_schema",
        schema_sent={"type": "object", "properties": {"n": {"$ref": uri}}},
        content='{"n": 5}',
    )
    assert classify("structured_output", rec).cls is CallClass.not_honoured


def test_http_ref_never_fetched() -> None:
    schema = {"properties": {"a": {"$ref": "http://example.invalid/a.json"}}}
    assert check(schema, {"a": 1}) == "external reference refused"


def test_http_ref_on_unvisited_branch_still_refused() -> None:
    # The instance never reaches "b", so lazy resolution alone would miss this ref.
    schema = {
        "type": "object",
        "properties": {"b": {"$ref": "https://example.invalid/b.json"}},
    }
    assert check(schema, {}) == "external reference refused"
    schema = {"anyOf": [{"type": "object"}, {"$ref": "https://example.invalid/c.json"}]}
    assert check(schema, {}) == "external reference refused"


def test_file_ref_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "other.json"
    target.write_text('{"type": "string"}', encoding="utf-8")
    real_open = Path.open

    def guarded_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == target:
            raise AssertionError("file reference was read")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    schema = {"properties": {"a": {"$ref": target.as_uri()}}}
    assert check(schema, {"a": "x"}) == "external reference refused"
    schema = {"$id": tmp_path.as_uri() + "/root.json", "items": {"$ref": "other.json"}}
    assert check(schema, ["x"]) == "external reference refused"


def test_ref_inside_const_is_data_not_a_reference() -> None:
    schema = {"const": {"$ref": "http://example.invalid/x"}}
    assert check(schema, {"$ref": "http://example.invalid/x"}) is True


@pytest.mark.parametrize("keyword", ["properties", "patternProperties", "$defs"])
@pytest.mark.parametrize("name", ["default", "const", "enum", "examples"])
def test_ref_under_property_named_like_data_keyword_refused(keyword: str, name: str) -> None:
    schema = {keyword: {name: {"$ref": "http://example.invalid/x.json"}}}
    assert check(schema, {}) == "external reference refused"
    assert check(schema, {name: 1}) == "external reference refused"


def test_self_reference_returns_reason_not_raises() -> None:
    assert check({"$ref": "#"}, {}) == "schema too deep or recursive"


def test_deeply_nested_schema_unmeasurable() -> None:
    schema: dict[str, Any] = {"type": "array"}
    for _ in range(sys.getrecursionlimit() * 2):
        schema = {"items": schema}
    assert check(schema, []) == "schema too deep or recursive"


def test_dangling_internal_pointer_unmeasurable() -> None:
    schema = {"properties": {"a": {"$ref": "#/$defs/missing"}}}
    assert check(schema, {}) == "unresolvable reference"


def test_invalid_schema_unmeasurable() -> None:
    assert check({"type": 5}, {}) == "invalid schema"


def test_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    assert check({"type": "object"}, {}) == "schema validation not installed"


def test_missing_referencing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "referencing", None)
    assert check({"type": "object"}, {}) == "schema validation not installed"


DRAFT7 = "http://json-schema.org/draft-07/schema#"


@pytest.mark.parametrize(
    "schema",
    [
        # An embedded Draft 7 resource: its keywords would be read with 2020-12 meaning.
        {
            "$schema": D2020,
            "$defs": {
                "old": {"$id": "urn:x:old", "$schema": DRAFT7, "items": [{"type": "string"}]}
            },
            "type": "object",
            "properties": {"a": {"$ref": "urn:x:old"}},
        },
        # A $schema on a plain subschema, without an $id.
        {"type": "object", "properties": {"a": {"$schema": DRAFT7, "type": "string"}}},
        {"anyOf": [{"$schema": 7}]},
    ],
)
def test_an_embedded_resource_of_another_dialect_is_unsupported(schema: dict[str, Any]) -> None:
    assert check(schema, {"a": [1]}) == "unsupported dialect"


def test_an_embedded_resource_of_the_same_dialect_is_fine() -> None:
    schema = {
        "$defs": {"s": {"$id": "urn:x:s", "$schema": D2020 + "#", "type": "string"}},
        "properties": {"a": {"$ref": "urn:x:s"}, "$schema": {"type": "string"}},
    }
    assert check(schema, {"a": "x", "$schema": "y"}) is True


def test_a_bundled_schema_of_another_dialect_is_unsupported() -> None:
    bundled = {"urn:x:b": {"$schema": DRAFT7, "type": "string"}}
    assert check({"$ref": "urn:x:b"}, "x", bundled=bundled) == "unsupported dialect"
