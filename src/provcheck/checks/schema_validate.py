"""Offline JSON Schema validation (Draft 2020-12) for the `schema` extra.

The registry holds only the sent schema and the bundled schemas, with no retriever: a `$ref`
to anything else (a file, a URL) is never fetched. Every `$ref` is resolved eagerly before
validation, so a refused reference on a branch the instance never reaches is still caught.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from referencing._core import Resolver

DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"

NOT_INSTALLED = "schema validation not installed"
UNSUPPORTED_DIALECT = "unsupported dialect"
EXTERNAL_REFUSED = "external reference refused"
UNRESOLVABLE = "unresolvable reference"
INVALID_SCHEMA = "invalid schema"
TOO_DEEP = "schema too deep or recursive"

# URI -> schema shipped with provcheck. None are bundled yet; the envelope schemas join later.
BUNDLED_SCHEMAS: Mapping[str, Mapping[str, Any]] = {}

# Keywords whose values are instance data, not subschemas: a "$ref" inside them is not a ref.
_DATA_KEYWORDS = frozenset({"const", "enum", "default", "examples"})
# Keywords whose values map names to subschemas: every value is a schema, whatever its name.
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)

# Nesting past this is "too deep", for a schema and for an answer alike. A fixed number, so the
# verdict does not depend on the Python version, the build or the stack size.
MAX_DEPTH = 500

# True/False for conforming or not; a string is the reason the call is unmeasurable.
Validate = Callable[[object], bool | str]


def _dialect_ok(schema: Mapping[str, Any]) -> bool:
    if "$schema" not in schema:
        return True
    declared = schema["$schema"]
    return isinstance(declared, str) and declared.rstrip("#") == DRAFT_2020_12


def _dialects_ok(node: object, depth: int = 0) -> bool:
    """Every `$schema` in the schema, the root's and any embedded resource's or subschema's,
    is Draft 2020-12: a part read with another dialect's meaning could pass what it should
    not. Values of data keywords are instance data and are skipped; so are the names under
    `properties` and the like (a property may be called "$schema")."""
    if depth > MAX_DEPTH:
        raise RecursionError
    if isinstance(node, list):
        return all(_dialects_ok(item, depth + 1) for item in node)
    if not isinstance(node, Mapping):
        return True
    if not _dialect_ok(node):
        return False
    for key, value in node.items():
        if key in _DATA_KEYWORDS:
            continue
        if key in _SCHEMA_MAP_KEYWORDS and isinstance(value, Mapping):
            if not all(_dialects_ok(sub, depth + 1) for sub in value.values()):
                return False
        elif not _dialects_ok(value, depth + 1):
            return False
    return True


def compile_schema(
    schema: Mapping[str, Any], *, bundled: Mapping[str, Mapping[str, Any]] | None = None
) -> Validate | str:
    """A validator for `schema`, or the reason the call is unmeasurable."""
    try:
        import jsonschema  # type: ignore[import-untyped]  # no stubs; optional extra
        import referencing
        import referencing.exceptions
        import referencing.jsonschema
    except ImportError:
        return NOT_INSTALLED
    try:
        resources = [schema, *(BUNDLED_SCHEMAS if bundled is None else bundled).values()]
        if not all(_dialects_ok(resource) for resource in resources):
            return UNSUPPORTED_DIALECT
        return _compile(schema, bundled, jsonschema, referencing)
    except RecursionError:
        return TOO_DEEP


def _compile(
    schema: Mapping[str, Any],
    bundled: Mapping[str, Mapping[str, Any]] | None,
    jsonschema: Any,
    referencing: Any,
) -> Validate | str:
    validator_cls = jsonschema.Draft202012Validator
    try:
        validator_cls.check_schema(schema)
    except jsonschema.exceptions.SchemaError:
        return INVALID_SCHEMA

    spec = referencing.jsonschema.DRAFT202012
    registry: referencing.Registry[Any] = referencing.Registry()
    for uri, contents in (BUNDLED_SCHEMAS if bundled is None else bundled).items():
        registry = registry.with_resource(
            uri, referencing.Resource.from_contents(contents, default_specification=spec)
        )
    root = referencing.Resource.from_contents(schema, default_specification=spec)
    registry = registry.with_resource(root.id() or "", root).crawl()

    def walk(node: object, resolver: Resolver[Any], is_root: bool) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, resolver, False)
            return
        if not isinstance(node, Mapping):
            return
        if not is_root and isinstance(node.get("$id"), str):
            resolver = resolver.in_subresource(
                referencing.Resource.from_contents(node, default_specification=spec)
            )
        for keyword in ("$ref", "$dynamicRef"):
            ref = node.get(keyword)
            if isinstance(ref, str):
                resolver.lookup(ref)
        for key, value in node.items():
            if key in _DATA_KEYWORDS:
                continue
            if key in _SCHEMA_MAP_KEYWORDS and isinstance(value, Mapping):
                for subschema in value.values():
                    walk(subschema, resolver, False)
            else:
                walk(value, resolver, False)

    try:
        walk(schema, registry.resolver_with_root(root), True)
    except (referencing.exceptions.PointerToNowhere, referencing.exceptions.NoSuchAnchor):
        return UNRESOLVABLE
    except referencing.exceptions.Unresolvable:
        # The URI is neither the sent schema nor a bundled one; with no retriever it is
        # never fetched.
        return EXTERNAL_REFUSED

    validator = validator_cls(schema, registry=registry)

    def validate(instance: object) -> bool | str:
        try:
            return bool(validator.is_valid(instance))
        except RecursionError:
            return TOO_DEEP

    return validate
