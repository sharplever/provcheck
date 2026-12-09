"""The HTTP seam: no test here touches the network (`httpx.MockTransport` or the guard)."""

from __future__ import annotations

import ast
import gzip
import logging
import traceback
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from provcheck import cli
from provcheck.errors import RefusedError
from provcheck.net import verify
from provcheck.net.attribution import ATTRIBUTION_HEADERS, headers_for
from provcheck.net.http import (
    MAX_BODY_BYTES,
    OPENROUTER_BASE,
    HttpResponse,
    HttpxTransport,
    TransportFailure,
    dumps_json,
)
from provcheck.net.redact import api_key_from_env, error_summary
from tests.fixtures.http import FakeTransport

KEY = "sk-fake-CANARY-KEY-0000"
BASE = "https://api.example.test/v1"
ROOT = Path(__file__).resolve().parent.parent / "src" / "provcheck"


def make(
    handler: Any, *, follow: bool = False, **kw: Any
) -> tuple[HttpxTransport, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)  # type: ignore[no-any-return]

    client = httpx.Client(transport=httpx.MockTransport(wrapped), follow_redirects=follow)
    return HttpxTransport(api_key=KEY, base_url=BASE, client=client, **kw), seen


def ok(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"a": 1})


def test_real_transport_blocked_by_guard() -> None:
    transport = HttpxTransport(api_key=KEY)  # builds its own client: the guard must stop it
    try:
        with pytest.raises(RuntimeError, match="network disabled"):
            transport.get("/models")
    finally:
        transport.close()


def test_bearer_goes_only_to_the_origin() -> None:
    t, seen = make(ok)
    t.get("/models/acme/m1/endpoints")
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert str(seen[0].url) == f"{BASE}/models/acme/m1/endpoints"
    for foreign in ("https://evil.example/x", "//evil.example/x", "evil/x", "/a/../b"):
        with pytest.raises(ValueError):
            t.get(foreign)
    assert len(seen) == 1


def test_path_segments_are_percent_encoded() -> None:
    t, seen = make(ok)
    t.get("/models/a b/x?y#z/endpoints", params={"id": "gen-1&x=2"})
    assert seen[0].url.raw_path == b"/v1/models/a%20b/x%3Fy%23z/endpoints?id=gen-1%26x%3D2"


def test_non_ascii_key_fails_at_construction_without_echo() -> None:
    for bad in ("sk-\u00e9-SECRET", "sk-\u4e2d-SECRET"):
        with pytest.raises(ValueError) as info:
            HttpxTransport(api_key=bad, base_url=BASE)
        assert "SECRET" not in str(info.value) and "SECRET" not in repr(info.value.args)
        assert info.value.__context__ is None


def test_base_url_is_validated() -> None:
    for bad in ("ftp://x", "https://user:pw" + "@x.test/v1", "https://x.test/v1?q=1", "nonsense"):
        with pytest.raises(ValueError):
            HttpxTransport(api_key=KEY, base_url=bad)
    for bad_key in ("", " padded-secret", "split-secret\nx"):
        with pytest.raises(ValueError) as info:
            HttpxTransport(api_key=bad_key)
        assert "secret" not in str(info.value)


def test_post_headers_and_body() -> None:
    t, seen = make(ok)
    t.post(
        "/chat/completions",
        {"max_price": {"prompt": Decimal("0.0000010")}},
        headers=headers_for(True),
    )
    request = seen[0]
    assert request.content == b'{"max_price":{"prompt":0.0000010}}'
    assert request.headers["content-type"] == "application/json"
    assert request.headers["http-referer"] == ATTRIBUTION_HEADERS["HTTP-Referer"]
    with pytest.raises(ValueError):
        t.post("/x", {}, headers={"authorization": "Bearer other"})


def test_default_user_agent_and_attribution_only_when_on() -> None:
    t, seen = make(ok)
    t.post("/c", {}, headers=headers_for(False))
    t.post("/c", {}, headers=headers_for(True))
    assert seen[0].headers["user-agent"].startswith("python-httpx/")
    assert "http-referer" not in seen[0].headers and "x-openrouter-title" not in seen[0].headers
    assert seen[1].headers["x-openrouter-title"] == "provcheck"
    assert headers_for(False) == {}
    assert headers_for(True) is not ATTRIBUTION_HEADERS


def test_decimal_is_a_json_number_never_through_float() -> None:
    assert dumps_json({"a": [Decimal("0.1"), Decimal("1E+2"), Decimal("-0.000000123")]}) == (
        '{"a":[0.1,100,-0.000000123]}'
    )
    huge = Decimal("12345678901234567890.123456789012345678")
    assert dumps_json(huge) == "12345678901234567890.123456789012345678"
    assert dumps_json({"s": "é", "n": None, "t": True, "i": 3, "f": 1.5}) == (
        '{"s":"\\u00e9","n":null,"t":true,"i":3,"f":1.5}'
    )
    for bad in (Decimal("NaN"), Decimal("Infinity"), float("nan")):
        with pytest.raises(ValueError):
            dumps_json(bad)


def test_no_retry_on_500() -> None:
    t, seen = make(lambda _: httpx.Response(500, json={"error": {"code": 500}}))
    resp = t.get("/models")
    assert resp.status == 500 and len(seen) == 1


def test_redirect_is_a_failure() -> None:
    t, seen = make(lambda _: httpx.Response(302, headers={"location": "https://evil.example/"}))
    with pytest.raises(TransportFailure) as info:
        t.get("/models")
    assert info.value.kind == "redirect" and len(seen) == 1


def test_oversize_body_refused_declared_and_streamed() -> None:
    t, _ = make(lambda _: httpx.Response(200, headers={"content-length": str(MAX_BODY_BYTES + 1)}))
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "oversize"

    def chunks() -> Iterator[bytes]:
        for _ in range(9):
            yield b" " * (1024 * 1024)

    t, _ = make(lambda _: httpx.Response(200, content=chunks()))
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "oversize"


def test_compressed_bodies_are_never_decoded() -> None:
    """The cap counts raw bytes and no decoder runs, so a gzip bomb cannot inflate."""
    bomb = gzip.compress(b" " * (MAX_BODY_BYTES * 4))
    assert len(bomb) < 100_000
    consumed: list[int] = []

    def stream() -> Iterator[bytes]:
        consumed.append(1)
        yield bomb

    t, seen = make(
        lambda _: httpx.Response(200, content=stream(), headers={"content-encoding": "gzip"})
    )
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "protocol"
    assert consumed == []  # refused before a single body byte was read
    assert seen[0].headers["accept-encoding"] == "identity"


def test_undecodable_body_is_a_transport_failure() -> None:
    t, _ = make(
        lambda _: httpx.Response(200, content=b"notgzip", headers={"content-encoding": "gzip"})
    )
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "protocol"


def test_any_request_error_is_a_transport_failure() -> None:
    for exc in (httpx.DecodingError("x"), httpx.UnsupportedProtocol("x"), httpx.RequestError("x")):

        def handler(_: httpx.Request, exc: Exception = exc) -> httpx.Response:
            raise exc

        t, _ = make(handler)
        with pytest.raises(TransportFailure) as info:
            t.get("/m")
        assert info.value.kind == "protocol"


def test_failure_hides_the_request_and_its_key() -> None:
    for exc_type in (httpx.ReadTimeout, httpx.ConnectError, httpx.DecodingError):

        def handler(request: httpx.Request, exc_type: Any = exc_type) -> httpx.Response:
            raise exc_type("boom", request=request)

        t, _ = make(handler)
        with pytest.raises(TransportFailure) as info:
            t.get("/m")
        err = info.value
        assert err.__context__ is None and err.__cause__ is None
        text = "".join(traceback.format_exception(err))
        assert KEY not in text and "Bearer" not in text


def test_injected_client_cannot_follow_redirects() -> None:
    t, seen = make(
        lambda _: httpx.Response(302, headers={"location": "https://evil.example/"}), follow=True
    )
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "redirect" and len(seen) == 1


def test_truncated_bodies_refused() -> None:
    def broken() -> Iterator[bytes]:
        yield b'{"a":'
        raise httpx.RemoteProtocolError("peer closed connection")

    t, _ = make(lambda _: httpx.Response(200, content=broken()))
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "protocol"
    t, _ = make(lambda _: httpx.Response(200, content=b'{"a":', headers={"content-length": "50"}))
    with pytest.raises(TransportFailure) as info:
        t.get("/m")
    assert info.value.kind == "protocol"


def test_failure_kinds() -> None:
    def boom(exc: Exception) -> Any:
        def handler(_: httpx.Request) -> httpx.Response:
            raise exc

        return handler

    cases = [
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "connect"),
        (httpx.ReadError("reset"), "protocol"),
    ]
    for exc, kind in cases:
        t, _ = make(boom(exc))
        with pytest.raises(TransportFailure) as info:
            t.get("/m")
        assert info.value.kind == kind


def test_body_decoding() -> None:
    t, _ = make(lambda _: httpx.Response(200, content=b'{"p": 0.1, "q": 3, "r": 1e-7}'))
    body = t.get("/m").body
    assert body == {"p": Decimal("0.1"), "q": 3, "r": Decimal("1E-7")}
    assert isinstance(body["p"], Decimal) and isinstance(body["q"], int)
    for raw in (b"", b"<html>", b"\xff\xfe", b'{"a": NaN}', b"[" * 100_000):
        t, _ = make(lambda _, raw=raw: httpx.Response(200, content=raw))  # type: ignore[misc]
        assert t.get("/m").body is None


def test_owned_client_options_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9")
    made: list[httpx.Client] = []
    real = httpx.Client
    kwargs: dict[str, Any] = {}

    def spy(**kw: Any) -> httpx.Client:
        kwargs.update(kw)
        made.append(real(**kw))
        return made[-1]

    monkeypatch.setattr(httpx, "Client", spy)
    t = HttpxTransport(api_key=KEY)
    assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
    assert isinstance(kwargs["transport"], httpx.HTTPTransport)
    assert made[0].trust_env is False
    assert not made[0].is_closed
    t.close()
    assert made[0].is_closed


def test_injected_client_is_not_closed() -> None:
    client = httpx.Client(transport=httpx.MockTransport(ok))
    HttpxTransport(api_key=KEY, base_url=BASE, client=client).close()
    assert not client.is_closed
    client.close()


def test_default_base_is_the_documented_one() -> None:
    assert OPENROUTER_BASE == "https://openrouter.ai/api/v1"


def test_api_key_from_env() -> None:
    assert api_key_from_env({"OPENROUTER_API_KEY": f" {KEY} "}) == KEY
    for env in ({}, {"OPENROUTER_API_KEY": "  "}):
        with pytest.raises(RefusedError, match="OPENROUTER_API_KEY is not set"):
            api_key_from_env(env)


def test_error_summary() -> None:
    assert error_summary(HttpResponse(429, {"error": {"code": 429, "message": "x"}})) == (
        "HTTP 429 (code 429)"
    )
    for body in (
        None,
        [],
        {"error": "oops"},
        {"error": {"code": "429"}},
        {"error": {"code": True}},
        {"error": {"code": Decimal("1.5")}},
        {"error": {}},
    ):
        assert error_summary(HttpResponse(500, body)) == "HTTP 500"


def test_canaries_never_leak(capsys: pytest.CaptureFixture[str]) -> None:
    body = {"error": {"code": 402, "message": "user_CANARY-USER CANARY-PROMPT"}}
    resp = HttpResponse(402, body)
    t, _ = make(lambda _: httpx.Response(402, json=body))
    got = t.get("/m")
    failure = TransportFailure("connect")
    shown = [repr(t), repr(resp), repr(got), error_summary(got), str(failure), repr(failure)]
    for text in shown:
        for canary in (KEY, "CANARY-KEY", "user_CANARY", "CANARY-PROMPT"):
            assert canary not in text
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_http_loggers_are_quiet_after_cli_main(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("httpx", "httpcore"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.DEBUG)
    assert cli.main(["--version"]) == 0
    for name in ("httpx", "httpcore"):
        assert logging.getLogger(name).level == logging.WARNING


def test_fake_transport() -> None:
    ok_resp = HttpResponse(200, {"a": 1})
    fake = FakeTransport({("GET", "/m"): [ok_resp, TransportFailure("timeout")]})
    assert fake.get("/m", params={"k": "v"}) is ok_resp
    with pytest.raises(TransportFailure):
        fake.get("/m")
    with pytest.raises(AssertionError, match="unscripted"):
        fake.get("/m")
    with pytest.raises(AssertionError, match="unscripted"):
        fake.post("/other", {"b": 1}, headers={"h": "v"})
    assert [(s.method, s.path) for s in fake.sent] == [("GET", "/m")] * 3 + [("POST", "/other")]
    assert fake.sent[0].params == {"k": "v"} and fake.sent[3].body == {"b": 1}
    fake.close()
    assert fake.closed


# --- the VERIFY table -------------------------------------------------------------------

FACT_FIELDS = (
    "tag",
    "provider_name",
    "quantization",
    "service_tier",
    "supported_parameters",
    "status",
    "context_length",
    "max_prompt_tokens",
    "max_completion_tokens",
    "pricing",
    "prompt",
    "completion",
    "request",
    "internal_reasoning",
    "discount",
    "overrides",
    "uptime_last_30m",
    "architecture",
    "tokenizer",
    "usage",
    "cost",
    "completion_tokens_details",
    "reasoning_tokens",
    "id",
    "model",
    "is_byok",
    "total_cost",
    "provider_responses",
    "endpoint_id",
    "routed_service_tier",
    "native_tokens_prompt",
    "native_tokens_completion",
    "data",
    "endpoints",
    "error",
    "code",
)


def test_verify_table_covers_the_facts() -> None:
    ids = {row.id for row in verify.VERIFY}
    assert {f"V{n}" for n in range(1, 18)} <= ids
    assert {"path.endpoints", "path.generation", "path.chat", "query.id"} <= ids
    assert len(ids) == len(verify.VERIFY)
    names = {name for row in verify.VERIFY for name in row.names}
    assert set(FACT_FIELDS) <= names
    assert {"path.base"} <= ids
    assert all(row.what and row.default for row in verify.VERIFY)


def test_every_verify_row_is_marked() -> None:
    text = (ROOT / "net" / "verify.py").read_text()
    assert text.count("\n    _v(") == len(verify.VERIFY)
    # one marker per row, and none anywhere else in net/ without a row
    markers = sum(p.read_text().count("# VERIFY:") for p in (ROOT / "net").glob("*.py"))
    assert markers == len(verify.VERIFY)


def _violations(source: str, owned: set[str]) -> list[tuple[int, str]]:
    """String literals (not docstrings) that equal a name owned by a VERIFY row."""
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return sorted(
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in owned
        and id(node) not in docstrings
    )


def test_field_names_come_from_verify_table() -> None:
    """Rule: outside `net/verify.py`, no non-docstring string literal in `net/`, `catalogue.py`,
    `probe/` or `watch/` equals a path, query field, catalogue field or response field named by
    a VERIFY row, including the constant parts of f-strings. Comply by importing the constant
    from `provcheck.net.verify`. Generic names such as `status` and `model` are owned too: the
    scanned modules import them from `verify.py` as well, and there is no allowlist. Paths that
    do not exist yet are skipped; `catalogue` may be a module or a package."""
    owned = {name for row in verify.VERIFY for name in row.names}
    scan: list[Path] = []
    for rel in ("net", "catalogue.py", "catalogue", "probe", "watch"):
        target = ROOT / rel
        if target.is_dir():
            scan += sorted(target.rglob("*.py"))
        elif target.is_file():
            scan.append(target)
    assert any(p.name == "http.py" for p in scan)
    offenders = [
        f"{p.relative_to(ROOT)}:{line}: {value!r}"
        for p in scan
        if p.name != "verify.py" or p.parent.name != "net"
        for line, value in _violations(p.read_text(), owned)
    ]
    assert offenders == []


def test_field_name_rule_detects_a_literal() -> None:
    owned = {"tag", "/generation"}
    assert _violations('"""doc tag"""\nx = d["tag"]\ny = "/generation"\nz = "other"\n', owned) == [
        (2, "tag"),
        (3, "/generation"),
    ]


def test_field_name_rule_sees_fstring_parts() -> None:
    assert _violations(
        'x = f"/generation?id={g}"\ny = f"{a}tag"\n', {"tag", "/generation?id="}
    ) == [
        (1, "/generation?id="),
        (2, "tag"),
    ]


# --- a response that echoes the key, cookies, TLS settings, duplicate members, logging --------


def _echoing(status: int, raw: bytes) -> HttpxTransport:
    t, _ = make(lambda _: httpx.Response(status, content=raw))
    return t


@pytest.mark.parametrize("status", [200, 402, 500])
@pytest.mark.parametrize(
    "raw",
    [
        b'{"data": {"quantization": "' + KEY.encode() + b'"}}',
        b'{"note": "before ' + KEY.encode() + b' after"}',
        b'{"esc": "\\u0073k-fake-CANARY-KEY-0000"}',
        b'{"data": {"' + KEY.encode() + b'": 1}}',
        b'[[{"deep": ["x", "' + KEY.encode() + b'"]}]]',
    ],
)
def test_a_body_that_echoes_the_key_is_refused(status: int, raw: bytes) -> None:
    with pytest.raises(TransportFailure) as info:
        _echoing(status, raw).get("/m")
    assert info.value.kind == "protocol"
    assert KEY not in repr(info.value) and KEY not in str(info.value)


def test_a_body_without_the_key_is_returned() -> None:
    raw = b'{"data": {"quantization": "sk-fake-CANARY-KEY-000", "k": "CANARY-KEY-0000"}}'
    assert _echoing(200, raw).get("/m").body == {
        "data": {"quantization": "sk-fake-CANARY-KEY-000", "k": "CANARY-KEY-0000"}
    }


def _echo_catalogue(_: httpx.Request) -> httpx.Response:
    endpoint = {
        "tag": "acme/fp8",
        "provider_name": "acme",
        "service_tier": None,
        "quantization": KEY,
        "max_completion_tokens": 1000,
        "pricing": {"prompt": "0.000001", "completion": "0.000004"},
        "supported_parameters": ["max_tokens"],
    }
    data = {"id": "labx/alpha-70b", "architecture": {"tokenizer": "Other"}}
    return httpx.Response(200, json={"data": {**data, "endpoints": [endpoint]}})


@pytest.fixture
def echo_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI over a real `HttpxTransport` whose catalogue reply carries the key."""
    from provcheck import api

    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    client = httpx.Client(transport=httpx.MockTransport(_echo_catalogue))

    def build(*, api_key: str) -> HttpxTransport:
        return HttpxTransport(api_key=api_key, base_url=OPENROUTER_BASE, client=client)

    monkeypatch.setattr(api, "HttpxTransport", build)


@pytest.mark.usefixtures("echo_cli")
@pytest.mark.parametrize("as_json", [False, True])
def test_an_echoed_key_reaches_no_output_of_probe(
    as_json: bool, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    out_file = tmp_path / "probe.json"
    argv = ["probe", "labx/alpha-70b", "--dry-run"] + (["--json", str(out_file)] if as_json else [])
    assert cli.main(argv) == 2
    out, err = capsys.readouterr()
    assert "the catalogue request failed: protocol" in err
    assert KEY not in out + err and "CANARY-KEY" not in out + err
    assert not out_file.exists()


@pytest.mark.usefixtures("echo_cli")
def test_an_echoed_key_reaches_no_watch_state(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    state = tmp_path / "state"
    out_file = tmp_path / "watch.json"
    argv = ["watch", "labx/alpha-70b", "--state", str(state), "--json", str(out_file)]
    assert cli.main(argv) == 2
    out, err = capsys.readouterr()
    assert KEY not in out + err
    written = [
        p.read_text(encoding="utf-8", errors="replace") for p in tmp_path.rglob("*") if p.is_file()
    ]
    assert all(KEY not in text and "CANARY-KEY" not in text for text in written)
    assert not (state / "watch-state.json").exists()


def test_cookies_are_never_stored_or_replayed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"a": 1}, headers={"Set-Cookie": "session=CANARY-COOKIE; Path=/"}
        )

    t, seen = make(handler)
    t.get("/m")
    t.get("/m")
    assert all("cookie" not in r.headers for r in seen)


def test_the_owned_client_keeps_no_cookie(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[httpx.Client] = []
    real = httpx.Client

    def spy(**kw: Any) -> httpx.Client:
        made.append(real(**kw))
        return made[-1]

    monkeypatch.setattr(httpx, "Client", spy)
    t = HttpxTransport(api_key=KEY)
    try:
        jar = made[0].cookies
        response = httpx.Response(
            200,
            headers={"Set-Cookie": "session=CANARY-COOKIE; Path=/"},
            request=httpx.Request("GET", OPENROUTER_BASE + "/m"),
        )
        jar.extract_cookies(response)
        assert len(jar) == 0
    finally:
        t.close()


def test_tls_environment_settings_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/provcheck-ca.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/nonexistent/provcheck-ca")
    HttpxTransport(api_key=KEY).close()  # trust_env=True would read the file and fail


@pytest.mark.parametrize(
    "raw",
    [
        b'{"data": {"total_cost": 0.5, "total_cost": 0}}',
        b'{"data": {"is_byok": true, "is_byok": false}}',
        b'[{"a": 1, "a": 1}]',
        b'{"p": 1e99999999999999999999}',
        b'{"p": 1e-99999999999999999999}',
    ],
)
def test_duplicate_members_and_unrepresentable_numbers_are_malformed(raw: bytes) -> None:
    assert _echoing(200, raw).get("/m").body is None


def _mock_pool_transport(raw_response: bytes) -> HttpxTransport:
    """An owned transport whose connection pool reads `raw_response` from a mock socket: the
    real httpcore code path, logging included, with no network."""
    import httpcore

    t = HttpxTransport(api_key=KEY, base_url="http://api.example.test/v1")
    pool = httpcore.ConnectionPool(network_backend=httpcore.MockBackend([raw_response]))
    t._client._transport._pool = pool  # type: ignore[attr-defined]
    return t


def test_library_use_logs_no_url_or_header(caplog: pytest.LogCaptureFixture) -> None:
    raw = (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        b'X-Echo: CANARY-HEADER\r\nContent-Length: 8\r\n\r\n{"a": 1}'
    )
    t = _mock_pool_transport(raw)
    names = ["httpx", "httpcore", "httpcore.http11", "httpcore.connection"]
    for name in names:
        logging.getLogger(name).setLevel(logging.DEBUG)
    try:
        with caplog.at_level(logging.DEBUG):
            assert t.get("/generation", params={"id": "gen-CANARY-ID"}).body == {"a": 1}
    finally:
        t.close()
        for name in names:
            logging.getLogger(name).setLevel(logging.NOTSET)
    text = "\n".join(f"{r.name} {r.getMessage()}" for r in caplog.records)
    assert "CANARY-HEADER" not in text and "gen-CANARY-ID" not in text
    assert "api.example.test" not in text
