"""The HTTP seam: a `Transport` protocol and the one real implementation over httpx.

Outbound requests carry httpx's default User-Agent, no cookies and no proxy, `.netrc` or TLS
environment settings. The key travels only in `Authorization: Bearer`, only to the configured
origin, and a body that echoes it is never returned. httpx and httpcore records are dropped at
their source loggers, so a request URL or a response header never reaches a log.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, Literal, NoReturn, Protocol
from urllib.parse import quote, urlsplit

import httpx

from provcheck.net.verify import BASE_URL

OPENROUTER_BASE = BASE_URL
MAX_BODY_BYTES = 8 * 1024 * 1024

FailureKind = Literal["timeout", "connect", "protocol", "redirect", "oversize"]
# Every logger httpx 0.28 and httpcore 1.0 log from: a filter acts on a record's own logger only.
HTTP_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


@dataclass(frozen=True)
class HttpResponse:
    """Status and decoded JSON body (`None` when the body is not JSON). Floats are `Decimal`.

    The body is left out of `repr`: it can echo prompts and account identifiers."""

    status: int
    body: Any | None = field(repr=False)


class TransportFailure(Exception):
    """A request that produced no usable response; the message never carries a URL or body."""

    def __init__(self, kind: FailureKind) -> None:
        super().__init__(kind)
        self.kind: FailureKind = kind


class Transport(Protocol):
    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse: ...

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse: ...

    def close(self) -> None: ...


def dumps_json(value: Any) -> str:
    """JSON text for `value`; a `Decimal` becomes a JSON number written from its digits, never
    through float."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("a non-finite decimal has no JSON form")
        return format(value, "f")
    if isinstance(value, Mapping):
        items = ((str(k), v) for k, v in value.items())
        return "{" + ",".join(f"{json.dumps(k)}:{dumps_json(v)}" for k, v in items) + "}"
    if isinstance(value, list | tuple):
        return "[" + ",".join(dumps_json(v) for v in value) + "]"
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("a non-finite float has no JSON form")
    return json.dumps(value, allow_nan=False)


def _no_constant(_name: str) -> NoReturn:
    raise ValueError("NaN and Infinity are not JSON")


def _members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate object member")
    return out


def parse_body(raw: bytes) -> Any | None:
    """Decoded JSON with `Decimal` floats, or `None` when `raw` is not JSON, repeats a member
    name in one object (which value counts would be a guess) or holds a number `Decimal` cannot
    represent."""
    try:
        return json.loads(
            raw, parse_float=Decimal, parse_constant=_no_constant, object_pairs_hook=_members
        )
    # ValueError covers bad UTF-8 and bad JSON; ArithmeticError an absurd exponent.
    except (ValueError, RecursionError, ArithmeticError):
        return None


def echoes(value: Any, secret: str) -> bool:
    """Whether any decoded string in `value`, an object member name included, contains
    `secret`. Iterative: the depth is whatever the decoder accepted."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if secret in item:
                return True
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


class _DropAll(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return False


_DROP = _DropAll()


def quiet_http_logging() -> None:
    """Drop every httpx and httpcore record at its source logger (idempotent): their records
    carry request URLs, and httpcore's response-header trace carries header values."""
    for name in HTTP_LOGGERS:
        logger = logging.getLogger(name)
        if _DROP not in logger.filters:
            logger.addFilter(_DROP)


def _no_cookies() -> CookieJar:
    return CookieJar(policy=DefaultCookiePolicy(allowed_domains=[]))


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    return (parts.scheme, (parts.hostname or "").lower(), parts.port)


def _encode_path(path: str) -> str:
    if not path.startswith("/") or path.startswith("//") or "://" in path:
        raise ValueError("a path must be absolute and relative to the base URL")
    segments = path.split("/")[1:]
    if any(seg in {".", ".."} for seg in segments):
        raise ValueError("a path may not contain dot segments")
    return "".join("/" + quote(seg, safe="") for seg in segments)


class HttpxTransport:
    """Requests to one base URL. Never retries, never follows redirects, caps the body.

    An injected `client` is the caller's: its `trust_env` and proxies are its own, so inject
    only a client built with `trust_env=False`. Redirects are refused and any `Cookie` header
    is removed per request, whichever client sends it; the owned client also stores none."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = OPENROUTER_BASE,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("base_url must be an http(s) URL")
        if (
            parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("base_url may not carry credentials, a query or a fragment")
        if (
            not api_key
            or not api_key.isascii()
            or not api_key.isprintable()
            or api_key != api_key.strip()
        ):
            raise ValueError("the API key is empty, padded, or not printable ASCII")
        self._base = base_url.rstrip("/")
        self._origin = _origin(self._base)
        self._auth = f"Bearer {api_key}"
        self._timeout_s = timeout_s
        self._key = api_key
        self._owned = client is None
        quiet_http_logging()
        self._client = client or httpx.Client(
            # trust_env on the transport too: it builds the TLS context (SSL_CERT_FILE/DIR).
            transport=httpx.HTTPTransport(retries=0, trust_env=False),
            follow_redirects=False,
            trust_env=False,
            timeout=timeout_s,
            cookies=_no_cookies(),
        )

    def __repr__(self) -> str:
        return f"HttpxTransport(base_url={self._base!r}, timeout_s={self._timeout_s!r})"

    def get(self, path: str, *, params: Mapping[str, str] | None = None) -> HttpResponse:
        return self._send("GET", path, params=dict(params) if params else None)

    def post(
        self, path: str, body: Mapping[str, Any], *, headers: Mapping[str, str]
    ) -> HttpResponse:
        if any(name.lower() in {"authorization", "content-type"} for name in headers):
            raise ValueError("Authorization and Content-Type are set by the transport")
        return self._send("POST", path, headers=dict(headers), content=dumps_json(body).encode())

    def close(self) -> None:
        if self._owned:
            self._client.close()

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
    ) -> HttpResponse:
        url = self._base + _encode_path(path)
        if _origin(url) != self._origin:
            raise ValueError("a request may only go to the configured origin")
        out_headers = {
            **(headers or {}),
            "Authorization": self._auth,
            "Accept-Encoding": "identity",  # no decoder ever runs on a body
        }
        if content is not None:
            out_headers["Content-Type"] = "application/json"
        kind: FailureKind
        try:
            request = self._client.build_request(
                method, url, params=params, headers=out_headers, content=content
            )
            request.headers.pop("Cookie", None)  # merged from the client's jar, if any
            response = self._client.send(request, stream=True, follow_redirects=False)
            try:
                status = response.status_code
                if 300 <= status < 400:
                    raise TransportFailure("redirect")
                raw = self._read(response)
            finally:
                response.close()
        except httpx.TimeoutException:
            kind = "timeout"
        except httpx.ConnectError:
            kind = "connect"
        except httpx.RequestError:  # also DecodingError and every other transport error
            kind = "protocol"
        else:
            body = parse_body(raw) if raw else None
            if echoes(body, self._key):
                # A reply that repeats the credential is never returned, whatever its status.
                raise TransportFailure("protocol")
            return HttpResponse(status, body)
        # Raised outside the handler: the httpx error holds the request, and with it the key.
        raise TransportFailure(kind)

    @staticmethod
    def _read(response: httpx.Response) -> bytes:
        # A compressed body is refused before it is read, so iter_bytes never runs a decoder.
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise TransportFailure("protocol")
        declared = response.headers.get("content-length")
        size_known = declared is not None and declared.isdigit()
        if size_known and int(declared or 0) > MAX_BODY_BYTES:
            raise TransportFailure("oversize")
        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                raise TransportFailure("oversize")
            chunks.append(chunk)
        if size_known and int(declared or 0) != size:
            raise TransportFailure("protocol")
        return b"".join(chunks)
