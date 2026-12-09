"""Optional OpenRouter attribution headers; sent only with `--attribution on`."""

from __future__ import annotations

ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://github.com/sharplever/provcheck",
    "X-OpenRouter-Title": "provcheck",
}


def headers_for(attribution: bool) -> dict[str, str]:
    """The attribution headers when `attribution` is on, else none."""
    return dict(ATTRIBUTION_HEADERS) if attribution else {}
