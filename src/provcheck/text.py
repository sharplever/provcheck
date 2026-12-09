"""Escaping of untrusted text (read from a log or a result file) for text and Markdown output."""

from __future__ import annotations

_MARKDOWN_SPECIAL = frozenset("\\`*_{}[]()<>#+!|~")


def ascii_only(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


def cell(text: str) -> str:
    """Log-supplied text for one cell: control characters escaped, so a value cannot break a
    line or emit a terminal sequence."""
    return "".join(
        f"\\x{ord(ch):02x}" if ord(ch) < 0x20 or 0x7F <= ord(ch) < 0xA0 else ch for ch in text
    )


def markdown_cell(text: str) -> str:
    """Untrusted text for one Markdown table cell: Markdown punctuation backslash-escaped (so
    it cannot open a link, emphasis, HTML or a new cell), then control characters escaped."""
    return cell("".join(f"\\{ch}" if ch in _MARKDOWN_SPECIAL else ch for ch in text))
