"""The allowed-signers file lists exactly one brand principal and one ed25519 public key."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINE = re.compile(
    r"sharplever@users\.noreply\.github\.com namespaces=\"git\" ssh-ed25519 [A-Za-z0-9+/]+={0,2}"
)


def test_allowed_signers_is_one_neutral_line() -> None:
    text = (ROOT / ".github" / "allowed_signers").read_text(encoding="utf-8")
    lines = [line for line in text.split("\n") if line.strip()]
    assert len(lines) == 1
    assert LINE.fullmatch(lines[0]) is not None
