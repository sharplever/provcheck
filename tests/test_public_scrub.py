from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import public_scrub

ROOT = Path(__file__).resolve().parent.parent


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "sample.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_scrub_positive_and_negative(tmp_path: Path) -> None:
    bad = [
        "/" + "home/someone/project",
        "/" + "Users/someone/project",
        "/" + "srv/service/data",
        "person" + "@" + "example.org",
        "sk-or-" + "v1-" + "a" * 24,
        "user_" + "A1b2C3d4E5f6G7h8I9j0K1",
    ]
    for text in bad:
        assert public_scrub.scan([_write(tmp_path, text)]), text
    good = [
        "hello" + "@" + "sharplever.com",
        "sharplever" + "@" + "users.noreply.github.com",
        "user_" + "short",
        "plain prose with a relative path src/provcheck/core.py",
    ]
    for text in good:
        assert public_scrub.scan([_write(tmp_path, text)]) == [], text


def test_scrub_passes_on_tracked_files() -> None:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],  # noqa: S607 - git from PATH, fixed argv
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    paths = [ROOT / n for n in out if n and (ROOT / n).is_file()]
    assert paths
    assert public_scrub.scan(paths) == []


def test_findings_print_location_and_kind_never_the_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-or-" + "v1-" + "Zq9" * 10
    (tmp_path / "sub").mkdir()
    path = tmp_path / "sub" / "notes.txt"
    path.write_text(f"first line\nkey = {secret}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert public_scrub.main([str(path)]) == 1
    err = capsys.readouterr().err
    assert secret not in err and "Zq9" not in err
    assert str(tmp_path) not in err
    assert err.strip() == "sub/notes.txt:2: api-key"


def test_unreadable_text_fails_and_binary_is_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "latin1.txt"
    bad.write_bytes("d\xe9j\xe0 vu\n".encode("latin-1"))
    binary = tmp_path / "image.png"
    binary.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    missing = tmp_path / "gone.txt"
    kinds = sorted(f.kind for f in public_scrub.scan([bad, binary, missing]))
    assert kinds == ["not-utf-8", "unreadable"]
    assert public_scrub.main([str(binary)]) == 0
    capsys.readouterr()
