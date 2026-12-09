"""The README is the PyPI long description, and PyPI does not resolve relative links."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BASE = "https://github.com/sharplever/provcheck"

INLINE = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)")
REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+)", re.M)
HTML = re.compile(r"""(?:href|src)=["']([^"']+)["']""")


def _targets() -> list[str]:
    return INLINE.findall(README) + REFERENCE.findall(README) + HTML.findall(README)


URL_CHARS = re.compile(r"[A-Za-z0-9._~/#%-]*")
AFTER_URL = set(")>]\"'`")  # besides end of text and whitespace


def _scan(text: str) -> tuple[list[str], list[str]]:
    """One rule for every form (inline, reference, autolink, HTML attribute, bare): find each
    occurrence of the repository URL in the raw text; it runs to the first character outside
    URL_CHARS. What follows must be the end of text, whitespace or one of `)>]"'` and the
    backtick; after `)` or `>` a letter or digit may not follow (`...LICENSE)missing`).
    Returns (urls, malformed occurrences)."""
    urls, bad = [], []
    for m in re.finditer(re.escape(BASE), text):
        end = m.start() + len(BASE)
        end += URL_CHARS.match(text, end).end() - end  # type: ignore[union-attr]
        url = text[m.start() : end]
        urls.append(url)
        nxt = text[end : end + 1]
        if nxt and not nxt.isspace() and nxt not in AFTER_URL:
            bad.append(text[m.start() : end + 1])
        elif nxt in (")", ">") and text[end + 1 : end + 2].isalnum():
            bad.append(text[m.start() : end + 2])
    return urls, bad


def _repo_urls(text: str) -> list[str]:
    return _scan(text)[0]


def _tracked() -> set[str]:
    out = subprocess.run(
        ["git", "ls-files"],  # noqa: S607 - git from PATH
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return set(out.stdout.splitlines())


def test_readme_has_no_relative_link() -> None:
    found = _targets()
    assert found, "the README has links"
    relative = [t for t in found if not re.match(r"[a-z][a-z0-9+.-]*:", t, re.I)]
    assert relative == []


def _link_problems(targets: list[str], tracked: set[str]) -> list[str]:
    """Every repository URL must be the bare repo, /issues, /blob/main/<tracked file>[#anchor] or
    /tree/main/<tracked dir>; any other shape (a misspelled branch, a stray route) is a problem."""
    dirs = {p.rsplit("/", 1)[0] for p in tracked if "/" in p}
    problems = []
    for target in targets:
        if target != BASE and not target.startswith((f"{BASE}/", f"{BASE}#", f"{BASE}?")):
            continue
        if target in (BASE, f"{BASE}/issues"):
            continue
        match = re.fullmatch(rf"{re.escape(BASE)}/(blob|tree)/main/([^#?]+)(#[^#]*)?", target)
        ok = bool(match) and (
            match.group(2) in tracked if match.group(1) == "blob" else match.group(2) in dirs  # type: ignore[union-attr]
        )
        if not ok:
            problems.append(target)
    return problems


def _readme_problems(text: str, tracked: set[str]) -> list[str]:
    """Everything wrong in a README text: malformed URL endings and bad repository URLs."""
    urls, bad = _scan(text)
    return bad + _link_problems(urls, tracked)


def test_readme_repository_links_name_tracked_paths() -> None:
    tracked = _tracked()
    targets = _repo_urls(README)
    assert _readme_problems(README, tracked) == []
    seen = [t for t in targets if re.match(rf"{re.escape(BASE)}/(blob|tree)/main/", t)]
    assert len(seen) >= 9


def test_a_misspelled_branch_or_route_is_a_problem() -> None:
    tracked = _tracked()
    assert _link_problems([f"{BASE}/blob/master/LICENSE"], tracked) == [
        f"{BASE}/blob/master/LICENSE"
    ]
    for bad in (
        f"{BASE}/blob/main/NO_SUCH_FILE",
        f"{BASE}/tree/main/no_such_dir",
        f"{BASE}/blob/main/docs",  # a directory is no blob
        f"{BASE}/pulls",
        f"{BASE}/issues/1",
        f"{BASE}/blob/main/",
        f"{BASE}/",
    ):
        assert _link_problems([bad], tracked) == [bad], bad
    for good in (
        BASE,
        f"{BASE}/issues",
        f"{BASE}/blob/main/LICENSE",
        f"{BASE}/blob/main/README.md#install",
        f"{BASE}/tree/main/docs",
        "https://example.invalid/blob/master/x",  # not a repository URL
    ):
        assert _link_problems([good], tracked) == [], good


def test_one_rule_for_every_form() -> None:
    tracked = _tracked()
    wrong = "mi" + "an"  # a transposed branch name, built so the spell check leaves it alone
    ok_forms = (
        f"[r]: {BASE}/blob/main/LICENSE",
        f"[r]: <{BASE}/blob/main/LICENSE>",
        f"[x](<{BASE}/blob/main/LICENSE>)",
        f"[x]( {BASE}/blob/main/LICENSE)",
        f"<{BASE}/issues>",
        f"[x]({BASE}) and {BASE}/tree/main/docs",
        f'<a href="{BASE}/blob/main/README.md#install">x</a>',
    )
    for text in ok_forms:
        assert _readme_problems(text, tracked) == [], text
    bad_forms = {
        "missing-after-paren": f"[x]({BASE}/blob/main/LICENSE)missing",
        "missing-after-angle": f"<{BASE}/blob/main/LICENSE>missing",
        "autolink-typo": f"<{BASE}/blob/{wrong}/LICENSE>",
        "bare-typo": f"see {BASE}/blob/main/LICENCE now",
        "stray-route": f"`{BASE}/pulls`",
        "other-char": f"{BASE}/blob/main/LICENSE,",
    }
    for name, text in bad_forms.items():
        assert _readme_problems(text, tracked) != [], name


def test_project_urls() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert project["urls"] == {
        "Homepage": BASE,
        "Repository": BASE,
        "Issues": f"{BASE}/issues",
        "Changelog": f"{BASE}/blob/main/CHANGELOG.md",
        "Documentation": f"{BASE}/tree/main/docs",
    }


def test_project_metadata_for_the_index_page() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert "Development Status :: 3 - Alpha" in project["classifiers"]
    assert not any("Pre-Alpha" in c for c in project["classifiers"])
    assert {"llm", "openrouter", "providers", "endpoints"} <= set(project["keywords"])
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "Only the latest release is supported." in security
    assert "latest commit" not in security


def test_readme_install_section_leads_with_the_index_route() -> None:
    install = README.split("## Install", 1)[1].split("\n## ", 1)[0]
    assert install.index("pip install provcheck") < install.index("pip install .")
    assert 'pip install "provcheck[schema]"' in install


NON_AFFILIATION = (
    "provcheck is an independent project. "
    "It is not affiliated with, endorsed by or sponsored by OpenRouter."
)


def test_readme_says_provcheck_is_not_affiliated_near_the_first_mention_of_the_aggregator() -> None:
    first = README.index("OpenRouter")
    assert NON_AFFILIATION in README
    # in the opening section, before the first example
    assert first < README.index(NON_AFFILIATION) < README.index("```console")


def test_limits_page_says_provcheck_is_not_affiliated() -> None:
    limits = (ROOT / "docs" / "limits.md").read_text(encoding="utf-8")
    assert NON_AFFILIATION in limits
