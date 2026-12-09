"""tools/export_public.sh builds one signed root commit; every defect is refused before a ref."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "export_public.sh"
DATE = "2026-01-02T03:04:05Z"
AT = "@"  # emails are assembled so this file never holds a literal address
BRAND = f"sharplever{AT}users.noreply.github.com"
SAFE_WORKFLOW = (
    "name: ci\n"
    "on: [push]\n"
    "permissions: {}\n"
    "jobs:\n"
    "  t:\n"
    "    runs-on: ubuntu-24.04\n"
    "    steps:\n"
    "      - run: echo hello\n"
)
PYPROJECT = (
    '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n\n'
    '[project]\nname = "demo"\nversion = "{version}"\n'
)
HOME_PATH = "/ho" + "me/someone/project"  # split so this file does not match the scrub itself


def _git_env(home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CONFIG_NOSYSTEM="1",
        HOME=str(home),
        GIT_AUTHOR_NAME="synthetic",
        GIT_AUTHOR_EMAIL=f"synthetic{AT}example.invalid",
        GIT_COMMITTER_NAME="synthetic",
        GIT_COMMITTER_EMAIL=f"synthetic{AT}example.invalid",
    )
    return env


def _git(repo: Path, *args: str, env: dict[str, str]) -> str:
    return subprocess.run(  # noqa: S603 - fixed argv
        ["git", "-C", str(repo), *args],  # noqa: S607 - git from PATH
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _keygen(path: Path) -> str:
    subprocess.run(  # noqa: S603 - fixed argv
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "throwaway", "-f", str(path)],  # noqa: S607
        check=True,
        capture_output=True,
    )
    pub = path.with_suffix(".pub").read_text(encoding="utf-8").split()
    return f'{BRAND} namespaces="git" {pub[0]} {pub[1]}\n'


class World:
    """A synthetic source repository, a throwaway signing key and a fake private scrub."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.home = tmp / "home"
        self.home.mkdir()
        self.env = _git_env(self.home)
        self.key = tmp / "key"
        self.signers = _keygen(self.key)
        self.src = tmp / "src"
        self.src.mkdir()
        _git(self.src, "init", "-q", "-b", "main", env=self.env)
        self.scrub = tmp / "scrub.sh"
        self.set_scrub("exit 0")
        self.files: dict[str, str] = {
            "pyproject.toml": PYPROJECT.format(version="0.1.0"),
            "src/demo/__init__.py": '"""demo."""\n',
            "README.md": "demo\n",
            ".gitleaks.toml": (ROOT / ".gitleaks.toml").read_text(encoding="utf-8"),
            ".github/allowed_signers": self.signers,
            ".github/workflows/ci.yml": SAFE_WORKFLOW,
        }

    def set_scrub(self, body: str) -> None:
        self.scrub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        self.scrub.chmod(0o755)

    def commit(self, listed: list[str] | None = None) -> str:
        for name, text in self.files.items():
            target = self.src / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        names = sorted({*self.files, "ci/export_paths.txt"})
        listing = sorted({*(names if listed is None else listed), "ci/export_paths.txt"})
        (self.src / "ci").mkdir(exist_ok=True)
        (self.src / "ci" / "export_paths.txt").write_text(
            "".join(f"{n}\n" for n in listing), "utf-8"
        )
        _git(self.src, "add", "-f", *names, env=self.env)
        _git(self.src, "commit", "-q", "-m", "synthetic", env=self.env)
        return _git(self.src, "rev-parse", "HEAD", env=self.env).strip()

    def run(
        self, commit: str, out: Path, *extra: str, **env_over: str | None
    ) -> subprocess.CompletedProcess[str]:
        env = _git_env(self.home)
        env["HOME"] = os.environ["HOME"]  # the script isolates git itself; uv needs its tool cache
        env.update(
            PROVCHECK_SIGNING_KEY=str(self.key),
            PROVCHECK_EXPORT_DATE=DATE,
            PROVCHECK_PRIVATE_SCRUB=str(self.scrub),
        )
        for k, v in env_over.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        return subprocess.run(  # noqa: S603 - fixed argv
            ["bash", str(SCRIPT), str(self.src), commit, str(out), *extra],  # noqa: S607
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )


@pytest.fixture
def world(tmp_path: Path) -> World:
    if sys.platform == "win32":
        # Only the tests that run the script take this fixture; the ones that read files do not.
        pytest.skip(
            "needs a POSIX bash: a bare `bash` on the Windows runner is the absent WSL launcher"
        )
    return World(tmp_path)


def _root(result: subprocess.CompletedProcess[str]) -> str:
    last = result.stdout.strip().splitlines()[-1]
    assert last.startswith("root "), result.stdout + result.stderr
    return last.split()[1]


def _no_refs(out: Path) -> bool:
    return not out.exists() or not (out / ".git").exists()


def test_export_paths_equal_tracked_files() -> None:
    tracked = _git(ROOT, "ls-files", env=_git_env(Path(os.environ["HOME"]))).split("\n")
    listed = (ROOT / "ci" / "export_paths.txt").read_text(encoding="utf-8").split("\n")
    assert [n for n in listed if n] == sorted(n for n in tracked if n)


def test_export_makes_one_signed_root(world: World, tmp_path: Path) -> None:
    commit = world.commit()
    out = tmp_path / "out"
    result = world.run(commit, out)
    assert result.returncode == 0, result.stdout + result.stderr
    env = _git_env(world.home)
    assert _git(out, "rev-list", "--all", "--count", env=env).strip() == "1"
    assert _git(out, "tag", "--list", env=env).strip() == ""
    assert _git(out, "log", "-1", "--format=%B", env=env).strip() == "provcheck 0.1.0"
    ident = _git(out, "log", "-1", "--format=%an <%ae>|%cn <%ce>|%aI", env=env).strip()
    assert ident.startswith(f"sharplever <{BRAND}>|sharplever <{BRAND}>|2026-01-02T03:04:05")
    assert "gpgsig" in _git(out, "cat-file", "-p", "HEAD", env=env)
    assert _root(result) == _git(out, "rev-parse", "HEAD", env=env).strip()
    assert str(tmp_path) not in result.stdout  # counts only, no paths


def test_root_sha_pinned(world: World, tmp_path: Path) -> None:
    commit = world.commit()
    first = world.run(commit, tmp_path / "a")
    second = world.run(commit, tmp_path / "b")
    assert first.returncode == 0 and second.returncode == 0
    assert _root(first) == _root(second)
    other = world.run(commit, tmp_path / "c", PROVCHECK_EXPORT_DATE="2026-01-03T03:04:05Z")
    assert _root(other) != _root(first)


def test_push_refuses_unpinned_root(world: World, tmp_path: Path) -> None:
    pinned = _root(world.run(world.commit(), tmp_path / "pin"))
    world.files["README.md"] = "demo!\n"  # one changed byte after the pin
    changed = world.commit()
    out = tmp_path / "changed"
    result = world.run(changed, out, "--expect-root", pinned)
    assert result.returncode != 0
    assert _no_refs(out)
    assert pinned not in result.stdout.splitlines()[-1]
    # a re-signed amended root: same content, another date
    world.files["README.md"] = "demo\n"
    same = world.commit()
    out2 = tmp_path / "amended"
    result = world.run(
        same, out2, "--expect-root", pinned, PROVCHECK_EXPORT_DATE="2026-02-02T00:00:00Z"
    )
    assert result.returncode != 0
    assert _no_refs(out2)
    ok = world.run(same, tmp_path / "ok", "--expect-root", pinned)
    assert ok.returncode == 0
    assert _root(ok) == pinned


def _refused(world: World, commit: str, out: Path, why: str, **env: str | None) -> None:
    result = world.run(commit, out, **env)
    assert result.returncode != 0, result.stdout + result.stderr
    assert _no_refs(out)
    last = result.stdout.strip().splitlines()[-1]
    assert last == f"refused {why}", last
    assert HOME_PATH not in result.stdout + result.stderr


def test_refuses_tracked_file_outside_the_list(world: World, tmp_path: Path) -> None:
    world.files["extra.txt"] = "x\n"
    _refused(
        world,
        world.commit(listed=[*world.files.keys() - {"extra.txt"}]),
        tmp_path / "o",
        "tracked files differ from the reviewed list",
    )


def test_refuses_listed_file_that_is_missing(world: World, tmp_path: Path) -> None:
    commit = world.commit(listed=[*world.files, "ghost.txt"])
    _refused(world, commit, tmp_path / "o", "tracked files differ from the reviewed list")


@pytest.mark.parametrize(
    "name", [".super" + "powers/note.md", "pkg/__pycache__/a.pyc", ".coverage", ".pytest_cache/x"]
)
def test_refuses_local_state_even_when_listed(world: World, tmp_path: Path, name: str) -> None:
    world.files[name] = "x\n"
    _refused(
        world, world.commit(listed=[*world.files]), tmp_path / "o", "local-state paths are tracked"
    )


@pytest.mark.parametrize(
    "version",
    ["0.1.0\\n\\nCo-Authored-By: x", "0.1.0 " + HOME_PATH, f"0.1.0 someone{AT}example.org"],
)
def test_refuses_a_message_with_trailer_or_identifier(
    world: World, tmp_path: Path, version: str
) -> None:
    world.files["pyproject.toml"] = PYPROJECT.format(version=version)
    _refused(world, world.commit(), tmp_path / "o", "version is not a plain version")


@pytest.mark.parametrize(
    "line",
    [
        '{principal} namespaces="git" {key} someone' + AT + "host",
        "someone" + AT + 'example.org namespaces="git" {key}',
        "{principal} {key}",
        '{principal} namespaces="git" {key}\n{principal} namespaces="git" {key}',
    ],
)
def test_refuses_a_bad_signers_file(world: World, tmp_path: Path, line: str) -> None:
    key = " ".join(world.signers.split()[2:4])
    world.files[".github/allowed_signers"] = line.format(principal=BRAND, key=key) + "\n"
    _refused(
        world,
        world.commit(),
        tmp_path / "o",
        "allowed signers is not exactly the brand principal and one key",
    )


def test_refuses_an_interpolated_event_field_in_run(world: World, tmp_path: Path) -> None:
    world.files[".github/workflows/ci.yml"] = SAFE_WORKFLOW.replace(
        "echo hello", "echo ${{ github.event.pull_request.title }}"
    ).replace("on: [push]", "on: [pull_request]")
    _refused(world, world.commit(), tmp_path / "o", "zizmor")


def test_refuses_a_second_commit_or_a_tag(world: World, tmp_path: Path) -> None:
    commit = world.commit()
    world.set_scrub(
        'c=$(git -C "$1" cat-file --batch-all-objects --batch-check | sed -n "s/ commit .*//p");'
        ' git -C "$1" update-ref refs/tags/planted "$c"; exit 0'
    )
    _refused(world, commit, tmp_path / "t", "commit shape changed during the scans")
    world.set_scrub(
        f'git -C "$1" -c user.name=x -c user.email=x{AT}example.invalid'
        " commit -q --allow-empty -m two; exit 0"
    )
    _refused(world, commit, tmp_path / "c", "commit shape changed during the scans")


def test_refuses_without_private_scrub_or_when_it_finds_something(
    world: World, tmp_path: Path
) -> None:
    commit = world.commit()
    _refused(world, commit, tmp_path / "u", "private scrub", PROVCHECK_PRIVATE_SCRUB=None)
    _refused(
        world,
        commit,
        tmp_path / "n",
        "private scrub",
        PROVCHECK_PRIVATE_SCRUB=str(tmp_path / "missing"),
    )
    world.set_scrub("echo FAIL; exit 1")
    _refused(world, commit, tmp_path / "f", "private scrub")


def test_refuses_public_scrub_and_secret_findings(world: World, tmp_path: Path) -> None:
    world.files["notes.md"] = f"see {HOME_PATH}\n"
    _refused(world, world.commit(), tmp_path / "p", "public scrub")
    secret = "ghp_" + "Xk3Vb9Qm2LpR7sTn4YdW8hFj1CzA6eUg0oIx"  # shaped like a token, not a real one
    world.files["notes.md"] = f"key {secret}\n"
    _refused(world, world.commit(), tmp_path / "s", "gitleaks")


def test_refuses_missing_key_date_or_bad_commit(world: World, tmp_path: Path) -> None:
    commit = world.commit()
    _refused(
        world, commit, tmp_path / "k", "signing key", PROVCHECK_SIGNING_KEY=str(tmp_path / "nokey")
    )
    _refused(world, commit, tmp_path / "d", "export date", PROVCHECK_EXPORT_DATE=None)
    _refused(world, "0" * 40, tmp_path / "b", "reviewed commit")
    out = tmp_path / "full"
    out.mkdir()
    (out / "x").write_text("x", encoding="utf-8")
    result = world.run(commit, out)
    assert result.returncode != 0
    assert shutil.which("git")


def test_gitleaks_is_on_path() -> None:
    assert shutil.which("gitleaks"), "gitleaks must be on PATH: its absence would hide a refusal"


def test_no_ref_exists_while_the_scans_run(world: World, tmp_path: Path) -> None:
    record = tmp_path / "refs.txt"
    world.set_scrub(f'git -C "$1" for-each-ref | wc -l >> {record}; exit 0')
    out = tmp_path / "ok"
    commit = world.commit()
    assert world.run(commit, out).returncode == 0
    assert set(record.read_text(encoding="utf-8").split()) == {"0"}
    assert len(record.read_text(encoding="utf-8").split()) >= 3  # worktree, metadata, outputs
    refused = tmp_path / "refs2.txt"
    world.set_scrub(f'git -C "$1" for-each-ref | wc -l >> {refused}; exit 1')
    _refused(world, commit, tmp_path / "no", "private scrub")
    assert set(refused.read_text(encoding="utf-8").split()) == {"0"}


def test_refuses_content_the_archive_would_rewrite(world: World, tmp_path: Path) -> None:
    world.files[".gitattributes"] = "README.md export-subst\n"
    world.files["README.md"] = "id $Format:%H$\n"
    _refused(
        world,
        world.commit(),
        tmp_path / "o",
        "exported tree differs from the reviewed tree",
    )


def test_inherited_git_config_does_not_reach_the_export(world: World, tmp_path: Path) -> None:
    commit = world.commit()
    result = world.run(
        commit,
        tmp_path / "o",
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="gpg.format",
        GIT_CONFIG_VALUE_0="openpgp",
        GIT_CONFIG_PARAMETERS="'gpg.format=openpgp'",
        GIT_COMMON_DIR=str(tmp_path / "elsewhere"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "elsewhere").exists()


def test_refuses_a_signature_by_a_key_the_signers_file_does_not_list(
    world: World, tmp_path: Path
) -> None:
    other = _keygen(tmp_path / "other")
    world.files[".github/allowed_signers"] = other
    _refused(world, world.commit(), tmp_path / "o", "signature does not verify")


def test_refuses_an_identifier_that_only_the_built_outputs_hold(
    world: World, tmp_path: Path
) -> None:
    world.files["pyproject.toml"] = (
        PYPROJECT.format(version="0.1.0") + '\n[tool.hatch.build.hooks.custom]\npath = "hook.py"\n'
    )
    world.files["hook.py"] = (
        "from pathlib import Path\n"
        "from hatchling.builders.hooks.plugin.interface import BuildHookInterface\n\n\n"
        "class Hook(BuildHookInterface):\n"
        "    def initialize(self, version, build_data):\n"
        '        path = Path(self.root) / "generated.txt"\n'
        '        path.write_text("/ho" + "me/x/y\\n")\n'
        '        build_data["force_include"][str(path)] = "demo/generated.txt"\n'
    )
    _refused(world, world.commit(), tmp_path / "o", "public scrub of the generated outputs")


def test_a_staging_failure_does_not_print_file_names(world: World, tmp_path: Path) -> None:
    result = world.run(world.commit(), tmp_path / "o")
    assert "README" not in result.stderr


def test_the_masking_step_uses_a_form_of_sed_that_bsd_sed_accepts() -> None:
    """`sed -i EXPR` (no suffix) is a GNU form; BSD sed (macOS) reads EXPR as the suffix."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"\bsed\s+(-\w*\s+)*-i(\s|$)", text), "a bare `sed -i` is not portable"


def test_the_export_runs_where_sed_refuses_a_bare_dash_i(world: World, tmp_path: Path) -> None:
    shim = tmp_path / "shim"
    shim.mkdir()
    real = shutil.which("sed")
    assert real
    sed = shim / "sed"
    sed.write_text(
        '#!/bin/sh\nfor a in "$@"; do [ "$a" = "-i" ] && { echo "bsd sed: bare -i" >&2; exit 1; }; '
        f'done\nexec {real} "$@"\n',
        encoding="utf-8",
    )
    sed.chmod(sed.stat().st_mode | stat.S_IXUSR)
    result = world.run(
        world.commit(), tmp_path / "out", PATH=f"{shim}{os.pathsep}{os.environ['PATH']}"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not list((tmp_path / "out").rglob("*.bak"))
