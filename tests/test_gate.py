"""tools/gate.sh fails, names the step and exits non-zero when one step finds a defect."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# tools/gate.sh is a bash script (it also needs uv, git and POSIX paths); on the Windows runner
# a bare `bash` is the WSL launcher, which is absent, so no test here could mean anything there.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="needs a POSIX bash: the local gate is a bash script (tools/gate.sh)",
)


@pytest.mark.slow
def test_gate_reports_the_failing_step(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(
        ROOT,
        repo,
        ignore=shutil.ignore_patterns(
            ".venv", ".super" + "powers", "__pycache__", ".*_cache", "dist"
        ),
    )
    (repo / "src" / "provcheck" / "planted_defect.py").write_text(
        "import os\n", encoding="utf-8"
    )  # ruff F401: unused import
    # Normal mode, whatever gate settings a release-mode gate run has in the environment.
    env = _scratch_env()
    env["PROVCHECK_GATE_ONLY"] = "ruff private-scrub"
    result = subprocess.run(  # noqa: S603 - fixed argv, a script of this repository
        ["bash", str(repo / "tools" / "gate.sh")],  # noqa: S607 - bash from PATH
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    out = result.stdout + result.stderr
    assert result.returncode != 0
    assert "== ruff: rc=1" in out
    assert "== private-scrub: skipped" in out
    assert "GATE FAIL: ruff" in out


# ---- release mode -------------------------------------------------------------------------------

AT = "@"
RELEASE_STEPS = [
    "pytest",
    "pytest-3.14",
    "pytest-3.15",
    "ruff",
    "format",
    "mypy",
    "public-scrub",
    "private-scrub",
    "prepush-gate",
    "codespell",
    "gitleaks",
    "lock-delta",
    "frozen-sync",
    "shellcheck",
    "workflow-audit",
    "ci-never-publishes",
    "build",
    "check-wheel-contents",
    "twine-check",
    "docs",
    "members",
    "acceptance",
    "clean-tree",
    "changelog-date",
]


def _scratch_env() -> dict[str, str]:
    """The environment for a normal-mode gate in a scratch checkout.

    No gate settings of a release run, and no caller's uv project environment: a nested
    `uv run` would re-sync the environment that runs the suite.
    """
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PROVCHECK_") and k != "UV_PROJECT_ENVIRONMENT"
    }


def _git_env(home: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") and k != "UV_PROJECT_ENVIRONMENT"
    }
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


def _uv_cache() -> str:
    if os.environ.get("UV_CACHE_DIR"):
        return os.environ["UV_CACHE_DIR"]
    found = subprocess.run(
        ["uv", "cache", "dir"],  # noqa: S607 - uv from PATH
        capture_output=True,
        text=True,
        check=True,
    )
    return found.stdout.strip()


def _stubbed(text: str, keep: tuple[str, ...] = (), **commands: str) -> str:
    """The gate script with every step's command replaced by `true`, except the kept steps
    (real) and the named steps (given command). The step set and the release rules stay real."""

    def swap(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in keep:
            return match.group(0)
        return f"step {name} {commands.get(name, 'true')}"

    return re.sub(r"^step (\S+) .*$", swap, text, flags=re.M)


class Sandbox:
    """A synthetic git repository holding a (transformed) copy of tools/gate.sh."""

    def __init__(self, tmp: Path, *, copy: tuple[str, ...] = ()) -> None:
        self.tmp = tmp
        self.repo = tmp / "repo"
        (self.repo / "tools").mkdir(parents=True)
        self.home = tmp / "home"
        self.home.mkdir()
        self.env = _git_env(self.home)
        self.git("init", "-q", "-b", "main")
        for name in copy:
            target = self.repo / name
            if (ROOT / name).is_dir():
                shutil.copytree(ROOT / name, target, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, target)
        (self.repo / "readme.txt").write_text("synthetic\n", encoding="utf-8")

    def git(self, *args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixed argv
            ["git", "-C", str(self.repo), *args],  # noqa: S607 - git from PATH
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def install(self, keep: tuple[str, ...] = (), **commands: str) -> None:
        text = (ROOT / "tools" / "gate.sh").read_text(encoding="utf-8")
        (self.repo / "tools" / "gate.sh").write_text(_stubbed(text, keep, **commands), "utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "synthetic")

    def run(
        self, env_extra: dict[str, str] | None = None, *, release: bool = True
    ) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        for name in list(env):
            if name.startswith("PROVCHECK_"):
                del env[name]
        true = shutil.which("true")
        assert true
        self.log = self.tmp / "gate.log"
        if release:
            env.update(
                PROVCHECK_GATE_MODE="release",
                PROVCHECK_PRIVATE_SCRUB=true,
                PROVCHECK_PREPUSH_GATE=true,
                PROVCHECK_GATE_BASE=self.git("rev-parse", "HEAD").strip(),
                PROVCHECK_REVIEWED_LOCK_SHA256="0" * 64,
                PROVCHECK_GATE_LOG=str(self.log),
            )
        env["UV_PYTHON"] = sys.executable  # the interpreter whose wheels the offline cache holds
        env["UV_CACHE_DIR"] = _uv_cache()  # the temp HOME has none
        env.update(env_extra or {})
        return subprocess.run(  # noqa: S603 - fixed argv
            ["bash", str(self.repo / "tools" / "gate.sh"), str(self.repo)],  # noqa: S607 - bash
            cwd=self.repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )

    def log_text(self) -> str:
        return self.log.read_text(encoding="utf-8") if self.log.exists() else ""


def test_release_mode_passes_when_every_step_in_the_set_passes(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install()
    done = box.run()
    assert done.returncode == 0, done.stdout + done.stderr
    log = box.log_text()
    assert "GATE PASS" in log
    ran = re.findall(r"^== (\S+): rc=0", log, flags=re.M)
    assert sorted(ran) == sorted(RELEASE_STEPS)
    assert "uv-lock-unchanged" not in log  # replaced by lock-delta in release mode


def test_release_log_names_the_commit_and_tree_it_ran_on(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install()
    done = box.run()
    assert done.returncode == 0, done.stdout + done.stderr
    lines = box.log_text().splitlines()
    assert lines[0] == f"commit {box.git('rev-parse', 'HEAD').strip()}"
    assert lines[1] == f"tree {box.git('rev-parse', 'HEAD^{tree}').strip()}"
    assert lines[2] == f"base {box.git('rev-parse', 'HEAD').strip()}"  # run() sets BASE to HEAD
    assert lines[3] == f"uv_python {sys.executable}"  # run() sets UV_PYTHON


def test_release_log_records_an_unset_uv_python_and_the_resolved_base(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install()
    first = box.git("rev-parse", "HEAD").strip()
    (box.repo / "readme.txt").write_text("second\n", encoding="utf-8")
    box.git("add", "-A")
    box.git("commit", "-q", "-m", "second")
    # BASE given as a name resolves to the commit it names; an unset UV_PYTHON is written as such.
    done = box.run({"PROVCHECK_GATE_BASE": "HEAD~1"})
    assert done.returncode == 0, done.stdout + done.stderr
    lines = box.log_text().splitlines()
    assert lines[2] == f"base {first}"
    box2 = box.run({"UV_PYTHON": ""})
    assert box2.returncode == 0, box2.stdout + box2.stderr
    assert box.log_text().splitlines()[3] == "uv_python unset"


def _changelog_box(tmp: Path, heading: str) -> Sandbox:
    box = Sandbox(tmp, copy=("ci/changelog_date.py",))
    (box.repo / "CHANGELOG.md").write_text(f"# Changelog\n\n{heading}\n\n- One.\n", "utf-8")
    (box.repo / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "0.1.0"\n', "utf-8")
    box.install(keep=("changelog-date",))
    return box


def _clock(tmp: Path, day: str) -> dict[str, str]:
    """A PATH whose `date` prints `day` and leaves a mark each time it runs: the tests pick the
    day, and can tell whether the gate read the clock at all."""
    fake = tmp / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "date").write_text(f"#!/bin/sh\necho x >> '{tmp}/date.calls'\necho {day}\n", "utf-8")
    (fake / "date").chmod(0o755)
    return {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}


def _date_calls(tmp: Path) -> int:
    marks = tmp / "date.calls"
    return len(marks.read_text(encoding="utf-8").split()) if marks.exists() else 0


def _commit_changelog(box: Sandbox, text: str) -> None:
    (box.repo / "CHANGELOG.md").write_text(text, encoding="utf-8")
    box.git("add", "-A")
    box.git("commit", "-q", "-m", "changelog")


def test_changelog_date_step_is_in_the_release_set() -> None:
    text = (ROOT / "tools" / "gate.sh").read_text(encoding="utf-8")
    release_set = re.search(r'^RELEASE_SET="([^"]*)"', text, flags=re.M)
    assert release_set and " changelog-date " in release_set.group(1)
    assert re.search(r"^step changelog-date ", text, flags=re.M)
    assert " changelog-date " not in re.search(r'^NORMAL_ONLY="([^"]*)"', text, flags=re.M).group(1)  # type: ignore[union-attr]


def test_changelog_date_step_is_release_only(tmp_path: Path) -> None:
    text = (ROOT / "tools" / "gate.sh").read_text(encoding="utf-8")
    only = re.search(r'^RELEASE_ONLY="([^"]*)"', text, flags=re.M)
    assert only and " changelog-date " in only.group(1)
    # A changelog dated on another day must not fail a normal-mode local gate, and the normal
    # gate must not even read the clock.
    box = _changelog_box(tmp_path, "## [0.1.0] - 2020-01-01")
    clock = _clock(tmp_path, "2031-05-06")
    done = box.run(clock, release=False)
    assert done.returncode == 0, done.stdout + box.log_text()
    assert "changelog-date" not in box.log_text()
    assert _date_calls(tmp_path) == 0
    # Release mode still runs it and fails on the stale date.
    bad = box.run(clock)
    assert bad.returncode != 0
    assert "GATE FAIL: changelog-date" in box.log_text()
    assert _date_calls(tmp_path) == 1


def test_release_gate_changelog_date_placeholder_passes_and_a_past_date_fails(
    tmp_path: Path,
) -> None:
    clock = _clock(tmp_path, "2031-05-06")
    box = _changelog_box(tmp_path, "## [0.1.0] - UNRELEASED")
    ok = box.run(clock)
    assert ok.returncode == 0, ok.stdout + box.log_text()
    assert "== changelog-date: rc=0" in box.log_text()
    _commit_changelog(box, "# Changelog\n\n## [0.1.0] - 2030-01-01\n")
    bad = box.run(clock)
    assert bad.returncode != 0, bad.stdout
    log = box.log_text()
    assert "== changelog-date: rc=1" in log and "GATE FAIL: changelog-date" in log
    assert "GATE PASS" not in log


def test_release_gate_changelog_date_takes_the_utc_day_of_the_run(tmp_path: Path) -> None:
    box = _changelog_box(tmp_path, "## [0.1.0] - UNRELEASED")
    clock = _clock(tmp_path, "2031-05-06")
    _commit_changelog(box, "## [0.1.0] - 2031-05-06\n")
    assert box.run(clock).returncode == 0, box.log_text()
    _commit_changelog(box, "## [0.1.0] - 2031-05-07\n")
    assert box.run(clock).returncode != 0
    assert "GATE FAIL: changelog-date" in box.log_text()


def test_release_gate_changelog_date_uses_the_pyproject_version(tmp_path: Path) -> None:
    box = _changelog_box(tmp_path, "## [0.1.0] - UNRELEASED")
    clock = _clock(tmp_path, "2031-05-06")
    assert box.run(clock).returncode == 0, box.log_text()
    # a newer version above the project's own, and a project version with no heading, are refused
    _commit_changelog(box, "## [0.2.0] - UNRELEASED\n\n## [0.1.0] - UNRELEASED\n")
    assert box.run(clock).returncode != 0
    _commit_changelog(box, "## [0.1.0] - UNRELEASED\n")
    (box.repo / "pyproject.toml").write_text('[project]\nversion = "0.3.0"\n', encoding="utf-8")
    box.git("add", "-A")
    box.git("commit", "-q", "-m", "bump")
    assert box.run(clock).returncode != 0
    assert "GATE FAIL: changelog-date" in box.log_text()


def test_release_mode_fails_on_skip(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install(pytest="bash -c 'exit 77'")
    done = box.run()
    assert done.returncode != 0, done.stdout
    assert "GATE FAIL: pytest" in box.log_text()
    assert "GATE PASS" not in box.log_text()


def test_release_mode_rejects_filter(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install()
    done = box.run({"PROVCHECK_GATE_ONLY": "ruff"})
    assert done.returncode == 2, done.stdout + done.stderr
    assert "GATE PASS" not in box.log_text() + done.stdout


def test_release_mode_expected_set(tmp_path: Path) -> None:
    """Plant: one `step` line is removed from the script; the set check fails the run."""
    box = Sandbox(tmp_path)
    box.install()
    script = box.repo / "tools" / "gate.sh"
    kept = [
        ln for ln in script.read_text("utf-8").split("\n") if not ln.startswith("step shellcheck ")
    ]
    assert len(kept) < len(script.read_text("utf-8").split("\n"))
    script.write_text("\n".join(kept), encoding="utf-8")
    box.git("add", "-A")
    box.git("commit", "-q", "-m", "plant")
    done = box.run()
    assert done.returncode != 0, done.stdout
    log = box.log_text()
    assert "GATE FAIL" in log and "step-set" in log and "shellcheck" in log
    assert "GATE PASS" not in log


@pytest.mark.parametrize(
    "missing",
    [
        "PROVCHECK_PRIVATE_SCRUB",
        "PROVCHECK_PREPUSH_GATE",
        "PROVCHECK_GATE_BASE",
        "PROVCHECK_REVIEWED_LOCK_SHA256",
        "PROVCHECK_GATE_LOG",
    ],
)
def test_release_mode_needs_its_whole_environment(tmp_path: Path, missing: str) -> None:
    box = Sandbox(tmp_path)
    box.install()
    done = box.run({missing: ""})
    assert done.returncode != 0, done.stdout
    assert "GATE PASS" not in done.stdout + box.log_text()
    assert missing in done.stdout + done.stderr


def test_release_mode_clean_tree(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install(keep=("clean-tree",))
    ok = box.run()
    assert ok.returncode == 0, box.log_text()
    for plant in ("untracked", "modified"):
        if plant == "untracked":
            (box.repo / "stray.txt").write_text("x\n", encoding="utf-8")
        else:
            (box.repo / "readme.txt").write_text("changed\n", encoding="utf-8")
        bad = box.run()
        assert bad.returncode != 0, (plant, bad.stdout)
        assert "GATE FAIL: clean-tree" in box.log_text(), plant
        (box.repo / "stray.txt").unlink(missing_ok=True)
        box.git("checkout", "--", "readme.txt")
    again = box.run()
    assert again.returncode == 0, again.stdout + again.stderr


@pytest.mark.slow
def test_release_docs_step_mandatory(tmp_path: Path) -> None:
    """Plants: mkdocs.yml deleted; the docs dependency group broken. Each FAILS, never skips."""
    box = Sandbox(tmp_path, copy=("mkdocs.yml", "docs", "pyproject.toml", "uv.lock"))
    box.install(keep=("docs",))
    ok = box.run()
    assert ok.returncode == 0, box.log_text()
    (box.repo / "mkdocs.yml").unlink()
    gone = box.run()
    assert gone.returncode != 0, gone.stdout
    assert "GATE FAIL: docs" in box.log_text()
    assert "== docs: skipped" not in box.log_text()
    box.git("checkout", "--", "mkdocs.yml")
    pyproject = box.repo / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text("utf-8").replace('docs = ["mkdocs>=1.6,<2"]\n', ""), encoding="utf-8"
    )
    broken = box.run()
    assert broken.returncode != 0, broken.stdout
    assert "GATE FAIL: docs" in box.log_text()
    assert "== docs: skipped" not in box.log_text()


def test_normal_mode_keeps_skips_and_the_old_lock_step(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install(pytest="bash -c 'exit 77'")
    done = box.run(release=False)
    assert done.returncode == 0, done.stdout + done.stderr
    log = done.stdout
    assert "== pytest: skipped" in log
    assert "== uv-lock-unchanged: rc=0" in log
    for name in ("lock-delta", "build", "docs", "clean-tree", "members", "acceptance"):
        assert f"== {name}:" not in log


# ---- the suite under the newer Pythons -------------------------------------------------------


def _fake_uv(tmp: Path, *, has_python: bool) -> dict[str, str]:
    """A `uv` that answers `python find` and records every `run` (its environment and arguments)."""
    bin_dir = tmp / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = python ]; then exit ' + ("0" if has_python else "1") + " ; fi\n"
        f'printf \'%s|%s\\n\' "$UV_PROJECT_ENVIRONMENT" "$*" >> "{tmp}/uv.calls"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}


def test_the_newer_python_steps_follow_pytest_in_both_modes() -> None:
    text = (ROOT / "tools" / "gate.sh").read_text(encoding="utf-8")
    steps = re.findall(r"^step (\S+) ", text, flags=re.M)
    assert steps[:3] == ["pytest", "pytest-3.14", "pytest-3.15"]
    release_set = re.search(r'^RELEASE_SET="([^"]*)"', text, flags=re.M)
    assert release_set and release_set.group(1).split()[:3] == steps[:3]
    for name in ("NORMAL_ONLY", "RELEASE_ONLY"):
        only = re.search(rf'^{name}="([^"]*)"', text, flags=re.M)
        assert only and "pytest-3." not in only.group(1)  # they run in the pull-request gate too


def test_a_newer_python_step_runs_the_suite_offline_in_its_own_environment(tmp_path: Path) -> None:
    box = Sandbox(tmp_path)
    box.install(keep=("pytest-3.14", "pytest-3.15"))
    done = box.run(_fake_uv(tmp_path, has_python=True), release=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "== pytest-3.14: rc=0" in done.stdout and "== pytest-3.15: rc=0" in done.stdout
    calls = (tmp_path / "uv.calls").read_text(encoding="utf-8").splitlines()
    for version in ("3.14", "3.15"):
        [call] = [c for c in calls if f"--python {version} " in c]
        env_dir, args = call.split("|", 1)
        assert Path(env_dir).name == f"venv-{version}" and not Path(env_dir).is_relative_to(
            box.repo
        )
        assert args.startswith("run --offline --python")
        assert args.endswith("pytest -q -W error -p no:cacheprovider")  # no coverage
        # The suite's own nested `uv run` (the docs-step test) must not inherit, and so re-sync,
        # the environment this step runs in.
        assert " env -u UV_PROJECT_ENVIRONMENT pytest " in f" {args} "
        assert "--cov" not in args


def test_a_missing_newer_python_is_a_skip_in_normal_mode_and_a_failure_in_release(
    tmp_path: Path,
) -> None:
    box = Sandbox(tmp_path)
    box.install(keep=("pytest-3.14",))
    fake = _fake_uv(tmp_path, has_python=False)
    normal = box.run(fake, release=False)
    assert normal.returncode == 0, normal.stdout + normal.stderr
    assert "== pytest-3.14: skipped" in normal.stdout
    release = box.run(fake)
    assert release.returncode != 0, release.stdout
    assert "GATE FAIL: pytest-3.14" in box.log_text()


def test_no_scratch_run_inherits_the_callers_uv_project_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A nested `uv run` in a scratch checkout would re-sync the environment running the suite.
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "outer-venv"))
    assert "UV_PROJECT_ENVIRONMENT" not in _git_env(tmp_path)
    assert "UV_PROJECT_ENVIRONMENT" not in _scratch_env()
    text = (ROOT / "tools" / "gate.sh").read_text(encoding="utf-8")
    assert re.search(r"^unset UV_PROJECT_ENVIRONMENT\b", text, flags=re.M)
