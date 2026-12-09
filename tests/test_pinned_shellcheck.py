"""The pinned, checksum-verified shellcheck: the binary, the CI step's own commands, the gate.

Tests that need the binary run when PROVCHECK_SHELLCHECK names it (the tarball it came from
sits next to it); they skip otherwise.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"
GATE = ROOT / "tools" / "gate.sh"
CRON = ROOT / "examples" / "watch-cron.sh"
_DOWNLOAD_PREFIX = "https://github.com/koalaman/shellcheck/releases/download/v${SHELLCHECK_VERSION}"


def _pins() -> tuple[str, str]:
    text = CI.read_text(encoding="utf-8")
    version = re.search(r'^  SHELLCHECK_VERSION: "([^"]+)"', text, re.MULTILINE)
    digest = re.search(r'^  SHELLCHECK_SHA256: "([0-9a-f]{64})"', text, re.MULTILINE)
    assert version and digest
    return version.group(1), digest.group(1)


def _ci_step_run(name_prefix: str) -> str:
    """The `run:` block of the CI step whose name starts with the prefix (text parse: no YAML
    library is a test dependency)."""
    lines = CI.read_text(encoding="utf-8").splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.strip().startswith(f"- name: {name_prefix}")
    )
    run = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |")
    indent = len(lines[run]) - len(lines[run].lstrip())
    block = []
    for line in lines[run + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        block.append(line[indent + 2 :] if line.strip() else "")
    return "\n".join(block).strip() + "\n"


@pytest.fixture
def binary() -> Path:
    path = os.environ.get("PROVCHECK_SHELLCHECK")
    if not path:
        pytest.skip(
            "PROVCHECK_SHELLCHECK is not set: the pinned shellcheck is a Linux x86-64 release; "
            "the Linux CI jobs and the local gate set it, the macOS and Windows jobs do not"
        )
    return Path(path)


def _jobs() -> dict[str, str]:
    """The text of each job of ci.yml, by job id (text parse, as above)."""
    text = CI.read_text(encoding="utf-8")
    body = text[text.index("\njobs:\n") :]
    parts = re.split(r"^  ([a-z][a-z-]*):\n", body, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_every_linux_job_that_runs_pytest_sets_up_the_pinned_shellcheck() -> None:
    """Without PROVCHECK_SHELLCHECK the six binary tests skip, and a skip hides a regression."""
    linux = {
        name: body
        for name, body in _jobs().items()
        if "runs-on: ubuntu-latest" in body and re.search(r"run: uv run .*pytest", body)
    }
    assert {"test", "minimum-versions", "fresh-resolution"} <= set(linux)
    for name, body in linux.items():
        assert "SHELLCHECK_SHA256" in body and "sha256sum -c -" in body, name
        assert 'PROVCHECK_SHELLCHECK=$RUNNER_TEMP/shellcheck" >> "$GITHUB_ENV"' in body, name
        # The tarball stays beside the binary: the replay tests look for it there.
        assert '-C "$RUNNER_TEMP" --strip-components=1' in body, name


def _scratch_repo(tmp_path: Path, planted: bool) -> Path:
    repo = tmp_path / "repo"
    (repo / "examples").mkdir(parents=True)
    text = CRON.read_text(encoding="utf-8")
    if planted:
        text += "\nplanted=$(date)\necho $planted\n"  # SC2086: unquoted expansion
    (repo / "examples" / "watch-cron.sh").write_text(text, encoding="utf-8")
    env = _git_env(tmp_path)
    for argv in (["init", "-q"], ["add", "examples/watch-cron.sh"]):
        subprocess.run(["git", *argv], cwd=repo, env=env, check=True)  # noqa: S603, S607
    return repo


def _git_env(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def test_the_pin_is_one_value_in_ci_and_the_gate() -> None:
    version, _ = _pins()
    assert f"SHELLCHECK_VERSION={version}" in GATE.read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert f"| shellcheck | {version} |" in contributing


def test_the_ci_step_downloads_verifies_extracts_and_runs() -> None:
    run = _ci_step_run("shellcheck")
    order = [run.index(s) for s in ("curl ", "sha256sum -c -", "tar ", "--version", "git ls-files")]
    assert order == sorted(order)
    assert '"$RUNNER_TEMP' in run and "$SHELLCHECK_SHA256" in run
    assert _DOWNLOAD_PREFIX in run


def test_the_pinned_binary_is_the_pinned_version(binary: Path) -> None:
    version, _ = _pins()
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True)  # noqa: S603
    assert f"version: {version}" in out.stdout.splitlines()


def test_the_binary_passes_the_cron_wrapper_and_fails_a_planted_sc2086(
    binary: Path, tmp_path: Path
) -> None:
    clean = subprocess.run([str(binary), str(CRON)], capture_output=True, text=True, check=False)  # noqa: S603
    assert clean.returncode == 0, clean.stdout
    scratch = tmp_path / "watch-cron.sh"
    shutil.copy(CRON, scratch)
    scratch.write_text(
        scratch.read_text(encoding="utf-8") + "\nv=$(date)\necho $v\n", encoding="utf-8"
    )
    planted = subprocess.run(  # noqa: S603
        [str(binary), str(scratch)], capture_output=True, text=True, check=False
    )
    assert planted.returncode != 0 and "SC2086" in planted.stdout


def _replay(
    tmp_path: Path, binary: Path, *, planted: bool, sha256: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the CI step's exact `run:` lines under bash -eo pipefail. The one change: the
    release URL's https prefix is a file:// directory holding the local copy of the tarball."""
    version, digest = _pins()
    tarball = binary.parent / f"shellcheck-v{version}.linux.x86_64.tar.xz"
    if not tarball.is_file():
        pytest.skip("the release tarball is not next to the binary")
    served = tmp_path / "served"
    served.mkdir()
    shutil.copy(tarball, served / tarball.name)
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    repo = _scratch_repo(tmp_path, planted)
    script = _ci_step_run("shellcheck").replace(_DOWNLOAD_PREFIX, f"file://{served}")
    assert f"file://{served}" in script
    env = _git_env(tmp_path)
    env.update(
        RUNNER_TEMP=str(runner_temp),
        SHELLCHECK_VERSION=version,
        SHELLCHECK_SHA256=sha256 or digest,
    )
    return subprocess.run(  # noqa: S603
        ["bash", "-eo", "pipefail", "-c", script],  # noqa: S607
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_ci_commands_pass_a_clean_script(binary: Path, tmp_path: Path) -> None:
    done = _replay(tmp_path, binary, planted=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert ": OK" in done.stdout  # sha256sum -c ran and accepted the tarball


def test_the_ci_commands_fail_a_planted_sc2086(binary: Path, tmp_path: Path) -> None:
    done = _replay(tmp_path, binary, planted=True)
    assert done.returncode != 0
    assert ": OK" in done.stdout and "SC2086" in done.stdout


def test_a_wrong_checksum_fails_at_sha256sum(binary: Path, tmp_path: Path) -> None:
    done = _replay(tmp_path, binary, planted=False, sha256="0" * 64)
    assert done.returncode != 0
    assert "FAILED" in done.stdout + done.stderr
    assert not (tmp_path / "runner_temp" / "shellcheck").exists()  # nothing ran after the check


def test_the_gate_step_uses_the_env_binary_and_checks_its_version(
    binary: Path, tmp_path: Path
) -> None:
    version, _ = _pins()
    env = _git_env(tmp_path)
    repo = _scratch_repo(tmp_path, planted=True)
    out_log = tmp_path / "gate.log"
    base = {**env, "PROVCHECK_GATE_ONLY": "shellcheck", "PROVCHECK_SHELLCHECK": str(binary)}
    planted = subprocess.run(  # noqa: S603
        ["bash", str(GATE), str(repo), str(out_log)],  # noqa: S607
        env=base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert planted.returncode != 0 and "GATE FAIL: shellcheck" in planted.stdout
    # A different version is a failure, not a pass: a stub that reports another version.
    stub = tmp_path / "stub"
    stub.write_text("#!/bin/sh\necho 'version: 0.0.1'\n", encoding="utf-8")
    stub.chmod(0o700)
    wrong = subprocess.run(  # noqa: S603
        ["bash", str(GATE), str(repo), str(out_log)],  # noqa: S607
        env={**base, "PROVCHECK_SHELLCHECK": str(stub)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrong.returncode != 0 and "GATE FAIL: shellcheck" in wrong.stdout
    assert f"pinned {version}" in out_log.read_text(encoding="utf-8")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="needs a POSIX bash: it runs the bash script tools/gate.sh",
)
def test_a_missing_shellcheck_binary_is_a_skip_in_the_gate(tmp_path: Path) -> None:
    repo = _scratch_repo(tmp_path, planted=True)
    out_log = tmp_path / "gate.log"
    env = {**_git_env(tmp_path), "PROVCHECK_GATE_ONLY": "shellcheck"}
    env["PROVCHECK_SHELLCHECK"] = str(tmp_path / "absent")
    done = subprocess.run(  # noqa: S603
        ["bash", str(GATE), str(repo), str(out_log)],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "== shellcheck: skipped" in done.stdout
