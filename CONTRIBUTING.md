# Contributing

Thanks for your interest in provcheck.

## Setup

```bash
uv sync
uv run pre-commit install
```

## Checks

```bash
uv run pytest --cov --cov-branch
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

`tools/gate.sh` runs every check below in one go and exits non-zero if any step fails; a step whose
tool is missing prints "skipped". Set `PROVCHECK_PRIVATE_SCRUB` to an executable to add a private
scan; `PROVCHECK_GATE_ONLY="ruff mypy"` runs just those steps. The steps `pytest-3.14` and
`pytest-3.15` run the suite under those Pythons, each in its own environment in the gate's
temporary directory; a missing interpreter is a skip, and the release gate fails on a skip.

Tests run with the network disabled, in the test process and in every process a test starts
(see `tests/conftest.py`); use synthetic fixtures and invented provider names only.

The tests that install the built wheel and sdist (`ci/smoke_dist.sh`, `ci/acceptance.py`) fetch
nothing and read nothing from uv's cache: dependencies and the build backend come from a
wheelhouse that `ci/wheelhouse.py` repacks from the test environment, and `uv pip install` runs
with `--offline --no-index --find-links`. Run them under `uv run`. Unless
`PROVCHECK_UNLOCKED_ENV` is set (the `minimum-versions` and `fresh-resolution` jobs do), the
environment must be the one `uv.lock` describes, or the wheelhouse is refused. The tests of the
pinned shellcheck run when `PROVCHECK_SHELLCHECK` names the binary (the Linux CI jobs set it) and
skip with a reason otherwise. Tests that cannot run on Windows say why in their skip reason, and
`.gitattributes` keeps text files LF so digests of tracked files agree on every platform.

## Quality and security tools

Every tool is pinned to an exact version; CI and pre-commit use the same pins.

| tool | version | where | what it checks |
|---|---|---|---|
| ruff (with the bandit `S` rules) | locked in `uv.lock` | pre-commit, CI `lint` | lint, formatting, security smells; each `noqa: S...` carries its reason |
| mypy (strict) | locked in `uv.lock` | pre-commit, CI `lint` | types in `src/` |
| `tools/public_scrub.py` | this repository | pre-commit, CI `lint` | absolute paths, e-mail addresses, API keys, account ids; prints location and kind only |
| codespell | 2.4.3 | pre-commit, CI `lint` | spelling (settings in `pyproject.toml`) |
| gitleaks | 8.30.1 | pre-commit (staged changes), CI `secrets` (full history) | secrets, with `.gitleaks.toml`; always run with `--redact` |
| pip-audit | 2.10.1 | CI `audit`, also weekly | known vulnerabilities in the locked dependencies |
| zizmor | 1.32.0 | CI `workflows` | GitHub Actions workflow security (least-privilege permissions, no persisted credentials) |
| check-wheel-contents | 0.6.3 | local release gate (CI never builds) | the wheel's file layout |
| twine | 7.0.0 | local release gate (CI never builds) | distribution metadata (`twine check --strict`) |
| shellcheck | 0.12.0 | CI `lint` and the Linux test jobs (release tarball, sha256 checked before use), `tools/gate.sh` (`PROVCHECK_SHELLCHECK` names the binary) | every tracked `*.sh` |

`tests/test_packaging.py` builds the sdist and the wheel offline and checks their contents
against an allowlist (no caches, no absolute paths). The CI pins live in the `env:` block of
`.github/workflows/ci.yml`; remote pre-commit hooks are pinned to a commit with the tag in a
comment; GitHub Actions are pinned to full commit SHAs. To run a pinned tool locally:

```bash
uv tool run codespell==2.4.3
uv tool run zizmor==1.32.0 --offline .github/workflows
uv export --frozen --all-groups --all-extras --no-emit-project --format requirements-txt -o req.txt
uv tool run pip-audit==2.10.1 -r req.txt --require-hashes --disable-pip
```

## Changelog

A changelog fragment is required for user-visible changes: add a file under `changes/`
describing the change. Internal PRs may skip it with the `no-changelog` label.

## Public repository hygiene

Do not commit absolute local paths, personal e-mail addresses, API keys or account ids.
`python tools/public_scrub.py` checks for them and runs in CI and pre-commit.

## Conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
