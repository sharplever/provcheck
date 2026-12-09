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
scan; `PROVCHECK_GATE_ONLY="ruff mypy"` runs just those steps.

Tests run with the network disabled, in the test process and in every process a test starts
(see `tests/conftest.py`); use synthetic fixtures and invented provider names only.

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
| shellcheck | 0.12.0 | CI `lint` (release tarball, sha256 checked before use), `tools/gate.sh` (`PROVCHECK_SHELLCHECK` names the binary) | every tracked `*.sh` |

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
