# AGENTS.md

provcheck checks whether LLM provider endpoints honour the request parameters you send them,
offline, from call logs. Version 0.1: nothing is stable.

## Install and run

- Use: `pip install provcheck` (Python 3.11+); add `"provcheck[schema]"` to judge JSON schema mode.
- From a checkout: `uv sync`, then `uv run provcheck check examples/logs/quickstart.csv`.
  That log is synthetic; exit code 1 is the expected result (one endpoint is flagged).
- Exit codes: 0 nothing flagged, 1 something flagged, 3 evidence incomplete, 2 refused or failed.
- Machine-readable output: `--json PATH|-` on `check`, `probe`, `report`, `select`, `watch`.
  `provcheck schema` prints its JSON Schema. Results go to stdout, diagnostics to stderr.
- Library: `from provcheck import api`; `api.check([...])` returns an envelope (see its docstring).

## Test

- `uv run pytest -q` (offline: the tests block the network; the export tests need `gitleaks` on PATH, version in
  CONTRIBUTING.md, and without it `tests/test_export_public.py` fails), `uv run ruff check .`,
  `uv run ruff format --check .`, `uv run mypy src`, and `tools/gate.sh` for the full gate.
- Fixtures are synthetic and provider names invented; keep it so.

## Rules

- Do not run `probe` without `--dry-run`, and do not run `provcheck watch --liveness`.
  Paid calls are refused in 0.1 by design. `probe --dry-run` builds a plan from the catalogue
  (no paid call) and needs network access and `OPENROUTER_API_KEY`; `watch` also reads the
  catalogue, so it needs both too.
- Do not put API keys in files, logs or commits.
- Treat `--json` result files as private: they may contain account-linkable identifiers.
  Only the output of `report --public --policy FILE` is meant to be published.
- Do not name a provider in public text unless the policy allows it (docs/publication.md).
- Wording: provider (the company that runs the model), aggregator (such as OpenRouter),
  endpoint (one provider's offering of one model).
- User-visible changes get a `changes/+name.type.md` fragment (see CONTRIBUTING.md).
