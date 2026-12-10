#!/usr/bin/env bash
# Full local gate. Usage: tools/gate.sh [REPO_DIR] [OUT_LOG]
# Every step's own exit status is recorded (pipefail, no tail on the status path); the script
# exits non-zero if any step failed. A step whose tool is not available is "skipped", not failed.
#   PROVCHECK_PRIVATE_SCRUB  path of an executable for an extra scan supplied by the maintainer (optional)
#   PROVCHECK_SHELLCHECK     path of the pinned shellcheck binary (default: shellcheck on PATH)
#   PROVCHECK_GATE_ONLY      space-separated step names to run instead of all of them
#
# Release mode (PROVCHECK_GATE_MODE=release) is the gate of a release candidate. Nothing may be
# skipped, filtered or left out, and the lock may change only as reviewed:
#   PROVCHECK_PRIVATE_SCRUB          executable taking one directory (the tree of HEAD)
#   PROVCHECK_PREPUSH_GATE           executable `<repo> <rev>`: an extra pre-push check supplied by the maintainer
#   PROVCHECK_GATE_BASE              trusted base revision for the lock check
#   PROVCHECK_REVIEWED_LOCK_SHA256   SHA-256 of the reviewed `git diff BASE HEAD -- uv.lock`
#   PROVCHECK_GATE_LOG               the log file (kept outside the checkout)
#   PROVCHECK_TWINE                  twine to run (default: the pinned venv's twine, else uv tool run)
# Any of these unset: the gate fails. A skipped step fails. PROVCHECK_GATE_ONLY is refused.
set -u -o pipefail
# Every step uses the checkout's own environment; only the newer-Python steps name their own.
unset UV_PROJECT_ENVIRONMENT
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
R=${1:-$here}
cd "$R" || exit 2
TMP=$(mktemp -d) || exit 2
trap 'rm -rf "$TMP"' EXIT
release=0
[ "${PROVCHECK_GATE_MODE:-}" = release ] && release=1
OUT=${2:-$TMP/gate.log}
refuse() { echo "GATE REFUSED: $*"; exit 2; }
if [ "$release" -eq 1 ]; then
  [ -z "${PROVCHECK_GATE_ONLY:-}" ] || refuse "PROVCHECK_GATE_ONLY is not allowed in release mode"
  for v in PROVCHECK_PRIVATE_SCRUB PROVCHECK_PREPUSH_GATE PROVCHECK_GATE_BASE \
    PROVCHECK_REVIEWED_LOCK_SHA256 PROVCHECK_GATE_LOG; do
    [ -n "${!v:-}" ] || refuse "$v is not set (release mode)"
  done
  [ -x "$PROVCHECK_PRIVATE_SCRUB" ] || refuse "PROVCHECK_PRIVATE_SCRUB is not executable"
  [ -x "$PROVCHECK_PREPUSH_GATE" ] || refuse "PROVCHECK_PREPUSH_GATE is not executable"
  [[ "$PROVCHECK_REVIEWED_LOCK_SHA256" =~ ^[0-9a-f]{64}$ ]] \
    || refuse "PROVCHECK_REVIEWED_LOCK_SHA256 is not 64 lowercase hex digits"
  git rev-parse --verify -q "$PROVCHECK_GATE_BASE^{commit}" > /dev/null \
    || refuse "PROVCHECK_GATE_BASE is not a commit of this repository"
  [ -z "${2:-}" ] || [ "$2" = "$PROVCHECK_GATE_LOG" ] \
    || refuse "the log argument differs from PROVCHECK_GATE_LOG"
  OUT=$PROVCHECK_GATE_LOG
fi
fails=()
ran=()
# Steps that run in one mode only; every other step runs in both.
NORMAL_ONLY=" uv-lock-unchanged "
RELEASE_ONLY=" prepush-gate lock-delta frozen-sync workflow-audit ci-never-publishes build check-wheel-contents twine-check docs members acceptance clean-tree changelog-date "
# The exact set a release run must have run (any other or missing step fails the run).
RELEASE_SET=" pytest pytest-3.14 pytest-3.15 ruff format mypy public-scrub private-scrub prepush-gate codespell gitleaks lock-delta frozen-sync shellcheck workflow-audit ci-never-publishes build check-wheel-contents twine-check docs members acceptance clean-tree changelog-date "
wanted() { [ -z "${PROVCHECK_GATE_ONLY:-}" ] || [[ " $PROVCHECK_GATE_ONLY " == *" $1 "* ]]; }
in_mode() {
  if [ "$release" -eq 1 ]; then [[ "$NORMAL_ONLY" != *" $1 "* ]]; else [[ "$RELEASE_ONLY" != *" $1 "* ]]; fi
}
step() { # name, command...
  local name=$1; shift
  wanted "$name" || return 0
  in_mode "$name" || return 0
  ran+=("$name")
  local log; log=$(mktemp "$TMP/step.XXXX")
  "$@" > "$log" 2>&1; local rc=$?
  if [ "$rc" -eq 77 ] && [ "$release" -eq 0 ]; then
    echo "== $name: skipped" >> "$OUT"
  else
    { echo "== $name: rc=$rc"; tail -12 "$log"; } >> "$OUT"
    [ "$rc" -eq 0 ] || fails+=("$name")
  fi
  rm -f "$log"
}
privscrub() {
  if [ "$release" -eq 1 ]; then
    # The tracked tree of HEAD, extracted outside the checkout; the scrub takes one directory.
    local d="$TMP/scrub"
    mkdir "$d" && git archive HEAD | tar -x -C "$d" && "$PROVCHECK_PRIVATE_SCRUB" "$d"
    return
  fi
  [ -n "${PROVCHECK_PRIVATE_SCRUB:-}" ] && [ -x "$PROVCHECK_PRIVATE_SCRUB" ] || return 77
  "$PROVCHECK_PRIVATE_SCRUB"
}
lockdiff() {
  local base=main
  git rev-parse --verify -q origin/main > /dev/null && base=origin/main
  git diff --quiet "$base" -- uv.lock
}
SHELLCHECK_VERSION=0.12.0 # same pin as .github/workflows/ci.yml
shellcheck_scan() {
  local sc=${PROVCHECK_SHELLCHECK:-shellcheck}
  command -v "$sc" > /dev/null || return 77
  local have; have=$("$sc" --version | sed -n 's/^version: //p')
  if [ "$have" != "$SHELLCHECK_VERSION" ]; then
    echo "shellcheck version '$have' is not the pinned $SHELLCHECK_VERSION"
    return 1
  fi
  git ls-files -z '*.sh' | xargs -0 "$sc"
}
# The suite under another Python, in its own environment inside the gate's temporary directory
# (the checkout's .venv is untouched), offline, warnings as errors, no coverage. The normal-mode
# gate skips it when that Python is not installed; the release gate treats a skip as a failure.
pytest_under() { # python version, e.g. 3.14
  local v=$1
  uv python find --offline "$v" > /dev/null 2>&1 || { echo "Python $v is not installed"; return 77; }
  # The suite itself runs `uv run` in scratch checkouts; unset here, so those never re-sync this environment.
  UV_PROJECT_ENVIRONMENT="$TMP/venv-$v" uv run --offline --python "$v" \
    env -u UV_PROJECT_ENVIRONMENT pytest -q -W error -p no:cacheprovider
}
gitleaks_scan() {
  command -v gitleaks > /dev/null || return 77
  gitleaks git . --config .gitleaks.toml --redact=100 --no-banner
}
# ---- release-only steps ----
ZIZMOR_VERSION=1.32.0 # same pin as .github/workflows/ci.yml
CODESPELL_VERSION=2.4.3
prepush() { "$PROVCHECK_PREPUSH_GATE" "$R" HEAD; }
locks() {
  python3 tools/lock_delta.py --repo . --base "$PROVCHECK_GATE_BASE" \
    --reviewed "$PROVCHECK_REVIEWED_LOCK_SHA256"
}
frozen() { uv lock --check --offline && uv sync --locked --offline --all-groups --all-extras --dry-run; }
cleantree() {
  local dirty; dirty=$(git status --porcelain --untracked-files=all) || return 1
  [ -z "$dirty" ] || { echo "the working tree is not clean:"; echo "$dirty"; return 1; }
}
# The build runs on `git archive HEAD` in a temp directory outside the checkout; every later
# step reads the one wheel and the one sdist it leaves in $TMP/dist.
buildpair() {
  local src="$TMP/src"
  mkdir "$src" "$TMP/dist" || return 1
  git archive HEAD | tar -x -C "$src" || return 1
  local epoch; epoch=$(git log -1 --format=%ct) || return 1
  (cd "$src" && SOURCE_DATE_EPOCH=$epoch uv build --offline --out-dir "$TMP/dist") || return 1
  pair
}
pair() {
  local w=("$TMP"/dist/*.whl) s=("$TMP"/dist/*.tar.gz)
  [ "${#w[@]}" -eq 1 ] && [ -f "${w[0]}" ] && [ "${#s[@]}" -eq 1 ] && [ -f "${s[0]}" ] \
    || { echo "expected exactly one wheel and one sdist in the build output"; return 1; }
  WHEEL=${w[0]}; SDIST=${s[0]}
}
wheelcheck() { pair && uv tool run --offline check-wheel-contents "$WHEEL"; }
twinecheck() {
  pair || return 1
  local tw=${PROVCHECK_TWINE:-$HOME/.local/share/sharplever/tools/twine-venv/bin/twine}
  if [ -x "$tw" ]; then "$tw" check --strict "$WHEEL" "$SDIST"
  else uv tool run --offline twine check --strict "$WHEEL" "$SDIST"; fi
}
members() { pair && python3 ci/check_members.py --wheel "$WHEEL" --sdist "$SDIST"; }
# The clock and the project version are read here, inside the release-only step, never in the
# arguments of `step` (those would be expanded in normal mode too).
changelogdate() {
  local day version
  day=$(date -u +%F) || return 1
  version=$(python3 -c 'import sys, tomllib
with open("pyproject.toml", "rb") as f:
    sys.stdout.write(tomllib.load(f)["project"]["version"])') || return 1
  python3 ci/changelog_date.py CHANGELOG.md --today "$day" --version "$version"
}
acceptance() { pair && uv run --offline python ci/acceptance.py --wheel "$WHEEL" --sdist "$SDIST"; }
: > "$OUT"
if [ "$release" -eq 1 ]; then # bind the log to the commit, tree, base and interpreter setting it ran on
  {
    echo "commit $(git rev-parse HEAD)"
    echo "tree $(git rev-parse 'HEAD^{tree}')"
    echo "base $(git rev-parse "$PROVCHECK_GATE_BASE^{commit}")"
    echo "uv_python ${UV_PYTHON:-unset}"
  } >> "$OUT"
fi
step pytest uv run --offline pytest -q -W error --cov --cov-branch -p no:cacheprovider
step pytest-3.14 pytest_under 3.14
step pytest-3.15 pytest_under 3.15
step ruff uv run --offline ruff check .
step format uv run --offline ruff format --check .
step mypy uv run --offline mypy src
step public-scrub python3 tools/public_scrub.py
step private-scrub privscrub
step prepush-gate prepush
step codespell uv tool run --offline "codespell==$CODESPELL_VERSION"
step shellcheck shellcheck_scan
step gitleaks gitleaks_scan
step uv-lock-unchanged lockdiff
step lock-delta locks
step frozen-sync frozen
step workflow-audit uv tool run --offline "zizmor==$ZIZMOR_VERSION" --offline .github/workflows
step ci-never-publishes uv run --offline pytest -q -W error -p no:cacheprovider tests/test_ci_never_publishes.py
step build buildpair
step check-wheel-contents wheelcheck
step twine-check twinecheck
step docs uv run --offline --only-group docs mkdocs build --strict -d "$TMP/site"
step members members
step acceptance acceptance
step clean-tree cleantree
step changelog-date changelogdate
if [ "$release" -eq 1 ]; then
  have=$(printf '%s\n' "${ran[@]}" | LC_ALL=C sort | tr '\n' ' ')
  want=$(tr ' ' '\n' <<< "$RELEASE_SET" | grep -v '^$' | LC_ALL=C sort | tr '\n' ' ')
  if [ "$have" != "$want" ]; then
    { echo "== step-set: rc=1"; echo "ran:  $have"; echo "want: $want"; } >> "$OUT"
    fails+=("step-set")
  fi
fi
if [ ${#fails[@]} -eq 0 ]; then echo "GATE PASS" >> "$OUT"; else echo "GATE FAIL: ${fails[*]}" >> "$OUT"; fi
grep -E '^== |^GATE' "$OUT"
[ ${#fails[@]} -eq 0 ]
