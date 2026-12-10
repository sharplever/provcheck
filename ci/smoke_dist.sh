#!/usr/bin/env bash
# Exact-artifact smoke. Usage: ci/smoke_dist.sh WHEEL SDIST [FIXTURE]
# Installs the given wheel into a clean venv, then, separately, the given sdist into another
# one (built from the sdist), both in a temporary directory outside the checkout. In each:
# `provcheck --version` equals the version in the wheel's METADATA, `--help`, `schema`, and the
# quickstart of the docs on the synthetic FIXTURE (default: the quickstart log next to this
# script), copied to a scratch directory first. Nothing is fetched and nothing is read from uv's
# cache: dependencies (and the sdist's build backend) come from a wheelhouse, a directory of
# wheels given with --no-index --find-links. PROVCHECK_WHEELHOUSE names a ready one; otherwise
# one is built here by ci/wheelhouse.py from the environment of the `python3` on PATH (run this
# script under `uv run`). Unless PROVCHECK_UNLOCKED_ENV is set, that environment must be the one
# uv.lock describes. Exit 0 only if every step of both passes.
set -u -o pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: smoke_dist.sh WHEEL SDIST [FIXTURE]" >&2
  exit 2
fi
# Nothing of the caller's Python environment reaches a child process.
for v in $(compgen -e | grep '^PYTHON'); do unset "$v"; done
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/.." && pwd -P)
abspath() { (cd "$(dirname "$1")" 2> /dev/null && printf '%s/%s\n' "$(pwd -P)" "$(basename "$1")"); }
wheel=$(abspath "$1")
sdist=$(abspath "$2")
fixture=$(abspath "${3:-$here/acceptance_fixtures/quickstart.csv}")
for f in "$wheel" "$sdist" "$fixture"; do
  [ -f "$f" ] || { echo "FAIL: not a file: $f" >&2; exit 2; }
done
[ "$wheel" != "$sdist" ] || { echo "FAIL: wheel and sdist are the same file" >&2; exit 2; }
command -v uv > /dev/null || { echo "FAIL: uv is not on PATH" >&2; exit 2; }
TMP=$(mktemp -d) || exit 2
TMP=$(cd "$TMP" && pwd -P)
trap 'rm -rf "$TMP"' EXIT
case "$TMP/" in
  "$root"/*) echo "FAIL: scratch directory is inside the checkout" >&2; exit 2 ;;
esac
fails=0
bad() { echo "FAIL: $*"; fails=$((fails + 1)); }

# Wheel: a zip with METADATA (name, version). Sdist: a .tar.gz whose PKG-INFO has the same ones.
meta=$(python3 -I - "$wheel" "$sdist" << 'PY'
import sys, tarfile, zipfile

def fields(text):
    out = {}
    for line in text.splitlines():
        if line.startswith(("Name: ", "Version: ")) and line.split(": ")[0] not in out:
            out[line.split(": ")[0]] = line.split(": ", 1)[1].strip()
        if not line.strip():
            break
    return out

try:
    with zipfile.ZipFile(sys.argv[1]) as z:
        name = next(n for n in z.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA"))
        wheel = fields(z.read(name).decode())
except Exception:
    print("not a wheel")
    sys.exit(1)
try:
    with tarfile.open(sys.argv[2], "r:gz") as t:
        names = [m.name for m in t.getmembers() if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO")]
        sd = fields(t.extractfile(names[0]).read().decode())
except Exception:
    print("not an sdist")
    sys.exit(1)
norm = lambda n: n.lower().replace("_", "-").replace(".", "-")
if norm(wheel.get("Name", "")) != norm(sd.get("Name", "")) or wheel.get("Version") != sd.get("Version"):
    print("sdist PKG-INFO does not match the wheel")
    sys.exit(1)
print(wheel["Version"])
PY
) || { echo "FAIL: $meta" >&2; exit 2; }
version=$meta
[ -n "$version" ] || { echo "FAIL: no Version in the wheel's METADATA" >&2; exit 1; }
echo "wheel METADATA version: $version"

wheelhouse=${PROVCHECK_WHEELHOUSE:-}
if [ -z "$wheelhouse" ]; then
  wheelhouse=$TMP/wheelhouse
  lock=()
  if [ -z "${PROVCHECK_UNLOCKED_ENV:-}" ] && [ -f "$root/uv.lock" ]; then lock=(--lock "$root/uv.lock"); fi
  python3 -I "$here/wheelhouse.py" "$wheelhouse" ${lock[@]+"${lock[@]}"} > "$TMP/wheelhouse.log" 2>&1 \
    || { cat "$TMP/wheelhouse.log" >&2; echo "FAIL: cannot build the wheelhouse" >&2; exit 2; }
fi
[ -d "$wheelhouse" ] || { echo "FAIL: not a directory: $wheelhouse" >&2; exit 2; }
wheelhouse=$(cd "$wheelhouse" && pwd -P)
pip_install() { # venv, args...
  local venv=$1; shift
  uv pip install -q --python "$venv/bin/python" --offline --no-index --find-links "$wheelhouse" "$@"
}

smoke_one() { # label, artifact
  local label=$1 artifact=$2 venv=$TMP/venv-$1 work=$TMP/work-$1
  echo "== $label: $(basename "$artifact")"
  uv venv -q --python "$(command -v python3)" "$venv" || { bad "$label: venv"; return; }
  pip_install "$venv" "$artifact" || { bad "$label: install"; return; }
  mkdir -p "$work" && cp "$fixture" "$work/quickstart.csv"
  local bin=$venv/bin/provcheck
  [ -x "$bin" ] || { bad "$label: no console script provcheck"; return; }
  local where
  where=$("$venv/bin/python" -I -c 'import provcheck; print(provcheck.__file__)' 2>&1)
  case "$where" in
    "$venv"/*) ;;
    *) bad "$label: provcheck is not imported from the venv ($where)"; return ;;
  esac
  [ "$(head -c2 "$bin")" = "#!" ] && [[ "$(head -n1 "$bin")" == "#!$venv/bin/python"* ]] \
    || { bad "$label: the console script does not run the venv's python"; return; }
  local out rc
  cd "$work" || return
  out=$("$bin" --version 2>&1); rc=$?
  if [ "$rc" -ne 0 ] || [ "$out" != "provcheck $version" ]; then
    bad "$label: --version rc=$rc '$out' (expected 'provcheck $version')"
  fi
  out=$("$bin" --help 2>&1); rc=$?
  if [ "$rc" -ne 0 ] || [[ "$out" != *"check"* ]]; then bad "$label: --help rc=$rc"; fi
  out=$("$bin" schema 2> /dev/null); rc=$?
  if [ "$rc" -ne 0 ] || ! printf '%s' "$out" | "$venv/bin/python" -I -c 'import json,sys; json.load(sys.stdin)'; then
    bad "$label: schema rc=$rc or not JSON"
  fi
  out=$("$bin" check quickstart.csv 2>&1); rc=$?
  if [ "$rc" -ne 1 ] || [[ "$out" != *"24 calls"* ]] \
    || ! grep -q 'bravo/int4 .*reasoning_off  flagged' <<< "$out" \
    || ! grep -q 'acme/fp8 .*reasoning_off  no violation observed  k/n 0/12' <<< "$out" \
    || grep -q 'acme/fp8 .*reasoning_off  flagged' <<< "$out"; then
    bad "$label: quickstart rc=$rc (expected 1 with only bravo/int4 flagged)"
  fi
  cd "$TMP" || return
  [ "$fails" -eq 0 ] && echo "ok  : $label"
}

smoke_one wheel "$wheel"
smoke_one sdist "$sdist"
if [ "$fails" -ne 0 ]; then
  echo "SMOKE FAILED ($fails)"
  exit 1
fi
echo "SMOKE PASSED"
