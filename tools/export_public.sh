#!/usr/bin/env bash
# Export one reviewed commit as a fresh, single-root, SSH-signed repository, and refuse every defect
# before any ref exists in the output directory.
#   tools/export_public.sh <src-repo> <reviewed-commit> <out-dir> [--expect-root <sha>]
# Environment (all required):
#   PROVCHECK_SIGNING_KEY    private key file that signs the root commit
#   PROVCHECK_EXPORT_DATE    fixed author and committer date (the export is deterministic)
#   PROVCHECK_PRIVATE_SCRUB  executable taking one directory (an extra scan supplied by the maintainer)
# Output: yes/no lines with counts, never matched text. The last line is "root <sha>" on success
# and "refused <reason>" on refusal. The export is built in a temporary directory and moved to
# <out-dir> only after every check has passed.
set -u -o pipefail

AT="@" # assembled so this file never holds a literal address
PRINCIPAL="sharplever${AT}users.noreply.github.com"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ORIG_HOME=${HOME:-/nonexistent}

refuse() { echo "refused $1"; exit 1; }

[ $# -eq 3 ] || [ $# -eq 5 ] || refuse "usage"
src=$1; commit=$2; out=$3
expect=""
if [ $# -eq 5 ]; then
  [ "$4" = "--expect-root" ] || refuse "usage"
  expect=$5
  [[ "$expect" =~ ^[0-9a-f]{40}$ ]] || refuse "expect-root is not a commit id"
fi
[ -n "${PROVCHECK_SIGNING_KEY:-}" ] && [ -f "$PROVCHECK_SIGNING_KEY" ] || refuse "signing key"
[[ "${PROVCHECK_EXPORT_DATE:-}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] \
  || refuse "export date"
[ -n "${PROVCHECK_PRIVATE_SCRUB:-}" ] && [ -x "$PROVCHECK_PRIVATE_SCRUB" ] || refuse "private scrub"
[ -d "$src" ] || refuse "source repository"
if [ -e "$out" ]; then
  [ -d "$out" ] && [ -z "$(ls -A "$out")" ] || refuse "out-dir exists and is not empty"
fi

TMP=$(mktemp -d) || exit 2
trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/home"
# Every git call is isolated from the machine's configuration and identity.
# Every inherited GIT_* variable goes (config counts and parameters, common dir, template dir, ...).
for v in $(compgen -e | grep '^GIT_'); do unset "$v"; done
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 HOME="$TMP/home"

# 1. The reviewed commit and the reviewed list of paths.
commit=$(git -C "$src" rev-parse --verify -q "$commit^{commit}") || refuse "reviewed commit"
git -C "$src" ls-tree -r -z --name-only "$commit" | tr '\0' '\n' | LC_ALL=C sort > "$TMP/tracked.txt" \
  || refuse "reviewed commit tree"
git -C "$src" show "$commit:ci/export_paths.txt" 2> /dev/null | LC_ALL=C sort > "$TMP/listed.txt" \
  || refuse "reviewed list missing"
[ -s "$TMP/listed.txt" ] || refuse "reviewed list missing"
n_tracked=$(wc -l < "$TMP/tracked.txt" | tr -d ' ')
extra=$(LC_ALL=C comm -23 "$TMP/tracked.txt" "$TMP/listed.txt" | wc -l | tr -d ' ')
missing=$(LC_ALL=C comm -13 "$TMP/tracked.txt" "$TMP/listed.txt" | wc -l | tr -d ' ')
echo "tracked files $n_tracked, outside the list $extra, listed but missing $missing"
[ "$extra" -eq 0 ] && [ "$missing" -eq 0 ] || refuse "tracked files differ from the reviewed list"
state=$(grep -cE '(^|/)(\.super[p]owers|__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache|\.hypothesis|\.venv|\.git)(/|$)|(^|/)\.coverage$|\.pyc$' \
  "$TMP/tracked.txt")
echo "local-state paths $state"
[ "$state" -eq 0 ] || refuse "local-state paths are tracked"

# 2. The version, the message and the key file, checked before the repository is created.
version=$(git -C "$src" show "$commit:pyproject.toml" 2> /dev/null | python3 -c '
import sys, tomllib
print(tomllib.loads(sys.stdin.read())["project"]["version"])' 2> /dev/null) || refuse "version unreadable"
[[ "$version" =~ ^[0-9]+(\.[0-9]+){1,3}([.-]?[A-Za-z0-9]+)*$ ]] || refuse "version is not a plain version"
message="provcheck $version"
signers=$(git -C "$src" show "$commit:.github/allowed_signers" 2> /dev/null) || refuse "allowed signers missing"
n_signers=$(printf '%s\n' "$signers" | grep -c .)
signer_ok=$(printf '%s\n' "$signers" | grep -cE "^${PRINCIPAL//./\\.} namespaces=\"git\" ssh-ed25519 [A-Za-z0-9+/]+={0,2}$")
echo "allowed signers lines $n_signers, exact $signer_ok"
[ "$n_signers" -eq 1 ] && [ "$signer_ok" -eq 1 ] || refuse "allowed signers is not exactly the brand principal and one key"

# 3. A fresh repository from the tracked files of that commit only.
repo="$TMP/repo"
mkdir "$repo"
git -C "$src" archive --format=tar "$commit" | tar -x -C "$repo" || refuse "archive"
git -C "$repo" init -q -b main || refuse "init"
git -C "$repo" add -A -f > /dev/null 2>&1 || refuse "add"
git -C "$repo" ls-files | LC_ALL=C sort | cmp -s - "$TMP/listed.txt" || refuse "exported files differ from the list"
# The staged tree must be byte-for-byte the reviewed tree (no export-subst or normalisation rewrite).
tree=$(git -C "$repo" write-tree) || refuse "write-tree"
[ "$tree" = "$(git -C "$src" rev-parse "$commit^{tree}")" ] || refuse "exported tree differs from the reviewed tree"
echo "tree identical to the reviewed tree yes"
export GIT_AUTHOR_NAME=sharplever GIT_AUTHOR_EMAIL="$PRINCIPAL" \
  GIT_COMMITTER_NAME=sharplever GIT_COMMITTER_EMAIL="$PRINCIPAL" \
  GIT_AUTHOR_DATE="$PROVCHECK_EXPORT_DATE" GIT_COMMITTER_DATE="$PROVCHECK_EXPORT_DATE"
sign=(-c gpg.format=ssh -c "user.signingkey=$PROVCHECK_SIGNING_KEY"
  -c "gpg.ssh.allowedSignersFile=$repo/.github/allowed_signers")
# The commit object is made without a ref: no ref exists until every check below has passed.
root=$(git -C "$repo" "${sign[@]}" commit-tree -S "$tree" -m "$message" 2> /dev/null) || refuse "commit"
git -C "$repo" "${sign[@]}" verify-commit "$root" > /dev/null 2>&1 || refuse "signature does not verify"
echo "signature verified yes"

# 4. Shape checks on the single commit.
shape() { # expected number of refs
  local n_commits n_tags n_refs body
  n_commits=$(git -C "$repo" rev-list --count "$root")
  [ "$(git -C "$repo" rev-list --all --count)" -eq "$(( $1 ))" ] || return 1
  n_tags=$(git -C "$repo" for-each-ref refs/tags | wc -l | tr -d ' ')
  n_refs=$(git -C "$repo" for-each-ref | wc -l | tr -d ' ')
  body=$(git -C "$repo" log -1 --format=%B "$root")
  local ident trailers
  ident=$(git -C "$repo" log -1 --format='%an <%ae>|%cn <%ce>' "$root")
  trailers=$(git -C "$repo" log -1 --format=%B "$root" | git interpret-trailers --parse | grep -c .)
  echo "commits $n_commits, tags $n_tags, refs $n_refs, trailers $trailers"
  [ "$n_commits" -eq 1 ] && [ "$n_tags" -eq 0 ] && [ "$n_refs" -eq "$1" ] && [ "$trailers" -eq 0 ] || return 1
  [ "$body" = "$message" ] || return 1
  [ "$ident" = "sharplever <$PRINCIPAL>|sharplever <$PRINCIPAL>" ] || return 1
  [ "$(git -C "$repo" rev-parse "$root^{tree}")" = "$tree" ] || return 1
}
shape 0 || refuse "commit shape, message or identity"

# 5. Scans on that commit. A scan of the repository itself covers the worktree and the .git directory;
# the metadata dump covers the commit text, the signature and the key file.
mkdir "$TMP/meta"
git -C "$repo" cat-file -p "$root" > "$TMP/meta/commit.txt" || refuse "metadata dump"
git -C "$repo" log -1 --format='%an|%ae|%cn|%ce|%s|%b' "$root" > "$TMP/meta/log.txt" || refuse "metadata dump"
cp "$repo/.github/allowed_signers" "$TMP/meta/allowed_signers" || refuse "metadata dump"
[ -s "$TMP/meta/commit.txt" ] && [ -s "$TMP/meta/log.txt" ] && [ -s "$TMP/meta/allowed_signers" ] \
  || refuse "metadata dump is empty"
# The brand principal is the one address the export must hold; it is verified exactly above, so it is
# masked (in the worktree copy of the signers file and in the metadata dump) while the private scrub runs.
# `-i.bak` with the suffix attached is the one in-place form GNU and BSD sed both accept; the
# backups are removed before any scan sees them.
sed -i.bak "s/${PRINCIPAL//./\\.}/PRINCIPAL/g" "$TMP"/meta/* "$repo/.github/allowed_signers" || refuse "masking"
rm -f "$TMP"/meta/*.bak "$repo/.github/allowed_signers.bak" || refuse "masking"
for d in "$repo" "$TMP/meta"; do
  HOME=$ORIG_HOME "$PROVCHECK_PRIVATE_SCRUB" "$d" > "$TMP/scrub.out" 2>&1 || {
    echo "private scrub clean no ($(wc -l < "$TMP/scrub.out" | tr -d ' ') output lines)"
    refuse "private scrub"
  }
done
git -C "$repo" checkout -q -- .github/allowed_signers || refuse "restore of the signers file"
echo "private scrub clean yes"
(cd "$repo" && python3 "$here/tools/public_scrub.py" > /dev/null 2> "$TMP/pub.err") || {
  echo "public scrub clean no ($(wc -l < "$TMP/pub.err" | tr -d ' ') findings)"
  refuse "public scrub"
}
echo "public scrub clean yes"
(cd "$repo" && python3 "$here/tools/public_scrub.py" "$TMP"/meta/* > /dev/null 2>&1) || refuse "public scrub of metadata"
command -v gitleaks > /dev/null || refuse "gitleaks not available"
[ -f "$repo/.gitleaks.toml" ] || refuse "gitleaks config missing"
gitleaks git "$repo" --config "$repo/.gitleaks.toml" --log-opts "$root" --redact=100 --no-banner --no-color \
  > "$TMP/leaks.out" 2>&1 || {
  echo "gitleaks clean no"
  refuse "gitleaks"
}
echo "gitleaks clean yes"
[ -d "$repo/.github/workflows" ] || refuse "no workflows to inspect"
(cd "$repo" && HOME=$ORIG_HOME uv tool run --offline zizmor --offline .github/workflows > "$TMP/zizmor.out" 2>&1) || {
  echo "zizmor clean no"
  refuse "zizmor"
}
echo "zizmor clean yes"

# Generated outputs: build the sdist and the wheel from the exported tree and scan what they hold.
grep -q '^\[build-system\]' "$repo/pyproject.toml" || refuse "no build-system to inspect"
mkdir "$TMP/buildsrc" "$TMP/dist" "$TMP/gen"
git -C "$repo" archive --format=tar "$tree" | tar -x -C "$TMP/buildsrc" || refuse "build input"
(cd "$TMP/buildsrc" && HOME=$ORIG_HOME uv build --offline --out-dir "$TMP/dist" > "$TMP/build.out" 2>&1) \
  || refuse "build of the generated outputs"
n_built=0
for f in "$TMP"/dist/*; do
  n_built=$((n_built + 1))
  mkdir "$TMP/gen/$n_built"
  case $f in
    *.whl) python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$f" "$TMP/gen/$n_built" ;;
    *.tar.gz) tar -x -C "$TMP/gen/$n_built" -f "$f" ;;
    *) false ;;
  esac || refuse "unpack of the generated outputs"
done
[ "$n_built" -eq 2 ] || refuse "generated outputs are not exactly a wheel and an sdist"
find "$TMP/gen" -type f | sed "s|^$TMP/gen/||" > "$TMP/gen-names.txt"
n_gen=$(wc -l < "$TMP/gen-names.txt" | tr -d ' ')
echo "generated outputs $n_built, files $n_gen"
HOME=$ORIG_HOME "$PROVCHECK_PRIVATE_SCRUB" "$TMP/gen" > /dev/null 2>&1 || {
  echo "generated outputs private scrub clean no"
  refuse "private scrub of the generated outputs"
}
(cd "$TMP/gen" && find . -type f -print0 | xargs -0 python3 "$here/tools/public_scrub.py" > /dev/null 2>&1) || {
  echo "generated outputs public scrub clean no"
  refuse "public scrub of the generated outputs"
}
echo "generated outputs clean yes"

shape 0 > /dev/null || refuse "commit shape changed during the scans"
git -C "$repo" "${sign[@]}" verify-commit "$root" > /dev/null 2>&1 || refuse "signature changed during the scans"
[ "$(git -C "$repo" write-tree)" = "$tree" ] || refuse "export index changed during the scans"

# 6. The pin, then publish into the out-dir.
if [ -n "$expect" ] && [ "$root" != "$expect" ]; then
  echo "root matches the pin no"
  refuse "root differs from the pinned root"
fi
[ -z "$expect" ] || echo "root matches the pin yes"
git -C "$repo" update-ref refs/heads/main "$root" || refuse "ref"
git -C "$repo" symbolic-ref HEAD refs/heads/main || refuse "ref"
shape 1 > /dev/null || refuse "commit shape after the ref"
[ -z "$(git -C "$repo" status --porcelain --ignored)" ] || refuse "export worktree is not clean"
[ ! -d "$out" ] || rmdir "$out" || refuse "out-dir"
mkdir -p "$(dirname "$out")"
mv "$repo" "$out" || refuse "move to out-dir"
chmod 755 "$out"
echo "root $root"
