#!/usr/bin/env bash
# Run one `provcheck watch` comparison from cron and route its result by exit code:
#   0  nothing to report (watch printed nothing)
#   1  notify: a catalogue change, a changed behaviour key, or an endpoint became unusable
#   2  operational alert: watch could not run or was interrupted; the baseline did not advance
#   3  warn: incomplete evidence, an endpoint still unusable or unreachable, or a stopped run
# Any other code is treated as an operational alert.
#
# Usage: watch-cron.sh STATE_DIR MODEL [MODEL...] [watch flags...]
#   e.g. watch-cron.sh "$HOME/.provcheck-watch" acme/model-a --results "$HOME/results"/*.json
#
# PROVCHECK_WATCH_HOOK, when set, names a command run as `HOOK LEVEL` (notify, alert or warn)
# with the report (watch's stdout and stderr) on its standard input. Without it, or when the
# hook fails, the level and the report go to standard error, which cron mails to the
# crontab's owner.
#
# Example crontab line (every day at 06:15):
#   15 6 * * * /path/to/watch-cron.sh /path/to/state acme/model-a
set -u

if [ "$#" -lt 2 ]; then
  echo "usage: watch-cron.sh STATE_DIR MODEL [MODEL...] [watch flags...]" >&2
  exit 2
fi
state_dir=$1
shift

report=$(mktemp) || exit 2
trap 'rm -f -- "$report"' EXIT

provcheck watch "$@" --state "$state_dir" > "$report" 2>&1
code=$?

case "$code" in
  0) level="" ;;
  1) level="notify" ;;
  3) level="warn" ;;
  *) level="alert" ;;
esac

to_stderr() { # level, note
  {
    printf 'provcheck watch: %s%s\n' "$1" "$2"
    cat -- "$report"
  } >&2
}

if [ -n "$level" ]; then
  if [ -n "${PROVCHECK_WATCH_HOOK:-}" ]; then
    # A failing hook must not lose the message: fall back to stderr (cron mail).
    "$PROVCHECK_WATCH_HOOK" "$level" < "$report" || to_stderr "$level" " (hook failed)"
  else
    to_stderr "$level" ""
  fi
fi
exit "$code"
